from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from adapters.c200_replay.booking_adapter import C200ReplayBookingAdapter
from core.models import BookingStatus, VisionState

ALL_YOLO11_MODELS = ("yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x", "yolo11s_ft", "yolo11x_ft")
BASELINE_YOLO11_MODELS = ("yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x")
IMAGE_SOURCE_DIRS: dict[str, str] = {
    "clean": "data/pic_clean",
    "ai_restore": "data/pic_clean_ai_restore",
}


def resolve_source_manifest(manifest: dict[str, Any], image_source: str = "clean") -> dict[str, Any]:
    """Return a manifest view pointing each frame to the selected image source directory."""
    if image_source not in IMAGE_SOURCE_DIRS:
        raise ValueError(f"Unsupported image_source={image_source!r}; expected one of {list(IMAGE_SOURCE_DIRS)}")
    if image_source == "clean":
        return manifest
    rel_dir = IMAGE_SOURCE_DIRS[image_source]
    out_frames = []
    for f in manifest["frames"]:
        item = dict(f)
        item["clean_file"] = f"{rel_dir}/{Path(f['clean_file']).name}"
        out_frames.append(item)
    copied = dict(manifest)
    copied["frames"] = out_frames
    return copied


def vision_output_filename(model_name: str, image_source: str = "clean") -> str:
    if image_source == "clean":
        return f"c200_vision_{model_name}.json"
    return f"c200_vision_{image_source}_{model_name}.json"

PERSON_CLASS_ID = 0
# Exclude COCO `suitcase` (28): repeatedly false-positives on right-column high-partition
# cubicle frames + built-in desk lamp bars (e.g., LC2-E-007/011/012; 0-31% precision).
ITEM_CLASS_IDS = {
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    39: "bottle",
    41: "cup",
    63: "laptop",
    64: "mouse",
    66: "keyboard",
    67: "cell phone",
    73: "book",
}
EXCLUDED_ITEM_LABELS = frozenset({"suitcase"})
# Fine-tuned 2-class detectors output sharper foreground logits than 80-class zero-shot COCO
# models; filter low-confidence background ghost boxes before ROI mapping & UI box overlay.
FT_MIN_PERSON_CONF = 0.35
FT_MIN_ITEM_CONF = 0.24


def _filter_ft_detections(dets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        d
        for d in dets
        if d.get("conf", 0.0)
        >= (FT_MIN_PERSON_CONF if d.get("category") == "person" else FT_MIN_ITEM_CONF)
    ]

# Multi-scale overlapping high-res tiles covering left edge (101/102/104), mid-far Tables 3-6,
# ultra-far Tables 1-3 (025-054), and right far Clusters 1-5 (003-018) without altering pixels.
# Format: (x1, y1, x2, y2, imgsz, conf)
HIGHRES_TILES = (
    (0, 180, 630, 680, 768, 0.14),   # Left edge (101/102/104) + Tables 6-7
    (240, 0, 670, 210, 960, 0.12),   # Left Tables 3, 4, 5
    (370, 0, 668, 68, 960, 0.10),    # Left ultra-far Tables 1, 2, 3-north (025-054)
    (675, 0, 980, 240, 896, 0.13),   # Right Clusters 1-5 (003-018)
)


def _opt_float(spec: dict[str, Any], key: str, default: float) -> float:
    val = spec.get(key)
    return default if val is None else float(val)


def _opt_bool(spec: dict[str, Any], key: str, default: bool) -> bool:
    val = spec.get(key)
    return default if val is None else bool(val)


def _as_poly_array(poly: Any) -> np.ndarray | None:
    if not isinstance(poly, (list, tuple)) or len(poly) < 3:
        return None
    arr = np.asarray(poly, dtype=np.int32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return None
    return arr


def _seat_person_polys(spec: dict[str, Any]) -> list[Any]:
    polys = spec.get("person_polys")
    if polys:
        return list(polys)
    sp = spec.get("seat_poly")
    return [sp] if sp else []


def _point_in_any_poly(x: float, y: float, polys: list[np.ndarray]) -> bool:
    pt = (float(x), float(y))
    return any(cv2.pointPolygonTest(poly, pt, False) >= 0 for poly in polys)


def _bbox_polys_overlap_ratio(bbox: list[float], polys: list[np.ndarray]) -> float:
    """Compute fraction of bbox area overlapping the union of `polys`."""
    if not polys:
        return 0.0
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    px1 = min(int(p[:, 0].min()) for p in polys)
    py1 = min(int(p[:, 1].min()) for p in polys)
    px2 = max(int(p[:, 0].max()) for p in polys)
    py2 = max(int(p[:, 1].max()) for p in polys)
    ix1, iy1 = max(x1, px1), max(y1, py1)
    ix2, iy2 = min(x2, px2), min(y2, py2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    mask = np.zeros((iy2 - iy1, ix2 - ix1), dtype=np.uint8)
    for p in polys:
        shifted = p.copy()
        shifted[:, 0] -= ix1
        shifted[:, 1] -= iy1
        cv2.fillPoly(mask, [shifted], 1)
    return int(mask.sum()) / float(bw * bh)


def _box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _merge_detections_nms(dets: list[dict[str, Any]], iou_thresh: float = 0.50) -> list[dict[str, Any]]:
    """Class-category-aware NMS merging full-frame and high-res tile detections."""
    kept: list[dict[str, Any]] = []
    for det in sorted(dets, key=lambda d: -d["conf"]):
        if any(
            k["category"] == det["category"] and _box_iou(k["bbox"], det["bbox"]) >= iou_thresh
            for k in kept
        ):
            continue
        kept.append(det)
    return kept


def _box_inter_over_a(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area_a


def map_detections_to_seats(
    detections: list[dict[str, Any]],
    roi_seats: dict[str, dict[str, Any]],
    person_conf: float = 0.14,
    far_person_conf: float = 0.10,
    item_conf: float = 0.18,
    item_y_frac: float = 0.68,
    item_overlap_fallback: float = 0.45,
    neighbor_person_veto_ov: float = 0.40,
) -> dict[str, dict[str, Any]]:
    """Map YOLO detections to composite multi-polygon seat ROIs (0/1/2).

    Improvements (v6):
    - Uses composite `person_polys` (desk + chair + head/torso) and tight non-bleeding `desk_polys`.
    - Uses gravity base-anchor (`y1 + 0.68*h`) for desktop items so upright south-row laptop
      screens / bottles project onto their true desk rather than the north-row desk behind them.
    - Vetoes an empty seat claiming an item bbox if >=40% of the item overlaps an adjacent
      occupied seat's person bbox (`conf >= 0.22`), preventing cross-seat item bleed.
    - Supports 3 person anchor modes (`upper` / `lower` / `center`), far-field `far_person_conf`
      (0.10) for `depth_rank <= 38`, and enforces PARTIAL `person_only` (never 2).
    """
    seat_order = sorted(
        roi_seats.values(),
        key=lambda s: (-int(s["depth_rank"]), s["seat_id"]),
    )
    person_poly_map = {
        s["seat_id"]: [
            arr for p in _seat_person_polys(s) if (arr := _as_poly_array(p)) is not None
        ]
        for s in seat_order
    }
    desk_poly_map = {
        s["seat_id"]: [
            arr
            for p in (s.get("desk_polys") or ([s["desk_poly"]] if s.get("desk_poly") else []))
            if (arr := _as_poly_array(p)) is not None
        ]
        for s in seat_order
    }

    persons = [d for d in detections if d["category"] == "person"]
    items = [
        d
        for d in detections
        if d["category"] == "personal_item"
        and d.get("label") not in EXCLUDED_ITEM_LABELS
    ]

    assigned_person_per_seat: dict[str, list[dict[str, Any]]] = {s["seat_id"]: [] for s in seat_order}

    for p in sorted(persons, key=lambda d: -d["conf"]):
        x1, y1, x2, y2 = p["bbox"]
        bh = max(1.0, y2 - y1)
        cx = 0.5 * (x1 + x2)
        upper_y = y1 + 0.28 * bh
        mid_y = y1 + 0.46 * bh
        torso_y = y1 + 0.56 * bh
        lower_y = y1 + 0.72 * bh

        best_seat_id: str | None = None
        best_score = 0.0

        for s in seat_order:
            sid = s["seat_id"]
            if "min_person_conf" in s and s["min_person_conf"] is not None:
                min_conf = float(s["min_person_conf"])
            else:
                min_conf = far_person_conf if int(s["depth_rank"]) <= 38 else person_conf
            if p["conf"] < min_conf:
                continue
            max_bh = s.get("person_max_bbox_h")
            if max_bh is not None and bh > float(max_bh):
                continue
            min_bh = s.get("person_min_bbox_h")
            if min_bh is not None and bh < float(min_bh):
                continue
            polys = person_poly_map[sid]
            if not polys:
                continue
            custom_fracs = s.get("person_anchor_y_fracs")
            if isinstance(custom_fracs, (list, tuple)) and len(custom_fracs) >= 1:
                primary_hit = _point_in_any_poly(cx, y1 + float(custom_fracs[0]) * bh, polys)
                secondary_hit = any(
                    _point_in_any_poly(cx, y1 + float(fr) * bh, polys) for fr in custom_fracs[1:]
                )
            else:
                mode = s.get("anchor_mode", "center")
                if mode == "upper":
                    primary_hit = _point_in_any_poly(cx, upper_y, polys)
                    secondary_hit = _point_in_any_poly(cx, mid_y, polys)
                elif mode == "lower":
                    primary_hit = _point_in_any_poly(cx, torso_y, polys)
                    secondary_hit = _point_in_any_poly(cx, lower_y, polys)
                else:
                    primary_hit = _point_in_any_poly(cx, mid_y, polys)
                    secondary_hit = _point_in_any_poly(cx, torso_y, polys) or _point_in_any_poly(cx, upper_y, polys)

            overlap = _bbox_polys_overlap_ratio(p["bbox"], polys)
            sec_ov_min = _opt_float(s, "person_secondary_overlap_min", 0.22)
            ov_min = _opt_float(s, "person_overlap_min", 0.45)
            if not primary_hit and not (secondary_hit and overlap >= sec_ov_min) and overlap < ov_min:
                continue

            score = (
                (1.25 if primary_hit else 0.0)
                + (0.4 if secondary_hit else 0.0)
                + overlap
                + _opt_float(s, "person_score_bias", 0.0)
            )
            if best_seat_id is None or score > best_score:
                best_score = score
                best_seat_id = sid

        if best_seat_id is not None:
            assigned_person_per_seat[best_seat_id].append(p)

    occupied_person_boxes = [
        (sid, p["bbox"])
        for sid, plist in assigned_person_per_seat.items()
        for p in plist
        if p["conf"] >= 0.22
    ]

    assigned_items_per_seat: dict[str, list[dict[str, Any]]] = {s["seat_id"]: [] for s in seat_order}
    for it in items:
        x1, y1, x2, y2 = it["bbox"]
        cx = 0.5 * (x1 + x2)
        best_sid: str | None = None
        best_score = 0.0
        for s in seat_order:
            sid = s["seat_id"]
            dpolys = desk_poly_map[sid]
            if s["person_only"] or not dpolys:
                continue
            s_item_conf = _opt_float(s, "min_item_conf", item_conf)
            if it["conf"] < s_item_conf:
                continue
            s_y_frac = _opt_float(s, "item_y_frac", item_y_frac)
            s_ov_fb = _opt_float(s, "item_overlap_fallback", item_overlap_fallback)
            ay = y1 + s_y_frac * (y2 - y1)
            in_desk = _point_in_any_poly(cx, ay, dpolys)
            ov = _bbox_polys_overlap_ratio(it["bbox"], dpolys)
            if in_desk or ov >= s_ov_fb:
                score = (1.2 if in_desk else 0.0) + ov + _opt_float(s, "item_score_bias", 0.0)
                if best_sid is None or score > best_score:
                    best_score = score
                    best_sid = sid
        if best_sid is not None:
            s_spec = roi_seats[best_sid]
            veto_ov = (
                _opt_float(s_spec, "neighbor_person_veto_ov", neighbor_person_veto_ov)
                if neighbor_person_veto_ov > 0.0
                else 0.0
            )
            if veto_ov > 0.0 and not assigned_person_per_seat[best_sid]:
                if any(
                    osid != best_sid and _box_inter_over_a(it["bbox"], pbox) >= veto_ov
                    for osid, pbox in occupied_person_boxes
                ):
                    continue
            assigned_items_per_seat[best_sid].append(it)

    results: dict[str, dict[str, Any]] = {}
    for s in seat_order:
        sid = s["seat_id"]
        p_hits = assigned_person_per_seat[sid]
        i_hits = assigned_items_per_seat[sid]
        if p_hits:
            results[sid] = {
                "vision_state": VisionState.OCCUPIED.value,
                "confidence": round(max(d["conf"] for d in p_hits), 4),
                "person_count": len(p_hits),
                "item_labels": [d["label"] for d in i_hits],
            }
        elif (not s["person_only"]) and i_hits:
            results[sid] = {
                "vision_state": VisionState.ITEMS_ONLY.value,
                "confidence": round(max(d["conf"] for d in i_hits), 4),
                "person_count": 0,
                "item_labels": [d["label"] for d in i_hits],
            }
        else:
            results[sid] = {
                "vision_state": VisionState.EMPTY.value,
                "confidence": 1.0,
                "person_count": 0,
                "item_labels": [],
            }
    return results


class FixedCameraResidualContext:
    """Stage-2 fixed-camera background-residual fusion (zero GT leakage).

    Calibrated strictly from empty-room reference frames (opening morning F001 +
    closing night F175) to cover three objective COCO-YOLO11 boundaries:
    1) Pillar-backed high-partition peeking heads (`head_poly` + `head_ref_poly`,
       e.g., LC2-E-013 / LC2-E-021) where a bowed reader shows only a 10-20px
       crown of dark hair above the blue partition.
    2) Far-field / mid-far head zones (`far_dark_head` on far PARTIAL rows and
       `mid_far_fg_head` on Table 4 North PARTIAL & South FULL, strictly 0 -> 1
       rescue without overriding YOLO `ITEMS_ONLY` states).
    3) Unoccluded exposed desktops (`anchor_mode == 'lower'`, `depth_rank >= 50`)
       where non-COCO items (flat iPads, notebooks, pencil cases, folded coats)
       sit on bare white wood desks, with detected person bboxes masked out.
    """

    def __init__(
        self,
        manifest: dict[str, Any],
        roi_seats: dict[str, dict[str, Any]],
        repo_root: Path,
        f0_detections: list[dict[str, Any]] | None = None,
    ) -> None:
        frames = manifest["frames"]
        self._bg0_lab: np.ndarray | None = None
        self._bg0_gray: np.ndarray | None = None
        self._bg_night_lab: np.ndarray | None = None
        self._bg_night_gray: np.ndarray | None = None
        self._img_h = 720
        self._img_w = 1280

        if frames:
            cf0 = Path(frames[0]["clean_file"])
            img0 = cv2.imread(str(cf0 if cf0.is_absolute() else (repo_root / cf0)))
            if img0 is not None:
                self._img_h, self._img_w = img0.shape[:2]
                self._bg0_lab = cv2.cvtColor(img0, cv2.COLOR_BGR2LAB).astype(np.float32)
                self._bg0_gray = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY).astype(np.float32)

            cfn = Path(frames[-1]["clean_file"])
            imgn = cv2.imread(str(cfn if cfn.is_absolute() else (repo_root / cfn)))
            if imgn is not None:
                self._img_h, self._img_w = imgn.shape[:2]
                self._bg_night_lab = cv2.cvtColor(imgn, cv2.COLOR_BGR2LAB).astype(np.float32)
                self._bg_night_gray = cv2.cvtColor(imgn, cv2.COLOR_BGR2GRAY).astype(np.float32)
                if self._bg0_gray is not None and self._bg0_gray.shape[:2] != (self._img_h, self._img_w):
                    self._bg0_lab = None
                    self._bg0_gray = None

        self._f0_dirty_seats: set[str] = set()
        if f0_detections is not None:
            self.register_opening_detections(f0_detections, roi_seats)

        self._head_specs: dict[str, dict[str, Any]] = {}
        self._far_head_specs: dict[str, dict[str, Any]] = {}
        self._desk_specs: dict[str, dict[str, Any]] = {}
        self._person_veto_specs: dict[str, dict[str, Any]] = {}

        for sid, spec in roi_seats.items():
            # 1) Pillar-backed high-partition & far-field / mid-far / core head-crown masks
            head_polys_raw = spec.get("head_polys") or ([spec["head_poly"]] if spec.get("head_poly") else [])
            head_mode = str(spec.get("head_mode") or "")
            head_enabled = bool(
                head_polys_raw
                and spec.get("head_ref_poly")
                and self._bg_night_gray is not None
                and (
                    spec.get("person_only")
                    or head_mode in ("mid_far_fg_head", "far_dark_head", "pillar_head")
                    or spec.get("head_rescue_from_items")
                )
            )
            if head_enabled:
                hm = np.zeros((self._img_h, self._img_w), dtype=np.uint8)
                h_bools: list[np.ndarray] = []
                for hp in head_polys_raw:
                    arr_hp = _as_poly_array(hp)
                    if arr_hp is None:
                        continue
                    cv2.fillPoly(hm, [arr_hp], 255)
                    sub_m = np.zeros((self._img_h, self._img_w), dtype=np.uint8)
                    cv2.fillPoly(sub_m, [arr_hp], 255)
                    if (sub_m > 0).any():
                        h_bools.append(sub_m > 0)
                rm = np.zeros((self._img_h, self._img_w), dtype=np.uint8)
                arr_ref = _as_poly_array(spec.get("head_ref_poly"))
                if arr_ref is not None:
                    cv2.fillPoly(rm, [arr_ref], 255)
                h_bool, r_bool = hm > 0, rm > 0
                head_agg = str(spec.get("head_poly_agg") or "union")
                if h_bool.any() and r_bool.any():
                    bg_ref_l = float(np.median(self._bg_night_gray[r_bool]))
                    if head_mode in ("far_dark_head", "mid_far_fg_head"):
                        bg0_ref_l = (
                            float(np.median(self._bg0_gray[r_bool]))
                            if self._bg0_gray is not None
                            else None
                        )
                        zg = str(spec.get("zone_group", ""))
                        is_right_far = zg.startswith("right_")
                        if spec.get("head_thr") is not None:
                            thr = float(spec["head_thr"])
                        elif head_mode == "mid_far_fg_head":
                            thr = 0.54
                        elif zg == "right_cluster_1_front":
                            thr = 0.15
                        elif is_right_far:
                            thr = 0.20
                        elif int(spec.get("depth_rank", 0)) <= 8:
                            thr = 0.15
                        elif zg == "left_table_3_north":
                            thr = 0.23
                        else:
                            thr = 0.24
                        self._far_head_specs[sid] = {
                            "h_bool": h_bool,
                            "h_bools": h_bools if head_agg == "max" and len(h_bools) > 1 else [h_bool],
                            "r_bool": r_bool,
                            "bg0_ref_l": bg0_ref_l,
                            "bgn_ref_l": bg_ref_l,
                            "thr": thr,
                            "is_right_far": is_right_far,
                            "head_mode": head_mode,
                            "lum_thr": _opt_float(spec, "head_lum_thr", 42.0 if head_mode == "mid_far_fg_head" else 35.0),
                            "chroma_thr": _opt_float(spec, "head_chroma_thr", 18.0 if head_mode == "mid_far_fg_head" else 24.0),
                            "rescue_from_items": _opt_bool(spec, "head_rescue_from_items", False),
                            "use_bg0": _opt_bool(spec, "head_use_bg0", True),
                            "mask_persons": _opt_bool(spec, "head_mask_persons", True),
                        }
                    else:
                        if spec.get("head_thr") is not None:
                            thr = float(spec["head_thr"])
                        else:
                            thr = 0.11 if int(spec.get("depth_rank", 0)) < 60 else 0.36
                        self._head_specs[sid] = {
                            "h_bool": h_bool,
                            "h_bools": h_bools if head_agg == "max" and len(h_bools) > 1 else [h_bool],
                            "r_bool": r_bool,
                            "bg_ref_l": bg_ref_l,
                            "thr": thr,
                            "lum_thr": _opt_float(spec, "head_lum_thr", 42.0),
                            "rescue_from_items": _opt_bool(spec, "head_rescue_from_items", False),
                            "mask_persons": _opt_bool(spec, "head_mask_persons", False),
                            "use_bg0": _opt_bool(spec, "head_use_bg0", False),
                            "bg0_ref_l": (
                                float(np.median(self._bg0_gray[r_bool]))
                                if self._bg0_gray is not None
                                else None
                            ),
                        }

            # 1b) Optional empty-seat weak-person veto (mirror of empty-desk weak-item veto)
            if _opt_float(spec, "person_veto_conf", 0.0) > 0.0 and self._bg_night_lab is not None:
                p_polys_fallback = _seat_person_polys(spec)
                h_polys_fallback = spec.get("head_polys") or []
                vpoly = (
                    spec.get("person_veto_poly")
                    or (h_polys_fallback[0] if h_polys_fallback else None)
                    or spec.get("head_poly")
                    or (p_polys_fallback[0] if p_polys_fallback else None)
                )
                arr_vp = _as_poly_array(vpoly)
                if arr_vp is not None:
                    vm = np.zeros((self._img_h, self._img_w), dtype=np.uint8)
                    cv2.fillPoly(vm, [arr_vp], 255)
                    if (vm > 0).any():
                        self._person_veto_specs[sid] = {
                            "v_bool": vm > 0,
                            "veto_conf": _opt_float(spec, "person_veto_conf", 0.0),
                            "veto_fg": _opt_float(spec, "person_veto_fg", 0.10),
                            "lum_thr": _opt_float(spec, "person_veto_lum_thr", 38.0),
                            "chroma_thr": _opt_float(spec, "person_veto_chroma_thr", 20.0),
                            "use_bg0": _opt_bool(spec, "person_veto_use_bg0", True),
                            "person_only": bool(spec.get("person_only", False)),
                        }

            # 2) Exposed inner desktop + chair/torso masks (explicit `desk_residual` or legacy lower & rank >= 50)
            explicit_dr = spec.get("desk_residual")
            dr_polys_raw = spec.get("desk_residual_polys") or (
                [spec["desk_residual_poly"]] if spec.get("desk_residual_poly") else None
            )
            legacy_desk_ok = (
                not spec.get("person_only")
                and spec.get("anchor_mode") == "lower"
                and int(spec.get("depth_rank", 0)) >= 50
                and bool(spec.get("desk_polys"))
            )
            desk_enabled = (
                (not spec.get("person_only"))
                and bool(dr_polys_raw or spec.get("desk_polys"))
                and (bool(explicit_dr) if explicit_dr is not None else legacy_desk_ok)
            )
            if desk_enabled:
                dm = np.zeros((self._img_h, self._img_w), dtype=np.uint8)
                inner_bools: list[np.ndarray] = []
                if dr_polys_raw:
                    for dp in dr_polys_raw:
                        arr_dp = _as_poly_array(dp)
                        if arr_dp is None:
                            continue
                        cv2.fillPoly(dm, [arr_dp], 255)
                        sub_d = np.zeros((self._img_h, self._img_w), dtype=np.uint8)
                        cv2.fillPoly(sub_d, [arr_dp], 255)
                        if (sub_d > 0).any():
                            inner_bools.append(sub_d > 0)
                    inner_bool = dm > 0
                else:
                    arr_d0 = _as_poly_array(spec["desk_polys"][0]) if spec.get("desk_polys") else None
                    if arr_d0 is not None:
                        cv2.fillPoly(dm, [arr_d0], 255)
                    ys, _ = np.where(dm > 0)
                    if len(ys) > 0:
                        k = max(3, min(9, int((ys.max() - ys.min()) * 0.20) | 1))
                        inner = cv2.erode(dm, np.ones((k, k), np.uint8), iterations=1)
                        inner_bool = (inner > 0) if inner.sum() >= 25 * 255 else (dm > 0)
                    else:
                        inner_bool = np.zeros((self._img_h, self._img_w), dtype=bool)
                    if inner_bool.any():
                        inner_bools.append(inner_bool)
                desk_agg = str(spec.get("desk_poly_agg") or "union")
                if inner_bool.any():
                    pm = np.zeros((self._img_h, self._img_w), dtype=np.uint8)
                    for pp in _seat_person_polys(spec):
                        arr_pp = _as_poly_array(pp)
                        if arr_pp is not None:
                            cv2.fillPoly(pm, [arr_pp], 255)
                    torso_bool = (pm > 0) & (dm == 0)
                    dref_bool = None
                    arr_dref = _as_poly_array(spec.get("desk_ref_poly"))
                    if arr_dref is not None:
                        drm = np.zeros((self._img_h, self._img_w), dtype=np.uint8)
                        cv2.fillPoly(drm, [arr_dref], 255)
                        if (drm > 0).any():
                            dref_bool = drm > 0
                    self._desk_specs[sid] = {
                        "inner_bool": inner_bool,
                        "inner_bools": inner_bools if desk_agg == "max" and len(inner_bools) > 1 else [inner_bool],
                        "torso_bool": torso_bool if int(torso_bool.sum()) >= 50 else None,
                        "ref_bool": dref_bool,
                        "res_thr": _opt_float(spec, "desk_residual_thr", 0.24),
                        "encroach_thr": _opt_float(spec, "desk_encroach_thr", 0.30),
                        "lum_thr": _opt_float(spec, "desk_lum_thr", 38.0),
                        "chroma_thr": _opt_float(spec, "desk_chroma_thr", 22.0),
                        "sym_lum": _opt_bool(spec, "desk_sym_lum", False),
                        "torso_veto_thr": _opt_float(spec, "desk_torso_veto_thr", 0.36),
                        "use_bg0": _opt_bool(spec, "desk_use_bg0", True),
                        "veto_conf": _opt_float(spec, "desk_veto_conf", 0.36),
                        "veto_fg": _opt_float(spec, "desk_veto_fg", 0.08),
                        "mask_exact_person": _opt_bool(spec, "desk_mask_exact_person", False),
                    }

    def register_opening_detections(
        self, f0_detections: list[dict[str, Any]], roi_seats: dict[str, dict[str, Any]]
    ) -> None:
        """Unsupervised F001 cleanliness filter: skip F001 reference on seats occupied at opening."""
        f0_states = map_detections_to_seats(
            f0_detections, roi_seats, neighbor_person_veto_ov=0.0
        )
        self._f0_dirty_seats = {
            sid for sid, st in f0_states.items() if st["vision_state"] != VisionState.EMPTY.value
        }

    @staticmethod
    def _far_head_score(
        cur_gray_px: np.ndarray,
        cur_lab: np.ndarray,
        clean_mask: np.ndarray,
        bg_gray: np.ndarray,
        bg_lab: np.ndarray | None,
        cur_ref_l: float,
        bg_ref_l: float,
        is_right_far: bool,
        head_mode: str = "far_dark_head",
        lum_thr: float = 42.0,
        chroma_thr: float = 18.0,
    ) -> float:
        gain = min(1.25, max(0.75, cur_ref_l / max(1.0, bg_ref_l)))
        ref_px = bg_gray[clean_mask] * gain
        if head_mode == "mid_far_fg_head":
            lum_diff = np.abs(np.clip(ref_px, 0.0, 255.0) - cur_gray_px) > lum_thr
            if bg_lab is not None:
                c_diff = np.hypot(
                    cur_lab[:, :, 1][clean_mask] - bg_lab[:, :, 1][clean_mask],
                    cur_lab[:, :, 2][clean_mask] - bg_lab[:, :, 2][clean_mask],
                )
                return float(np.mean(lum_diff | (c_diff > chroma_thr)))
            return float(np.mean(lum_diff))
        dark_hit = ((ref_px - cur_gray_px) > lum_thr) & (cur_gray_px < 95.0)
        if is_right_far and bg_lab is not None:
            # Dark-on-dark jet-black clothing/hair rescue against dark cubicle backdrop (e.g. 003)
            jet_black_hit = (cur_gray_px < 14.0) & ((ref_px - cur_gray_px) > 8.0)
            c_diff = np.hypot(
                cur_lab[:, :, 1][clean_mask] - bg_lab[:, :, 1][clean_mask],
                cur_lab[:, :, 2][clean_mask] - bg_lab[:, :, 2][clean_mask],
            )
            fg = dark_hit | jet_black_hit | (c_diff > chroma_thr)
            bright = ref_px >= 80.0
            if int(bright.sum()) >= 20:
                return max(float(np.mean(fg)), float(np.mean(dark_hit[bright])))
            return float(np.mean(fg))
        return float(np.mean(dark_hit))

    @staticmethod
    def _lab_fg_ratio(
        cur_lab: np.ndarray,
        bg_lab: np.ndarray,
        mask: np.ndarray,
        lum_thr: float = 38.0,
        chroma_thr: float = 22.0,
        sym_lum: bool = False,
        ref_mask: np.ndarray | None = None,
    ) -> float:
        l_cur = cur_lab[:, :, 0][mask]
        l_bg = bg_lab[:, :, 0][mask]
        if ref_mask is not None:
            shift = float(np.median(cur_lab[:, :, 0][ref_mask]) - np.median(bg_lab[:, :, 0][ref_mask]))
            da = float(np.median(cur_lab[:, :, 1][ref_mask]) - np.median(bg_lab[:, :, 1][ref_mask]))
            db = float(np.median(cur_lab[:, :, 2][ref_mask]) - np.median(bg_lab[:, :, 2][ref_mask]))
        else:
            shift = float(np.percentile(l_cur, 85) - np.percentile(l_bg, 85))
            da, db = 0.0, 0.0
        dark_drop = (l_bg + shift) - l_cur
        lum_hit = (np.abs(dark_drop) > lum_thr) if sym_lum else (dark_drop > lum_thr)
        c_diff = np.hypot(
            (cur_lab[:, :, 1][mask] - da) - bg_lab[:, :, 1][mask],
            (cur_lab[:, :, 2][mask] - db) - bg_lab[:, :, 2][mask],
        )
        return float(np.mean(lum_hit | (c_diff > chroma_thr)))

    def refine_seat_states(
        self,
        img_bgr: np.ndarray | None,
        detections: list[dict[str, Any]],
        seat_states: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        if img_bgr is None or self._bg_night_lab is None or self._bg_night_gray is None:
            return seat_states
        if img_bgr.shape[0] != self._img_h or img_bgr.shape[1] != self._img_w:
            return seat_states

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        return self.refine_seat_states_from_gray_lab(gray, lab, detections, seat_states)

    def refine_seat_states_from_gray_lab(
        self,
        gray: np.ndarray | None,
        lab: np.ndarray | None,
        detections: list[dict[str, Any]],
        seat_states: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        if gray is None or lab is None or self._bg_night_lab is None or self._bg_night_gray is None:
            return seat_states
        if gray.shape[:2] != (self._img_h, self._img_w) or lab.shape[:2] != (self._img_h, self._img_w):
            return seat_states

        # Build person masks upfront so all head & desk residual stages can mask out neighboring persons
        pmask = np.zeros((self._img_h, self._img_w), dtype=np.uint8)
        far_pmask = np.zeros((self._img_h, self._img_w), dtype=np.uint8)
        for d in detections:
            if d["category"] == "person" and d["conf"] >= 0.10:
                x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
                cv2.rectangle(
                    pmask,
                    (max(0, x1 - 4), max(0, y1 - 4)),
                    (min(self._img_w - 1, x2 + 4), min(self._img_h - 1, y2 + 4)),
                    255,
                    -1,
                )
                cv2.rectangle(
                    far_pmask,
                    (max(0, x1), max(0, y1)),
                    (min(self._img_w - 1, x2), min(self._img_h - 1, y2)),
                    255,
                    -1,
                )

        # (0) Optional empty-seat weak-person veto (mirror of empty-desk weak-item veto)
        vetoed_person_seats: set[str] = set()
        for sid, pvs in self._person_veto_specs.items():
            st = seat_states.get(sid)
            if not st or st["vision_state"] != VisionState.OCCUPIED.value:
                continue
            if st["confidence"] >= pvs["veto_conf"]:
                continue
            v_bool = pvs["v_bool"]
            bgs = [self._bg_night_lab]
            if pvs["use_bg0"] and self._bg0_lab is not None and sid not in self._f0_dirty_seats:
                bgs.append(self._bg0_lab)
            best_fg = min(
                self._lab_fg_ratio(lab, bg, v_bool, lum_thr=pvs["lum_thr"], chroma_thr=pvs["chroma_thr"])
                for bg in bgs
            )
            if best_fg < pvs["veto_fg"]:
                vetoed_person_seats.add(sid)
                real_items = [lbl for lbl in (st.get("item_labels") or []) if not str(lbl).endswith("_residual")]
                if (not pvs["person_only"]) and real_items:
                    seat_states[sid] = {
                        "vision_state": VisionState.ITEMS_ONLY.value,
                        "confidence": 0.60,
                        "person_count": 0,
                        "item_labels": real_items,
                    }
                else:
                    seat_states[sid] = {
                        "vision_state": VisionState.EMPTY.value,
                        "confidence": 1.0,
                        "person_count": 0,
                        "item_labels": [],
                    }

        # (A) Pillar-backed head-crown presence rescue (0 [or 2 when opted in] -> 1) with clamped illumination gain
        for sid, hs in self._head_specs.items():
            if sid in vetoed_person_seats:
                continue
            st = seat_states.get(sid)
            if not st:
                continue
            allowed = (
                (VisionState.EMPTY.value, VisionState.ITEMS_ONLY.value)
                if hs["rescue_from_items"]
                else (VisionState.EMPTY.value,)
            )
            if st["vision_state"] not in allowed:
                continue
            r_bool = hs["r_bool"]
            cur_ref_l = float(np.median(gray[r_bool]))
            gain = min(1.22, max(0.80, cur_ref_l / max(1.0, hs["bg_ref_l"])))
            g0 = (
                min(1.22, max(0.80, cur_ref_l / max(1.0, hs["bg0_ref_l"])))
                if hs["bg0_ref_l"] is not None
                else None
            )
            best_frac = -1.0
            for sub_hb in hs["h_bools"]:
                h_bool = (sub_hb & (far_pmask == 0)) if hs["mask_persons"] else sub_hb
                if hs["mask_persons"] and int(h_bool.sum()) < 12:
                    continue
                if not h_bool.any():
                    continue
                drop = (self._bg_night_gray[h_bool] * gain) - gray[h_bool]
                frac = float(np.mean(drop > hs["lum_thr"]))
                if (
                    hs["use_bg0"]
                    and self._bg0_gray is not None
                    and g0 is not None
                    and sid not in self._f0_dirty_seats
                ):
                    drop0 = (self._bg0_gray[h_bool] * g0) - gray[h_bool]
                    frac = min(frac, float(np.mean(drop0 > hs["lum_thr"])))
                if frac > best_frac:
                    best_frac = frac
            if best_frac >= 0.0 and best_frac >= hs["thr"]:
                conf = round(min(0.88, 0.55 + (best_frac - hs["thr"]) * 1.2), 4)
                seat_states[sid] = {
                    "vision_state": VisionState.OCCUPIED.value,
                    "confidence": conf,
                    "person_count": 1,
                    "item_labels": ["head_crown_residual"],
                }

        # (B2) Far-field / mid-far / core head-only rescue (exact person-masked so closer readers don't bleed behind)
        for sid, fhs in self._far_head_specs.items():
            if sid in vetoed_person_seats:
                continue
            st = seat_states.get(sid)
            if not st:
                continue
            allowed = (
                (VisionState.EMPTY.value, VisionState.ITEMS_ONLY.value)
                if fhs["rescue_from_items"]
                else (VisionState.EMPTY.value,)
            )
            if st["vision_state"] not in allowed:
                continue
            cur_ref_l = float(np.median(gray[fhs["r_bool"]]))
            best_frac = -1.0
            for sub_hb in fhs["h_bools"]:
                clean_h = (sub_hb & (far_pmask == 0)) if fhs["mask_persons"] else sub_hb
                if int(clean_h.sum()) < 12:
                    continue
                c_px = gray[clean_h]
                frac = self._far_head_score(
                    c_px,
                    lab,
                    clean_h,
                    self._bg_night_gray,
                    self._bg_night_lab,
                    cur_ref_l,
                    fhs["bgn_ref_l"],
                    fhs["is_right_far"],
                    fhs["head_mode"],
                    lum_thr=fhs["lum_thr"],
                    chroma_thr=fhs["chroma_thr"],
                )
                if (
                    fhs["use_bg0"]
                    and self._bg0_gray is not None
                    and fhs["bg0_ref_l"] is not None
                    and sid not in self._f0_dirty_seats
                ):
                    frac = min(
                        frac,
                        self._far_head_score(
                            c_px,
                            lab,
                            clean_h,
                            self._bg0_gray,
                            self._bg0_lab,
                            cur_ref_l,
                            fhs["bg0_ref_l"],
                            fhs["is_right_far"],
                            fhs["head_mode"],
                            lum_thr=fhs["lum_thr"],
                            chroma_thr=fhs["chroma_thr"],
                        ),
                    )
                if frac > best_frac:
                    best_frac = frac
            if best_frac >= 0.0 and best_frac >= fhs["thr"]:
                conf = round(min(0.84, 0.52 + (best_frac - fhs["thr"]) * 1.1), 4)
                seat_states[sid] = {
                    "vision_state": VisionState.OCCUPIED.value,
                    "confidence": conf,
                    "person_count": 1,
                    "item_labels": [
                        "mid_far_fg_head_residual"
                        if fhs["head_mode"] == "mid_far_fg_head"
                        else "far_head_crown_residual"
                    ],
                }

        # (B) Person-masked exposed-desk residual fusion (empty-desk FP veto + non-COCO item rescue)
        for sid, ds in self._desk_specs.items():
            st = seat_states.get(sid)
            if not st:
                continue
            torso_bool = ds["torso_bool"]
            active_pmask = far_pmask if ds["mask_exact_person"] else pmask
            bgs = [self._bg_night_lab]
            if ds["use_bg0"] and self._bg0_lab is not None and sid not in self._f0_dirty_seats:
                bgs.append(self._bg0_lab)

            # Evaluate each sub-polygon: track max raw fg for empty-desk veto AND max margin (fg - sub_thr) for rescue
            max_fg = -1.0
            best_margin = -1e9
            best_rescue_fg = -1.0
            best_rescue_thr = ds["res_thr"]
            skipped_by_person = False
            for sub_ib in ds["inner_bools"]:
                clean_mask = sub_ib & (active_pmask == 0)
                clean_area = int(clean_mask.sum())
                if clean_area < 25:
                    skipped_by_person = True
                    continue
                fg_val = min(
                    self._lab_fg_ratio(
                        lab,
                        bg,
                        clean_mask,
                        lum_thr=ds["lum_thr"],
                        chroma_thr=ds["chroma_thr"],
                        sym_lum=ds["sym_lum"],
                        ref_mask=ds["ref_bool"],
                    )
                    for bg in bgs
                )
                if fg_val > max_fg:
                    max_fg = fg_val
                sub_encroach = 1.0 - (clean_area / max(1, int(sub_ib.sum())))
                sub_thr = ds["encroach_thr"] if sub_encroach >= 0.25 else ds["res_thr"]
                margin = fg_val - sub_thr
                if margin > best_margin:
                    best_margin = margin
                    best_rescue_fg = fg_val
                    best_rescue_thr = sub_thr
            if max_fg < 0.0:
                continue

            # Empty-desk veto: suppress weak single-item FP when desk inner shows bare wood
            if (
                not skipped_by_person
                and st["vision_state"] == VisionState.ITEMS_ONLY.value
                and len(st.get("item_labels", [])) == 1
                and st["confidence"] < ds["veto_conf"]
                and max_fg < ds["veto_fg"]
            ):
                seat_states[sid] = {
                    "vision_state": VisionState.EMPTY.value,
                    "confidence": 1.0,
                    "person_count": 0,
                    "item_labels": [],
                }
                continue

            if st["vision_state"] != VisionState.EMPTY.value:
                continue
            if best_margin >= 0.0:
                # Guard against converting a missed seated reader into ITEMS_ONLY
                if torso_bool is not None and ds["torso_veto_thr"] < 1.0:
                    tc = torso_bool & (active_pmask == 0)
                    if int(tc.sum()) >= 40:
                        torso_fg = min(self._lab_fg_ratio(lab, bg, tc) for bg in bgs)
                        if torso_fg > ds["torso_veto_thr"]:
                            continue
                conf = round(min(0.86, 0.58 + (best_rescue_fg - best_rescue_thr) * 1.1), 4)
                seat_states[sid] = {
                    "vision_state": VisionState.ITEMS_ONLY.value,
                    "confidence": conf,
                    "person_count": 0,
                    "item_labels": ["desktop_item_residual"],
                }

        return seat_states


def _is_custom_two_class_model(model: Any) -> bool:
    names = getattr(model, "names", None) or {}
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    return len(names) == 2 and str(names.get(0, "")).lower() == "person"


def _extract_preds(preds_obj: Any, ox: int = 0, oy: int = 0, is_two_class: bool = False) -> list[dict[str, Any]]:
    dets: list[dict[str, Any]] = []
    if preds_obj.boxes is None or len(preds_obj.boxes) == 0:
        return dets
    xyxy = preds_obj.boxes.xyxy.cpu().numpy()
    confs = preds_obj.boxes.conf.cpu().numpy()
    clss = preds_obj.boxes.cls.cpu().numpy().astype(int)
    for box, cf, cl in zip(xyxy, confs, clss):
        if cl == PERSON_CLASS_ID:
            cat, lbl = "person", "person"
        elif is_two_class:
            cat, lbl = "personal_item", "personal_item"
        else:
            cat, lbl = "personal_item", ITEM_CLASS_IDS.get(int(cl), str(cl))
        dets.append(
            {
                "category": cat,
                "label": lbl,
                "conf": round(float(cf), 4),
                "bbox": [
                    round(float(box[0] + ox), 1),
                    round(float(box[1] + oy), 1),
                    round(float(box[2] + ox), 1),
                    round(float(box[3] + oy), 1),
                ],
            }
        )
    return dets


def render_vision_qa(
    image_path: Path,
    roi_seats: dict[str, dict[str, Any]],
    seat_states: dict[str, dict[str, Any]],
    detections: list[dict[str, Any]],
    title: str,
    output_path: Path,
) -> None:
    img = cv2.imread(str(image_path))
    overlay = img.copy()

    for d in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
        color = (0, 220, 0) if d["category"] == "person" else (255, 180, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)

    state_colors = {0: (170, 170, 170), 1: (60, 210, 60), 2: (0, 165, 255), -1: (0, 0, 220)}
    for sid, spec in roi_seats.items():
        st = seat_states[sid]["vision_state"]
        color = state_colors[st]
        poly = np.array(spec["desk_poly"] or spec["seat_poly"], dtype=np.int32)
        cv2.fillPoly(overlay, [poly], color)
        cv2.polylines(img, [poly], True, color, 2)
        cx, cy = int(poly[:, 0].mean()), int(poly[:, 1].mean())
        tag = f"{sid.split('-')[-1]}:{st}"
        cv2.putText(img, tag, (cx - 16, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 3)
        cv2.putText(img, tag, (cx - 16, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)

    blended = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
    cv2.rectangle(blended, (10, 8), (740, 34), (0, 0, 0), -1)
    cv2.putText(blended, f"{title} | 0=Empty 1=Person 2=ItemsOnly", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), blended)


def run_model_baseline(
    model_name: str,
    weights_path: Path,
    manifest: dict[str, Any],
    roi_cfg: dict[str, Any],
    booking_adapter: C200ReplayBookingAdapter,
    repo_root: Path,
    cleaned_dir: Path,
    imgsz: int = 1280,
    device: str = "mps",
    use_tiles: bool = True,
    use_residual: bool = True,
    residual_ctx: FixedCameraResidualContext | None = None,
    image_source: str = "clean",
) -> dict[str, Any]:
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    is_two_class = _is_custom_two_class_model(model)
    roi_seats = roi_cfg["seats"]
    if residual_ctx is None:
        residual_ctx = FixedCameraResidualContext(manifest, roi_seats, repo_root)
    else:
        residual_ctx._f0_dirty_seats.clear()
    target_classes = [0, 1] if is_two_class else [PERSON_CLASS_ID, *ITEM_CLASS_IDS.keys()]

    frames_out: list[dict[str, Any]] = []
    state_counter: Counter[int] = Counter()
    checked_in_total = 0
    checked_in_person_detected = 0
    free_total = 0
    free_non_person = 0

    t0 = time.perf_counter()
    for frame in manifest["frames"]:
        cf = Path(frame["clean_file"])
        img_path = cf if cf.is_absolute() else (repo_root / cf)
        img_bgr = cv2.imread(str(img_path))

        # 1) Full-frame high-res prediction
        full_pred = model.predict(
            source=img_bgr,
            imgsz=imgsz,
            conf=0.14,
            classes=target_classes,
            device=device,
            verbose=False,
        )[0]
        dets = _extract_preds(full_pred, 0, 0, is_two_class=is_two_class)

        # 2) Multi-scale overlapping high-res tiles for edge & far-field small heads/items
        if use_tiles:
            for tx1, ty1, tx2, ty2, t_imgsz, t_conf in HIGHRES_TILES:
                crop = img_bgr[ty1:ty2, tx1:tx2]
                tile_pred = model.predict(
                    source=crop,
                    imgsz=t_imgsz,
                    conf=t_conf,
                    classes=target_classes,
                    device=device,
                    verbose=False,
                )[0]
                dets.extend(_extract_preds(tile_pred, tx1, ty1, is_two_class=is_two_class))
            dets = _merge_detections_nms(dets, iou_thresh=0.50)

        if is_two_class:
            dets = _filter_ft_detections(dets)

        if frame["frame_index"] == 1:
            residual_ctx.register_opening_detections(dets, roi_seats)
        seat_states = map_detections_to_seats(dets, roi_seats)
        if use_residual:
            seat_states = residual_ctx.refine_seat_states(img_bgr, dets, seat_states)
        for res in seat_states.values():
            state_counter[res["vision_state"]] += 1

        at_dt = datetime.fromisoformat(frame["timestamp"])
        b_states = booking_adapter.get_all_booking_states(at_dt)
        for sid, res in seat_states.items():
            bs = b_states[sid].booking_status
            vs = res["vision_state"]
            if bs == BookingStatus.CHECKED_IN:
                checked_in_total += 1
                if vs == 1:
                    checked_in_person_detected += 1
            elif bs == BookingStatus.FREE:
                free_total += 1
                if vs in (0, 2):
                    free_non_person += 1

        frames_out.append(
            {
                "frame_index": frame["frame_index"],
                "timestamp": frame["timestamp"],
                "clean_file": frame["clean_file"],
                "detections": dets,
                "seat_states": seat_states,
            }
        )

        if frame["frame_index"] in (41, 80, 102, 145) and model_name in ("yolo11s", "yolo11x", "yolo11s_ft", "yolo11x_ft"):
            qa_suffix = "" if image_source == "clean" else f"_{image_source}"
            render_vision_qa(
                img_path,
                roi_seats,
                seat_states,
                dets,
                title=f"{model_name} ({image_source}) v7-{len(roi_seats)}seats | #{frame['frame_index']:03d} {frame['timestamp']}",
                output_path=cleaned_dir / f"yolo_qa_v7_{frame['frame_index']:03d}_{model_name}{qa_suffix}.jpg",
            )

    elapsed = time.perf_counter() - t0
    out_payload = {
        "model_name": model_name,
        "image_source": image_source,
        "weights": weights_path.name,
        "imgsz": imgsz,
        "use_tiles": use_tiles,
        "device": device,
        "roi_version": roi_cfg.get("roi_version", "v7"),
        "stage2_residual_fusion": use_residual,
        "total_frames": len(frames_out),
        "monitored_seats": len(roi_seats),
        "elapsed_sec": round(elapsed, 2),
        "avg_ms_per_frame": round((elapsed / max(1, len(frames_out))) * 1000, 1),
        "frames": frames_out,
    }
    (cleaned_dir / vision_output_filename(model_name, image_source)).write_text(
        json.dumps(out_payload, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "model_name": model_name,
        "imgsz": imgsz,
        "use_tiles": use_tiles,
        "device": device,
        "elapsed_sec": round(elapsed, 2),
        "avg_ms_per_frame": round((elapsed / max(1, len(frames_out))) * 1000, 1),
        "state_counts": {str(k): v for k, v in sorted(state_counter.items())},
        "items_only_seat_frames": state_counter[2],
        "checked_in_total_seat_frames": checked_in_total,
        "checked_in_person_recall_proxy": round(checked_in_person_detected / max(1, checked_in_total), 4),
        "free_total_seat_frames": free_total,
        "free_non_person_rate_proxy": round(free_non_person / max(1, free_total), 4),
    }


def remap_existing_model(
    model_name: str,
    manifest: dict[str, Any],
    roi_cfg: dict[str, Any],
    booking_adapter: C200ReplayBookingAdapter,
    repo_root: Path,
    cleaned_dir: Path,
    residual_ctx: FixedCameraResidualContext,
    use_residual: bool = True,
    image_source: str = "clean",
) -> dict[str, Any]:
    """Re-map saved raw YOLO detections onto updated ROI + Stage-2 fixed-camera residuals."""
    vis_path = cleaned_dir / vision_output_filename(model_name, image_source)
    vis = json.loads(vis_path.read_text(encoding="utf-8"))
    roi_seats = roi_cfg["seats"]
    state_counter: Counter[int] = Counter()
    checked_in_total = checked_in_person_detected = 0
    free_total = free_non_person = 0

    is_ft_model = model_name.endswith("_ft")
    residual_ctx._f0_dirty_seats.clear()
    if vis["frames"]:
        f0_dets = [d for d in vis["frames"][0]["detections"] if d.get("label") not in EXCLUDED_ITEM_LABELS]
        if is_ft_model:
            f0_dets = _filter_ft_detections(f0_dets)
        residual_ctx.register_opening_detections(f0_dets, roi_seats)

    for frame in vis["frames"]:
        cf = Path(frame["clean_file"])
        img_path = cf if cf.is_absolute() else (repo_root / cf)
        img_bgr = cv2.imread(str(img_path))
        dets = [d for d in frame["detections"] if d.get("label") not in EXCLUDED_ITEM_LABELS]
        if is_ft_model:
            dets = _filter_ft_detections(dets)
        frame["detections"] = dets
        seat_states = map_detections_to_seats(dets, roi_seats)
        if use_residual and img_bgr is not None:
            seat_states = residual_ctx.refine_seat_states(img_bgr, dets, seat_states)
        frame["seat_states"] = seat_states
        for res in seat_states.values():
            state_counter[res["vision_state"]] += 1

        at_dt = datetime.fromisoformat(frame["timestamp"])
        b_states = booking_adapter.get_all_booking_states(at_dt)
        for sid, res in seat_states.items():
            bs = b_states[sid].booking_status
            vs = res["vision_state"]
            if bs == BookingStatus.CHECKED_IN:
                checked_in_total += 1
                if vs == 1:
                    checked_in_person_detected += 1
            elif bs == BookingStatus.FREE:
                free_total += 1
                if vs in (0, 2):
                    free_non_person += 1

        if frame["frame_index"] in (41, 80, 102, 145) and model_name in ("yolo11s", "yolo11x", "yolo11s_ft", "yolo11x_ft"):
            qa_suffix = "" if image_source == "clean" else f"_{image_source}"
            render_vision_qa(
                img_path,
                roi_seats,
                seat_states,
                dets,
                title=f"{model_name} ({image_source}) v7-{len(roi_seats)}seats | #{frame['frame_index']:03d} {frame['timestamp']}",
                output_path=cleaned_dir / f"yolo_qa_v7_{frame['frame_index']:03d}_{model_name}{qa_suffix}.jpg",
            )

    vis["image_source"] = image_source
    vis["roi_version"] = roi_cfg.get("roi_version", "v7")
    vis["monitored_seats"] = len(roi_seats)
    vis["stage2_residual_fusion"] = use_residual
    vis_path.write_text(json.dumps(vis, ensure_ascii=False), encoding="utf-8")
    return {
        "model_name": model_name,
        "avg_ms_per_frame": vis.get("avg_ms_per_frame"),
        "state_counts": {str(k): v for k, v in sorted(state_counter.items())},
        "items_only_seat_frames": state_counter[2],
        "checked_in_person_recall_proxy": round(checked_in_person_detected / max(1, checked_in_total), 4),
        "free_non_person_rate_proxy": round(free_non_person / max(1, free_total), 4),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Run or remap yolo11 n/s/m/l/x + fine-tuned models on 175 C200 frames.")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--no-tiles", action="store_true")
    parser.add_argument("--no-residual", action="store_true", help="Disable Stage-2 fixed-camera residual fusion.")
    parser.add_argument("--remap-only", action="store_true", help="Remap saved raw detections onto current ROI + Stage-2 residuals.")
    parser.add_argument("--device", type=str, default=None, help="Inference device override (e.g. 0, mps, cpu).")
    parser.add_argument(
        "--image-source",
        choices=list(IMAGE_SOURCE_DIRS.keys()),
        default="clean",
        help="Input frame version: clean (pic_clean) or ai_restore (pic_clean_ai_restore).",
    )
    args = parser.parse_args()

    cleaned_dir = root / "data/cleaned"
    weights_dir = root / "test_yolo/weights"
    image_source = args.image_source

    if args.models is None:
        if args.remap_only:
            args.models = [
                m for m in ALL_YOLO11_MODELS if (cleaned_dir / vision_output_filename(m, image_source)).exists()
            ]
        else:
            args.models = [m for m in ALL_YOLO11_MODELS if (weights_dir / f"{m}.pt").exists()] or list(BASELINE_YOLO11_MODELS)

    raw_manifest = json.loads((cleaned_dir / "c200_frames_manifest.json").read_text(encoding="utf-8"))
    manifest = resolve_source_manifest(raw_manifest, image_source)
    roi_cfg = json.loads((cleaned_dir / "c200_roi_config.json").read_text(encoding="utf-8"))
    booking_adapter = C200ReplayBookingAdapter.from_cleaned_dir(cleaned_dir)
    residual_ctx = FixedCameraResidualContext(manifest, roi_cfg["seats"], root)

    report_name = (
        "c200_yolo_baseline_report.json"
        if image_source == "clean"
        else f"c200_yolo_baseline_report_{image_source}.json"
    )
    report_path = cleaned_dir / report_name
    report: dict[str, Any] = {}
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            report = {}

    if args.remap_only:
        for model_name in args.models:
            summary = remap_existing_model(
                model_name=model_name,
                manifest=manifest,
                roi_cfg=roi_cfg,
                booking_adapter=booking_adapter,
                repo_root=root,
                cleaned_dir=cleaned_dir,
                residual_ctx=residual_ctx,
                use_residual=not args.no_residual,
                image_source=image_source,
            )
            report[model_name] = summary
            print(f"Remapped {model_name} ({image_source}): {json.dumps(summary, ensure_ascii=False)}")
    else:
        import torch

        device = args.device or (
            "0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        for model_name in args.models:
            wpath = weights_dir / f"{model_name}.pt"
            if not wpath.exists():
                raise FileNotFoundError(f"Missing weights: {wpath}")
            summary = run_model_baseline(
                model_name=model_name,
                weights_path=wpath,
                manifest=manifest,
                roi_cfg=roi_cfg,
                booking_adapter=booking_adapter,
                repo_root=root,
                cleaned_dir=cleaned_dir,
                imgsz=args.imgsz,
                device=device,
                use_tiles=not args.no_tiles,
                use_residual=not args.no_residual,
                residual_ctx=residual_ctx,
                image_source=image_source,
            )
            report[model_name] = summary
            print(f"Finished {model_name} ({image_source}): {json.dumps(summary, ensure_ascii=False)}")

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== ALL MODELS SUMMARY ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
