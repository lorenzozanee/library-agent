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

ALL_YOLO11_MODELS = ("yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x")

PERSON_CLASS_ID = 0
ITEM_CLASS_IDS = {
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    28: "suitcase",
    39: "bottle",
    41: "cup",
    63: "laptop",
    64: "mouse",
    66: "keyboard",
    67: "cell phone",
    73: "book",
}

# Multi-scale overlapping high-res tiles covering left edge (101/102/104), mid-far Tables 3-6,
# ultra-far Tables 1-3 (025-054), and right far Clusters 1-5 (003-018) without altering pixels.
# Format: (x1, y1, x2, y2, imgsz, conf)
HIGHRES_TILES = (
    (0, 180, 630, 680, 768, 0.14),   # Left edge (101/102/104) + Tables 6-7
    (240, 0, 670, 210, 960, 0.12),   # Left Tables 3, 4, 5
    (370, 0, 668, 68, 960, 0.10),    # Left ultra-far Tables 1, 2, 3-north (025-054)
    (675, 0, 980, 240, 896, 0.13),   # Right Clusters 1-5 (003-018)
)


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


def map_detections_to_seats(
    detections: list[dict[str, Any]],
    roi_seats: dict[str, dict[str, Any]],
    person_conf: float = 0.14,
    far_person_conf: float = 0.10,
    item_conf: float = 0.18,
) -> dict[str, dict[str, Any]]:
    """Map YOLO detections to overlapping multi-polygon seat ROIs (0/1/2).

    Improvements (v3):
    - Uses composite `person_polys` (desk + chair + head/torso) and `desk_polys`.
    - Supports 3 anchor modes:
      * `upper` (behind glass divider / high partition): 0.28*h / 0.44*h
      * `lower` (back-facing exposed seats): 0.56*h / 0.72*h (prevents stealing north-row heads)
      * `center` (standard exposed): 0.46*h / 0.62*h
    - Uses lower `far_person_conf` (0.10) strictly for far-field seats (`depth_rank <= 38`).
    - Enforces PARTIAL `person_only` (only 0 or 1, never 2).
    """
    seat_order = sorted(
        roi_seats.values(),
        key=lambda s: (-int(s["depth_rank"]), s["seat_id"]),
    )
    person_poly_map = {
        s["seat_id"]: [np.array(p, dtype=np.int32) for p in s.get("person_polys", [s["seat_poly"]])]
        for s in seat_order
    }
    desk_poly_map = {
        s["seat_id"]: [
            np.array(p, dtype=np.int32)
            for p in (s.get("desk_polys") or ([s["desk_poly"]] if s.get("desk_poly") else []))
        ]
        for s in seat_order
    }

    persons = [d for d in detections if d["category"] == "person" and d["conf"] >= min(person_conf, far_person_conf)]
    items = [d for d in detections if d["category"] == "personal_item" and d["conf"] >= item_conf]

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
            min_conf = far_person_conf if int(s["depth_rank"]) <= 38 else person_conf
            if p["conf"] < min_conf:
                continue
            polys = person_poly_map[sid]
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
            if not primary_hit and not (secondary_hit and overlap >= 0.22) and overlap < 0.45:
                continue

            score = (1.25 if primary_hit else 0.0) + (0.4 if secondary_hit else 0.0) + overlap
            if score > best_score:
                best_score = score
                best_seat_id = sid

        if best_seat_id is not None:
            assigned_person_per_seat[best_seat_id].append(p)

    assigned_items_per_seat: dict[str, list[dict[str, Any]]] = {s["seat_id"]: [] for s in seat_order}
    for it in items:
        x1, y1, x2, y2 = it["bbox"]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        best_sid: str | None = None
        best_score = 0.0
        for s in seat_order:
            sid = s["seat_id"]
            dpolys = desk_poly_map[sid]
            if s["person_only"] or not dpolys:
                continue
            in_desk = _point_in_any_poly(cx, cy, dpolys)
            ov = _bbox_polys_overlap_ratio(it["bbox"], dpolys)
            if in_desk or ov >= 0.25:
                score = (1.0 if in_desk else 0.0) + ov
                if score > best_score:
                    best_score = score
                    best_sid = sid
        if best_sid is not None:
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
    closing night F175) to cover two objective COCO-YOLO11 boundaries:
    1) Pillar-backed high-partition peeking heads (`head_poly` + `head_ref_poly`,
       e.g., LC2-E-013 / LC2-E-021) where a bowed reader shows only a 10-20px
       crown of dark hair above the blue partition.
    2) Unoccluded exposed desktops (`anchor_mode == 'lower'`, `depth_rank >= 50`)
       where non-COCO items (flat iPads, notebooks, pencil cases, folded coats)
       sit on bare white wood desks, with detected person bboxes masked out.
    """

    def __init__(self, manifest: dict[str, Any], roi_seats: dict[str, dict[str, Any]], repo_root: Path) -> None:
        frames = manifest["frames"]
        ref_indices = [0, len(frames) - 1]
        self._bgs_lab: list[np.ndarray] = []
        self._bg_night_gray: np.ndarray | None = None
        for idx in ref_indices:
            cf = Path(frames[idx]["clean_file"])
            img = cv2.imread(str(cf if cf.is_absolute() else (repo_root / cf)))
            if img is None:
                continue
            self._bgs_lab.append(cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32))
            if idx == len(frames) - 1:
                self._bg_night_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

        self._head_specs: dict[str, tuple[np.ndarray, np.ndarray, float, float]] = {}
        self._desk_inner_masks: dict[str, np.ndarray] = {}

        for sid, spec in roi_seats.items():
            # 1) Pillar-backed high-partition head-crown masks
            if (
                spec.get("person_only")
                and spec.get("head_poly")
                and spec.get("head_ref_poly")
                and self._bg_night_gray is not None
            ):
                hm = np.zeros((720, 1280), dtype=np.uint8)
                rm = np.zeros((720, 1280), dtype=np.uint8)
                cv2.fillPoly(hm, [np.array(spec["head_poly"], dtype=np.int32)], 255)
                cv2.fillPoly(rm, [np.array(spec["head_ref_poly"], dtype=np.int32)], 255)
                h_bool, r_bool = hm > 0, rm > 0
                bg_ref_l = float(np.median(self._bg_night_gray[r_bool]))
                thr = 0.11 if int(spec.get("depth_rank", 0)) < 60 else 0.36
                self._head_specs[sid] = (h_bool, r_bool, bg_ref_l, thr)

            # 2) Exposed lower-anchor inner desktop masks (FULL, depth_rank >= 50)
            if (
                not spec.get("person_only")
                and spec.get("anchor_mode") == "lower"
                and int(spec.get("depth_rank", 0)) >= 50
                and spec.get("desk_polys")
            ):
                dm = np.zeros((720, 1280), dtype=np.uint8)
                cv2.fillPoly(dm, [np.array(spec["desk_polys"][0], dtype=np.int32)], 255)
                ys, _ = np.where(dm > 0)
                if len(ys) > 0:
                    k = max(3, min(11, int((ys.max() - ys.min()) * 0.22) | 1))
                    inner = cv2.erode(dm, np.ones((k, k), np.uint8), iterations=1)
                    self._desk_inner_masks[sid] = (inner > 0) if inner.sum() >= 30 * 255 else (dm > 0)

    def refine_seat_states(
        self,
        img_bgr: np.ndarray,
        detections: list[dict[str, Any]],
        seat_states: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        if not self._bgs_lab or self._bg_night_gray is None:
            return seat_states

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        # (A) Pillar-backed head-crown presence rescue (0 -> 1)
        for sid, (h_bool, r_bool, bg_ref_l, thr) in self._head_specs.items():
            st = seat_states.get(sid)
            if not st or st["vision_state"] != VisionState.EMPTY.value:
                continue
            gain = float(np.median(gray[r_bool])) / max(1.0, bg_ref_l)
            drop = (self._bg_night_gray[h_bool] * gain) - gray[h_bool]
            frac = float(np.mean(drop > 42.0))
            if frac >= thr:
                conf = round(min(0.88, 0.55 + (frac - thr) * 1.2), 4)
                seat_states[sid] = {
                    "vision_state": VisionState.OCCUPIED.value,
                    "confidence": conf,
                    "person_count": 1,
                    "item_labels": ["head_crown_residual"],
                }

        # (B) Person-masked exposed-desk residual rescue for non-COCO items (0 -> 2)
        pmask = np.zeros((720, 1280), dtype=np.uint8)
        for d in detections:
            if d["category"] == "person" and d["conf"] >= 0.14:
                x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
                cv2.rectangle(pmask, (max(0, x1 - 4), max(0, y1 - 4)), (min(1279, x2 + 4), min(719, y2 + 4)), 255, -1)

        for sid, inner_bool in self._desk_inner_masks.items():
            st = seat_states.get(sid)
            if not st or st["vision_state"] != VisionState.EMPTY.value:
                continue
            clean_mask = inner_bool & (pmask == 0)
            if int(clean_mask.sum()) < 30:
                continue
            best_fg = 1.0
            for bg_lab in self._bgs_lab:
                l_cur = lab[:, :, 0][clean_mask]
                l_bg = bg_lab[:, :, 0][clean_mask]
                shift = float(np.percentile(l_cur, 85) - np.percentile(l_bg, 85))
                dark_drop = (l_bg + shift) - l_cur
                c_diff = np.hypot(
                    lab[:, :, 1][clean_mask] - bg_lab[:, :, 1][clean_mask],
                    lab[:, :, 2][clean_mask] - bg_lab[:, :, 2][clean_mask],
                )
                fg = float(np.mean((dark_drop > 38.0) | (c_diff > 22.0)))
                if fg < best_fg:
                    best_fg = fg
            if best_fg >= 0.24:
                conf = round(min(0.86, 0.58 + (best_fg - 0.24) * 1.1), 4)
                seat_states[sid] = {
                    "vision_state": VisionState.ITEMS_ONLY.value,
                    "confidence": conf,
                    "person_count": 0,
                    "item_labels": ["desktop_item_residual"],
                }

        return seat_states


def _extract_preds(preds_obj: Any, ox: int = 0, oy: int = 0) -> list[dict[str, Any]]:
    dets: list[dict[str, Any]] = []
    if preds_obj.boxes is None or len(preds_obj.boxes) == 0:
        return dets
    xyxy = preds_obj.boxes.xyxy.cpu().numpy()
    confs = preds_obj.boxes.conf.cpu().numpy()
    clss = preds_obj.boxes.cls.cpu().numpy().astype(int)
    for box, cf, cl in zip(xyxy, confs, clss):
        if cl == PERSON_CLASS_ID:
            cat, lbl = "person", "person"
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
    residual_ctx: FixedCameraResidualContext | None = None,
) -> dict[str, Any]:
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    roi_seats = roi_cfg["seats"]
    if residual_ctx is None:
        residual_ctx = FixedCameraResidualContext(manifest, roi_seats, repo_root)
    target_classes = [PERSON_CLASS_ID, *ITEM_CLASS_IDS.keys()]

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
        dets = _extract_preds(full_pred, 0, 0)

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
                dets.extend(_extract_preds(tile_pred, tx1, ty1))
            dets = _merge_detections_nms(dets, iou_thresh=0.50)

        seat_states = map_detections_to_seats(dets, roi_seats)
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

        if frame["frame_index"] in (41, 80, 102, 145) and model_name in ("yolo11s", "yolo11x"):
            render_vision_qa(
                img_path,
                roi_seats,
                seat_states,
                dets,
                title=f"{model_name} v5-105seats | #{frame['frame_index']:03d} {frame['timestamp']}",
                output_path=cleaned_dir / f"yolo_qa_v5_{frame['frame_index']:03d}_{model_name}.jpg",
            )

    elapsed = time.perf_counter() - t0
    out_payload = {
        "model_name": model_name,
        "weights": weights_path.name,
        "imgsz": imgsz,
        "use_tiles": use_tiles,
        "device": device,
        "roi_version": roi_cfg.get("roi_version", "v2"),
        "total_frames": len(frames_out),
        "monitored_seats": len(roi_seats),
        "elapsed_sec": round(elapsed, 2),
        "avg_ms_per_frame": round((elapsed / max(1, len(frames_out))) * 1000, 1),
        "frames": frames_out,
    }
    (cleaned_dir / f"c200_vision_{model_name}.json").write_text(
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
) -> dict[str, Any]:
    """Re-map saved raw YOLO detections onto updated ROI + Stage-2 fixed-camera residuals."""
    vis_path = cleaned_dir / f"c200_vision_{model_name}.json"
    vis = json.loads(vis_path.read_text(encoding="utf-8"))
    roi_seats = roi_cfg["seats"]
    state_counter: Counter[int] = Counter()
    checked_in_total = checked_in_person_detected = 0
    free_total = free_non_person = 0

    for frame in vis["frames"]:
        cf = Path(frame["clean_file"])
        img_path = cf if cf.is_absolute() else (repo_root / cf)
        img_bgr = cv2.imread(str(img_path))
        dets = frame["detections"]
        seat_states = map_detections_to_seats(dets, roi_seats)
        if img_bgr is not None:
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

        if frame["frame_index"] in (41, 80, 102, 145) and model_name in ("yolo11s", "yolo11x"):
            render_vision_qa(
                img_path,
                roi_seats,
                seat_states,
                dets,
                title=f"{model_name} v5-105seats | #{frame['frame_index']:03d} {frame['timestamp']}",
                output_path=cleaned_dir / f"yolo_qa_v5_{frame['frame_index']:03d}_{model_name}.jpg",
            )

    vis["roi_version"] = roi_cfg.get("roi_version", "v5")
    vis["monitored_seats"] = len(roi_seats)
    vis["stage2_residual_fusion"] = True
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
    parser = argparse.ArgumentParser(description="Run or remap yolo11 n/s/m/l/x on 175 C200 frames.")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--models", nargs="+", default=list(ALL_YOLO11_MODELS))
    parser.add_argument("--no-tiles", action="store_true")
    parser.add_argument("--remap-only", action="store_true", help="Remap saved raw detections onto current ROI + Stage-2 residuals.")
    args = parser.parse_args()

    cleaned_dir = root / "data/cleaned"
    weights_dir = root / "test_yolo/weights"

    manifest = json.loads((cleaned_dir / "c200_frames_manifest.json").read_text(encoding="utf-8"))
    roi_cfg = json.loads((cleaned_dir / "c200_roi_config.json").read_text(encoding="utf-8"))
    booking_adapter = C200ReplayBookingAdapter.from_cleaned_dir(cleaned_dir)
    residual_ctx = FixedCameraResidualContext(manifest, roi_cfg["seats"], root)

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
            )
            report[model_name] = summary
            print(f"Remapped {model_name}: {json.dumps(summary, ensure_ascii=False)}")
    else:
        import torch

        device = "mps" if torch.backends.mps.is_available() else "cpu"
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
                residual_ctx=residual_ctx,
            )
            report[model_name] = summary
            print(f"Finished {model_name}: {json.dumps(summary, ensure_ascii=False)}")
        print(f"Finished {model_name}: {json.dumps(summary, ensure_ascii=False)}")

    (cleaned_dir / "c200_yolo_baseline_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== ALL MODELS SUMMARY ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
