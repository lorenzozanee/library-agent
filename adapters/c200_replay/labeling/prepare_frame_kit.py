from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from adapters.c200_replay.labeling._io import atomic_imwrite, atomic_write_text

REPO_ROOT = Path(__file__).resolve().parents[3]

# 5 zoomed high-res regions covering all 105 monitored seats.
# Far/mid regions (025-084 & 003-013) render a 3-row stacked comparison:
#   [Row 1] Empty-room reference (F175) clean (zero lines)
#   [Row 2] Current frame clean (zero lines blocking tiny 15px heads)
#   [Row 3] Current frame with thin 1px ROI outlines, seat IDs & pixel coordinate grid
# Near regions (085-108 & 013-024) render a 2-row comparison:
#   [Row 1] Empty-room reference (F175) clean
#   [Row 2] Current frame with thin 1px ROI outlines, seat IDs & pixel coordinate grid
# Format: (name, x1, y1, x2, y2, scale, grid_step, three_row)
ZOOM_REGIONS = (
    ("crop_1_left_near", 0, 155, 635, 705, 1.8, 50, False),
    ("crop_2_left_mid", 215, 30, 655, 255, 2.5, 40, True),
    ("crop_3_left_far", 365, 0, 668, 95, 4.0, 20, True),
    ("crop_4_right_near", 690, 42, 1265, 680, 1.8, 50, False),
    ("crop_5_right_far", 685, 0, 920, 95, 4.0, 20, True),
)


def _draw_pixel_grid(
    img: np.ndarray, x1: int, y1: int, x2: int, y2: int, scale: float, step: int
) -> None:
    """Draw subtle original-image pixel coordinate grid lines and edge labels."""
    h, w = img.shape[:2]
    first_x = ((x1 + step - 1) // step) * step
    for ox in range(first_x, x2, step):
        lx = int(round((ox - x1) * scale))
        if 0 <= lx < w:
            cv2.line(img, (lx, 0), (lx, h - 1), (190, 190, 190), 1, cv2.LINE_AA)
            cv2.putText(img, str(ox), (lx + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2)
            cv2.putText(img, str(ox), (lx + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 160), 1)
    first_y = ((y1 + step - 1) // step) * step
    for oy in range(first_y, y2, step):
        ly = int(round((oy - y1) * scale))
        if 0 <= ly < h:
            cv2.line(img, (0, ly), (w - 1, ly), (190, 190, 190), 1, cv2.LINE_AA)
            cv2.putText(img, str(oy), (3, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2)
            cv2.putText(img, str(oy), (3, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 160), 1)


def _poly_in_rect(poly: list[list[int]], x1: int, y1: int, x2: int, y2: int) -> bool:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return not (max(xs) <= x1 or min(xs) >= x2 or max(ys) <= y1 or min(ys) >= y2)


def _add_banner(tile: np.ndarray, text: str, bg_bgr: tuple[int, int, int]) -> np.ndarray:
    h, w = tile.shape[:2]
    bar = np.full((22, w, 3), bg_bgr, dtype=np.uint8)
    cv2.putText(bar, text, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, tile])


def _render_roi_crop(
    img: np.ndarray,
    empty_ref_img: np.ndarray | None,
    roi_seats: dict[str, dict[str, Any]],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    scale: float,
    grid_step: int,
    three_row: bool,
    out_path: Path,
) -> list[str]:
    tw = int(round((x2 - x1) * scale))
    th = int(round((y2 - y1) * scale))
    cur_clean = cv2.resize(img[y1:y2, x1:x2], (tw, th), interpolation=cv2.INTER_CUBIC)
    annotated = cur_clean.copy()
    _draw_pixel_grid(annotated, x1, y1, x2, y2, scale, grid_step)

    covered_seats: list[str] = []
    for sid, spec in sorted(roi_seats.items()):
        primary = spec["desk_polys"][0] if spec.get("desk_polys") else spec["person_polys"][0]
        if not _poly_in_rect(primary, x1, y1, x2, y2):
            continue
        covered_seats.append(sid)
        is_partial = bool(spec.get("person_only"))

        def to_local(poly: list[list[int]]) -> np.ndarray:
            arr = np.array(poly, dtype=np.float32)
            arr[:, 0] = (arr[:, 0] - x1) * scale
            arr[:, 1] = (arr[:, 1] - y1) * scale
            return np.round(arr).astype(np.int32)

        if not is_partial and spec.get("desk_polys"):
            cv2.polylines(annotated, [to_local(spec["desk_polys"][0])], True, (255, 255, 0), 1)
            if len(spec["desk_polys"]) > 1:
                cv2.polylines(annotated, [to_local(spec["desk_polys"][1])], True, (255, 165, 0), 1)
            pts = to_local(spec["desk_polys"][0])
            tag, col = sid.split("-")[-1], (0, 255, 255)
        else:
            pts = to_local(spec["person_polys"][0])
            cv2.polylines(annotated, [pts], True, (0, 175, 255), 1)
            if spec.get("head_poly"):
                cv2.polylines(annotated, [to_local(spec["head_poly"])], True, (255, 0, 255), 1)
            tag, col = f"{sid.split('-')[-1]}P", (0, 215, 255)

        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        cv2.putText(annotated, tag, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2)
        cv2.putText(annotated, tag, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)

    panels: list[np.ndarray] = []
    if empty_ref_img is not None:
        empty_clean = cv2.resize(empty_ref_img[y1:y2, x1:x2], (tw, th), interpolation=cv2.INTER_CUBIC)
        panels.append(_add_banner(empty_clean, "EMPTY ROOM REF (F175 - 0 PEOPLE, 0 ITEMS) -- Compare directly below!", (45, 45, 90)))
    if three_row:
        panels.append(_add_banner(cur_clean, "CURRENT FRAME CLEAN (NO LINES - inspect every head/shoulder vs EMPTY above!)", (30, 85, 30)))
    panels.append(_add_banner(annotated, "CURRENT FRAME + THIN ROI & PIXEL GRID (read seat IDs & [x1,y1,x2,y2] here)", (80, 55, 20)))

    stacked = np.vstack(panels)
    atomic_imwrite(out_path, stacked, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return covered_seats


def _render_proposals_overlay(
    img: np.ndarray,
    proposals: list[dict[str, Any]],
    out_path: Path,
    crop_box: tuple[int, int, int, int] | None = None,
    scale: float = 1.0,
) -> None:
    if crop_box is None:
        x1, y1, x2, y2 = 0, 0, img.shape[1], img.shape[0]
        canvas = img.copy()
    else:
        x1, y1, x2, y2 = crop_box
        canvas = cv2.resize(
            img[y1:y2, x1:x2],
            (int(round((x2 - x1) * scale)), int(round((y2 - y1) * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        _draw_pixel_grid(canvas, x1, y1, x2, y2, scale, 50)

    for p in proposals:
        bx1, by1, bx2, by2 = p["bbox"]
        if bx2 < x1 or bx1 > x2 or by2 < y1 or by1 > y2:
            continue
        lx1 = int(round((bx1 - x1) * scale))
        ly1 = int(round((by1 - y1) * scale))
        lx2 = int(round((bx2 - x1) * scale))
        ly2 = int(round((by2 - y1) * scale))
        col = (40, 230, 60) if p["cls"] == 0 else (0, 175, 255)
        cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), col, 2)
        tag = f"#{p['id']}:{'P' if p['cls'] == 0 else 'I'}"
        ty = max(14, ly1 - 3)
        cv2.putText(canvas, tag, (lx1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3)
        cv2.putText(canvas, tag, (lx1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1)

    atomic_imwrite(out_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def _compute_empty_change_cues(
    img: np.ndarray, empty_ref: np.ndarray, roi_seats: dict[str, dict[str, Any]]
) -> list[str]:
    """Unsupervised visual attention cue: list seats whose pixels differ notably from empty F175."""
    h, w = img.shape[:2]
    cur_lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(empty_ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    changed: list[str] = []
    for sid, spec in sorted(roi_seats.items()):
        mask = np.zeros((h, w), dtype=np.uint8)
        polys = spec["person_polys"] if spec.get("person_only") else (spec.get("desk_polys") or spec["person_polys"])
        for poly in polys[:1]:
            cv2.fillPoly(mask, [np.array(poly, dtype=np.int32)], 255)
        m = mask > 0
        if int(m.sum()) < 20:
            continue
        l_cur, l_ref = cur_lab[:, :, 0][m], ref_lab[:, :, 0][m]
        shift = float(np.median(l_cur) - np.median(l_ref))
        ldiff = np.abs((l_cur - shift) - l_ref)
        cdiff = np.hypot(cur_lab[:, :, 1][m] - ref_lab[:, :, 1][m], cur_lab[:, :, 2][m] - ref_lab[:, :, 2][m])
        frac = float(np.mean((ldiff > 28.0) | (cdiff > 18.0)))
        if frac >= 0.16:
            changed.append(sid)
    return changed


def prepare_frame_kit(frame_index: int, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    cleaned_dir = repo_root / "data/cleaned"
    roi_cfg = json.loads((cleaned_dir / "c200_roi_config.json").read_text(encoding="utf-8"))
    roi_seats = roi_cfg["seats"]
    vis_x = json.loads((cleaned_dir / "c200_vision_yolo11x.json").read_text(encoding="utf-8"))
    frames = vis_x["frames"]
    if frame_index < 1 or frame_index > len(frames):
        raise ValueError(f"frame_index {frame_index} out of range 1..{len(frames)}")

    frame = frames[frame_index - 1]
    cf = Path(frame["clean_file"])
    img_path = cf if cf.is_absolute() else (repo_root / cf)
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Missing frame image: {img_path}")

    # Load guaranteed-empty closing frame (F175) as visual side-by-side reference
    ref_cf = Path(frames[-1]["clean_file"])
    ref_path = ref_cf if ref_cf.is_absolute() else (repo_root / ref_cf)
    empty_ref_img = cv2.imread(str(ref_path))

    work_dir = repo_root / "data/pic_clean_labeled/_work" / f"F{frame_index:03d}"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Convert yolo11x raw detections into 2-class YOLO11 proposals (0=person, 1=personal_item)
    proposals: list[dict[str, Any]] = []
    for idx, det in enumerate(frame.get("detections", [])):
        cls_id = 0 if det["category"] == "person" else 1
        proposals.append(
            {
                "id": idx,
                "cls": cls_id,
                "cls_name": "person" if cls_id == 0 else "personal_item",
                "orig_label": det.get("label", ""),
                "conf": det["conf"],
                "bbox": det["bbox"],
            }
        )

    region_meta: dict[str, list[str]] = {}
    for name, x1, y1, x2, y2, scale, gstep, three_row in ZOOM_REGIONS:
        covered = _render_roi_crop(
            img, empty_ref_img, roi_seats, x1, y1, x2, y2, scale, gstep, three_row, work_dir / f"{name}.jpg"
        )
        region_meta[name] = covered

    _render_proposals_overlay(img, proposals, work_dir / "proposals_full.jpg")
    _render_proposals_overlay(img, proposals, work_dir / "proposals_left.jpg", (0, 0, 685, 710), 1.6)
    _render_proposals_overlay(img, proposals, work_dir / "proposals_right.jpg", (665, 0, 1275, 690), 1.6)

    changed_cues = _compute_empty_change_cues(img, empty_ref_img, roi_seats) if empty_ref_img is not None else []
    seat_meta = {
        sid: {"coverage": spec["vision_coverage"], "person_only": bool(spec["person_only"])}
        for sid, spec in sorted(roi_seats.items())
    }
    kit = {
        "frame_index": frame_index,
        "timestamp": frame["timestamp"],
        "stem": img_path.stem,
        "clean_file": frame["clean_file"],
        "image_width": int(img.shape[1]),
        "image_height": int(img.shape[0]),
        "monitored_seat_count": len(roi_seats),
        "partial_seats": sorted(sid for sid, m in seat_meta.items() if m["person_only"]),
        "full_seats": sorted(sid for sid, m in seat_meta.items() if not m["person_only"]),
        "regions": region_meta,
        "visually_changed_vs_empty_cues": changed_cues,
        "proposal_count": len(proposals),
        "proposals": proposals,
        "work_dir": str(work_dir),
    }
    atomic_write_text(work_dir / "kit.json", json.dumps(kit, ensure_ascii=False, indent=2))
    return kit


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare zoomed Empty-vs-Current ROI + YOLO11 proposal kit for one frame.")
    parser.add_argument("--frame", type=int, required=True, help="1-based frame index (1..175)")
    args = parser.parse_args()
    kit = prepare_frame_kit(args.frame)
    print(
        json.dumps(
            {
                "frame_index": kit["frame_index"],
                "stem": kit["stem"],
                "work_dir": kit["work_dir"],
                "proposal_count": kit["proposal_count"],
                "changed_cue_count": len(kit["visually_changed_vs_empty_cues"]),
                "monitored_seat_count": kit["monitored_seat_count"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
