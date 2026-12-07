from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]

# 5 zoomed high-res regions covering all 105 monitored seats with clear readability for flash VLM
# Format: (name, x1, y1, x2, y2, scale, grid_step, seat_filter_hint)
ZOOM_REGIONS = (
    ("crop_1_left_near", 0, 155, 635, 705, 2.0, 50),
    ("crop_2_left_mid", 215, 30, 655, 260, 2.5, 40),
    ("crop_3_left_far", 365, 0, 668, 95, 4.0, 20),
    ("crop_4_right_near", 690, 42, 1265, 680, 2.0, 50),
    ("crop_5_right_far", 685, 0, 880, 95, 4.0, 20),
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
            cv2.line(img, (lx, 0), (lx, h - 1), (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(
                img, str(ox), (lx + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2
            )
            cv2.putText(
                img, str(ox), (lx + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 160), 1
            )
    first_y = ((y1 + step - 1) // step) * step
    for oy in range(first_y, y2, step):
        ly = int(round((oy - y1) * scale))
        if 0 <= ly < h:
            cv2.line(img, (0, ly), (w - 1, ly), (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(
                img, str(oy), (3, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2
            )
            cv2.putText(
                img, str(oy), (3, ly - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 160), 1
            )


def _poly_in_rect(poly: list[list[int]], x1: int, y1: int, x2: int, y2: int) -> bool:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return not (max(xs) < x1 or min(xs) > x2 or max(ys) < y1 or min(ys) > y2)


def _render_roi_crop(
    img: np.ndarray,
    roi_seats: dict[str, dict[str, Any]],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    scale: float,
    grid_step: int,
    out_path: Path,
) -> list[str]:
    crop = img[y1:y2, x1:x2]
    zoomed = cv2.resize(
        crop, (int(round((x2 - x1) * scale)), int(round((y2 - y1) * scale))), interpolation=cv2.INTER_CUBIC
    )
    _draw_pixel_grid(zoomed, x1, y1, x2, y2, scale, grid_step)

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
            cv2.polylines(zoomed, [to_local(spec["desk_polys"][0])], True, (255, 255, 0), 2)
            if len(spec["desk_polys"]) > 1:
                cv2.polylines(zoomed, [to_local(spec["desk_polys"][1])], True, (255, 165, 0), 1)
            pts = to_local(spec["desk_polys"][0])
            tag, col = sid.split("-")[-1], (0, 255, 255)
        else:
            pts = to_local(spec["person_polys"][0])
            cv2.polylines(zoomed, [pts], True, (0, 175, 255), 2)
            if spec.get("head_poly"):
                cv2.polylines(zoomed, [to_local(spec["head_poly"])], True, (255, 0, 255), 1)
            tag, col = f"{sid.split('-')[-1]}P", (0, 215, 255)

        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        cv2.putText(zoomed, tag, (cx - 14, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3)
        cv2.putText(zoomed, tag, (cx - 14, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1)

    cv2.imwrite(str(out_path), zoomed, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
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

    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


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
    for name, x1, y1, x2, y2, scale, gstep in ZOOM_REGIONS:
        covered = _render_roi_crop(img, roi_seats, x1, y1, x2, y2, scale, gstep, work_dir / f"{name}.jpg")
        region_meta[name] = covered

    _render_proposals_overlay(img, proposals, work_dir / "proposals_full.jpg")
    _render_proposals_overlay(img, proposals, work_dir / "proposals_left.jpg", (0, 0, 670, 710), 1.6)
    _render_proposals_overlay(img, proposals, work_dir / "proposals_right.jpg", (680, 0, 1275, 690), 1.6)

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
        "proposal_count": len(proposals),
        "proposals": proposals,
        "work_dir": str(work_dir),
    }
    (work_dir / "kit.json").write_text(json.dumps(kit, ensure_ascii=False, indent=2), encoding="utf-8")
    return kit


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare zoomed ROI + YOLO11 proposal kit for one frame.")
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
                "monitored_seat_count": kit["monitored_seat_count"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
