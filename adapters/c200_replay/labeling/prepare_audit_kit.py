from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from adapters.c200_replay.labeling._io import atomic_imwrite, atomic_write_text, sha256_file
from adapters.c200_replay.labeling.prepare_frame_kit import (
    ZOOM_REGIONS,
    _add_banner,
    _draw_pixel_grid,
    _poly_in_rect,
    _render_proposals_overlay,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_yolo_boxes(label_path: Path, img_w: int, img_h: int) -> list[dict[str, Any]]:
    boxes: list[dict[str, Any]] = []
    if not label_path.exists():
        return boxes
    for idx, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines()):
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        xc, yc, bw, bh = [float(x) for x in parts[1:]]
        x1 = max(0.0, (xc - bw * 0.5) * img_w)
        y1 = max(0.0, (yc - bh * 0.5) * img_h)
        x2 = min(float(img_w), (xc + bw * 0.5) * img_w)
        y2 = min(float(img_h), (yc + bh * 0.5) * img_h)
        boxes.append(
            {
                "id": idx,
                "cls": cls_id,
                "cls_name": "person" if cls_id == 0 else "personal_item",
                "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            }
        )
    return boxes


def _render_audit_crop(
    img: np.ndarray,
    empty_ref_img: np.ndarray | None,
    roi_seats: dict[str, dict[str, Any]],
    draft_seat_states: dict[str, int],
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

    st_colors = {0: (190, 190, 190), 1: (60, 240, 70), 2: (0, 185, 255)}
    covered_seats: list[str] = []
    for sid, spec in sorted(roi_seats.items()):
        primary = spec["desk_polys"][0] if spec.get("desk_polys") else spec["person_polys"][0]
        if not _poly_in_rect(primary, x1, y1, x2, y2):
            continue
        covered_seats.append(sid)
        st = int(draft_seat_states.get(sid, 0))
        col = st_colors[st]
        is_partial = bool(spec.get("person_only"))

        def to_local(poly: list[list[int]]) -> np.ndarray:
            arr = np.array(poly, dtype=np.float32)
            arr[:, 0] = (arr[:, 0] - x1) * scale
            arr[:, 1] = (arr[:, 1] - y1) * scale
            return np.round(arr).astype(np.int32)

        if not is_partial and spec.get("desk_polys"):
            cv2.polylines(annotated, [to_local(spec["desk_polys"][0])], True, col, 1)
            if len(spec["desk_polys"]) > 1:
                cv2.polylines(annotated, [to_local(spec["desk_polys"][1])], True, col, 1)
            pts = to_local(spec["desk_polys"][0])
        else:
            pts = to_local(spec["person_polys"][0])
            cv2.polylines(annotated, [pts], True, col, 1)
            if spec.get("head_poly"):
                cv2.polylines(annotated, [to_local(spec["head_poly"])], True, (255, 0, 255), 1)

        tag = f"{sid.split('-')[-1]}:{st}"
        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        cv2.putText(annotated, tag, (cx - 14, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 2)
        cv2.putText(annotated, tag, (cx - 14, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1)

    panels: list[np.ndarray] = []
    if empty_ref_img is not None:
        empty_clean = cv2.resize(empty_ref_img[y1:y2, x1:x2], (tw, th), interpolation=cv2.INTER_CUBIC)
        panels.append(_add_banner(empty_clean, "ROW 1: EMPTY ROOM REF (F175 - 0 PEOPLE, 0 ITEMS)", (45, 45, 90)))
    if three_row:
        panels.append(_add_banner(cur_clean, f"ROW {len(panels) + 1}: CURRENT FRAME CLEAN (NO LINES - spot EVERY real head/shoulder vs ROW 1!)", (30, 85, 30)))
    panels.append(_add_banner(annotated, f"ROW {len(panels) + 1}: DRAFT LABELS (gray=:0, green=:1, orange=:2) -- CATCH EVERY MISSED :0!", (80, 55, 20)))

    stacked = np.vstack(panels)
    atomic_imwrite(out_path, stacked, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return covered_seats


def prepare_audit_kit(frame_index: int, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    cleaned_dir = repo_root / "data/cleaned"
    labeled_dir = repo_root / "data/pic_clean_labeled"
    seat_gt_dir = labeled_dir / "seat_gt"
    gt_file = seat_gt_dir / f"frame_{frame_index:03d}.json"
    if not gt_file.exists():
        raise FileNotFoundError(f"Draft seat_gt not found yet: {gt_file}")

    rec = json.loads(gt_file.read_text(encoding="utf-8"))
    roi_cfg = json.loads((cleaned_dir / "c200_roi_config.json").read_text(encoding="utf-8"))
    roi_seats = roi_cfg["seats"]
    manifest = json.loads((cleaned_dir / "c200_frames_manifest.json").read_text(encoding="utf-8"))
    frames = manifest["frames"]

    src_img = repo_root / rec["clean_file"]
    img = cv2.imread(str(src_img))
    if img is None:
        raise FileNotFoundError(f"Missing frame image: {src_img}")
    img_h, img_w = img.shape[:2]

    ref_cf = Path(frames[-1]["clean_file"])
    empty_ref_img = cv2.imread(str(ref_cf if ref_cf.is_absolute() else (repo_root / ref_cf)))

    label_path = repo_root / rec["label_file"]
    source_gt_sha256 = sha256_file(gt_file)
    source_label_sha256 = sha256_file(label_path) if label_path.exists() else ""
    draft_boxes = _load_yolo_boxes(label_path, img_w, img_h)
    draft_seats = {sid: int(val) for sid, val in rec["seat_states"].items()}

    # Temporal consistency cue from adjacent frames (N-1, N+1) if available
    temporal_suspect_zeros: list[str] = []
    prev_p = seat_gt_dir / f"frame_{frame_index - 1:03d}.json"
    next_p = seat_gt_dir / f"frame_{frame_index + 1:03d}.json"
    if prev_p.exists() and next_p.exists():
        try:
            prev_s = json.loads(prev_p.read_text(encoding="utf-8"))["seat_states"]
            next_s = json.loads(next_p.read_text(encoding="utf-8"))["seat_states"]
            for sid, val in sorted(draft_seats.items()):
                if val == 0 and int(prev_s.get(sid, 0)) == 1 and int(next_s.get(sid, 0)) == 1:
                    temporal_suspect_zeros.append(sid)
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    audit_dir = labeled_dir / "_audit" / f"F{frame_index:03d}"
    audit_dir.mkdir(parents=True, exist_ok=True)

    region_meta: dict[str, list[str]] = {}
    for name, x1, y1, x2, y2, scale, gstep, three_row in ZOOM_REGIONS:
        covered = _render_audit_crop(
            img,
            empty_ref_img,
            roi_seats,
            draft_seats,
            x1,
            y1,
            x2,
            y2,
            scale,
            gstep,
            three_row,
            audit_dir / f"{name}.jpg",
        )
        region_meta[name] = covered

    _render_proposals_overlay(img, draft_boxes, audit_dir / "draft_boxes_left.jpg", (0, 0, 685, 710), 1.6)
    _render_proposals_overlay(img, draft_boxes, audit_dir / "draft_boxes_right.jpg", (665, 0, 1275, 690), 1.6)

    audit_kit = {
        "frame_index": frame_index,
        "timestamp": rec["timestamp"],
        "stem": rec["stem"],
        "clean_file": rec["clean_file"],
        "source_gt_sha256": source_gt_sha256,
        "source_label_sha256": source_label_sha256,
        "image_width": img_w,
        "image_height": img_h,
        "full_seats": sorted(sid for sid, s in roi_seats.items() if not s["person_only"]),
        "partial_seats": sorted(sid for sid, s in roi_seats.items() if s["person_only"]),
        "draft_seat_states": draft_seats,
        "draft_boxes": draft_boxes,
        "temporal_suspect_zeros": temporal_suspect_zeros,
        "existing_warnings": rec.get("warnings", {}),
        "regions": region_meta,
        "audit_dir": str(audit_dir),
    }
    atomic_write_text(audit_dir / "audit_kit.json", json.dumps(audit_kit, ensure_ascii=False, indent=2))
    return audit_kit


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Pro re-audit visual comparison kit for one labeled frame.")
    parser.add_argument("--frame", type=int, required=True)
    args = parser.parse_args()
    kit = prepare_audit_kit(args.frame)
    s = kit["draft_seat_states"]
    p25_78 = sum(1 for i in range(25, 79) if s.get(f"LC2-E-{i:03d}") == 1)
    print(
        json.dumps(
            {
                "frame_index": kit["frame_index"],
                "stem": kit["stem"],
                "audit_dir": kit["audit_dir"],
                "draft_1": sum(v == 1 for v in s.values()),
                "draft_025_078_1": p25_78,
                "draft_2": sum(v == 2 for v in s.values()),
                "draft_boxes": len(kit["draft_boxes"]),
                "temporal_suspect_zeros": kit["temporal_suspect_zeros"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
