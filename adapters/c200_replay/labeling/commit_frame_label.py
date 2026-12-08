from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from adapters.c200_replay.labeling._io import (
    atomic_copy_file,
    atomic_imwrite,
    atomic_write_text,
    validate_and_clamp_bbox,
)
from adapters.c200_replay.run_yolo_baseline import _bbox_polys_overlap_ratio, _box_iou

REPO_ROOT = Path(__file__).resolve().parents[3]


def _dedup_boxes(boxes: list[dict[str, Any]], iou_thr: float = 0.65) -> tuple[list[dict[str, Any]], int]:
    kept: list[dict[str, Any]] = []
    dropped = 0
    for b in boxes:
        if any(k["cls"] == b["cls"] and _box_iou(k["bbox"], b["bbox"]) >= iou_thr for k in kept):
            dropped += 1
            continue
        kept.append(b)
    return kept, dropped


def commit_frame_label(
    frame_index: int,
    decision_path: Path,
    repo_root: Path = REPO_ROOT,
    force: bool = False,
) -> dict[str, Any]:
    cleaned_dir = repo_root / "data/cleaned"
    labeled_dir = repo_root / "data/pic_clean_labeled"
    work_dir = labeled_dir / "_work" / f"F{frame_index:03d}"
    gt_out = labeled_dir / "seat_gt" / f"frame_{frame_index:03d}.json"

    if gt_out.exists() and not force:
        existing_rec = json.loads(gt_out.read_text(encoding="utf-8"))
        if existing_rec.get("pro_audited") is True:
            raise RuntimeError(
                f"Frame {frame_index:03d} is already pro_audited=True; refusing draft overwrite (pass --force to override)."
            )

    kit = json.loads((work_dir / "kit.json").read_text(encoding="utf-8"))
    roi_cfg = json.loads((cleaned_dir / "c200_roi_config.json").read_text(encoding="utf-8"))
    roi_seats = roi_cfg["seats"]
    dec = json.loads(decision_path.read_text(encoding="utf-8"))
    if "frame_index" in dec and int(dec["frame_index"]) != frame_index:
        raise ValueError(f"decision frame_index={dec['frame_index']} != --frame {frame_index}")

    # 1) Validate 105-seat ground truth strictly
    raw_seats = dec.get("seat_states")
    if not isinstance(raw_seats, dict):
        raise ValueError("decision JSON must contain dict 'seat_states'")

    expected_sids = set(roi_seats.keys())
    provided_sids = set(raw_seats.keys())
    missing = sorted(expected_sids - provided_sids)
    extra = sorted(provided_sids - expected_sids)
    if missing:
        raise ValueError(f"Missing {len(missing)} monitored seats: {missing[:15]}")
    if extra:
        raise ValueError(f"Unknown non-monitored seats: {extra[:15]}")

    seat_gt: dict[str, int] = {}
    partial_sanitized: list[str] = []
    for sid in sorted(expected_sids):
        val = int(raw_seats[sid])
        if val not in (0, 1, 2):
            raise ValueError(f"Invalid seat state {val} for {sid}; must be 0, 1, or 2")
        if roi_seats[sid]["person_only"] and val == 2:
            partial_sanitized.append(sid)
            val = 0
        seat_gt[sid] = val

    # 2) Build final audited 2-class YOLO11 boxes (0=person, 1=personal_item)
    img_w = int(kit["image_width"])
    img_h = int(kit["image_height"])
    valid_ids = {int(p["id"]) for p in kit["proposals"]}
    drop_ids = {int(x) for x in dec.get("drop_proposal_ids", [])}
    reclass = {int(k): int(v) for k, v in (dec.get("reclass_proposals") or {}).items()}
    adjust = {int(k): v for k, v in (dec.get("adjust_proposals") or {}).items()}
    unknown_ids = sorted((drop_ids | set(reclass) | set(adjust)) - valid_ids)
    if unknown_ids:
        raise ValueError(f"Unknown proposal IDs in decision: {unknown_ids[:15]}")

    priority_boxes: list[dict[str, Any]] = []
    kept_boxes: list[dict[str, Any]] = []

    for idx, add in enumerate(dec.get("add_boxes", [])):
        cls_id = int(add["cls"])
        if cls_id not in (0, 1):
            raise ValueError(f"Invalid add_boxes[{idx}].cls={cls_id}; must be 0 or 1")
        clamped = validate_and_clamp_bbox(add["bbox"], img_w, img_h, f"add_boxes[{idx}]")
        priority_boxes.append({"cls": cls_id, "bbox": clamped, "source": f"add#{idx}"})

    for p in kit["proposals"]:
        pid = int(p["id"])
        if pid in drop_ids:
            continue
        cls_id = reclass.get(pid, int(p["cls"]))
        if cls_id not in (0, 1):
            raise ValueError(f"Invalid reclass {cls_id} for proposal {pid}")
        if pid in adjust:
            clamped = validate_and_clamp_bbox(adjust[pid], img_w, img_h, f"adjust_proposals[{pid}]")
            priority_boxes.append({"cls": cls_id, "bbox": clamped, "source": f"adj#{pid}"})
        else:
            clamped = validate_and_clamp_bbox(p["bbox"], img_w, img_h, f"proposal[{pid}]")
            kept_boxes.append({"cls": cls_id, "bbox": clamped, "source": f"prop#{pid}"})

    # Prioritize explicit additions & adjustments ahead of untouched proposals during NMS dedup
    final_boxes, dedup_dropped = _dedup_boxes(priority_boxes + kept_boxes, iou_thr=0.65)

    # 3) Write standard YOLO11 images/ + labels/ + visualized/ + seat_gt/ atomically
    images_dir = labeled_dir / "images"
    labels_dir = labeled_dir / "labels"
    vis_dir = labeled_dir / "visualized"
    seat_gt_dir = labeled_dir / "seat_gt"
    for d in (images_dir, labels_dir, vis_dir, seat_gt_dir):
        d.mkdir(parents=True, exist_ok=True)

    stem = kit["stem"]
    src_img = repo_root / kit["clean_file"]
    dst_img = images_dir / f"{stem}.jpg"
    if not dst_img.exists() or dst_img.stat().st_size != src_img.stat().st_size:
        atomic_copy_file(src_img, dst_img)

    yolo_lines: list[str] = []
    for b in final_boxes:
        x1, y1, x2, y2 = b["bbox"]
        xc = ((x1 + x2) * 0.5) / img_w
        yc = ((y1 + y2) * 0.5) / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        yolo_lines.append(f"{b['cls']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    label_path = labels_dir / f"{stem}.txt"
    atomic_write_text(label_path, "\n".join(yolo_lines) + ("\n" if yolo_lines else ""))

    # 4) Consistency cross-check: seats labeled 1 (person) without any overlapping person box
    person_boxes = [b["bbox"] for b in final_boxes if b["cls"] == 0]
    item_boxes = [b["bbox"] for b in final_boxes if b["cls"] == 1]
    person_seat_without_box: list[str] = []
    item_seat_without_box: list[str] = []
    for sid, val in seat_gt.items():
        spec = roi_seats[sid]
        if val == 1:
            ppolys = [np.array(p, dtype=np.int32) for p in spec["person_polys"]]
            if not any(_bbox_polys_overlap_ratio(pb, ppolys) >= 0.08 for pb in person_boxes):
                person_seat_without_box.append(sid)
        elif val == 2 and spec.get("desk_polys"):
            dpolys = [np.array(p, dtype=np.int32) for p in spec["desk_polys"]]
            if not any(_bbox_polys_overlap_ratio(ib, dpolys) >= 0.08 for ib in item_boxes):
                item_seat_without_box.append(sid)

    # 5) Render final verified visualization for audit & user review
    img = cv2.imread(str(src_img))
    if img is None:
        raise FileNotFoundError(f"Cannot read source image: {src_img}")
    overlay = img.copy()
    st_colors = {0: (160, 160, 160), 1: (60, 210, 60), 2: (0, 165, 255)}
    for sid, val in seat_gt.items():
        spec = roi_seats[sid]
        poly = np.array(spec["desk_polys"][0] if spec.get("desk_polys") else spec["person_polys"][0], dtype=np.int32)
        cv2.fillPoly(overlay, [poly], st_colors[val])
        cv2.polylines(img, [poly], True, st_colors[val], 1)
    blended = cv2.addWeighted(overlay, 0.22, img, 0.78, 0)
    for b in final_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in b["bbox"]]
        col = (40, 235, 60) if b["cls"] == 0 else (0, 175, 255)
        cv2.rectangle(blended, (x1, y1), (x2, y2), col, 2)
    n_p = len(person_boxes)
    n_i = len(item_boxes)
    cv2.rectangle(blended, (10, 8), (780, 34), (0, 0, 0), -1)
    cv2.putText(
        blended,
        f"YOLO11 GT #{frame_index:03d} {kit['timestamp']} | boxes: {n_p} person, {n_i} item | seats: 1={sum(v==1 for v in seat_gt.values())} 2={sum(v==2 for v in seat_gt.values())} 0={sum(v==0 for v in seat_gt.values())}",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
    )
    vis_path = vis_dir / f"{stem}.jpg"
    atomic_imwrite(vis_path, blended, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # 6) Save per-frame ground truth artifact atomically
    gt_record = {
        "frame_index": frame_index,
        "timestamp": kit["timestamp"],
        "stem": stem,
        "clean_file": kit["clean_file"],
        "label_file": f"data/pic_clean_labeled/labels/{stem}.txt",
        "visualized_file": f"data/pic_clean_labeled/visualized/{stem}.jpg",
        "seat_states": seat_gt,
        "box_counts": {"person": n_p, "personal_item": n_i, "total": len(final_boxes)},
        "dedup_dropped": dedup_dropped,
        "audit_notes": dec.get("notes", ""),
        "partial_sanitized": partial_sanitized,
        "warnings": {
            "person_seat_without_box": person_seat_without_box,
            "item_seat_without_box": item_seat_without_box,
        },
    }
    atomic_write_text(gt_out, json.dumps(gt_record, ensure_ascii=False, indent=2))

    return {
        "status": "OK",
        "frame_index": frame_index,
        "stem": stem,
        "seat_counts": {
            "0": sum(v == 0 for v in seat_gt.values()),
            "1": sum(v == 1 for v in seat_gt.values()),
            "2": sum(v == 2 for v in seat_gt.values()),
        },
        "box_counts": gt_record["box_counts"],
        "dedup_dropped": dedup_dropped,
        "visualized_file": str(vis_path),
        "warnings": gt_record["warnings"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate & commit audited YOLO11 labels + 105-seat GT for one frame.")
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--force", action="store_true", help="Allow overwriting a pro_audited frame.")
    args = parser.parse_args()
    res = commit_frame_label(args.frame, args.input, force=args.force)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
