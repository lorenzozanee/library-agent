from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from adapters.c200_replay.labeling._io import (
    atomic_imwrite,
    atomic_write_text,
    sha256_file,
    validate_and_clamp_bbox,
)
from adapters.c200_replay.labeling.commit_frame_label import _dedup_boxes
from adapters.c200_replay.run_yolo_baseline import _bbox_polys_overlap_ratio

REPO_ROOT = Path(__file__).resolve().parents[3]


def apply_audit_patch(
    frame_index: int,
    patch_path: Path,
    repo_root: Path = REPO_ROOT,
    ignore_stale: bool = False,
) -> dict[str, Any]:
    cleaned_dir = repo_root / "data/cleaned"
    labeled_dir = repo_root / "data/pic_clean_labeled"
    audit_dir = labeled_dir / "_audit" / f"F{frame_index:03d}"
    gt_file = labeled_dir / "seat_gt" / f"frame_{frame_index:03d}.json"

    kit = json.loads((audit_dir / "audit_kit.json").read_text(encoding="utf-8"))
    rec = json.loads(gt_file.read_text(encoding="utf-8"))
    roi_cfg = json.loads((cleaned_dir / "c200_roi_config.json").read_text(encoding="utf-8"))
    roi_seats = roi_cfg["seats"]
    patch = json.loads(patch_path.read_text(encoding="utf-8"))
    if "frame_index" in patch and int(patch["frame_index"]) != frame_index:
        raise ValueError(f"patch frame_index={patch['frame_index']} != --frame {frame_index}")

    label_path = labeled_dir / "labels" / f"{kit['stem']}.txt"
    if not ignore_stale:
        valid_gt_shas = {s for s in (kit.get("source_gt_sha256"), kit.get("last_applied_gt_sha256")) if s}
        valid_lbl_shas = {s for s in (kit.get("source_label_sha256"), kit.get("last_applied_label_sha256")) if s}
        cur_gt_sha = sha256_file(gt_file)
        cur_lbl_sha = sha256_file(label_path) if label_path.exists() else ""
        if valid_gt_shas and cur_gt_sha not in valid_gt_shas:
            raise RuntimeError(
                f"Stale audit_kit for F{frame_index:03d}: seat_gt changed externally since prepare_audit_kit; re-run prepare_audit_kit first."
            )
        if valid_lbl_shas and cur_lbl_sha not in valid_lbl_shas:
            raise RuntimeError(
                f"Stale audit_kit for F{frame_index:03d}: labels changed externally since prepare_audit_kit; re-run prepare_audit_kit first."
            )

    img_w = int(kit["image_width"])
    img_h = int(kit["image_height"])

    # 1) Apply seat overrides onto draft 105-seat GT
    seat_gt: dict[str, int] = {sid: int(val) for sid, val in kit["draft_seat_states"].items()}
    overrides = patch.get("seat_overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError("patch.seat_overrides must be a dict")
    changed_seats: dict[str, str] = {}
    for sid, new_val_raw in overrides.items():
        if sid not in roi_seats:
            raise ValueError(f"Unknown seat_id in seat_overrides: {sid}")
        new_val = int(new_val_raw)
        if new_val not in (0, 1, 2):
            raise ValueError(f"Invalid value {new_val} for {sid}")
        if roi_seats[sid]["person_only"] and new_val == 2:
            raise ValueError(f"PARTIAL seat {sid} cannot be set to 2 (ITEMS_ONLY)")
        old_val = seat_gt[sid]
        if old_val != new_val:
            changed_seats[sid] = f"{old_val}->{new_val}"
            seat_gt[sid] = new_val

    # 2) Apply YOLO11 box edits onto draft_boxes
    valid_ids = {int(b["id"]) for b in kit["draft_boxes"]}
    drop_ids = {int(x) for x in patch.get("drop_box_ids", [])}
    reclass = {int(k): int(v) for k, v in (patch.get("reclass_boxes") or {}).items()}
    adjust = {int(k): v for k, v in (patch.get("adjust_boxes") or {}).items()}
    unknown_ids = sorted((drop_ids | set(reclass) | set(adjust)) - valid_ids)
    if unknown_ids:
        raise ValueError(f"Unknown draft box IDs in patch: {unknown_ids[:15]}")

    priority_boxes: list[dict[str, Any]] = []
    kept_boxes: list[dict[str, Any]] = []

    for idx, add in enumerate(patch.get("add_boxes", [])):
        cls_id = int(add["cls"])
        if cls_id not in (0, 1):
            raise ValueError(f"Invalid add_boxes[{idx}].cls={cls_id}")
        clamped = validate_and_clamp_bbox(add["bbox"], img_w, img_h, f"add_boxes[{idx}]")
        priority_boxes.append({"cls": cls_id, "bbox": clamped})

    for b in kit["draft_boxes"]:
        bid = int(b["id"])
        if bid in drop_ids:
            continue
        cls_id = reclass.get(bid, int(b["cls"]))
        if cls_id not in (0, 1):
            raise ValueError(f"Invalid reclass {cls_id} for box {bid}")
        if bid in adjust:
            clamped = validate_and_clamp_bbox(adjust[bid], img_w, img_h, f"adjust_boxes[{bid}]")
            priority_boxes.append({"cls": cls_id, "bbox": clamped})
        else:
            clamped = validate_and_clamp_bbox(b["bbox"], img_w, img_h, f"draft_box[{bid}]")
            kept_boxes.append({"cls": cls_id, "bbox": clamped})

    final_boxes, dedup_dropped = _dedup_boxes(priority_boxes + kept_boxes, iou_thr=0.65)

    # 3) Write updated YOLO11 .txt labels atomically
    stem = kit["stem"]
    yolo_lines = []
    for b in final_boxes:
        x1, y1, x2, y2 = b["bbox"]
        xc = ((x1 + x2) * 0.5) / img_w
        yc = ((y1 + y2) * 0.5) / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        yolo_lines.append(f"{b['cls']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    atomic_write_text(label_path, "\n".join(yolo_lines) + ("\n" if yolo_lines else ""))

    # 4) Consistency check: every seat==1 needs a person box, every FULL seat==2 needs an item box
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

    # 5) Re-render visualized/<stem>.jpg
    src_img = repo_root / kit["clean_file"]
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
    n_p, n_i = len(person_boxes), len(item_boxes)
    cv2.rectangle(blended, (10, 8), (820, 34), (0, 0, 0), -1)
    cv2.putText(
        blended,
        f"PRO-AUDITED #{frame_index:03d} {kit['timestamp']} | boxes: {n_p} person, {n_i} item | seats: 1={sum(v==1 for v in seat_gt.values())} 2={sum(v==2 for v in seat_gt.values())} 0={sum(v==0 for v in seat_gt.values())}",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 255, 255),
        1,
    )
    vis_path = labeled_dir / "visualized" / f"{stem}.jpg"
    atomic_imwrite(vis_path, blended, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # 6) Save updated seat_gt record atomically and refresh kit snapshot digests
    rec["seat_states"] = seat_gt
    rec["box_counts"] = {"person": n_p, "personal_item": n_i, "total": len(final_boxes)}
    rec["dedup_dropped"] = dedup_dropped
    rec["warnings"] = {
        "person_seat_without_box": person_seat_without_box,
        "item_seat_without_box": item_seat_without_box,
    }
    rec["pro_audited"] = True
    rec["pro_audit_pass"] = int(rec.get("pro_audit_pass", 0)) + 1
    rec["pro_audit_changes"] = changed_seats
    rec["pro_audit_notes"] = patch.get("notes", "")
    atomic_write_text(gt_file, json.dumps(rec, ensure_ascii=False, indent=2))
    kit["last_applied_gt_sha256"] = sha256_file(gt_file)
    kit["last_applied_label_sha256"] = sha256_file(label_path)
    atomic_write_text(audit_dir / "audit_kit.json", json.dumps(kit, ensure_ascii=False, indent=2))

    return {
        "status": "OK",
        "frame_index": frame_index,
        "pro_audited": True,
        "changes_count": len(changed_seats),
        "dedup_dropped": dedup_dropped,
        "seat_counts": {
            "0": sum(v == 0 for v in seat_gt.values()),
            "1": sum(v == 1 for v in seat_gt.values()),
            "2": sum(v == 2 for v in seat_gt.values()),
            "025_078_1": sum(1 for i in range(25, 79) if seat_gt.get(f"LC2-E-{i:03d}") == 1),
        },
        "box_counts": rec["box_counts"],
        "visualized_file": str(vis_path),
        "warnings": rec["warnings"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Pro re-audit patch to one labeled frame.")
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--ignore-stale", action="store_true", help="Bypass source SHA-256 staleness check.")
    args = parser.parse_args()
    res = apply_audit_patch(args.frame, args.patch, ignore_stale=args.ignore_stale)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
