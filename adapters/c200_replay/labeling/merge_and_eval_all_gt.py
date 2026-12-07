from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from adapters.c200_replay.evaluate_accuracy import evaluate_models_against_ground_truth

REPO_ROOT = Path(__file__).resolve().parents[3]


def merge_and_finalize(repo_root: Path = REPO_ROOT, allow_partial: bool = False) -> dict[str, Any]:
    cleaned_dir = repo_root / "data/cleaned"
    labeled_dir = repo_root / "data/pic_clean_labeled"
    seat_gt_dir = labeled_dir / "seat_gt"
    manifest = json.loads((cleaned_dir / "c200_frames_manifest.json").read_text(encoding="utf-8"))
    total_expected = len(manifest["frames"])

    records: list[dict[str, Any]] = []
    missing_frames: list[int] = []
    for f in manifest["frames"]:
        idx = int(f["frame_index"])
        p = seat_gt_dir / f"frame_{idx:03d}.json"
        if not p.exists():
            missing_frames.append(idx)
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        img_p = labeled_dir / "images" / f"{rec['stem']}.jpg"
        lbl_p = labeled_dir / "labels" / f"{rec['stem']}.txt"
        if not img_p.exists() or not lbl_p.exists():
            missing_frames.append(idx)
            continue
        records.append(rec)

    if missing_frames and not allow_partial:
        raise RuntimeError(f"Incomplete dataset: missing {len(missing_frames)} frames: {missing_frames[:20]}")

    # Build chronological block-based 80/20 train/val split (every 5th block of 5 frames -> val)
    # Prevents adjacent-frame data leakage while spanning morning, noon, afternoon, and evening lighting.
    train_lines: list[str] = []
    val_lines: list[str] = []
    for rec in sorted(records, key=lambda r: int(r["frame_index"])):
        idx = int(rec["frame_index"])
        block_id = (idx - 1) // 5
        rel_img = f"./images/{rec['stem']}.jpg"
        if block_id % 5 == 3:
            val_lines.append(rel_img)
        else:
            train_lines.append(rel_img)

    (labeled_dir / "train.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (labeled_dir / "val.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    yaml_text = (
        f"path: {labeled_dir}\n"
        "train: train.txt\n"
        "val: val.txt\n"
        "nc: 2\n"
        "names:\n"
        "  0: person\n"
        "  1: personal_item\n"
    )
    (labeled_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")

    # Merge into unified full-day c200_ground_truth.json & re-run full evaluation across all 5 models
    report = evaluate_models_against_ground_truth(cleaned_dir)

    # Clean temporary _work crops once all 175 frames are finalized
    work_dir = labeled_dir / "_work"
    if not missing_frames and work_dir.exists():
        shutil.rmtree(work_dir)

    return {
        "total_expected_frames": total_expected,
        "completed_frames": len(records),
        "missing_frames": len(missing_frames),
        "train_images": len(train_lines),
        "val_images": len(val_lines),
        "data_yaml": str(labeled_dir / "data.yaml"),
        "ground_truth_json": str(cleaned_dir / "c200_ground_truth.json"),
        "models_summary": {
            m: {
                "accuracy": v["accuracy"],
                "excl_ref_acc": v["excl_ref_accuracy"],
                "core_acc": v["core_accuracy"],
                "full_acc": v["full_accuracy"],
                "items_prec": v["items_precision"],
                "items_rec": v["items_recall"],
                "total_samples": v["total_samples"],
            }
            for m, v in report["models"].items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge all 175-frame YOLO11 labels & evaluate all models.")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    summary = merge_and_finalize(allow_partial=args.allow_partial)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
