from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from adapters.c200_replay.evaluate_accuracy import evaluate_models_against_ground_truth
from adapters.c200_replay.labeling._io import atomic_write_text

REPO_ROOT = Path(__file__).resolve().parents[3]

# 3 contiguous 12-frame held-out validation blocks spanning morning, afternoon, and evening
# (36/175 = 20.6% val) to minimize adjacent-frame temporal leakage on fixed-camera seats.
VAL_FRAME_RANGES = ((31, 42), (86, 97), (141, 152))


def _is_val_frame(frame_index: int) -> bool:
    return any(lo <= frame_index <= hi for lo, hi in VAL_FRAME_RANGES)


def merge_and_finalize(
    repo_root: Path = REPO_ROOT,
    allow_partial: bool = False,
    allow_unaudited: bool = False,
) -> dict[str, Any]:
    cleaned_dir = repo_root / "data/cleaned"
    labeled_dir = repo_root / "data/pic_clean_labeled"
    seat_gt_dir = labeled_dir / "seat_gt"
    manifest = json.loads((cleaned_dir / "c200_frames_manifest.json").read_text(encoding="utf-8"))
    total_expected = len(manifest["frames"])

    records: list[dict[str, Any]] = []
    missing_frames: list[int] = []
    unaudited_frames: list[int] = []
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
        if rec.get("pro_audited") is not True:
            unaudited_frames.append(idx)
        records.append(rec)

    if missing_frames and not allow_partial:
        raise RuntimeError(f"Incomplete dataset: missing {len(missing_frames)} frames: {missing_frames[:20]}")
    if unaudited_frames and not allow_unaudited:
        raise RuntimeError(
            f"Dataset has {len(unaudited_frames)} frames not yet pro_audited: {unaudited_frames[:20]} "
            "(pass --allow-unaudited to bypass)."
        )

    train_lines: list[str] = []
    val_lines: list[str] = []
    for rec in sorted(records, key=lambda r: int(r["frame_index"])):
        idx = int(rec["frame_index"])
        rel_img = f"./images/{rec['stem']}.jpg"
        if _is_val_frame(idx):
            val_lines.append(rel_img)
        else:
            train_lines.append(rel_img)

    atomic_write_text(labeled_dir / "train.txt", "\n".join(train_lines) + ("\n" if train_lines else ""))
    atomic_write_text(labeled_dir / "val.txt", "\n".join(val_lines) + ("\n" if val_lines else ""))

    # Portable Ultralytics YAML (omits machine-specific absolute `path:` so it works on Mac/Colab/Linux)
    yaml_text = (
        "train: train.txt\n"
        "val: val.txt\n"
        "nc: 2\n"
        "names:\n"
        "  0: person\n"
        "  1: personal_item\n"
    )
    atomic_write_text(labeled_dir / "data.yaml", yaml_text)

    # Only overwrite global c200_ground_truth.json & accuracy report on complete sets
    models_summary: dict[str, Any] = {}
    if not missing_frames:
        report = evaluate_models_against_ground_truth(
            cleaned_dir, require_pro_audited=not allow_unaudited
        )
        models_summary = {
            m: {
                "accuracy": v["accuracy"],
                "excl_ref_acc": v["excl_ref_accuracy"],
                "val_acc": v.get("val_accuracy"),
                "core_acc": v["core_accuracy"],
                "full_acc": v["full_accuracy"],
                "items_prec": v["items_precision"],
                "items_rec": v["items_recall"],
                "total_samples": v["total_samples"],
            }
            for m, v in report["models"].items()
        }

        # Clean temporary _work & _audit caches only when all 175 frames are complete and audited
        if not unaudited_frames:
            for cache_name in ("_work", "_audit"):
                cdir = labeled_dir / cache_name
                if cdir.exists():
                    shutil.rmtree(cdir)

    return {
        "total_expected_frames": total_expected,
        "completed_frames": len(records),
        "missing_frames": len(missing_frames),
        "unaudited_frames": len(unaudited_frames),
        "train_images": len(train_lines),
        "val_images": len(val_lines),
        "data_yaml": str(labeled_dir / "data.yaml"),
        "ground_truth_json": str(cleaned_dir / "c200_ground_truth.json"),
        "models_summary": models_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge all 175-frame YOLO11 labels & evaluate all models.")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--allow-unaudited", action="store_true")
    args = parser.parse_args()
    summary = merge_and_finalize(allow_partial=args.allow_partial, allow_unaudited=args.allow_unaudited)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
