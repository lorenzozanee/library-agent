from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path
from typing import Any

import cv2

from adapters.c200_replay.labeling._io import atomic_copy_file, atomic_imwrite, atomic_write_text
from adapters.c200_replay.run_yolo_baseline import HIGHRES_TILES

REPO_ROOT = Path(__file__).resolve().parents[3]


def _read_yolo_txt(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, float, float, float, float]]:
    """Read YOLO txt -> list of (cls_id, x1, y1, x2, y2) in pixel coordinates."""
    out: list[tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return out
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        xc, yc, bw, bh = [float(v) for v in parts[1:]]
        x1 = (xc - bw * 0.5) * img_w
        y1 = (yc - bh * 0.5) * img_h
        x2 = (xc + bw * 0.5) * img_w
        y2 = (yc + bh * 0.5) * img_h
        out.append((cls_id, x1, y1, x2, y2))
    return out


def _format_yolo_lines(
    boxes: list[tuple[int, float, float, float, float]], w: int, h: int
) -> str:
    lines: list[str] = []
    for cls_id, x1, y1, x2, y2 in boxes:
        xc = ((x1 + x2) * 0.5) / w
        yc = ((y1 + y2) * 0.5) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        xc = max(0.0, min(1.0, xc))
        yc = max(0.0, min(1.0, yc))
        bw = max(0.0, min(1.0, bw))
        bh = max(0.0, min(1.0, bh))
        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return "\n".join(lines) + ("\n" if lines else "")


def crop_boxes_to_tile(
    boxes: list[tuple[int, float, float, float, float]],
    tx1: int,
    ty1: int,
    tx2: int,
    ty2: int,
    min_visible_frac: float = 0.30,
    min_px: float = 4.0,
) -> list[tuple[int, float, float, float, float]]:
    """Clip pixel boxes to tile [tx1, ty1, tx2, ty2] and drop severely truncated slivers."""
    out: list[tuple[int, float, float, float, float]] = []
    for cls_id, x1, y1, x2, y2 in boxes:
        orig_area = max(1.0, (x2 - x1) * (y2 - y1))
        cx1 = max(float(tx1), x1)
        cy1 = max(float(ty1), y1)
        cx2 = min(float(tx2), x2)
        cy2 = min(float(ty2), y2)
        cw = cx2 - cx1
        ch = cy2 - cy1
        if cw < min_px or ch < min_px:
            continue
        if (cw * ch) / orig_area < min_visible_frac:
            continue
        out.append((cls_id, cx1 - tx1, cy1 - ty1, cx2 - tx1, cy2 - ty1))
    return out


def build_finetune_dataset(
    repo_root: Path = REPO_ROOT,
    out_dir: Path | None = None,
    include_train_tiles: bool = True,
    pack_tar: bool = False,
    allow_unaudited: bool = False,
) -> dict[str, Any]:
    """Build train-tile-augmented, zero-leakage val Ultralytics YOLO11 dataset."""
    labeled_dir = repo_root / "data/pic_clean_labeled"
    out_root = out_dir or (repo_root / "data/pic_clean_finetune")
    train_txt = labeled_dir / "train.txt"
    val_txt = labeled_dir / "val.txt"
    if not train_txt.exists() or not val_txt.exists():
        raise FileNotFoundError(
            f"Missing train.txt/val.txt in {labeled_dir}; run merge_and_eval_all_gt first."
        )

    # Verify pro_audited integrity on seat_gt if present
    seat_gt_dir = labeled_dir / "seat_gt"
    if not allow_unaudited and seat_gt_dir.exists():
        unaudited = []
        for fp in sorted(seat_gt_dir.glob("frame_*.json")):
            rec = json.loads(fp.read_text(encoding="utf-8"))
            if rec.get("pro_audited") is not True:
                unaudited.append(rec.get("frame_index"))
        if unaudited:
            raise RuntimeError(
                f"Found {len(unaudited)} unaudited frames (e.g. {unaudited[:10]}); pass --allow-unaudited to bypass."
            )

    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {
        "train_full_images": 0,
        "train_tile_images": 0,
        "val_full_images": 0,
        "train_boxes": 0,
        "val_boxes": 0,
    }

    for split, list_file in (("train", train_txt), ("val", val_txt)):
        rel_lines = [ln.strip() for ln in list_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for rel in rel_lines:
            stem = Path(rel).stem
            src_img = labeled_dir / "images" / f"{stem}.jpg"
            src_lbl = labeled_dir / "labels" / f"{stem}.txt"
            if not src_img.exists() or not src_lbl.exists():
                raise FileNotFoundError(f"Missing image or label for {stem}")

            atomic_copy_file(src_img, out_root / "images" / split / f"{stem}.jpg")
            atomic_copy_file(src_lbl, out_root / "labels" / split / f"{stem}.txt")

            img = cv2.imread(str(src_img))
            if img is None:
                raise FileNotFoundError(f"Cannot decode {src_img}")
            ih, iw = img.shape[:2]
            boxes = _read_yolo_txt(src_lbl, iw, ih)

            if split == "val":
                stats["val_full_images"] += 1
                stats["val_boxes"] += len(boxes)
                continue

            stats["train_full_images"] += 1
            stats["train_boxes"] += len(boxes)

            # Train-only HIGHRES_TILES augmentation (aligns training scale with 4-tile inference)
            if include_train_tiles:
                for tidx, (tx1, ty1, tx2, ty2, _imgsz, _conf) in enumerate(HIGHRES_TILES):
                    tile_boxes = crop_boxes_to_tile(boxes, tx1, ty1, tx2, ty2)
                    tile_stem = f"{stem}_tile{tidx}"
                    tile_img = img[ty1:ty2, tx1:tx2]
                    atomic_imwrite(
                        out_root / "images/train" / f"{tile_stem}.jpg",
                        tile_img,
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                    )
                    atomic_write_text(
                        out_root / "labels/train" / f"{tile_stem}.txt",
                        _format_yolo_lines(tile_boxes, tx2 - tx1, ty2 - ty1),
                    )
                    stats["train_tile_images"] += 1
                    stats["train_boxes"] += len(tile_boxes)

    # Portable Ultralytics YAML (relative paths — works on Mac, Colab, Linux)
    yaml_text = (
        "train: images/train\n"
        "val: images/val\n"
        "nc: 2\n"
        "names:\n"
        "  0: person\n"
        "  1: personal_item\n"
    )
    atomic_write_text(out_root / "data.yaml", yaml_text)

    tar_path: str | None = None
    if pack_tar:
        tp = out_root.with_suffix(".tar.gz")
        with tarfile.open(tp, "w:gz") as tf:
            tf.add(out_root, arcname=out_root.name)
        tar_path = str(tp)

    return {
        "out_dir": str(out_root),
        "data_yaml": str(out_root / "data.yaml"),
        "tar_gz": tar_path,
        "train_total_images": stats["train_full_images"] + stats["train_tile_images"],
        **stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build tile-augmented YOLO11 fine-tuning dataset (zero val leakage).")
    parser.add_argument("--no-tiles", action="store_true", help="Disable train-only 4-tile augmentation.")
    parser.add_argument("--pack-tar", action="store_true", help="Pack into .tar.gz for Colab upload.")
    parser.add_argument("--allow-unaudited", action="store_true")
    args = parser.parse_args()
    summary = build_finetune_dataset(
        include_train_tiles=not args.no_tiles,
        pack_tar=args.pack_tar,
        allow_unaudited=args.allow_unaudited,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
