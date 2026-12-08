from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

# Fixed-camera augmentation profile:
# - Keeps lighting/HSV jitter, mild scale/translate, horizontal flip & mosaic (closed last 15 ep)
# - Disables flipud / rotation / perspective / mixup (fixed ceiling camera gravity & clean empty desks)
FIXED_CAM_AUG: dict[str, Any] = {
    "hsv_h": 0.015,
    "hsv_s": 0.5,
    "hsv_v": 0.4,
    "degrees": 0.0,
    "translate": 0.10,
    "scale": 0.35,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    "mosaic": 0.8,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "close_mosaic": 15,
}


def _extract_metrics(res: Any) -> dict[str, float]:
    box = getattr(res, "box", None)
    if box is None:
        return {}
    return {
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
    }


def _resolve_best_weights(model: Any, res: Any) -> Path:
    trainer = getattr(model, "trainer", None)
    if trainer is not None:
        best = getattr(trainer, "best", None)
        if best and Path(best).exists():
            return Path(best)
        last = getattr(trainer, "last", None)
        if last and Path(last).exists():
            return Path(last)
        sdir = getattr(trainer, "save_dir", None)
        if sdir and (Path(sdir) / "weights/best.pt").exists():
            return Path(sdir) / "weights/best.pt"
    sdir_res = getattr(res, "save_dir", None)
    if sdir_res and (Path(sdir_res) / "weights/best.pt").exists():
        return Path(sdir_res) / "weights/best.pt"
    raise FileNotFoundError("Could not locate trained best.pt / last.pt weights from Ultralytics trainer")


def train_one_model(
    model_name: str,
    data_yaml: Path,
    weights_dir: Path,
    output_dir: Path,
    device: str,
    imgsz: int = 1280,
    batch_s: int = 16,
    batch_x: int = 8,
    workers: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    from ultralytics import YOLO

    data_yaml = data_yaml.resolve()
    weights_dir = weights_dir.resolve()
    output_dir = output_dir.resolve()
    base_weights = weights_dir / f"{model_name}.pt"
    init_arg = str(base_weights) if base_weights.exists() else f"{model_name}.pt"
    runs_dir = (output_dir / "runs").resolve()
    t0 = time.perf_counter()

    if model_name == "yolo11s":
        model = YOLO(init_arg)
        res = model.train(
            data=str(data_yaml),
            epochs=80,
            patience=20,
            imgsz=imgsz,
            batch=batch_s,
            workers=workers,
            optimizer="AdamW",
            lr0=1e-3,
            lrf=0.05,
            weight_decay=5e-4,
            warmup_epochs=3.0,
            cos_lr=True,
            device=device,
            project=str(runs_dir),
            name="yolo11s_ft",
            exist_ok=True,
            seed=seed,
            deterministic=True,
            plots=True,
            **FIXED_CAM_AUG,
        )
        best_pt = _resolve_best_weights(model, res)
        metrics = _extract_metrics(res)
        stage_info = {"single_stage": metrics}
    elif model_name == "yolo11x":
        # Stage 1: Freeze first 10 backbone layers to prevent small-dataset overfitting
        m1 = YOLO(init_arg)
        r1 = m1.train(
            data=str(data_yaml),
            epochs=60,
            patience=18,
            imgsz=imgsz,
            batch=batch_x,
            workers=workers,
            freeze=10,
            optimizer="AdamW",
            lr0=5e-4,
            lrf=0.05,
            weight_decay=5e-4,
            warmup_epochs=3.0,
            cos_lr=True,
            device=device,
            project=str(runs_dir),
            name="yolo11x_ft_stage1",
            exist_ok=True,
            seed=seed,
            deterministic=True,
            plots=True,
            **FIXED_CAM_AUG,
        )
        s1_best = _resolve_best_weights(m1, r1)
        s1_metrics = _extract_metrics(r1)

        # Stage 2: Low-LR full unfreeze fine-tuning from Stage-1 best; keep strictly better val mAP50-95
        m2 = YOLO(str(s1_best))
        r2 = m2.train(
            data=str(data_yaml),
            epochs=25,
            patience=12,
            imgsz=imgsz,
            batch=batch_x,
            workers=workers,
            freeze=0,
            optimizer="AdamW",
            lr0=1e-4,
            lrf=0.1,
            weight_decay=5e-4,
            warmup_epochs=2.0,
            cos_lr=True,
            device=device,
            project=str(runs_dir),
            name="yolo11x_ft_stage2",
            exist_ok=True,
            seed=seed + 1,
            deterministic=True,
            plots=True,
            **{**FIXED_CAM_AUG, "mosaic": 0.4, "close_mosaic": 10},
        )
        s2_best = _resolve_best_weights(m2, r2)
        s2_metrics = _extract_metrics(r2)
        if s2_metrics.get("mAP50_95", 0.0) >= s1_metrics.get("mAP50_95", 0.0):
            best_pt, metrics, winner = s2_best, s2_metrics, "stage2_unfrozen"
        else:
            best_pt, metrics, winner = s1_best, s1_metrics, "stage1_frozen10"
        stage_info = {"stage1": s1_metrics, "stage2": s2_metrics, "selected": winner}
    else:
        raise ValueError(f"Unsupported fine-tuning target: {model_name}")

    export_pt = output_dir / f"{model_name}_ft.pt"
    export_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, export_pt)
    return {
        "model_name": f"{model_name}_ft",
        "exported_weights": str(export_pt),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "val_metrics": metrics,
        "stages": stage_info,
    }


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description="Fine-tune 2-class YOLO11s & YOLO11x on C200 library dataset.")
    parser.add_argument("--data", type=Path, required=True, help="Path to pic_clean_finetune/data.yaml")
    parser.add_argument("--weights-dir", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("/content/outputs"))
    parser.add_argument("--models", nargs="+", default=["yolo11s", "yolo11x"])
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch-s", type=int, default=16)
    parser.add_argument("--batch-x", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args = parser.parse_args()

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"device": args.device, "imgsz": args.imgsz, "models": {}}
    for m in args.models:
        res = train_one_model(
            model_name=m,
            data_yaml=args.data,
            weights_dir=args.weights_dir,
            output_dir=args.output_dir,
            device=args.device,
            imgsz=args.imgsz,
            batch_s=args.batch_s,
            batch_x=args.batch_x,
            workers=args.workers,
        )
        summary["models"][res["model_name"]] = res
        print(f"Finished {res['model_name']}: {json.dumps(res, ensure_ascii=False)}")

    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== FINE-TUNING SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
