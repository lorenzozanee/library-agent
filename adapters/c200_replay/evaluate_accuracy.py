from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

ALL_MODELS = ("yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x", "yolo11s_ft", "yolo11x_ft")
VALID_IMAGE_SOURCES = ("clean", "ai_restore")


def _is_core_seat(spec: dict[str, Any]) -> bool:
    if "is_core" in spec:
        return bool(spec["is_core"])
    return int(spec.get("depth_rank", 0)) >= 44


def _compute_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return round((2 * tp / denom), 4) if denom > 0 else 0.0


def _sanitize_seat_gt(
    raw_seats: dict[str, Any],
    roi_seats: dict[str, Any],
) -> dict[str, int]:
    """Filter seat GT to monitored roi_seats and sanitize PARTIAL seats (never 2 on person_only)."""
    cleaned: dict[str, int] = {}
    for sid, val in raw_seats.items():
        if sid not in roi_seats:
            continue
        iv = int(val)
        if roi_seats[sid]["person_only"] and iv == 2:
            iv = 0
        cleaned[sid] = iv
    return cleaned


def _build_per_frame_entry(
    fidx_str: str,
    gt_seats: dict[str, int],
    pred_seats: dict[str, Any],
    roi_seats: dict[str, Any],
    ts_by_idx: dict[str, Any],
    gt_source: str,
) -> dict[str, Any]:
    f_tot = 0
    f_ok = 0
    mismatches: list[dict[str, Any]] = []
    for sid, gt_val in gt_seats.items():
        if sid not in roi_seats or sid not in pred_seats:
            continue
        pred_val = int(pred_seats[sid]["vision_state"])
        f_tot += 1
        if pred_val == gt_val:
            f_ok += 1
        else:
            mismatches.append({"seat_id": sid, "gt": gt_val, "pred": pred_val})
    return {
        "frame_index": int(fidx_str),
        "timestamp": ts_by_idx.get(fidx_str),
        "matched": f_ok,
        "total": f_tot,
        "accuracy": round(f_ok / max(1, f_tot), 4),
        "mismatch_count": len(mismatches),
        "mismatches_preview": mismatches[:10],
        "gt_source": gt_source,
    }


def evaluate_models_against_ground_truth(
    cleaned_dir: Path,
    require_pro_audited: bool = True,
    image_source: str = "clean",
) -> dict[str, Any]:
    if image_source not in VALID_IMAGE_SOURCES:
        raise ValueError(f"Unsupported image_source={image_source!r}; expected one of {VALID_IMAGE_SOURCES}")
    # Prefer full 175-frame audited seat_gt when all manifest frames are present (and pro_audited);
    # otherwise fall back cleanly to the 15-frame benchmark batches.
    merged_gt: dict[str, dict[str, int]] = {}
    used_full_seat_gt = False
    labeled_dir = cleaned_dir.parent / "pic_clean_labeled"
    full_gt_dir = labeled_dir / "seat_gt"
    manifest = json.loads((cleaned_dir / "c200_frames_manifest.json").read_text(encoding="utf-8"))
    expected_indices = [int(f["frame_index"]) for f in manifest["frames"]]

    full_records: list[dict[str, Any]] = []
    all_seat_gt_records: dict[str, dict[str, Any]] = {}
    if full_gt_dir.exists() and expected_indices:
        all_present = True
        for idx in expected_indices:
            fp = full_gt_dir / f"frame_{idx:03d}.json"
            if not fp.exists():
                all_present = False
                continue
            rec = json.loads(fp.read_text(encoding="utf-8"))
            all_seat_gt_records[str(idx)] = rec
            if require_pro_audited and rec.get("pro_audited") is not True:
                all_present = False
                continue
            full_records.append(rec)
        if all_present and len(full_records) == len(expected_indices):
            used_full_seat_gt = True
            for rec in full_records:
                key = str(int(rec["frame_index"]))
                merged_gt[key] = {sid: int(val) for sid, val in rec["seat_states"].items()}

    # Prefer a complete frame-level GT bundle (e.g. a full human seat-labeling pass)
    # over the legacy sparse benchmark batches: every manifest frame is then backed
    # by the same GT source for both aggregate KPIs and per-frame accuracy.
    gt_path = cleaned_dir / "c200_ground_truth.json"
    used_file_gt = False
    if not merged_gt and gt_path.exists():
        try:
            raw_gt = json.loads(gt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            raw_gt = {}
        raw_frames = raw_gt.get("frames") if isinstance(raw_gt, dict) else None
        if isinstance(raw_frames, dict):
            wanted = {str(idx) for idx in expected_indices}
            file_frames = {str(int(k)): v for k, v in raw_frames.items() if isinstance(v, dict)}
            if wanted and wanted <= set(file_frames):
                used_file_gt = True
                merged_gt = {
                    key: {sid: int(val) for sid, val in seats.items()}
                    for key, seats in file_frames.items()
                    if key in wanted
                }

    if not merged_gt:
        for batch_path in sorted(cleaned_dir.glob("gt_batch_*.json")):
            data = json.loads(batch_path.read_text(encoding="utf-8"))
            for fidx, seat_map in data.items():
                key = str(int(fidx))
                merged_gt.setdefault(key, {}).update({sid: int(val) for sid, val in seat_map.items()})
        for delta_path in sorted(cleaned_dir.glob("gt_delta_*.json")):
            data = json.loads(delta_path.read_text(encoding="utf-8"))
            for fidx, seat_map in data.items():
                key = str(int(fidx))
                merged_gt.setdefault(key, {}).update({sid: int(val) for sid, val in seat_map.items()})
        for t12_path in sorted(cleaned_dir.glob("gt_t12_*.json")):
            data = json.loads(t12_path.read_text(encoding="utf-8"))
            for fidx, seat_map in data.items():
                key = str(int(fidx))
                merged_gt.setdefault(key, {}).update({sid: int(val) for sid, val in seat_map.items()})

    # Load held-out val frame indices from pic_clean_labeled/val.txt if present
    val_frame_set: set[str] = set()
    val_txt = labeled_dir / "val.txt"
    if val_txt.exists():
        stem_to_idx = {Path(f["clean_file"]).stem: str(f["frame_index"]) for f in manifest["frames"]}
        for line in val_txt.read_text(encoding="utf-8").splitlines():
            stem = Path(line.strip()).stem
            if stem in stem_to_idx:
                val_frame_set.add(stem_to_idx[stem])

    if not merged_gt and gt_path.exists():
        merged_gt = json.loads(gt_path.read_text(encoding="utf-8")).get("frames", {})
        used_file_gt = True

    if not merged_gt:
        raise FileNotFoundError(f"No ground truth batch files found in {cleaned_dir}")

    roi_cfg = json.loads((cleaned_dir / "c200_roi_config.json").read_text(encoding="utf-8"))
    roi_seats = roi_cfg["seats"]
    ts_by_idx = {str(f["frame_index"]): f["timestamp"] for f in manifest["frames"]}

    # Filter to monitored roi_seats and sanitize PARTIAL seats in GT (never allow 2 on person_only)
    for fidx in list(merged_gt.keys()):
        merged_gt[fidx] = _sanitize_seat_gt(merged_gt[fidx], roi_seats)

    # Supplement per-frame accuracy for manifest frames outside the benchmark split
    # using per-frame seat_gt annotations (without altering benchmark aggregate KPIs).
    supplemental_frame_gt: dict[str, tuple[dict[str, int], str]] = {}
    for idx in expected_indices:
        key = str(idx)
        if key in merged_gt:
            continue
        rec = all_seat_gt_records.get(key)
        if not rec or not isinstance(rec.get("seat_states"), dict):
            continue
        sanitized = _sanitize_seat_gt(rec["seat_states"], roi_seats)
        if not sanitized:
            continue
        src_tag = "seat_gt_pro" if rec.get("pro_audited") is True else "seat_gt_draft"
        supplemental_frame_gt[key] = (sanitized, src_tag)

    gt_payload = {
        "benchmark_frames": sorted(int(k) for k in merged_gt.keys()),
        "total_labeled_frames": len(merged_gt),
        "monitored_seats_per_frame": len(roi_seats),
        "total_seat_frame_samples": sum(len(v) for v in merged_gt.values()),
        "frames": {k: merged_gt[k] for k in sorted(merged_gt.keys(), key=int)},
    }
    gt_path.write_text(json.dumps(gt_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also emit full 175-frame compact seat GT bundle for runtime UI comparison
    all_gt_frames: dict[str, dict[str, int]] = {}
    for k, seats_map in merged_gt.items():
        all_gt_frames[str(int(k))] = seats_map
    for k, (seats_map, _) in supplemental_frame_gt.items():
        all_gt_frames.setdefault(str(int(k)), seats_map)
    all_gt_payload = {
        "total_frames": len(all_gt_frames),
        "monitored_seats_per_frame": len(roi_seats),
        "sources": {
            "benchmark": len(merged_gt),
            "seat_gt": len(supplemental_frame_gt),
        },
        "frames": {k: all_gt_frames[k] for k in sorted(all_gt_frames.keys(), key=int)},
    }
    (cleaned_dir / "c200_seat_gt_all.json").write_text(
        json.dumps(all_gt_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    models_report: dict[str, Any] = {}
    for m in ALL_MODELS:
        vis_name = f"c200_vision_{m}.json" if image_source == "clean" else f"c200_vision_{image_source}_{m}.json"
        vis_path = cleaned_dir / vis_name
        if not vis_path.exists():
            continue
        vis = json.loads(vis_path.read_text(encoding="utf-8"))
        pred_by_idx = {str(f["frame_index"]): f["seat_states"] for f in vis["frames"]}

        total = 0
        correct = 0
        missing_samples = 0
        excl_ref_total = excl_ref_correct = 0
        excl_ref_core_total = excl_ref_core_correct = 0
        val_total = val_correct = 0
        val_core_total = val_core_correct = 0
        val_conf_mat: Counter[tuple[int, int]] = Counter()
        full_total = full_correct = 0
        partial_total = partial_correct = 0
        core_total = core_correct = 0
        conf_mat: Counter[tuple[int, int]] = Counter()  # (gt, pred)
        per_frame: dict[str, Any] = {}
        ref_frames = {"1", str(len(manifest["frames"]))}

        for fidx_str in sorted(merged_gt.keys(), key=int):
            gt_seats = merged_gt[fidx_str]
            pred_seats = pred_by_idx.get(fidx_str, {})
            f_tot = f_ok = 0
            mismatches = []
            is_ref_frame = fidx_str in ref_frames
            is_val_frame = fidx_str in val_frame_set
            for sid, gt_val in gt_seats.items():
                if sid not in roi_seats:
                    continue
                if sid not in pred_seats:
                    missing_samples += 1
                    continue
                pred_val = int(pred_seats[sid]["vision_state"])
                total += 1
                f_tot += 1
                conf_mat[(gt_val, pred_val)] += 1
                is_ok = pred_val == gt_val
                if is_ok:
                    correct += 1
                    f_ok += 1
                else:
                    mismatches.append({"seat_id": sid, "gt": gt_val, "pred": pred_val})

                if not is_ref_frame:
                    excl_ref_total += 1
                    if is_ok:
                        excl_ref_correct += 1

                if is_val_frame:
                    val_total += 1
                    val_conf_mat[(gt_val, pred_val)] += 1
                    if is_ok:
                        val_correct += 1

                if _is_core_seat(roi_seats[sid]):
                    core_total += 1
                    if is_ok:
                        core_correct += 1
                    if not is_ref_frame:
                        excl_ref_core_total += 1
                        if is_ok:
                            excl_ref_core_correct += 1
                    if is_val_frame:
                        val_core_total += 1
                        if is_ok:
                            val_core_correct += 1

                if roi_seats[sid]["person_only"]:
                    partial_total += 1
                    if is_ok:
                        partial_correct += 1
                else:
                    full_total += 1
                    if is_ok:
                        full_correct += 1

            per_frame[fidx_str] = {
                "frame_index": int(fidx_str),
                "timestamp": ts_by_idx.get(fidx_str),
                "matched": f_ok,
                "total": f_tot,
                "accuracy": round(f_ok / max(1, f_tot), 4),
                "mismatch_count": len(mismatches),
                "mismatches_preview": mismatches[:10],
                "gt_source": (
                    "seat_gt_pro" if used_full_seat_gt else ("human_gt" if used_file_gt else "benchmark")
                ),
            }

        for fidx_str, (sup_gt_seats, sup_src) in supplemental_frame_gt.items():
            pred_seats = pred_by_idx.get(fidx_str)
            if not pred_seats:
                continue
            per_frame[fidx_str] = _build_per_frame_entry(
                fidx_str,
                sup_gt_seats,
                pred_seats,
                roi_seats,
                ts_by_idx,
                sup_src,
            )

        per_frame = {k: per_frame[k] for k in sorted(per_frame.keys(), key=int)}

        # Per-class precision/recall/F1 for classes 0, 1, 2
        class_metrics: dict[str, Any] = {}
        f1_vals = []
        for cls_id in (0, 1, 2):
            tp = conf_mat[(cls_id, cls_id)]
            fp = sum(v for (g, p), v in conf_mat.items() if p == cls_id and g != cls_id)
            fn = sum(v for (g, p), v in conf_mat.items() if g == cls_id and p != cls_id)
            prec = round(tp / max(1, tp + fp), 4)
            rec = round(tp / max(1, tp + fn), 4)
            f1 = _compute_f1(tp, fp, fn)
            support = tp + fn
            class_metrics[str(cls_id)] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "support": support,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }
            if support > 0:
                f1_vals.append(f1)

        val_f1_vals = []
        if val_total > 0:
            for cls_id in (0, 1, 2):
                vtp = val_conf_mat[(cls_id, cls_id)]
                vfp = sum(v for (g, p), v in val_conf_mat.items() if p == cls_id and g != cls_id)
                vfn = sum(v for (g, p), v in val_conf_mat.items() if g == cls_id and p != cls_id)
                if vtp + vfn > 0:
                    val_f1_vals.append(_compute_f1(vtp, vfp, vfn))

        models_report[m] = {
            "model_name": m,
            "avg_ms_per_frame": vis.get("avg_ms_per_frame"),
            "total_samples": total,
            "missing_samples": missing_samples,
            "correct_samples": correct,
            "accuracy": round(correct / max(1, total), 4),
            "excl_ref_accuracy": round(excl_ref_correct / max(1, excl_ref_total), 4),
            "val_samples": val_total,
            "val_accuracy": round(val_correct / val_total, 4) if val_total > 0 else None,
            "val_core_accuracy": round(val_core_correct / val_core_total, 4) if val_core_total > 0 else None,
            "val_macro_f1": round(sum(val_f1_vals) / len(val_f1_vals), 4) if val_f1_vals else None,
            "core_accuracy": round(core_correct / max(1, core_total), 4),
            "excl_ref_core_accuracy": round(excl_ref_core_correct / max(1, excl_ref_core_total), 4),
            "full_accuracy": round(full_correct / max(1, full_total), 4),
            "partial_accuracy": round(partial_correct / max(1, partial_total), 4),
            "macro_f1": round(sum(f1_vals) / max(1, len(f1_vals)), 4),
            "person_precision": class_metrics["1"]["precision"],
            "person_recall": class_metrics["1"]["recall"],
            "items_precision": class_metrics["2"]["precision"],
            "items_recall": class_metrics["2"]["recall"],
            "class_metrics": class_metrics,
            "per_frame": per_frame,
        }

    per_frame_coverage = max((len(v.get("per_frame") or {}) for v in models_report.values()), default=0)
    out = {
        "image_source": image_source,
        "benchmark_frames": gt_payload["benchmark_frames"],
        "total_labeled_frames": gt_payload["total_labeled_frames"],
        "per_frame_coverage": per_frame_coverage,
        "total_seat_frame_samples": gt_payload["total_seat_frame_samples"],
        "models": models_report,
    }
    acc_name = (
        "c200_vision_accuracy.json"
        if image_source == "clean"
        else f"c200_vision_accuracy_{image_source}.json"
    )
    (cleaned_dir / acc_name).write_text(
        json.dumps(out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate C200 vision models against ground truth.")
    parser.add_argument(
        "--image-source",
        choices=list(VALID_IMAGE_SOURCES),
        default="clean",
        help="Vision output source to evaluate (clean or ai_restore).",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    report = evaluate_models_against_ground_truth(root / "data/cleaned", image_source=args.image_source)
    compact = {
        m: {
            "accuracy": v["accuracy"],
            "excl_ref_acc": v["excl_ref_accuracy"],
            "val_acc": v.get("val_accuracy"),
            "val_f1": v.get("val_macro_f1"),
            "core_acc": v["core_accuracy"],
            "full_acc": v["full_accuracy"],
            "partial_acc": v["partial_accuracy"],
            "macro_f1": v["macro_f1"],
            "person_prec": v["person_precision"],
            "person_rec": v["person_recall"],
            "items_prec": v["items_precision"],
            "items_rec": v["items_recall"],
            "missing": v["missing_samples"],
            "avg_ms": v["avg_ms_per_frame"],
        }
        for m, v in report["models"].items()
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
