from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

from adapters.c200_replay.booking_adapter import C200ReplayBookingAdapter
from core.models import BookingStatus, VisionState

# Standard COCO classes mapped to generic library occupancy targets (no fine-tuning baseline)
PERSON_CLASS_ID = 0
ITEM_CLASS_IDS = {
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    28: "suitcase",
    39: "bottle",
    41: "cup",
    63: "laptop",
    64: "mouse",
    66: "keyboard",
    67: "cell phone",
    73: "book",
}


def _point_in_poly(x: float, y: float, poly: np.ndarray) -> bool:
    return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


def _bbox_poly_overlap_ratio(bbox: list[float], poly: np.ndarray) -> float:
    """Compute fraction of bbox area overlapping a polygon (fast local mask)."""
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    # Fast reject using polygon bounding box
    px1, py1 = int(poly[:, 0].min()), int(poly[:, 1].min())
    px2, py2 = int(poly[:, 0].max()), int(poly[:, 1].max())
    ix1, iy1 = max(x1, px1), max(y1, py1)
    ix2, iy2 = min(x2, px2), min(y2, py2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    roi_w, roi_h = ix2 - ix1, iy2 - iy1
    shifted = poly.copy()
    shifted[:, 0] -= ix1
    shifted[:, 1] -= iy1
    mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.fillPoly(mask, [shifted], 1)
    inter = int(mask.sum())
    return inter / float(bw * bh)


def map_detections_to_seats(
    detections: list[dict[str, Any]],
    roi_seats: dict[str, dict[str, Any]],
    person_conf: float = 0.25,
    item_conf: float = 0.20,
) -> dict[str, dict[str, Any]]:
    """Map generic YOLO detections to per-seat vision states (0/1/2/-1).

    Anti-oblique-occlusion strategy:
    - Persons are assigned greedily in near-to-far `depth_rank` descending order
      using torso/center anchors so front-row bodies don't bleed into back-row ROIs.
    - PARTIAL seats (`person_only=True`) only output 0 or 1, never 2.
    """
    seat_order = sorted(
        roi_seats.values(),
        key=lambda s: (-int(s["depth_rank"]), s["seat_id"]),
    )
    seat_polys = {
        s["seat_id"]: np.array(s["seat_poly"], dtype=np.int32) for s in seat_order
    }
    desk_polys = {
        s["seat_id"]: np.array(s["desk_poly"], dtype=np.int32)
        for s in seat_order
        if s.get("desk_poly")
    }

    persons = [
        d for d in detections if d["category"] == "person" and d["conf"] >= person_conf
    ]
    items = [
        d for d in detections if d["category"] == "personal_item" and d["conf"] >= item_conf
    ]

    # Sort persons by highest confidence first, assign each person to best matching seat (near-to-far)
    assigned_person_per_seat: dict[str, list[dict[str, Any]]] = {
        s["seat_id"]: [] for s in seat_order
    }
    for p in sorted(persons, key=lambda d: -d["conf"]):
        x1, y1, x2, y2 = p["bbox"]
        cx = 0.5 * (x1 + x2)
        torso_y = y1 + 0.50 * (y2 - y1)
        lower_y = y1 + 0.70 * (y2 - y1)
        best_seat_id: str | None = None
        best_score = 0.0

        for s in seat_order:
            sid = s["seat_id"]
            poly = seat_polys[sid]
            anchor_hit = _point_in_poly(cx, torso_y, poly) or _point_in_poly(cx, lower_y, poly)
            overlap = _bbox_poly_overlap_ratio(p["bbox"], poly)
            if not anchor_hit and overlap < 0.35:
                continue
            # Prefer anchor hit + higher overlap + closer depth_rank
            score = (1.0 if anchor_hit else 0.0) + overlap + (s["depth_rank"] * 0.001)
            if score > best_score:
                best_score = score
                best_seat_id = sid

        if best_seat_id is not None:
            assigned_person_per_seat[best_seat_id].append(p)

    # Assign personal items to FULL desk polygons
    assigned_items_per_seat: dict[str, list[dict[str, Any]]] = {
        s["seat_id"]: [] for s in seat_order
    }
    for it in items:
        x1, y1, x2, y2 = it["bbox"]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        best_sid: str | None = None
        best_ov = 0.0
        for s in seat_order:
            sid = s["seat_id"]
            if s["person_only"] or sid not in desk_polys:
                continue
            dpoly = desk_polys[sid]
            in_desk = _point_in_poly(cx, cy, dpoly)
            ov = _bbox_poly_overlap_ratio(it["bbox"], dpoly)
            if in_desk or ov >= 0.25:
                score = (1.0 if in_desk else 0.0) + ov
                if score > best_ov:
                    best_ov = score
                    best_sid = sid
        if best_sid is not None:
            assigned_items_per_seat[best_sid].append(it)

    results: dict[str, dict[str, Any]] = {}
    for s in seat_order:
        sid = s["seat_id"]
        p_hits = assigned_person_per_seat[sid]
        i_hits = assigned_items_per_seat[sid]
        if p_hits:
            max_conf = max(d["conf"] for d in p_hits)
            results[sid] = {
                "vision_state": VisionState.OCCUPIED.value,
                "confidence": round(max_conf, 4),
                "person_count": len(p_hits),
                "item_labels": [d["label"] for d in i_hits],
            }
        elif (not s["person_only"]) and i_hits:
            max_conf = max(d["conf"] for d in i_hits)
            results[sid] = {
                "vision_state": VisionState.ITEMS_ONLY.value,
                "confidence": round(max_conf, 4),
                "person_count": 0,
                "item_labels": [d["label"] for d in i_hits],
            }
        else:
            results[sid] = {
                "vision_state": VisionState.EMPTY.value,
                "confidence": 1.0,
                "person_count": 0,
                "item_labels": [],
            }
    return results


def render_vision_qa(
    image_path: Path,
    roi_seats: dict[str, dict[str, Any]],
    seat_states: dict[str, dict[str, Any]],
    detections: list[dict[str, Any]],
    title: str,
    output_path: Path,
) -> None:
    img = cv2.imread(str(image_path))
    overlay = img.copy()

    # Draw raw YOLO detections lightly
    for d in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox"]]
        color = (0, 220, 0) if d["category"] == "person" else (255, 180, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1)

    state_colors = {
        0: (170, 170, 170),  # EMPTY gray
        1: (60, 210, 60),    # OCCUPIED green
        2: (0, 165, 255),    # ITEMS_ONLY orange
        -1: (0, 0, 220),     # UNCERTAIN red
    }
    for sid, spec in roi_seats.items():
        st = seat_states[sid]["vision_state"]
        color = state_colors[st]
        poly = np.array(spec["desk_poly"] or spec["seat_poly"], dtype=np.int32)
        cv2.fillPoly(overlay, [poly], color)
        cv2.polylines(img, [poly], True, color, 2)
        cx, cy = int(poly[:, 0].mean()), int(poly[:, 1].mean())
        tag = f"{sid.split('-')[-1]}:{st}"
        cv2.putText(img, tag, (cx - 18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 3)
        cv2.putText(img, tag, (cx - 18, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1)

    blended = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
    cv2.rectangle(blended, (10, 8), (640, 34), (0, 0, 0), -1)
    cv2.putText(
        blended,
        f"{title} | 0=Empty(Gray) 1=Person(Green) 2=ItemsOnly(Orange)",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 255),
        1,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), blended)


def run_model_baseline(
    model_name: str,
    weights_path: Path,
    manifest: dict[str, Any],
    roi_cfg: dict[str, Any],
    booking_adapter: C200ReplayBookingAdapter,
    pic_clean_dir: Path,
    cleaned_dir: Path,
    imgsz: int = 1280,
) -> dict[str, Any]:
    model = YOLO(str(weights_path))
    roi_seats = roi_cfg["seats"]
    target_classes = [PERSON_CLASS_ID, *ITEM_CLASS_IDS.keys()]

    frames_out: list[dict[str, Any]] = []
    state_counter: Counter[int] = Counter()
    full_item_only_hits = 0
    checked_in_total = 0
    checked_in_person_detected = 0
    free_total = 0
    free_empty_or_item = 0

    t0 = time.perf_counter()
    for frame in manifest["frames"]:
        cf = Path(frame["clean_file"])
        img_path = cf if cf.is_absolute() else (pic_clean_dir.parent.parent / cf if str(cf).startswith("data/") else pic_clean_dir / cf)
        preds = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=0.20,
            classes=target_classes,
            verbose=False,
        )[0]

        detections: list[dict[str, Any]] = []
        if preds.boxes is not None and len(preds.boxes) > 0:
            xyxy = preds.boxes.xyxy.cpu().numpy()
            confs = preds.boxes.conf.cpu().numpy()
            clss = preds.boxes.cls.cpu().numpy().astype(int)
            for box, cf, cl in zip(xyxy, confs, clss):
                if cl == PERSON_CLASS_ID:
                    cat, lbl = "person", "person"
                else:
                    cat, lbl = "personal_item", ITEM_CLASS_IDS.get(int(cl), str(cl))
                detections.append(
                    {
                        "category": cat,
                        "label": lbl,
                        "conf": round(float(cf), 4),
                        "bbox": [round(float(v), 1) for v in box.tolist()],
                    }
                )

        seat_states = map_detections_to_seats(detections, roi_seats)
        for sid, res in seat_states.items():
            st = res["vision_state"]
            state_counter[st] += 1
            if st == 2:
                full_item_only_hits += 1

        # Cross-consistency metrics against causal booking state at exact frame timestamp
        at_dt = datetime.fromisoformat(frame["timestamp"])
        b_states = booking_adapter.get_all_booking_states(at_dt)
        for sid, res in seat_states.items():
            bs = b_states[sid].booking_status
            vs = res["vision_state"]
            if bs == BookingStatus.CHECKED_IN:
                checked_in_total += 1
                if vs == 1:
                    checked_in_person_detected += 1
            elif bs == BookingStatus.FREE:
                free_total += 1
                if vs in (0, 2):
                    free_empty_or_item += 1

        frames_out.append(
            {
                "frame_index": frame["frame_index"],
                "timestamp": frame["timestamp"],
                "clean_file": frame["clean_file"],
                "detections": detections,
                "seat_states": seat_states,
            }
        )

        # Save visual QA on highlight frames 041 (11:27:52) and 080 (14:45:27)
        if frame["frame_index"] in (41, 80):
            render_vision_qa(
                img_path,
                roi_seats,
                seat_states,
                detections,
                title=f"{model_name} imgsz={imgsz} | #{frame['frame_index']:03d} {frame['timestamp']}",
                output_path=cleaned_dir / f"yolo_qa_{frame['frame_index']:03d}_{model_name}.jpg",
            )

    elapsed = time.perf_counter() - t0
    out_payload = {
        "model_name": model_name,
        "weights": weights_path.name,
        "imgsz": imgsz,
        "total_frames": len(frames_out),
        "monitored_seats": len(roi_seats),
        "elapsed_sec": round(elapsed, 2),
        "avg_ms_per_frame": round((elapsed / max(1, len(frames_out))) * 1000, 1),
        "frames": frames_out,
    }
    (cleaned_dir / f"c200_vision_{model_name}.json").write_text(
        json.dumps(out_payload, ensure_ascii=False),
        encoding="utf-8",
    )

    return {
        "model_name": model_name,
        "imgsz": imgsz,
        "elapsed_sec": round(elapsed, 2),
        "avg_ms_per_frame": round((elapsed / max(1, len(frames_out))) * 1000, 1),
        "state_counts": {str(k): v for k, v in sorted(state_counter.items())},
        "items_only_seat_frames": full_item_only_hits,
        "checked_in_total_seat_frames": checked_in_total,
        "checked_in_person_recall_proxy": round(
            checked_in_person_detected / max(1, checked_in_total), 4
        ),
        "free_total_seat_frames": free_total,
        "free_non_person_rate_proxy": round(
            free_empty_or_item / max(1, free_total), 4
        ),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Run yolo11n and yolo11s baseline on 175 C200 frames.")
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args()

    cleaned_dir = root / "data/cleaned"
    pic_clean_dir = root / "data/pic_clean"
    weights_dir = root / "test_yolo/weights"

    manifest = json.loads((cleaned_dir / "c200_frames_manifest.json").read_text(encoding="utf-8"))
    roi_cfg = json.loads((cleaned_dir / "c200_roi_config.json").read_text(encoding="utf-8"))
    booking_adapter = C200ReplayBookingAdapter.from_cleaned_dir(cleaned_dir)

    report = {}
    for model_name in ("yolo11n", "yolo11s"):
        summary = run_model_baseline(
            model_name=model_name,
            weights_path=weights_dir / f"{model_name}.pt",
            manifest=manifest,
            roi_cfg=roi_cfg,
            booking_adapter=booking_adapter,
            pic_clean_dir=pic_clean_dir,
            cleaned_dir=cleaned_dir,
            imgsz=args.imgsz,
        )
        report[model_name] = summary

    (cleaned_dir / "c200_yolo_baseline_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
