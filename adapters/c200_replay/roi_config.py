from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from adapters.c200_replay.seat_profiles import save_c200_seat_profiles
from core.models import VisionCoverage


def _lerp(p0: tuple[float, float], p1: tuple[float, float], t: float) -> list[int]:
    return [round(p0[0] + (p1[0] - p0[0]) * t), round(p0[1] + (p1[1] - p0[1]) * t)]


def _interp_strip_polys(
    top_left: tuple[float, float],
    top_right: tuple[float, float],
    bot_left: tuple[float, float],
    bot_right: tuple[float, float],
    ts: list[float],
) -> list[list[list[int]]]:
    """Slice a quadrilateral strip along parametric divisions `ts` (0..1 left->right)."""
    polys: list[list[list[int]]] = []
    for t0, t1 in zip(ts[:-1], ts[1:]):
        polys.append(
            [
                _lerp(top_left, top_right, t0),
                _lerp(top_left, top_right, t1),
                _lerp(bot_left, bot_right, t1),
                _lerp(bot_left, bot_right, t0),
            ]
        )
    return polys


def build_c200_roi_config() -> dict[str, Any]:
    """Pixel-calibrated Polygon ROI configuration for C201 Southeast Corner (1280x720).

    Each monitored seat defines:
    - `vision_coverage`: FULL (3-state 0/1/2) or PARTIAL (person_only 0/1)
    - `person_only`: True for back-facing high-partition cubicles (no desk visibility)
    - `desk_poly`: desktop surface polygon for personal_item detection (None for PARTIAL)
    - `seat_poly`: seated person torso/head + chair polygon for person assignment
    - `depth_rank`: larger = closer to camera (near-to-far priority for oblique anti-occlusion)
    """
    seats: dict[str, dict[str, Any]] = {}

    def add_seat(
        seat_id: str,
        coverage: VisionCoverage,
        seat_poly: list[list[int]],
        desk_poly: list[list[int]] | None,
        depth_rank: int,
        zone_group: str,
    ) -> None:
        seats[seat_id] = {
            "seat_id": seat_id,
            "vision_coverage": coverage.value,
            "person_only": coverage == VisionCoverage.PARTIAL,
            "desk_poly": desk_poly,
            "seat_poly": seat_poly,
            "depth_rank": depth_rank,
            "zone_group": zone_group,
        }

    # =========================================================================
    # A. Right Column: East-Window High-Partition Single Cubicles (Clusters 4, 5, 6)
    # =========================================================================
    # Cluster 6 (Closest to camera: 021, 022 back PARTIAL; 023, 024 front FULL)
    add_seat(
        "LC2-E-024",
        VisionCoverage.FULL,
        seat_poly=[[788, 396], [1004, 386], [1004, 648], [790, 648]],
        desk_poly=[[792, 428], [984, 412], [1008, 464], [794, 484]],
        depth_rank=100,
        zone_group="right_cluster_6_front",
    )
    add_seat(
        "LC2-E-023",
        VisionCoverage.FULL,
        seat_poly=[[1026, 384], [1228, 372], [1228, 600], [1026, 600]],
        desk_poly=[[1024, 412], [1192, 392], [1224, 444], [1034, 464]],
        depth_rank=100,
        zone_group="right_cluster_6_front",
    )
    add_seat(
        "LC2-E-022",
        VisionCoverage.PARTIAL,
        seat_poly=[[828, 296], [946, 290], [948, 352], [826, 356]],
        desk_poly=None,
        depth_rank=85,
        zone_group="right_cluster_6_back",
    )
    add_seat(
        "LC2-E-021",
        VisionCoverage.PARTIAL,
        seat_poly=[[992, 276], [1116, 270], [1118, 344], [990, 348]],
        desk_poly=None,
        depth_rank=85,
        zone_group="right_cluster_6_back",
    )

    # Cluster 5 (Mid-near: 017, 018 back PARTIAL; 019, 020 front FULL)
    add_seat(
        "LC2-E-020",
        VisionCoverage.FULL,
        seat_poly=[[742, 200], [894, 194], [894, 340], [742, 346]],
        desk_poly=[[744, 236], [886, 228], [894, 256], [744, 266]],
        depth_rank=75,
        zone_group="right_cluster_5_front",
    )
    add_seat(
        "LC2-E-019",
        VisionCoverage.FULL,
        seat_poly=[[906, 192], [1042, 186], [1042, 326], [906, 332]],
        desk_poly=[[908, 228], [1038, 220], [1042, 250], [912, 256]],
        depth_rank=75,
        zone_group="right_cluster_5_front",
    )
    add_seat(
        "LC2-E-018",
        VisionCoverage.PARTIAL,
        seat_poly=[[778, 150], [864, 146], [866, 188], [776, 192]],
        desk_poly=None,
        depth_rank=62,
        zone_group="right_cluster_5_back",
    )
    add_seat(
        "LC2-E-017",
        VisionCoverage.PARTIAL,
        seat_poly=[[912, 144], [1006, 140], [1006, 186], [912, 188]],
        desk_poly=None,
        depth_rank=62,
        zone_group="right_cluster_5_back",
    )

    # Cluster 4 (Mid: 013, 014 back PARTIAL; 015, 016 front FULL)
    add_seat(
        "LC2-E-016",
        VisionCoverage.FULL,
        seat_poly=[[714, 94], [812, 90], [814, 186], [714, 190]],
        desk_poly=[[716, 118], [810, 114], [812, 134], [716, 140]],
        depth_rank=52,
        zone_group="right_cluster_4_front",
    )
    add_seat(
        "LC2-E-015",
        VisionCoverage.FULL,
        seat_poly=[[820, 88], [916, 84], [916, 180], [820, 184]],
        desk_poly=[[822, 112], [912, 108], [914, 128], [824, 134]],
        depth_rank=52,
        zone_group="right_cluster_4_front",
    )
    add_seat(
        "LC2-E-014",
        VisionCoverage.PARTIAL,
        seat_poly=[[714, 56], [790, 54], [790, 90], [714, 92]],
        desk_poly=None,
        depth_rank=42,
        zone_group="right_cluster_4_back",
    )
    add_seat(
        "LC2-E-013",
        VisionCoverage.PARTIAL,
        seat_poly=[[796, 52], [866, 50], [866, 86], [796, 88]],
        desk_poly=None,
        depth_rank=42,
        zone_group="right_cluster_4_back",
    )

    # =========================================================================
    # B. Left Column: Double-Sided 6-Seat Long Tables (Tables 7, 6, 5)
    # =========================================================================

    # --- Table 7 (Closest: visible seats 105..108 south FULL, 097..100 north FULL) ---
    # 101..104 are clipped by the left frame edge -> NO_CAMERA
    # Parametric divisions across the visible 4-seat span (middle + right boards, left->right):
    t7_ts = [0.0, 0.24, 0.48, 0.74, 1.0]
    t7_south_desks = _interp_strip_polys((52, 466), (546, 444), (36, 524), (536, 504), t7_ts)
    t7_south_seats = _interp_strip_polys((30, 446), (542, 444), (10, 668), (532, 636), t7_ts)
    for seat_id, d_poly, s_poly in zip(
        ["LC2-E-105", "LC2-E-106", "LC2-E-107", "LC2-E-108"], t7_south_desks, t7_south_seats
    ):
        add_seat(seat_id, VisionCoverage.FULL, s_poly, d_poly, depth_rank=98, zone_group="left_table_7_south")

    t7_north_desks = _interp_strip_polys((70, 424), (556, 400), (58, 466), (546, 444), t7_ts)
    t7_north_seats = _interp_strip_polys((78, 372), (550, 350), (62, 466), (546, 444), t7_ts)
    for seat_id, d_poly, s_poly in zip(
        ["LC2-E-100", "LC2-E-099", "LC2-E-098", "LC2-E-097"], t7_north_desks, t7_north_seats
    ):
        add_seat(seat_id, VisionCoverage.FULL, s_poly, d_poly, depth_rank=88, zone_group="left_table_7_north")

    # --- Table 6 (Mid-near: ALL 12 seats in frame: 091..096 south FULL, 085..090 north FULL) ---
    # Three desk boards: left post ~x=114, mid-left ~262, mid-right ~424, right ~594
    t6_ts = [0.0, 0.155, 0.31, 0.475, 0.645, 0.82, 1.0]
    t6_south_desks = _interp_strip_polys((104, 292), (594, 240), (96, 328), (588, 274), t6_ts)
    t6_south_seats = _interp_strip_polys((92, 260), (590, 212), (76, 396), (580, 356), t6_ts)
    for seat_id, d_poly, s_poly in zip(
        ["LC2-E-091", "LC2-E-092", "LC2-E-093", "LC2-E-094", "LC2-E-095", "LC2-E-096"],
        t6_south_desks,
        t6_south_seats,
    ):
        add_seat(seat_id, VisionCoverage.FULL, s_poly, d_poly, depth_rank=72, zone_group="left_table_6_south")

    t6_north_desks = _interp_strip_polys((124, 264), (598, 218), (114, 290), (594, 240), t6_ts)
    t6_north_seats = _interp_strip_polys((132, 224), (598, 182), (116, 290), (594, 240), t6_ts)
    for seat_id, d_poly, s_poly in zip(
        ["LC2-E-090", "LC2-E-089", "LC2-E-088", "LC2-E-087", "LC2-E-086", "LC2-E-085"],
        t6_north_desks,
        t6_north_seats,
    ):
        add_seat(seat_id, VisionCoverage.FULL, s_poly, d_poly, depth_rank=64, zone_group="left_table_6_north")

    # --- Table 5 (Mid: 079..084 south FULL, 073..078 north PARTIAL due to distance/divider) ---
    t5_ts = [0.0, 0.16, 0.32, 0.49, 0.66, 0.83, 1.0]
    t5_south_desks = _interp_strip_polys((256, 174), (618, 136), (250, 198), (616, 156), t5_ts)
    t5_south_seats = _interp_strip_polys((248, 148), (616, 114), (240, 232), (612, 200), t5_ts)
    for seat_id, d_poly, s_poly in zip(
        ["LC2-E-079", "LC2-E-080", "LC2-E-081", "LC2-E-082", "LC2-E-083", "LC2-E-084"],
        t5_south_desks,
        t5_south_seats,
    ):
        add_seat(seat_id, VisionCoverage.FULL, s_poly, d_poly, depth_rank=50, zone_group="left_table_5_south")

    t5_north_seats = _interp_strip_polys((262, 132), (620, 100), (256, 174), (618, 136), t5_ts)
    for seat_id, s_poly in zip(
        ["LC2-E-078", "LC2-E-077", "LC2-E-076", "LC2-E-075", "LC2-E-074", "LC2-E-073"],
        t5_north_seats,
    ):
        add_seat(seat_id, VisionCoverage.PARTIAL, s_poly, None, depth_rank=44, zone_group="left_table_5_north")

    # Explicit coverage summary for all 108 seats (unlisted far seats = BLIND, clipped edge = NO_CAMERA)
    all_coverages: dict[str, str] = {}
    no_camera_seats = {"LC2-E-101", "LC2-E-102", "LC2-E-103", "LC2-E-104"}
    for i in range(1, 109):
        sid = f"LC2-E-{i:03d}"
        if sid in seats:
            all_coverages[sid] = seats[sid]["vision_coverage"]
        elif sid in no_camera_seats:
            all_coverages[sid] = VisionCoverage.NO_CAMERA.value
        else:
            all_coverages[sid] = VisionCoverage.BLIND.value

    return {
        "camera_id": "C201-SE",
        "zone": "C200-东区（E）",
        "image_width": 1280,
        "image_height": 720,
        "summary": {
            "total_zone_seats": 108,
            "monitored_seats": len(seats),
            "full_seats": sum(1 for s in seats.values() if s["vision_coverage"] == "FULL"),
            "partial_seats": sum(1 for s in seats.values() if s["vision_coverage"] == "PARTIAL"),
            "blind_seats": sum(1 for v in all_coverages.values() if v == "BLIND"),
            "no_camera_seats": sum(1 for v in all_coverages.values() if v == "NO_CAMERA"),
        },
        "seats": seats,
        "all_seat_coverages": all_coverages,
    }


def render_roi_overlay(image_path: Path, roi_config: dict[str, Any], output_path: Path) -> None:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    overlay = img.copy()

    for seat_id, spec in roi_config["seats"].items():
        cov = spec["vision_coverage"]
        short_id = seat_id.split("-")[-1]
        # FULL: cyan desk + green seat outline; PARTIAL: orange person-only polygon
        if cov == "FULL" and spec["desk_poly"]:
            d_pts = np.array(spec["desk_poly"], dtype=np.int32)
            s_pts = np.array(spec["seat_poly"], dtype=np.int32)
            cv2.fillPoly(overlay, [d_pts], (255, 220, 0))  # bright cyan-ish tint for desk
            cv2.polylines(img, [s_pts], True, (60, 220, 60), 1)
            cv2.polylines(img, [d_pts], True, (255, 255, 0), 2)
            cx = int(d_pts[:, 0].mean())
            cy = int(d_pts[:, 1].mean())
            label = short_id
            color = (0, 255, 255)
        else:
            s_pts = np.array(spec["seat_poly"], dtype=np.int32)
            cv2.fillPoly(overlay, [s_pts], (0, 140, 255))  # orange tint for PARTIAL
            cv2.polylines(img, [s_pts], True, (0, 165, 255), 2)
            cx = int(s_pts[:, 0].mean())
            cy = int(s_pts[:, 1].mean())
            label = f"{short_id}P"
            color = (0, 200, 255)

        cv2.putText(img, label, (cx - 14, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 3)
        cv2.putText(img, label, (cx - 14, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1)

    blended = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
    # Legend bar
    cv2.rectangle(blended, (10, 8), (540, 34), (0, 0, 0), -1)
    cv2.putText(
        blended,
        "Cyan=FULL Desk | Green=Seat | Orange(P)=PARTIAL(person_only)",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), blended)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    cleaned_dir = root / "data/cleaned"
    roi_cfg = build_c200_roi_config()

    roi_path = cleaned_dir / "c200_roi_config.json"
    roi_path.write_text(json.dumps(roi_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    profiles_path = cleaned_dir / "c200_seat_profiles.json"
    save_c200_seat_profiles(profiles_path, roi_coverages=roi_cfg["all_seat_coverages"])

    for src, dst in [
        ("2026-10-29_08-05-43_001.jpg", "roi_overlay_001.jpg"),
        ("2026-10-29_11-27-52_041.jpg", "roi_overlay_041.jpg"),
        ("2026-10-29_14-45-27_080.jpg", "roi_overlay_080.jpg"),
    ]:
        render_roi_overlay(root / "data/pic_clean" / src, roi_cfg, cleaned_dir / dst)

    print(json.dumps(roi_cfg["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
