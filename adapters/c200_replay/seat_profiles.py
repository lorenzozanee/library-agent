from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.models import VisionCoverage


def build_c200_seat_profiles(roi_coverages: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Build static environment profiles for all 108 C200 East seats (LC2-E-001 ~ LC2-E-108).

    Floorplan coordinate system (normalized grid for frontend 2D map rendering):
    - Left column (7 double-sided 6-seat tables, LC2-E-025..108): x in 0..5, y in 0..13
    - Center aisle: x = 6
    - Right column (6 clusters of 2x2 high-partition cubicles, LC2-E-001..024): x in 7..8, y in 0..11
    """
    cov_map = roi_coverages or {}
    profiles: list[dict[str, Any]] = []

    # Structural pillars verified from C200 floorplan:
    # East side (near right cubicles): between clusters 1/2 (003/005), 3/4 (011/013), 5/6 (019/021)
    # West side (near left tables): between tables 1/2 (031/042), south of table 4 (067/078), between tables 6/7 (091/102)
    east_pillar_seats = {"LC2-E-003", "LC2-E-005", "LC2-E-011", "LC2-E-013", "LC2-E-019", "LC2-E-021"}
    west_pillar_seats = {
        "LC2-E-031",
        "LC2-E-042",
        "LC2-E-067",
        "LC2-E-078",
        "LC2-E-091",
        "LC2-E-102",
    }

    # 1) Right column: 6 clusters x 4 seats = LC2-E-001..024 (north -> south)
    # Within each 2-seat row: right = odd (against east window), left = even (aisle side)
    # Like the left long tables, desks sit in the middle of each cluster:
    # - North row (row_side="north", base/base+1): seated on north side facing south (toward camera; desk occluded by high partition -> PARTIAL)
    # - South row (row_side="south", base+2/base+3): seated on south side facing north (back to camera; cubicle opens toward camera -> FULL)
    for cluster_idx in range(6):
        base = cluster_idx * 4 + 1
        row_defs = [
            (base, "right", "north", "south", cluster_idx * 2),
            (base + 1, "left", "north", "south", cluster_idx * 2),
            (base + 2, "right", "south", "north", cluster_idx * 2 + 1),
            (base + 3, "left", "south", "north", cluster_idx * 2 + 1),
        ]
        for num, side, row_side, facing, grid_y in row_defs:
            seat_id = f"LC2-E-{num:03d}"
            is_right_window = side == "right"
            default_cov = (
                VisionCoverage.BLIND.value
                if cluster_idx < 3
                else (
                    VisionCoverage.PARTIAL.value
                    if row_side == "north"
                    else VisionCoverage.FULL.value
                )
            )
            profiles.append(
                {
                    "seat_id": seat_id,
                    "building": "主馆",
                    "floor": "二楼",
                    "zone": "C200-东区（E）",
                    "sub_zone": "靠窗单人卡座区",
                    "is_reservable": True,
                    "desk_type": "单人高隔板卡座",
                    "quiet_level": "静音偏好区",
                    "quiet_score": 5,
                    "has_power": True,
                    "is_window": True,
                    "window_proximity": "贴窗位" if is_right_window else "近窗位",
                    "window_orientation": "东",
                    "morning_east_sun": is_right_window,
                    "afternoon_west_sun": False,
                    "is_aisle": not is_right_window,
                    "near_pillar": seat_id in east_pillar_seats,
                    "facing": facing,
                    "cluster_index": cluster_idx + 1,
                    "vision_coverage": cov_map.get(seat_id, default_cov),
                    "layout_pos": {"x": 8 if is_right_window else 7, "y": grid_y},
                }
            )

    # 2) Left column: 7 double-sided 6-seat long tables = LC2-E-025..108 (snake per table)
    # North row (facing south): right -> left (x=5..0)
    # South row (facing north): left -> right (x=0..5)
    for table_idx in range(7):
        base = 25 + table_idx * 12
        # North row: base..base+5 from right (x=5) to left (x=0)
        for offset in range(6):
            num = base + offset
            seat_id = f"LC2-E-{num:03d}"
            grid_x = 5 - offset
            grid_y = table_idx * 2
            default_cov = (
                VisionCoverage.BLIND.value if table_idx < 4 else VisionCoverage.FULL.value
            )
            profiles.append(
                {
                    "seat_id": seat_id,
                    "building": "主馆",
                    "floor": "二楼",
                    "zone": "C200-东区（E）",
                    "sub_zone": "双面长桌阅览区",
                    "is_reservable": True,
                    "desk_type": "六人双面长桌",
                    "quiet_level": "普通阅览区",
                    "quiet_score": 3,
                    "has_power": True,
                    "is_window": False,
                    "window_proximity": "非靠窗",
                    "window_orientation": None,
                    "morning_east_sun": False,
                    "afternoon_west_sun": False,
                    "is_aisle": grid_x == 5,
                    "near_pillar": seat_id in west_pillar_seats,
                    "facing": "south",
                    "table_index": table_idx + 1,
                    "vision_coverage": cov_map.get(seat_id, default_cov),
                    "layout_pos": {"x": grid_x, "y": grid_y},
                }
            )
        # South row: base+6..base+11 from left (x=0) to right (x=5)
        for offset in range(6):
            num = base + 6 + offset
            seat_id = f"LC2-E-{num:03d}"
            grid_x = offset
            grid_y = table_idx * 2 + 1
            default_cov = (
                VisionCoverage.BLIND.value if table_idx < 4 else VisionCoverage.FULL.value
            )
            profiles.append(
                {
                    "seat_id": seat_id,
                    "building": "主馆",
                    "floor": "二楼",
                    "zone": "C200-东区（E）",
                    "sub_zone": "双面长桌阅览区",
                    "is_reservable": True,
                    "desk_type": "六人双面长桌",
                    "quiet_level": "普通阅览区",
                    "quiet_score": 3,
                    "has_power": True,
                    "is_window": False,
                    "window_proximity": "非靠窗",
                    "window_orientation": None,
                    "morning_east_sun": False,
                    "afternoon_west_sun": False,
                    "is_aisle": grid_x == 5,
                    "near_pillar": seat_id in west_pillar_seats,
                    "facing": "north",
                    "table_index": table_idx + 1,
                    "vision_coverage": cov_map.get(seat_id, default_cov),
                    "layout_pos": {"x": grid_x, "y": grid_y},
                }
            )

    profiles.sort(key=lambda p: p["seat_id"])
    return profiles


def save_c200_seat_profiles(output_path: Path, roi_coverages: dict[str, str] | None = None) -> list[dict[str, Any]]:
    profiles = build_c200_seat_profiles(roi_coverages=roi_coverages)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
    return profiles


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    out = root / "data/cleaned/c200_seat_profiles.json"
    profs = save_c200_seat_profiles(out)
    print(f"Saved {len(profs)} seat profiles to {out}")
