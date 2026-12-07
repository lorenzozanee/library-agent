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
    pad_x: int = 0,
    pad_top: int = 0,
    pad_bot: int = 0,
) -> list[list[list[int]]]:
    """Slice a quadrilateral strip along parametric divisions `ts` with optional overlap padding."""
    polys: list[list[list[int]]] = []
    for t0, t1 in zip(ts[:-1], ts[1:]):
        tl = _lerp(top_left, top_right, t0)
        tr = _lerp(top_left, top_right, t1)
        br = _lerp(bot_left, bot_right, t1)
        bl = _lerp(bot_left, bot_right, t0)
        polys.append(
            [
                [max(0, tl[0] - pad_x), max(0, tl[1] - pad_top)],
                [min(1279, tr[0] + pad_x), max(0, tr[1] - pad_top)],
                [min(1279, br[0] + pad_x), min(719, br[1] + pad_bot)],
                [max(0, bl[0] - pad_x), min(719, bl[1] + pad_bot)],
            ]
        )
    return polys


def build_c200_roi_config() -> dict[str, Any]:
    """Upgraded overlapping multi-polygon ROI configuration for C201 SE camera (1280x720).

    Covers 68 visible seats (38 FULL + 30 PARTIAL), allowing natural polygon overlap:
    - Each seat defines `person_polys` (list of composite polygons covering head/torso/chair/desk)
      and `desk_polys` (list of desktop polygons for item detection on FULL seats; empty on PARTIAL).
    - Exposed seats (south long tables & front right cubicles) cover full desk + chair + head/torso.
    - North-row long tables (facing camera behind glass divider) explicitly extend upward above the
      divider to capture seated/leaning heads & shoulders without bleeding into south-row seats.
    - Back-facing high-partition cubicles (PARTIAL) tightly target the head/shoulder peeking zone.
    - Keeps legacy `seat_poly` / `desk_poly` aliases for backwards-compatible canvas/crop rendering.
    """
    seats: dict[str, dict[str, Any]] = {}

    def add_seat(
        seat_id: str,
        coverage: VisionCoverage,
        person_polys: list[list[list[int]]],
        desk_polys: list[list[list[int]]],
        depth_rank: int,
        zone_group: str,
        anchor_mode: str = "center",  # "upper" (behind divider/partition) | "center" (full exposed)
    ) -> None:
        seats[seat_id] = {
            "seat_id": seat_id,
            "vision_coverage": coverage.value,
            "person_only": coverage == VisionCoverage.PARTIAL,
            "anchor_mode": anchor_mode,
            "person_polys": person_polys,
            "desk_polys": desk_polys,
            # Legacy primary polygon aliases for simple renderers
            "seat_poly": person_polys[0],
            "desk_poly": desk_polys[0] if desk_polys else None,
            "depth_rank": depth_rank,
            "zone_group": zone_group,
        }

    # =========================================================================
    # A. Right Column: East-Window High-Partition Single Cubicles (Clusters 2..6 = 18 seats)
    # =========================================================================
    # Cluster 6 (Closest: 023/024 front FULL, 021/022 back PARTIAL head-only)
    add_seat(
        "LC2-E-024",
        VisionCoverage.FULL,
        person_polys=[
            [[786, 390], [1006, 380], [1012, 656], [786, 656]],  # full desk + head + chair
        ],
        desk_polys=[[[792, 424], [986, 408], [1008, 464], [794, 484]]],
        depth_rank=100,
        zone_group="right_cluster_6_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-023",
        VisionCoverage.FULL,
        person_polys=[
            [[1024, 378], [1234, 368], [1234, 620], [1024, 620]],  # full desk + seated body + chair
        ],
        desk_polys=[[[1024, 408], [1194, 388], [1224, 444], [1034, 464]]],
        depth_rank=100,
        zone_group="right_cluster_6_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-022",
        VisionCoverage.PARTIAL,
        person_polys=[[[820, 286], [952, 280], [954, 356], [818, 360]]],
        desk_polys=[],
        depth_rank=85,
        zone_group="right_cluster_6_back",
        anchor_mode="upper",
    )
    add_seat(
        "LC2-E-021",
        VisionCoverage.PARTIAL,
        person_polys=[[[986, 266], [1124, 260], [1126, 348], [984, 352]]],
        desk_polys=[],
        depth_rank=85,
        zone_group="right_cluster_6_back",
        anchor_mode="upper",
    )

    # Cluster 5 (Mid-near: 019/020 front FULL, 017/018 back PARTIAL)
    add_seat(
        "LC2-E-020",
        VisionCoverage.FULL,
        person_polys=[[[740, 198], [898, 192], [898, 350], [740, 356]]],
        desk_polys=[[[744, 234], [888, 226], [896, 258], [744, 268]]],
        depth_rank=75,
        zone_group="right_cluster_5_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-019",
        VisionCoverage.FULL,
        person_polys=[[[904, 190], [1046, 184], [1046, 336], [904, 342]]],
        desk_polys=[[[908, 226], [1040, 218], [1044, 252], [912, 258]]],
        depth_rank=75,
        zone_group="right_cluster_5_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-018",
        VisionCoverage.PARTIAL,
        person_polys=[[[772, 142], [872, 138], [874, 192], [770, 196]]],
        desk_polys=[],
        depth_rank=62,
        zone_group="right_cluster_5_back",
        anchor_mode="upper",
    )
    add_seat(
        "LC2-E-017",
        VisionCoverage.PARTIAL,
        person_polys=[[[908, 136], [1012, 132], [1012, 188], [908, 190]]],
        desk_polys=[],
        depth_rank=62,
        zone_group="right_cluster_5_back",
        anchor_mode="upper",
    )

    # Cluster 4 (Mid: 015/016 front FULL with generous head+chair height, 013/014 back PARTIAL)
    add_seat(
        "LC2-E-016",
        VisionCoverage.FULL,
        person_polys=[[[712, 92], [816, 88], [818, 194], [712, 198]]],
        desk_polys=[[[716, 118], [810, 114], [812, 136], [716, 142]]],
        depth_rank=52,
        zone_group="right_cluster_4_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-015",
        VisionCoverage.FULL,
        person_polys=[[[818, 86], [920, 82], [920, 188], [818, 192]]],
        desk_polys=[[[822, 112], [914, 108], [916, 130], [824, 136]]],
        depth_rank=52,
        zone_group="right_cluster_4_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-014",
        VisionCoverage.PARTIAL,
        person_polys=[[[714, 72], [798, 70], [800, 94], [714, 96]]],
        desk_polys=[],
        depth_rank=44,
        zone_group="right_cluster_4_back",
        anchor_mode="upper",
    )
    add_seat(
        "LC2-E-013",
        VisionCoverage.PARTIAL,
        person_polys=[[[846, 60], [894, 58], [894, 88], [846, 90]]],
        desk_polys=[],
        depth_rank=44,
        zone_group="right_cluster_4_back",
        anchor_mode="upper",
    )

    # Cluster 3 (Corrected true cluster position: 011/012 front y=36..82, 009/010 back y=24..54)
    add_seat(
        "LC2-E-012",
        VisionCoverage.PARTIAL,
        person_polys=[[[698, 38], [768, 36], [770, 80], [698, 82]]],
        desk_polys=[],
        depth_rank=38,
        zone_group="right_cluster_3_front",
        anchor_mode="center",
    )
    add_seat(
        "LC2-E-011",
        VisionCoverage.PARTIAL,
        person_polys=[[[768, 36], [844, 34], [846, 80], [768, 82]]],
        desk_polys=[],
        depth_rank=38,
        zone_group="right_cluster_3_front",
        anchor_mode="center",
    )
    add_seat(
        "LC2-E-010",
        VisionCoverage.PARTIAL,
        person_polys=[[[700, 28], [764, 26], [764, 48], [700, 50]]],
        desk_polys=[],
        depth_rank=32,
        zone_group="right_cluster_3_back",
        anchor_mode="upper",
    )
    add_seat(
        "LC2-E-009",
        VisionCoverage.PARTIAL,
        person_polys=[[[764, 26], [844, 24], [844, 52], [764, 54]]],
        desk_polys=[],
        depth_rank=32,
        zone_group="right_cluster_3_back",
        anchor_mode="upper",
    )

    # Cluster 2 (Corrected true cluster position: 007/008 front y=12..48, 005/006 back y=2..21)
    add_seat(
        "LC2-E-008",
        VisionCoverage.PARTIAL,
        person_polys=[[[696, 15], [762, 14], [762, 46], [696, 48]]],
        desk_polys=[],
        depth_rank=26,
        zone_group="right_cluster_2_front",
        anchor_mode="center",
    )
    add_seat(
        "LC2-E-007",
        VisionCoverage.PARTIAL,
        person_polys=[[[762, 14], [828, 12], [828, 44], [762, 46]]],
        desk_polys=[],
        depth_rank=26,
        zone_group="right_cluster_2_front",
        anchor_mode="center",
    )
    add_seat(
        "LC2-E-006",
        VisionCoverage.PARTIAL,
        person_polys=[[[700, 4], [756, 3], [756, 20], [700, 21]]],
        desk_polys=[],
        depth_rank=20,
        zone_group="right_cluster_2_back",
        anchor_mode="upper",
    )
    add_seat(
        "LC2-E-005",
        VisionCoverage.PARTIAL,
        person_polys=[[[756, 3], [816, 2], [816, 19], [756, 20]]],
        desk_polys=[],
        depth_rank=20,
        zone_group="right_cluster_2_back",
        anchor_mode="upper",
    )

    # Cluster 1 front (Top edge visible: 003/004 front PARTIAL; 001/002 above y=0 BLIND)
    add_seat(
        "LC2-E-004",
        VisionCoverage.PARTIAL,
        person_polys=[[[698, 0], [752, 0], [752, 16], [698, 16]]],
        desk_polys=[],
        depth_rank=14,
        zone_group="right_cluster_1_front",
        anchor_mode="upper",
    )
    add_seat(
        "LC2-E-003",
        VisionCoverage.PARTIAL,
        person_polys=[[[752, 0], [806, 0], [806, 15], [752, 15]]],
        desk_polys=[],
        depth_rank=14,
        zone_group="right_cluster_1_front",
        anchor_mode="upper",
    )

    # =========================================================================
    # B. Left Column: Double-Sided 6-Seat Long Tables (Tables 1..7 = 79 visible seats; 103 NO_CAMERA; 030/031/042/043 pillar BLIND)
    # =========================================================================

    # --- Table 7 (Closest: 104 PARTIAL + 105..108 FULL south; 102 PARTIAL + 101..097 FULL north; 103 NO_CAMERA) ---
    add_seat(
        "LC2-E-104",
        VisionCoverage.PARTIAL,
        person_polys=[[[0, 458], [48, 456], [44, 674], [0, 676]]],
        desk_polys=[],
        depth_rank=98,
        zone_group="left_table_7_south",
        anchor_mode="center",
    )
    t7_south_specs = [
        ("LC2-E-105", [[38, 448], [159, 444], [138, 670], [14, 676]], [[45, 466], [156, 461], [144, 522], [33, 526]]),
        ("LC2-E-106", [[143, 444], [275, 440], [255, 663], [122, 670]], [[150, 461], [271, 456], [260, 517], [138, 522]]),
        ("LC2-E-107", [[259, 440], [405, 435], [388, 655], [239, 663]], [[265, 456], [401, 451], [390, 512], [254, 517]]),
        ("LC2-E-108", [[389, 435], [556, 430], [542, 646], [372, 655]], [[395, 451], [551, 444], [541, 506], [384, 512]]),
    ]
    for sid, p_poly, d_poly in t7_south_specs:
        add_seat(sid, VisionCoverage.FULL, [p_poly, d_poly], [d_poly], depth_rank=98, zone_group="left_table_7_south", anchor_mode="lower")

    add_seat(
        "LC2-E-102",
        VisionCoverage.PARTIAL,
        person_polys=[[[0, 346], [48, 345], [46, 458], [0, 460]]],
        desk_polys=[],
        depth_rank=88,
        zone_group="left_table_7_north",
        anchor_mode="upper",
    )
    t7_north_specs = [
        ("LC2-E-101", [[38, 344], [129, 341], [125, 453], [34, 456]], [[49, 424], [133, 420], [125, 463], [41, 466]]),
        ("LC2-E-100", [[117, 341], [224, 338], [219, 450], [113, 453]], [[127, 420], [227, 416], [218, 459], [119, 463]]),
        ("LC2-E-099", [[212, 338], [326, 334], [320, 446], [207, 450]], [[221, 416], [328, 411], [319, 454], [212, 459]]),
        ("LC2-E-098", [[314, 334], [434, 330], [427, 442], [308, 446]], [[322, 411], [435, 406], [425, 450], [313, 454]]),
        ("LC2-E-097", [[422, 330], [562, 326], [554, 438], [415, 442]], [[429, 406], [561, 400], [551, 444], [419, 450]]),
    ]
    for sid, p_poly, d_poly in t7_north_specs:
        add_seat(sid, VisionCoverage.FULL, [p_poly, d_poly], [d_poly], depth_rank=88, zone_group="left_table_7_north", anchor_mode="upper")

    # --- Table 6 (Mid-near: ALL 12 seats FULL) ---
    t6_ts = [0.0, 0.155, 0.31, 0.475, 0.645, 0.82, 1.0]
    t6_south_desks = _interp_strip_polys((104, 292), (594, 240), (96, 328), (588, 274), t6_ts, pad_x=3)
    # South row: top edge stays at shoulder/divider line (y=266..218) so it NEVER steals north-row heads!
    t6_south_persons = _interp_strip_polys((98, 266), (590, 218), (72, 408), (584, 366), t6_ts, pad_x=8)
    for sid, d_poly, p_poly in zip(
        ["LC2-E-091", "LC2-E-092", "LC2-E-093", "LC2-E-094", "LC2-E-095", "LC2-E-096"],
        t6_south_desks,
        t6_south_persons,
    ):
        add_seat(sid, VisionCoverage.FULL, [p_poly, d_poly], [d_poly], depth_rank=72, zone_group="left_table_6_south", anchor_mode="lower")

    t6_north_desks = _interp_strip_polys((134, 260), (598, 216), (122, 290), (594, 240), t6_ts, pad_x=3)
    # North row behind glass divider: aligned rightward onto true 090..085 seats + tall head/shoulder zone
    t6_north_persons = _interp_strip_polys((142, 194), (600, 156), (126, 276), (594, 232), t6_ts, pad_x=8)
    for sid, d_poly, p_poly in zip(
        ["LC2-E-090", "LC2-E-089", "LC2-E-088", "LC2-E-087", "LC2-E-086", "LC2-E-085"],
        t6_north_desks,
        t6_north_persons,
    ):
        add_seat(sid, VisionCoverage.FULL, [p_poly, d_poly], [d_poly], depth_rank=64, zone_group="left_table_6_north", anchor_mode="upper")

    # --- Table 5 (Mid: 079..084 south FULL, 073..078 north PARTIAL) ---
    t5_ts = [0.0, 0.16, 0.32, 0.49, 0.66, 0.83, 1.0]
    t5_south_desks = _interp_strip_polys((252, 174), (620, 136), (246, 200), (618, 158), t5_ts, pad_x=2)
    t5_south_persons = _interp_strip_polys((248, 160), (618, 126), (234, 244), (614, 212), t5_ts, pad_x=6)
    for sid, d_poly, p_poly in zip(
        ["LC2-E-079", "LC2-E-080", "LC2-E-081", "LC2-E-082", "LC2-E-083", "LC2-E-084"],
        t5_south_desks,
        t5_south_persons,
    ):
        add_seat(sid, VisionCoverage.FULL, [p_poly, d_poly], [d_poly], depth_rank=50, zone_group="left_table_5_south", anchor_mode="lower")

    t5_north_persons = _interp_strip_polys((268, 108), (622, 78), (258, 164), (620, 130), t5_ts, pad_x=6)
    for sid, p_poly in zip(
        ["LC2-E-078", "LC2-E-077", "LC2-E-076", "LC2-E-075", "LC2-E-074", "LC2-E-073"],
        t5_north_persons,
    ):
        add_seat(sid, VisionCoverage.PARTIAL, [p_poly], [], depth_rank=44, zone_group="left_table_5_north", anchor_mode="upper")

    # --- Table 4 (Mid-far EXPANDED: 067..072 south FULL, 061..066 north PARTIAL) ---
    t4_ts = [0.0, 0.16, 0.32, 0.49, 0.66, 0.83, 1.0]
    t4_south_desks = _interp_strip_polys((330, 108), (632, 78), (324, 126), (630, 96), t4_ts, pad_x=2)
    t4_south_persons = _interp_strip_polys((326, 94), (630, 68), (318, 148), (628, 122), t4_ts, pad_x=5)
    for sid, d_poly, p_poly in zip(
        ["LC2-E-067", "LC2-E-068", "LC2-E-069", "LC2-E-070", "LC2-E-071", "LC2-E-072"],
        t4_south_desks,
        t4_south_persons,
    ):
        add_seat(sid, VisionCoverage.FULL, [p_poly, d_poly], [d_poly], depth_rank=36, zone_group="left_table_4_south", anchor_mode="lower")

    t4_north_persons = _interp_strip_polys((340, 58), (634, 36), (330, 98), (630, 72), t4_ts, pad_x=5)
    for sid, p_poly in zip(
        ["LC2-E-066", "LC2-E-065", "LC2-E-064", "LC2-E-063", "LC2-E-062", "LC2-E-061"],
        t4_north_persons,
    ):
        add_seat(sid, VisionCoverage.PARTIAL, [p_poly], [], depth_rank=30, zone_group="left_table_4_north", anchor_mode="upper")

    # --- Table 3 (Far EXPANDED: 055..060 south PARTIAL + 049..054 north PARTIAL) ---
    t3_ts = [0.0, 0.16, 0.32, 0.49, 0.66, 0.83, 1.0]
    t3_south_persons = _interp_strip_polys((374, 48), (642, 28), (366, 82), (638, 60), t3_ts, pad_x=4)
    for sid, p_poly in zip(
        ["LC2-E-055", "LC2-E-056", "LC2-E-057", "LC2-E-058", "LC2-E-059", "LC2-E-060"],
        t3_south_persons,
    ):
        add_seat(sid, VisionCoverage.PARTIAL, [p_poly], [], depth_rank=24, zone_group="left_table_3_south", anchor_mode="center")

    t3_north_specs = [
        ("LC2-E-054", [[374, 40], [422, 37], [418, 57], [370, 60]]),
        ("LC2-E-053", [[418, 37], [467, 35], [463, 55], [414, 57]]),
        ("LC2-E-052", [[463, 35], [511, 32], [507, 52], [459, 55]]),
        ("LC2-E-051", [[507, 32], [555, 29], [551, 49], [503, 52]]),
        ("LC2-E-050", [[551, 29], [600, 27], [596, 47], [547, 49]]),
        ("LC2-E-049", [[596, 27], [644, 24], [640, 44], [592, 47]]),
    ]
    for sid, p_poly in t3_north_specs:
        add_seat(sid, VisionCoverage.PARTIAL, [p_poly], [], depth_rank=20, zone_group="left_table_3_north", anchor_mode="upper")

    # --- Table 2 (Far EXPANDED: ALL 12 seats 037..048 visible right of Pillar #2 from x=432..654) ---
    t2_ts = [0.0, 0.165, 0.33, 0.495, 0.665, 0.835, 1.0]
    t2_south_polys = _interp_strip_polys((432, 32), (652, 18), (428, 48), (650, 36), t2_ts, pad_x=3)
    for sid, p_poly in zip(
        ["LC2-E-043", "LC2-E-044", "LC2-E-045", "LC2-E-046", "LC2-E-047", "LC2-E-048"],
        t2_south_polys,
    ):
        add_seat(sid, VisionCoverage.PARTIAL, [p_poly], [], depth_rank=16, zone_group="left_table_2_south", anchor_mode="upper")

    t2_north_polys = _interp_strip_polys((436, 24), (654, 14), (432, 38), (652, 28), t2_ts, pad_x=3)
    for sid, p_poly in zip(
        ["LC2-E-042", "LC2-E-041", "LC2-E-040", "LC2-E-039", "LC2-E-038", "LC2-E-037"],
        t2_north_polys,
    ):
        add_seat(sid, VisionCoverage.PARTIAL, [p_poly], [], depth_rank=14, zone_group="left_table_2_north", anchor_mode="upper")

    # --- Table 1 (Ultra-Far EXPANDED: ALL 12 seats 025..036 visible right of Pillar #2 from x=438..662) ---
    t1_ts = [0.0, 0.165, 0.33, 0.495, 0.665, 0.835, 1.0]
    t1_south_polys = _interp_strip_polys((438, 17), (660, 8), (436, 32), (658, 24), t1_ts, pad_x=3)
    for sid, p_poly in zip(
        ["LC2-E-031", "LC2-E-032", "LC2-E-033", "LC2-E-034", "LC2-E-035", "LC2-E-036"],
        t1_south_polys,
    ):
        add_seat(sid, VisionCoverage.PARTIAL, [p_poly], [], depth_rank=10, zone_group="left_table_1_south", anchor_mode="upper")

    t1_north_polys = _interp_strip_polys((440, 12), (662, 4), (438, 26), (660, 18), t1_ts, pad_x=3)
    for sid, p_poly in zip(
        ["LC2-E-030", "LC2-E-029", "LC2-E-028", "LC2-E-027", "LC2-E-026", "LC2-E-025"],
        t1_north_polys,
    ):
        add_seat(sid, VisionCoverage.PARTIAL, [p_poly], [], depth_rank=8, zone_group="left_table_1_north", anchor_mode="upper")

    # Coverage map for all 108 seats (105 monitored + 2 top-edge BLIND 001/002 + 1 left-clipped NO_CAMERA 103)
    all_coverages: dict[str, str] = {}
    no_camera_seats = {"LC2-E-103"}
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
        "roi_version": "v4_overlapping_composite_105seats",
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
        p_polys = spec["person_polys"]
        d_polys = spec["desk_polys"]
        if cov == "FULL" and d_polys:
            for pp in p_polys:
                cv2.polylines(img, [np.array(pp, dtype=np.int32)], True, (50, 220, 70), 1)
            d_pts = np.array(d_polys[0], dtype=np.int32)
            cv2.fillPoly(overlay, [d_pts], (255, 220, 0))
            cv2.polylines(img, [d_pts], True, (255, 255, 0), 2)
            cx, cy = int(d_pts[:, 0].mean()), int(d_pts[:, 1].mean())
            label, color = short_id, (0, 255, 255)
        else:
            p_pts = np.array(p_polys[0], dtype=np.int32)
            cv2.fillPoly(overlay, [p_pts], (0, 140, 255))
            cv2.polylines(img, [p_pts], True, (0, 170, 255), 2)
            cx, cy = int(p_pts[:, 0].mean()), int(p_pts[:, 1].mean())
            label, color = f"{short_id}P", (0, 210, 255)

        cv2.putText(img, label, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3)
        cv2.putText(img, label, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

    blended = cv2.addWeighted(overlay, 0.24, img, 0.76, 0)
    cv2.rectangle(blended, (10, 8), (680, 34), (0, 0, 0), -1)
    cv2.putText(
        blended,
        f"v2 Composite ROI ({roi_config['summary']['monitored_seats']} seats: {roi_config['summary']['full_seats']} FULL + {roi_config['summary']['partial_seats']} PARTIAL)",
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

    (cleaned_dir / "c200_roi_config.json").write_text(
        json.dumps(roi_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_c200_seat_profiles(cleaned_dir / "c200_seat_profiles.json", roi_coverages=roi_cfg["all_seat_coverages"])

    for src, dst in [
        ("2026-10-29_08-05-43_001.jpg", "roi_overlay_v2_001.jpg"),
        ("2026-10-29_14-45-27_080.jpg", "roi_overlay_v2_080.jpg"),
    ]:
        render_roi_overlay(root / "data/pic_clean" / src, roi_cfg, cleaned_dir / dst)

    print(json.dumps(roi_cfg["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
