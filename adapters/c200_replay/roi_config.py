from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from adapters.c200_replay.labeling._io import atomic_write_text
from adapters.c200_replay.roi_v8_refinements import apply_c200_v8_roi_refinements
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
    """Interpolate a row of trapezoidal polygons along perspective desk edges."""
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


def _shrink_quad(
    poly: list[list[int]], inset_x: float = 0.0, inset_top: float = 0.0, inset_bot: float = 0.0
) -> list[list[int]]:
    """Shrink a 4-point perspective trapezoid inward along its local edges."""
    if len(poly) != 4:
        return [list(pt) for pt in poly]
    tl, tr, br, bl = [np.array(p, dtype=np.float64) for p in poly]
    top_v, bot_v = tr - tl, br - bl
    top_len = max(1.0, float(np.linalg.norm(top_v)))
    bot_len = max(1.0, float(np.linalg.norm(bot_v)))
    ix_top = min(inset_x, top_len * 0.28)
    ix_bot = min(inset_x, bot_len * 0.28)
    tl2 = tl + top_v * (ix_top / top_len)
    tr2 = tr - top_v * (ix_top / top_len)
    bl2 = bl + bot_v * (ix_bot / bot_len)
    br2 = br - bot_v * (ix_bot / bot_len)

    lv, rv = bl2 - tl2, br2 - tr2
    llen = max(1.0, float(np.linalg.norm(lv)))
    rlen = max(1.0, float(np.linalg.norm(rv)))
    it_l, ib_l = min(inset_top, llen * 0.30), min(inset_bot, llen * 0.30)
    it_r, ib_r = min(inset_top, rlen * 0.30), min(inset_bot, rlen * 0.30)
    tl3, bl3 = tl2 + lv * (it_l / llen), bl2 - lv * (ib_l / llen)
    tr3, br3 = tr2 + rv * (it_r / rlen), br2 - rv * (ib_r / rlen)
    return [[round(float(p[0])), round(float(p[1]))] for p in (tl3, tr3, br3, bl3)]


def build_c200_roi_config() -> dict[str, Any]:
    """Zoom-calibrated v7 compact non-bleeding composite ROI for C201 SE camera (1280x720).

    Covers 103 / 108 visible seats (43 FULL + 60 PARTIAL; 001/002 top-edge BLIND,
    005/006 occluded far back row -> BLIND, and 103 left-clipped NO_CAMERA excluded):
    - Every region (Right Clusters 1..6 and Left Tables 1..7) is individually calibrated
      on 2.2x-6.0x zoomed coordinate grids against physical desk corners, divider posts,
      chairs, and multi-frame occupied readers.
    - Data-proven asymmetry: `person_polys` keep moderate overlap so leaning shoulders/arms
      retain person recall, while FULL `desk_polys` are shrunk inward with horizontal
      separation (6-8px gap) so neighboring items/bottles/bags do not bleed across seats.
    - Exposed FULL seats pair a tight desktop polygon (`desk_polys[0]`) with a tightened
      in-seat chair-bag sub-polygon (`desk_polys[1]`) where visible.
    - High-partition peeking seats (e.g. `LC2-E-013`, `LC2-E-021`) include clean
      `head_poly` + adjacent pillar `head_ref_poly` for illumination-normalized
      head-crown detection when a seated reader leans down behind a partition.
    - Preserves legacy `seat_poly` / `desk_poly` aliases for backwards-compatible renderers.
    """
    seats: dict[str, dict[str, Any]] = {}
    core_zone_groups = frozenset(
        {
            "left_table_5_south",
            "left_table_6_north",
            "left_table_6_south",
            "left_table_7_north",
            "left_table_7_south",
            "right_cluster_3_front",
            "right_cluster_4_back",
            "right_cluster_4_front",
            "right_cluster_5_back",
            "right_cluster_5_front",
            "right_cluster_6_back",
            "right_cluster_6_front",
        }
    )

    def add_seat(
        seat_id: str,
        coverage: VisionCoverage,
        person_polys: list[list[list[int]]],
        desk_polys: list[list[list[int]]],
        depth_rank: int,
        zone_group: str,
        anchor_mode: str = "center",  # "upper" | "center" | "lower"
        head_poly: Optional[list[list[int]]] = None,
        head_ref_poly: Optional[list[list[int]]] = None,
        head_mode: Optional[str] = None,
    ) -> None:
        entry: dict[str, Any] = {
            "seat_id": seat_id,
            "vision_coverage": coverage.value,
            "person_only": coverage == VisionCoverage.PARTIAL,
            "is_core": zone_group in core_zone_groups,
            "anchor_mode": anchor_mode,
            "person_polys": person_polys,
            "desk_polys": desk_polys,
            "seat_poly": person_polys[0],
            "desk_poly": desk_polys[0] if desk_polys else None,
            "depth_rank": depth_rank,
            "zone_group": zone_group,
        }
        if head_poly is not None:
            entry["head_poly"] = head_poly
        if head_ref_poly is not None:
            entry["head_ref_poly"] = head_ref_poly
        if head_mode is not None:
            entry["head_mode"] = head_mode
        seats[seat_id] = entry

    right_far_ref_poly = [[858, 10], [878, 10], [878, 46], [858, 46]]
    left_far_ref_poly = [[404, 5], [432, 5], [432, 40], [404, 40]]

    # =========================================================================
    # A. Right Column: East-Window High-Partition Single Cubicles (Clusters 1..6 = 22 visible seats)
    # =========================================================================
    # Cluster 6 (Closest: 023/024 front FULL, 021/022 back PARTIAL head-peeking)
    add_seat(
        "LC2-E-024",
        VisionCoverage.FULL,
        person_polys=[[[780, 360], [1006, 352], [1012, 676], [782, 680]]],
        desk_polys=[
            [[790, 427], [984, 412], [1006, 466], [792, 486]],
            [[844, 512], [992, 502], [996, 668], [842, 672]],
        ],
        depth_rank=100,
        zone_group="right_cluster_6_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-023",
        VisionCoverage.FULL,
        person_polys=[[[1014, 348], [1234, 338], [1236, 622], [1016, 628]]],
        desk_polys=[
            [[1030, 408], [1198, 390], [1226, 446], [1042, 464]],
            [[1074, 468], [1206, 460], [1210, 616], [1072, 620]],
        ],
        depth_rank=100,
        zone_group="right_cluster_6_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-022",
        VisionCoverage.PARTIAL,
        person_polys=[[[812, 286], [974, 282], [976, 356], [810, 360]]],
        desk_polys=[],
        depth_rank=85,
        zone_group="right_cluster_6_back",
        anchor_mode="upper",
        head_poly=[[832, 314], [952, 310], [954, 354], [832, 356]],
    )
    add_seat(
        "LC2-E-021",
        VisionCoverage.PARTIAL,
        person_polys=[[[1004, 270], [1122, 266], [1124, 338], [1004, 344]]],
        desk_polys=[],
        depth_rank=85,
        zone_group="right_cluster_6_back",
        anchor_mode="upper",
        head_poly=[[1024, 286], [1106, 282], [1108, 334], [1024, 338]],
        head_ref_poly=[[1050, 210], [1085, 210], [1085, 250], [1050, 250]],
    )

    # Cluster 5 (Mid-near: 019/020 front FULL, 017/018 back PARTIAL)
    add_seat(
        "LC2-E-020",
        VisionCoverage.FULL,
        person_polys=[[[744, 186], [900, 182], [900, 342], [744, 346]]],
        desk_polys=[
            [[748, 236], [884, 228], [894, 260], [750, 268]],
            [[766, 274], [854, 270], [856, 336], [764, 340]],
        ],
        depth_rank=75,
        zone_group="right_cluster_5_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-019",
        VisionCoverage.FULL,
        person_polys=[[[904, 182], [1046, 178], [1046, 328], [904, 332]]],
        desk_polys=[
            [[912, 226], [1036, 222], [1042, 254], [914, 258]],
            [[950, 262], [1036, 258], [1036, 324], [950, 328]],
        ],
        depth_rank=75,
        zone_group="right_cluster_5_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-018",
        VisionCoverage.PARTIAL,
        person_polys=[[[762, 148], [876, 144], [878, 185], [762, 188]]],
        desk_polys=[],
        depth_rank=62,
        zone_group="right_cluster_5_back",
        anchor_mode="upper",
        head_poly=[[784, 156], [856, 154], [858, 184], [784, 186]],
    )
    add_seat(
        "LC2-E-017",
        VisionCoverage.PARTIAL,
        person_polys=[[[906, 144], [1024, 140], [1024, 180], [906, 183]]],
        desk_polys=[],
        depth_rank=62,
        zone_group="right_cluster_5_back",
        anchor_mode="upper",
        head_poly=[[924, 152], [1004, 150], [1004, 179], [924, 181]],
    )

    # Cluster 4 (Mid: 015/016 front FULL, 013/014 back PARTIAL)
    add_seat(
        "LC2-E-016",
        VisionCoverage.FULL,
        person_polys=[[[714, 88], [814, 85], [816, 186], [716, 189]]],
        desk_polys=[
            [[718, 118], [808, 114], [812, 135], [720, 140]],
            [[738, 141], [798, 139], [800, 185], [738, 187]],
        ],
        depth_rank=52,
        zone_group="right_cluster_4_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-015",
        VisionCoverage.FULL,
        person_polys=[[[816, 82], [918, 79], [920, 182], [818, 185]]],
        desk_polys=[
            [[822, 113], [914, 109], [916, 129], [824, 134]],
            [[844, 135], [908, 132], [910, 180], [844, 183]],
        ],
        depth_rank=52,
        zone_group="right_cluster_4_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-014",
        VisionCoverage.PARTIAL,
        person_polys=[[[716, 70], [808, 68], [808, 88], [716, 90]]],
        desk_polys=[],
        depth_rank=42,
        zone_group="right_cluster_4_back",
        anchor_mode="upper",
        head_poly=[[724, 73], [802, 71], [802, 87], [724, 89]],
    )
    add_seat(
        "LC2-E-013",
        VisionCoverage.PARTIAL,
        person_polys=[
            [[834, 48], [876, 48], [876, 58], [892, 58], [892, 83], [838, 84]],
        ],
        desk_polys=[],
        depth_rank=44,
        zone_group="right_cluster_4_back",
        anchor_mode="upper",
        head_poly=[[856, 65], [888, 64], [888, 82], [856, 83]],
        head_ref_poly=[[890, 42], [910, 42], [910, 72], [890, 72]],
    )

    # Cluster 3 (011/012 south-row FULL opening toward camera / seated north-facing, 009/010 north-row PARTIAL head-only / seated south-facing)
    add_seat(
        "LC2-E-012",
        VisionCoverage.FULL,
        person_polys=[
            [[708, 53], [792, 50], [792, 85], [712, 88]],
            [[714, 75], [790, 72], [792, 84], [716, 87]],
        ],
        desk_polys=[[[714, 75], [790, 72], [792, 84], [716, 87]]],
        depth_rank=38,
        zone_group="right_cluster_3_front",
        anchor_mode="center",
    )
    add_seat(
        "LC2-E-011",
        VisionCoverage.FULL,
        person_polys=[
            [[794, 49], [858, 47], [858, 81], [796, 83]],
            [[796, 71], [856, 69], [858, 80], [798, 82]],
        ],
        desk_polys=[[[796, 71], [856, 69], [858, 80], [798, 82]]],
        depth_rank=38,
        zone_group="right_cluster_3_front",
        anchor_mode="center",
    )
    add_seat(
        "LC2-E-010",
        VisionCoverage.PARTIAL,
        person_polys=[[[710, 42], [786, 40], [786, 54], [710, 56]]],
        desk_polys=[],
        depth_rank=32,
        zone_group="right_cluster_3_back",
        anchor_mode="upper",
        head_poly=[[716, 43], [780, 41], [780, 53], [716, 55]],
        head_ref_poly=right_far_ref_poly,
        head_mode="far_dark_head",
    )
    add_seat(
        "LC2-E-009",
        VisionCoverage.PARTIAL,
        person_polys=[[[788, 39], [852, 37], [852, 50], [788, 52]]],
        desk_polys=[],
        depth_rank=32,
        zone_group="right_cluster_3_back",
        anchor_mode="upper",
        head_poly=[[794, 40], [848, 38], [848, 49], [794, 51]],
        head_ref_poly=right_far_ref_poly,
        head_mode="far_dark_head",
    )

    # Cluster 2 (007/008 south-row FULL opening toward camera / seated north-facing, 005/006 north-row BLIND)
    add_seat(
        "LC2-E-008",
        VisionCoverage.FULL,
        person_polys=[
            [[700, 20], [770, 19], [770, 46], [702, 48]],
            [[704, 38], [768, 36], [768, 45], [705, 47]],
        ],
        desk_polys=[[[704, 38], [768, 36], [768, 45], [705, 47]]],
        depth_rank=26,
        zone_group="right_cluster_2_front",
        anchor_mode="center",
    )
    add_seat(
        "LC2-E-007",
        VisionCoverage.FULL,
        person_polys=[
            [[770, 18], [830, 17], [830, 43], [770, 45]],
            [[772, 35], [828, 33], [828, 42], [772, 44]],
        ],
        desk_polys=[[[772, 35], [828, 33], [828, 42], [772, 44]]],
        depth_rank=26,
        zone_group="right_cluster_2_front",
        anchor_mode="center",
    )
    # Cluster 2 back: 005 & 006 are severely occluded in the far top-edge gap -> BLIND.

    # Cluster 1 front (003/004 head-only at top edge; 001/002 above y=0 & 005/006 BLIND)
    add_seat(
        "LC2-E-004",
        VisionCoverage.PARTIAL,
        person_polys=[[[700, 3], [758, 2], [758, 22], [700, 23]]],
        desk_polys=[],
        depth_rank=14,
        zone_group="right_cluster_1_front",
        anchor_mode="upper",
        head_poly=[[702, 4], [756, 3], [756, 20], [702, 21]],
        head_ref_poly=right_far_ref_poly,
        head_mode="far_dark_head",
    )
    add_seat(
        "LC2-E-003",
        VisionCoverage.PARTIAL,
        person_polys=[[[760, 2], [808, 1], [808, 19], [760, 20]]],
        desk_polys=[],
        depth_rank=14,
        zone_group="right_cluster_1_front",
        anchor_mode="upper",
        head_poly=[[762, 4], [806, 3], [806, 18], [762, 19]],
        head_ref_poly=right_far_ref_poly,
        head_mode="far_dark_head",
    )

    # =========================================================================
    # B. Left Column: Double-Sided 6-Seat Long Tables (Tables 1..7 = 83 visible seats; 103 NO_CAMERA)
    # =========================================================================

    # --- Table 7 (Closest: 104 PARTIAL + 105..108 FULL south; 102 PARTIAL + 101..097 FULL north) ---
    add_seat(
        "LC2-E-104",
        VisionCoverage.PARTIAL,
        person_polys=[[[0, 460], [50, 458], [44, 676], [0, 678]]],
        desk_polys=[],
        depth_rank=98,
        zone_group="left_table_7_south",
        anchor_mode="center",
    )
    t7_south_specs = [
        (
            "LC2-E-105",
            [[44, 452], [168, 446], [148, 674], [24, 680]],
            [
                [[52, 474], [162, 468], [144, 519], [32, 524]],
                [[40, 538], [144, 532], [136, 674], [34, 680]],
            ],
        ),
        (
            "LC2-E-106",
            [[154, 446], [284, 440], [264, 666], [136, 672]],
            [
                [[162, 468], [278, 462], [262, 514], [144, 519]],
                [[152, 532], [260, 526], [250, 664], [146, 670]],
            ],
        ),
        (
            "LC2-E-107",
            [[270, 440], [414, 434], [396, 658], [254, 666]],
            [
                [[278, 462], [408, 454], [394, 508], [262, 514]],
                [[272, 526], [390, 520], [382, 658], [266, 664]],
            ],
        ),
        (
            "LC2-E-108",
            [[400, 434], [552, 426], [538, 646], [388, 654]],
            [
                [[408, 454], [546, 444], [536, 502], [394, 508]],
                [[410, 520], [528, 514], [522, 646], [406, 650]],
            ],
        ),
    ]
    for sid, p_poly, d_polys in t7_south_specs:
        add_seat(
            sid,
            VisionCoverage.FULL,
            [p_poly, d_polys[0]],
            d_polys,
            depth_rank=98,
            zone_group="left_table_7_south",
            anchor_mode="lower",
        )

    add_seat(
        "LC2-E-102",
        VisionCoverage.PARTIAL,
        person_polys=[[[0, 366], [46, 364], [46, 456], [0, 458]]],
        desk_polys=[],
        depth_rank=88,
        zone_group="left_table_7_north",
        anchor_mode="upper",
    )
    t7_north_specs = [
        ("LC2-E-101", [[40, 364], [126, 360], [120, 452], [38, 456]], [[46, 423], [112, 419], [108, 452], [44, 454]]),
        ("LC2-E-100", [[116, 358], [224, 353], [218, 448], [110, 452]], [[114, 418], [218, 412], [214, 446], [110, 452]]),
        ("LC2-E-099", [[216, 352], [324, 346], [318, 442], [210, 448]], [[220, 412], [322, 405], [318, 440], [216, 446]]),
        ("LC2-E-098", [[318, 336], [434, 330], [428, 434], [312, 442]], [[324, 404], [434, 396], [430, 432], [320, 440]]),
        ("LC2-E-097", [[428, 324], [552, 318], [546, 426], [422, 434]], [[436, 395], [550, 386], [546, 422], [432, 432]]),
    ]
    for sid, p_poly, d_poly in t7_north_specs:
        add_seat(
            sid,
            VisionCoverage.FULL,
            [p_poly, d_poly],
            [d_poly],
            depth_rank=88,
            zone_group="left_table_7_north",
            anchor_mode="upper",
        )

    # --- Table 6 (Mid-near: ALL 12 seats FULL; exact post-calibrated perspective splits + divider gap) ---
    # Physical module posts at x=255 (t=0.281) and x=416 (t=0.627) along x=124..590
    t6_s_ts = [0.0, 0.138, 0.281, 0.450, 0.627, 0.812, 1.0]
    t6_south_desks = _interp_strip_polys((122, 294), (590, 249), (108, 318), (585, 274), t6_s_ts, pad_x=0)
    t6_south_bags = _interp_strip_polys((96, 334), (582, 296), (86, 390), (578, 362), t6_s_ts, pad_x=0)
    t6_south_persons = _interp_strip_polys((116, 260), (588, 220), (84, 396), (578, 370), t6_s_ts, pad_x=8)
    for sid, d_poly, b_poly, p_poly in zip(
        ["LC2-E-091", "LC2-E-092", "LC2-E-093", "LC2-E-094", "LC2-E-095", "LC2-E-096"],
        t6_south_desks,
        t6_south_bags,
        t6_south_persons,
    ):
        add_seat(
            sid,
            VisionCoverage.FULL,
            [p_poly, d_poly],
            [d_poly, b_poly],
            depth_rank=72,
            zone_group="left_table_6_south",
            anchor_mode="lower",
        )

    # Perspective-shifted north row: starts at x=152 (inside bookcase) to x=598
    t6_n_ts = [0.0, 0.145, 0.295, 0.455, 0.625, 0.810, 1.0]
    t6_north_desks = _interp_strip_polys((152, 263), (598, 221), (140, 283), (590, 241), t6_n_ts, pad_x=0)
    t6_north_persons = _interp_strip_polys((156, 202), (598, 170), (138, 280), (592, 240), t6_n_ts, pad_x=7)
    for sid, d_poly, p_poly in zip(
        ["LC2-E-090", "LC2-E-089", "LC2-E-088", "LC2-E-087", "LC2-E-086", "LC2-E-085"],
        t6_north_desks,
        t6_north_persons,
    ):
        add_seat(
            sid,
            VisionCoverage.FULL,
            [p_poly, d_poly],
            [d_poly],
            depth_rank=64,
            zone_group="left_table_6_north",
            anchor_mode="upper",
        )

    # --- Table 5 (Mid: 079..084 south FULL, 073..078 north PARTIAL) ---
    # Physical posts at x=374 (t=0.311) and x=490 (t=0.638) along x=264..618
    t5_s_ts = [0.0, 0.152, 0.311, 0.472, 0.638, 0.818, 1.0]
    t5_south_desks = _interp_strip_polys((262, 183), (618, 144), (254, 199), (613, 160), t5_s_ts, pad_x=0)
    t5_south_persons = _interp_strip_polys((258, 152), (616, 122), (244, 238), (606, 208), t5_s_ts, pad_x=6)
    for sid, d_poly, p_poly in zip(
        ["LC2-E-079", "LC2-E-080", "LC2-E-081", "LC2-E-082", "LC2-E-083", "LC2-E-084"],
        t5_south_desks,
        t5_south_persons,
    ):
        add_seat(
            sid,
            VisionCoverage.FULL,
            [p_poly, d_poly],
            [d_poly],
            depth_rank=50,
            zone_group="left_table_5_south",
            anchor_mode="lower",
        )

    # Table 5 north aligned cleanly below Table 4 south with comfortable headroom
    t5_n_ts = [0.0, 0.155, 0.312, 0.472, 0.640, 0.820, 1.0]
    t5_north_persons = _interp_strip_polys((282, 122), (626, 90), (274, 174), (620, 138), t5_n_ts, pad_x=5)
    for sid, p_poly in zip(
        ["LC2-E-078", "LC2-E-077", "LC2-E-076", "LC2-E-075", "LC2-E-074", "LC2-E-073"],
        t5_north_persons,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=44,
            zone_group="left_table_5_north",
            anchor_mode="upper",
        )

    # --- Table 4 (Mid-far: 067..072 south FULL + mid_far_fg_head, 061..066 north PARTIAL) ---
    # Physical posts at x=428 (t=0.315) and x=526 (t=0.651) along x=336..628
    t4_s_ts = [0.0, 0.155, 0.315, 0.480, 0.651, 0.825, 1.0]
    t4_south_desks = _interp_strip_polys((336, 119), (628, 87), (334, 134), (624, 104), t4_s_ts, pad_x=0)
    t4_south_persons = _interp_strip_polys((334, 106), (628, 76), (328, 152), (622, 122), t4_s_ts, pad_x=5)
    t4_south_heads = _interp_strip_polys((338, 108), (624, 80), (336, 126), (621, 97), t4_s_ts, pad_x=-6)
    for sid, d_poly, p_poly, h_poly in zip(
        ["LC2-E-067", "LC2-E-068", "LC2-E-069", "LC2-E-070", "LC2-E-071", "LC2-E-072"],
        t4_south_desks,
        t4_south_persons,
        t4_south_heads,
    ):
        add_seat(
            sid,
            VisionCoverage.FULL,
            [p_poly, d_poly],
            [d_poly],
            depth_rank=36,
            zone_group="left_table_4_south",
            anchor_mode="lower",
            head_poly=h_poly,
            head_ref_poly=left_far_ref_poly,
            head_mode="mid_far_fg_head",
        )

    t4_north_persons = _interp_strip_polys((348, 88), (632, 62), (344, 114), (630, 84), t4_s_ts, pad_x=4)
    t4_north_heads = _interp_strip_polys((352, 91), (630, 65), (349, 105), (628, 79), t4_s_ts, pad_x=-6)
    for sid, p_poly, h_poly in zip(
        ["LC2-E-066", "LC2-E-065", "LC2-E-064", "LC2-E-063", "LC2-E-062", "LC2-E-061"],
        t4_north_persons,
        t4_north_heads,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=30,
            zone_group="left_table_4_north",
            anchor_mode="upper",
            head_poly=h_poly,
            head_ref_poly=left_far_ref_poly,
            head_mode="mid_far_fg_head",
        )

    # --- Table 3 (Far blurry: 055..060 south + 049..054 north PARTIAL + tight head_poly) ---
    t3_ts = [0.0, 0.160, 0.326, 0.492, 0.659, 0.830, 1.0]
    t3_south_persons = _interp_strip_polys((370, 74), (634, 52), (366, 94), (632, 72), t3_ts, pad_x=3)
    t3_south_heads = _interp_strip_polys((372, 75), (634, 56), (368, 88), (632, 70), t3_ts, pad_x=-2)
    for sid, p_poly, h_poly in zip(
        ["LC2-E-055", "LC2-E-056", "LC2-E-057", "LC2-E-058", "LC2-E-059", "LC2-E-060"],
        t3_south_persons,
        t3_south_heads,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=24,
            zone_group="left_table_3_south",
            anchor_mode="center",
            head_poly=h_poly,
            head_ref_poly=left_far_ref_poly,
            head_mode="far_dark_head",
        )

    t3_north_persons = _interp_strip_polys((380, 62), (636, 42), (374, 74), (634, 53), t3_ts, pad_x=3)
    t3_north_heads = _interp_strip_polys((384, 62), (636, 44), (380, 70), (634, 52), t3_ts, pad_x=-2)
    for sid, p_poly, h_poly in zip(
        ["LC2-E-054", "LC2-E-053", "LC2-E-052", "LC2-E-051", "LC2-E-050", "LC2-E-049"],
        t3_north_persons,
        t3_north_heads,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=20,
            zone_group="left_table_3_north",
            anchor_mode="upper",
            head_poly=h_poly,
            head_ref_poly=left_far_ref_poly,
            head_mode="far_dark_head",
        )

    # --- Table 2 (Far blurry: ALL 12 seats 037..048 PARTIAL + tight head_poly) ---
    t2_ts = [0.0, 0.165, 0.330, 0.497, 0.665, 0.832, 1.0]
    t2_south_polys = _interp_strip_polys((408, 52), (640, 34), (404, 62), (638, 44), t2_ts, pad_x=2)
    t2_south_heads = _interp_strip_polys((410, 53), (640, 35), (406, 61), (638, 43), t2_ts, pad_x=-2)
    for sid, p_poly, h_poly in zip(
        ["LC2-E-043", "LC2-E-044", "LC2-E-045", "LC2-E-046", "LC2-E-047", "LC2-E-048"],
        t2_south_polys,
        t2_south_heads,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=16,
            zone_group="left_table_2_south",
            anchor_mode="center",
            head_poly=h_poly,
            head_ref_poly=left_far_ref_poly,
            head_mode="far_dark_head",
        )

    t2_north_polys = _interp_strip_polys((416, 43), (642, 25), (412, 52), (640, 34), t2_ts, pad_x=2)
    t2_north_heads = _interp_strip_polys((418, 45), (642, 27), (414, 51), (640, 33), t2_ts, pad_x=-2)
    for sid, p_poly, h_poly in zip(
        ["LC2-E-042", "LC2-E-041", "LC2-E-040", "LC2-E-039", "LC2-E-038", "LC2-E-037"],
        t2_north_polys,
        t2_north_heads,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=14,
            zone_group="left_table_2_north",
            anchor_mode="upper",
            head_poly=h_poly,
            head_ref_poly=left_far_ref_poly,
            head_mode="far_dark_head",
        )

    # --- Table 1 (Ultra-Far blurry: ALL 12 seats 025..036 PARTIAL + tight head_poly) ---
    t1_ts = [0.0, 0.165, 0.330, 0.495, 0.660, 0.830, 1.0]
    t1_south_polys = _interp_strip_polys((438, 35), (642, 18), (436, 42), (640, 25), t1_ts, pad_x=2)
    t1_south_heads = _interp_strip_polys((438, 36), (642, 19), (436, 42), (640, 25), t1_ts, pad_x=-2)
    for sid, p_poly, h_poly in zip(
        ["LC2-E-031", "LC2-E-032", "LC2-E-033", "LC2-E-034", "LC2-E-035", "LC2-E-036"],
        t1_south_polys,
        t1_south_heads,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=10,
            zone_group="left_table_1_south",
            anchor_mode="upper",
            head_poly=h_poly,
            head_ref_poly=left_far_ref_poly,
            head_mode="far_dark_head",
        )

    t1_north_polys = _interp_strip_polys((440, 26), (644, 8), (438, 35), (642, 17), t1_ts, pad_x=2)
    t1_north_heads = _interp_strip_polys((440, 27), (644, 9), (438, 35), (642, 17), t1_ts, pad_x=-2)
    for sid, p_poly, h_poly in zip(
        ["LC2-E-030", "LC2-E-029", "LC2-E-028", "LC2-E-027", "LC2-E-026", "LC2-E-025"],
        t1_north_polys,
        t1_north_heads,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=8,
            zone_group="left_table_1_north",
            anchor_mode="upper",
            head_poly=h_poly,
            head_ref_poly=left_far_ref_poly,
            head_mode="far_dark_head",
        )

    # Local zero-overlap head_poly refinements calibrated on 6x-8x causal grids:
    # - LC2-E-052: shift +3px down and trim left pillar shadow to clear Table 2 South (044/045)
    #   overlap (43px -> 0px) and align with seated head/shoulders while keeping 0px overlap with 057.
    # - LC2-E-029 / LC2-E-032: shift shared north/south head boundary down to actual head zone
    #   (029 head on y=25..34, 032 trimmed to y=35..39) with strict 0px overlap (029∩032 & 032∩041).
    # - LC2-E-027 / LC2-E-034: align 027 head mask onto actual seated head zone (x=552..568, y=18..27)
    #   avoiding dark upper shelf & 034 left bleed, while keeping strict 0px overlap (027∩034 & 034∩039).
    seats["LC2-E-052"]["head_poly"] = [[472, 59], [506, 56], [503, 64], [469, 67]]
    seats["LC2-E-029"]["head_poly"] = [[485, 26], [503, 25], [501, 33], [483, 34]]
    seats["LC2-E-032"]["head_poly"] = [[473, 36], [502, 35], [501, 37], [472, 39]]
    seats["LC2-E-027"]["head_poly"] = [[553, 20], [568, 18], [567, 25], [552, 27]]
    seats["LC2-E-034"]["head_poly"] = [[541, 29], [571, 26], [569, 31], [539, 34]]

    # Systematic inward horizontal shrink on FULL desk_polys (6-8px inter-seat gap)
    # while keeping person_polys overlap intact for shoulder/arm recall.
    for spec in seats.values():
        if spec["vision_coverage"] != VisionCoverage.FULL.value or not spec["desk_polys"]:
            continue
        dr = int(spec["depth_rank"])
        scale = 1.0 if dr >= 85 else (0.75 if dr >= 60 else 0.50)
        spec["desk_polys"][0] = _shrink_quad(spec["desk_polys"][0], inset_x=4.0 * scale)
        spec["desk_poly"] = spec["desk_polys"][0]
        if len(spec["desk_polys"]) > 1:
            spec["desk_polys"][1] = _shrink_quad(spec["desk_polys"][1], inset_x=4.0 * scale)
        if len(spec["person_polys"]) > 1:
            spec["person_polys"][1] = spec["desk_polys"][0]

    # Apply multi-frame zoomed & causal-heatmap calibrated v8 per-seat refinements
    apply_c200_v8_roi_refinements(seats)

    # Coverage map for all 108 seats (103 monitored + 4 BLIND 001/002/005/006 + 1 left-clipped NO_CAMERA 103)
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
        "roi_version": "v8_evo_calibrated_103seats",
        "summary": {
            "total_zone_seats": 108,
            "monitored_seats": len(seats),
            "core_seats": sum(1 for s in seats.values() if s.get("is_core")),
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
            for idx, dp in enumerate(d_polys):
                cv2.polylines(
                    img,
                    [np.array(dp, dtype=np.int32)],
                    True,
                    (255, 255, 0) if idx == 0 else (255, 160, 0),
                    2 if idx == 0 else 1,
                )
            cx, cy = int(d_pts[:, 0].mean()), int(d_pts[:, 1].mean())
            label, color = short_id, (0, 255, 255)
        else:
            p_pts = np.array(p_polys[0], dtype=np.int32)
            cv2.fillPoly(overlay, [p_pts], (0, 140, 255))
            cv2.polylines(img, [p_pts], True, (0, 170, 255), 2)
            if spec.get("head_poly"):
                cv2.polylines(img, [np.array(spec["head_poly"], dtype=np.int32)], True, (255, 0, 255), 1)
            cx, cy = int(p_pts[:, 0].mean()), int(p_pts[:, 1].mean())
            label, color = f"{short_id}P", (0, 210, 255)

        cv2.putText(img, label, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 3)
        cv2.putText(img, label, (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1)

    blended = cv2.addWeighted(overlay, 0.24, img, 0.76, 0)
    cv2.rectangle(blended, (10, 686), (740, 712), (0, 0, 0), -1)
    cv2.putText(
        blended,
        f"v7 Zoom-Calibrated ROI ({roi_config['summary']['monitored_seats']} seats: {roi_config['summary']['full_seats']} FULL + {roi_config['summary']['partial_seats']} PARTIAL)",
        (16, 704),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 255),
        1,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), blended)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    cleaned_dir = root / "data/cleaned"
    roi_cfg = build_c200_roi_config()

    atomic_write_text(
        cleaned_dir / "c200_roi_config.json",
        json.dumps(roi_cfg, ensure_ascii=False, indent=2),
    )
    save_c200_seat_profiles(cleaned_dir / "c200_seat_profiles.json", roi_coverages=roi_cfg["all_seat_coverages"])

    for src, dst in [
        ("2026-10-29_08-05-43_001.jpg", "roi_overlay_v7_001.jpg"),
        ("2026-10-29_14-45-27_080.jpg", "roi_overlay_v7_080.jpg"),
    ]:
        render_roi_overlay(root / "data/pic_clean" / src, roi_cfg, cleaned_dir / dst)

    print(json.dumps(roi_cfg["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
