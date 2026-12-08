from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from adapters.c200_replay.labeling._io import atomic_write_text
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
    """Audited v6 compact non-bleeding composite ROI for C201 SE camera (1280x720).

    Covers 105 / 108 visible seats (39 FULL + 66 PARTIAL; only 001/002 top-edge BLIND
    and 103 left-clipped NO_CAMERA excluded):
    - Data-proven asymmetry: `person_polys` keep moderate overlap so leaning shoulders/arms
      retain person recall, while FULL `desk_polys` are shrunk inward with horizontal
      separation (6-8px gap) so neighboring items/bottles/bags do not bleed across seats.
    - Exposed FULL seats pair a tight desktop polygon (`desk_polys[0]`) with a tightened
      in-seat chair-bag sub-polygon (`desk_polys[1]`) where visible.
    - High-partition peeking seats (e.g. `LC2-E-013` 6-point L-polygon, `LC2-E-021`)
      include clean `head_poly` + adjacent pillar `head_ref_poly` for illumination-normalized
      head-crown detection when a seated reader leans down behind a partition.
    - Preserves legacy `seat_poly` / `desk_poly` aliases for backwards-compatible renderers.
    """
    seats: dict[str, dict[str, Any]] = {}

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
    ) -> None:
        entry: dict[str, Any] = {
            "seat_id": seat_id,
            "vision_coverage": coverage.value,
            "person_only": coverage == VisionCoverage.PARTIAL,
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
        seats[seat_id] = entry

    # =========================================================================
    # A. Right Column: East-Window High-Partition Single Cubicles (Clusters 1..6 = 22 visible seats)
    # =========================================================================
    # Cluster 6 (Closest: 023/024 front FULL, 021/022 back PARTIAL head-peeking)
    add_seat(
        "LC2-E-024",
        VisionCoverage.FULL,
        person_polys=[[[786, 378], [1004, 368], [1010, 656], [786, 656]]],
        desk_polys=[
            [[790, 408], [988, 392], [1008, 464], [794, 484]],
            [[840, 505], [990, 495], [995, 645], [840, 645]],
        ],
        depth_rank=100,
        zone_group="right_cluster_6_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-023",
        VisionCoverage.FULL,
        person_polys=[[[1014, 368], [1234, 356], [1234, 620], [1014, 620]]],
        desk_polys=[
            [[1018, 394], [1198, 376], [1224, 444], [1032, 464]],
            [[1065, 488], [1205, 478], [1210, 615], [1070, 615]],
        ],
        depth_rank=100,
        zone_group="right_cluster_6_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-022",
        VisionCoverage.PARTIAL,
        person_polys=[[[798, 286], [964, 280], [966, 366], [796, 372]]],
        desk_polys=[],
        depth_rank=85,
        zone_group="right_cluster_6_back",
        anchor_mode="upper",
        head_poly=[[830, 330], [946, 326], [948, 366], [830, 368]],
    )
    add_seat(
        "LC2-E-021",
        VisionCoverage.PARTIAL,
        person_polys=[[[996, 266], [1128, 260], [1130, 354], [994, 362]]],
        desk_polys=[],
        depth_rank=85,
        zone_group="right_cluster_6_back",
        anchor_mode="upper",
        head_poly=[[1042, 300], [1116, 296], [1118, 354], [1042, 358]],
        head_ref_poly=[[1050, 210], [1085, 210], [1085, 250], [1050, 250]],
    )

    # Cluster 5 (Mid-near: 019/020 front FULL, 017/018 back PARTIAL)
    add_seat(
        "LC2-E-020",
        VisionCoverage.FULL,
        person_polys=[[[740, 194], [900, 188], [900, 342], [740, 348]]],
        desk_polys=[
            [[742, 226], [892, 218], [898, 258], [744, 268]],
            [[758, 268], [848, 264], [848, 326], [758, 330]],
        ],
        depth_rank=75,
        zone_group="right_cluster_5_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-019",
        VisionCoverage.FULL,
        person_polys=[[[904, 188], [1044, 182], [1044, 330], [904, 336]]],
        desk_polys=[
            [[908, 226], [1038, 218], [1042, 252], [910, 258]],
            [[942, 258], [1024, 254], [1024, 320], [942, 324]],
        ],
        depth_rank=75,
        zone_group="right_cluster_5_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-018",
        VisionCoverage.PARTIAL,
        person_polys=[[[756, 148], [862, 145], [864, 189], [754, 192]]],
        desk_polys=[],
        depth_rank=62,
        zone_group="right_cluster_5_back",
        anchor_mode="upper",
        head_poly=[[785, 160], [848, 157], [850, 188], [785, 190]],
    )
    add_seat(
        "LC2-E-017",
        VisionCoverage.PARTIAL,
        person_polys=[[[908, 138], [1012, 134], [1012, 184], [908, 187]]],
        desk_polys=[],
        depth_rank=62,
        zone_group="right_cluster_5_back",
        anchor_mode="upper",
        head_poly=[[922, 148], [998, 145], [998, 184], [922, 186]],
    )

    # Cluster 4 (Mid: 015/016 front FULL, 013/014 back PARTIAL; 013 uses 6-point L-polygon)
    add_seat(
        "LC2-E-016",
        VisionCoverage.FULL,
        person_polys=[[[712, 90], [816, 86], [816, 186], [712, 190]]],
        desk_polys=[
            [[716, 104], [812, 100], [814, 136], [716, 140]],
            [[720, 143], [802, 141], [804, 186], [720, 188]],
        ],
        depth_rank=52,
        zone_group="right_cluster_4_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-015",
        VisionCoverage.FULL,
        person_polys=[[[818, 84], [920, 81], [920, 183], [818, 186]]],
        desk_polys=[
            [[820, 96], [914, 92], [916, 130], [822, 134]],
            [[840, 137], [904, 134], [906, 180], [840, 183]],
        ],
        depth_rank=52,
        zone_group="right_cluster_4_front",
        anchor_mode="lower",
    )
    add_seat(
        "LC2-E-014",
        VisionCoverage.PARTIAL,
        person_polys=[[[714, 70], [814, 68], [814, 85], [714, 88]]],
        desk_polys=[],
        depth_rank=42,
        zone_group="right_cluster_4_back",
        anchor_mode="upper",
        head_poly=[[724, 73], [808, 71], [808, 85], [724, 87]],
    )
    add_seat(
        "LC2-E-013",
        VisionCoverage.PARTIAL,
        person_polys=[
            [[834, 48], [876, 48], [876, 60], [890, 60], [890, 82], [838, 84]],
        ],
        desk_polys=[],
        depth_rank=44,
        zone_group="right_cluster_4_back",
        anchor_mode="upper",
        head_poly=[[854, 65], [888, 64], [888, 81], [854, 82]],
        head_ref_poly=[[890, 42], [910, 42], [910, 72], [890, 72]],
    )

    # Cluster 3 (011/012 front FULL facing camera, 009/010 back PARTIAL)
    add_seat(
        "LC2-E-012",
        VisionCoverage.FULL,
        person_polys=[
            [[706, 51], [790, 49], [790, 84], [708, 86]],
            [[714, 62], [786, 60], [786, 85], [714, 87]],
        ],
        desk_polys=[[[714, 62], [786, 60], [786, 85], [714, 87]]],
        depth_rank=38,
        zone_group="right_cluster_3_front",
        anchor_mode="center",
    )
    add_seat(
        "LC2-E-011",
        VisionCoverage.FULL,
        person_polys=[
            [[792, 49], [858, 47], [858, 82], [792, 84]],
            [[796, 59], [854, 57], [854, 82], [796, 84]],
        ],
        desk_polys=[[[796, 59], [854, 57], [854, 82], [796, 84]]],
        depth_rank=38,
        zone_group="right_cluster_3_front",
        anchor_mode="center",
    )
    add_seat(
        "LC2-E-010",
        VisionCoverage.PARTIAL,
        person_polys=[[[704, 38], [766, 36], [766, 54], [704, 56]]],
        desk_polys=[],
        depth_rank=32,
        zone_group="right_cluster_3_back",
        anchor_mode="upper",
    )
    add_seat(
        "LC2-E-009",
        VisionCoverage.PARTIAL,
        person_polys=[[[766, 36], [846, 34], [846, 52], [766, 54]]],
        desk_polys=[],
        depth_rank=32,
        zone_group="right_cluster_3_back",
        anchor_mode="upper",
    )

    # Cluster 2 (007/008 front FULL facing camera, 005/006 back PARTIAL)
    add_seat(
        "LC2-E-008",
        VisionCoverage.FULL,
        person_polys=[
            [[698, 20], [762, 19], [762, 47], [698, 48]],
            [[702, 28], [758, 27], [758, 46], [702, 47]],
        ],
        desk_polys=[[[702, 28], [758, 27], [758, 46], [702, 47]]],
        depth_rank=26,
        zone_group="right_cluster_2_front",
        anchor_mode="center",
    )
    add_seat(
        "LC2-E-007",
        VisionCoverage.FULL,
        person_polys=[
            [[762, 19], [830, 17], [830, 44], [762, 46]],
            [[766, 26], [824, 24], [824, 43], [766, 45]],
        ],
        desk_polys=[[[766, 26], [824, 24], [824, 43], [766, 45]]],
        depth_rank=26,
        zone_group="right_cluster_2_front",
        anchor_mode="center",
    )
    add_seat(
        "LC2-E-006",
        VisionCoverage.PARTIAL,
        person_polys=[[[702, 10], [758, 9], [758, 22], [702, 23]]],
        desk_polys=[],
        depth_rank=20,
        zone_group="right_cluster_2_back",
        anchor_mode="upper",
    )
    add_seat(
        "LC2-E-005",
        VisionCoverage.PARTIAL,
        person_polys=[[[758, 9], [818, 8], [818, 21], [758, 22]]],
        desk_polys=[],
        depth_rank=20,
        zone_group="right_cluster_2_back",
        anchor_mode="upper",
    )

    # Cluster 1 front (003/004 visible at top edge; 001/002 above y=0 BLIND)
    add_seat(
        "LC2-E-004",
        VisionCoverage.PARTIAL,
        person_polys=[[[700, 0], [754, 0], [754, 13], [700, 14]]],
        desk_polys=[],
        depth_rank=14,
        zone_group="right_cluster_1_front",
        anchor_mode="upper",
    )
    add_seat(
        "LC2-E-003",
        VisionCoverage.PARTIAL,
        person_polys=[[[754, 0], [810, 0], [810, 12], [754, 13]]],
        desk_polys=[],
        depth_rank=14,
        zone_group="right_cluster_1_front",
        anchor_mode="upper",
    )

    # =========================================================================
    # B. Left Column: Double-Sided 6-Seat Long Tables (Tables 1..7 = 83 visible seats; 103 NO_CAMERA)
    # =========================================================================

    # --- Table 7 (Closest: 104 PARTIAL + 105..108 FULL south; 102 PARTIAL + 101..097 FULL north) ---
    add_seat(
        "LC2-E-104",
        VisionCoverage.PARTIAL,
        person_polys=[[[0, 458], [46, 456], [42, 674], [0, 676]]],
        desk_polys=[],
        depth_rank=98,
        zone_group="left_table_7_south",
        anchor_mode="center",
    )
    t7_south_specs = [
        (
            "LC2-E-105",
            [[38, 448], [159, 444], [138, 670], [14, 676]],
            [
                [[44, 466], [156, 461], [144, 522], [32, 526]],
                [[38, 535], [132, 530], [126, 668], [28, 674]],
            ],
        ),
        (
            "LC2-E-106",
            [[143, 444], [275, 440], [255, 663], [122, 670]],
            [
                [[150, 461], [271, 456], [260, 517], [138, 522]],
                [[148, 530], [246, 524], [236, 660], [138, 668]],
            ],
        ),
        (
            "LC2-E-107",
            [[259, 440], [412, 435], [395, 655], [239, 663]],
            [
                [[265, 456], [408, 451], [398, 512], [254, 517]],
                [[266, 524], [376, 518], [368, 652], [258, 658]],
            ],
        ),
        (
            "LC2-E-108",
            [[396, 435], [556, 430], [542, 646], [379, 655]],
            [
                [[404, 451], [552, 444], [542, 506], [394, 512]],
                [[414, 518], [526, 512], [518, 642], [406, 648]],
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
        person_polys=[[[0, 360], [46, 358], [46, 456], [0, 458]]],
        desk_polys=[],
        depth_rank=88,
        zone_group="left_table_7_north",
        anchor_mode="upper",
    )
    t7_north_specs = [
        ("LC2-E-101", [[40, 356], [129, 353], [125, 446], [36, 449]], [[46, 410], [131, 405], [125, 444], [42, 448]]),
        ("LC2-E-100", [[117, 353], [224, 349], [219, 442], [113, 446]], [[125, 405], [225, 400], [219, 439], [119, 444]]),
        ("LC2-E-099", [[212, 349], [326, 345], [320, 438], [207, 442]], [[219, 400], [326, 394], [320, 433], [213, 439]]),
        ("LC2-E-098", [[314, 345], [434, 341], [427, 433], [308, 438]], [[320, 394], [433, 387], [427, 426], [314, 433]]),
        ("LC2-E-097", [[422, 341], [560, 336], [552, 426], [415, 433]], [[427, 387], [558, 378], [552, 416], [421, 426]]),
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

    # --- Table 6 (Mid-near: ALL 12 seats FULL, compact non-bleeding polygons) ---
    t6_s_ts = [0.0, 0.162, 0.324, 0.496, 0.668, 0.834, 1.0]
    t6_south_desks = _interp_strip_polys((102, 298), (592, 246), (94, 328), (586, 274), t6_s_ts, pad_x=0)
    t6_south_bags = _interp_strip_polys((86, 358), (584, 336), (82, 396), (580, 356), t6_s_ts, pad_x=0)
    t6_south_persons = _interp_strip_polys((98, 272), (590, 222), (76, 404), (580, 362), t6_s_ts, pad_x=7)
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

    t6_n_ts = [0.0, 0.160, 0.320, 0.485, 0.655, 0.825, 1.0]
    t6_north_desks = _interp_strip_polys((118, 250), (594, 210), (116, 288), (592, 242), t6_n_ts, pad_x=0)
    t6_north_persons = _interp_strip_polys((124, 194), (596, 158), (116, 274), (592, 228), t6_n_ts, pad_x=7)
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

    # --- Table 5 (Mid: 079..084 south FULL, 073..078 north PARTIAL; south desk top lowered 4px off divider) ---
    t5_s_ts = [0.0, 0.16, 0.32, 0.49, 0.66, 0.83, 1.0]
    t5_south_desks = _interp_strip_polys((248, 180), (618, 143), (242, 200), (614, 159), t5_s_ts, pad_x=0)
    t5_south_persons = _interp_strip_polys((252, 164), (618, 130), (232, 240), (610, 208), t5_s_ts, pad_x=6)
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

    t5_n_ts = [0.0, 0.155, 0.305, 0.480, 0.655, 0.830, 1.0]
    t5_north_persons = _interp_strip_polys((270, 114), (622, 85), (268, 162), (620, 128), t5_n_ts, pad_x=5)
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

    # --- Table 4 (Mid-far: 067..072 south FULL, 061..066 north PARTIAL; south person top trimmed 5px off north row) ---
    t4_ts = [0.0, 0.16, 0.32, 0.49, 0.66, 0.83, 1.0]
    t4_south_desks = _interp_strip_polys((330, 110), (630, 81), (324, 126), (628, 96), t4_ts, pad_x=0)
    t4_south_persons = _interp_strip_polys((330, 106), (630, 78), (316, 144), (624, 116), t4_ts, pad_x=4)
    for sid, d_poly, p_poly in zip(
        ["LC2-E-067", "LC2-E-068", "LC2-E-069", "LC2-E-070", "LC2-E-071", "LC2-E-072"],
        t4_south_desks,
        t4_south_persons,
    ):
        add_seat(
            sid,
            VisionCoverage.FULL,
            [p_poly, d_poly],
            [d_poly],
            depth_rank=36,
            zone_group="left_table_4_south",
            anchor_mode="lower",
        )

    t4_north_persons = _interp_strip_polys((338, 60), (632, 38), (330, 100), (630, 72), t4_ts, pad_x=4)
    for sid, p_poly in zip(
        ["LC2-E-066", "LC2-E-065", "LC2-E-064", "LC2-E-063", "LC2-E-062", "LC2-E-061"],
        t4_north_persons,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=30,
            zone_group="left_table_4_north",
            anchor_mode="upper",
        )

    # --- Table 3 (Far: 055..060 south + 049..054 north PARTIAL) ---
    t3_ts = [0.0, 0.16, 0.32, 0.49, 0.66, 0.83, 1.0]
    t3_south_persons = _interp_strip_polys((378, 51), (638, 31), (372, 85), (634, 63), t3_ts, pad_x=3)
    for sid, p_poly in zip(
        ["LC2-E-055", "LC2-E-056", "LC2-E-057", "LC2-E-058", "LC2-E-059", "LC2-E-060"],
        t3_south_persons,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=24,
            zone_group="left_table_3_south",
            anchor_mode="center",
        )

    t3_north_persons = _interp_strip_polys((378, 40), (640, 24), (376, 54), (638, 36), t3_ts, pad_x=3)
    for sid, p_poly in zip(
        ["LC2-E-054", "LC2-E-053", "LC2-E-052", "LC2-E-051", "LC2-E-050", "LC2-E-049"],
        t3_north_persons,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=20,
            zone_group="left_table_3_north",
            anchor_mode="upper",
        )

    # --- Table 2 (Far: ALL 12 seats 037..048 PARTIAL; south bottom trimmed 4px off Table 3 north) ---
    t2_ts = [0.0, 0.165, 0.33, 0.495, 0.665, 0.835, 1.0]
    t2_south_polys = _interp_strip_polys((434, 34), (648, 20), (430, 44), (646, 30), t2_ts, pad_x=2)
    for sid, p_poly in zip(
        ["LC2-E-043", "LC2-E-044", "LC2-E-045", "LC2-E-046", "LC2-E-047", "LC2-E-048"],
        t2_south_polys,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=16,
            zone_group="left_table_2_south",
            anchor_mode="center",
        )

    t2_north_polys = _interp_strip_polys((438, 24), (652, 13), (434, 35), (648, 22), t2_ts, pad_x=2)
    for sid, p_poly in zip(
        ["LC2-E-042", "LC2-E-041", "LC2-E-040", "LC2-E-039", "LC2-E-038", "LC2-E-037"],
        t2_north_polys,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=14,
            zone_group="left_table_2_north",
            anchor_mode="upper",
        )

    # --- Table 1 (Ultra-Far: ALL 12 seats 025..036 PARTIAL) ---
    t1_ts = [0.0, 0.165, 0.33, 0.495, 0.665, 0.835, 1.0]
    t1_south_polys = _interp_strip_polys((438, 17), (656, 8), (436, 28), (654, 19), t1_ts, pad_x=2)
    for sid, p_poly in zip(
        ["LC2-E-031", "LC2-E-032", "LC2-E-033", "LC2-E-034", "LC2-E-035", "LC2-E-036"],
        t1_south_polys,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=10,
            zone_group="left_table_1_south",
            anchor_mode="center",
        )

    t1_north_polys = _interp_strip_polys((440, 8), (658, 0), (438, 19), (656, 10), t1_ts, pad_x=2)
    for sid, p_poly in zip(
        ["LC2-E-030", "LC2-E-029", "LC2-E-028", "LC2-E-027", "LC2-E-026", "LC2-E-025"],
        t1_north_polys,
    ):
        add_seat(
            sid,
            VisionCoverage.PARTIAL,
            [p_poly],
            [],
            depth_rank=8,
            zone_group="left_table_1_north",
            anchor_mode="upper",
        )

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
        "roi_version": "v6_compact_nonbleeding_105seats",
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
    cv2.rectangle(blended, (10, 8), (740, 34), (0, 0, 0), -1)
    cv2.putText(
        blended,
        f"v6 Non-Bleeding Composite ROI ({roi_config['summary']['monitored_seats']} seats: {roi_config['summary']['full_seats']} FULL + {roi_config['summary']['partial_seats']} PARTIAL)",
        (16, 26),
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
        ("2026-10-29_08-05-43_001.jpg", "roi_overlay_v6_001.jpg"),
        ("2026-10-29_14-45-27_080.jpg", "roi_overlay_v6_080.jpg"),
    ]:
        render_roi_overlay(root / "data/pic_clean" / src, roi_cfg, cleaned_dir / dst)

    print(json.dumps(roi_cfg["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
