from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin

# Hikvision 3x3-scaled bitmap OSD geometry (1280x720)
OSD_SCALE = 3
TL_ORIGIN = (48, 48)  # (x0, y0) for "MM-DD-YYYY 星期四 HH:MM:SS"
BR_ORIGIN = (912, 624)  # (x0, y0) for "C201东南角"
BR_LABEL = "C201东南角"
WEEKDAY_LABEL = "星期四"

# Top-left 8x10 active-ink digit slots (x0 in pixels, y0 = TL_ORIGIN[1] + 2 * OSD_SCALE = 54)
TL_DIGIT_Y0 = TL_ORIGIN[1] + 2 * OSD_SCALE
DATE_SLOT_XS = (48, 72, 120, 144, 192, 216, 240, 264)  # M1 M2 D1 D2 Y1 Y2 Y3 Y4
TIME_SLOT_XS = (480, 504, 552, 576, 624, 648)  # H1 H2 M1 M2 S1 S2

# Tight padded ROIs for inpainting context (unmasked pixels inside remain untouched)
TL_INPAINT_ROI = (32, 24, 688, 112)  # (x1, y1, x2, y2)
BR_INPAINT_ROI = (888, 600, 1168, 696)  # (x1, y1, x2, y2)

# 16x16 MCU-aligned patch boxes for lossless jpegtran -drop splicing (6.56% of frame total)
TL_MCU_BOX = (48, 32, 672, 96)  # 624x64 (exact multiples of 16)
BR_MCU_BOX = (896, 608, 1152, 688)  # 256x80 (exact multiples of 16)

# Exact 10x8 ASCII bitmaps (rows 2..11 of the 8x16 cell)
ASCII_10X8: dict[str, tuple[str, ...]] = {
    "0": (
        "..###...",
        ".##.##..",
        "##...##.",
        "##...##.",
        "##.#.##.",
        "##.#.##.",
        "##...##.",
        "##...##.",
        ".##.##..",
        "..###...",
    ),
    "1": (
        "...##...",
        "..###...",
        ".####...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        ".######.",
    ),
    "2": (
        ".#####..",
        "##...##.",
        ".....##.",
        "....##..",
        "...##...",
        "..##....",
        ".##.....",
        "##......",
        "##...##.",
        "#######.",
    ),
    "3": (
        ".#####..",
        "##...##.",
        ".....##.",
        ".....##.",
        "..####..",
        ".....##.",
        ".....##.",
        ".....##.",
        "##...##.",
        ".#####..",
    ),
    "4": (
        "....##..",
        "...###..",
        "..####..",
        ".##.##..",
        "##..##..",
        "#######.",
        "....##..",
        "....##..",
        "....##..",
        "...####.",
    ),
    "5": (
        "#######.",
        "##......",
        "##......",
        "##......",
        "######..",
        ".....##.",
        ".....##.",
        ".....##.",
        "##...##.",
        ".#####..",
    ),
    "6": (
        "..###...",
        ".##.....",
        "##......",
        "##......",
        "######..",
        "##...##.",
        "##...##.",
        "##...##.",
        "##...##.",
        ".#####..",
    ),
    "7": (
        "#######.",
        "##...##.",
        ".....##.",
        ".....##.",
        "....##..",
        "...##...",
        "..##....",
        "..##....",
        "..##....",
        "..##....",
    ),
    "8": (
        ".#####..",
        "##...##.",
        "##...##.",
        "##...##.",
        ".#####..",
        "##...##.",
        "##...##.",
        "##...##.",
        "##...##.",
        ".#####..",
    ),
    "9": (
        ".#####..",
        "##...##.",
        "##...##.",
        "##...##.",
        ".######.",
        ".....##.",
        ".....##.",
        ".....##.",
        "....##..",
        ".####...",
    ),
    "C": (
        "..####..",
        ".##..##.",
        "##....#.",
        "##......",
        "##......",
        "##......",
        "##......",
        "##....#.",
        ".##..##.",
        "..####..",
    ),
    "-": (
        "........",
        "........",
        "........",
        "........",
        "........",
        "#######.",
        "........",
        "........",
        "........",
        "........",
    ),
    ":": (
        "........",
        "........",
        "...##...",
        "...##...",
        "........",
        "........",
        "........",
        "...##...",
        "...##...",
        "........",
    ),
    " ": ("........",) * 10,
}

# Exact 16x16 HZK16 Chinese bitmaps
HZK_16X16: dict[str, tuple[str, ...]] = {
    "星": (
        "................",
        "...##########...",
        "...#........#...",
        "...##########...",
        "...#........#...",
        "...##########...",
        ".......#........",
        "...#...#........",
        "...###########..",
        "..#....#........",
        "..#....#........",
        ".#..#########...",
        ".......#........",
        ".......#........",
        ".##############.",
        "................",
    ),
    "期": (
        "..#...#.........",
        "..#...#..#####..",
        ".#######.#...#..",
        "..#...#..#...#..",
        "..#####..#...#..",
        "..#...#..#####..",
        "..#####..#...#..",
        "..#...#..#...#..",
        "..#...#..#...#..",
        "########.#####..",
        ".........#...#..",
        "..#..#..#....#..",
        "..#...#.#....#..",
        ".#....##...#.#..",
        "#......#....#...",
        "................",
    ),
    "四": (
        "................",
        ".#############..",
        ".#...#..#....#..",
        ".#...#..#....#..",
        ".#...#..#....#..",
        ".#...#..#....#..",
        ".#...#..#....#..",
        ".#...#..#....#..",
        ".#..#...#....#..",
        ".#..#....#####..",
        ".#.#.........#..",
        ".##..........#..",
        ".#...........#..",
        ".#############..",
        ".#...........#..",
        "................",
    ),
    "东": (
        "......#.........",
        "......#.........",
        ".#############..",
        ".....#..........",
        "....#...#.......",
        "....#...#.......",
        "...#....#.......",
        "...##########...",
        "........#.......",
        "....#...#.#.....",
        "....##..#..#....",
        "...##...#...#...",
        "...#....#...##..",
        "..#...#.#....#..",
        ".......##.......",
        "........#.......",
    ),
    "南": (
        ".......#........",
        ".......#.....#..",
        "###############.",
        ".......#........",
        "......#.........",
        "..############..",
        "..#..#....#..#..",
        "..#...#..#...#..",
        "..#.########.#..",
        "..#....#.....#..",
        "..############..",
        "..#....#.....#..",
        "..#....#.....#..",
        "..#....#...#.#..",
        "..#....#....#...",
        "................",
    ),
    "角": (
        ".....#..........",
        ".....########...",
        ".....#.....#....",
        "....#.....#.....",
        "...###########..",
        "..##....#....#..",
        ".#.#....#....#..",
        "...###########..",
        "...#....#....#..",
        "...#....#....#..",
        "...###########..",
        "...#....#....#..",
        "...#....#....#..",
        "..#.....#....#..",
        "..#.....#..#.#..",
        ".#......#...#...",
    ),
}

_DIGIT_TEMPLATES: dict[str, np.ndarray] = {
    d: np.array([[1.0 if ch == "#" else 0.0 for ch in row] for row in ASCII_10X8[d]], dtype=np.float32)
    for d in "0123456789"
}

_KERNEL_Y = np.ones((3, 3), dtype=np.uint8)  # 1px dilation for luma JPEG edge
_KERNEL_C = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))  # 3px dilation for 4:2:0 chroma halo


@dataclass(frozen=True)
class ParsedTimestamp:
    dt: datetime
    osd_date_str: str  # MM-DD-YYYY
    osd_time_str: str  # HH:MM:SS
    min_margin: float


def match_digit_slot(img_bgr: np.ndarray, x0: int, y0: int = TL_DIGIT_Y0) -> tuple[str, float]:
    """Match a single 24x30 (8x10 @ 3x3) OSD digit slot under either white or black polarity."""
    roi = img_bgr[y0 : y0 + 10 * OSD_SCALE, x0 : x0 + 8 * OSD_SCALE].astype(np.float32)
    blocks = roi.reshape(10, OSD_SCALE, 8, OSD_SCALE, 3)
    # Center pixel of each 3x3 block is immune to 1px JPEG boundary ringing
    center_bgr = blocks[:, 1, :, 1, :]
    center_gray = (
        0.114 * center_bgr[..., 0]
        + 0.587 * center_bgr[..., 1]
        + 0.299 * center_bgr[..., 2]
    )
    center_chroma = center_bgr.max(axis=-1) - center_bgr.min(axis=-1)
    neutral = np.clip(1.0 - center_chroma / 40.0, 0.0, 1.0)
    white_like = np.clip((center_gray - 210.0) / 45.0, 0.0, 1.0) * neutral
    black_like = np.clip((45.0 - center_gray) / 45.0, 0.0, 1.0) * neutral

    scored: list[tuple[float, str]] = []
    for digit, tmpl in _DIGIT_TEMPLATES.items():
        fg = tmpl == 1.0
        bg = tmpl == 0.0
        best_pol_loss = float("inf")
        for like in (white_like, black_like):
            fg_miss = float((1.0 - like[fg]).mean())
            fg_max_miss = float((1.0 - like[fg]).max())
            bg_false = float(like[bg].mean())
            loss = fg_miss * 3.0 + bg_false * 1.0 + fg_max_miss * 0.5
            if loss < best_pol_loss:
                best_pol_loss = loss
        scored.append((best_pol_loss, digit))

    scored.sort(key=lambda item: item[0])
    best_loss, best_digit = scored[0]
    second_loss, _ = scored[1]
    return best_digit, second_loss - best_loss


def extract_timestamp(img_bgr: np.ndarray) -> ParsedTimestamp:
    """Extract exact date and HH:MM:SS timestamp from the top-left OSD."""
    date_digits: list[str] = []
    margins: list[float] = []
    for sx in DATE_SLOT_XS:
        d, margin = match_digit_slot(img_bgr, sx)
        date_digits.append(d)
        margins.append(margin)

    time_digits: list[str] = []
    for sx in TIME_SLOT_XS:
        d, margin = match_digit_slot(img_bgr, sx)
        time_digits.append(d)
        margins.append(margin)

    mm = "".join(date_digits[0:2])
    dd = "".join(date_digits[2:4])
    yyyy = "".join(date_digits[4:8])
    hh = "".join(time_digits[0:2])
    mi = "".join(time_digits[2:4])
    ss = "".join(time_digits[4:6])

    osd_date_str = f"{mm}-{dd}-{yyyy}"
    osd_time_str = f"{hh}:{mi}:{ss}"
    dt = datetime.strptime(f"{yyyy}-{mm}-{dd} {osd_time_str}", "%Y-%m-%d %H:%M:%S")
    return ParsedTimestamp(
        dt=dt,
        osd_date_str=osd_date_str,
        osd_time_str=osd_time_str,
        min_margin=min(margins),
    )


def render_osd_mask(shape_hw: tuple[int, int], origin_xy: tuple[int, int], text: str) -> np.ndarray:
    """Render an exact 3x3-block binary mask covering only the bitmap strokes of `text`."""
    mask = np.zeros(shape_hw, dtype=np.uint8)
    cx, y0 = origin_xy
    for ch in text:
        if ch in ASCII_10X8:
            for r, row in enumerate(ASCII_10X8[ch]):
                py = y0 + (r + 2) * OSD_SCALE
                for c, bit in enumerate(row):
                    if bit == "#":
                        px = cx + c * OSD_SCALE
                        mask[py : py + OSD_SCALE, px : px + OSD_SCALE] = 255
            cx += 8 * OSD_SCALE
        elif ch in HZK_16X16:
            for r, row in enumerate(HZK_16X16[ch]):
                py = y0 + r * OSD_SCALE
                for c, bit in enumerate(row):
                    if bit == "#":
                        px = cx + c * OSD_SCALE
                        mask[py : py + OSD_SCALE, px : px + OSD_SCALE] = 255
            cx += 16 * OSD_SCALE
        else:
            raise ValueError(f"Unsupported OSD glyph: {ch!r}")
    return mask


def _inpaint_roi_ycrcb(roi_bgr: np.ndarray, base_mask_roi: np.ndarray) -> np.ndarray:
    """Selectively inpaint only masked Y (1px) and Cr/Cb (3px) pixels; keep unmasked BGR exact."""
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)

    mask_y = cv2.dilate(base_mask_roi, _KERNEL_Y, iterations=1)
    mask_c = cv2.dilate(base_mask_roi, _KERNEL_C, iterations=1)

    y_inp = cv2.inpaint(y_ch, mask_y, inpaintRadius=2, flags=cv2.INPAINT_NS)
    cr_inp = cv2.inpaint(cr_ch, mask_c, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    cb_inp = cv2.inpaint(cb_ch, mask_c, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    y_final = np.where(mask_y > 0, y_inp, y_ch)
    cr_final = np.where(mask_c > 0, cr_inp, cr_ch)
    cb_final = np.where(mask_c > 0, cb_inp, cb_ch)

    roi_rebuilt = cv2.cvtColor(cv2.merge([y_final, cr_final, cb_final]), cv2.COLOR_YCrCb2BGR)
    # Leave all non-masked BGR pixels bit-identical to original decoded pixels
    return np.where((mask_c > 0)[..., None], roi_rebuilt, roi_bgr)


def save_lossless_spliced_jpeg(
    orig_path: Path,
    cleaned_bgr: np.ndarray,
    out_path: Path,
    jpeg_quality: int = 95,
) -> bool:
    """Splice only the two MCU-aligned OSD boxes into the original JPEG bitstream via jpegtran -drop.

    Returns True when lossless DCT-block splicing was used (preserving 93.44% of the frame with
    zero JPEG re-quantization), or False if falling back to full-frame encoding.
    """
    jpegtran = shutil.which("jpegtran")
    with Image.open(orig_path) as im_orig:
        qtables = getattr(im_orig, "quantization", None)
        subsampling = JpegImagePlugin.get_sampling(im_orig) if im_orig.format == "JPEG" else None

    if jpegtran and qtables and subsampling == 2:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            tl_patch = tmp / "tl.jpg"
            br_patch = tmp / "br.jpg"
            mid_jpg = tmp / "mid.jpg"

            for (x1, y1, x2, y2), patch_path in ((TL_MCU_BOX, tl_patch), (BR_MCU_BOX, br_patch)):
                patch_rgb = cv2.cvtColor(cleaned_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                Image.fromarray(patch_rgb).save(
                    patch_path, format="JPEG", qtables=qtables, subsampling=subsampling
                )

            subprocess.run(
                [
                    jpegtran,
                    "-copy",
                    "all",
                    "-drop",
                    f"+{TL_MCU_BOX[0]}+{TL_MCU_BOX[1]}",
                    str(tl_patch),
                    "-outfile",
                    str(mid_jpg),
                    str(orig_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            subprocess.run(
                [
                    jpegtran,
                    "-copy",
                    "all",
                    "-drop",
                    f"+{BR_MCU_BOX[0]}+{BR_MCU_BOX[1]}",
                    str(br_patch),
                    "-outfile",
                    str(out_path),
                    str(mid_jpg),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        return True

    # Fallback: preserve original quantization tables if available
    if qtables and subsampling is not None:
        rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(out_path, format="JPEG", qtables=qtables, subsampling=subsampling)
        return False

    ok = cv2.imwrite(str(out_path), cleaned_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise IOError(f"Failed to write cleaned frame: {out_path}")
    return False


def remove_osd(
    img_bgr: np.ndarray,
    parsed: ParsedTimestamp,
    weekday: str = WEEKDAY_LABEL,
    br_label: str = BR_LABEL,
) -> np.ndarray:
    """Remove top-left timestamp OSD and bottom-right camera OSD with pixel-tight masks."""
    h, w = img_bgr.shape[:2]
    tl_text = f"{parsed.osd_date_str} {weekday} {parsed.osd_time_str}"
    base_mask = render_osd_mask((h, w), TL_ORIGIN, tl_text) | render_osd_mask(
        (h, w), BR_ORIGIN, br_label
    )

    cleaned = img_bgr.copy()
    for x1, y1, x2, y2 in (TL_INPAINT_ROI, BR_INPAINT_ROI):
        cleaned[y1:y2, x1:x2] = _inpaint_roi_ycrcb(
            img_bgr[y1:y2, x1:x2], base_mask[y1:y2, x1:x2]
        )
    return cleaned


def _frame_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"(\d+)", path.stem)
    return (int(match.group(1)) if match else 0, path.name)


def _rel_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def build_qa_preview(
    input_dir: Path,
    clean_dir: Path,
    records: list[dict[str, Any]],
    output_path: Path,
    sample_indices: tuple[int, ...] = (1, 50, 80, 175),
) -> None:
    """Generate a visual QA collage (full-frame + 2x zoomed TL/BR before/after) for inspection."""
    by_idx = {r["frame_index"]: r for r in records}
    rows: list[np.ndarray] = []

    for idx in sample_indices:
        rec = by_idx[idx]
        orig = cv2.imread(str(input_dir / Path(rec["orig_file"]).name))
        clean = cv2.imread(str(clean_dir / Path(rec["clean_file"]).name))
        if orig is None or clean is None:
            raise FileNotFoundError(f"Failed to load frame {idx} for QA preview")

        # Row part 1: Header bar + half-res full-frame Before | After (640x360 each -> 1280x392)
        header = np.full((32, 1280, 3), 24, dtype=np.uint8)
        cv2.putText(
            header,
            f"#{idx:03d} ORIG | {rec['timestamp']}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            header,
            f"#{idx:03d} CLEAN | {Path(rec['clean_file']).name}",
            (650, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 255, 0),
            2,
        )
        orig_half = cv2.resize(orig, (640, 360), interpolation=cv2.INTER_AREA)
        clean_half = cv2.resize(clean, (640, 360), interpolation=cv2.INTER_AREA)
        full_row = np.vstack([header, np.hstack([orig_half, clean_half])])

        # Row part 2: 2x zoomed TL (40..680, 40..100 -> 1280x120) Orig & Clean stacked
        tl_orig_z = cv2.resize(orig[40:100, 40:680], (1280, 120), interpolation=cv2.INTER_NEAREST)
        tl_clean_z = cv2.resize(clean[40:100, 40:680], (1280, 120), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tl_orig_z, "TL 2x ORIG", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(tl_clean_z, "TL 2x CLEAN", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Row part 3: 2x zoomed BR Orig | Clean side-by-side (padded to 1280x124)
        br_orig_z = cv2.resize(orig[616:678, 900:1164], (528, 124), interpolation=cv2.INTER_NEAREST)
        br_clean_z = cv2.resize(clean[616:678, 900:1164], (528, 124), interpolation=cv2.INTER_NEAREST)
        cv2.putText(br_orig_z, "BR 2x ORIG", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(br_clean_z, "BR 2x CLEAN", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        br_bar = np.zeros((124, 1280, 3), dtype=np.uint8)
        br_bar[:, 60 : 60 + 528] = br_orig_z
        br_bar[:, 692 : 692 + 528] = br_clean_z

        sep = np.full((6, 1280, 3), 40, dtype=np.uint8)
        rows.extend([full_row, tl_orig_z, tl_clean_z, br_bar, sep])

    collage = np.vstack(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), collage, [int(cv2.IMWRITE_JPEG_QUALITY), 95])


def preprocess_frames(
    input_dir: Path,
    output_dir: Path,
    manifest_path: Path,
    repo_root: Path,
    jpeg_quality: int = 95,
    qa_preview_path: Path | None = None,
) -> dict[str, Any]:
    """Extract exact OSD timestamps, clean OSDs, save renamed frames, and write manifest JSON."""
    image_paths = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
        key=_frame_sort_key,
    )
    if not image_paths:
        raise FileNotFoundError(f"No image files found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove stale files in output_dir only if re-running cleanly
    for stale in output_dir.glob("*.jpg"):
        stale.unlink()

    parsed_items: list[tuple[int, Path, np.ndarray, ParsedTimestamp]] = []
    for pos, path in enumerate(image_paths, start=1):
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Failed to read image: {path}")
        if img.shape[:2] != (720, 1280):
            raise ValueError(f"Unexpected resolution {img.shape[:2]} for {path}; expected (720, 1280)")
        match = re.search(r"(\d+)", path.stem)
        frame_idx = int(match.group(1)) if match else pos
        parsed = extract_timestamp(img)
        parsed_items.append((frame_idx, path, img, parsed))

    # Strict monotonicity and interval validation before writing outputs
    intervals: list[int] = []
    for i in range(1, len(parsed_items)):
        prev_idx, _, _, prev_p = parsed_items[i - 1]
        curr_idx, _, _, curr_p = parsed_items[i]
        delta = int((curr_p.dt - prev_p.dt).total_seconds())
        if delta <= 0:
            raise ValueError(
                f"Non-monotonic timestamp between frame {prev_idx:03d} ({prev_p.dt.isoformat()}) "
                f"and frame {curr_idx:03d} ({curr_p.dt.isoformat()}): delta={delta}s"
            )
        if delta < 60 or delta > 600:
            raise ValueError(
                f"Out-of-range interval between frame {prev_idx:03d} and {curr_idx:03d}: delta={delta}s"
            )
        intervals.append(delta)

    records: list[dict[str, Any]] = []
    min_digit_margin = float("inf")
    spliced_count = 0
    for frame_idx, orig_path, img, parsed in parsed_items:
        min_digit_margin = min(min_digit_margin, parsed.min_margin)
        clean_img = remove_osd(img, parsed)
        clean_name = f"{parsed.dt.strftime('%Y-%m-%d_%H-%M-%S')}_{frame_idx:03d}.jpg"
        clean_path = output_dir / clean_name
        if save_lossless_spliced_jpeg(orig_path, clean_img, clean_path, jpeg_quality=jpeg_quality):
            spliced_count += 1

        h, w = clean_img.shape[:2]
        records.append(
            {
                "frame_index": frame_idx,
                "timestamp": parsed.dt.isoformat(timespec="seconds"),
                "orig_file": _rel_path(orig_path, repo_root),
                "clean_file": _rel_path(clean_path, repo_root),
                "width": w,
                "height": h,
            }
        )

    # Verify lexicographical order of clean filenames equals chronological order
    clean_names = [Path(r["clean_file"]).name for r in records]
    if clean_names != sorted(clean_names):
        raise AssertionError("Clean filenames are not in strict lexicographical == chronological order")

    interval_hist: dict[str, int] = {}
    for d in intervals:
        key = str(d)
        interval_hist[key] = interval_hist.get(key, 0) + 1

    manifest: dict[str, Any] = {
        "camera_label": BR_LABEL,
        "source_dir": _rel_path(input_dir, repo_root),
        "clean_dir": _rel_path(output_dir, repo_root),
        "total_frames": len(records),
        "start_timestamp": records[0]["timestamp"],
        "end_timestamp": records[-1]["timestamp"],
        "interval_seconds": {
            "min": min(intervals) if intervals else 0,
            "median": int(statistics.median(intervals)) if intervals else 0,
            "max": max(intervals) if intervals else 0,
            "histogram": dict(sorted(interval_hist.items(), key=lambda kv: int(kv[0]))),
        },
        "min_digit_match_margin": round(min_digit_margin, 4),
        "lossless_mcu_spliced_frames": spliced_count,
        "frames": records,
    }

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if qa_preview_path is not None:
        build_qa_preview(input_dir, output_dir, records, qa_preview_path)

    return manifest


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Extract exact OSD timestamps and cleanly remove OSDs from C200 replay frames."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=repo_root / "data" / "pic",
        help="Directory containing original camera snapshots (never modified).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "data" / "pic_clean",
        help="Directory to write OSD-cleaned, timestamp-named snapshots.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=repo_root / "data" / "cleaned" / "c200_frames_manifest.json",
        help="Output JSON manifest path.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG output quality (default: 95).",
    )
    parser.add_argument(
        "--qa-preview",
        type=Path,
        default=None,
        help="Optional output path for visual QA comparison collage.",
    )
    args = parser.parse_args()

    manifest = preprocess_frames(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        manifest_path=args.manifest,
        repo_root=repo_root,
        jpeg_quality=args.jpeg_quality,
        qa_preview_path=args.qa_preview,
    )
    print(
        json.dumps(
            {
                "total_frames": manifest["total_frames"],
                "start_timestamp": manifest["start_timestamp"],
                "end_timestamp": manifest["end_timestamp"],
                "interval_seconds": manifest["interval_seconds"],
                "min_digit_match_margin": manifest["min_digit_match_margin"],
                "output_dir": str(args.output_dir),
                "manifest": str(args.manifest),
                "qa_preview": str(args.qa_preview) if args.qa_preview else None,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
