from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

# Exact Hikvision OSD scar inner boxes + feather radius (1280x720)
TL_CORE_BOX = (44, 42, 678, 102)  # covers "MM-DD-YYYY 星期四 HH:MM:SS"
BR_CORE_BOX = (906, 616, 1158, 680)  # covers "C201东南角"

# Clean adjacent collars used for local sub-pixel alignment & LAB color matching
TL_ALIGN_ROI = (32, 112, 700, 232)
BR_ALIGN_ROI = (740, 420, 1220, 610)


def _estimate_local_shift(ref_bgr: np.ndarray, mov_bgr: np.ndarray, roi: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = roi
    g1 = cv2.cvtColor(ref_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(mov_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((g1.shape[1], g1.shape[0]), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(g1, g2, win)
    # Clamp shift defensively to avoid outlier warps
    dx = float(np.clip(dx, -4.0, 4.0))
    dy = float(np.clip(dy, -4.0, 4.0))
    return dx, dy


def _warp_shift(img_bgr: np.ndarray, dx: float, dy: float) -> np.ndarray:
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return img_bgr
    mat = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
    return cv2.warpAffine(
        img_bgr,
        mat,
        (img_bgr.shape[1], img_bgr.shape[0]),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _blend_patch(
    base_bgr: np.ndarray,
    ai_bgr: np.ndarray,
    core_box: tuple[int, int, int, int],
    align_roi: tuple[int, int, int, int],
    feather_ksize: int = 19,
) -> tuple[np.ndarray, tuple[float, float]]:
    h, w = base_bgr.shape[:2]
    dx, dy = _estimate_local_shift(base_bgr, ai_bgr, align_roi)
    warped = _warp_shift(ai_bgr, dx, dy)

    x1, y1, x2, y2 = core_box
    pad = feather_ksize
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)

    # Match local LAB mean on the clean outer ring (between padded box and core box)
    ring_mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
    ring_mask[(y1 - ry1) : (y2 - ry1), (x1 - rx1) : (x2 - rx1)] = False
    base_roi_lab = cv2.cvtColor(base_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2LAB).astype(np.float32)
    warp_roi_lab = cv2.cvtColor(warped[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2LAB).astype(np.float32)
    if ring_mask.any():
        for ch in range(3):
            delta = float(np.median(base_roi_lab[:, :, ch][ring_mask] - warp_roi_lab[:, :, ch][ring_mask]))
            delta = float(np.clip(delta, -10.0, 10.0))
            warp_roi_lab[:, :, ch] = np.clip(warp_roi_lab[:, :, ch] + delta, 0.0, 255.0)
    matched_roi_bgr = cv2.cvtColor(warp_roi_lab.astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

    alpha = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.float32)
    alpha[(y1 - ry1) : (y2 - ry1), (x1 - rx1) : (x2 - rx1)] = 1.0
    k = feather_ksize | 1
    alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    # Keep core interior near 1.0 while smoothly tapering outer feather
    alpha = np.clip(alpha * 1.15, 0.0, 1.0)
    # Ensure exact 0.0 on the outermost 2px border so zero seam exists outside the ROI
    alpha[:2, :] = 0.0
    alpha[-2:, :] = 0.0
    alpha[:, :2] = 0.0
    alpha[:, -2:] = 0.0

    out = base_bgr.copy()
    base_roi = base_bgr[ry1:ry2, rx1:rx2].astype(np.float32)
    blended = matched_roi_bgr * alpha[:, :, None] + base_roi * (1.0 - alpha[:, :, None])
    out[ry1:ry2, rx1:rx2] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out, (dx, dy)


def build_hybrid_frames(
    clean_dir: Path,
    ai_full_dir: Path,
    out_dir: Path,
    jpeg_quality: int = 95,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_files = sorted(clean_dir.glob("*.jpg"))
    tl_shifts: list[tuple[float, float]] = []
    br_shifts: list[tuple[float, float]] = []

    for cf in clean_files:
        af = ai_full_dir / cf.name
        if not af.exists():
            raise FileNotFoundError(f"Missing full AI frame: {af}")
        base = cv2.imread(str(cf))
        ai = cv2.imread(str(af))
        if base is None or ai is None:
            raise RuntimeError(f"Failed to decode {cf.name}")
        if ai.shape[:2] != base.shape[:2]:
            ai = cv2.resize(ai, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_AREA)

        merged, tl_s = _blend_patch(base, ai, TL_CORE_BOX, TL_ALIGN_ROI)
        merged, br_s = _blend_patch(merged, ai, BR_CORE_BOX, BR_ALIGN_ROI)
        tl_shifts.append(tl_s)
        br_shifts.append(br_s)

        tmp_out = out_dir / f".{cf.name}.tmp.jpg"
        ok = cv2.imwrite(str(tmp_out), merged, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if not ok:
            raise RuntimeError(f"Failed to write {cf.name}")
        tmp_out.replace(out_dir / cf.name)

    max_tl = max(max(abs(dx), abs(dy)) for dx, dy in tl_shifts)
    max_br = max(max(abs(dx), abs(dy)) for dx, dy in br_shifts)
    return {
        "processed_frames": len(clean_files),
        "max_compensated_tl_shift_px": round(max_tl, 2),
        "max_compensated_br_shift_px": round(max_br, 2),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Build sub-pixel-aligned, LAB-matched feathered hybrid AI restore frames."
    )
    parser.add_argument("--clean-dir", type=Path, default=root / "data/pic_clean")
    parser.add_argument("--ai-full-dir", type=Path, default=root / "data/pic_clean_ai_restore_full")
    parser.add_argument("--out-dir", type=Path, default=root / "data/pic_clean_ai_restore")
    args = parser.parse_args()

    # Non-destructively back up existing full-frame AI restore folder on first run
    if not args.ai_full_dir.exists() and args.out_dir.exists():
        shutil.copytree(args.out_dir, args.ai_full_dir)
        print(f"Backed up full-frame AI frames to {args.ai_full_dir}")

    summary = build_hybrid_frames(args.clean_dir, args.ai_full_dir, args.out_dir)
    print("HYBRID BUILD DONE:", summary)


if __name__ == "__main__":
    main()
