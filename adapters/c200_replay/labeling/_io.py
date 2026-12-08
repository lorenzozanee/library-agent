from __future__ import annotations

import hashlib
import math
import os
import shutil
from pathlib import Path

import cv2
import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, path)


def atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def atomic_imwrite(path: Path, img: np.ndarray, params: list[int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}{path.suffix}")
    ok = cv2.imwrite(str(tmp), img, params or [])
    if not ok:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"Failed to encode image: {path}")
    os.replace(tmp, path)


def validate_and_clamp_bbox(
    bbox: list[float], img_w: int, img_h: int, context: str
) -> list[float]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"Invalid {context} bbox length: {bbox}")
    coords = [float(v) for v in bbox]
    if not all(math.isfinite(v) for v in coords):
        raise ValueError(f"Non-finite coordinates in {context} bbox={bbox}")
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Inverted coordinates in {context} bbox={bbox}")
    x1 = max(0.0, min(float(img_w), x1))
    x2 = max(0.0, min(float(img_w), x2))
    y1 = max(0.0, min(float(img_h), y1))
    y2 = max(0.0, min(float(img_h), y2))
    if x2 - x1 < 4.0 or y2 - y1 < 4.0:
        raise ValueError(f"Degenerate (<4px) {context} bbox={bbox}")
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
