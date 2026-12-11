"""Drone/satellite training pairs.

Both views are cut as the same north-up disk on the ground:

  * drone: the frame is rotated north-up by its heading and the disk inscribed in the frame
    height is kept. A disk (not a square) stays fully inside the frame for any heading.
  * satellite: a disk of the same diameter in metres, centred on the GPS position.

At inference the satellite database is precomputed north-up, so the query must be north-up as
well; the heading comes from the compass, which is why training adds heading noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .dataset import satellite_map

CACHE = Path(__file__).resolve().parents[2] / "outputs" / "cache"
SAT_FACTOR = 4  # satellite cache is the original map shrunk 4x (~1.1 m/px)


def sat_cache_path(region: str) -> Path:
    return CACHE / f"sat_{region}_x{SAT_FACTOR}.npy"


def drone_cache_path(region: str, filename: str) -> Path:
    return CACHE / "drone" / region / filename


@lru_cache(maxsize=None)
def sat_array(region: str) -> np.ndarray:
    """Memory-mapped satellite cache; opened lazily so each DataLoader worker maps it itself."""
    return np.load(sat_cache_path(region), mmap_mode="r")


def disk_mask(size: int) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    c = (size - 1) / 2
    return ((yy - c) ** 2 + (xx - c) ** 2 <= (size / 2) ** 2).astype(np.uint8)


def drone_disk(img: np.ndarray, heading_deg: float, out_px: int) -> np.ndarray:
    """North-up disk of diameter = frame height, resampled to out_px x out_px."""
    h, w = img.shape[:2]
    s = out_px / h
    # rotate clockwise by heading about the frame centre, scale, move the centre to the output centre
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), -heading_deg, s)
    rot[:, 2] += out_px / 2 - w / 2, out_px / 2 - h / 2
    out = cv2.warpAffine(img, rot, (out_px, out_px), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out * disk_mask(out_px)[..., None]


def sat_disk(region: str, lat: float, lon: float, diameter_m: float, out_px: int,
             rot_deg: float = 0.0, shift_m: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """North-up satellite disk (optionally rotated / shifted east,north in metres) from the cache."""
    m = satellite_map(region)
    arr = sat_array(region)
    row, col = m.latlon_to_px(lat, lon)
    row = row / SAT_FACTOR - shift_m[1] / (m.m_per_px_y * SAT_FACTOR)
    col = col / SAT_FACTOR + shift_m[0] / (m.m_per_px_x * SAT_FACTOR)
    d_px = diameter_m / (m.m_per_px * SAT_FACTOR)
    half = int(math.ceil(d_px * 0.75)) + 2  # window covering the disk at any rotation
    r0, c0 = int(row) - half, int(col) - half
    win = np.zeros((2 * half, 2 * half, 3), np.uint8)
    rs, cs = max(r0, 0), max(c0, 0)
    re, ce = min(r0 + 2 * half, arr.shape[0]), min(c0 + 2 * half, arr.shape[1])
    if rs < re and cs < ce:
        win[rs - r0:re - r0, cs - c0:ce - c0] = arr[rs:re, cs:ce]
    s = out_px / d_px
    M = cv2.getRotationMatrix2D((col - c0, row - r0), rot_deg, s)
    M[:, 2] += out_px / 2 - (col - c0), out_px / 2 - (row - r0)
    out = cv2.warpAffine(win, M, (out_px, out_px), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out * disk_mask(out_px)[..., None]


@dataclass
class PairAugment:
    """Train-time perturbations that mimic what goes wrong in the field."""

    heading_noise_deg: float = 0.0  # compass error
    scale_jitter: float = 0.0  # altitude / footprint error, relative
    shift_m: float = 0.0  # GPS label error and position inside the database cell


def make_pair(frame: pd.Series, out_px: int, aug: PairAugment | None = None,
              rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(drone, satellite) RGB disks for one row of frames.csv."""
    aug = aug or PairAugment()
    rng = rng or np.random.default_rng()
    img = cv2.cvtColor(cv2.imread(str(drone_cache_path(frame.region, frame.filename))), cv2.COLOR_BGR2RGB)
    heading = frame.heading + rng.uniform(-1, 1) * aug.heading_noise_deg
    drone = drone_disk(img, heading, out_px)
    diameter = frame.disk_m * (1 + rng.uniform(-1, 1) * aug.scale_jitter)
    shift = tuple(rng.uniform(-1, 1, 2) * aug.shift_m)
    sat = sat_disk(frame.region, frame.lat, frame.lon, diameter, out_px, shift_m=shift)
    return drone, sat
