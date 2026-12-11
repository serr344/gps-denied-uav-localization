"""Per-frame training labels: split, corrected heading, ground scale and disk size.

Inputs: dataset CSVs + outputs/labels/motion.csv (from estimate_motion.py).
Output: outputs/labels/frames.csv

Rules (all decided from the exploration):
  * region 07 is dropped (30 frames, 47 m tall map, no attitude data);
  * frames whose altitude is >50 m off the region median are dropped (take-off, a stray block in 06);
  * heading = Phi1 + compass correction, where the correction (image heading - Phi1) is a running
    median of 15 measurements inside the same straight flight leg, because the compass error
    depends on flight direction but is stable along a leg;
  * metres per pixel = running median of 15 measurements in the region, using only pairs flown
    straight and level (frame-to-frame scale change <3%, rotation <5 deg).

Two quality scores are stored, not applied; the training script decides what to filter:
  * texture: mean gradient strength of the frame centre (low = water, bare field, haze);
  * sat_valid: share of the satellite disk that lies on the map (low = frame at the map edge).

Needs the image caches from build_cache.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpsuav.dataset import load_frames  # noqa: E402
from gpsuav.pairs import disk_mask, drone_cache_path, sat_disk  # noqa: E402

LABELS = Path(__file__).resolve().parents[1] / "outputs" / "labels"
SPLIT = {"train": ["01", "02", "03", "04", "08", "09"], "val": ["06", "10"], "test": ["05", "11"]}
WINDOW = 15
LEG_TURN_DEG = 30  # consecutive Phi1 change that starts a new flight leg


def wrap(deg):
    return (np.asarray(deg, float) + 180) % 360 - 180


def running_median(values: pd.Series, groups: pd.Series) -> pd.Series:
    """Centred running median of measured values within each group, then filled from the nearest measurement."""
    out = values.groupby(groups).transform(lambda s: s.rolling(WINDOW, center=True, min_periods=3).median())
    out = out.where(values.notna())  # keep only positions that had a measurement
    return out.groupby(groups).transform(fill_nearest)


def fill_nearest(s: pd.Series) -> pd.Series:
    """Fill gaps with the value of the nearest (by position) non-missing entry."""
    known = np.flatnonzero(s.notna().values)
    if len(known) == 0:
        return s
    pos = np.arange(len(s))
    idx = np.clip(np.searchsorted(known, pos), 1, max(len(known) - 1, 1))
    left, right = known[np.maximum(idx - 1, 0)], known[np.minimum(idx, len(known) - 1)]
    nearest = np.where(pos - left <= right - pos, left, right)
    return pd.Series(s.values[nearest], index=s.index)


def region_labels(region: str, split: str, motion: pd.DataFrame) -> pd.DataFrame:
    df = load_frames(region)
    df = df[(df.height - df.height.median()).abs() <= 50].reset_index(drop=True)
    w, h = Image.open(df.path.iloc[0]).size
    df["img_w"], df["img_h"] = w, h

    mo = motion[motion.region == region].set_index("filename")
    df = df.join(mo[["m_per_px", "heading_img", "scale_change", "rot_deg"]], on="filename")
    df["leg"] = (np.abs(wrap(df.Phi1.diff().fillna(0))) > LEG_TURN_DEG).cumsum()

    level = (df.scale_change - 1).abs().lt(0.03) & df.rot_deg.abs().lt(5)  # straight and level pair
    whole = pd.Series(0, index=df.index)

    raw_corr = pd.Series(wrap(df.heading_img - df.Phi1), index=df.index).where(level)
    # legs without any measurement fall back to the region-wide running median
    corr = running_median(raw_corr, df.leg).fillna(running_median(raw_corr, whole))
    df["heading_corr"] = corr
    df["heading"] = (df.Phi1 + corr) % 360

    df["m_per_px"] = running_median(df.m_per_px.where(level), whole)
    df["measured"] = level & df.heading_img.notna()
    df["disk_m"] = df.img_h * df.m_per_px  # diameter of the north-up disk = frame height on the ground
    df["footprint_w_m"] = df.img_w * df.m_per_px
    df["split"] = split
    return df[["region", "split", "num", "filename", "lat", "lon", "height", "Phi1", "heading", "heading_corr",
               "m_per_px", "disk_m", "footprint_w_m", "img_w", "img_h", "leg", "measured", "label_fixed"]]


def texture_score(region: str, filename: str) -> float:
    """Mean Sobel gradient magnitude of the central square of the frame, at 128 px."""
    img = cv2.imread(str(drone_cache_path(region, filename)), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    side = int(h / np.sqrt(2))  # square inscribed in the north-up disk, so any heading sees the same area
    crop = img[(h - side) // 2:(h + side) // 2, (w - side) // 2:(w + side) // 2]
    crop = cv2.GaussianBlur(cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.float32)
    return float(np.hypot(cv2.Sobel(crop, cv2.CV_32F, 1, 0), cv2.Sobel(crop, cv2.CV_32F, 0, 1)).mean())


def sat_valid_fraction(f: pd.Series, px: int = 64) -> float:
    """Share of the satellite disk covered by map pixels (black = off the map or a gap between pieces)."""
    mask = disk_mask(px).astype(bool)
    return float(sat_disk(f.region, f.lat, f.lon, f.disk_m, px).any(axis=2)[mask].mean())


def main() -> None:
    motion = pd.read_csv(LABELS / "motion.csv", dtype={"region": str})
    parts = [region_labels(r, s, motion) for s, regs in SPLIT.items() for r in regs]
    frames = pd.concat(parts, ignore_index=True)
    frames["texture"] = [texture_score(r, f) for r, f in zip(frames.region, frames.filename)]
    frames["sat_valid"] = [sat_valid_fraction(f) for _, f in frames.iterrows()]
    frames.to_csv(LABELS / "frames.csv", index=False)
    summary = frames.groupby(["split", "region"]).agg(
        frames=("filename", "size"), measured_pct=("measured", "mean"),
        footprint_m=("footprint_w_m", "median"), disk_m=("disk_m", "median"),
        corr_med=("heading_corr", "median"), corr_abs_p90=("heading_corr", lambda s: s.abs().quantile(0.9)),
        texture_p10=("texture", lambda s: s.quantile(0.1)), texture_med=("texture", "median"),
        off_map_pct=("sat_valid", lambda s: 100 * (s < 0.95).mean()),
    )
    summary["measured_pct"] *= 100
    print(summary.round(1).to_string())
    print(frames.groupby("split").size().to_string())


if __name__ == "__main__":
    main()
