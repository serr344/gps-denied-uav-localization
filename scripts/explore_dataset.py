"""First look at UAV-VisLoc: per-region statistics, flight tracks on the map, sample drone/satellite pairs.

Outputs (outputs/explore/):
  summary.csv          one row per region
  track_<region>.jpg   satellite overview with the GPS track (start = green, end = red)
  pairs_<region>.jpg   drone frames next to the satellite crop at their GPS position
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpsuav.dataset import REGIONS, load_frames, satellite_map  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "explore"
CACHE = OUT.parent / "cache"
OVERVIEW_FACTOR = 16  # ~4.5 m per overview pixel
CROP_M = 800  # side of the satellite crop shown next to each drone frame
PANEL = 400  # px per panel in the pair figures


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))


def overview(region: str) -> np.ndarray:
    """Downsampled map, cached because building it reads the whole GeoTIFF once."""
    path = CACHE / f"overview_{region}_{OVERVIEW_FACTOR}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), cv2.cvtColor(satellite_map(region).overview(OVERVIEW_FACTOR), cv2.COLOR_RGB2BGR))
    return cv2.imread(str(path))  # BGR


def region_stats(region: str, df: pd.DataFrame) -> dict:
    m = satellite_map(region)
    lat_t, lon_l, lat_b, lon_r = m.bounds
    inside = df.lat.between(lat_b, lat_t) & df.lon.between(lon_l, lon_r)
    step = haversine_m(df.lat.values[:-1], df.lon.values[:-1], df.lat.values[1:], df.lon.values[1:])
    dt = df.date.diff().dt.total_seconds().iloc[1:]
    sizes = pd.Series([Image.open(p).size for p in df.path]).value_counts()
    return {
        "region": region,
        "frames": len(df),
        "date": f"{df.date.min():%Y-%m-%d}" if df.date.notna().any() else "?",
        "flight_min": round((df.date.max() - df.date.min()).total_seconds() / 60, 1),
        "time_monotonic": bool(df.date.is_monotonic_increasing),
        "height_min": round(df.height.min()), "height_med": round(df.height.median()), "height_max": round(df.height.max()),
        "track_km": round(step.sum() / 1000, 1),
        "step_m_med": round(float(np.median(step)), 1),
        "dt_s_med": float(dt.median()),
        "inside_map_%": round(100 * inside.mean(), 1),
        "map_px": f"{m.height}x{m.width}",
        "map_km": f"{m.height * m.m_per_px_y / 1000:.1f}x{m.width * m.m_per_px_x / 1000:.1f}",
        "m_per_px": round(m.m_per_px, 3),
        "cameras": "; ".join(f"{w}x{h}:{n}" for (w, h), n in sizes.items()),
        "omega_abs_med": round(df.Omega.abs().median(), 1), "kappa_abs_med": round(df.Kappa.abs().median(), 1),
    }


def draw_track(region: str, df: pd.DataFrame) -> None:
    img = overview(region).copy()
    m = satellite_map(region)
    rows, cols = m.latlon_to_px(df.lat.values, df.lon.values)
    pts = np.stack([cols, rows], 1) / OVERVIEW_FACTOR
    cv2.polylines(img, [pts.round().astype(np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
    for (x, y), color in [(pts[0], (0, 200, 0)), (pts[-1], (0, 0, 230))]:
        cv2.circle(img, (int(x), int(y)), 8, color, -1)
    scale = min(1.0, 1600 / max(img.shape[:2]))
    cv2.imwrite(str(OUT / f"track_{region}.jpg"), cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))


def north_up(img: np.ndarray, heading_deg: float) -> np.ndarray:
    """Rotate a frame whose top points along `heading_deg` (clockwise from north) so north is up.

    The image is rotated clockwise by the heading; cv2 counts angles counter-clockwise, hence the minus.
    The canvas grows so no corner is cut off.
    """
    h, w = img.shape[:2]
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), -heading_deg, 1.0)
    cos, sin = abs(rot[0, 0]), abs(rot[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    rot[:, 2] += (nw - w) / 2, (nh - h) / 2
    return cv2.warpAffine(img, rot, (nw, nh))


def fit(img: np.ndarray, size: int = PANEL) -> np.ndarray:
    """Letterbox into a size x size panel."""
    s = size / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    panel = np.zeros((size, size, 3), np.uint8)
    y, x = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    panel[y:y + img.shape[0], x:x + img.shape[1]] = img
    return panel


def draw_pairs(region: str, df: pd.DataFrame, n: int = 4) -> None:
    """Columns: raw drone frame | frame rotated north-up by Phi1 | satellite crop (north up) at GPS."""
    m = satellite_map(region)
    crop_px = int(CROP_M / m.m_per_px)
    rows = []
    for i in np.linspace(0, len(df) - 1, n + 2).round().astype(int)[1:-1]:
        f = df.iloc[i]
        drone = cv2.imread(str(f.path), cv2.IMREAD_REDUCED_COLOR_4)
        r, c = m.latlon_to_px(f.lat, f.lon)
        sat = cv2.cvtColor(m.read(int(r) - crop_px // 2, int(c) - crop_px // 2, crop_px, crop_px), cv2.COLOR_RGB2BGR)
        sat = fit(sat)
        cv2.drawMarker(sat, (PANEL // 2, PANEL // 2), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        rotated = north_up(drone, f.Phi1) if np.isfinite(f.Phi1) else np.zeros_like(drone)
        panels = [fit(drone), fit(rotated), sat]
        label = f"{f.filename}  h={f.height:.0f}m  Phi1={f.Phi1:.0f}  Phi2={f.Phi2:.0f}"
        cv2.putText(panels[0], label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.hstack(panels))
    cv2.imwrite(str(OUT / f"pairs_{region}.jpg"), np.vstack(rows))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = []
    for region in REGIONS:
        df = load_frames(region)
        stats.append(region_stats(region, df))
        draw_track(region, df)
        draw_pairs(region, df)
        print(f"region {region} done", flush=True)
    table = pd.DataFrame(stats)
    table.to_csv(OUT / "summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
