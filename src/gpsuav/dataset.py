"""UAV-VisLoc region index: drone frame labels and satellite map per region."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .geotiff import SatelliteMap

REGIONS = [f"{i:02d}" for i in range(1, 12)]

TELEMETRY = ["date", "lat", "lon", "height", "Omega", "Kappa", "Phi1", "Phi2"]

# Known label errors in the published CSVs: (first frame, last frame, shift) -> frames in the range take
# their telemetry from the row `shift` frames later.
#
# Region 06, frames 99-184 (the 10:43-10:48 flight segment): every image matches the GPS row 6 frames
# later. Evidence: the CSV is not chronological, and the 6 rows just before the segment (93-98) are
# ground-level records (height ~499 m vs ~840 m) that do not belong to the flight; a retrieval model never
# trained on region 06 lands ~350 m ahead along track on both legs of the segment (median 376 m), and
# re-pairing each image with row n+6 drops that to 45 m, while every other leg is best at shift 0.
LABEL_SHIFTS: dict[str, list[tuple[int, int, int]]] = {"06": [(99, 184, 6)]}


def data_root() -> Path:
    return Path(os.environ.get("GPSUAV_DATA", Path.home() / "Desktop" / "data" / "raw"))


def satellite_paths(region: str) -> list[Path]:
    paths = sorted((data_root() / region).glob(f"satellite{region}*.tif"))
    if not paths:
        raise FileNotFoundError(f"no satellite map for region {region} in {data_root()}")
    return paths


@lru_cache(maxsize=None)
def satellite_map(region: str) -> SatelliteMap:
    return SatelliteMap(satellite_paths(region))


def load_frames(region: str) -> pd.DataFrame:
    """One row per drone frame: GPS position, altitude, attitude angles and image path.

    Columns (from the dataset CSV): lat, lon, height (m), Omega, Kappa, Phi1, Phi2 (degrees).
    `label_fixed` marks frames whose telemetry was re-paired by LABEL_SHIFTS.
    """
    df = pd.read_csv(data_root() / region / f"{region}.csv", dtype={"date": str})
    # ISO timestamps everywhere except region 07, which uses an undocumented format -> NaT
    df["date"] = pd.to_datetime(df["date"].str.strip(), format="%Y-%m-%dT%H:%M:%S", errors="coerce")
    for col in ("Omega", "Kappa", "Phi1", "Phi2"):  # region 07 has no attitude columns
        if col not in df:
            df[col] = float("nan")
    df = apply_label_shifts(region, df)
    df.insert(0, "region", region)
    df["path"] = [data_root() / region / "drone" / f for f in df["filename"]]
    return df


def apply_label_shifts(region: str, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label_fixed"] = False
    original = df.set_index("num")[TELEMETRY]
    for first, last, shift in LABEL_SHIFTS.get(region, []):
        rows = df.num.between(first, last)
        source = df.loc[rows, "num"] + shift
        if not source.isin(original.index).all():
            raise ValueError(f"region {region}: shift {shift} for frames {first}-{last} leaves the CSV")
        for col in TELEMETRY:  # column by column keeps each dtype (datetime, float)
            df.loc[rows, col] = original.loc[source, col].to_numpy()
        df.loc[rows, "label_fixed"] = True
    return df
