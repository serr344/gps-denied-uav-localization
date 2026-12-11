"""UAV-VisLoc region index: drone frame labels and satellite map per region."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .geotiff import SatelliteMap

REGIONS = [f"{i:02d}" for i in range(1, 12)]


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
    """
    df = pd.read_csv(data_root() / region / f"{region}.csv", dtype={"date": str})
    # ISO timestamps everywhere except region 07, which uses an undocumented format -> NaT
    df["date"] = pd.to_datetime(df["date"].str.strip(), format="%Y-%m-%dT%H:%M:%S", errors="coerce")
    for col in ("Omega", "Kappa", "Phi1", "Phi2"):  # region 07 has no attitude columns
        if col not in df:
            df[col] = float("nan")
    df.insert(0, "region", region)
    df["path"] = [data_root() / region / "drone" / f for f in df["filename"]]
    return df
