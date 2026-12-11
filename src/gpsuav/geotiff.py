"""Windowed reading of large, tiled, uncompressed GeoTIFF satellite maps.

The UAV-VisLoc maps are up to ~4.5 GB each, so they are never loaded whole.
Only the 256x256 tiles that overlap a requested window are read from disk.
A region's map may be split into several files on one shared pixel grid
(region 09); `SatelliteMap` hides that and exposes one virtual image.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile

# Metres per degree; accurate to <0.5% at these latitudes, enough for footprints and errors.
M_PER_DEG_LAT = 110_950.0
M_PER_DEG_LON_EQUATOR = 111_320.0


@dataclass
class _Piece:
    """One GeoTIFF file: tile index plus its offset in the region's pixel grid."""

    path: Path
    height: int
    width: int
    tile: int
    offsets: tuple[int, ...]
    lon0: float  # longitude of the top-left pixel corner
    lat0: float  # latitude of the top-left pixel corner
    deg_x: float  # degrees per pixel, east
    deg_y: float  # degrees per pixel, south
    row0: int = 0  # placement in the region grid
    col0: int = 0

    @classmethod
    def open(cls, path: Path) -> "_Piece":
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            if not page.is_tiled or page.compression != 1 or page.planarconfig != 1 or page.dtype != np.uint8:
                raise ValueError(f"{path}: expected tiled, uncompressed, interleaved uint8 RGB")
            deg_x, deg_y, _ = page.tags["ModelPixelScaleTag"].value
            _, _, _, lon0, lat0, _ = page.tags["ModelTiepointTag"].value
            return cls(path, page.shape[0], page.shape[1], page.tilewidth,
                       tuple(page.dataoffsets), lon0, lat0, deg_x, deg_y)

    def read_into(self, out: np.ndarray, row: int, col: int) -> None:
        """Copy the part of this piece that overlaps window `out` (top-left at region row/col)."""
        h, w = out.shape[:2]
        r0, c0 = row - self.row0, col - self.col0  # window in piece coordinates
        r1, c1 = max(r0, 0), max(c0, 0)
        r2, c2 = min(r0 + h, self.height), min(c0 + w, self.width)
        if r1 >= r2 or c1 >= c2:
            return
        t = self.tile
        tiles_across = math.ceil(self.width / t)
        tile_bytes = t * t * 3
        with open(self.path, "rb") as fh:
            for tr in range(r1 // t, (r2 - 1) // t + 1):
                for tc in range(c1 // t, (c2 - 1) // t + 1):
                    fh.seek(self.offsets[tr * tiles_across + tc])
                    tile = np.frombuffer(fh.read(tile_bytes), np.uint8).reshape(t, t, 3)
                    # overlap of this tile with the requested window, in piece coordinates
                    y1, y2 = max(r1, tr * t), min(r2, (tr + 1) * t)
                    x1, x2 = max(c1, tc * t), min(c2, (tc + 1) * t)
                    out[y1 - r0:y2 - r0, x1 - c0:x2 - c0] = tile[y1 - tr * t:y2 - tr * t, x1 - tc * t:x2 - tc * t]


class SatelliteMap:
    """A region's satellite map as one virtual RGB image with lat/lon <-> pixel conversion."""

    def __init__(self, paths: list[os.PathLike]):
        pieces = [_Piece.open(Path(p)) for p in paths]
        ref = pieces[0]
        self.deg_x, self.deg_y = ref.deg_x, ref.deg_y
        self.lon0 = min(p.lon0 for p in pieces)
        self.lat0 = max(p.lat0 for p in pieces)
        for p in pieces:
            if not (math.isclose(p.deg_x, ref.deg_x, rel_tol=1e-6) and math.isclose(p.deg_y, ref.deg_y, rel_tol=1e-6)):
                raise ValueError("map pieces have different resolutions")
            p.col0 = round((p.lon0 - self.lon0) / self.deg_x)
            p.row0 = round((self.lat0 - p.lat0) / self.deg_y)
        self.pieces = pieces
        self.height = max(p.row0 + p.height for p in pieces)
        self.width = max(p.col0 + p.width for p in pieces)
        lat_c = self.lat0 - self.height * self.deg_y / 2
        self.m_per_px_y = self.deg_y * M_PER_DEG_LAT
        self.m_per_px_x = self.deg_x * M_PER_DEG_LON_EQUATOR * math.cos(math.radians(lat_c))

    @property
    def m_per_px(self) -> float:
        """Mean ground sampling distance in metres per pixel."""
        return (self.m_per_px_x + self.m_per_px_y) / 2

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(lat_top, lon_left, lat_bottom, lon_right) of the outer pixel edges."""
        return (self.lat0, self.lon0, self.lat0 - self.height * self.deg_y, self.lon0 + self.width * self.deg_x)

    def latlon_to_px(self, lat, lon):
        """(row, col) as floats; pixel (0, 0) spans [0, 1) so its centre is (0.5, 0.5)."""
        return (self.lat0 - np.asarray(lat)) / self.deg_y, (np.asarray(lon) - self.lon0) / self.deg_x

    def px_to_latlon(self, row, col):
        return self.lat0 - np.asarray(row) * self.deg_y, self.lon0 + np.asarray(col) * self.deg_x

    def read(self, row: int, col: int, height: int, width: int) -> np.ndarray:
        """Read a window; parts outside the map (or in gaps between pieces) are black."""
        out = np.zeros((height, width, 3), np.uint8)
        for p in self.pieces:
            p.read_into(out, row, col)
        return out

    def overview(self, factor: int, out: np.ndarray | None = None) -> np.ndarray:
        """Whole map shrunk by an integer `factor` with area averaging, read in horizontal bands.

        `out` may be a preallocated (e.g. memory-mapped) array of shape (height // factor, width // factor, 3).
        Trailing rows/columns that do not fill a whole factor x factor block are dropped.
        """
        oh, ow = self.height // factor, self.width // factor
        if out is None:
            out = np.zeros((oh, ow, 3), np.uint8)
        band = factor * max(1, 1024 // factor)  # rows per band, a multiple of factor
        for row in range(0, oh * factor, band):
            h = min(band, oh * factor - row)
            strip = self.read(row, 0, h, ow * factor)
            out[row // factor:(row + h) // factor] = cv2.resize(strip, (ow, h // factor), interpolation=cv2.INTER_AREA)
        return out
