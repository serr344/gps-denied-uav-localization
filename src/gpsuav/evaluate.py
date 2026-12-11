"""Honest retrieval evaluation: only information a drone has in the field is used.

  * Database: north-up satellite disks on a regular grid over the WHOLE region map, embedded once
    (in the real system this is done on a PC before the flight).
  * Disk size: from the altimeter. Simulated as the region's typical disk size times (1 + scale_error),
    one systematic error per region, because a barometer is biased rather than noisy.
  * Query heading: raw compass (Phi1), not the image-corrected heading used for training labels.
  * Prediction: centre of the most similar database disk. Error = distance to the GPS label.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .dataset import satellite_map
from .pairs import SAT_FACTOR, drone_cache_path, drone_disk, sat_array, sat_disk


@dataclass
class EvalConfig:
    px: int = 224
    stride_frac: float = 0.25  # grid step as a share of the disk diameter...
    max_stride_m: float = 75.0  # ...but never coarser than this
    scale_error: float = 0.0  # relative altimeter bias, e.g. +0.15 = disks 15% too large
    heading: str = "Phi1"  # column used to rotate the query: "Phi1" (compass) or "heading" (corrected)
    success_m: float = 100.0  # a retrieval counts as correct within this distance
    top_k: int = 5
    batch: int = 64
    workers: int = 4


class _SatGrid(Dataset):
    def __init__(self, region: str, centres: np.ndarray, diameter_m: float, px: int):
        self.region, self.centres, self.diameter, self.px = region, centres, diameter_m, px

    def __len__(self):
        return len(self.centres)

    def __getitem__(self, i):
        lat, lon = self.centres[i]
        return torch.from_numpy(sat_disk(self.region, lat, lon, self.diameter, self.px)).permute(2, 0, 1)


class _Queries(Dataset):
    def __init__(self, frames: pd.DataFrame, heading_col: str, px: int):
        self.frames, self.col, self.px = frames.reset_index(drop=True), heading_col, px

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        f = self.frames.iloc[i]
        img = cv2.cvtColor(cv2.imread(str(drone_cache_path(f.region, f.filename))), cv2.COLOR_BGR2RGB)
        return torch.from_numpy(drone_disk(img, f[self.col], self.px)).permute(2, 0, 1)


@torch.no_grad()
def embed(model: torch.nn.Module, ds: Dataset, cfg: EvalConfig, device: str) -> torch.Tensor:
    loader = DataLoader(ds, batch_size=cfg.batch, num_workers=cfg.workers)
    out = []
    for x in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out)


def grid_centres(region: str, stride_m: float) -> np.ndarray:
    """(lat, lon) of a regular grid covering the region map."""
    m = satellite_map(region)
    h, w = sat_array(region).shape[:2]
    rows = np.arange(0, h * SAT_FACTOR, stride_m / m.m_per_px_y)
    cols = np.arange(0, w * SAT_FACTOR, stride_m / m.m_per_px_x)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    lat, lon = m.px_to_latlon(rr.ravel(), cc.ravel())
    return np.stack([lat, lon], 1)


def distance_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))


def evaluate_region(model, frames: pd.DataFrame, cfg: EvalConfig, device: str) -> pd.DataFrame:
    """Per-frame results for one region: top-1 position, error, rank of the first correct disk."""
    region = frames.region.iloc[0]
    diameter = float(frames.disk_m.median()) * (1 + cfg.scale_error)
    stride = min(cfg.stride_frac * diameter, cfg.max_stride_m)
    centres = grid_centres(region, stride)
    db = embed(model, _SatGrid(region, centres, diameter, cfg.px), cfg, device)
    q = embed(model, _Queries(frames, cfg.heading, cfg.px), cfg, device)

    sim = q @ db.T
    top = sim.topk(cfg.top_k, dim=1)
    idx = top.indices.numpy()
    err = distance_m(frames.lat.to_numpy()[:, None], frames.lon.to_numpy()[:, None],
                     centres[idx, 0], centres[idx, 1])  # (queries, k)
    hit = err <= cfg.success_m
    first_hit = np.where(hit.any(1), hit.argmax(1) + 1, 0)  # 1-based rank, 0 = not in top-k
    out = frames[["region", "filename", "lat", "lon", "texture"]].reset_index(drop=True).copy()
    out["pred_lat"], out["pred_lon"] = centres[idx[:, 0], 0], centres[idx[:, 0], 1]
    out["error_m"] = err[:, 0]
    out["hit_rank"] = first_hit
    out["score"] = top.values[:, 0].numpy()
    out["margin"] = (top.values[:, 0] - top.values[:, 1]).numpy()  # input for a later confidence score
    out["db_size"] = len(centres)
    out["stride_m"] = stride
    return out


def summarize(results: pd.DataFrame, cfg: EvalConfig) -> pd.DataFrame:
    """One row per region plus "all" (all frames pooled)."""
    def stats(r: pd.DataFrame) -> dict:
        return {
            "frames": len(r),
            "db_disks": int(r.groupby("region").db_size.first().sum()),
            "R@1": 100 * (r.hit_rank == 1).mean(),
            f"R@{cfg.top_k}": 100 * (r.hit_rank > 0).mean(),
            "median_err_m": r.error_m.median(),
            "<50m_%": 100 * (r.error_m < 50).mean(),
        }

    rows = {region: stats(r) for region, r in results.groupby("region")}
    rows["all"] = stats(results)
    return pd.DataFrame.from_dict(rows, orient="index").round(1)


def evaluate(model, frames: pd.DataFrame, cfg: EvalConfig, device: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    results = pd.concat([evaluate_region(model, df, cfg, device) for _, df in frames.groupby("region")],
                        ignore_index=True)
    return results, summarize(results, cfg)
