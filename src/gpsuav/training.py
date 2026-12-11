"""Training data: pair dataset with augmentation, and a batch sampler without near-duplicate frames.

Why the sampler: frames are ~60-130 m apart while a disk is 190-490 m wide, so neighbours show
largely the same ground. If two of them land in one batch, the loss treats a correct match as a
wrong one. The sampler keeps every pair of frames in a batch at least one disk diameter apart.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2

from .geotiff import M_PER_DEG_LAT, M_PER_DEG_LON_EQUATOR
from .pairs import PairAugment, disk_mask, make_pair

# Field errors the model must tolerate; the compass bound follows the measured corrections
# (90th percentile up to 26 deg in region 08).
TRAIN_AUG = PairAugment(heading_noise_deg=20, scale_jitter=0.15, shift_m=25)


def metric_xy(frames: pd.DataFrame) -> np.ndarray:
    """Approximate east/north metres; only distances within one region are ever compared."""
    lat0 = math.radians(frames.lat.mean())
    return np.stack([frames.lon * M_PER_DEG_LON_EQUATOR * math.cos(lat0), frames.lat * M_PER_DEG_LAT], 1)


class PairDataset(Dataset):
    """(drone, satellite, index) uint8 tensors of shape (3, px, px)."""

    def __init__(self, frames: pd.DataFrame, px: int = 224, train: bool = True, seed: int = 0):
        self.frames = frames.reset_index(drop=True)
        self.px, self.train, self.seed = px, train, seed
        self.mask = torch.from_numpy(disk_mask(px)).bool()
        self.color = v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int):
        rng = np.random.default_rng([self.seed, self.epoch, i]) if self.train else np.random.default_rng(0)
        f = self.frames.iloc[i]
        drone, sat = make_pair(f, self.px, TRAIN_AUG if self.train else None, rng)
        drone = torch.from_numpy(drone).permute(2, 0, 1).contiguous()
        sat = torch.from_numpy(sat).permute(2, 0, 1).contiguous()
        if self.train:
            # Same rotation/flip for both views: a new "world" layout, the pair still matches.
            k = int(rng.integers(4))
            drone, sat = torch.rot90(drone, k, (1, 2)), torch.rot90(sat, k, (1, 2))
            if rng.random() < 0.5:
                drone, sat = drone.flip(2), sat.flip(2)
            # Independent colour changes: satellite mosaics and drone cameras differ in colour.
            drone = self.color(drone) * self.mask
            sat = self.color(sat) * self.mask
        return drone, sat, i


class SpacedBatchSampler(Sampler[list[int]]):
    """Random batches in which frames of the same region are at least `min_gap * disk_m` apart."""

    def __init__(self, frames: pd.DataFrame, batch_size: int, min_gap: float = 1.0, seed: int = 0):
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0
        frames = frames.reset_index(drop=True)
        self.region = frames.region.to_numpy()
        self.xy = np.zeros((len(frames), 2))
        for _, idx in frames.groupby("region").groups.items():
            self.xy[idx] = metric_xy(frames.loc[idx])
        self.gap = frames.disk_m.to_numpy() * min_gap
        self.n_batches = len(frames) // batch_size

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        pool = list(rng.permutation(len(self.region)))
        for _ in range(self.n_batches):
            batch, rest = [], []
            for pos, i in enumerate(pool):
                if len(batch) == self.batch_size:
                    rest.extend(pool[pos:])
                    break
                b = np.asarray(batch, dtype=int)
                same = self.region[b] == self.region[i]
                near = np.hypot(*(self.xy[b] - self.xy[i]).T) < np.maximum(self.gap[b], self.gap[i])
                (rest if (same & near).any() else batch).append(i)
            if len(batch) < self.batch_size:
                return  # the remaining frames are too crowded to form a clean batch
            yield [int(i) for i in batch]
            pool = rest
