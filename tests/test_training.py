"""Training/evaluation plumbing, checked with a tiny stand-in for DINOv2 (no download needed)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from gpsuav.evaluate import EvalConfig, evaluate, evaluate_region, grid_centres
from gpsuav.model import FEAT_DIM, ContrastiveLoss, GeoEncoder
from gpsuav.training import PairDataset, SpacedBatchSampler, metric_xy

FRAMES = Path(__file__).resolve().parents[1] / "outputs" / "labels" / "frames.csv"


class FakeViT(nn.Module):
    """Same interface as the DINOv2 hub model: .blocks, .norm, forward_features -> token dict."""

    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, FEAT_DIM, 14, 14)
        self.blocks = nn.ModuleList([nn.Linear(FEAT_DIM, FEAT_DIM) for _ in range(3)])
        self.norm = nn.LayerNorm(FEAT_DIM)

    def forward_features(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        for b in self.blocks:
            t = t + b(t)
        t = self.norm(t)
        return {"x_norm_clstoken": t.mean(1), "x_norm_patchtokens": t}


@pytest.fixture(scope="module")
def frames():
    if not FRAMES.exists():
        pytest.skip("labels not built")
    df = pd.read_csv(FRAMES, dtype={"region": str})
    if "texture" not in df:
        df["texture"] = 1.0
    return df


def test_encoder_freezes_all_but_last_blocks():
    enc = GeoEncoder(FakeViT(), out_dim=32, trainable_blocks=1)
    trainable = {n for n, p in enc.named_parameters() if p.requires_grad}
    assert any(n.startswith("backbone.blocks.2") for n in trainable)
    assert not any(n.startswith(("backbone.blocks.0", "backbone.blocks.1", "backbone.patch")) for n in trainable)
    out = enc(torch.randint(0, 255, (2, 3, 28, 28), dtype=torch.uint8))
    assert out.shape == (2, 32) and torch.allclose(out.norm(dim=1), torch.ones(2))


def test_loss_prefers_matching_pairs():
    loss = ContrastiveLoss()
    a = torch.nn.functional.normalize(torch.randn(8, 16), dim=1)
    assert loss(a, a) < loss(a, a.roll(1, 0))


def test_sampler_keeps_batches_spaced(frames):
    train = frames[frames.split == "train"].reset_index(drop=True)
    sampler = SpacedBatchSampler(train, batch_size=48)
    batches = list(sampler)
    assert len(batches) >= 0.9 * len(sampler)
    for batch in batches[:20]:
        b = train.loc[batch]
        for _, g in b.groupby("region"):
            xy = metric_xy(g)
            d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
            np.fill_diagonal(d, np.inf)
            assert (d >= g.disk_m.to_numpy()[:, None] * 0.999).all()


def test_dataset_items(frames):
    ds = PairDataset(frames[frames.split == "train"].head(4), px=56, train=True)
    drone, sat, i = ds[0]
    assert drone.shape == sat.shape == (3, 56, 56) and drone.dtype == torch.uint8
    assert drone[:, 0, 0].sum() == 0  # outside the disk stays black after colour jitter


def test_evaluate_region_runs(frames):
    region = frames[frames.region == "10"].head(8)
    cfg = EvalConfig(px=28, workers=0, batch=256)
    enc = GeoEncoder(FakeViT(), out_dim=16, trainable_blocks=0).eval()
    res = evaluate_region(enc, region, cfg, "cpu")
    assert len(res) == 8 and res.error_m.ge(0).all() and res.hit_rank.between(0, cfg.top_k).all()
    centres = grid_centres("10", 75.0)
    assert len(centres) == res.db_size.iloc[0] or res.stride_m.iloc[0] < 75


def test_evaluate_summary(frames):
    val = frames[frames.region.isin(["06", "10"])].groupby("region").head(4)
    cfg = EvalConfig(px=28, workers=0, batch=256)
    enc = GeoEncoder(FakeViT(), out_dim=16, trainable_blocks=0)
    results, summary = evaluate(enc, val, cfg, "cpu")
    assert list(summary.index) == ["06", "10", "all"]
    assert summary.loc["all", "frames"] == 8
    assert summary.loc["all", "db_disks"] == summary.loc[["06", "10"], "db_disks"].sum()
