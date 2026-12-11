"""Visual checks of training pairs.

Outputs (outputs/explore/):
  disk_pairs.jpg    one row per region, 4 random pairs per row (drone disk | satellite disk)
  texture_scale.jpg frames ordered by texture score: each row is one percentile band (lowest first),
                    used to pick the texture threshold for training
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpsuav.pairs import make_pair  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "outputs"
PX = 192
TEXTURE_BANDS = [0, 2, 5, 10, 20, 50]  # percentile at which each texture_scale row starts


def pair_cell(f: pd.Series, label: str, rng: np.random.Generator) -> np.ndarray:
    drone, sat = make_pair(f, PX, rng=rng)
    pair = np.hstack([drone, np.full((PX, 4, 3), 255, np.uint8), sat])
    cv2.putText(pair, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1, cv2.LINE_AA)
    return np.hstack([pair, np.zeros((PX, 16, 3), np.uint8)])


def main() -> None:
    frames = pd.read_csv(ROOT / "labels" / "frames.csv", dtype={"region": str})
    rng = np.random.default_rng(0)

    rows = [np.hstack([pair_cell(f, f"{region} {f.split} d={f.disk_m:.0f}m", rng)
                       for _, f in df.sample(4, random_state=1).iterrows()])
            for region, df in frames.groupby("region")]
    cv2.imwrite(str(ROOT / "explore" / "disk_pairs.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))

    train = frames[frames.split == "train"].sort_values("texture").reset_index(drop=True)
    rows = []
    for p in TEXTURE_BANDS:
        start = int(len(train) * p / 100)
        band = train.iloc[start:start + 4]
        rows.append(np.hstack([pair_cell(f, f"p{p} {f.region} tex={f.texture:.1f}", rng) for _, f in band.iterrows()]))
    cv2.imwrite(str(ROOT / "explore" / "texture_scale.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    print("train texture percentiles:", train.texture.quantile([0.02, 0.05, 0.1, 0.2, 0.5]).round(1).to_dict())


if __name__ == "__main__":
    main()
