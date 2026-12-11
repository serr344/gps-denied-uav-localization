"""Visual check of training pairs: drone disk next to satellite disk, a few frames per region.

Output: outputs/explore/disk_pairs.jpg  (one row per region, 4 pairs per row)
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


def main() -> None:
    frames = pd.read_csv(ROOT / "labels" / "frames.csv", dtype={"region": str})
    rng = np.random.default_rng(0)
    rows = []
    for region, df in frames.groupby("region"):
        cells = []
        for _, f in df.sample(4, random_state=1).iterrows():
            drone, sat = make_pair(f, PX, rng=rng)
            pair = np.hstack([drone, np.full((PX, 4, 3), 255, np.uint8), sat])
            cv2.putText(pair, f"{region} {f.split} d={f.disk_m:.0f}m", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 255, 0), 1, cv2.LINE_AA)
            cells += [pair, np.zeros((PX, 16, 3), np.uint8)]
        rows.append(np.hstack(cells))
    cv2.imwrite(str(ROOT / "explore" / "disk_pairs.jpg"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
