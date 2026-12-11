"""Small, fast-to-read copies of the data used for training and evaluation.

  * satellite: each map shrunk 4x with area averaging (~1.1 m/px), stored as an uncompressed .npy
    so it can be memory-mapped and windowed without decoding (~1 GB for all regions).
  * drone: each frame resized to 640 px wide JPEG (~0.7 m/px at typical footprints, ~0.4 GB).

The models see ~2 m/px inputs, so nothing useful is lost. Re-running skips existing files.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gpsuav.dataset import REGIONS, load_frames, satellite_map  # noqa: E402
from gpsuav.pairs import SAT_FACTOR, drone_cache_path, sat_cache_path  # noqa: E402

DRONE_WIDTH = 640
REGIONS_USED = [r for r in REGIONS if r != "07"]


def build_sat(region: str) -> None:
    path = sat_cache_path(region)
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    m = satellite_map(region)
    tmp = path.with_suffix(".tmp.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                    shape=(m.height // SAT_FACTOR, m.width // SAT_FACTOR, 3))
    m.overview(SAT_FACTOR, out=arr)
    arr.flush()
    del arr
    tmp.replace(path)


def build_drone_frame(path_in: Path, path_out: Path) -> None:
    if path_out.exists():
        return
    img = cv2.imread(str(path_in), cv2.IMREAD_REDUCED_COLOR_4)
    img = cv2.resize(img, (DRONE_WIDTH, round(img.shape[0] * DRONE_WIDTH / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path_out), img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    for region in REGIONS_USED:
        build_sat(region)
        df = load_frames(region)
        out_dir = drone_cache_path(region, "x").parent
        out_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(build_drone_frame, df.path, [out_dir / f for f in df.filename]))
        print(f"region {region} cached", flush=True)


if __name__ == "__main__":
    main()
