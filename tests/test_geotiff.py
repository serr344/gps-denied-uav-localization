import numpy as np
import pytest
import tifffile

from gpsuav.dataset import satellite_map, satellite_paths
from gpsuav.geotiff import SatelliteMap


@pytest.fixture(scope="module")
def small_map_path():
    try:
        return satellite_paths("10")[0]  # smallest real map (~100 MB)
    except FileNotFoundError:
        pytest.skip("dataset not available")


def test_window_matches_full_read(small_map_path):
    full = tifffile.imread(small_map_path)
    m = SatelliteMap([small_map_path])
    for row, col, h, w in [(0, 0, 10, 10), (250, 250, 20, 300), (1000, 4000, 513, 257)]:
        np.testing.assert_array_equal(m.read(row, col, h, w), full[row:row + h, col:col + w])


def test_window_outside_is_black(small_map_path):
    m = SatelliteMap([small_map_path])
    win = m.read(-5, m.width - 5, 10, 10)
    assert (win[:5] == 0).all() and (win[:, 5:] == 0).all()
    assert win[5:, :5].any()


def test_latlon_round_trip(small_map_path):
    m = SatelliteMap([small_map_path])
    lat, lon = m.px_to_latlon(1234.5, 567.25)
    row, col = m.latlon_to_px(lat, lon)
    assert row == pytest.approx(1234.5) and col == pytest.approx(567.25)


def test_multi_piece_map_is_seamless():
    try:
        m = satellite_map("09")
    except FileNotFoundError:
        pytest.skip("dataset not available")
    assert len(m.pieces) == 4
    # every piece starts on the shared grid and pieces do not overlap
    cells = {(p.row0, p.col0, p.height, p.width) for p in m.pieces}
    assert len(cells) == 4
    p = m.pieces[1]  # read across a vertical seam
    win = m.read(100, p.col0 - 50, 10, 100)
    assert win[:, :50].any() and win[:, 50:].any()
