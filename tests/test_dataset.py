import pandas as pd
import pytest

from gpsuav.dataset import LABEL_SHIFTS, apply_label_shifts, data_root, load_frames


def test_label_shift_repairs_rows_from_later_frames(monkeypatch):
    monkeypatch.setitem(LABEL_SHIFTS, "zz", [(3, 4, 2)])
    df = pd.DataFrame({
        "num": [1, 2, 3, 4, 5, 6],
        "date": pd.to_datetime([f"2020-01-01T00:00:0{i}" for i in range(6)]),
        "lat": [10.0, 11, 12, 13, 14, 15], "lon": [20.0, 21, 22, 23, 24, 25], "height": [1.0] * 6,
        "Omega": [0.0] * 6, "Kappa": [0.0] * 6, "Phi1": [0.0, 1, 2, 3, 4, 5], "Phi2": [0.0] * 6,
    })
    out = apply_label_shifts("zz", df)
    assert out.lat.tolist() == [10, 11, 14, 15, 14, 15]
    assert out.Phi1.tolist() == [0, 1, 4, 5, 4, 5]
    assert out.label_fixed.tolist() == [False, False, True, True, False, False]
    assert out.date.dtype == df.date.dtype
    assert df.lat.tolist() == [10, 11, 12, 13, 14, 15]  # input untouched


def test_label_shift_must_stay_inside_csv(monkeypatch):
    monkeypatch.setitem(LABEL_SHIFTS, "zz", [(1, 2, 5)])
    df = pd.DataFrame({"num": [1, 2, 3], "date": pd.to_datetime(["2020-01-01"] * 3),
                       **{c: [0.0] * 3 for c in ("lat", "lon", "height", "Omega", "Kappa", "Phi1", "Phi2")}})
    with pytest.raises(ValueError):
        apply_label_shifts("zz", df)


def test_region06_segment_is_shifted():
    if not (data_root() / "06" / "06.csv").exists():
        pytest.skip("dataset not available")
    raw = pd.read_csv(data_root() / "06" / "06.csv").set_index("num")
    df = load_frames("06").set_index("num")
    assert df.loc[99, "lat"] == raw.loc[105, "lat"] and df.loc[184, "lon"] == raw.loc[190, "lon"]
    assert df.loc[98, "lat"] == raw.loc[98, "lat"] and df.loc[185, "lat"] == raw.loc[185, "lat"]
    assert df.label_fixed.sum() == 86
