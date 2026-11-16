import numpy as np

from scripts import measure_bluered_shift as mbs  # noqa: E402


def test_blue_red_is_blue_mean_minus_red_mean():
    rgb = np.zeros((3, 4, 4), dtype=np.float32)
    rgb[2] = 0.5  # blue
    rgb[0] = 0.2  # red
    assert abs(mbs.blue_red(rgb) - 0.3) < 1e-6


def test_blue_red_zero_when_channels_equal():
    rgb = np.full((3, 4, 4), 0.3, dtype=np.float32)
    assert abs(mbs.blue_red(rgb)) < 1e-6


def test_summarize_empty():
    assert mbs.summarize([]) == {"n": 0, "mean": None, "median": None, "share_above_0.04": None}


def test_summarize_basic_stats():
    out = mbs.summarize([0.01, 0.05, 0.09])
    assert out["n"] == 3
    assert abs(out["mean"] - 0.05) < 1e-9
    assert abs(out["median"] - 0.05) < 1e-9
    assert abs(out["share_above_0.04"] - 2 / 3) < 1e-9
