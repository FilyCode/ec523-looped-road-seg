import numpy as np
import pytest
from PIL import Image

from scripts import pinholes  # noqa: E402  (tests/conftest.py puts REPO on sys.path)


def road(h=64, w=64):
    m = np.zeros((h, w), bool)
    m[8:56, 8:56] = True
    return m


def punch(m, r, c, size=2):
    m = m.copy()
    m[r:r + size, c:c + size] = False
    return m


def test_no_holes_unchanged_and_zero_stats():
    m = road()
    assert (pinholes.fill_holes(m, 256) == m).all()
    n, hist = pinholes.hole_stats(m)
    assert n == 0 and hist.shape == (16, 16) and hist.sum() == 0


def test_known_holes_counted_with_offsets():
    m = punch(punch(road(), 20, 20), 36, 42, size=1)  # 2x2 at (20,20); 1x1 at (36,42)
    n, hist = pinholes.hole_stats(m)
    assert n == 2
    assert hist.sum() == 5
    assert hist[4, 4] == hist[4, 5] == hist[5, 4] == hist[5, 5] == 1  # 20 mod 16 = 4
    assert hist[36 % 16, 42 % 16] == 1


def test_border_touching_background_is_not_a_hole():
    m = road()
    m[8:10, 20:22] = False  # notch on the road edge is still the outer background
    n, _ = pinholes.hole_stats(m)
    assert n == 0
    assert (pinholes.fill_holes(m, 256) == m).all()


def test_fill_threshold_and_monotone_area():
    m = punch(road(), 20, 20, size=2)       # 4 px
    m = punch(m, 30, 30, size=5)            # 25 px
    f16, f256, f1 = (pinholes.fill_holes(m, t) for t in (16, 256, 1))
    assert f16.sum() == m.sum() + 4
    assert f256.sum() == m.sum() + 4 + 25
    assert (f1 == m).all()                  # nothing is <= 1 px
    for f in (f16, f256):
        assert (f >= m).all()               # filling only adds road
    n, _ = pinholes.hole_stats(m)           # holes counted at <=16 px only
    assert n == 1


def test_hole_stats_only_counts_small_holes_in_hist():
    m = punch(road(), 30, 30, size=5)
    n, hist = pinholes.hole_stats(m)
    assert n == 0 and hist.sum() == 0


def test_tile_result_roundtrip_and_report_match(tmp_path):
    lab = np.ones((64, 64), np.uint8)
    lab[8:56, 8:56] = 3
    lp = tmp_path / "lab.png"
    Image.fromarray(lab).save(lp)
    m = punch(road(), 20, 20)
    mp = tmp_path / "m.png"
    Image.fromarray(m.astype(np.uint8) * 255).save(mp)
    res = pinholes.tile_result(str(mp), str(lp), (16, 256))
    from metrics import image_counts as staff_counts  # staff (scripts import puts cli/ on sys.path)
    want = staff_counts(m.astype(np.float32), lab)
    assert list(res["counts"]["raw"]) == [getattr(want, f) for f in pinholes.FIELDS]
    # filled mask has no hole: skeleton of filled differs from raw (loop around the hole gone)
    assert res["counts"]["fill16"][pinholes.FIELDS.index("predicted_skeleton")] \
        < res["counts"]["raw"][pinholes.FIELDS.index("predicted_skeleton")]
    assert res["n_holes"] == 1
    # a mask with no holes: all variants identical
    res0 = pinholes.tile_result(str(mp), str(lp), (1,))
    assert res0["counts"]["fill1"] == res0["counts"]["raw"]


def test_aggregate_metrics_fields():
    tiles = [{"domain": "urban", "n_holes": 2, "hist": np.eye(16, dtype=np.int64),
              "counts": {"raw": [10, 5, 8, 6, 4, 3, 2, 1, 2], "fill16": [10, 5, 8, 3, 4, 3, 2, 1, 2]}}]
    agg = pinholes.aggregate(tiles, ("fill16",))
    assert agg["n_tiles"] == 1 and agg["holes_le16"] == 2
    assert agg["raw"]["skeleton_precision"] == 0.5
    assert agg["raw"]["pred_over_true_skeleton"] == 1.5
    assert agg["fill16"]["pred_over_true_skeleton"] == 0.75
    assert agg["hole_px_hist16"][0][0] == 1
    with pytest.raises(KeyError):
        pinholes.aggregate(tiles, ("fill256",))
