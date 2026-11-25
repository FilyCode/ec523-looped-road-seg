"""scripts/weak_points.py: hole filling caps, the signed edge distance and the width bins on toy masks."""
import numpy as np

from scripts import weak_points as wp


def test_fill_small_holes_respects_the_cap_and_ignores_the_outside():
    pred = np.zeros((12, 12), bool)
    pred[1:11, 1:11] = True
    pred[3, 3] = False              # a 1-px hole
    pred[6:8, 6:8] = False          # a 4-px hole
    assert (wp.fill_small_holes(pred, 0) == pred).all()
    one = wp.fill_small_holes(pred, 1)
    assert one[3, 3] and not one[6:8, 6:8].any()
    four = wp.fill_small_holes(pred, 4)
    assert four[3, 3] and four[6:8, 6:8].all()
    assert not four[0].any(), "the background outside the mask is not a hole"


def test_signed_edge_distance_is_zero_on_the_inner_edge_and_positive_outside():
    gt = np.zeros((1, 9), bool)
    gt[0, 3:6] = True               # road at columns 3..5
    d = wp.signed_edge_distance(gt)[0]
    assert d[2] == 1 and d[1] == 2                # outside: distance to road
    assert d[3] == 0 and d[5] == 0                # inner edge
    assert d[4] == -1                             # interior: -(distance to background - 1)


def test_width_bins_cover_every_positive_width_once():
    assert wp.width_bin(8) == "0-8" and wp.width_bin(8.5) == "8-16"
    assert wp.width_bin(32) == "16-32" and wp.width_bin(70) == "32-inf"
