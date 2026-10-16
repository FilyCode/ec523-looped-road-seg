import numpy as np
import torch
from metrics import image_counts, summarize  # staff

from scripts import tokeniser_ceiling as tc  # noqa: E402  (tests/conftest.py puts REPO on sys.path)


def varied_tile(size=128):
    """Labels with roads of several orientations, widths and offsets; 1 = background, 0 = ignore."""
    lab = np.ones((size, size), dtype=np.uint8)
    lab[5:9, :] = 3                                    # thin horizontal road
    lab[:, 40:52] = 3                                  # wide vertical road
    r, c = np.indices(lab.shape)
    lab[np.abs(r - c - 20) < 3] = 3                    # diagonal
    lab[np.abs(r + c - 150) < 2] = 3                   # anti-diagonal
    lab[90:110, 90:110] = 3                            # blob
    lab[120:, :30] = 0                                 # ignore corner
    return lab


def score(lab, r):
    blocks = tc.to_blocks(tc.target_logits(lab))
    mean, comps, _ = tc.fit_pca(blocks)
    rec = tc.from_blocks(tc.project(blocks, mean, comps, r), lab.shape)
    return summarize(image_counts(tc.probability(rec), lab))


def test_full_rank_reconstructs_exactly_and_scores_one():
    lab = varied_tile()
    blocks = tc.to_blocks(tc.target_logits(lab))
    mean, comps, _ = tc.fit_pca(blocks)
    assert np.abs(tc.project(blocks, mean, comps, 256) - blocks).max() < 1e-9
    assert score(lab, 256)["quality"] == 1.0
    noise = np.random.default_rng(1).normal(size=(600, 256))  # full-rank data: every component is needed
    assert np.abs(tc.project(noise, *tc.fit_pca(noise)[:2], 256) - noise).max() < 1e-9


def test_rank_one_scores_clearly_below_full_rank():
    low, full = score(varied_tile(), 1), score(varied_tile(), 256)
    assert low["quality"] < full["quality"] - 0.2, (low["quality"], full["quality"])


def test_blocks_match_pixel_unshuffle_order_and_round_trip():
    x = np.random.default_rng(0).normal(size=(64, 48))
    ref = torch.nn.PixelUnshuffle(16)(torch.from_numpy(x)[None, None]).flatten(2).transpose(1, 2)[0]
    assert np.array_equal(tc.to_blocks(x), ref.numpy())
    assert np.array_equal(tc.from_blocks(tc.to_blocks(x), x.shape), x)
