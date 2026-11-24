"""CPU-only checks of the res pilot's shape logic (no weights, no data)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from roadseg.data import Tile
from roadseg.encoders import dinov2
from roadseg.encoders.dinov2 import H0Head, h0_logits
from scripts import res_pilot as rp


class FakeViT:
    """Stand-in for a timm ViT: one prefix token, then one token per 14 px patch, channel = patch row."""
    num_prefix_tokens = 1

    def __init__(self, c=8):
        self.c = c

    def forward_features(self, x):
        g = x.shape[-1] // 14
        rows = torch.arange(g, dtype=torch.float32).repeat_interleave(g)        # token order: row-major
        tok = rows.view(1, -1, 1).expand(x.shape[0], -1, self.c)
        return torch.cat([torch.full((x.shape[0], 1, self.c), -1.0), tok], dim=1)


def test_pool_halves_grid_by_2x2_area_mean():
    f = torch.randn(2, 5, 128, 128)
    p = rp.pool_to_grid(f, 64)
    assert p.shape == (2, 5, 64, 64)
    assert torch.allclose(p[1, 3, 10, 20], f[1, 3, 20:22, 40:42].mean())
    assert torch.allclose(p.mean(), f.mean(), atol=1e-6)


def test_pool_is_identity_at_target_grid():
    f = torch.randn(1, 3, 64, 64)
    assert rp.pool_to_grid(f, 64) is f


@pytest.mark.parametrize("shape", [(1, 3, 100, 100), (1, 3, 128, 64)])
def test_pool_rejects_non_divisible_or_non_square(shape):
    with pytest.raises(ValueError):
        rp.pool_to_grid(torch.zeros(shape), 64)


def test_grids_of_both_arms_match_the_adapter_contract():
    assert rp.grid_of(896) == 64 == rp.OUT_GRID
    assert rp.grid_of(1792) == 128
    with pytest.raises(ValueError):
        rp.grid_of(1800)


def test_encode_at_upsampled_size_then_pool_keeps_spatial_order():
    """dinov2.encode at img 112 (g=8) on a 64 px input, pooled to 4: row r of the pooled grid is the mean
    of token rows 2r, 2r+1, i.e. spatial layout survives encode's reshape and the pooling."""
    f = dinov2.encode(FakeViT(), torch.rand(2, 3, 64, 64), 112)
    assert f.shape == (2, 8, 8, 8)
    p = rp.pool_to_grid(f, 4)
    assert p.shape == (2, 8, 4, 4)
    expect = torch.tensor([0.5, 2.5, 4.5, 6.5]).view(4, 1).expand(4, 4)
    assert torch.equal(p[0, 0], expect)


def test_h0_head_runs_on_both_grids_and_returns_label_size():
    head = H0Head(8).eval()
    for g in (4, 8):
        y = h0_logits(head, torch.randn(1, 8, g, g), (32, 32))
        assert y.shape == (1, 1, 32, 32)


def test_resize_pos_embed_resamples_grid_and_keeps_prefix():
    pe = torch.randn(1, 1 + 4 * 4, 6)
    sd = {"pos_embed": pe, "cls_token": torch.zeros(1, 1, 6)}
    out = rp.resize_pos_embed(sd, 8 * 14)
    assert out["pos_embed"].shape == (1, 1 + 8 * 8, 6)
    assert torch.equal(out["pos_embed"][:, :1], pe[:, :1])
    assert out["cls_token"] is sd["cls_token"]
    assert rp.resize_pos_embed(sd, 4 * 14) is sd


def test_resize_pos_embed_rejects_non_square():
    with pytest.raises(ValueError):
        rp.resize_pos_embed({"pos_embed": torch.zeros(1, 1 + 15, 4)}, 56)


def _tiles(split, n):
    return [Tile(split, "urban" if i % 2 else "rural", f"{i}.png", Path(f"/x/{i}.png"), Path(f"/y/{i}.png"),
                 "", "") for i in range(n)]


def test_subset_is_seeded_and_order_independent():
    tiles = _tiles("train", 50)
    a = rp.select_subset(tiles, 10, 1)
    assert a == rp.select_subset(list(reversed(tiles)), 10, 1)
    assert a != rp.select_subset(tiles, 10, 2)
    assert len(set(a)) == 10
    with pytest.raises(ValueError):
        rp.select_subset(tiles, 51, 1)


def _counts(rng, n):
    c = rng.integers(1, 50, size=(n, len(rp.COUNT_FIELDS)))
    c[:, 0] = 10_000          # valid pixels
    return c


def test_paired_bootstrap_zero_for_identical_arms_and_brackets_a_shift():
    rng = np.random.default_rng(0)
    q = rng.random(40)
    c = _counts(rng, 40)
    same = rp.paired_bootstrap(q, q, c, c, n_boot=200, seed=3)
    assert same["mean_tile_quality_diff"] == 0 and same["mean_tile_quality_diff_ci95"] == [0.0, 0.0]
    assert same["pooled_quality_diff_ci95"] == [0.0, 0.0] and same["sign"]["tie"] == 40
    shifted = rp.paired_bootstrap(q, q + 0.1 + 0.01 * rng.standard_normal(40), c, c, n_boot=200, seed=3)
    lo, hi = shifted["mean_tile_quality_diff_ci95"]
    assert 0.05 < lo < shifted["mean_tile_quality_diff"] < hi < 0.15
    assert shifted["sign"]["alt_better"] == 40
    alt = q + 0.1 + 0.01 * np.random.default_rng(1).standard_normal(40)
    assert rp.paired_bootstrap(q, alt, c, c, n_boot=200, seed=3) == rp.paired_bootstrap(q, alt, c, c,
                                                                                         n_boot=200, seed=3)
