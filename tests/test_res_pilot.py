"""CPU-only checks of the res pilot's shape logic (no weights, no data)."""
from pathlib import Path

import numpy as np
import pytest
import torch

from roadseg.data import Tile
from roadseg.encoders import dinov2, side_v3l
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


# --- W9b: --encoder dinov3l (DINOv3-L/16, 1024 vs 2048) ---------------------------------------------------

def test_dinov2_arm_table_and_plan_are_the_w9_ones():
    spec = rp.ENCODERS["dinov2"]
    assert spec.arms == {"896": (896, True), "1792_pooled": (1792, True)} and spec.arms is rp.ARMS
    assert (spec.patch, spec.ref, spec.alt, spec.unpooled) == (14, "896", "1792_pooled", "1792_unpooled")
    assert rp.arm_plan(spec, False) == [("896", 896, True, False), ("1792_pooled", 1792, True, False)]
    assert rp.arm_plan(spec, True) == [("896", 896, True, False), ("1792_pooled", 1792, True, True)]


def test_dinov3l_arm_table_grids_and_plan():
    spec = rp.ENCODERS["dinov3l"]
    assert (spec.vit_name, spec.patch, spec.channels) == ("vit_large_patch16_dinov3.lvd1689m", 16, 1024)
    assert spec.weights == side_v3l.ENCODER_FILE
    assert spec.arms == {"1024": (1024, True), "2048_pooled": (2048, True)}
    assert (spec.ref, spec.alt, spec.unpooled) == ("1024", "2048_pooled", "2048_unpooled")
    assert rp.grid_of(1024, spec.patch) == 64 == rp.OUT_GRID == side_v3l.GRID
    assert rp.grid_of(2048, spec.patch) == 128
    with pytest.raises(ValueError):
        rp.grid_of(2040, spec.patch)
    assert rp.arm_plan(spec, False) == [("1024", 1024, True, False), ("2048_pooled", 2048, True, False)]
    assert rp.arm_plan(spec, True) == [("1024", 1024, True, False), ("2048_pooled", 2048, True, True)]


def test_feature_host_gb_matches_the_33_6_mb_raw_grid():
    spec = rp.ENCODERS["dinov3l"]
    pooled = rp.feature_host_gb(spec, 1, False)
    assert pooled == pytest.approx((1024 * 64 * 64 * 2 + 1024 * 1024) / 1e9)
    assert rp.feature_host_gb(spec, 1, True) - pooled == pytest.approx(1024 * 128 * 128 * 2 / 1e9)   # 33.6 MB
    assert rp.feature_host_gb(spec, 900, True) == pytest.approx(38.7, abs=0.1)


def test_dinov3l_build_uses_side_v3l_weights_at_the_arm_size(monkeypatch):
    calls = []
    monkeypatch.setattr(rp.common, "build", lambda *a: calls.append(a) or "vit")
    assert rp.build_encoder(2048, "cpu", rp.ENCODERS["dinov3l"]) == "vit"
    assert calls == [(side_v3l.VIT_NAME, 2048, side_v3l.ENCODER_FILE, "cpu")]


class FakeViT16(FakeViT):
    """FakeViT with 16 px patches and 5 prefix tokens (DINOv3: cls + 4 registers)."""
    num_prefix_tokens = 5

    def forward_features(self, x):
        g = x.shape[-1] // 16
        rows = torch.arange(g, dtype=torch.float32).repeat_interleave(g)
        tok = rows.view(1, -1, 1).expand(x.shape[0], -1, self.c)
        return torch.cat([torch.full((x.shape[0], 5, self.c), -1.0), tok], dim=1)


def test_dinov3l_encode_uses_patch_16_then_pool_keeps_spatial_order():
    f = rp.encode(FakeViT16(), torch.rand(2, 3, 64, 64), 128, rp.ENCODERS["dinov3l"])
    assert f.shape == (2, 8, 8, 8)
    p = rp.pool_to_grid(f, 4)
    assert torch.equal(p[0, 0], torch.tensor([0.5, 2.5, 4.5, 6.5]).view(4, 1).expand(4, 4))


def test_dinov3_rope_needs_no_pos_embed_resampling():
    """The timm DINOv3 architecture (shrunk, random init) built at two img_size values has the same state-dict
    keys, no absolute pos_embed, and gives identical features on the larger input: building at the arm's
    img_size with a strict load of the 1024-px weights is the same model, RoPE adapts to the grid."""
    import timm

    kw = dict(pretrained=False, depth=2, embed_dim=64, num_heads=4)
    small = timm.create_model(side_v3l.VIT_NAME, img_size=64, **kw).eval()
    big = timm.create_model(side_v3l.VIT_NAME, img_size=128, **kw).eval()
    assert small.pos_embed is None and small.rope is not None and small.dynamic_img_size
    assert small.state_dict().keys() == big.state_dict().keys()
    big.load_state_dict(small.state_dict(), strict=True)
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        assert torch.equal(small.forward_features(x), big.forward_features(x))
        f = rp.encode(big, x, 128, rp.ENCODERS["dinov3l"])
    assert f.shape == (1, 64, 8, 8)
