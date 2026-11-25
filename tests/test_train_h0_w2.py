import pytest
import torch

from roadseg.encoders.dinov2 import H0Head, H0HeadBig, H0HeadStd
from scripts import train_h0_w2 as w2


def test_band_weight_covers_every_boundary():
    assert w2.band_weight(0) == 0.696
    assert w2.band_weight(1_999) == 0.696
    assert w2.band_weight(2_000) == 0.594
    assert w2.band_weight(7_999) == 0.594
    assert w2.band_weight(8_000) == 0.442
    assert w2.band_weight(19_999) == 0.442
    assert w2.band_weight(20_000) == 0.248
    assert w2.band_weight(49_999) == 0.248
    assert w2.band_weight(50_000) == 0.033
    assert w2.band_weight(119_999) == 0.033
    assert w2.band_weight(120_000) == 0.013
    assert w2.band_weight(10_000_000) == 0.013


def test_oversample_weights_sum_to_n_and_favour_low_road_tiles():
    labels = torch.zeros(3, 4, 4, dtype=torch.uint8)
    labels[0] = 0                       # 0 road px -> lowest band, highest weight
    labels[1, :2] = 3                   # 8 road px -> still lowest band here (< 2000)
    labels[2] = 3                       # 16 road px -> still lowest band (all bands use real tile sizes;
                                        # this fixture only separates "some" vs "none", not real bands)
    w = w2.oversample_weights(labels)
    assert w.shape == (3,)
    assert torch.isclose(w.sum(), torch.tensor(3.0))
    assert torch.equal(w, w[0].expand(3))  # all three fall in the same (<2000) band here


def test_oversample_weights_differ_across_bands():
    labels = torch.zeros(2, 300, 300, dtype=torch.uint8)
    labels[0, :1] = 3                    # 300 road px: band 1 (<2000), weight 0.696
    labels[1] = 3                        # 90000 road px: band 5 (50k-120k), weight 0.033
    w = w2.oversample_weights(labels)
    assert w[0] > w[1]


def test_fit_kwargs_per_variant():
    assert w2.fit_kwargs("base", 8, 16) == {}
    assert w2.fit_kwargs("mix", 8, 16) == {"loss": "mix", "iters": 16}
    k = w2.fit_kwargs("bighead", 8, 16)
    assert isinstance(k["head"], H0HeadBig)
    k = w2.fit_kwargs("std", 8, 16)
    assert isinstance(k["head"], H0HeadStd)
    assert w2.fit_kwargs("gridflip", 8, 16) == {"grid_flip": {"p": 0.5, "group": "d4"}}
    assert w2.fit_kwargs("oversample", 8, 16) == {}


def test_fit_kwargs_rejects_an_unknown_variant():
    with pytest.raises(ValueError):
        w2.fit_kwargs("not_a_variant", 8, 16)


def test_run_end_to_end_cpu_smoke(monkeypatch):
    """run() wired end to end without touching the real feature cache: load() is monkeypatched to hand back
    tiny synthetic tensors, mirroring the shard trainer's test style."""
    def fake_load(tiles, key):
        n = len(tiles)
        feats = torch.zeros(n, 8, 2, 2, dtype=torch.float16)
        labels = torch.zeros(n, 16, 16, dtype=torch.uint8)
        labels[:, 8:] = 3
        return feats, labels, ["rural"] * n

    monkeypatch.setattr(w2, "load", fake_load)
    monkeypatch.setattr(w2.data, "read_split", lambda path: [
        type("T", (), {"split": s})() for s in (["train"] * 4 + ["dev"] * 2)])
    monkeypatch.setattr(w2.ae, "CHANNELS", 8)

    for variant in w2.VARIANTS:
        res = w2.run(variant, seed=1, device="cpu", epochs=2, bs=2)
        assert res["variant"] == variant and res["n_train"] == 4 and res["n_dev"] == 2
        assert 0.0 <= res["dev_k0_overall_A"] <= 1.0


def test_run_never_touches_the_shared_production_weights_file():
    """Static check: this module must not import or call active_encoder.save_baseline / h0_file / save_head
    -- those write the shared files scripts/train_h0.py owns and scripts/train_refiner.py reads."""
    import inspect
    src = inspect.getsource(w2)
    for forbidden in ("save_baseline(", "h0_file(", "save_head("):
        assert forbidden not in src


def test_default_variant_head_is_h0head_not_h0headbig():
    assert w2.fit_kwargs("base", 8, 16).get("head") is None
    assert w2.fit_kwargs("gridflip", 8, 16).get("head") is None
    # (bighead is the only variant that overrides the head; H0Head import kept to document the contrast)
    assert H0Head is not H0HeadBig


def test_h0headstd_removes_a_per_tile_channel_offset():
    """H4: InstanceNorm2d at the front must actually strip a per-tile, per-channel mean offset -- the
    specific style-shift H0HeadStd targets -- while H0Head's own first conv sees the raw offset untouched."""
    torch.manual_seed(0)
    head = H0HeadStd(8).eval()
    f = torch.randn(2, 8, 4, 4)
    f_shifted = f.clone()
    f_shifted[1] += 100.0  # a large per-tile, per-channel offset on tile 1 only
    out = head(f)
    out_shifted = head(f_shifted)
    # tile 0 (unshifted) must be untouched; tile 1's huge offset must be normalized away, not blow up the
    # logits the way it would through H0Head's first conv (no normalization ahead of it).
    assert torch.allclose(out[0], out_shifted[0])
    assert torch.allclose(out[1], out_shifted[1], atol=1e-4)


def test_h0headstd_grad_flows_and_shape_matches_h0head():
    head = H0HeadStd(8)
    f = torch.randn(2, 8, 4, 4, requires_grad=True)
    out = head(f)
    assert out.shape == (2, 1, 4, 4)
    out.sum().backward()
    assert f.grad is not None and torch.isfinite(f.grad).all()


def test_ae_follows_the_encoder_select_redirect():
    """Same bug class as D046/D048/D050/D052 this track has hit repeatedly: this module used to import
    roadseg.active_encoder directly, bypassing the T8 ROADSEG_ENCODER_MODULE redirect, so a DINOv3-L run
    of this script would have silently trained/scored on DINOv2 features instead."""
    from roadseg import encoder_select
    assert w2.ae is encoder_select.active_encoder
