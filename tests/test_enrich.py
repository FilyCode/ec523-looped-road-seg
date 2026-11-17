"""On-the-fly enrichment (roadseg.enrich, TileSet.enrich, fit with a mocked encoder). CPU, tiny tiles."""
import json
import random

import numpy as np
import pytest
import torch
from PIL import Image
from submission.model import build_refiner
from torch.nn import functional as F

from roadseg import cache, data, enrich, signals, train
from roadseg.aux import targets_from_labels
from roadseg.encoders.dinov2 import H0Head

ZERO = dict.fromkeys(enrich.KEYS, 0.0)
FULL = {"brightness": 0.3, "contrast": 0.3, "saturation": 0.4, "hue": 0.1, "noise": 0.05, "blur": 1.5}
IDENTITY = {"t": 0, "brightness": 1.0, "contrast": 1.0, "saturation": 1.0, "hue": 0.0, "blur": 0.0,
            "noise": 0.0, "noise_seed": 0}


def _asym_labels(h=16, w=24):
    m = torch.ones(h, w, dtype=torch.uint8)
    m[0:6, 0:10] = 3  # road block in the top-left corner: every d4 element moves it somewhere else
    m[10, 20] = 3
    return m


def test_geometric_step_keeps_image_and_labels_aligned():
    lab = _asym_labels()
    rgb = torch.stack([(lab == 3).float(), torch.rand(16, 24), torch.rand(16, 24)])
    seen = set()
    for t in signals.DIHEDRAL:
        out, out_lab = enrich.apply(rgb, lab, {**IDENTITY, "t": t})
        assert torch.equal(out[0] == 1, out_lab == 3), t
        assert torch.equal(out_lab, signals.dihedral(lab, t))
        seen.add(out_lab.numpy().tobytes())
    assert len(seen) == 8  # all eight elements differ on this mask, so none is silently the identity


def test_identity_at_zero_magnitude():
    rgb, lab = torch.rand(3, 16, 24), _asym_labels()
    out, out_lab = enrich.apply(rgb, lab, IDENTITY)
    assert torch.equal(out, rgb) and torch.equal(out_lab, lab)
    for seed in range(20):
        p = enrich.draw(random.Random(seed), ZERO)
        assert {k: p[k] for k in IDENTITY if k not in ("t", "noise_seed")} == \
               {k: IDENTITY[k] for k in IDENTITY if k not in ("t", "noise_seed")}
        got, got_lab = enrich.apply(rgb, lab, p)
        assert torch.equal(got, signals.dihedral(rgb, p["t"]))
        assert torch.equal(got_lab, signals.dihedral(lab, p["t"]))


def test_near_identity_magnitudes_change_the_image_a_little():
    rgb, lab = 0.25 + 0.5 * torch.rand(3, 32, 32), _asym_labels(32, 32)
    small = {"t": 0, "brightness": 1.01, "contrast": 0.99, "saturation": 1.01, "hue": 0.005, "blur": 0.3,
             "noise": 0.005, "noise_seed": 3}
    out, _ = enrich.apply(rgb, lab, small)
    d = (out - rgb).abs().max()
    assert 0 < d < 0.1


@pytest.mark.parametrize("key,value,check", [
    ("brightness", 1.3, lambda a, b: b.mean() > a.mean()),
    ("brightness", 0.7, lambda a, b: b.mean() < a.mean()),
    ("contrast", 0.5, lambda a, b: b.std() < a.std()),
    ("saturation", 0.0, lambda _a, b: torch.allclose(b, b.mean(0, keepdim=True).expand_as(b), atol=1e-6)),
    ("blur", 2.0, lambda a, b: b.std() < a.std()),
    ("noise", 0.1, lambda a, b: 0.05 < (b - a).std() < 0.15),
])
def test_each_photometric_step_acts_in_its_direction(key, value, check):
    torch.manual_seed(0)
    rgb = 0.3 + 0.4 * torch.rand(3, 32, 32)  # away from the clamp bounds
    out, _ = enrich.apply(rgb, _asym_labels(32, 32), {**IDENTITY, key: value})
    assert check(rgb, out)


def test_hue_rotation_keeps_luma_and_moves_chroma():
    torch.manual_seed(0)
    rgb = 0.3 + 0.4 * torch.rand(3, 32, 32)
    out, _ = enrich.apply(rgb, _asym_labels(32, 32), {**IDENTITY, "hue": 0.1})
    luma = torch.tensor(enrich.LUMA).view(3, 1, 1)
    assert torch.allclose((out * luma).sum(0), (rgb * luma).sum(0), atol=1e-3)
    assert (out - rgb).abs().max() > 0.02


def test_draw_is_deterministic_and_within_the_configured_ranges():
    seed = "11:0:5:enrich"
    assert enrich.draw(random.Random(seed), FULL) == enrich.draw(random.Random(seed), FULL)
    ps = [enrich.draw(random.Random(s), FULL) for s in range(2000)]
    for k in ("brightness", "contrast", "saturation"):
        vals = [p[k] for p in ps]
        assert 1 - FULL[k] <= min(vals) < 1 - 0.9 * FULL[k] and 1 + 0.9 * FULL[k] < max(vals) <= 1 + FULL[k]
    hue = [p["hue"] for p in ps]
    assert -FULL["hue"] <= min(hue) < -0.9 * FULL["hue"] and 0.9 * FULL["hue"] < max(hue) <= FULL["hue"]
    for k in ("noise", "blur"):
        vals = [p[k] for p in ps]
        assert 0 <= min(vals) < 0.05 * FULL[k] and 0.95 * FULL[k] < max(vals) <= FULL[k]  # near-identity too
    assert {p["t"] for p in ps} == set(signals.DIHEDRAL)


def test_d4_off_gives_identity_geometry_and_the_same_photometric_draws():
    on_cfg, off_cfg = {**FULL, "d4": True}, {**FULL, "d4": False}
    for seed in range(50):
        on, off = enrich.draw(random.Random(seed), on_cfg), enrich.draw(random.Random(seed), off_cfg)
        assert off["t"] == 0
        assert {k: v for k, v in on.items() if k != "t"} == {k: v for k, v in off.items() if k != "t"}
    assert {enrich.draw(random.Random(s), on_cfg)["t"] for s in range(200)} == set(signals.DIHEDRAL)
    absent = {enrich.draw(random.Random(s), FULL)["t"] for s in range(200)}
    assert absent == set(signals.DIHEDRAL)  # no "d4" key = on


MIRRORS = (0, 1, 2, 6, 7)  # identity, horizontal, vertical, main diagonal, anti-diagonal


def test_d4_mirrors_draws_only_identity_and_the_four_mirror_axes():
    cfg = {**FULL, "d4": "mirrors"}
    seen = {enrich.draw(random.Random(s), cfg)["t"] for s in range(500)}
    assert seen == set(MIRRORS)


def test_d4_mirrors_moves_image_and_labels_by_the_same_mirror():
    lab = _asym_labels()
    rgb = torch.stack([(lab == 3).float(), torch.rand(16, 24), torch.rand(16, 24)])
    outs = set()
    for t in MIRRORS:
        out, out_lab = enrich.apply(rgb, lab, {**IDENTITY, "t": t})
        assert torch.equal(out[0] == 1, out_lab == 3), t
        outs.add(out_lab.numpy().tobytes())
    # corner block (rows 0-5, cols 0-9) lands in a different corner per axis
    h, v = enrich.apply(rgb, lab, {**IDENTITY, "t": 1})[1], enrich.apply(rgb, lab, {**IDENTITY, "t": 2})[1]
    assert (h[0:6, -10:] == 3).all() and (v[-6:, 0:10] == 3).all()
    ad = enrich.apply(rgb, lab, {**IDENTITY, "t": 7})[1]
    assert ad.shape == (24, 16) and (ad[-10:, -6:] == 3).all()
    assert len(outs) == 5


def test_d4_off_leaves_the_geometry_unchanged_through_apply():
    rgb, lab = torch.rand(3, 16, 24), _asym_labels()
    p = enrich.draw(random.Random(3), {**ZERO, "d4": False})
    out_rgb, out_lab = enrich.apply(rgb, lab, p)
    assert torch.equal(out_rgb, rgb) and torch.equal(out_lab, lab)


def test_apply_is_deterministic_under_a_fixed_draw():
    rgb, lab = torch.rand(3, 32, 32), _asym_labels(32, 32)
    p = enrich.draw(random.Random(7), FULL)
    a, b = enrich.apply(rgb, lab, p), enrich.apply(rgb, lab, p)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert a[0].min() >= 0 and a[0].max() <= 1


def _write_tiles(tmp_path, n=4, side=64, stress_value=None):
    """RGB tiles whose red channel is 1 exactly on road pixels (label 3), asymmetric in every d4 element."""
    lab = _asym_labels(side, side).numpy()
    tiles = []
    for i in range(n):
        name = f"{i:03d}.png"
        img = np.zeros((side, side, 3), np.uint8)
        img[..., 0] = np.where(lab == 3, 255, 0)
        img[..., 1] = 40 * i
        ip, mp = tmp_path / "img" / name, tmp_path / "mask" / name
        ip.parent.mkdir(parents=True, exist_ok=True)
        mp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(ip)
        Image.fromarray(lab).save(mp)
        t = data.Tile("train", "urban", name, ip, mp, "img-sha", "mask-sha")
        tiles.append(t)
        if stress_value is not None:
            sp = tmp_path / "stress" / "images" / f"{data.tile_id(t)}.png"
            sp.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((side, side, 3), stress_value, np.uint8)).save(sp)
    return tiles


def _tileset(tmp_path, ranges, **kw):
    ts = train.TileSet(_write_tiles(tmp_path, stress_value=kw.pop("stress_value", None)),
                       cache.CacheKey("toy", "0" * 64, "none"), tmp_path / "no_features", seed=11, **kw)
    ts.enrich = ranges
    return ts


def test_tileset_enrich_yields_aligned_rgb_and_labels_without_a_cache(tmp_path):
    ts = _tileset(tmp_path, ZERO, aux=True)
    elements = set()
    for ep in range(4):
        ts.epoch = ep
        for i in range(len(ts)):
            rgb, lab, fold, tg = ts[i]
            assert rgb.dtype == torch.float32 and rgb.shape == (3, 64, 64)
            assert fold == data.fold_of(ts.tiles[i])
            assert torch.equal(rgb[0] == 1, lab == 3)
            elements.add(lab.numpy().tobytes())
            for k, v in targets_from_labels(lab.numpy()).items():  # aux targets from the moved labels
                assert torch.equal(tg[k], v)
    assert len(elements) > 1  # the d4 draw is live across samples and epochs


def test_tileset_enrich_is_reproducible_and_redrawn_per_epoch(tmp_path):
    ts = _tileset(tmp_path, FULL)
    a = ts[1][0]
    assert torch.equal(a, ts[1][0])
    ts.epoch = 1
    assert not torch.equal(a, ts[1][0])


def test_tileset_enrich_uses_the_stress_png_when_drawn(tmp_path):
    ts = _tileset(tmp_path, ZERO, stress_value=255)
    ts.stress_root, ts.stress_fraction = tmp_path / "stress", 1.0
    rgb, lab, _ = ts[0]
    assert torch.equal(rgb, torch.ones_like(rgb)) and (lab == 3).any()
    ts.stress_fraction = 0.0
    assert not torch.equal(ts[0][0], torch.ones_like(rgb))


@pytest.mark.parametrize("cfg,match", [
    ({"enrich": FULL, "grid_flip": {"p": 0.5, "group": "d4"}}, r"cannot be combined with \['grid_flip'\]"),
    ({"enrich": FULL, "flip_cache": {"p": 0.5}}, r"cannot be combined with \['flip_cache'\]"),
    ({"enrich": FULL, "rot_cache": {"p": 0.5}}, r"cannot be combined with \['rot_cache'\]"),
    ({"enrich": {k: v for k, v in FULL.items() if k != "blur"}}, r"enrich: missing \['blur'\]"),
    ({"enrich": {**FULL, "gamma": 0.1}}, r"enrich: unknown sub-keys \['gamma'\]"),
    ({"enrich": {**FULL, "contrast": 1.0}}, r"enrich contrast .*< 1.0"),
    ({"enrich": {**FULL, "hue": 0.6}}, r"enrich hue .*< 0.5"),
    ({"enrich": {**FULL, "noise": -0.1}}, r"enrich noise"),
    ({"enrich": {**FULL, "blur": True}}, r"enrich blur"),
    ({"enrich": {**FULL, "blur": float("inf")}}, r"enrich blur"),
    ({"enrich": 0.5}, r"enrich must be a dict"),
    ({"enrich": {**FULL, "d4": True}, "grid_flip": {"p": 0.5, "group": "d4"}},
     r"cannot be combined with \['grid_flip'\]"),
    ({"enrich": {**FULL, "d4": False}, "flip_cache": {"p": 0.5}},
     r"cannot be combined with \['flip_cache'\]"),
    ({"enrich": {**FULL, "d4": False}, "rot_cache": {"p": 0.5}},
     r"cannot be combined with \['rot_cache'\]"),
    ({"enrich": {**FULL, "d4": 1}}, r"enrich d4 must be a bool or 'mirrors'"),
    ({"enrich": {**FULL, "d4": None}}, r"enrich d4 must be a bool or 'mirrors'"),
    ({"enrich": {**FULL, "d4": "rot"}}, r"enrich d4 must be a bool or 'mirrors'"),
    ({"enrich": {**FULL, "d4": "mirrors"}, "flip_cache": {"p": 0.5}},
     r"cannot be combined with \['flip_cache'\]"),
    ({"enrich": {**FULL, "d4": "mirrors"}, "rot_cache": {"p": 0.5}},
     r"cannot be combined with \['rot_cache'\]"),
])
def test_check_signals_rejects_bad_enrich_configs(cfg, match):
    with pytest.raises(ValueError, match=match):
        train.check_signals(cfg)


def test_check_signals_accepts_enrich():
    assert "enrich" in train.CONFIG_KEYS
    train.check_signals({"enrich": FULL, "y0_noise": {"p": 0.5}})
    train.check_signals({"enrich": ZERO})
    train.check_signals({"enrich": {**FULL, "d4": True}})


def test_check_signals_accepts_mirror_enrich_with_grid_flip():
    train.check_signals({"enrich": {**FULL, "d4": "mirrors"}, "grid_flip": {"p": 0.5, "group": "d4"}})
    train.check_signals({"enrich": {**FULL, "d4": "mirrors"}})


def test_check_signals_accepts_colour_only_enrich_with_grid_flip():
    train.check_signals({"enrich": {**FULL, "d4": False}, "grid_flip": {"p": 0.5, "group": "d4"}})


CFG = {"seed": 11, "step_weights": [0.5, 0.5], "step_weights_k6": [0.5, 0.5], "p_k6": 0.0,
       "loss_weights": [1.0, 1.0, 0.5], "cldice_iters": 3, "batch_size": 2, "lr": 1e-3, "weight_decay": 0.0,
       "epochs": 1, "warmup_steps": 2, "ema_decay": 0.9, "grad_clip": 1.0, "enrich": FULL}


class _MockEncoder:
    """rgb [B, 3, 64, 64] -> features [B, 8, 4, 4]; records grad mode and outputs."""

    def __init__(self):
        self.calls, self.outputs = [], []

    def __call__(self, rgb):
        self.calls.append((tuple(rgb.shape), torch.is_grad_enabled()))
        f = F.avg_pool2d(rgb, 16).repeat(1, 3, 1, 1)[:, :8].contiguous()
        self.outputs.append(f)
        return f.half()


def test_fit_encodes_each_enriched_batch_and_y0_follows_it(tmp_path, monkeypatch):
    ts = _tileset(tmp_path, None)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    enc, seen = _MockEncoder(), []
    real_oof = train.oof_y0
    monkeypatch.setattr(train, "oof_y0", lambda h, f, fold, hw: seen.append(f) or real_oof(h, f, fold, hw))
    monkeypatch.setattr(train, "loader_workers", lambda: 0)
    (tmp_path / "run").mkdir()
    train.fit(CFG, ts, heads, "cpu", tmp_path / "run", lambda: build_refiner(8), max_steps=3, encode=enc)
    assert ts.enrich == FULL
    assert enc.calls == [((2, 3, 64, 64), False)] * 3
    assert len(seen) == 3
    assert all(torch.equal(s, o.half().float()) for s, o in zip(seen, enc.outputs, strict=True))
    log = json.loads((tmp_path / "run" / "loss_log.json").read_text())
    assert np.isfinite(log[0]["loss"])


def test_fit_runs_colour_only_enrich_with_grid_flip(tmp_path, monkeypatch):
    ts = _tileset(tmp_path, None)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    cfg = {**CFG, "enrich": {**FULL, "d4": False}, "grid_flip": {"p": 1.0, "group": "d4"}}
    train.check_signals(cfg)
    enc, flips = _MockEncoder(), []
    real = signals.dihedral  # only the 4x4 feature grid has width 4; enrich sees 64x64 tiles
    monkeypatch.setattr(signals, "dihedral",
                        lambda x, t: flips.append(t) or real(x, t) if x.shape[-1] == 4 else real(x, t))
    monkeypatch.setattr(train, "loader_workers", lambda: 0)
    (tmp_path / "run").mkdir()
    train.fit(cfg, ts, heads, "cpu", tmp_path / "run", lambda: build_refiner(8), max_steps=2, encode=enc)
    assert ts.enrich["d4"] is False and len(enc.calls) == 2
    assert flips, "grid_flip never ran on the encoded batch"
    log = json.loads((tmp_path / "run" / "loss_log.json").read_text())
    assert np.isfinite(log[0]["loss"])


def test_fit_refuses_an_encoder_without_enrich_and_enrich_without_tileset(tmp_path):
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    ts = _tileset(tmp_path, None)
    with pytest.raises(ValueError, match="config enrich is unset"):
        train.fit({k: v for k, v in CFG.items() if k != "enrich"}, ts, heads, "cpu", tmp_path / "r1",
                  lambda: build_refiner(8), max_steps=1, encode=_MockEncoder())

    class NoEnrich(torch.utils.data.Dataset):
        epoch = 0

        def __len__(self):
            return 2

    with pytest.raises(ValueError, match="needs a dataset with an `enrich` attribute"):
        train.fit(CFG, NoEnrich(), heads, "cpu", tmp_path / "r2", lambda: build_refiner(8), max_steps=1,
                  encode=_MockEncoder())


# --- config copies: n items per tile per epoch, copy 0 the plain tile (owner 2026-11-06) --------------------
COLOUR = {**FULL, "d4": False}


def _copies_set(tmp_path, geometry, colour, ranges=COLOUR, n=2, **kw):
    ts = _tileset(tmp_path, ranges, **kw)
    ts.copies = {"n": n, "geometry": geometry, "colour": colour}
    return ts


def _element(lab, orig):
    """The one signals.DIHEDRAL id t with dihedral(orig, t) == lab (all eight differ on _asym_labels)."""
    (t,) = [t for t in signals.DIHEDRAL if torch.equal(signals.dihedral(orig, t), lab)]
    return t


def test_copies_multiply_the_length_and_item_i_is_tile_i_mod_n(tmp_path):
    ts = _copies_set(tmp_path, "none", False, n=3)
    n = len(ts.tiles)
    assert len(ts) == 3 * n
    for i in range(3 * n):
        rgb, _, _ = ts[i]
        assert torch.equal(rgb[1], torch.full_like(rgb[1], 40 * (i % n) / 255))  # green channel = tile id
    with pytest.raises(IndexError):
        ts[3 * n]


def test_copy_zero_is_the_plain_tile_whatever_the_copies_arm(tmp_path):
    ref = _tileset(tmp_path, {**ZERO, "d4": False}, stress_value=200)  # no copies, no enrichment
    ref.stress_root, ref.stress_fraction = tmp_path / "stress", 0.5
    arms = [_copies_set(tmp_path, g, c) for g, c in
            (("none", False), ("mirror", True), ("rotate", False), ("grid_mirror", True))]
    stressed = set()
    for ep in range(3):
        for ts in (ref, *arms):
            ts.epoch = ep
            ts.stress_root, ts.stress_fraction = tmp_path / "stress", 0.5
        for j in range(len(ref.tiles)):
            want = ref[j]
            stressed.add(bool((want[0] == 200 / 255).all()))
            for ts in arms:
                got = ts[j]
                assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
                if ts.copies["geometry"] == "grid_mirror":
                    assert int(got[-1]) == 0
    assert stressed == {True, False}  # the stress draw is live and copy 0 follows it exactly


@pytest.mark.parametrize("geometry,allowed", [("mirror", {1, 2, 6, 7}), ("rotate", {3, 4, 5}),
                                              ("none", {0})])
def test_copy_one_moves_image_and_labels_by_one_element_of_its_geometry(tmp_path, geometry, allowed):
    ts = _copies_set(tmp_path, geometry, False)
    orig = _asym_labels(64, 64)
    n, seen = len(ts.tiles), set()
    for ep in range(12):
        ts.epoch = ep
        for j in range(n):
            rgb, lab, _ = ts[n + j]
            t = _element(lab, orig)
            seen.add(t)
            assert torch.equal(rgb[0] == 1, lab == 3)  # image moved with the labels
            plain = torch.from_numpy(data.load_tile(ts.tiles[j])[0])
            assert torch.equal(rgb, signals.dihedral(plain, t))  # colour False: geometry only
    assert seen == allowed


def test_copy_colour_changes_pixels_and_keeps_the_geometry_draw(tmp_path):
    plain, coloured = _copies_set(tmp_path, "mirror", False), _copies_set(tmp_path, "mirror", True)
    n = len(plain.tiles)
    for j in range(n):
        a, b = plain[n + j], coloured[n + j]
        assert torch.equal(a[1], b[1])  # same t whether or not colour is on
        assert not torch.equal(a[0], b[0])


def test_grid_mirror_item_keeps_the_pixels_and_returns_t(tmp_path):
    ts = _copies_set(tmp_path, "grid_mirror", False)
    orig, n, seen = _asym_labels(64, 64), len(ts.tiles), set()
    for ep in range(12):
        ts.epoch = ep
        for j in range(n):
            rgb, lab, _, t = ts[n + j]
            plain = torch.from_numpy(data.load_tile(ts.tiles[j])[0])
            assert torch.equal(rgb, plain)  # pixels untouched: fit moves the encoded features
            assert torch.equal(lab, signals.dihedral(orig, t))
            seen.add(t)
    assert seen == {1, 2, 6, 7}


def test_fit_grid_mirror_moves_only_the_flagged_samples_features(tmp_path, monkeypatch):
    ts = _tileset(tmp_path, None)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    cfg = {**CFG, "enrich": COLOUR, "copies": {"n": 2, "geometry": "grid_mirror", "colour": False}}
    enc, seen = _MockEncoder(), []
    real = train.forward_backward
    monkeypatch.setattr(train, "forward_backward",
                        lambda model, f, lab, *a, **k: seen.append((f, lab)) or real(model, f, lab, *a, **k))
    monkeypatch.setattr(train, "loader_workers", lambda: 0)
    (tmp_path / "run").mkdir()
    train.fit(cfg, ts, heads, "cpu", tmp_path / "run", lambda: build_refiner(8), encode=enc)
    assert ts.copies == cfg["copies"] and len(ts) == 8 and len(seen) == 4  # one epoch = 2 x 4 tiles / batch 2
    orig, ts_seen = _asym_labels(64, 64), []
    for (f, lab), out in zip(seen, enc.outputs, strict=True):
        for b in range(f.shape[0]):
            t = _element(lab[b], orig)
            ts_seen.append(t)
            assert torch.equal(f[b], signals.dihedral(out[b].half().float(), t))
    assert ts_seen.count(0) == 4 and set(ts_seen) - {0}  # 4 plain copies; the moved ones were moved


@pytest.mark.parametrize("cfg,match", [
    ({"copies": {"n": 2, "geometry": "none", "colour": False}}, r"copies needs config enrich with d4 False"),
    ({"enrich": FULL, "copies": {"n": 2, "geometry": "none", "colour": False}},
     r"copies needs config enrich with d4 False"),
    ({"enrich": {**FULL, "d4": "mirrors"}, "copies": {"n": 2, "geometry": "none", "colour": False}},
     r"copies needs config enrich with d4 False"),
    ({"enrich": COLOUR, "grid_flip": {"p": 0.5}, "copies": {"n": 2, "geometry": "none", "colour": False}},
     r"copies cannot be combined with \['grid_flip'\]"),
    ({"enrich": COLOUR, "copies": {"n": 1, "geometry": "none", "colour": False}},
     r"copies n must be an int >= 2"),
    ({"enrich": COLOUR, "copies": {"n": 2.0, "geometry": "none", "colour": False}},
     r"copies n must be an int >= 2"),
    ({"enrich": COLOUR, "copies": {"n": 2, "geometry": "flip", "colour": False}},
     r"copies geometry must be one"),
    ({"enrich": COLOUR, "copies": {"n": 2, "geometry": "none", "colour": 1}},
     r"copies colour must be a bool"),
    ({"enrich": COLOUR, "copies": {"n": 2, "geometry": "none"}}, r"copies: missing \['colour'\]"),
])
def test_check_signals_rejects_bad_copies(cfg, match):
    with pytest.raises(ValueError, match=match):
        train.check_signals(cfg)


@pytest.mark.parametrize("cache_key", ["flip_cache", "rot_cache"])
def test_check_signals_rejects_copies_with_a_feature_cache(cache_key):
    with pytest.raises(ValueError, match=rf"copies cannot be combined with \['{cache_key}'\]"):
        train.check_signals({"enrich": COLOUR, cache_key: {"p": 0.5},
                             "copies": {"n": 2, "geometry": "none", "colour": False}})


def test_check_signals_accepts_copies():
    assert "copies" in train.CONFIG_KEYS
    for g in enrich.COPY_GEOMETRY:
        train.check_signals({"enrich": COLOUR, "copies": {"n": 2, "geometry": g, "colour": True}})


# --- config copies as per-copy lists: entry c - 1 is copy c's kind ------------------------------------------

def test_string_copies_draw_the_same_params_as_before_the_list_form_existed():
    # pinned from roadseg/enrich.py at 4264b67 (key "7:0:3:copies", COLOUR ranges, colour True)
    want = {"brightness": 0.9450710655268393, "contrast": 0.867393130431392, "saturation": 1.1418534364813873,
            "hue": -0.07209979356230463, "blur": 0.9092569801665733, "noise": 0.03036566926828297,
            "noise_seed": 2286280109661138989}
    for geometry, t in (("mirror", 1), ("rotate", 3)):
        got = enrich.draw_copy(1, "7:0:3:copies", COLOUR, {"n": 2, "geometry": geometry, "colour": True})
        assert got == {**want, "t": t}


def test_draw_copy_with_a_list_draws_each_copys_own_kind():
    cp = {"n": 4, "geometry": ["grid_mirror", "rotate", "mirror"], "colour": [True, False, True]}
    seen = {1: set(), 2: set(), 3: set()}
    for i in range(60):
        key = f"7:0:{i}:copies"
        for c in (1, 2, 3):
            p = enrich.draw_copy(c, key, COLOUR, cp)
            seen[c].add(p["t"])
            same = enrich.draw_copy(c, key, COLOUR, {"n": 2, "geometry": cp["geometry"][c - 1],
                                                     "colour": cp["colour"][c - 1]})
            assert p == same  # copy c of a list is copy 1 of the string arm with that kind and colour
    assert seen == {1: {1, 2, 6, 7}, 2: {3, 4, 5}, 3: {1, 2, 6, 7}}
    assert enrich.draw_copy(2, "7:0:0:copies", COLOUR, cp)["brightness"] == 1.0  # colour False on copy 2
    assert enrich.draw_copy(1, "7:0:0:copies", COLOUR, cp)["brightness"] != 1.0


def test_tileset_mixed_list_gives_every_item_t_and_zero_for_non_grid_copies(tmp_path):
    ts = _copies_set(tmp_path, ["none", "grid_mirror", "rotate"], False, n=4)
    orig, n, seen = _asym_labels(64, 64), len(ts.tiles), {}
    for ep in range(10):
        ts.epoch = ep
        for i in range(len(ts)):
            item = ts[i]
            assert len(item) == 4, "every item carries t, whatever its copy kind"
            c = i // n
            seen.setdefault(c, set()).add(item[3])
            if c == 2:  # grid copy: pixels untouched, labels moved by t
                assert torch.equal(item[1], signals.dihedral(orig, item[3]))
    assert seen[0] == {0} and seen[1] == {0} and seen[3] == {0}  # plain, "none" and rotate (pixels) copies
    assert seen[2] == {1, 2, 6, 7}


def test_fit_mixed_list_moves_features_only_for_the_grid_copies(tmp_path, monkeypatch):
    ts = _tileset(tmp_path, None)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    copies = {"n": 3, "geometry": ["none", "grid_mirror"], "colour": False}
    cfg = {**CFG, "enrich": COLOUR, "copies": copies}
    enc, seen = _MockEncoder(), []
    real = train.forward_backward
    monkeypatch.setattr(train, "forward_backward",
                        lambda model, f, lab, *a, **k: seen.append((f, lab)) or real(model, f, lab, *a, **k))
    monkeypatch.setattr(train, "loader_workers", lambda: 0)
    (tmp_path / "run").mkdir()
    train.fit(cfg, ts, heads, "cpu", tmp_path / "run", lambda: build_refiner(8), encode=enc)
    assert len(ts) == 12 and len(seen) == 6
    orig, ts_seen = _asym_labels(64, 64), []
    for (f, lab), out in zip(seen, enc.outputs, strict=True):
        for b in range(f.shape[0]):
            t = _element(lab[b], orig)
            ts_seen.append(t)
            assert torch.equal(f[b], signals.dihedral(out[b].half().float(), t))
    assert ts_seen.count(0) == 8 and set(ts_seen) - {0}  # copies 0 and 1 ("none") stay put; copy 2 moved


@pytest.mark.parametrize("copies,match", [
    ({"n": 3, "geometry": ["mirror"], "colour": False}, r"geometry as a list needs n - 1 = 2 entries.*got 1"),
    ({"n": 2, "geometry": ["mirror", "rotate"], "colour": False}, r"geometry as a list needs n - 1 = 1"),
    ({"n": 3, "geometry": ["mirror", "flip"], "colour": False}, r"geometry must be one of.*got 'flip'"),
    ({"n": 3, "geometry": ["mirror", ["rotate"]], "colour": False}, r"must be one of.*got \['rotate'\]"),
    ({"n": 3, "geometry": "mirror", "colour": [True]}, r"colour as a list needs n - 1 = 2 entries.*got 1"),
    ({"n": 3, "geometry": "mirror", "colour": [True, 1]}, r"colour must be a bool.*got 1"),
])
def test_check_signals_rejects_bad_copy_lists(copies, match):
    with pytest.raises(ValueError, match=match):
        train.check_signals({"enrich": COLOUR, "copies": copies})


def test_check_signals_accepts_copy_lists():
    train.check_signals({"enrich": COLOUR, "copies": {"n": 4, "geometry": ["grid_mirror", "rotate", "mirror"],
                                                      "colour": [True, False, True]}})


# --- H2: blue_red_shift (cache-build-time colour variant, not part of the per-epoch enrich chain) ------

def test_blue_red_shift_moves_net_channel_difference_by_delta():
    rgb = torch.full((3, 2, 2), 0.3)
    out = enrich.blue_red_shift(rgb, 0.1)
    assert torch.allclose(out[2] - out[0], torch.full((2, 2), 0.1), atol=1e-6)
    assert torch.allclose(out[1], rgb[1])  # green untouched


def test_blue_red_shift_splits_symmetrically_around_identity():
    rgb = torch.full((3, 2, 2), 0.3)
    out = enrich.blue_red_shift(rgb, 0.1)
    assert torch.allclose(out[2], rgb[2] + 0.05, atol=1e-6)
    assert torch.allclose(out[0], rgb[0] - 0.05, atol=1e-6)


def test_blue_red_shift_clamps_to_unit_range():
    assert enrich.blue_red_shift(torch.zeros(3, 1, 1), 0.5)[0].item() == 0.0
    assert enrich.blue_red_shift(torch.ones(3, 1, 1), 0.5)[2].item() == 1.0


def test_blue_red_shift_works_on_a_batched_leading_dim():
    rgb = torch.full((1, 3, 2, 2), 0.3)
    out = enrich.blue_red_shift(rgb, 0.1)
    assert torch.allclose(out[:, 2] - out[:, 0], torch.full((1, 2, 2), 0.1), atol=1e-6)


def test_blue_red_shift_does_not_mutate_the_input():
    rgb = torch.full((3, 2, 2), 0.3)
    original = rgb.clone()
    enrich.blue_red_shift(rgb, 0.1)
    assert torch.equal(rgb, original)


def test_colour_variants_has_aug_bluered():
    assert "aug_bluered" in enrich.COLOUR_VARIANTS
    assert 0 < enrich.COLOUR_VARIANTS["aug_bluered"] < 1
