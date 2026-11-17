"""Wave 4 T5, RGB readout (cli/submission/v2.py RGBGuide / RGBFeatures / LoopState; roadseg/v2.py option
rgb_readout; roadseg/train.py RGB plumbing; scripts/run_eval.py loader wrap): untrained = today's logits,
the RGB term is zero where the update is zero, prefix consistency and one core call per step through the
staff runner, the training path delivers the RGB moved like the features, config validation."""
import json
import os
from dataclasses import replace

import numpy as np
import pytest
import torch
from baseline import DemoBaseline  # staff
from make_demo import generate  # staff
from PIL import Image
from predict import predict_tensor  # staff
from safetensors.torch import load_file, save_file
from submission.model import K_FINAL, build_refiner
from submission.v2 import LoopState, RGBFeatures, RGBGuide, V2Refiner, with_rgb
from torch.nn import functional as F

from roadseg import active_encoder as ae
from roadseg import cache, data, paths, signals, train
from roadseg.encoders.dinov2 import H0Head
from roadseg.v2 import V2Options, build_v2
from scripts import run_eval

GRIDD4_RUN = paths.TEAM / "runs" / "v2s_w3_gridd4_s11"
SMALL = {"d": 48, "depth": 1, "heads": 6, "window": 8, "n_global": 4}


def _pair(c, model=K_FINAL["model"], v2=K_FINAL["v2"], weights=None):
    """(option off, option on) built from the same seed; the on model gets the off model's weights."""
    torch.manual_seed(0)
    off = V2Refiner(c, **model, **v2).eval()
    if weights is not None:
        off.load_state_dict(weights, strict=True)
    on = V2Refiner(c, **model, **v2, rgb_readout=True).eval()
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("rgb.") for k in missing), (missing, unexpected)
    return off, on


def _inputs(c, h=6, w=5, s=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, c, h, w, generator=g), torch.rand(1, 3, h * s, w * s, generator=g),
            torch.randn(1, 1, h * s, w * s, generator=g) * 3)


def _unroll(model, f, y0, k):
    with torch.no_grad():
        z, y = model.initialize(f, y0), y0
        for _ in range(k):
            z, y = model.step(f, z, y)
    return z, y


def _assert_untrained_equals_off(off, on, c):
    f, rgb, y0 = _inputs(c)
    for k in (1, 2, 4):
        za, ya = _unroll(off, f, y0, k)
        zb, yb = _unroll(on, with_rgb(f, rgb), y0, k)
        assert isinstance(zb, LoopState) and torch.is_tensor(za)
        assert torch.equal(ya, yb), f"K={k}: untrained rgb_readout changed the logits"
        assert torch.equal(za, zb.tokens), f"K={k}: untrained rgb_readout changed the state tokens"
    assert not torch.equal(ya, y0), "the refiner left y0 unchanged: the comparison would be vacuous"


def test_untrained_rgb_readout_returns_todays_logits():
    off, on = _pair(8)
    _assert_untrained_equals_off(off, on, 8)


def test_untrained_rgb_readout_on_gridd4_weights_returns_its_logits():
    for p in (GRIDD4_RUN / "refiner_ema.safetensors", GRIDD4_RUN / "run.json"):
        if not os.access(p, os.R_OK):
            pytest.skip(f"team folder file not readable: {p}")
    weights = load_file(str(GRIDD4_RUN / "refiner_ema.safetensors"))
    cfg = json.loads((GRIDD4_RUN / "run.json").read_text())["config"]
    off_cfg = {**cfg["v2"], "rgb_readout": False}
    build_v2(ae.CHANNELS, cfg["model"], off_cfg).load_state_dict(weights, strict=True)
    build_refiner(ae.CHANNELS, K_FINAL).load_state_dict(weights, strict=True)
    off, on = _pair(ae.CHANNELS, weights=weights)
    _assert_untrained_equals_off(off, on, ae.CHANNELS)


def test_option_off_adds_no_parameter_and_keeps_tensor_state():
    torch.manual_seed(0)
    a = build_v2(8, SMALL, {"smooth": True})
    torch.manual_seed(0)
    b = build_v2(8, SMALL, {"smooth": True, "rgb_readout": False})
    assert a.state_dict().keys() == b.state_dict().keys()
    assert not any(k.startswith("rgb.") for k in a.state_dict())
    f, _, y0 = _inputs(8)
    assert torch.is_tensor(b.initialize(f, y0))


def _trained(model):
    """Give the zero-init RGB mix nonzero weights (stands in for a trained readout)."""
    with torch.no_grad():
        model.rgb.mix.weight.normal_(0, 0.5, generator=torch.Generator().manual_seed(3))
    return model


def test_rgb_term_is_zero_where_the_update_is_zero_and_live_elsewhere():
    guide_net = _trained(V2Refiner(8, **SMALL, rgb_readout=True)).rgb
    rgb = torch.rand(1, 3, 32, 32)
    guide = guide_net.stem(rgb)
    assert torch.equal(guide_net(torch.zeros(1, 1, 32, 32), guide), torch.zeros(1, 1, 32, 32)), \
        "RGB term is nonzero for a zero update: the RGB would write logits on its own"
    assert guide_net(torch.ones(1, 1, 32, 32), guide).abs().sum() > 0, "trained RGB term is zero: not live"


@pytest.mark.parametrize("build", ["submission", "screen"])
def test_trained_rgb_readout_reads_the_rgb(build):
    torch.manual_seed(0)
    m = (V2Refiner(8, **SMALL, rgb_readout=True) if build == "submission"
         else build_v2(8, SMALL, {"rgb_readout": True})).eval()
    _trained(m)
    f, rgb, y0 = _inputs(8)
    rgb2 = rgb.clone()
    rgb2[..., 40, 30] += 0.5
    _, ya = _unroll(m, with_rgb(f, rgb), y0, 2)
    _, yb = _unroll(m, with_rgb(f, rgb2), y0, 2)
    assert not torch.equal(ya, yb), "changing an RGB pixel did not change the logits"


def test_prefix_consistency_and_one_core_call_through_the_staff_runner():
    base = RGBFeatures(DemoBaseline()).eval()
    torch.manual_seed(0)
    model = _trained(V2Refiner(base.feature_channels, **SMALL, smooth=True, rgb_readout=True)).eval()
    image = torch.rand(1, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    t4, calls4 = predict_tensor(base, model, image, 4)  # raises unless one core call per step
    t2, calls2 = predict_tensor(base, model, image, 2)
    assert (calls4, calls2) == (4, 2)
    for k in range(3):
        assert np.array_equal(t4[k], t2[k]), f"step {k} of K=4 differs from the K=2 run"
    assert not np.array_equal(t4[1], t4[0]), "the refiner did nothing: prefix check would be vacuous"
    for ablation in ("reset-state", "no-mask-feedback"):
        predict_tensor(base, model, image, 2, ablation)


def test_config_validation():
    with pytest.raises(ValueError, match="rgb_readout must be a bool"):
        V2Options(rgb_readout=1)
    m = V2Refiner(8, **SMALL, rgb_readout=True)
    f, rgb, y0 = _inputs(8)
    with torch.no_grad():
        m.rgb.mix.weight.normal_(0, 0.1)  # a trained (non-zero) RGB term: plain features are refused
    with pytest.raises(ValueError, match="rgb_readout needs features with 8 encoder"):
        m.initialize(f, y0)
    with pytest.raises(ValueError, match="rgb_readout needs features with 8 encoder"):
        m.initialize(torch.randn(1, 9, 6, 5), y0)  # neither plain nor plain + RGB
    with pytest.raises(ValueError, match="not an integer multiple"):
        with_rgb(f, rgb[..., :-3])
    with pytest.raises(TypeError, match="LoopState"):
        m.step(with_rgb(f, rgb), m.initialize(with_rgb(f, rgb), y0).tokens, y0)
    cfg = {"v2": {"rgb_readout": True}, "state_noise": {"p": 0.5, "sigma": 0.5}}
    with pytest.raises(ValueError, match=r"\[.rgb_readout.\] cannot be combined with state_noise"):
        train.check_signals(cfg)


@pytest.mark.parametrize("v2", [
    {"rgb_readout": True}, {"rgb_readout": True, "rgb_detail": {"width": 8, "res": 2, "dilations": [2]}}])
def test_zero_rgb_term_runs_on_plain_features_with_the_rgb_logits(v2):
    """The staff demo runner (cli/tests, make_demo) gives build_refiner plain features: accepted while the RGB
    term's last conv is zero, with exactly the logits of the same model fed the RGB tile."""
    torch.manual_seed(0)
    m = V2Refiner(8, **SMALL, **v2).eval()
    last = m.rgb.mix if "rgb_detail" not in v2 else m.rgb.out
    with torch.no_grad():
        for p in m.parameters():
            if p is not last.weight:
                p.add_(torch.randn_like(p) * 0.05)  # stem, core, readout live; only the last conv is 0
    f, rgb, y0 = _inputs(8)
    zp, yp = _unroll(m, f, y0, 3)
    zr, yr = _unroll(m, with_rgb(f, rgb), y0, 3)
    assert zp.guide is None and zr.guide is not None, "plain features must carry no guide, RGB ones one"
    assert torch.equal(yp, yr), "plain-feature logits differ from the RGB logits of the zero-RGB-term model"
    assert not torch.equal(yp, y0), "the refiner left y0 unchanged: the comparison would be vacuous"


# --- training path -----------------------------------------------------------------------------------------
def _rgb_tileset(tmp_path, n=4):
    """Asymmetric 32x32 RGB images and masks; clean cache 0, hflip 1, vflip 2; stress PNGs: other images."""
    key = cache.CacheKey("toy", "0" * 64, "none")
    rng = np.random.default_rng(0)
    tiles = []
    for i in range(n):
        name = f"{i:03d}.png"
        img, mask = tmp_path / "img" / name, tmp_path / "masks" / name
        stress = tmp_path / "stress" / "images" / "urban" / name
        for p in (img, mask, stress):
            p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(img)
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(stress)
        Image.fromarray((rng.random((32, 32)) < 0.3).astype(np.uint8)).save(mask)
        t = data.Tile("train", "urban", name, img, mask, "img-sha", "mask-sha")
        for v, val in (("clean", 0), ("aug_hflip", 1), ("aug_vflip", 2)):
            cache.write(cache.path_for(tmp_path / "feat", key, t, v), torch.full((2, 2, 2), val).half(), key,
                        "img-sha")
        cache.write(cache.path_for(tmp_path / "feat", key, t, "stress1001"), torch.full((2, 2, 2), 7).half(),
                    key, data.sha256(stress))
        tiles.append(t)
    return train.TileSet(tiles, key, tmp_path / "feat", tmp_path / "stress", 0.0, seed=0)


def test_tileset_supplies_the_rgb_the_features_came_from(tmp_path):
    ts = _rgb_tileset(tmp_path)
    assert len(ts[0]) == 3, "rgb off must keep the 3-item layout"
    ts.rgb = True
    t = ts.tiles[0]
    f, lab, _, rgb = ts[0]
    want_rgb, want_lab = (torch.from_numpy(a) for a in data.load_tile(t))
    assert torch.equal(rgb, want_rgb) and torch.equal(lab, want_lab) and int(f.float().mean()) == 0
    ts.flip_p, drawn = 1.0, set()
    for ts.epoch in range(4):
        f, lab, _, rgb = ts[0]
        v = int(f.float().mean())
        drawn.add(v)
        assert torch.equal(rgb, signals.dihedral(want_rgb, v)), f"RGB not moved with the flip cache {v}"
        assert torch.equal(lab, signals.dihedral(want_lab, v)), f"labels not moved with the flip cache {v}"
    assert drawn == {1, 2}, f"flip caches drawn {drawn}: the check would not cover both flips"
    ts.epoch = 0
    ts.flip_p, ts.stress_fraction = None, 1.0
    f, lab, _, rgb = ts[0]
    stress = tmp_path / "stress" / "images" / "urban" / t.name
    assert int(f.float().mean()) == 7 and torch.equal(lab, want_lab)
    want_stress = torch.from_numpy(data.load_tile(replace(t, image=stress))[0])
    assert torch.equal(rgb, want_stress), "stress RGB is not the stress PNG"
    ts.aux = True
    assert len(ts[0]) == 5 and ts[0][4].shape == (3, 32, 32), "rgb must be the last item, after aux targets"


def test_forward_backward_flips_the_rgb_with_the_features():
    """rgb = nearest-upsampled f: after any grid_flip element, the RGB block the model sees must still be the
    upsampled encoder block."""
    c, s = 3, 16
    seen = []

    class Spy(V2Refiner):
        def initialize(self, features, initial_logits):
            seen.append(features.detach())
            return super().initialize(features, initial_logits)

    torch.manual_seed(0)
    model = Spy(c, **SMALL, rgb_readout=True)
    heads = [H0Head(c).eval().requires_grad_(False) for _ in range(2)]
    cfg = {**train_v1(), "grid_flip": {"p": 1.0, "group": "d4"}}
    sig_gen = torch.Generator().manual_seed(5)
    for _ in range(4):
        f = torch.randn(2, c, 2, 3)
        rgb = F.interpolate(f, scale_factor=s, mode="nearest")
        lab = (torch.rand(2, 2 * s, 3 * s) < 0.3).to(torch.uint8)
        seen.clear()
        train.forward_backward(model, f, lab, torch.tensor([0, 1]), heads, cfg, torch.Generator(), sig_gen,
                               rgb=rgb)
        feats = seen[0]
        assert not torch.equal(feats[:, :c], f), "no flip drawn: the check would be vacuous"
        back = F.pixel_shuffle(feats[:, c:], s)
        assert torch.equal(back, F.interpolate(feats[:, :c], scale_factor=s, mode="nearest")), \
            "the RGB block was not moved with the feature grid"
    with pytest.raises(ValueError, match="rgb_readout is True"):
        train.forward_backward(model, f, lab, torch.tensor([0, 1]), heads, cfg, torch.Generator(), sig_gen)


def train_v1():
    cfg = json.loads((run_eval._bootstrap.REPO / "configs" / "refiner_v1.json").read_text())
    return {**{k: v for k, v in cfg.items() if k not in ("name", "model")}, "v2": {"rgb_readout": True},
            "batch_size": 2, "p_k6": 0.0, "cldice_iters": 2}


def test_fit_trains_the_w4s_rgb_recipe_on_rgb_tiles(tmp_path):
    from scripts import screen
    cfg = {**screen.make_config("w4s_rgb"), "batch_size": 2, "stress_fraction": 0.0, "cldice_iters": 2,
           "warmup_steps": 1}
    assert cfg["v2"]["rgb_readout"] and cfg["aux"] and cfg["progress"] and cfg["grid_flip"]["group"] == "d4"
    ts = _rgb_tileset(tmp_path)
    heads = [H0Head(2).eval().requires_grad_(False) for _ in range(2)]
    (tmp_path / "run").mkdir()
    torch.manual_seed(0)
    ema = train.fit(cfg, ts, heads, "cpu", tmp_path / "run", lambda: build_v2(2, SMALL, cfg["v2"]),
                    max_steps=2)
    assert ts.rgb is True
    model = build_v2(2, SMALL, cfg["v2"])
    model.load_state_dict(ema.state_dict(), strict=True)
    assert model.rgb.mix.weight.abs().sum() > 0, "the RGB mix got no gradient in training"


# --- dev evaluation ----------------------------------------------------------------------------------------
def demo_loader(checkpoint, device):  # noqa: ARG001  (the staff loader signature)
    return DemoBaseline()


def test_run_eval_passes_rgb_to_an_rgb_readout_arm(tmp_path):
    demo = generate(tmp_path / "demo")
    cfg = {"variant": "v2", "model": SMALL, "v2": {"rgb_readout": True}}
    run_json = tmp_path / "train" / "run.json"
    run_json.parent.mkdir()
    run_json.write_text(json.dumps({"config": cfg}))
    torch.manual_seed(0)
    save_file(_trained(build_v2(5, SMALL, cfg["v2"])).state_dict(), str(tmp_path / "m.safetensors"))
    rep = run_eval.evaluate_all(tmp_path / "m.safetensors", demo / "model.safetensors",
                                demo / "manifest.json", tmp_path / "out", stress_seed=1002, device="cpu",
                                ks=(1, 2, 4), loader=demo_loader, variant="v2",
                                train_run=str(run_json), stress_ks=())
    assert rep["rgb_features"] is True and set(rep["ordinary"]) == {"1", "2", "4"}


def test_rgb_guide_stem_runs_once_per_unroll():
    m = V2Refiner(8, **SMALL, rgb_readout=True).eval()
    calls = [0]
    m.rgb.stem.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
    f, rgb, y0 = _inputs(8)
    _unroll(m, with_rgb(f, rgb), y0, 4)
    assert calls[0] == 1, f"RGB stem ran {calls[0]} times in a 4-step unroll; it belongs in initialize"
    assert isinstance(m.rgb, RGBGuide)
