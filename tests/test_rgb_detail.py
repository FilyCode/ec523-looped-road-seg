"""Wave 5 w5r, RGB detail (cli/submission/v2.py RGBDetail / detail_spec; roadseg/v2.py option rgb_detail;
scripts/screen.py arms w5r_detail, w5r_detail_small): default off leaves every model as it was, the term is
zero whenever the core is silent (no RGB-only segmentation, handout "state-conditioned detail recovery"),
shapes at 1024 px, the option round-trips through the submission build bit for bit, prefix consistency
through the staff runner, and training reaches the module."""
import json

import numpy as np
import pytest
import torch
from baseline import DemoBaseline  # staff
from predict import predict_tensor  # staff
from submission.model import build_refiner
from submission.v2 import LoopState, RGBDetail, RGBFeatures, RGBGuide, V2Refiner, with_rgb
from torch import nn

from roadseg import active_encoder as ae
from roadseg import train
from roadseg.encoders.dinov2 import H0Head
from roadseg.v2 import V2Options, build_v2
from scripts import screen
from tests.test_rgb_readout import _rgb_tileset

SMALL = {"d": 48, "depth": 1, "heads": 6, "window": 8, "n_global": 4}
DETAIL = {"width": 16, "res": 2, "dilations": [2, 4, 8]}
ON = {"rgb_readout": True, "rgb_detail": DETAIL}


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


def _trained(model, seed=3):
    """RGBDetail weights (incl. the zero-init last conv) and the readout nonzero: stands in for training."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith(("rgb.", "readout")):
                p.normal_(0, 0.3, generator=g)
    return model


# --- default off --------------------------------------------------------------------------------------------
def test_option_off_keeps_the_model_and_the_configs():
    torch.manual_seed(0)
    a = build_v2(8, SMALL, {"rgb_readout": True})
    torch.manual_seed(0)
    b = build_v2(8, SMALL, {"rgb_readout": True, "rgb_detail": None})
    assert isinstance(b.rgb, RGBGuide) and a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(a.state_dict()[k], v) for k, v in b.state_dict().items()), \
        "rgb_detail None changed the initial weights"
    assert V2Options().rgb_detail is None and V2Options.from_dict({}).rgb_detail is None
    old = [a for a in screen.ALL_ARMS if not a.startswith("w5r_")]
    assert old and not any("rgb_detail" in screen.make_config(a).get("v2", {}) for a in old), \
        "an arm other than w5r_* got rgb_detail"


def test_untrained_rgb_detail_returns_the_logits_without_rgb():
    torch.manual_seed(0)
    off = V2Refiner(8, **SMALL, smooth=True).eval()
    on = V2Refiner(8, **SMALL, smooth=True, **ON).eval()
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("rgb.") for k in missing), (missing, unexpected)
    assert isinstance(on.rgb, RGBDetail)
    f, rgb, y0 = _inputs(8)
    for k in (1, 2, 4):
        za, ya = _unroll(off, f, y0, k)
        zb, yb = _unroll(on, with_rgb(f, rgb), y0, k)
        assert isinstance(zb, LoopState) and torch.equal(za, zb.tokens), f"K={k}: untrained detail moved z"
        assert torch.equal(ya, yb), f"K={k}: untrained rgb_detail changed the logits"
    assert not torch.equal(ya, y0), "the refiner left y0 unchanged: the comparison would be vacuous"


# --- no segmentation bypass ---------------------------------------------------------------------------------
def test_detail_term_is_zero_for_a_silent_state_and_live_otherwise():
    m = _trained(V2Refiner(8, **SMALL, **ON)).rgb
    g = torch.Generator().manual_seed(1)
    guide = m.stem(torch.rand(2, 3, 64, 64, generator=g) * 10)  # any RGB, far outside [0, 1]
    zero_d, zero_c = torch.zeros(2, 1, 64, 64), torch.zeros(2, 48, 4, 4)
    assert guide.abs().sum() > 0
    assert torch.equal(m(zero_d, guide, zero_c), torch.zeros(2, 1, 64, 64)), \
        "RGB detail term is nonzero with delta = 0 and c = 0: the RGB would write logits on its own"
    live_d, live_c = torch.randn(2, 1, 64, 64, generator=g), torch.randn(2, 48, 4, 4, generator=g)
    for d, c in ((live_d, zero_c), (zero_d, live_c)):
        assert m(d, guide, c).abs().sum() > 0, "detail term is zero for a live delta or c: module not live"


class _SilentCore(nn.Module):
    """A core that contributes nothing: output zero everywhere."""

    def forward(self, x, n, hw):  # noqa: ARG002  (the Core signature)
        return torch.zeros_like(x)


def test_rgb_cannot_change_the_logits_when_the_core_is_silent():
    """With the core's output zeroed (and the readout bias zero, so delta = 0) two different RGB tiles give
    the same logits as no update at all; with the real core they do not (positive control)."""
    torch.manual_seed(0)
    m = _trained(V2Refiner(8, **SMALL, **ON)).eval()
    with torch.no_grad():
        m.readout.bias.zero_()
    f, rgb, y0 = _inputs(8)
    rgb2 = torch.rand_like(rgb)
    _, ya = _unroll(m, with_rgb(f, rgb), y0, 2)
    _, yb = _unroll(m, with_rgb(f, rgb2), y0, 2)
    assert not torch.equal(ya, yb), "positive control: the live model ignores the RGB, the check is vacuous"
    m.core = _SilentCore()
    _, ya = _unroll(m, with_rgb(f, rgb), y0, 2)
    _, yb = _unroll(m, with_rgb(f, rgb2), y0, 2)
    assert torch.equal(ya, y0) and torch.equal(yb, y0), "the RGB moved the logits with the core silent"


# --- shapes, build, staff runner ----------------------------------------------------------------------------
def test_shapes_at_1024_px():
    torch.manual_seed(0)
    m = _trained(V2Refiner(8, **SMALL, **ON)).eval()
    f, rgb, y0 = _inputs(8, h=64, w=64)
    assert rgb.shape[-2:] == (1024, 1024)
    z = m.initialize(with_rgb(f, rgb), y0)
    assert z.guide.shape == (1, 16, 512, 512), z.guide.shape
    with torch.no_grad():
        z, y = m.step(with_rgb(f, rgb), z, y0)
    assert y.shape == (1, 1, 1024, 1024) and z.tokens.shape == (1, 64 * 64 + 4, 48)


@pytest.mark.parametrize("arm", ["w5r_detail", "w5r_detail_small"])
def test_arm_round_trips_through_the_submission_build(arm):
    cfg = json.loads(json.dumps(screen.make_config(arm)))  # as train_refiner / run.json store it
    recipe = {"model": SMALL, "v2": cfg["v2"]}
    torch.manual_seed(0)
    ref = _trained(build_v2(8, SMALL, cfg["v2"])).eval()
    sub = build_refiner(8, recipe).eval()
    sub.load_state_dict(ref.state_dict(), strict=True)
    assert isinstance(sub.rgb, RGBDetail) and sub.rgb.mid.in_channels == cfg["v2"]["rgb_detail"]["width"]
    f, rgb, y0 = _inputs(8)
    for k in (1, 3):
        _, ya = _unroll(ref, with_rgb(f, rgb), y0, k)
        _, yb = _unroll(sub, with_rgb(f, rgb), y0, k)
        assert torch.equal(ya, yb), f"{arm} K={k}: submission build differs from the screen build"


def test_prefix_consistency_one_core_call_and_stem_once_through_the_staff_runner():
    base = RGBFeatures(DemoBaseline()).eval()
    torch.manual_seed(0)
    model = _trained(V2Refiner(base.feature_channels, **SMALL, smooth=True, **ON)).eval()
    calls = [0]
    model.rgb.stem.register_forward_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
    image = torch.rand(1, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    t4, calls4 = predict_tensor(base, model, image, 4)  # raises unless one core call per step
    assert calls[0] == 1, f"RGB detail stem ran {calls[0]} times in a 4-step unroll; it belongs in initialize"
    t2, calls2 = predict_tensor(base, model, image, 2)
    assert (calls4, calls2) == (4, 2)
    for k in range(3):
        assert np.array_equal(t4[k], t2[k]), f"step {k} of K=4 differs from the K=2 run"
    assert not np.array_equal(t4[1], t4[0]), "the refiner did nothing: prefix check would be vacuous"


# --- validation, arms, budget -------------------------------------------------------------------------------
@pytest.mark.parametrize(("v2", "msg"), [
    ({"rgb_detail": DETAIL}, "needs rgb_readout=True"),
    ({**ON, "rgb_detail": {**DETAIL, "width": 0}}, "width"),
    ({**ON, "rgb_detail": {**DETAIL, "res": 3}}, "res"),
    ({**ON, "rgb_detail": {**DETAIL, "dilations": []}}, "dilations"),
    ({**ON, "rgb_detail": {**DETAIL, "dilations": [2, True]}}, "dilations"),
    ({**ON, "rgb_detail": {"width": 16, "res": 2}}, "exactly the keys"),
])
def test_bad_rgb_detail_is_refused_by_both_builds(v2, msg):
    with pytest.raises(ValueError, match=msg):
        V2Options.from_dict(v2)
    with pytest.raises(ValueError, match=msg):
        V2Refiner(8, **SMALL, **v2)


def test_w5r_arm_values_and_kinds():
    ref = screen.make_config("w5e_ref")
    for arm, width in (("w5r_detail", 16), ("w5r_detail_small", 8)):
        cfg = screen.make_config(arm)
        assert cfg["v2"] == {**ref["v2"], "rgb_detail": {**DETAIL, "width": width}}
        assert screen.KINDS5E[arm] == "short_addition" and train.needs_rgb(cfg)


def test_added_parameters_within_the_caps():
    cfg = screen.make_config("w5r_detail")
    ref = build_v2(ae.CHANNELS, cfg["model"], screen.make_config("w5e_ref")["v2"])
    m = build_v2(ae.CHANNELS, cfg["model"], cfg["v2"])
    count = lambda mod: sum(p.numel() for p in mod.parameters() if p.requires_grad)  # noqa: E731
    added = count(m) - count(ref)
    assert 0 < added < 50_000, f"rgb_detail adds {added} parameters (expected tens of thousands at most)"
    assert count(m.core) <= 5e6 and count(m) <= 1e7, (count(m.core), count(m))


# --- training -----------------------------------------------------------------------------------------------
def test_fit_trains_the_w5r_detail_arm(tmp_path):
    """Needs an AVX2 node (backward through PixelShuffle uses FBGEMM on CPU). The w4s_rgb recipe (cached
    features, no enrich encoder) with the w5r_detail option, as test_rgb_readout trains w4s_rgb."""
    v2 = {**screen.make_config("w4s_rgb")["v2"], "rgb_detail": screen.W5R_DETAIL}
    cfg = {**screen.make_config("w4s_rgb"), "v2": v2, "batch_size": 2, "stress_fraction": 0.0,
           "cldice_iters": 2, "warmup_steps": 1}
    ts = _rgb_tileset(tmp_path)
    heads = [H0Head(2).eval().requires_grad_(False) for _ in range(2)]
    (tmp_path / "run").mkdir()
    torch.manual_seed(0)
    ema = train.fit(cfg, ts, heads, "cpu", tmp_path / "run", lambda: build_v2(2, SMALL, cfg["v2"]),
                    max_steps=2)
    model = build_v2(2, SMALL, cfg["v2"])
    model.load_state_dict(ema.state_dict(), strict=True)
    assert isinstance(model.rgb, RGBDetail)
    assert model.rgb.out.weight.abs().sum() > 0, "the zero-init RGB detail output got no gradient in training"
