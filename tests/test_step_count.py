"""Wave 4 T4, step counter in z (cli/submission/v2.py LoopExtras / LoopState; roadseg/v2.py option
step_count): untrained = today's logits, t counts the steps taken and saturates at STEP_CAP, prefix
consistency and one core call per step through the staff runner (alone and with rgb_readout), config
validation, the w4s_stepcount arm trains."""
import json
import os

import numpy as np
import pytest
import torch
from baseline import DemoBaseline  # staff
from predict import predict_tensor  # staff
from safetensors.torch import load_file
from submission.model import RECIPE
from submission.v2 import STEP_CAP, LoopState, RGBFeatures, V2Refiner

from roadseg import active_encoder as ae
from roadseg import paths, train
from roadseg.aux import targets_from_labels
from roadseg.encoders.dinov2 import H0Head
from roadseg.v2 import V2Options, build_v2
from scripts import screen

GRIDD4_RUN = paths.TEAM / "runs" / "v2s_w3_gridd4_s11"
# RECIPE has rgb_readout on since 2026-11-11; these tests cover step_count alone on tensor features (and the
# w3_gridd4 weights, trained without RGB), so the RGB option is left out of the base they build
NO_RGB = {k: v for k, v in RECIPE["v2"].items() if k != "rgb_readout"}
SMALL = {"d": 48, "depth": 1, "heads": 6, "window": 8, "n_global": 4}


def _pair(c, model=RECIPE["model"], v2=NO_RGB, weights=None):
    torch.manual_seed(0)
    off = V2Refiner(c, **model, **v2).eval()
    if weights is not None:
        off.load_state_dict(weights, strict=True)
    on = V2Refiner(c, **model, **v2, step_count=True).eval()
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert missing == ["step_embed"] and not unexpected, (missing, unexpected)
    return off, on


def _inputs(c, h=6, w=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, c, h, w, generator=g), torch.randn(1, 1, 16 * h, 16 * w, generator=g) * 3


def _trace(model, f, y0, k):
    """Logits after steps 1..k and the final state."""
    out = []
    with torch.no_grad():
        z, y = model.initialize(f, y0), y0
        for _ in range(k):
            z, y = model.step(f, z, y)
            out.append(y)
    return out, z


def _assert_untrained_equals_off(off, on, c):
    f, y0 = _inputs(c)
    ya, za = _trace(off, f, y0, 4)
    yb, zb = _trace(on, f, y0, 4)
    assert isinstance(zb, LoopState) and zb.t == 4 and zb.guide is None
    for k in range(4):
        assert torch.equal(ya[k], yb[k]), f"step {k + 1}: untrained step_count changed the logits"
    assert torch.equal(za, zb.tokens), "untrained step_count changed the state tokens"
    assert not torch.equal(ya[-1], y0), "the refiner left y0 unchanged: the comparison would be vacuous"


def test_untrained_step_count_returns_todays_logits():
    off, on = _pair(8)
    _assert_untrained_equals_off(off, on, 8)


def test_untrained_step_count_on_gridd4_weights_returns_its_logits():
    p = GRIDD4_RUN / "refiner_ema.safetensors"
    if not os.access(p, os.R_OK):
        pytest.skip(f"team folder file not readable: {p}")
    cfg = json.loads((GRIDD4_RUN / "run.json").read_text())["config"]
    weights = load_file(str(p))
    off_cfg = {**cfg["v2"], "step_count": False}
    build_v2(ae.CHANNELS, cfg["model"], off_cfg).load_state_dict(weights, strict=True)
    off, on = _pair(ae.CHANNELS, weights=weights)
    _assert_untrained_equals_off(off, on, ae.CHANNELS)


@pytest.mark.parametrize("build", ["submission", "screen"])
def test_t_counts_steps_taken_and_saturates_at_the_cap(build):
    """Only row STEP_CAP of the embedding is nonzero: steps with t < STEP_CAP equal the option off, the step
    with t = STEP_CAP (the 9th) differs."""
    torch.manual_seed(0)
    off = (V2Refiner(8, **SMALL) if build == "submission" else build_v2(8, SMALL, {})).eval()
    torch.manual_seed(0)
    on = (V2Refiner(8, **SMALL, step_count=True) if build == "submission"
          else build_v2(8, SMALL, {"step_count": True})).eval()
    on.load_state_dict({**off.state_dict(), "step_embed": on.step_embed.detach()}, strict=True)
    with torch.no_grad():
        on.step_embed[STEP_CAP].normal_(0, 1.0, generator=torch.Generator().manual_seed(2))
    f, y0 = _inputs(8)
    ya, _ = _trace(off, f, y0, STEP_CAP + 2)
    yb, zb = _trace(on, f, y0, STEP_CAP + 2)
    assert zb.t == STEP_CAP + 2
    for k in range(STEP_CAP):
        assert torch.equal(ya[k], yb[k]), f"step {k + 1} (t={k}) used the row of t={STEP_CAP}"
    assert not torch.equal(ya[STEP_CAP], yb[STEP_CAP]), f"step {STEP_CAP + 1} (t={STEP_CAP}) ignored its row"


@pytest.mark.parametrize("rgb", [False, True])
def test_prefix_consistency_and_one_core_call_through_the_staff_runner(rgb):
    base = (RGBFeatures(DemoBaseline()) if rgb else DemoBaseline()).eval()
    torch.manual_seed(0)
    model = V2Refiner(base.feature_channels, **SMALL, step_count=True, rgb_readout=rgb).eval()
    with torch.no_grad():
        model.step_embed.normal_(0, 1.0, generator=torch.Generator().manual_seed(4))
        if rgb:
            model.rgb.mix.weight.normal_(0, 0.5, generator=torch.Generator().manual_seed(3))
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
    with pytest.raises(ValueError, match="step_count must be a bool"):
        V2Options(step_count=1)
    with pytest.raises(ValueError, match="needs n_global > 0"):
        V2Refiner(8, **{**SMALL, "n_global": 0}, step_count=True)
    with pytest.raises(ValueError, match=r"\[.step_count.\] cannot be combined with state_noise"):
        train.check_signals({"v2": {"step_count": True}, "state_noise": {"p": 0.5, "sigma": 0.5}})
    m = V2Refiner(8, **SMALL, step_count=True)
    f, y0 = _inputs(8)
    with pytest.raises(TypeError, match="LoopState"):
        m.step(f, m.initialize(f, y0).tokens, y0)


def test_option_off_adds_no_parameter():
    assert "step_embed" not in V2Refiner(8, **SMALL).state_dict()
    assert "step_embed" not in build_v2(8, SMALL, {"step_count": False}).state_dict()


def test_wave4_stepcount_arm_is_the_short_reference_plus_step_count():
    ref = screen.WAVE4["w4s_ref"]
    assert screen.WAVE4["w4s_stepcount"] == {**ref, "v2": {**ref["v2"], "step_count": True}}
    assert screen.KINDS4["w4s_stepcount"] == "short_addition"
    assert screen.make_config("w4s_stepcount")["epochs"] == screen.W4_SHORT_EPOCHS


class _Toy(torch.utils.data.Dataset):
    """Random features [8,2,2] and labels [32,32]; aux targets once fit sets `aux` (as on TileSet)."""
    epoch, aux, aux_dir = 0, False, False

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.f = torch.randn(4, 8, 2, 2, generator=g)
        self.lab = (torch.rand(4, 32, 32, generator=g) < 0.3).to(torch.uint8)

    def __len__(self):
        return 4

    def __getitem__(self, i):
        if self.aux:
            return self.f[i], self.lab[i], i % 2, targets_from_labels(self.lab[i].numpy())
        return self.f[i], self.lab[i], i % 2


def test_fit_trains_the_w4s_stepcount_recipe(tmp_path):
    cfg = {**screen.make_config("w4s_stepcount"), "batch_size": 2, "stress_fraction": 0.0, "cldice_iters": 2,
           "warmup_steps": 1}
    assert cfg["aux"] and cfg["progress"], "the reference recipe changed: this test no longer covers aux"
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    torch.manual_seed(0)
    ema = train.fit(cfg, _Toy(), heads, "cpu", tmp_path, lambda: build_v2(8, SMALL, cfg["v2"]), max_steps=2)
    assert ema.state_dict()["step_embed"].abs().sum() > 0, "the step embedding got no gradient in training"
