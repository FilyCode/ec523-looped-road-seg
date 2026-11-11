"""Final submission = screen recipe w4_rgb_enrich_color (KL-100 port; RECIPE was k_final until 2026-11-11).
The staff loader build_refiner(feature_channels) (cli/submission/model.py) builds it; the trained
checkpoint (w4_rgb_enrich_color seed 11) loads into it strictly and gives the same logits as the screen
builder (roadseg/v2.py build_v2); the k_final reference checkpoint (w3_gridd4 seed 11) loads into the k_final
recipe read from its own run config; MIDWAY still rebuilds the midway hand-in; the staff contract holds
(prefix consistency, one core call per step; RGBFeatures supplies the RGB features as scripts/run_eval.py)."""
import json
import os

import numpy as np
import pytest
import torch
from baseline import DemoBaseline
from predict import predict_tensor
from safetensors.torch import load_file
from submission.model import MIDWAY, RECIPE, build_refiner
from submission.v2 import RGBFeatures, tokens_of, with_rgb

from roadseg import active_encoder as ae
from roadseg import paths
from roadseg.v2 import build_v2
from scripts import screen

GRIDD4_RUN = paths.TEAM / "runs" / "v2s_w3_gridd4_s11"
W4_RUN = paths.TEAM / "runs" / "v2s_w4_rgb_enrich_color_s11"
STRIP_RUN = paths.TEAM / "runs" / "v2s_strip_s13"
K_FINAL_CFG = paths.TEAM / "runs" / "screen" / "cfg" / "k_final.json"


def _readable(path):
    if not os.access(path, os.R_OK):
        pytest.skip(f"team folder file not readable (no access to {paths.TEAM}?): {path}")
    return path


def _run(run_dir):
    """(training config, EMA weights) of a trained run under the team folder."""
    cfg = json.loads(_readable(run_dir / "run.json").read_text())["config"]
    return cfg, load_file(str(_readable(run_dir / "refiner_ema.safetensors")))


def _recipe_of(cfg):
    return {"model": cfg["model"], "v2": cfg["v2"]}


def test_recipe_equals_current_recipe_config():
    cfg = screen.make_config("w4_rgb_enrich_color")
    assert RECIPE == _recipe_of(cfg), "RECIPE != w4_rgb_enrich_color model/v2 (screen.py)"
    stored, _ = _run(W4_RUN)
    assert RECIPE == _recipe_of(stored), f"RECIPE differs from the model/v2 of {W4_RUN}/run.json"


def test_gridd4_reference_is_the_k_final_recipe_without_rgb():
    cfg, _ = _run(GRIDD4_RUN)
    assert _recipe_of(cfg) == _recipe_of(screen.make_config("k_final")), "w3_gridd4 s11 model/v2 != k_final"
    assert "rgb_readout" not in cfg["v2"], "w3_gridd4 must stay the no-RGB reference of the old RECIPE"


def test_trained_checkpoints_load_strict_into_build_refiner():
    cfg, weights = _run(GRIDD4_RUN)
    build_refiner(ae.CHANNELS, _recipe_of(cfg)).load_state_dict(weights, strict=True)
    _, weights = _run(W4_RUN)
    build_refiner(ae.CHANNELS).load_state_dict(weights, strict=True)


def test_build_refiner_bit_identical_to_screen_builder_on_cpu():
    cfg, weights = _run(W4_RUN)
    sub, ref = build_refiner(ae.CHANNELS).eval(), build_v2(ae.CHANNELS, cfg["model"], cfg["v2"]).eval()
    sub.load_state_dict(weights, strict=True)
    ref.load_state_dict(weights, strict=True)
    g = torch.Generator().manual_seed(0)
    f, y0 = torch.randn(1, ae.CHANNELS, 12, 10, generator=g), torch.randn(1, 1, 192, 160, generator=g) * 3
    f = with_rgb(f, torch.rand(1, 3, 192, 160, generator=g))  # rgb_readout: encoder channels + the RGB tile
    with torch.no_grad():
        za, zb, ya, yb = sub.initialize(f, y0), ref.initialize(f, y0), y0, y0
        for k in range(1, 5):
            za, ya = sub.step(f, za, ya)
            zb, yb = ref.step(f, zb, yb)
            if k in (1, 2, 4):
                assert torch.equal(ya, yb), f"K={k}: build_refiner logits differ from build_v2 logits"
                assert torch.equal(tokens_of(za), tokens_of(zb)), f"K={k}: build_refiner tokens != build_v2's"
    assert not torch.equal(ya, y0), "the trained refiner left y0 unchanged (the comparison would be vacuous)"


def test_midway_recipe_rebuilds_the_midway_handin():
    cfg, weights = _run(STRIP_RUN)
    assert MIDWAY == {"model": cfg["model"], "v2": cfg["v2"]}, "MIDWAY differs from the strip s13 model/v2"
    build_refiner(ae.CHANNELS, MIDWAY).load_state_dict(weights, strict=True)


def _live_model():
    """build_refiner(5) with every weight perturbed, so the zero-init mixer and smoother take part."""
    torch.manual_seed(0)
    model = build_refiner(DemoBaseline.feature_channels).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model


def test_prefix_consistency_through_staff_runner():
    base, model = RGBFeatures(DemoBaseline()).eval(), _live_model()
    image = torch.rand(1, 3, 128, 96, generator=torch.Generator().manual_seed(1))
    k2, calls2 = predict_tensor(base, model, image, 2)
    k4, calls4 = predict_tensor(base, model, image, 4)
    assert (calls2, calls4) == (2, 4), "the staff runner counted core calls != K"
    for t in range(3):
        np.testing.assert_array_equal(k4[t], k2[t], err_msg=f"step {t} of K=4 differs from the K=2 run")
    assert np.abs(k4[2] - k4[0]).max() > 0, "the refiner left the mask unchanged (vacuous prefix test)"


def test_one_core_call_per_step():
    model = _live_model()
    calls = []
    model.core.register_forward_hook(lambda *_: calls.append(1))
    f, y = with_rgb(torch.randn(1, 5, 8, 6), torch.rand(1, 3, 128, 96)), torch.randn(1, 1, 128, 96)
    with torch.no_grad():
        z = model.initialize(f, y)
        assert not calls, "initialize() called the core"
        for t in range(1, 4):
            z, y = model.step(f, z, y)
            assert len(calls) == t, f"step {t}: core called {len(calls)} times in total, expected {t}"
