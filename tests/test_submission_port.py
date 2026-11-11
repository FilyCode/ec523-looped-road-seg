"""Final submission = screen recipe k_final (KL-100 port): the staff loader build_refiner(feature_channels)
(cli/submission/model.py) builds the k_final architecture, the wave-4 reference checkpoint (w3_gridd4 seed 11
= k_final + training-only grid flips) loads into it strictly and gives the same logits as the screen builder
(roadseg/v2.py build_v2), MIDWAY still rebuilds the midway hand-in, and the staff contract holds (prefix
consistency, one core call per step)."""
import json
import os

import numpy as np
import pytest
import torch
from baseline import DemoBaseline
from predict import predict_tensor
from safetensors.torch import load_file
from submission.model import MIDWAY, RECIPE, build_refiner

from roadseg import active_encoder as ae
from roadseg import paths
from roadseg.v2 import build_v2
from scripts import screen

GRIDD4_RUN = paths.TEAM / "runs" / "v2s_w3_gridd4_s11"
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


def test_recipe_equals_k_final_config():
    cfg = screen.make_config("k_final")
    assert RECIPE == {"model": cfg["model"], "v2": cfg["v2"]}, "RECIPE != k_final model/v2 (screen.py)"
    stored = json.loads(_readable(K_FINAL_CFG).read_text())
    assert RECIPE == {"model": stored["model"], "v2": stored["v2"]}, f"RECIPE differs from {K_FINAL_CFG}"


def test_gridd4_reference_has_the_recipe_architecture():
    cfg, _ = _run(GRIDD4_RUN)
    assert {"model": cfg["model"], "v2": cfg["v2"]} == RECIPE, "w3_gridd4 s11 model/v2 differ from RECIPE"


def test_gridd4_checkpoint_loads_strict_into_build_refiner():
    _, weights = _run(GRIDD4_RUN)
    build_refiner(ae.CHANNELS).load_state_dict(weights, strict=True)


def test_build_refiner_bit_identical_to_screen_builder_on_cpu():
    cfg, weights = _run(GRIDD4_RUN)
    sub, ref = build_refiner(ae.CHANNELS).eval(), build_v2(ae.CHANNELS, cfg["model"], cfg["v2"]).eval()
    sub.load_state_dict(weights, strict=True)
    ref.load_state_dict(weights, strict=True)
    g = torch.Generator().manual_seed(0)
    f, y0 = torch.randn(1, ae.CHANNELS, 12, 10, generator=g), torch.randn(1, 1, 192, 160, generator=g) * 3
    with torch.no_grad():
        za, zb, ya, yb = sub.initialize(f, y0), ref.initialize(f, y0), y0, y0
        for k in range(1, 5):
            za, ya = sub.step(f, za, ya)
            zb, yb = ref.step(f, zb, yb)
            if k in (1, 2, 4):
                assert torch.equal(ya, yb), f"K={k}: build_refiner logits differ from build_v2 logits"
                assert torch.equal(za, zb), f"K={k}: build_refiner state differs from build_v2 state"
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
    base, model = DemoBaseline().eval(), _live_model()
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
    f, y = torch.randn(1, 5, 8, 6), torch.randn(1, 1, 128, 96)
    with torch.no_grad():
        z = model.initialize(f, y)
        assert not calls, "initialize() called the core"
        for t in range(1, 4):
            z, y = model.step(f, z, y)
            assert len(calls) == t, f"step {t}: core called {len(calls)} times in total, expected {t}"
