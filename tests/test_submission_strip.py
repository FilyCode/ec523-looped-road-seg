"""Midway submission = screen arm `strip`, seed 13 (owner decision 2026-10-28): build_refiner(c, MIDWAY)
(cli/submission/model.py) builds exactly the model that run trained, and
moving the strip pieces into cli/submission/v2.py left every screen arm's model unchanged. Variant "looped"
stays refiner v1 in training and evaluation; variant "submission" is the staff loader (recipe k_final since
the KL-100 port, tests/test_submission_port.py)."""
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from submission.model import MIDWAY, build_refiner
from submission.refiner import LoopRefiner

from roadseg import active_encoder as ae
from roadseg import paths, unrolled
from roadseg.v2 import build_v2
from scripts import run_eval, screen

STRIP_RUN = paths.TEAM / "runs" / "v2s_strip_s13"
STRIP_CKPT = STRIP_RUN / "refiner_ema.safetensors"
GRIDD4_CKPT = paths.TEAM / "runs" / "v2s_w3_gridd4_s11" / "refiner_ema.safetensors"  # recipe k_final
W4_CKPT = paths.TEAM / "runs" / "v2s_w4_rgb_enrich_color_s11" / "refiner_ema.safetensors"  # RECIPE
ARMS = sorted({screen.BASE, *screen.ALL_ARMS})


def _arm_config(arm):
    if arm == screen.BASE:
        return json.loads(screen.V1_CONFIG.read_text())
    return screen.make_config(arm)


def _checkpoint_shapes(arm):
    """Key -> shape of the first trained EMA checkpoint of `arm` (seeds 11, 12, 13), or None."""
    for seed in screen.SEEDS:
        path = paths.TEAM / "runs" / f"v2s_{arm}_s{seed}" / "refiner_ema.safetensors"
        if path.exists():
            with safe_open(str(path), framework="pt") as f:
                return {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    return None


@pytest.mark.parametrize("arm", ARMS)
def test_every_screen_arm_builds_its_trained_checkpoint_layout(arm):
    trained = _checkpoint_shapes(arm)
    if trained is None:
        pytest.skip(f"no trained checkpoint of arm {arm!r} under {paths.TEAM / 'runs'}")
    built = unrolled.builder(_arm_config(arm), ae.CHANNELS)().state_dict()
    assert {k: tuple(v.shape) for k, v in built.items()} == trained, (
        f"arm {arm!r}: unrolled.builder state-dict keys/shapes differ from its trained checkpoint")


def _strip_config():
    if not (STRIP_RUN / "run.json").exists():
        pytest.skip(f"strip run not found: {STRIP_RUN}")
    return json.loads((STRIP_RUN / "run.json").read_text())["config"]


def test_midway_equals_strip_run_config():
    cfg = _strip_config()
    assert MIDWAY == {"model": cfg["model"], "v2": cfg["v2"]}, "MIDWAY differs from the strip run's model/v2"


def _strip_weights():
    if not STRIP_CKPT.exists():
        pytest.skip(f"strip checkpoint not found: {STRIP_CKPT}")
    return load_file(str(STRIP_CKPT))


def test_strip_checkpoint_loads_strict_into_build_refiner_midway():
    build_refiner(ae.CHANNELS, MIDWAY).load_state_dict(_strip_weights(), strict=True)


def test_build_refiner_bit_identical_to_build_v2_on_cpu():
    cfg, weights = _strip_config(), _strip_weights()
    sub = build_refiner(ae.CHANNELS, MIDWAY).eval()
    ref = build_v2(ae.CHANNELS, cfg["model"], cfg["v2"]).eval()
    sub.load_state_dict(weights, strict=True)
    ref.load_state_dict(weights, strict=True)
    g = torch.Generator().manual_seed(0)
    f, y0 = torch.randn(1, ae.CHANNELS, 64, 64, generator=g), torch.randn(1, 1, 1024, 1024, generator=g) * 3
    with torch.no_grad():
        za, zb, ya, yb = sub.initialize(f, y0), ref.initialize(f, y0), y0, y0
        for k in range(1, 5):
            za, ya = sub.step(f, za, ya)
            zb, yb = ref.step(f, zb, yb)
            if k in (1, 2, 4):
                assert (ya - yb).abs().max().item() == 0.0, f"K={k}: logits differ"
                assert torch.equal(za, zb), f"K={k}: state differs"
        assert not torch.equal(ya, y0), "the trained refiner left y0 unchanged (test would be vacuous)"


V1_CKPT = paths.TEAM / "runs" / "v2s_base_s11" / "refiner_ema.safetensors"  # refiner v1 (screen arm base)


def _v1_weights():
    if not V1_CKPT.exists():
        pytest.skip(f"v1 checkpoint not found: {V1_CKPT}")
    return load_file(str(V1_CKPT))


def test_looped_is_v1_in_training_and_evaluation():
    model = unrolled.builder({"variant": "looped"}, ae.CHANNELS)()
    assert type(model) is LoopRefiner, "unrolled.builder looped must build refiner v1"
    model.load_state_dict(_v1_weights(), strict=True)
    assert run_eval.BUILDS["looped"] is LoopRefiner, "run_eval looped must build refiner v1"
    run_eval.check_checkpoint(V1_CKPT, "looped", run_eval.BUILDS["looped"])


def test_submission_variant_is_the_staff_loader():
    if not W4_CKPT.exists():
        pytest.skip(f"w4_rgb_enrich_color checkpoint not found: {W4_CKPT}")
    unrolled.builder({"variant": "submission"}, ae.CHANNELS)().load_state_dict(load_file(str(W4_CKPT)))
    assert run_eval.BUILDS["submission"] is build_refiner, "run_eval submission must use cli/submission"
    run_eval.check_checkpoint(W4_CKPT, "submission", run_eval.BUILDS["submission"])


def test_v1_checkpoint_refused_by_submission_with_clear_message():
    weights = _v1_weights()
    with pytest.raises(RuntimeError, match="Missing key"):  # the staff loader's strict load
        build_refiner(ae.CHANNELS).load_state_dict(weights, strict=True)
    msg = r"variant 'submission' \(V2Refiner\): 43 missing keys.*v1 checkpoints use --variant looped"
    with pytest.raises(ValueError, match=msg):
        run_eval.check_checkpoint(V1_CKPT, "submission", build_refiner)
