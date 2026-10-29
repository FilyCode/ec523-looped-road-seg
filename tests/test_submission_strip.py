"""Midway submission = screen arm `strip`, seed 13 (owner decision 2026-10-28): cli/submission/v2.py's
LocalRefiner builds exactly the model that run trained, and moving the local mixer into cli/submission/v2.py
left every screen arm's model unchanged."""
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from submission.v2 import LocalRefiner

from roadseg import active_encoder as ae
from roadseg import paths, unrolled
from roadseg.v2 import build_v2
from scripts import screen

STRIP_RUN = paths.TEAM / "runs" / "v2s_strip_s13"
STRIP_CKPT = STRIP_RUN / "refiner_ema.safetensors"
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


def _strip_weights():
    if not STRIP_CKPT.exists():
        pytest.skip(f"strip checkpoint not found: {STRIP_CKPT}")
    return load_file(str(STRIP_CKPT))


def _local_refiner(cfg):
    return LocalRefiner(ae.CHANNELS, **cfg["model"], **cfg["v2"])


def test_strip_checkpoint_loads_strict_into_local_refiner():
    _local_refiner(_strip_config()).load_state_dict(_strip_weights(), strict=True)


def test_local_refiner_bit_identical_to_build_v2_on_cpu():
    cfg, weights = _strip_config(), _strip_weights()
    sub, ref = _local_refiner(cfg).eval(), build_v2(ae.CHANNELS, cfg["model"], cfg["v2"]).eval()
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
