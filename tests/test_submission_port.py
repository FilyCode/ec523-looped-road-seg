"""Final submission = screen recipe w4_rgb_enrich_color (KL-100 port, KL-131; RECIPE was k_final until
2026-11-17, kept as K_FINAL). The staff loader build_refiner(feature_channels) (cli/submission/model.py)
builds RECIPE; its trained checkpoint (w4_rgb_enrich_color seed 11) loads into it strictly and gives the same
logits as the screen builder (roadseg/v2.py build_v2); the k_final reference checkpoint (w3_gridd4 seed 11)
loads into K_FINAL; MIDWAY still rebuilds the midway hand-in; the hand-in command (scripts/run_predict.py:
staff predict.main with handin_loader = rgb_baseline(E + H0)) gives the probabilities of the run_eval
--variant v2 path; the staff contract holds (prefix consistency, one core call per step)."""
import json
import os

import baseline  # staff
import numpy as np
import pytest
import torch
from baseline import DemoBaseline
from PIL import Image
from predict import predict_tensor
from safetensors.torch import load_file, save_file
from submission.model import K_FINAL, MIDWAY, RECIPE, build_refiner, rgb_baseline
from submission.v2 import RGBFeatures, tokens_of, with_rgb

from roadseg import active_encoder as ae
from roadseg import paths
from roadseg.v2 import build_v2
from scripts import run_predict, screen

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


def test_k_final_equals_k_final_config():
    assert K_FINAL == _recipe_of(screen.make_config("k_final")), "K_FINAL != k_final model/v2 (screen.py)"
    stored = json.loads(_readable(K_FINAL_CFG).read_text())
    assert K_FINAL == _recipe_of(stored), f"K_FINAL differs from {K_FINAL_CFG}"
    cfg, _ = _run(GRIDD4_RUN)
    assert _recipe_of(cfg) == K_FINAL, "w3_gridd4 s11 model/v2 differ from K_FINAL"


def test_trained_checkpoints_load_strict_into_build_refiner():
    _, weights = _run(GRIDD4_RUN)
    build_refiner(ae.CHANNELS, K_FINAL).load_state_dict(weights, strict=True)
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
    base, model = rgb_baseline(DemoBaseline()).eval(), _live_model()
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


def test_handin_command_equals_the_run_eval_v2_path(tmp_path, monkeypatch):
    """scripts/run_predict.py (the hand-in command: staff predict.main, default loader handin_loader) vs the
    run_eval --variant v2 path (predict.build_refiner = build_v2 of the w4_rgb_enrich_color config, loader
    RGBFeatures(base)) on one random-init checkpoint, DemoBaseline as E + H0: equal at every K."""
    monkeypatch.setattr(baseline, "load_official_baseline", baseline.load_official_baseline)  # restore after
    monkeypatch.setattr(run_predict, "load_baseline", lambda path, device: DemoBaseline())
    ckpt, base_file, images = tmp_path / "refiner.safetensors", tmp_path / "base.bin", tmp_path / "images"
    save_file(_live_model().state_dict(), str(ckpt))
    base_file.write_bytes(b"demo")
    images.mkdir()
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 256, (128, 96, 3), dtype=np.uint8)).save(images / "t0.png")
    cfg = screen.make_config("w4_rgb_enrich_color")

    def run(out, **kw):
        run_predict.main(["--checkpoint", str(ckpt), "--baseline", str(base_file), "--input", str(images),
                          "--output", str(tmp_path / out), "--steps", "4", "--save-trace"], **kw)
        return [np.load(tmp_path / out / "trace" / f"k{k}" / "t0.npy") for k in range(5)]

    handin = run("handin")
    v2 = run("v2", loader=lambda path, device: RGBFeatures(DemoBaseline()),
             build=lambda fc: build_v2(fc, cfg["model"], cfg["v2"]))
    for k in range(5):
        np.testing.assert_array_equal(handin[k], v2[k], err_msg=f"K={k}: hand-in command != run_eval v2 path")
    assert not np.array_equal(handin[4], handin[0]), "the refiner left the mask unchanged (vacuous)"
    with pytest.raises(ValueError, match="rgb_readout needs features"):  # without the RGB tile the trained
        run("plain", loader=lambda path, device: DemoBaseline())          # (non-zero) RGB term refuses to run
