"""Control C (non-recurrent unrolled refiner, roadseg/unrolled.py): CPU tests through the staff runner."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from baseline import DemoBaseline  # staff
from make_demo import generate  # staff
from predict import predict_tensor  # staff
from safetensors.torch import save_file
from submission.model import MIDWAY, build_refiner
from submission.refiner import LoopRefiner
from test_run_eval import _demo, demo_loader
from test_train import _Toy

from roadseg import train, unrolled
from roadseg.encoders.dinov2 import H0Head
from roadseg.variants import AvgPoolRefiner
from scripts import paired_bootstrap, run_eval, strata


@pytest.fixture
def setup():
    torch.manual_seed(0)
    model = unrolled.UntiedRefiner(5).eval()
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.05)  # make step effects visible
    return DemoBaseline().eval(), model, torch.rand(1, 3, 128, 128)


def test_prefix_consistency_and_one_core_call_per_step(setup):
    base, model, x = setup
    a, ca = predict_tensor(base, model, x, 2)
    b, cb = predict_tensor(base, model, x, 4)
    assert (ca, cb) == (2, 4) and (len(a), len(b)) == (3, 5)
    for u, v in zip(a, b[:3], strict=True):  # steps 0-2 of K=4 vs the K=2 run
        np.testing.assert_array_equal(u, v)
    assert not np.array_equal(b[1], b[0])  # liveness: the steps do change the output


def test_four_distinct_cores_and_no_shared_core_left():
    model = unrolled.UntiedRefiner(5)
    cores = model.core.cores
    assert len(cores) == unrolled.N_CORES == 4
    ptrs = [{p.data_ptr() for p in c.parameters()} for c in cores]
    assert all(not (ptrs[i] & ptrs[j]) for i in range(4) for j in range(i + 1, 4))
    keys = set(model.state_dict())
    looped = set(LoopRefiner(5).state_dict())
    core_keys = {k for k in looped if k.startswith("core.")}
    assert keys - {k for k in keys if k.startswith("core.cores.")} == looped - core_keys
    assert keys == (looped - core_keys) | {f"core.cores.{t}.{k[5:]}" for t in range(4) for k in core_keys}
    n_core = sum(p.numel() for p in model.core.parameters())
    assert n_core == 4 * sum(p.numel() for p in cores[0].parameters())


def test_shared_modules_start_from_the_main_runs_init():
    """Control C differs from the main run only in the cores: with the same seed, everything outside
    `core.` starts identical (UntiedRefiner builds and discards a shared Core to keep the RNG stream)."""
    torch.manual_seed(7)
    looped = build_refiner(5, MIDWAY).state_dict()  # midway: v1's non-core modules
    torch.manual_seed(7)
    untied = unrolled.UntiedRefiner(5).state_dict()
    shared = {k for k in looped if not k.startswith("core.")}
    assert shared == {k for k in untied if not k.startswith("core.")} and shared
    for k in shared:
        assert torch.equal(looped[k], untied[k]), k


@pytest.mark.parametrize("t", range(4))
def test_step_t_uses_cores_t(setup, t):
    base, model, x = setup
    ref, _ = predict_tensor(base, model, x, 4)
    other = copy.deepcopy(model)
    with torch.no_grad():
        for p in other.core.cores[t].parameters():
            p.zero_()
    got, _ = predict_tensor(base, other, x, 4)
    for k in range(t + 1):  # trace[k] is after k steps: steps before t+1 did not touch cores[t]
        np.testing.assert_array_equal(got[k], ref[k])
    assert not np.array_equal(got[t + 1], ref[t + 1])


def test_fifth_step_raises(setup):
    base, model, x = setup
    with pytest.raises(ValueError, match="K > 4"):
        predict_tensor(base, model, x, 5)


def test_counter_resets_on_initialize(setup):
    base, model, x = setup
    a, _ = predict_tensor(base, model, x, 4)
    b, _ = predict_tensor(base, model, x, 4)  # would raise on its first step without the reset
    for u, v in zip(a, b, strict=True):
        np.testing.assert_array_equal(u, v)


def test_builder_follows_config_files():
    configs = Path(__file__).resolve().parents[1] / "configs"
    main = json.loads((configs / "refiner_v1.json").read_text())
    ctrl = json.loads((configs / "refiner_v1_untied.json").read_text())
    assert type(unrolled.builder(main, 5)()) is LoopRefiner
    assert type(unrolled.builder(ctrl, 5)()) is unrolled.UntiedRefiner


@pytest.mark.parametrize("cfg", [
    {"variant": "untied", "p_k6": 0.1, "step_weights": [1] * 4, "step_weights_k6": [1] * 6},
    {"variant": "untied", "p_k6": 0.0, "step_weights": [1] * 5, "step_weights_k6": [1] * 6},
    {"variant": "bogus", "p_k6": 0.0, "step_weights": [1] * 4, "step_weights_k6": [1] * 6},
])
def test_builder_refuses_unrunnable_configs(cfg):
    with pytest.raises(ValueError):
        unrolled.builder(cfg, 5)


def test_fit_end_to_end_untied(tmp_path):
    cfg = {"seed": 1, "ema_decay": 0.9, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 2, "epochs": 1,
           "warmup_steps": 2, "grad_clip": 1.0, "cldice_iters": 3, "loss_weights": [1.0, 1.0, 0.5],
           "step_weights": [0.2, 0.2, 0.1, 0.5], "step_weights_k6": [1] * 6, "p_k6": 0.0,
           "variant": "untied"}
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    train.fit(cfg, _Toy(), heads, "cpu", tmp_path, unrolled.builder(cfg, 8), max_steps=4)
    st = torch.load(tmp_path / "resume.pt", weights_only=False)
    assert st["step"] == 4
    assert {k.split(".")[2] for k in st["model"] if k.startswith("core.")} == {"0", "1", "2", "3"}
    assert all(torch.isfinite(v).all() for v in st["model"].values() if v.is_floating_point())
    for t in range(4):  # LayerNorm weights start at 1: every core was updated (K=4 reaches all four)
        k = f"core.cores.{t}.norm.weight"
        assert not torch.equal(st["model"][k], torch.ones_like(st["model"][k])), k
    m = unrolled.UntiedRefiner(8)
    m.load_state_dict(st["model"], strict=True)


_MODELS = {"untied": unrolled.UntiedRefiner, "avgpool": AvgPoolRefiner}


def _untied_ckpt(path, variant="untied"):
    torch.manual_seed(0)
    model = _MODELS[variant](5)
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.05)
    save_file(model.state_dict(), str(path))
    return path


@pytest.mark.parametrize("variant", ["untied", "avgpool"])
def test_run_eval_untied_on_demo(tmp_path, variant):
    import predict  # staff
    demo = generate(tmp_path / "demo")
    ckpt = _untied_ckpt(tmp_path / "m.safetensors", variant)
    out = tmp_path / "out"
    rep = run_eval.evaluate_all(ckpt, demo / "model.safetensors", demo / "manifest.json", out,
                                stress_seed=1002, device="cpu", loader=demo_loader, variant=variant)
    ks = run_eval.DEFAULT_KS[variant]
    assert predict.build_refiner is build_refiner  # the patch does not leak past the run
    assert rep["variant"] == variant and "not a submission" in rep["variant_note"]
    assert set(rep["ordinary"]) == {str(k) for k in ks} and rep["official"] is False
    assert sorted(p.name for p in out.glob("pred_k*")) == sorted(f"pred_k{k}" for k in ks)
    assert 0 <= rep["score"] <= 100
    if variant == "untied":
        assert rep["unrolled_code_sha256"] and "variant_code_sha256" not in rep
    else:
        assert rep["variant_code_sha256"] and "unrolled_code_sha256" not in rep
    saved = json.loads((out / "report.json").read_text())
    assert saved["variant"] == variant and set(saved["ordinary"]) == {str(k) for k in ks}
    run4 = json.loads((out / "pred_k4" / "run.json").read_text())
    assert run4["core_parameters"] == sum(p.numel() for p in _MODELS[variant](5).core.parameters())
    assert all(r["core_calls"] == 4 for r in run4["images"])
    # the downstream tools read the dir unchanged
    bs = paired_bootstrap.main(["--eval-dir", str(out), "--manifest", str(demo / "manifest.json"),
                                "--n-boot", "20", "--compare", f"{out}:4"])
    assert bs["comparisons"][0]["point"] == 0.0
    st = strata.main(["--eval-dir", str(out), "--manifest", str(demo / "manifest.json")])
    assert st["ks"] == list(ks)


def test_run_eval_looped_records_variant(tmp_path):
    demo = _demo(tmp_path / "demo")
    rep = run_eval.evaluate_all(demo / "v1.safetensors", demo / "model.safetensors",
                                demo / "manifest.json", tmp_path / "out", stress_seed=1002, device="cpu",
                                ks=(1, 2, 4), loader=demo_loader)
    assert rep["variant"] == "looped" and "variant_note" not in rep


@pytest.mark.parametrize("kwargs", [{"ks": (0, 1, 2, 4, 6)}, {"ablation": "reset-state"}, {"variant": "x"}])
def test_run_eval_untied_refusals_create_no_out_dir(tmp_path, kwargs):
    demo = generate(tmp_path / "demo")
    kw = {"variant": "untied", **kwargs}
    with pytest.raises(ValueError):
        run_eval.evaluate_all(demo / "model.safetensors", demo / "model.safetensors", demo / "manifest.json",
                              tmp_path / "out", stress_seed=1002, device="cpu", loader=demo_loader, **kw)
    assert not (tmp_path / "out").exists()


def test_builder_v2_uses_config():
    cfg = {"variant": "v2", "model": {"d": 96, "depth": 1, "heads": 6, "window": 8, "n_global": 4},
           "v2": {"gate": True}}
    model = unrolled.builder(cfg, 5)()
    assert type(model).__name__ == "V2Refiner" and model.d == 96
    with pytest.raises(ValueError):  # unknown v2 key is refused when the model is built
        unrolled.builder({**cfg, "v2": {"bogus": 1}}, 5)()
