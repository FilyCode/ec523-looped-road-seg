"""Untied-core control for the v2 refiner (roadseg/unrolled.py UntiedV2Refiner), handout comparison 3."""
import copy
import json

import numpy as np
import pytest
import torch
from baseline import DemoBaseline  # staff
from make_demo import generate  # staff
from predict import predict_tensor  # staff
from safetensors.torch import save_file
from test_run_eval import demo_loader

from roadseg import unrolled
from roadseg.v2 import V2Core, V2Options, build_v2
from scripts import run_eval, screen

V2 = {"ffn": "mixffn", "local": "dw7", "rgb_readout": False, "smooth": True}
MODEL = {"d": 48, "depth": 3, "heads": 6, "window": 8, "n_global": 4}
CFG = {"variant": "untied_v2", "model": MODEL, "v2": V2, "step_weights": [0.2, 0.2, 0.1, 0.5],
       "step_weights_k6": [1] * 6, "p_k6": 0.0, "progress": None}


def _model():
    torch.manual_seed(0)
    return unrolled.build_untied_v2(5, MODEL, V2)


@pytest.fixture
def setup():
    model = _model().eval()
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.05)  # make step effects visible
    return DemoBaseline().eval(), model, torch.rand(1, 3, 128, 128)


def test_four_distinct_v2_cores_with_distinct_parameters():
    model = _model()
    cores = model.core.cores
    assert len(cores) == unrolled.N_CORES == 4 and all(type(c) is V2Core for c in cores)
    ptrs = [{p.data_ptr() for p in c.parameters()} for c in cores]
    assert all(not (ptrs[i] & ptrs[j]) for i in range(4) for j in range(i + 1, 4))
    flat = [torch.cat([p.flatten() for p in c.parameters()]) for c in cores]
    assert all(not torch.equal(flat[0], f) for f in flat[1:])  # independent random init, not copies


def test_core_parameter_counts_tied_vs_untied():
    tied = build_v2(5, MODEL, V2)
    untied = _model()
    n_tied, n_untied = (sum(p.numel() for p in m.core.parameters()) for m in (tied, untied))
    assert n_untied == 4 * n_tied
    shared = lambda m: {k for k in m.state_dict() if not k.startswith("core.")}  # noqa: E731
    assert shared(tied) == shared(untied)
    totals = [sum(p.numel() for p in m.parameters()) for m in (tied, untied)]
    print(f"RESULT core_params tied={n_tied} untied={n_untied} total tied={totals[0]} untied={totals[1]} "
          f"(d={MODEL['d']} test size)")


def test_block_default_untied_cores_are_plain_cores():
    from submission.refiner import Core
    assert V2Options().block_default  # mlp, no local, no axial: V2Refiner keeps the plain Core
    m = unrolled.UntiedV2Refiner(5, **MODEL, opts=V2Options())
    assert len(m.core.cores) == 4 and all(type(c) is Core for c in m.core.cores)


def test_prefix_consistency_and_one_core_call_per_step(setup):
    base, model, x = setup
    a, ca = predict_tensor(base, model, x, 2)
    b, cb = predict_tensor(base, model, x, 4)
    assert (ca, cb) == (2, 4) and (len(a), len(b)) == (3, 5)
    for u, v in zip(a, b[:3], strict=True):
        np.testing.assert_array_equal(u, v)
    assert not np.array_equal(b[1], b[0])  # liveness: the steps change the output


@pytest.mark.parametrize("t", range(4))
def test_step_t_uses_cores_t(setup, t):
    base, model, x = setup
    ref, _ = predict_tensor(base, model, x, 4)
    other = copy.deepcopy(model)
    with torch.no_grad():
        for p in other.core.cores[t].parameters():
            p.zero_()
    got, _ = predict_tensor(base, other, x, 4)
    for k in range(t + 1):  # trace[k] is after k steps: steps before t+1 never ran cores[t]
        np.testing.assert_array_equal(got[k], ref[k])
    assert not np.array_equal(got[t + 1], ref[t + 1])


def test_fifth_step_raises(setup):
    base, model, x = setup
    with pytest.raises(ValueError, match="K > 4"):
        predict_tensor(base, model, x, 5)


def test_counter_resets_on_initialize(setup):
    base, model, x = setup
    a, _ = predict_tensor(base, model, x, 4)
    b, _ = predict_tensor(base, model, x, 4)  # raises on its first step without the reset
    for u, v in zip(a, b, strict=True):
        np.testing.assert_array_equal(u, v)


def test_builder_accepts_the_runnable_config():
    assert type(unrolled.builder(CFG, 5)()) is unrolled.UntiedV2Refiner


@pytest.mark.parametrize("over, reason", [
    ({"step_weights": [1] * 5}, "5-step"),
    ({"p_k6": 0.1}, "6-step"),
    ({"progress": {"m": 16, "alpha": 0.5, "window": 4}}, "progress loss draws up to 16"),
])
def test_builder_refuses_each_overlong_config(over, reason):
    unrolled.builder(CFG, 5)  # the unchanged config passes, so only `over` can cause the refusal
    with pytest.raises(ValueError, match=reason):
        unrolled.builder({**CFG, **over}, 5)


def test_arm_differs_from_the_frozen_recipe_only_in_name_variant_progress_and_p_k6():
    base = screen.make_config("w9_tversky_lr5e4_hole2")
    arm = screen.make_config("w11_untied_tversky_lr5e4_hole2")
    differing = {k for k in set(base) | set(arm) if base.get(k) != arm.get(k)}
    assert differing == {"name", "variant", "progress", "p_k6"}
    assert (arm["variant"], arm["progress"], arm["p_k6"]) == ("untied_v2", None, 0)
    assert base["variant"] == "v2" and base["progress"] and base["p_k6"] > 0  # the fields really differ
    assert screen.KINDS5E["w11_untied_tversky_lr5e4_hole2"] == "diagnostic"
    unrolled.builder(arm, 5)  # the arm's own config passes the builder's over-long refusal


def _ckpt(tmp_path):
    path = tmp_path / "m.safetensors"
    save_file(_model().state_dict(), str(path))
    run = tmp_path / "train_run.json"
    run.write_text('{"config": ' + json.dumps({"model": MODEL, "v2": V2}) + "}")
    return path, run


def test_run_eval_untied_v2_on_demo(tmp_path):
    demo = generate(tmp_path / "demo")
    ckpt, run = _ckpt(tmp_path)
    rep = run_eval.evaluate_all(ckpt, demo / "model.safetensors", demo / "manifest.json", tmp_path / "out",
                                stress_seed=1002, device="cpu", loader=demo_loader, variant="untied_v2",
                                train_run=str(run))
    assert set(rep["ordinary"]) == {"0", "1", "2", "4"} and "not a submission" in rep["variant_note"]
    assert rep["unrolled_code_sha256"] and rep["v2_options"] == V2


@pytest.mark.parametrize("kwargs, why", [
    ({"ks": (0, 1, 2, 4, 6)}, "K must be <= 4"),
    ({"stress_ks": (6,)}, "K must be <= 4"),
    ({"ablation": "reset-state"}, "reset-state"),
    ({"train_run": None}, "needs train_run"),
])
def test_run_eval_untied_v2_refusals_create_no_out_dir(tmp_path, kwargs, why):
    demo = generate(tmp_path / "demo")
    ckpt, run = _ckpt(tmp_path)
    kw = {"variant": "untied_v2", "train_run": str(run), **kwargs}
    with pytest.raises(ValueError, match=why):
        run_eval.evaluate_all(ckpt, demo / "model.safetensors", demo / "manifest.json", tmp_path / "out",
                              stress_seed=1002, device="cpu", loader=demo_loader, **kw)
    assert not (tmp_path / "out").exists()
