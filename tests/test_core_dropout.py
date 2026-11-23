"""Arm cdrop: training-only residual dropout in the shared core (roadseg/core_dropout.py,
scripts/train_refiner_dropout.py, scripts/cdrop.py). The hooks sit on the residual sub-layer outputs only and
apply dropout there in training mode; the state dict and the eval-mode outputs are the plain model's, bit for
bit, also through the staff runner (prefix consistency, one core call per step); every core call draws fresh
masks; p = 0 is the plain builder itself; the wrapper reaches the builder train_refiner calls and refuses a
dropout --resume; the config / check / verdict arithmetic of scripts/cdrop.py."""
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from baseline import DemoBaseline  # staff
from predict import predict_tensor  # staff
from submission.refiner import LoopRefiner
from submission.v2 import RGBFeatures

from roadseg import core_dropout, paths, unrolled
from roadseg.v2 import build_v2
from scripts import cdrop, screen

SMALL = {"d": 48, "depth": 2, "heads": 6, "window": 8, "n_global": 4}
RECIPE_V2 = {"ffn": "mixffn", "local": "dw7", "smooth": True}  # the current recipe's v2 options
REPO = Path(__file__).resolve().parents[1]
CONTROL = paths.TEAM / "runs" / "v2s_w4_rgb_enrich_color_s11"


def _model(v2=RECIPE_V2, c=8, seed=0):
    """A small v2 refiner whose zero-init output layers are randomised, so every site carries signal."""
    torch.manual_seed(seed)
    m = build_v2(c, SMALL, v2)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if (name.endswith("weight") and (p == 0).all()) or name.startswith("readout"):
                p.normal_(0, 0.05)
    return m


def _inputs(c, h=6, w=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, c, h, w, generator=g), torch.randn(1, 1, 16 * h, 16 * w, generator=g) * 3


def _trace(model, f, y0, k):
    out = []
    with torch.no_grad():
        z, y = model.initialize(f, y0), y0
        for _ in range(k):
            z, y = model.step(f, z, y)
            out.append((z, y))
    return out


def test_sites_are_the_residual_branch_outputs_of_every_block():
    names = [n for n, _ in core_dropout.site_modules(build_v2(8, SMALL, RECIPE_V2))]
    assert names == [f"core.blocks.{i}.{s}" for i in (0, 1) for s in ("local.out", "proj", "mlp")]
    plain = LoopRefiner(8, d=48, depth=2, heads=6)
    assert [n for n, _ in core_dropout.site_modules(plain)] == [f"core.blocks.{i}.{s}" for i in (0, 1)
                                                                 for s in ("proj", "mlp")]
    axial = [n for n, _ in core_dropout.site_modules(build_v2(8, SMALL, {"axial": True}))]
    assert sum(n.endswith(".projc") for n in axial) == 1  # the one axial block's column attention


def test_state_dict_is_the_plain_models():
    plain, hooked = _model(), _model()
    core_dropout.attach(hooked, 0.3)
    a, b = plain.state_dict(), hooked.state_dict()
    assert list(a) == list(b)
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("training", [True, False])
def test_each_hook_drops_its_branch_in_training_and_passes_it_through_in_eval(training):
    """A spy hook registered after the dropout hook sees the site's output; module.forward on the same input
    (hooks bypassed) is the raw branch. Training: about p of it zeroed, the rest scaled by 1/(1-p);
    eval: raw."""
    p, model = 0.5, _model()
    core_dropout.attach(model, p)
    seen = []

    def spy(module, args, out):
        seen.append((module.forward(*args), out))
    for _, m in core_dropout.site_modules(model):
        m.register_forward_hook(spy)
    f, y0 = _inputs(8)
    model.train(training)
    with torch.no_grad():
        model.step(f, model.initialize(f, y0), y0)
    assert len(seen) == 6  # 2 blocks x 3 sites, one core call
    for raw, out in seen:
        if not training:
            assert torch.equal(out, raw)
            continue
        dropped = (out == 0) & (raw != 0)
        assert 0.4 < dropped.float().mean() < 0.6
        kept = ~dropped & (raw != 0)
        torch.testing.assert_close(out[kept], raw[kept] / (1 - p))


def test_eval_mode_is_the_plain_model_bit_for_bit():
    plain, hooked = _model().eval(), _model().eval()
    core_dropout.attach(hooked, 0.5)
    f, y0 = _inputs(8)
    for (za, ya), (zb, yb) in zip(_trace(plain, f, y0, 4), _trace(hooked, f, y0, 4), strict=True):
        assert torch.equal(za, zb) and torch.equal(ya, yb)


def test_staff_runner_prefix_consistency_and_one_core_call_with_hooks():
    base = RGBFeatures(DemoBaseline()).eval()
    plain = _model({**RECIPE_V2, "rgb_readout": True}, c=base.feature_channels).eval()
    hooked = _model({**RECIPE_V2, "rgb_readout": True}, c=base.feature_channels).eval()
    core_dropout.attach(hooked, 0.5)
    image = torch.rand(1, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    t4, calls4 = predict_tensor(base, hooked, image, 4)  # raises unless one core call per step
    t2, calls2 = predict_tensor(base, hooked, image, 2)
    ref, _ = predict_tensor(base, plain, image, 4)
    assert (calls4, calls2) == (4, 2)
    for k in range(3):
        assert np.array_equal(t4[k], t2[k]), f"step {k} of K=4 differs from the K=2 run"
    assert all(np.array_equal(a, b) for a, b in zip(t4, ref, strict=True)), "hooks changed eval output"
    assert not np.array_equal(t4[1], t4[0]), "the refiner did nothing: the checks would be vacuous"


def test_training_mode_draws_fresh_masks_at_every_core_call():
    model = _model().train()
    x = torch.randn(1, 6 * 5 + 4, 48, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        same = model.core(x, 30, (6, 5)), model.core(x, 30, (6, 5))
        assert torch.equal(*same)  # no hooks: deterministic
        core_dropout.attach(model, 0.1)
        assert not torch.equal(model.core(x, 30, (6, 5)), model.core(x, 30, (6, 5)))


def test_wrap_returns_the_plain_builder_unless_p_is_positive():
    def build():
        return _model()
    assert core_dropout.wrap(build, {}) is build
    assert core_dropout.wrap(build, {"core_dropout": {"p": 0}}) is build
    model = core_dropout.wrap(build, {"core_dropout": {"p": 0.1}})()
    assert all(len(m._forward_hooks) == 1 for _, m in core_dropout.site_modules(model))


@pytest.mark.parametrize("spec", [{"p": 1.0}, {"p": -0.1}, {"p": True}, {"p": "0.1"}, 0.1,
                                  {"p": 0.1, "q": 1}, {}])
def test_parse_rejects_anything_but_p_in_unit_interval(spec):
    with pytest.raises(ValueError, match="core_dropout"):
        core_dropout.parse({"core_dropout": spec})


def test_untied_variant_is_refused():
    with pytest.raises(ValueError, match="no `blocks`"):
        core_dropout.attach(unrolled.UntiedRefiner(8, d=48, depth=1, heads=6), 0.1)


@pytest.fixture
def wrapper(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))  # script-style imports: _bootstrap, train_refiner
    for mod in ("train_refiner_dropout", "train_refiner"):
        monkeypatch.delitem(sys.modules, mod, raising=False)
    import train_refiner_dropout
    return train_refiner_dropout


def test_wrapper_hooks_the_model_train_refiner_builds_and_restores_builder(wrapper, monkeypatch, tmp_path):
    # train_refiner builds through the module attribute, which is what the wrapper replaces
    assert "unrolled.builder(cfg" in inspect.getsource(wrapper.train_refiner.main)
    cfg = {"variant": "v2", "model": SMALL, "v2": RECIPE_V2, "core_dropout": {"p": 0.2}}
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    plain, seen = unrolled.builder, {}
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(tmp_path / "c.json"), "--name", "r"])
    monkeypatch.setattr(wrapper.train_refiner, "main",
                        lambda: seen.setdefault("model", unrolled.builder(cfg, 8)()))
    wrapper.main()
    assert unrolled.builder is plain
    assert all(len(m._forward_hooks) == 1 for _, m in core_dropout.site_modules(seen["model"]))


def test_wrapper_refuses_resume_with_dropout(wrapper, tmp_path):
    for p in (0.1, 0.0):
        (tmp_path / f"{p}.json").write_text(json.dumps({"core_dropout": {"p": p}}))
    with pytest.raises(SystemExit, match="refusing --resume"):
        wrapper.check_args(["--config", str(tmp_path / "0.1.json"), "--name", "r", "--resume"])
    assert wrapper.check_args(["--config", str(tmp_path / "0.0.json"), "--name", "r", "--resume"]) == 0.0
    assert wrapper.check_args(["--config", str(tmp_path / "0.1.json"), "--name", "r"]) == 0.1


def test_make_config_changes_only_the_keys_it_sets():
    ctl = {"seed": 11, "epochs": 30, "name": "ref", "overfit": 0, "max_steps": 0, "encoder": "e",
           "baseline_sha256": "s"}
    cfg = cdrop.make_config(ctl, 0.1, "arm", val_every=1)
    assert cdrop.config_diff({k: v for k, v in ctl.items() if k not in cdrop.RUN_ONLY_KEYS}, cfg) == {
        "name": ("ref", "arm"), "core_dropout": (None, {"p": 0.1}), "val_every": (None, 1)}
    with pytest.raises(ValueError, match="already sets core_dropout"):
        cdrop.make_config(cfg, 0.1, "x")


@pytest.mark.skipif(not (CONTROL / "run.json").exists(), reason="needs the team runs folder")
@pytest.mark.parametrize("name,p", [("w4_rgb_enrich_color_cdrop10", 0.1),
                                    ("w4_rgb_enrich_color_cdrop30", 0.3),
                                    ("w4_rgb_enrich_color_cdrop50", 0.5),
                                    ("w4_rgb_enrich_color_cdrop30_rerun", 0.3)])
def test_committed_config_is_the_control_plus_dropout_and_validation(name, p):
    committed = json.loads((REPO / "configs" / f"{name}.json").read_text())
    control = json.loads((CONTROL / "run.json").read_text())["config"]
    assert committed == cdrop.make_config(control, p, name, val_every=1)


def test_margin_is_the_screens():
    assert cdrop.MARGIN == screen.margin()


def _run_dir(root, name, cfg, log):
    d = root / name
    d.mkdir()
    rec = {"config": cfg, "segments": [{"git_head": "h"}], "gpu_hours": 0.1}
    (d / "run.json").write_text(json.dumps(rec))
    (d / "loss_log.json").write_text(json.dumps([{"step": s, "k": k, "loss": x} for s, k, x in log]))
    return d


CTL_LOG = [(0, 4, 2.0), (50, 4, 5.0), (100, 6, 2.5), (150, 4, 3.0)]


@pytest.mark.parametrize("case,ok", [
    ("pass", True),
    ("p0_late_noise", True),  # GPU noise after the early steps is reported, not judged (check 8755570)
    ("k", False),
    ("p0_step0", False),
    ("p0_step50", False),  # any difference in the early steps fails: bit for bit
    ("no_step0_effect", False),  # differs later only: not evidence that the hooks change the forward
    ("no_effect", False),
    ("short", False),  # fewer logged steps than EARLY_STEPS
    ("cfg", False),
])
def test_check_conditions(tmp_path, case, ok):
    base = {"seed": 11, "lr": 3e-4, "name": "ref"}
    ctl = _run_dir(tmp_path, "ctl", base, CTL_LOG)
    p0_log = list(CTL_LOG[:2]) + [(s, k, x * (1 + 1e-5)) for s, k, x in CTL_LOG[2:]]
    pd_log = [(0, 4, 2.0002), (50, 4, 5.5), (100, 6, 2.6), (150, 4, 3.1)]
    if case == "p0_late_noise":
        p0_log[3] = (150, 4, 3.0 * (1 + 4e-3))
    if case == "k":
        pd_log[2] = (100, 4, 2.6)
    if case == "p0_step0":
        p0_log[0] = (0, 4, 2.0 * (1 + 1e-7))
    if case == "p0_step50":
        p0_log[1] = (50, 4, 5.0 * (1 + 1e-7))
    if case == "no_step0_effect":
        pd_log[0] = CTL_LOG[0]
    if case == "no_effect":
        pd_log = list(CTL_LOG)
    if case == "short":
        p0_log, pd_log = p0_log[:1], pd_log[:1]
    p0_cfg = {**base, "name": "c0", "core_dropout": {"p": 0.0}, "stop_epoch": 1}
    pd_cfg = {**base, "name": "c1", "core_dropout": {"p": 0.1}, "stop_epoch": 1,
              **({"lr": 1e-3} if case == "cfg" else {})}
    res = cdrop.check(ctl, _run_dir(tmp_path, "p0", p0_cfg, p0_log), _run_dir(tmp_path, "pd", pd_cfg, pd_log))
    assert res["pass"] is ok
    if case == "pass":
        assert res["p0"]["early_steps"] == [0, 50] and res["p0"]["early_rel_loss_diff"] == [0.0, 0.0]
        assert res["pdrop"]["step0_rel_loss_diff"] == pytest.approx(1e-4)
        assert res["p0"]["max_rel_loss_diff"] == pytest.approx(1e-5)  # report only
    if case == "p0_late_noise":
        assert res["p0"]["max_rel_loss_diff"] == pytest.approx(4e-3)


def _report(score, q):
    return {"score": score, "ordinary": {str(k): {"overall": {"quality": v}} for k, v in q.items()}}


def test_seed_row_and_decision_rules():
    row = cdrop.seed_row(_report(52.0, {1: 0.50, 4: 0.52, 8: 0.515}),
                         _report(51.7, {1: 0.51, 4: 0.52, 8: 0.51}))
    assert row["d_s"] == pytest.approx(0.3)
    assert row["arm_G"] == pytest.approx(0.02) and row["d_G"] == pytest.approx(0.01)
    assert row["arm_A8_minus_A4"] == pytest.approx(-0.005)
    ref = {11: 51.7, 12: 51.6, 13: 51.7}  # mean 51.666..., threshold 51.416...

    def rows(*ds):
        return {s: {"arm_score": ref[s] + d, "d_s": d, "d_G": 0.0}
                for s, d in zip(cdrop.SEEDS, ds, strict=True)}
    s11 = cdrop.decide({11: rows(-0.2, 0, 0)[11]}, ref)
    assert s11["promotion_threshold"] == pytest.approx(51.4166667)
    assert (s11["s11_promoted"], s11["verdict"]) == (True, "incomplete")
    s11_low = cdrop.decide({11: rows(-0.3, 0, 0)[11]}, ref)
    assert (s11_low["s11_promoted"], s11_low["verdict"]) == (False, "dropped at s11")
    # seeds 12 and 13 run before the gate: the gate still decides, the three-seed rule is report only
    out_of_order = cdrop.decide(rows(-0.3, 0.4, 0.4), ref)
    assert (out_of_order["verdict"], out_of_order["three_seed_rule"]) == ("dropped at s11",
                                                                          "removable (not worse, no gain)")
    assert cdrop.decide(rows(0.1, 0.2, 0.05), ref)["verdict"] == "not excluded"
    assert cdrop.decide(rows(0.1, -0.3, -0.1), ref)["verdict"] == "removable (not worse, no gain)"
    assert cdrop.decide(rows(0.3, 0.2, -0.6), ref)["verdict"] == "fails"
    assert cdrop.decide(rows(-0.2, -0.5, -0.4), ref)["verdict"] == "fails"  # promoted, mean below -0.25
    all_low = cdrop.decide(rows(-0.3, -0.3, -0.3), ref)  # seed 11 below the bar: the gate decides
    assert (all_low["verdict"], all_low["three_seed_rule"]) == ("dropped at s11", "fails")


def test_curve_compares_common_epochs_and_finds_the_best():
    arm = [{"epoch": e, "a_k4": a} for e, a in ((1, 0.40), (2, 0.50), (3, 0.50), (4, 0.49))]
    ref = [{"epoch": e, "a_k4": a} for e, a in ((1, 0.45), (2, 0.48))]
    c = cdrop.curve(arm, ref)
    assert c["diff_by_epoch"] == pytest.approx({1: -0.05, 2: 0.02})
    assert (c["arm_best_epoch"], c["ref_best_epoch"], c["arm_last_epoch"]) == (2, 2, 4)
    assert c["arm_last_minus_best"] == pytest.approx(-0.01)
    # no train_loss logged
    assert (c["train_loss_diff_by_epoch"], c["train_loss_epochs_above_ref"]) == ({}, 0)


def test_curve_training_loss_on_common_epochs():
    arm = [{"epoch": e, "a_k4": 0.5, "train_loss": t} for e, t in ((1, 3.0), (2, 2.0), (3, 1.5))]
    ref = [{"epoch": e, "a_k4": 0.5, "train_loss": t} for e, t in ((1, 2.9), (2, 2.1))]
    c = cdrop.curve(arm, ref)
    assert c["train_loss_diff_by_epoch"] == pytest.approx({1: 0.1, 2: -0.1})
    assert c["train_loss_epochs_above_ref"] == 1


def _full_report(q, stress4, domains=None):
    """A report with the ordinary K qualities q, the stress K4 quality and the staff leaderboard score."""
    from metrics import leaderboard_score  # staff
    ordinary = {str(k): {"overall": {"quality": v}} for k, v in q.items()}
    for dom, dq in (domains or {}).items():
        for k, v in dq.items():
            ordinary[str(k)].setdefault("by_domain", {})[dom] = {"quality": v}
    return {"score": leaderboard_score(q[1], q[2], q[4], stress4), "ordinary": ordinary,
            "stress_by_k": {"4": {"overall": {"quality": stress4}}}}


def test_score_parts_follow_the_staff_weights_and_sum_to_d_s():
    arm = _full_report({1: 0.51, 2: 0.52, 4: 0.519, 8: 0.511}, 0.515)
    ref = _full_report({1: 0.508, 2: 0.516, 4: 0.521, 8: 0.513}, 0.517)
    row = cdrop.seed_row(arm, ref)
    parts = row["d_s_parts"]
    assert parts == pytest.approx({"A1": 0.04, "A2": 0.08, "A4": -0.08, "stress_A4": -0.04})
    assert sum(parts.values()) == pytest.approx(row["d_s"])
    assert cdrop.score_parts(_report(1.0, {1: 0.5}), ref) is None  # a report without the components


def test_domain_diffs_per_domain_and_k_where_both_have_them():
    arm = _full_report({1: 0.5, 2: 0.5, 4: 0.5}, 0.5, {"urban": {1: 0.56, 4: 0.57}, "rural": {4: 0.42}})
    ref = _full_report({1: 0.5, 2: 0.5, 4: 0.5}, 0.5, {"urban": {1: 0.55, 4: 0.575}})
    d = cdrop.domain_diffs(arm, ref)
    assert list(d) == ["urban"] and d["urban"] == pytest.approx({1: 0.01, 4: -0.005})
    assert cdrop.seed_row(arm, ref)["d_A_by_domain"] == d
