"""Wave-5 loss-mix options (owner 2026-11-11): lovasz_last, label_smoothing, logit_ceiling, the w5l_* arms,
and the logit flip probe's binning and guard (scripts/logit_flip_probe.py). Each option absent must leave
training bit for bit as before (the pinned loss/gradient check is in tests/test_w5e_empty.py, OFF dict)."""
import json
import math
from pathlib import Path

import pytest
import torch
from submission.model import build_refiner

from roadseg import losses, train
from scripts import logit_flip_probe as probe
from scripts import screen
from tests.test_w5e_empty import _forward_backward

CFG_DIR = Path("/projectnb/ec523kb/students/phitro/team_shared/runs/screen/cfg")
V1 = json.loads((screen.REPO / "configs" / "refiner_v1.json").read_text())
LW = (1.0, 1.0, 0.5)


def _batch():
    lab = torch.ones(2, 64, 64, dtype=torch.uint8)  # 4 x 4 features x stride 16
    lab[:, 60:, :4] = 0
    lab[1, 10:14, :] = 3
    gt, valid = losses.targets(lab)
    return gt, valid


def _unroll(cfg, weights, spy_step=None, monkeypatch=None):
    torch.manual_seed(0)
    model = build_refiner(8).train()
    model.readout.weight.data.normal_(0, 0.05)
    gt, valid = _batch()
    f = torch.rand(2, 8, 4, 4, generator=torch.Generator().manual_seed(3))
    y0 = torch.zeros(2, 1, 64, 64)
    parts = {}
    loss = train.unroll_loss(model, f, y0, gt, valid, weights, 3, list(LW), config=cfg, parts=parts)
    return loss, parts


# --- lovasz_last --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("weights,last", [([0.2, 0.2, 0.1, 0.5], 3), ([0.5, 0.5], 1), ([0.2, 0.0, 0.8], 2),
                                          ([0.3, 0.7, 0.0], 1), ([1.0], 0)])
def test_lovasz_last_puts_the_lovasz_term_on_the_last_weighted_step_only(monkeypatch, weights, last):
    seen = []
    orig = train.step_loss

    def spy(y, gt, valid, iters, w, **kw):
        seen.append(w[1])
        return orig(y, gt, valid, iters, w, **kw)

    monkeypatch.setattr(train, "step_loss", spy)
    _unroll({"lovasz_last": True}, weights)
    active = [i for i, w in enumerate(weights) if w]
    assert len(seen) == len(active), "step_loss was not called once per weighted step"
    assert [lw != 0 for lw in seen] == [i == last for i in active], (seen, last)
    assert seen[-1] == LW[1], "the last step lost its Lovasz weight"


def test_lovasz_hinge_is_not_evaluated_on_steps_without_lovasz_weight(monkeypatch):
    calls = []
    orig = losses.lovasz_hinge
    monkeypatch.setattr(losses, "lovasz_hinge", lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
    _unroll({"lovasz_last": True}, [0.2, 0.2, 0.1, 0.5])
    assert len(calls) == 1, f"Lovasz ran on {len(calls)} steps, expected only the last"
    calls.clear()
    _unroll({}, [0.2, 0.2, 0.1, 0.5])
    assert len(calls) == 4, "default unroll must keep Lovasz on every step"


def test_lovasz_last_changes_the_loss_only_through_the_earlier_steps():
    both, _ = _unroll({"lovasz_last": True}, [0.2, 0.2, 0.1, 0.5])
    base, _ = _unroll({}, [0.2, 0.2, 0.1, 0.5])
    one, _ = _unroll({"lovasz_last": True}, [1.0])
    plain_one, _ = _unroll({}, [1.0])
    assert both.item() < base.item() and torch.equal(one, plain_one), (both.item(), base.item())


def test_zero_lovasz_weight_in_step_loss_equals_the_formula_without_the_hinge():
    gt, valid = _batch()
    x = torch.randn(2, 1, 64, 64, generator=torch.Generator().manual_seed(1))
    want = losses.masked_bce(x, gt, valid) + 0.5 * losses.soft_cldice(x, gt, valid, 3)
    assert torch.allclose(losses.step_loss(x, gt, valid, 3, (1.0, 0.0, 0.5)), want, rtol=1e-6, atol=0)


# --- label_smoothing ----------------------------------------------------------------------------------------

def test_label_smoothing_targets_are_eps_half_and_one_minus_eps_half():
    gt = torch.tensor([[[[0.0, 1.0]]]])
    valid = torch.ones_like(gt, dtype=torch.bool)
    x = torch.tensor([[[[0.7, -1.3]]]])
    eps = 0.1
    got = losses.masked_bce(x, gt, valid, smoothing=eps)
    t = torch.tensor([[[[0.05, 0.95]]]])  # eps/2 and 1 - eps/2, written out
    want = -(t * torch.log(torch.sigmoid(x)) + (1 - t) * torch.log(1 - torch.sigmoid(x))).sum() / 2
    assert torch.allclose(got, want, rtol=1e-6, atol=0)
    assert not torch.allclose(got, losses.masked_bce(x, gt, valid)), "smoothing 0.1 changed nothing"


def test_label_smoothing_moves_the_bce_minimum_to_a_finite_logit():
    gt, valid = _batch()
    gt, n = torch.ones_like(gt), float(valid.sum())  # all road; the loss is a mean over n valid pixels
    optimum = math.log(0.99 / 0.01)  # target 1 - eps/2 = 0.99 for eps 0.02
    x = torch.full_like(gt, optimum).requires_grad_(True)
    losses.masked_bce(x, gt, valid, smoothing=0.02).backward()
    assert x.grad.abs().max() * n < 1e-4, f"smoothed BCE is not stationary at logit {optimum:.2f}"
    x = torch.full_like(gt, optimum).requires_grad_(True)
    losses.masked_bce(x, gt, valid).backward()
    assert x.grad.abs().max() * n > 5e-3, "unsmoothed BCE should still push the same logit up"


def test_label_smoothing_reaches_the_unroll_loss():
    a, _ = _unroll({"label_smoothing": 0.05}, [0.5, 0.5])
    b, _ = _unroll({}, [0.5, 0.5])
    assert a.item() != b.item()


# --- logit_ceiling ------------------------------------------------------------------------------------------

def test_ceiling_loss_is_zero_inside_the_ceiling_and_quadratic_beyond_it():
    _, valid = _batch()
    x = torch.empty(2, 1, 64, 64).uniform_(-6.0, 6.0, generator=torch.Generator().manual_seed(0))
    x.requires_grad_(True)
    loss = losses.ceiling_loss(x, valid, 6.0)
    loss.backward()
    assert loss.item() == 0 and x.grad.abs().sum() == 0
    y = torch.zeros(2, 1, 64, 64)
    y[0, 0, 0, 0], y[1, 0, 0, 1] = 8.0, -9.0  # pixels (0,0), (0,1) are valid in both images
    assert losses.ceiling_loss(y, valid, 6.0).item() == pytest.approx((4.0 + 9.0) / int(valid.sum()))
    y[0, 0, 62, 1] = 50.0  # an ignore pixel (label 0) must not count
    assert losses.ceiling_loss(y, valid, 6.0).item() == pytest.approx((4.0 + 9.0) / int(valid.sum()))


def test_logit_ceiling_acts_on_the_steps_before_the_last_only(monkeypatch):
    seen = []
    orig = train.ceiling_loss
    monkeypatch.setattr(train, "ceiling_loss", lambda y, valid, c: (seen.append(c), orig(y, valid, c))[1])
    _, parts = _unroll({"logit_ceiling": {"lam": 1.0, "c": 0.0001}}, [0.2, 0.2, 0.1, 0.5])
    assert seen == [0.0001] * 3, "expected the ceiling on steps 0..2 of 4"
    assert parts["ceiling"] > 0
    seen.clear()
    _, parts = _unroll({"logit_ceiling": {"lam": 1.0, "c": 0.0001}}, [1.0])
    assert seen == [] and "ceiling" not in parts, "a one-step unroll has no step before the last"


# --- defaults and validation --------------------------------------------------------------------------------

@pytest.mark.parametrize("extra", [{"lovasz_last": True}, {"label_smoothing": 0.05},
                                   {"logit_ceiling": {"lam": 1.0, "c": 0.01}}])
def test_each_option_changes_the_forward_backward_result(extra):
    rk = {"random_k": {"kmax": 3}}  # K in 1..3; a K=1 draw is unchanged
    base, got = _forward_backward(rk), _forward_backward({**rk, **extra})
    assert base != got, f"{extra} left loss and gradient unchanged"


def test_all_three_options_train_through_progress_and_grad_accum_and_smoothing_reaches_l_prog():
    base = {"progress": {"m": 3, "alpha": 0.5}, "grad_accum": 2}
    parts = {}
    loss, _, grad = _forward_backward({**base, "lovasz_last": True, "label_smoothing": 0.02,
                                       "logit_ceiling": {"lam": 0.01, "c": 6.0}}, parts=parts)
    assert math.isfinite(loss) and grad > 0 and "progress" in parts, (loss, grad, parts)
    lprog_only = {**base, "progress": {"m": 3, "alpha": 1.0}}  # the unroll part has weight 0
    smoothed = _forward_backward({**lprog_only, "label_smoothing": 0.02})
    assert smoothed != _forward_backward(lprog_only), "label_smoothing did not reach the progress path"


@pytest.mark.parametrize("extra,msg", [
    ({"lovasz_last": 1}, "lovasz_last"), ({"label_smoothing": 1.0}, "label_smoothing"),
    ({"label_smoothing": -0.1}, "label_smoothing"), ({"label_smoothing": True}, "label_smoothing"),
    ({"logit_ceiling": {"lam": 0.01}}, "missing"), ({"logit_ceiling": {"lam": 0.01, "c": 0}}, "c > 0"),
    ({"logit_ceiling": {"lam": -1, "c": 6}}, "lam >= 0"),
    ({"logit_ceiling": {"lam": 1, "c": 6, "x": 1}}, "unknown")])
def test_check_signals_refuses_bad_loss_mix_values(extra, msg):
    with pytest.raises(ValueError, match=msg):
        train.check_signals({**V1, **extra})


def test_w5l_arm_values_and_controls():
    c = screen.make_config
    assert c(screen.W5E_REF)["loss_weights"] == [1.0, 1.0, 0.5]
    assert c("w5l_lovasz03")["loss_weights"] == [1.0, 0.3, 0.5]
    assert c("w5l_lovasz_last")["lovasz_last"] is True
    assert c("w5l_ls02")["label_smoothing"] == 0.02
    assert c("w5l_ceil6")["logit_ceiling"] == {"lam": 0.01, "c": 6.0}
    assert c("w5l_ceil6")["progress"]["alpha"] == 0.5  # the recipe's progress term is untouched


def test_make_configs_and_manifest_for_the_two_submitted_w5l_arms(tmp_path):
    arms = ["w5e_ref", "w5e_placebo_draw", "w5e_placebo_param", "w5l_lovasz03", "w5l_lovasz_last"]
    assert screen.main(["make-configs", "--out", str(tmp_path), "--arms", ",".join(arms)]) == 0
    rows = screen.manifest_rows(tmp_path, [11, 12, 13], arms=arms)
    assert len(rows) == 15 and {r["arm"] for r in rows} == set(arms)


@pytest.mark.skipif(not CFG_DIR.is_dir(), reason="SCC team config directory not present")
def test_existing_screen_configs_are_byte_identical_to_make_config_output():
    files = sorted(CFG_DIR.glob("*.json"))
    live = [f for f in files if f.stem in screen.ALL_ARMS]
    assert len(live) > 100, f"only {len(live)} of {len(files)} files in {CFG_DIR} are arms: wrong directory?"
    bad = [f.name for f in live if f.read_text() != screen._dump(screen.make_config(f.stem))]
    assert not bad, f"make_config output differs from the config files a manifest may reference: {bad}"


# --- logit flip probe ---------------------------------------------------------------------------------------

def _synthetic_tile():
    """One row of 20 pixels: road (label 3) FN / TP, non-road (label 1) FP / TN, and label 0 pixels."""
    fn = [-0.5, -1.0, -3.99, -4.0, -7.99, -8.0, -20.0]  # bins [0,1) [1,4) [1,4) [4,8) [4,8) [8,inf) [8,inf)
    tp = [0.3, 1.5, 5.0]
    fp = [0.0, 0.99, 4.5, 9.0]  # logit 0 gives prob 0.5, which the staff mask calls road
    tn = [-2.0, -7.0, -30.0]
    ign = [50.0, -50.0, 9.0]
    labels = [3] * (len(fn) + len(tp)) + [1] * (len(fp) + len(tn)) + [0] * len(ign)
    logits = torch.tensor([*fn, *tp, *fp, *tn, *ign])
    return logits.numpy(), logits.sigmoid().numpy(), torch.tensor(labels).numpy()


def test_probe_bins_fn_and_fp_pixels_by_absolute_logit_and_ignores_label_zero():
    c = probe.tile_counts(*_synthetic_tile())
    assert c["fn"].tolist() == [1, 2, 2, 2], "FN counts per |logit| bin [0,1) [1,4) [4,8) [8,inf)"
    assert c["fp"].tolist() == [2, 0, 1, 1], "FP counts per |logit| bin"
    assert int(c["tp"].sum()) == 3 and int(c["tn"].sum()) == 3, "label-0 pixels leaked into TP / TN"


def test_probe_medians_come_from_the_tp_and_tn_pixels_and_an_empty_set_has_none():
    acc = probe.empty_acc()
    probe.add_acc(acc, probe.tile_counts(*_synthetic_tile()))
    probe.add_acc(acc, probe.tile_counts(*_synthetic_tile()))  # two identical tiles: medians unchanged
    out = probe.summarize_acc(acc)
    assert out["tp_median_abs_logit"] == pytest.approx(1.5, abs=0.011)
    assert out["tn_median_abs_logit"] == pytest.approx(7.0, abs=0.011)
    assert out["n_fn"] == 14 and out["fn_frac"][3] == pytest.approx(2 / 7)
    empty = probe.summarize_acc(probe.empty_acc())
    assert empty["tp_median_abs_logit"] is None and empty["fn_frac"] is None


def _counts_for_quality(q_target_valid=100):
    """Counts whose summarize() quality is known: a perfect prediction has IoU, clDice, BIoU all 1."""
    return probe.Counts(valid=q_target_valid, intersection=10, union=10, predicted_skeleton=5,
                        true_skeleton=5, skeleton_precision_hits=5, skeleton_recall_hits=5,
                        boundary_intersection=4, boundary_union=4)


def _report_for(counts):
    s = probe.summarize(counts)
    one = {"overall": s, "by_domain": {"urban": s}}
    return {"ordinary": {str(k): one for k in probe.GUARD_KS}}


def test_guard_passes_on_a_reproduced_report_and_fails_on_a_quality_or_pixel_count_mismatch():
    c = _counts_for_quality()
    report = _report_for(c)
    groups = {k: {"all": c, "urban": c} for k in probe.GUARD_KS}
    diffs = probe.check_guard(groups, report)
    assert diffs[4]["all"] == 0 and set(diffs) == set(probe.GUARD_KS)
    worse = probe.Counts(**{**c.__dict__, "intersection": 9})  # quality moves by about 0.05
    assert abs(probe.summarize(worse)["quality"] - probe.summarize(c)["quality"]) > 1e-3
    with pytest.raises(probe.GuardMismatch, match=r"K=2 urban"):
        probe.check_guard({**groups, 2: {"all": c, "urban": worse}}, report)
    other_n = probe.Counts(**{**c.__dict__, "valid": 99})  # same quality, one valid pixel fewer
    with pytest.raises(probe.GuardMismatch, match="valid 99"):
        probe.check_guard({**groups, 1: {"all": other_n, "urban": c}}, report)
    del report["ordinary"]["8"]
    with pytest.raises(probe.GuardMismatch, match="K=8: not in report.json"):
        probe.check_guard(groups, report)


def test_guard_tolerance_is_one_in_a_million():
    c = _counts_for_quality()
    report = _report_for(c)
    report["ordinary"]["4"]["overall"] = {**report["ordinary"]["4"]["overall"],
                                          "quality": probe.summarize(c)["quality"] + 2e-6}
    groups = {k: {"all": c} for k in probe.GUARD_KS}
    with pytest.raises(probe.GuardMismatch):
        probe.check_guard(groups, report)
    report["ordinary"]["4"]["overall"]["quality"] -= 1.5e-6  # now 0.5e-6 off: within tolerance
    assert probe.check_guard(groups, report)[4]["all"] < 1e-6
