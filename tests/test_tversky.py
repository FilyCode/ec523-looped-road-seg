"""Soft Tversky loss (owner 2026-11-24: false negatives dominate the best model's errors):
losses.tversky_loss, the config key tversky in unroll_loss and in L_prog, and the w9_tversky arm."""
import pytest
import torch
from submission.model import build_refiner

from roadseg import losses, train
from roadseg.encoders.dinov2 import H0Head
from scripts import screen
from tests.test_train import V1, batch

PROG = {"m": 4, "alpha": 0.5, "force": [0, 4]}
TV = {"w": 1.0, "alpha": 0.3, "beta": 0.7}


def test_toy_2x2_value_by_hand():
    """All logits 0 -> p = 0.5. gt = [[1, 1], [1, 0]]: TP = 1.5, FP = 0.5, FN = 1.5.
    alpha 0.3, beta 0.7: 1 - 1.5 / (1.5 + 0.15 + 1.05) = 1 - 1.5 / 2.7."""
    gt = torch.tensor([[[[1.0, 1.0], [1.0, 0.0]]]])
    valid = torch.ones_like(gt, dtype=torch.bool)
    got = float(losses.tversky_loss(torch.zeros_like(gt), gt, valid, 0.3, 0.7))
    assert got == pytest.approx(1 - 1.5 / 2.7, rel=1e-6)


def test_ignore_pixels_do_not_count():
    """The same toy with the (1, 0) road pixel ignored: TP = 1, FP = 0.5, FN = 1."""
    gt = torch.tensor([[[[1.0, 1.0], [1.0, 0.0]]]])
    valid = torch.tensor([[[[True, True], [False, True]]]])
    got = float(losses.tversky_loss(torch.zeros_like(gt), gt, valid, 0.3, 0.7))
    assert got == pytest.approx(1 - 1.0 / (1.0 + 0.15 + 0.7), rel=1e-6)


def test_beta_above_alpha_penalises_a_missed_pixel_more_than_a_false_one():
    gt = torch.zeros(1, 1, 4, 4)
    gt[..., :2, :] = 1.0
    valid = torch.ones_like(gt, dtype=torch.bool)
    perfect = gt * 40 - 20
    missed, false = perfect.clone(), perfect.clone()
    missed[0, 0, 0, 0] = -20.0  # one road pixel predicted background
    false[0, 0, 3, 3] = 20.0  # one background pixel predicted road
    lm, lf = (float(losses.tversky_loss(x, gt, valid, 0.3, 0.7)) for x in (missed, false))
    assert lm > lf > 0
    sm, sf = (float(losses.tversky_loss(x, gt, valid, 0.5, 0.5)) for x in (missed, false))
    # alpha = beta = 0.5 is soft Dice 1 - 2TP / (2TP + FP + FN); missed: TP 7, FN 1; false: TP 8, FP 1
    assert sm == pytest.approx(1 - 14 / 15, rel=1e-4) and sf == pytest.approx(1 - 16 / 17, rel=1e-4)


def test_gradient_flows_and_empty_batch_is_finite():
    gt = torch.zeros(1, 1, 4, 4)
    valid = torch.ones_like(gt, dtype=torch.bool)
    x = torch.randn(1, 1, 4, 4, requires_grad=True)
    out = losses.tversky_loss(x, gt, valid, 0.3, 0.7)
    out.backward()
    assert torch.isfinite(out) and torch.isfinite(x.grad).all()


def _tv(**kw):
    return {"w": 1.0, "alpha": 0.3, "beta": 0.7, **kw}


@pytest.mark.parametrize("bad", [_tv(w=0.0), _tv(w=-1.0), _tv(alpha=-0.1), _tv(beta=-0.7),
                                 _tv(alpha=0.0, beta=0.0), _tv(w=True), _tv(alpha="0.3"),
                                 {"w": 1.0, "alpha": 0.3}, _tv(k=1), 0.5])
def test_check_signals_refuses_bad_tversky(bad):
    with pytest.raises(ValueError):
        train.check_signals({**V1, "tversky": bad})


def test_check_signals_accepts_the_arm_value_and_one_sided_weights():
    train.check_signals({**V1, "tversky": TV})
    train.check_signals({**V1, "tversky": {"w": 2, "alpha": 0, "beta": 1}})


def _fb(extra, parts=None):
    torch.manual_seed(0)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    model = build_refiner(8).train()
    model.readout.weight.data.normal_(0, 0.05)
    f, lab, fold = batch()
    gen, sig = torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)
    loss, _ = train.forward_backward(model, f, lab, fold, heads, {**V1, **extra}, gen, sig, parts=parts)
    return loss.item(), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


@pytest.mark.parametrize("extra", [{}, {"progress": PROG}, {"progress": PROG, "grad_accum": 2}],
                         ids=["unroll", "progress", "progress_ga2"])
def test_key_absent_is_unchanged_and_present_changes_the_loss(extra):
    base_l, base_g = _fb(extra)
    again_l, again_g = _fb(extra)
    assert again_l == base_l and torch.equal(again_g, base_g)  # the baseline is deterministic
    on_l, on_g = _fb({**extra, "tversky": TV})
    assert on_l > base_l and not torch.equal(on_g, base_g)


@pytest.mark.parametrize("ga", [1, 2])
def test_parts_show_tversky_in_the_unroll_and_in_l_prog(ga):
    parts, off = {}, {}
    _fb({"progress": PROG, "grad_accum": ga, "tversky": TV}, parts)
    _fb({"progress": PROG, "grad_accum": ga}, off)
    assert parts["tversky"] > 0 and parts["tversky_prog"] > 0
    assert "tversky" not in off and "tversky_prog" not in off
    assert parts["progress"] == pytest.approx(off["progress"], rel=1e-5), "tversky leaked into 'progress'"


def test_without_progress_there_is_no_tversky_prog_part():
    parts = {}
    _fb({"tversky": TV}, parts)
    assert parts["tversky"] > 0 and "tversky_prog" not in parts


def test_l_prog_alone_carries_the_term_when_alpha_is_one():
    prog = {**PROG, "alpha": 1.0}
    off, _ = _fb({"progress": prog})
    on, _ = _fb({"progress": prog, "tversky": TV})
    assert on > off, "tversky did not reach the L_prog supervised step"


def test_arm_is_w5g_prog16_plus_tversky_and_log_gnorm():
    cfg, base = screen.make_config("w9_tversky"), screen.make_config("w5g_prog16")
    diff = {k: cfg.get(k) for k in set(cfg) | set(base) if cfg.get(k) != base.get(k)}
    assert diff == {"tversky": TV, "log_gnorm": True, "name": "v2s_w9_tversky"}
    assert screen.KINDS5E["w9_tversky"] == "addition"


def test_committed_config_equals_make_config():
    path = screen.REPO / "configs" / "w9_tversky.json"
    assert path.read_text() == screen._dump(screen.make_config("w9_tversky"))
