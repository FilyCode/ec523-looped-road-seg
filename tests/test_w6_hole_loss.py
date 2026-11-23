"""Wave-6 interior-hole loss (owner 2026-11-20: pinhole lattice after K7): losses.interior_hole_loss, the
config key interior_w in unroll_loss and in L_prog, and the w6_hole* arms."""
import pytest
import torch
from submission.model import build_refiner

from roadseg import losses, train
from roadseg.encoders.dinov2 import H0Head
from scripts import screen
from tests.test_train import V1, batch

R = 2


def _tile():
    """One 1x1x24x24 tile: a 14 px wide road band (rows 5..18) on background; gt, valid, confident logits."""
    gt = torch.zeros(1, 1, 24, 24)
    gt[..., 5:19, :] = 1.0
    valid = torch.ones(1, 1, 24, 24, dtype=torch.bool)
    return gt, valid, (gt * 12 - 6).clone()


def _loss(logits, gt, valid, r=R):
    return float(losses.interior_hole_loss(logits, gt, valid, r))


def test_a_hole_inside_the_road_scores_higher_than_the_filled_road():
    gt, valid, filled = _tile()
    holed = filled.clone()
    holed[..., 11:13, 11:13] = -6.0  # 2x2 hole, rows 11-12: more than r = 2 px from the road boundary
    assert _loss(holed, gt, valid) > _loss(filled, gt, valid) + 1e-3, \
        "a 2x2 false-negative hole in the road interior did not raise interior_hole_loss"


def test_a_hole_on_the_road_edge_changes_neither_loss_nor_gradient():
    gt, valid, filled = _tile()
    edge = filled.clone()
    edge[..., 5:7, 11:13] = -6.0  # rows 5-6: within r = 2 of the road/background boundary (row 4)
    x = edge.clone().requires_grad_(True)
    losses.interior_hole_loss(x, gt, valid, R).backward()
    assert _loss(edge, gt, valid) == _loss(filled, gt, valid)
    assert x.grad[..., 5:7, :].abs().sum() == 0 and x.grad[..., 3:5, :].abs().sum() == 0, \
        "interior_hole_loss pushed pixels within r of the road edge"
    assert x.grad[..., 7:17, :].abs().sum() > 0, "no gradient reached the interior"


def test_gradient_is_exactly_on_the_interior_and_zero_at_ignore_pixels():
    gt, valid, logits = _tile()
    valid[..., 12, 12] = False  # an ignore pixel inside the road
    x = logits.clone().requires_grad_(True)
    losses.interior_hole_loss(x, gt, valid, R).backward()
    want = torch.zeros_like(gt, dtype=torch.bool)
    want[..., 5 + R:19 - R, :] = True  # image border does not erode: all columns
    want[..., 12, 12] = False
    assert torch.equal(x.grad != 0, want)


def test_a_tile_without_road_scores_zero_with_zero_gradient():
    gt, valid, logits = _tile()
    x = logits.clone().requires_grad_(True)
    out = losses.interior_hole_loss(x, torch.zeros_like(gt), valid, R)
    out.backward()
    assert float(out) == 0.0 and x.grad.abs().sum() == 0


def test_loss_is_the_mean_road_softplus_over_interior_normalised_by_valid_pixels():
    gt, valid, _ = _tile()
    x = torch.full_like(gt, -1.0)  # every pixel says background; interior rows 7..16 = 10 rows x 24 cols
    want = 240 * float(torch.nn.functional.softplus(torch.tensor(1.0))) / 576
    assert _loss(x, gt, valid) == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("bad", [{"lam": -1.0, "r": 2}, {"lam": 1.0, "r": 0}, {"lam": 1.0, "r": 1.5},
                                 {"lam": 1.0}, {"lam": 1.0, "r": 2, "k": 1}])
def test_check_signals_refuses_bad_interior_w(bad):
    with pytest.raises(ValueError):
        train.check_signals({**V1, "interior_w": bad})


# --- training integration ---------------------------------------------------------------------------------

def _fb(extra, parts=None):
    torch.manual_seed(0)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    model = build_refiner(8).train()
    model.readout.weight.data.normal_(0, 0.05)
    f, lab, fold = batch()
    gen, sig = torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)
    loss, _ = train.forward_backward(model, f, lab, fold, heads, {**V1, **extra}, gen, sig, parts=parts)
    return loss.item(), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


PROG = {"m": 4, "alpha": 0.5, "force": [0, 4]}


@pytest.mark.parametrize("extra", [{}, {"progress": PROG}, {"progress": PROG, "grad_accum": 2}],
                         ids=["unroll", "progress", "progress_ga2"])
def test_lam_zero_changes_nothing_and_lam_positive_changes_loss(extra):
    base_l, base_g = _fb(extra)
    zero_l, zero_g = _fb({**extra, "interior_w": {"lam": 0.0, "r": R}})
    assert zero_l == base_l and torch.equal(zero_g, base_g)
    assert _fb({**extra, "interior_w": {"lam": 5.0, "r": R}})[0] > base_l


@pytest.mark.parametrize("ga", [1, 2])
def test_parts_show_interior_in_the_unroll_and_in_l_prog(ga):
    parts, off = {}, {}
    _fb({"progress": PROG, "grad_accum": ga, "interior_w": {"lam": 5.0, "r": R}}, parts)
    _fb({"progress": PROG, "grad_accum": ga}, off)
    assert parts["interior"] > 0 and parts["interior_prog"] > 0
    assert "interior" not in off and "interior_prog" not in off
    assert parts["progress"] == pytest.approx(off["progress"], rel=1e-5), "interior leaked into 'progress'"


def test_without_progress_there_is_no_interior_prog_part():
    parts = {}
    _fb({"interior_w": {"lam": 5.0, "r": R}}, parts)
    assert parts["interior"] > 0 and "interior_prog" not in parts


def test_l_prog_alone_carries_the_term_when_alpha_is_one():
    """alpha = 1 zeroes the unroll weight: only L_prog's step can see interior_w."""
    prog = {**PROG, "alpha": 1.0}
    off, _ = _fb({"progress": prog})
    on, _ = _fb({"progress": prog, "interior_w": {"lam": 5.0, "r": R}})
    assert on > off, "interior_w did not reach the L_prog supervised step"


# --- arms -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("arm, lam", [("w6_hole05", 0.5), ("w6_hole2", 2.0)])
def test_hole_arm_is_w5g_prog16_plus_interior_w_and_log_gnorm(arm, lam):
    cfg, base = screen.make_config(arm), screen.make_config("w5g_prog16")
    diff = {k: cfg.get(k) for k in set(cfg) | set(base) if cfg.get(k) != base.get(k)}
    assert diff == {"interior_w": {"lam": lam, "r": 2}, "log_gnorm": True, "name": cfg["name"]}
    train.check_signals(cfg)
    assert screen.KINDS5E[arm] == "addition"
