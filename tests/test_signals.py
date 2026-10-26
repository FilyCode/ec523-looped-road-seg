import pytest
import torch

from roadseg import signals


def g(seed=0):
    return torch.Generator().manual_seed(seed)


def road(n=2, hw=64):
    gt = torch.zeros(n, 1, hw, hw)
    gt[:, :, 24:40, :] = 1
    return gt


def y0_of(gt):
    torch.manual_seed(0)
    return 6 * (2 * gt - 1) + torch.randn_like(gt)  # positive on road, negative elsewhere


# corrupt_y0 ---------------------------------------------------------------------------------------------

def test_corrupt_y0_shape_and_determinism():
    gt = road(4)
    y0 = y0_of(gt)
    a = signals.corrupt_y0(y0, gt, g(1), p=1.0)
    b = signals.corrupt_y0(y0, gt, g(1), p=1.0)
    assert a.shape == y0.shape and torch.equal(a, b)
    assert not torch.equal(a, signals.corrupt_y0(y0, gt, g(2), p=1.0))


def test_corrupt_y0_p1_changes_p0_identity():
    gt = road(4)
    y0 = y0_of(gt)
    assert torch.equal(signals.corrupt_y0(y0, gt, g(), p=0.0), y0)
    out = signals.corrupt_y0(y0, gt, g(), p=1.0, erase=(4, 4), blobs=(3, 3), p_wipe=0.0)
    for b in range(4):
        assert not torch.equal(out[b], y0[b])
    assert torch.equal(y0, y0_of(gt))  # input not modified in place


def test_corrupt_y0_wiped_tile_has_no_positive_logit():
    gt = road(3)
    y0 = y0_of(gt)
    out = signals.corrupt_y0(y0, gt, g(), p=1.0, p_wipe=1.0)
    assert (out <= 0).all()
    assert (y0 > 0).any()  # the input had positives to wipe


def test_corrupt_y0_erased_values_in_negative_range_and_added_in_positive():
    gt = road(4)
    y0 = y0_of(gt)
    out = signals.corrupt_y0(y0, gt, g(3), p=1.0, erase=(4, 4), blobs=(0, 0), p_wipe=0.0)
    for b in range(4):
        neg = y0[b][y0[b] < 0]
        changed = out[b] != y0[b]
        assert changed.any()
        vals = out[b][changed]
        assert (vals <= neg.median()).all() and (vals >= neg.min()).all()
    out = signals.corrupt_y0(y0, gt, g(3), p=1.0, erase=(0, 0), blobs=(3, 3), p_wipe=0.0)
    for b in range(4):
        pos = y0[b][y0[b] > 0]
        changed = out[b] != y0[b]
        assert changed.any()
        assert (out[b][changed] == pos.median()).all()


def test_corrupt_y0_fallback_values_without_positives():
    gt = torch.zeros(1, 1, 64, 64)
    y0 = -torch.ones(1, 1, 64, 64)
    out = signals.corrupt_y0(y0, gt, g(), p=1.0, erase=(0, 0), blobs=(3, 3), p_wipe=0.0)
    assert set(out.unique().tolist()) == {-1.0, 4.0}


def test_corrupt_y0_short_gaps_land_on_road():
    gt = torch.zeros(1, 1, 64, 64)
    gt[..., 30:32, 30:32] = 1  # a tiny road: random 4-px squares almost never hit it, gaps always do
    y0 = y0_of(gt)
    hits = 0
    for seed in range(20):  # 4 erasures, each a gap with prob 1/2: P(no gap) = 1/16 per tile
        out = signals.corrupt_y0(y0, gt, g(seed), p=1.0, erase=(4, 4), erase_px=(4, 4), gap_px=(4, 16),
                                 blobs=(0, 0), p_wipe=0.0)
        hits += bool(((out < y0) & (gt > 0)).any())
    assert hits >= 15


# answer_subset ------------------------------------------------------------------------------------------

def test_answer_subset_pmax0_identity_and_replaces_blocks():
    y, y0 = torch.randn(2, 1, 64, 64), torch.randn(2, 1, 64, 64)
    assert torch.equal(signals.answer_subset(y, y0, g(), pmax=0.0), y)
    out = signals.answer_subset(y, y0, g(), pmax=1.0)
    a = signals.answer_subset(y, y0, g(), pmax=1.0)
    assert out.shape == y.shape and torch.equal(out, a)
    from_y0, from_y = out == y0, out == y
    assert from_y0.any() and from_y.any() and (from_y0 | from_y).all()
    blocks = from_y0.float().view(2, 1, 4, 16, 4, 16)
    per_block = blocks.mean(dim=(3, 5))
    assert ((per_block == 0) | (per_block == 1)).all()  # whole 16x16 blocks


# edge_loss ----------------------------------------------------------------------------------------------

def test_edge_loss_zero_on_gt_positive_on_shift():
    gt = road(2)
    valid = torch.ones_like(gt, dtype=torch.bool)
    gt_logits = 20 * (2 * gt - 1)
    assert signals.edge_loss(gt_logits, gt, valid).item() < 1e-4
    shifted = gt_logits.roll(8, dims=-2)
    assert signals.edge_loss(shifted, gt, valid).item() > 0.05
    logits = torch.zeros_like(gt, requires_grad=True)
    signals.edge_loss(logits, gt, valid).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


# skel_recall_loss ---------------------------------------------------------------------------------------

def test_skel_recall_loss_zero_on_gt_finite_on_all_ignore():
    gt = road(2)
    valid = torch.ones_like(gt, dtype=torch.bool)
    assert signals.skel_recall_loss(20 * (2 * gt - 1), gt, valid, 8).item() < 1e-4
    miss = signals.skel_recall_loss(-20 * torch.ones_like(gt), gt, valid, 8).item()
    assert miss > 0.99
    none = torch.zeros_like(valid)
    out = signals.skel_recall_loss(torch.randn_like(gt), gt, none, 8)
    assert torch.isfinite(out)


# flip ---------------------------------------------------------------------------------------------------

def test_flip_is_its_own_inverse_and_distinct():
    x = torch.randn(2, 3, 8, 8)
    outs = []
    for t in signals.FLIPS:
        y = signals.flip(x, t)
        assert y.shape == x.shape and torch.equal(signals.flip(y, t), x)
        outs.append(y)
    assert torch.equal(outs[0], x)
    assert torch.equal(outs[1], x.flip(-1)) and torch.equal(outs[2], x.flip(-2))
    with pytest.raises(ValueError, match="flip"):
        signals.flip(x, 3)


# mask_tokens --------------------------------------------------------------------------------------------

def test_mask_tokens_zeroes_blocks_within_fraction():
    f = torch.rand(4, 5, 16, 16) + 0.1
    assert torch.equal(signals.mask_tokens(f, g(), p=0.0), f)
    out = signals.mask_tokens(f, g(), p=1.0, frac=(0.2, 0.3))
    assert out.shape == f.shape and torch.equal(out, signals.mask_tokens(f, g(), p=1.0, frac=(0.2, 0.3)))
    zero = out == 0
    assert (zero.all(1) == zero.any(1)).all()  # every channel of a token at once
    cover = zero[:, 0].float().mean(dim=(1, 2))
    assert (cover > 0).all() and (cover <= 0.3).all()
