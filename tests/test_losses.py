import torch

from roadseg import losses


def batch():
    labels = torch.ones(2, 32, 32, dtype=torch.uint8)
    labels[0, 10:14, :] = 3          # a road
    labels[1] = 0                    # all-ignore tile
    labels[0, :, :4] = 0             # some ignore pixels
    return losses.targets(labels)


def test_targets():
    gt, valid = batch()
    assert gt.shape == valid.shape == (2, 1, 32, 32)
    assert gt[0, 0, 12, 20] == 1 and not valid[1].any()


def test_good_prediction_beats_bad():
    gt, valid = batch()
    good = (gt * 2 - 1) * 8
    bad = -good
    for fn in (losses.masked_bce, losses.lovasz_hinge):
        assert fn(good, gt, valid) < fn(bad, gt, valid)
    assert losses.soft_cldice(good, gt, valid, 3) < losses.soft_cldice(bad, gt, valid, 3)


def test_finite_and_no_grad_on_ignore():
    gt, valid = batch()
    logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    loss = losses.step_loss(logits, gt, valid, iters=3)
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad[~valid].abs().max() == 0
    assert torch.isfinite(logits.grad).all()


def test_empty_road_tile_is_finite():
    labels = torch.ones(1, 32, 32, dtype=torch.uint8)
    gt, valid = losses.targets(labels)
    logits = torch.zeros(1, 1, 32, 32, requires_grad=True)
    loss = losses.step_loss(logits, gt, valid, iters=3)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
