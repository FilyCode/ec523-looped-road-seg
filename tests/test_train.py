import torch
from submission.model import build_refiner

from roadseg import train
from roadseg.encoders.dinov2 import H0Head


def toy(n=4):
    labels = torch.ones(n, 64, 64, dtype=torch.uint8)
    labels[:, 16:48, :] = 3            # exactly token rows 1-2, which carry the feature signal
    f = torch.zeros(n, 8, 4, 4)
    f[:, 0, 1:3, :] = 1
    return f.half(), labels


def test_pick_weights():
    cfg = {"step_weights": [0.2, 0.2, 0.1, 0.5],
           "step_weights_k6": [0.2, 0.2, 0.1, 0.4, 0.05, 0.05], "p_k6": 0.1}
    g = torch.Generator().manual_seed(0)
    lens = [len(train.pick_weights(g, cfg)) for _ in range(1000)]
    assert set(lens) == {4, 6} and 50 < lens.count(6) < 150


def test_step_weights_are_applied():
    torch.manual_seed(0)
    f, lab = toy(1)
    model = build_refiner(8).eval()
    model.readout.weight.data.normal_(0, 0.05)
    from roadseg.losses import step_loss, targets
    gt, valid = targets(lab)
    y0 = torch.zeros(1, 1, 64, 64)
    with torch.no_grad():
        z, y = model.initialize(f.float(), y0), y0
        per_step = []
        for _ in range(3):
            z, y = model.step(f.float(), z, y)
            per_step.append(step_loss(y, gt, valid, 3))
        got = train.unroll_loss(model, f.float(), y0, gt, valid, [0.0, 0.0, 1.0], 3, (1.0, 1.0, 0.5))
    assert torch.allclose(got, per_step[2])


def test_oof_y0_uses_other_fold_head():
    from roadseg.encoders.dinov2 import h0_logits
    heads = [H0Head(8).eval(), H0Head(8).eval()]
    f = torch.rand(2, 8, 4, 4)
    y = train.oof_y0(heads, f, torch.tensor([0, 1]), (64, 64))
    # allclose: batch-of-2 vs batch-of-1 convolutions differ in the last bits on CPU
    assert torch.allclose(y[0], h0_logits(heads[1], f[:1], (64, 64))[0], atol=1e-6)
    assert torch.allclose(y[1], h0_logits(heads[0], f[1:], (64, 64))[0], atol=1e-6)
    assert not torch.allclose(y[0], h0_logits(heads[0], f[:1], (64, 64))[0], atol=1e-6)


def test_overfit_tiny_batch_cpu():
    torch.manual_seed(0)
    f, lab = toy(2)
    h0 = H0Head(8).eval().requires_grad_(False)
    model = build_refiner(8).train()
    model.readout.weight.data.normal_(0, 1e-2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    from roadseg.encoders.dinov2 import h0_logits
    from roadseg.losses import targets
    gt, valid = targets(lab)
    y0 = h0_logits(h0, f.float(), (64, 64))
    first = None
    for _ in range(60):
        loss = train.unroll_loss(model, f.float(), y0, gt, valid, [0.5, 0.5], iters=3, loss_w=(1.0, 1.0, 0.5))
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


def test_ema_tracks():
    m = build_refiner(8)
    ema = train.EMA(m, 0.5)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    ema.update(m)
    k = "readout.bias"
    assert torch.allclose(ema.state_dict()[k], m.state_dict()[k] - 0.5)
