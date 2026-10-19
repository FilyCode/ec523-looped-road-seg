import numpy as np
import torch
from PIL import Image
from submission.model import build_refiner

from roadseg import cache, data, train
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
        got = train.unroll_loss(model, f.float(), y0, gt, valid, [0.3, 0.0, 0.7], 3, (1.0, 1.0, 0.5))
    assert torch.allclose(got, 0.3 * per_step[0] + 0.7 * per_step[2])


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


class _Toy(torch.utils.data.Dataset):
    epoch = 0

    def __init__(self):
        self.f, self.lab = toy(4)

    def __len__(self):
        return 4

    def __getitem__(self, i):
        return self.f[i], self.lab[i], i % 2


def test_fit_checkpoints_and_resumes(tmp_path, capsys):
    cfg = {"seed": 1, "ema_decay": 0.9, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 2, "epochs": 1,
           "warmup_steps": 2, "grad_clip": 1.0, "cldice_iters": 3, "loss_weights": [1.0, 1.0, 0.5],
           "step_weights": [0.5, 0.5], "step_weights_k6": [0.5, 0.5], "p_k6": 0.0}
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    ts = _Toy()
    train.fit(cfg, ts, heads, "cpu", tmp_path, lambda: build_refiner(8), max_steps=4)
    for n in ("resume.pt", "refiner_ema.safetensors", "last.safetensors", "loss_log.json"):
        assert (tmp_path / n).exists()
    assert torch.load(tmp_path / "resume.pt", weights_only=False)["step"] == 4
    capsys.readouterr()
    ts2 = _Toy()
    train.fit(cfg, ts2, heads, "cpu", tmp_path, lambda: build_refiner(8), max_steps=8, resume=True)
    out = capsys.readouterr().out
    assert "epoch=3 step=6/8" in out and "epoch=1 " not in out   # continued, not restarted
    st = torch.load(tmp_path / "resume.pt", weights_only=False)
    assert st["step"] == 8 and ts2.epoch == 4
    assert st["log"][0]["step"] == 0 and len(st["log"]) == 1  # first run's log survived, no restart
    assert all(torch.isfinite(v).all() for v in st["model"].values() if v.is_floating_point())
    assert all(torch.isfinite(torch.tensor(e["loss"])) for e in st["log"])


def test_fit_end_to_end_feedback_initial(tmp_path, monkeypatch):
    """KL-068: fit with feedback="initial" runs end to end and the value reaches unroll_loss."""
    cfg = {"seed": 1, "ema_decay": 0.9, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 2, "epochs": 1,
           "warmup_steps": 2, "grad_clip": 1.0, "cldice_iters": 3, "loss_weights": [1.0, 1.0, 0.5],
           "step_weights": [0.5, 0.5], "step_weights_k6": [0.5, 0.5], "p_k6": 0.0,
           "feedback": "initial"}
    seen = []
    orig = train.unroll_loss

    def spy(*args, **kwargs):
        # fit passes feedback positionally as the 9th argument (index 8)
        seen.append(kwargs["feedback"] if "feedback" in kwargs else args[8] if len(args) > 8 else "previous")
        return orig(*args, **kwargs)

    monkeypatch.setattr(train, "unroll_loss", spy)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    train.fit(cfg, _Toy(), heads, "cpu", tmp_path, lambda: build_refiner(8), max_steps=4)
    for n in ("resume.pt", "refiner_ema.safetensors", "last.safetensors", "loss_log.json"):
        assert (tmp_path / n).exists()
    st = torch.load(tmp_path / "resume.pt", weights_only=False)
    assert st["step"] == 4
    assert all(torch.isfinite(v).all() for v in st["model"].values() if v.is_floating_point())
    assert all(torch.isfinite(torch.tensor(e["loss"])) for e in st["log"])
    assert len(seen) >= 1 and all(v == "initial" for v in seen), seen


def test_fit_refuses_fewer_tiles_than_batch(tmp_path):
    import pytest
    cfg = {"seed": 1, "ema_decay": 0.9, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 8,
           "epochs": 1, "warmup_steps": 1}

    class Tiny(torch.utils.data.Dataset):
        epoch = 0

        def __len__(self):
            return 2

        def __getitem__(self, i):
            raise AssertionError("must not load")

    with pytest.raises(ValueError, match=r"2 tiles.*batch_size=8"):
        train.fit(cfg, Tiny(), [], "cpu", tmp_path / "run", build=lambda: build_refiner(8))
    assert not list(tmp_path.rglob("*.pt")) and not list(tmp_path.rglob("*.safetensors"))


def fake_tileset(tmp_path, stress_fraction, n=8):
    """n tiles; clean features are all 0, stress features all 1, so the value tells which was read."""
    key = cache.CacheKey("toy", "0" * 64, "none")
    tiles = []
    for i in range(n):
        name = f"{i:03d}.png"
        mask, img = tmp_path / "masks" / name, tmp_path / "stress" / "images" / "urban" / name
        for path in (mask, img):
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((8, 8), 3, np.uint8)).save(path)
        t = data.Tile("train", "urban", name, img, mask, "img-sha", "mask-sha")
        cache.write(cache.path_for(tmp_path / "feat", key, t), torch.zeros(2, 2, 2).half(), key, "img-sha")
        cache.write(cache.path_for(tmp_path / "feat", key, t, "stress1001"), torch.ones(2, 2, 2).half(), key,
                    data.sha256(img))
        tiles.append(t)
    return train.TileSet(tiles, key, tmp_path / "feat", tmp_path / "stress", stress_fraction, seed=0)


def stress_draws(ts, epochs=4):
    out = []
    for ts.epoch in range(epochs):
        out += [bool(ts[i][0].float().mean() == 1) for i in range(len(ts))]
    return out


def test_tileset_stress_fraction_mixes_variants(tmp_path):
    draws = stress_draws(fake_tileset(tmp_path, 0.5))
    assert 0 < sum(draws) < len(draws)  # both variants drawn across items and epochs
    assert not any(stress_draws(fake_tileset(tmp_path, 0.0)))


def test_feedback_initial_feeds_y0_every_step():
    torch.manual_seed(0)
    f, lab = toy(1)
    model = build_refiner(8).eval()
    model.readout.weight.data.normal_(0, 0.05)
    from roadseg.losses import step_loss, targets
    gt, valid = targets(lab)
    y0 = torch.randn(1, 1, 64, 64)
    with torch.no_grad():
        z, per_step = model.initialize(f.float(), y0), []
        for _ in range(3):
            z, y = model.step(f.float(), z, y0)   # y0 every step, state carried
            per_step.append(step_loss(y, gt, valid, 3))
        got = train.unroll_loss(model, f.float(), y0, gt, valid, [0.3, 0.0, 0.7], 3, (1.0, 1.0, 0.5),
                                feedback="initial")
        default = train.unroll_loss(model, f.float(), y0, gt, valid, [0.3, 0.0, 0.7], 3, (1.0, 1.0, 0.5))
    assert torch.allclose(got, 0.3 * per_step[0] + 0.7 * per_step[2])
    assert not torch.allclose(got, default)   # the option changes the unrolled path


def test_feedback_initial_matches_staff_no_mask_feedback():
    from baseline import DemoBaseline  # staff
    from predict import predict_tensor  # staff
    torch.manual_seed(0)
    base, model, x = DemoBaseline().eval(), build_refiner(5).eval(), torch.rand(1, 3, 128, 128)
    model.readout.weight.data.normal_(0, 0.05)
    staff, _ = predict_tensor(base, model, x, 3, ablation="no-mask-feedback")
    normal, _ = predict_tensor(base, model, x, 3)
    seen = []

    def record(y, gt, valid, iters, loss_w):
        seen.append(y.sigmoid().numpy())
        return y.sum() * 0

    with torch.no_grad():
        f, y0 = base(x)
        orig, train.step_loss = train.step_loss, record
        try:
            train.unroll_loss(model, f, y0, None, None, [1.0, 1.0, 1.0], 3, None, feedback="initial")
        finally:
            train.step_loss = orig
    assert len(seen) == 3
    for ours, theirs in zip(seen, staff[1:], strict=True):
        np.testing.assert_allclose(ours, theirs, atol=1e-6)
    assert not np.allclose(staff[2], normal[2], atol=1e-6)   # the ablation is not a no-op here


def test_unknown_feedback_raises():
    import pytest
    model = build_refiner(8).eval()
    f, y0 = torch.zeros(1, 8, 4, 4), torch.zeros(1, 1, 64, 64)
    with pytest.raises(ValueError, match="feedback"):
        train.unroll_loss(model, f, y0, None, None, [1.0], 3, None, feedback="nope")


def test_fit_rejects_unknown_feedback(tmp_path):
    import pytest
    cfg = {"seed": 1, "ema_decay": 0.9, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 2, "epochs": 1,
           "warmup_steps": 2, "grad_clip": 1.0, "cldice_iters": 3, "loss_weights": [1.0, 1.0, 0.5],
           "step_weights": [0.5, 0.5], "step_weights_k6": [0.5, 0.5], "p_k6": 0.0, "feedback": "nope"}
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    with pytest.raises(ValueError, match="feedback"):
        train.fit(cfg, _Toy(), heads, "cpu", tmp_path, lambda: build_refiner(8), max_steps=1)
    assert not list(tmp_path.rglob("*.safetensors"))
