import shutil

import numpy as np
import pytest
import torch
from PIL import Image
from submission.model import build_refiner
from submission.refiner import LoopRefiner

from roadseg import cache, data, signals, train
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


# ---- v2 screen training signals (Task 3) ---------------------------------------------------------------

V1 = {"seed": 11, "step_weights": [0.2, 0.2, 0.1, 0.5], "step_weights_k6": [0.2, 0.2, 0.1, 0.4, 0.05, 0.05],
      "p_k6": 0.1, "loss_weights": [1.0, 1.0, 0.5], "cldice_iters": 16, "batch_size": 2, "lr": 3e-4,
      "weight_decay": 0.05, "epochs": 1, "warmup_steps": 2, "ema_decay": 0.999, "stress_fraction": 0.25,
      "grad_clip": 1.0}

# Every new key at a value that switches it on (p = 1 where the arm uses 0.5, so a single batch shows it).
ON = {"y0_noise": {"p": 1.0}, "answer_subset": {"pmax": 1.0}, "detach_y": True, "random_k": {"kmax": 6},
      "progress": {"m": 6, "alpha": 0.5}, "fixed_point_w": 0.2, "edge_w": 10.0, "skel_recall_w": 0.5,
      "grid_flip": {"p": 1.0}, "feat_mask": {"p": 1.0}, "placebo_draw": True, "grad_accum": 2,
      "cldice_from_step": 1}
DEFAULTS = {"detach_y": False, "fixed_point_w": 0, "edge_w": 0, "skel_recall_w": 0, "placebo_draw": False,
            "grad_accum": 1, "cldice_from_step": 0}


def v1_config():
    import json
    from pathlib import Path
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs" / "refiner_v1.json").read_text())
    return {**cfg, "batch_size": 2, "epochs": 1, "warmup_steps": 2}


def test_v1_json_matches_test_defaults():
    cfg = v1_config()
    assert {k: cfg[k] for k in V1} == V1


def test_v1_config_loss_unchanged(tmp_path):
    """Pinned at 44da4d8 (before the training signals): fit on the v1 config, 6 steps on _Toy."""
    import json
    torch.manual_seed(0)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    train.fit(v1_config(), _Toy(), heads, "cpu", tmp_path, lambda: LoopRefiner(8), max_steps=6)
    log = json.loads((tmp_path / "loss_log.json").read_text())
    st = torch.load(tmp_path / "resume.pt", weights_only=False)
    psum = sum(float(v.double().sum()) for v in st["model"].values() if v.is_floating_point())
    assert log == [{"step": 0, "k": log[0]["k"], "loss": log[0]["loss"]}]  # no new log fields
    assert abs(log[0]["loss"] - 2.2946081161499023) < 1e-6
    assert abs(psum - 1544.350280252839) < 1e-6 * 1544


def test_v1_unroll_loss_unchanged():
    """Pinned at 44da4d8: unroll_loss on a fixed batch, weights from pick_weights with a fixed generator."""
    from roadseg.losses import targets
    torch.manual_seed(0)
    f, lab = toy(2)
    model = LoopRefiner(8).train()
    model.readout.weight.data.normal_(0, 0.05)
    h = [H0Head(8).eval() for _ in range(2)]
    y0 = train.oof_y0(h, f.float(), torch.tensor([0, 1]), (64, 64))
    gt, valid = targets(lab)
    w = train.pick_weights(torch.Generator().manual_seed(3), v1_config())
    loss = train.unroll_loss(model, f.float(), y0, gt, valid, w, 16, [1.0, 1.0, 0.5])
    assert len(w) == 6 and abs(loss.item() - 3.4445626735687256) < 1e-6


def batch(n=2):
    """Asymmetric under both flips (unlike toy()): a horizontal and a vertical road, random features."""
    g = torch.Generator().manual_seed(7)
    lab = torch.ones(n, 64, 64, dtype=torch.uint8)
    lab[:, 8:20, :] = 3
    lab[:, :, 40:52] = 3
    lab[:, 56:, :8] = 0  # an ignore corner
    return torch.rand(n, 8, 4, 4, generator=g), lab, torch.tensor([0, 1])


def one_batch(extra):
    """(loss, K, grads) of forward_backward on batch() with fixed model, heads and generators."""
    torch.manual_seed(0)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    model = build_refiner(8).train()
    model.readout.weight.data.normal_(0, 0.05)
    f, lab, fold = batch()
    cfg = {**V1, **extra}
    gen, sig = torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)
    loss, k = train.forward_backward(model, f, lab, fold, heads, cfg, gen, sig)
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return loss.item(), k, grads


def test_defaults_are_bitwise_v1():
    base = one_batch({})
    explicit = one_batch(DEFAULTS)
    assert base[0] == explicit[0] and base[1] == explicit[1] and torch.equal(base[2], explicit[2])


def _keys_read(path):
    """String keys read as config[...] / cfg[...] / config.get(...) / cfg.get(...) in a source file."""
    import ast
    names, found = {"config", "cfg"}, set()
    for node in ast.walk(ast.parse(path.read_text())):
        if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
                and isinstance(node.value, ast.Name) and node.value.id in names
                and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
            found.add(node.slice.value)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                and isinstance(node.func.value, ast.Name) and node.func.value.id in names
                and node.args and isinstance(node.args[0], ast.Constant)):
            found.add(node.args[0].value)
    return found


def test_config_keys_equal_the_keys_the_code_reads():
    """CONFIG_KEYS is exactly what train.py and scripts/train_refiner.py read (parsed, not hand-listed)."""
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    in_train = _keys_read(repo / "roadseg" / "train.py")
    in_script = _keys_read(repo / "scripts" / "train_refiner.py")
    assert {"edge_w", "progress", "grad_accum", "p_k6"} <= in_train  # the parser sees both forms
    assert {"seed", "stress_fraction"} <= in_script
    assert isinstance(train.CONFIG_KEYS, frozenset)
    assert in_train | in_script == train.CONFIG_KEYS


def _changes(key, value=None):
    base = one_batch({})
    got = one_batch({key: ON[key] if value is None else value})
    assert got[0] == got[0] and torch.isfinite(got[2]).all()
    return base, got


def test_y0_noise_changes_loss():
    base, got = _changes("y0_noise")
    assert got[0] != base[0]


def test_answer_subset_changes_loss():
    base, got = _changes("answer_subset")
    assert got[0] != base[0]


def test_detach_y_changes_loss():
    """Same forward value; only the gradient (hence every later loss) changes."""
    base, got = _changes("detach_y")
    assert got[0] == base[0] and not torch.equal(got[2], base[2])


def test_random_k_changes_loss():
    base, got = _changes("random_k")
    assert got[0] != base[0]
    cfg = {**V1, "random_k": {"kmax": 6}}
    g, s = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    ks = [train.pick_weights(g, cfg, s) for _ in range(600)]
    assert {len(w) for w in ks} == set(range(1, 7))
    assert all(abs(sum(w) - 1) < 1e-9 and len(set(w)) == 1 for w in ks)


def test_progress_changes_loss():
    base, got = _changes("progress")
    assert got[0] != base[0]


def test_progress_loss_is_bansal_alg1():
    """n no-grad steps then k graded steps; only the last step is scored; alpha mixes the two losses."""
    from roadseg.losses import step_loss, targets
    torch.manual_seed(0)
    f, lab, _ = batch()
    model = build_refiner(8).train()
    model.readout.weight.data.normal_(0, 0.05)
    gt, valid = targets(lab)
    y0 = torch.randn(2, 1, 64, 64)
    g = torch.Generator().manual_seed(4)
    n = int(torch.randint(0, 6, (1,), generator=g))
    k = int(torch.randint(1, 6 - n + 1, (1,), generator=g))
    with torch.no_grad():
        z, y = model.initialize(f, y0), y0
        for _ in range(n + k):
            z, y = model.step(f, z, y)
        want = step_loss(y, gt, valid, 3)
        got = train.progress_loss(model, f, y0, gt, valid, 3, (1.0, 1.0, 0.5), 6,
                                  torch.Generator().manual_seed(4))
        unroll = train.unroll_loss(model, f, y0, gt, valid, [0.5, 0.5], 3, (1.0, 1.0, 0.5))
        mixed = train.unroll_loss(model, f, y0, gt, valid, [0.5, 0.5], 3, (1.0, 1.0, 0.5),
                                  config={"progress": {"m": 6, "alpha": 0.25}},
                                  sig_gen=torch.Generator().manual_seed(4))
    assert torch.allclose(got, want)
    assert torch.allclose(mixed, 0.75 * unroll + 0.25 * want)


def test_fixed_point_w_changes_loss():
    base, got = _changes("fixed_point_w")
    assert got[0] != base[0]


def test_edge_w_changes_loss_and_logs_share(tmp_path):
    import json
    base, got = _changes("edge_w")
    assert got[0] > base[0]
    torch.manual_seed(0)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    train.fit({**V1, "edge_w": 10.0}, _Toy(), heads, "cpu", tmp_path, lambda: build_refiner(8), max_steps=2)
    shares = json.loads((tmp_path / "loss_log.json").read_text())[0]["shares"]
    assert set(shares) == {"step", "edge"} and 0 < shares["edge"] < 1
    assert abs(shares["step"] + shares["edge"] - 1) < 1e-5


def test_skel_recall_w_changes_loss():
    base, got = _changes("skel_recall_w")
    assert got[0] > base[0]


def test_cldice_from_step_changes_loss():
    base, got = _changes("cldice_from_step")
    assert got[0] != base[0]


def test_cldice_from_step_zeroes_early_steps():
    """clDice (loss_w[2]) is zeroed for step i < cldice_from_step; unaffected from that step on."""
    from roadseg.losses import step_loss, targets
    torch.manual_seed(0)
    f, lab, _ = batch()
    model = build_refiner(8).train()
    model.readout.weight.data.normal_(0, 0.05)
    gt, valid = targets(lab)
    y0 = torch.randn(2, 1, 64, 64)
    weights, loss_w = [0.25, 0.25, 0.25, 0.25], (1.0, 1.0, 0.5)
    with torch.no_grad():
        state, y, want = model.initialize(f, y0), y0, 0.0
        for i, w in enumerate(weights):
            state, y = model.step(f, state, y)
            lw = loss_w if i >= 2 else (loss_w[0], loss_w[1], 0.0)
            want = want + w * step_loss(y, gt, valid, 3, lw)
        got = train.unroll_loss(model, f, y0, gt, valid, weights, 3, loss_w, config={"cldice_from_step": 2})
    assert torch.allclose(got, want)


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_cldice_from_step_rejects_bad_values(bad):
    with pytest.raises(ValueError, match="cldice_from_step"):
        train.check_signals({"cldice_from_step": bad})


def test_grid_flip_changes_loss():
    base, got = _changes("grid_flip")
    assert got[0] != base[0]
    _, none = _changes("grid_flip", {"p": 0.0})
    assert none[0] == base[0]


def test_feat_mask_changes_loss():
    base, got = _changes("feat_mask")
    assert got[0] != base[0]


def test_grad_accum_changes_loss():
    """Two micro-batches of 1: the batch-level BCE/clDice means differ from per-half means."""
    base, got = _changes("grad_accum")
    assert got[0] != base[0] and abs(got[0] - base[0]) < 0.2 * base[0]
    assert not torch.equal(got[2], base[2])
    with pytest.raises(ValueError, match="grad_accum"):
        one_batch({"grad_accum": 3})


def test_grad_accum_splits_into_micro_batches(monkeypatch):
    sizes = []
    orig = train.unroll_loss

    def spy(model, f, *a, **kw):
        sizes.append(f.shape[0])
        return orig(model, f, *a, **kw)

    monkeypatch.setattr(train, "unroll_loss", spy)
    one_batch({"grad_accum": 2})
    assert sizes == [1, 1]


class _Indexed(torch.utils.data.Dataset):
    """8 tiles; the third item is the tile index (oof_y0 only tests fold == 0), recorded by a spy."""
    epoch = 0

    def __init__(self):
        g = torch.Generator().manual_seed(5)
        self.f = torch.rand(8, 8, 4, 4, generator=g).half()
        _, self.lab, _ = batch(8)

    def __len__(self):
        return 8

    def __getitem__(self, i):
        return self.f[i], self.lab[i], i


def _fit_trace(run_dir, extra, steps=8):
    """Per-step (tile indices, loss) of a 2-epoch fit (4 batches per epoch)."""
    seen, orig = [], train.forward_backward

    def spy(model, f, lab, fold, *a, **kw):
        loss, k = orig(model, f, lab, fold, *a, **kw)
        seen.append((fold.tolist(), loss.item()))
        return loss, k

    run_dir.mkdir()
    train.forward_backward = spy
    try:
        torch.manual_seed(0)
        heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
        train.fit({**V1, "p_k6": 0.0, **extra}, _Indexed(), heads, "cpu", run_dir, lambda: build_refiner(8),
                  max_steps=steps)
    finally:
        train.forward_backward = orig
    return seen


@pytest.fixture(scope="module")
def v1_trace(tmp_path_factory):
    return _fit_trace(tmp_path_factory.mktemp("v1trace") / "run", {})


def test_signals_leave_main_generator_and_batch_order_untouched(tmp_path, v1_trace):
    """I1: a training arm with every signal on (except the placebo) loads v1's batches in v1's order."""
    arm = {**ON, "y0_noise": {"p": 0.5}, "grid_flip": {"p": 0.5}, "feat_mask": {"p": 0.5}}
    del arm["placebo_draw"]
    got = _fit_trace(tmp_path / "arm", arm)
    assert [b for b, _ in got] == [b for b, _ in v1_trace]
    assert [x for _, x in got] != [x for _, x in v1_trace]
    assert [b for b, _ in v1_trace[:4]] != [b for b, _ in v1_trace[4:]]  # reshuffled per epoch


def test_placebo_draw_changes_loss(tmp_path, v1_trace):
    """Extra main-generator draw per batch: epoch 1 identical (p_k6 = 0); epoch 2 order and loss differ."""
    got = _fit_trace(tmp_path / "pl", {"placebo_draw": True})
    assert got[:4] == v1_trace[:4]
    assert [b for b, _ in got[4:]] != [b for b, _ in v1_trace[4:]]
    assert [x for _, x in got[4:]] != [x for _, x in v1_trace[4:]]


def test_sig_gen_saved_and_restored_on_resume(tmp_path, monkeypatch):
    from roadseg import signals
    cfg = {**V1, "y0_noise": {"p": 1.0}}
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    train.fit(cfg, _Toy(), heads, "cpu", tmp_path, lambda: build_refiner(8), max_steps=2)
    saved = torch.load(tmp_path / "resume.pt", weights_only=False)["sig_gen"]
    fresh = torch.Generator().manual_seed(cfg["seed"] + 1_000_003).get_state()
    assert not torch.equal(saved, fresh)  # the signal drew from sig_gen
    states, orig = [], signals.corrupt_y0

    def spy(y0, gt, gen, **kw):
        states.append(gen.get_state().clone())
        return orig(y0, gt, gen, **kw)

    monkeypatch.setattr(signals, "corrupt_y0", spy)
    train.fit(cfg, _Toy(), heads, "cpu", tmp_path, lambda: build_refiner(8), max_steps=4, resume=True)
    assert torch.equal(states[0], saved)


class _StepSpy:
    """Wraps model.step; records whether each step's output logits carry a graph."""

    def __init__(self, model):
        self.model, self.orig, self.grads = model, model.step, []
        model.step = self

    def __call__(self, *a):
        z, y = self.orig(*a)
        self.grads.append(y.requires_grad)
        return z, y


def _prog_setup():
    from roadseg.losses import targets
    torch.manual_seed(0)
    f, lab, _ = batch()
    model = build_refiner(8).train()
    model.readout.weight.data.normal_(0, 0.05)
    gt, valid = targets(lab)
    return model, f, torch.randn(2, 1, 64, 64), gt, valid


def test_progress_first_n_steps_have_no_grad():
    """With grad enabled: the n warm-up steps carry no graph, the k scored steps do (drawn and forced)."""
    model, f, y0, gt, valid = _prog_setup()
    seed = next(s for s in range(100)
                if int(torch.randint(0, 6, (1,), generator=torch.Generator().manual_seed(s))))
    g = torch.Generator().manual_seed(seed)
    n = int(torch.randint(0, 6, (1,), generator=g))
    k = int(torch.randint(1, 6 - n + 1, (1,), generator=g))
    spy = _StepSpy(model)
    loss = train.progress_loss(model, f, y0, gt, valid, 3, (1.0, 1.0, 0.5), 6,
                               torch.Generator().manual_seed(seed))
    assert n >= 1 and spy.grads == [False] * n + [True] * k and loss.requires_grad
    spy.grads.clear()
    train.progress_loss(model, f, y0, gt, valid, 3, (1.0, 1.0, 0.5), 6, None, force=[2, 3])
    assert spy.grads == [False, False, True, True, True]


def test_progress_force_uses_given_draw_and_validates():
    import pytest
    model, f, y0, gt, valid = _prog_setup()
    g = torch.Generator().manual_seed(0)
    before = g.get_state()
    spy = _StepSpy(model)
    train.progress_loss(model, f, y0, gt, valid, 3, (1.0, 1.0, 0.5), 6, g, force=[0, 6])
    assert spy.grads == [True] * 6 and torch.equal(g.get_state(), before)  # forced: nothing drawn
    for bad in ([0, 7], [6, 1], [1, 0], [-1, 2], [1]):
        with pytest.raises(ValueError, match="force"):
            train.progress_loss(model, f, y0, gt, valid, 3, (1.0, 1.0, 0.5), 6, g, force=bad)


def test_progress_backward_is_split_with_same_gradient(monkeypatch):
    """The unroll graph is backpropagated (freed) before the progress graph is built; same gradient."""
    from roadseg.losses import targets
    prog = {"m": 6, "alpha": 0.5, "force": [0, 6]}
    seen, orig = [], train.progress_loss

    def spy(model, *a, **kw):
        seen.append(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))
        return orig(model, *a, **kw)

    monkeypatch.setattr(train, "progress_loss", spy)
    loss, _, grads = one_batch({"progress": prog, "edge_w": 10.0})
    assert seen == [True]
    monkeypatch.setattr(train, "progress_loss", orig)
    # reference: one combined backward through unroll_loss on the same inputs
    torch.manual_seed(0)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    model = build_refiner(8).train()
    model.readout.weight.data.normal_(0, 0.05)
    f, lab, fold = batch()
    y0 = train.oof_y0(heads, f, fold, lab.shape[-2:])
    gt, valid = targets(lab)
    w = train.pick_weights(torch.Generator().manual_seed(0), V1)
    ref = train.unroll_loss(model, f, y0, gt, valid, w, 16, V1["loss_weights"],
                            config={"progress": prog, "edge_w": 10.0},
                            sig_gen=torch.Generator().manual_seed(1))
    ref.backward()
    ref_grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    assert abs(loss - ref.item()) < 1e-5 * abs(ref.item())
    assert torch.allclose(grads, ref_grads, rtol=1e-4, atol=1e-7)


def test_step0_shares_sum_to_one_under_grad_accum_and_progress(tmp_path):
    import json
    torch.manual_seed(0)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    cfg = {**V1, "edge_w": 10.0, "fixed_point_w": 0.2, "progress": {"m": 6, "alpha": 0.5}, "grad_accum": 2}
    train.fit(cfg, _Toy(), heads, "cpu", tmp_path, lambda: build_refiner(8), max_steps=1)
    shares = json.loads((tmp_path / "loss_log.json").read_text())[0]["shares"]
    assert set(shares) == {"step", "edge", "fixed_point", "progress"}
    assert abs(sum(shares.values()) - 1) < 1e-5 and all(v > 0 for v in shares.values())


def test_random_signals_require_sig_gen():
    from roadseg.losses import targets
    with pytest.raises(ValueError, match="sig_gen"):
        train.pick_weights(torch.Generator().manual_seed(0), {**V1, "random_k": {"kmax": 6}})
    model, f, y0, gt, valid = _prog_setup()
    gt, valid = targets(batch()[1])
    for extra in ({"progress": {"m": 6}}, {"answer_subset": {"pmax": 0.5}}):
        with pytest.raises(ValueError, match="sig_gen"):
            train.unroll_loss(model, f, y0, gt, valid, [0.5, 0.5], 3, (1.0, 1.0, 0.5), config=extra)


@pytest.mark.parametrize("key,bad", [
    ("progress", {"m": 6, "alhpa": 0.5}), ("grid_flip", {"q": 0.5}), ("y0_noise", {"pp": 1.0}),
    ("feat_mask", {"blocks": 2}), ("answer_subset", {"p": 0.5}), ("random_k", {"k": 6}), ("random_k", {}),
    ("progress", [6]), ("aux", {"orient_w": 0.5}), ("aux", {"orient_w": 0.5, "conn_w": 0, "bins": 18}),
    ("aux", 0.5),
])
def test_unknown_signal_subkeys_raise(key, bad, tmp_path):
    with pytest.raises(ValueError, match=key):
        one_batch({key: bad})
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    with pytest.raises(ValueError, match=key):
        train.fit({**V1, key: bad}, _Toy(), heads, "cpu", tmp_path, lambda: build_refiner(8), max_steps=1)
    assert not list(tmp_path.rglob("*.safetensors"))


def flip_tileset(tmp_path, n=8):
    """Asymmetric mask (road in the top-left block); clean cache 0, hflip cache 1, vflip cache 2."""
    key = cache.CacheKey("toy", "0" * 64, "none")
    m = np.zeros((16, 24), np.uint8)
    m[0:8, :12] = 3
    tiles = []
    for i in range(n):
        name = f"{i:03d}.png"
        mask = tmp_path / "masks" / name
        mask.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(m).save(mask)
        t = data.Tile("train", "urban", name, mask, mask, "img-sha", "mask-sha")
        for v, val in (("clean", 0), ("aug_hflip", 1), ("aug_vflip", 2)):
            cache.write(cache.path_for(tmp_path / "feat", key, t, v), torch.full((2, 2, 2), val).half(), key,
                        "img-sha")
        tiles.append(t)
    return train.TileSet(tiles, key, tmp_path / "feat", seed=0), torch.from_numpy(m)


def test_flip_cache_labels_follow_the_cache_variant(tmp_path):
    ts, m = flip_tileset(tmp_path)
    ts.flip_p = 1.0
    seen = set()
    for ts.epoch in range(3):
        for i in range(len(ts)):
            f, lab, _ = ts[i]
            v = int(f.float().mean())
            seen.add(v)
            assert v in (1, 2) and torch.equal(lab, signals.flip(m, v))  # same flip as the image
    assert seen == {1, 2} and not torch.equal(signals.flip(m, 1), signals.flip(m, 2))


def test_flip_cache_off_or_p0_is_v1_and_p_fraction_mixes(tmp_path):
    ts, m = flip_tileset(tmp_path)
    for p in (None, 0.0):
        ts.flip_p = p
        assert all(int(ts[i][0].float().mean()) == 0 and torch.equal(ts[i][1], m) for i in range(len(ts)))
    ts.flip_p = 0.5
    vals = [int(ts[i][0].float().mean()) for i in range(len(ts))]
    assert 0 in vals and any(v > 0 for v in vals)


def test_flip_cache_stress_sample_is_not_flipped(tmp_path):
    ts, m = flip_tileset(tmp_path)
    ts.stress_root, ts.stress_fraction, ts.flip_p = tmp_path / "stress", 1.0, 1.0
    for t in ts.tiles:  # stress cache + image for every tile
        img = ts.stress_root / "images" / f"{data.tile_id(t)}.png"
        img.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((4, 6), np.uint8)).save(img)
        path = cache.path_for(tmp_path / "feat", ts.key, t, "stress1001")
        cache.write(path, torch.full((2, 2, 2), 7).half(), ts.key, data.sha256(img))
    assert all(int(ts[i][0].float().mean()) == 7 and torch.equal(ts[i][1], m) for i in range(len(ts)))


def test_flip_cache_aux_targets_come_from_flipped_labels(tmp_path):
    from roadseg.aux import targets_from_labels
    ts, m = flip_tileset(tmp_path)
    ts.flip_p, ts.aux = 1.0, True
    f, lab, _, tg = ts[0]
    assert set(tg) == {"orient", "conn", "conn_valid"}
    for k, v in targets_from_labels(lab.numpy()).items():
        assert torch.equal(tg[k], v)
    raw = targets_from_labels(m.numpy())
    assert any(not torch.equal(tg[k], raw[k]) for k in raw)  # flipped, not the raw mask


def test_flip_cache_key_registered_and_validated():
    assert "flip_cache" in train.CONFIG_KEYS
    train.check_signals({"flip_cache": {"p": 0.5}})
    for bad in ({"flip_cache": {}}, {"flip_cache": {"q": 1}}, {"flip_cache": 0.5}):
        with pytest.raises(ValueError):
            train.check_signals(bad)


def test_fit_names_a_deleted_aug_cache_dir_before_training(tmp_path):
    ts, _ = flip_tileset(tmp_path)  # caches: clean, aug_hflip, aug_vflip; no rotation caches
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    with pytest.raises(FileNotFoundError, match=r"aug_rot180.*deleted on 2026-10-31.*VARIANT=aug_rot180"):
        train.fit({**V1, "rot_cache": {"p": 0.5}}, ts, heads, "cpu", tmp_path / "r1",
                  lambda: build_refiner(8), max_steps=1)
    shutil.rmtree(cache.path_for(tmp_path / "feat", ts.key, ts.tiles[0], "aug_vflip").parents[1])
    with pytest.raises(FileNotFoundError, match="aug_vflip"):
        train.fit({**V1, "flip_cache": {"p": 0.5}}, ts, heads, "cpu", tmp_path / "r2",
                  lambda: build_refiner(8), max_steps=1)
    train.require_aug_caches({**V1}, ts)  # no flip_cache / rot_cache configured: never checks the dirs


def test_loader_workers_follows_sge_slots():
    from roadseg.train import loader_workers
    assert loader_workers({"NSLOTS": "3"}) == 2
    assert loader_workers({"NSLOTS": "1"}) == 0
    assert loader_workers({"NSLOTS": "16"}) == 4
    assert loader_workers({}) == 2


def test_frozen_encode_follows_the_encoder_select_redirect(monkeypatch):
    """D046: enrich re-encodes raw pixels on the fly, so a side-track job's ROADSEG_ENCODER_MODULE
    redirect (T8, roadseg/encoder_select.py) must reach this path too, not just the cache-reading one."""
    from roadseg import encoder_select

    calls = []

    class _StandIn:
        @staticmethod
        def load_encoder(device):
            calls.append(("load_encoder", device))
            return "stand-in-encoder"

        @staticmethod
        def encode(enc, rgb):
            calls.append(("encode", enc, rgb))
            return "stand-in-features"

    monkeypatch.setattr(encoder_select, "active_encoder", _StandIn)
    encode_fn = train.frozen_encode("cpu")
    assert calls == [("load_encoder", "cpu")]
    out = encode_fn("rgb-tensor")
    assert out == "stand-in-features"
    assert calls[-1] == ("encode", "stand-in-encoder", "rgb-tensor")
