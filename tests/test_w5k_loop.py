"""Wave-5k loop shaping (owner 2026-11-16): progress "window" (long progress loss: n detached steps, then
at most `window` steps with gradient, loss on the last one) and late_fixed_point (after n detached steps the
ground truth is fed as the answer and the change one more step makes is penalised). Each option absent must
leave training bit for bit as before. A small stand-in model (no pixel shuffle) keeps these tests runnable
on any CPU."""
import pytest
import torch

from roadseg import losses, train
from scripts import screen

LW = (1.0, 1.0, 0.5)


class _Toy(torch.nn.Module):
    """initialize/step with the refiner's shape contract on full-resolution maps. `init_w` is used only by
    initialize, `move` scales every step's update (0 = the step leaves y unchanged). Records, per step,
    whether the step ran with gradient and the answer it was fed."""

    def __init__(self, move=0.7):
        super().__init__()
        self.init_w = torch.nn.Parameter(torch.tensor(1.0))
        self.a = torch.nn.Parameter(torch.tensor(0.6))
        self.move = torch.nn.Parameter(torch.tensor(float(move)))
        self.grads, self.fed, self.outs = [], [], []

    def initialize(self, f, _y0):
        return self.init_w * f.mean(1, keepdim=True)

    def step(self, f, z, y):
        self.grads.append(torch.is_grad_enabled())
        self.fed.append(y.detach().clone())
        z = torch.tanh(self.a * z + 0.25 * torch.tanh(y / 4) + f[:, :1])
        y = y + 4.0 * torch.tanh(self.move * (z - 0.3) / 4.0)
        self.outs.append(y)
        return z, y


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.randn(2, 3, 32, 32, generator=g)
    lab = torch.ones(2, 32, 32, dtype=torch.uint8)
    lab[:, 10:16, :] = 3
    lab[1, :, 20:24] = 3
    lab[:, 28:, :4] = 0
    gt, valid = losses.targets(lab)
    return f, torch.randn(2, 1, 32, 32, generator=g), gt, valid


def _draw(model):
    """(n, k) read off the recorded steps: n steps without gradient, then k with."""
    n = model.grads.index(True) if True in model.grads else len(model.grads)
    k = len(model.grads) - n
    assert model.grads == [False] * n + [True] * k, f"grad steps are not one trailing block: {model.grads}"
    return n, k


# --- long progress loss (progress window) -------------------------------------------------------------------

# (n, k) drawn by progress_loss(m=6) with generator seeds 0..7, measured at ce31670 (before the window).
OLD_DRAWS_M6 = [(2, 4), (1, 5), (0, 4), (4, 1), (4, 1), (5, 1), (2, 2), (3, 2)]


def test_progress_without_window_draws_as_before():
    f, y0, gt, valid = _batch()
    got = []
    for s in range(8):
        m = _Toy()
        train.progress_loss(m, f, y0, gt, valid, 3, LW, 6, torch.Generator().manual_seed(s))
        got.append(_draw(m))
    assert got == OLD_DRAWS_M6, "progress_loss without a window no longer makes the pre-window (n, k) draws"


def test_progress_window_at_least_m_equals_no_window():
    f, y0, gt, valid = _batch()
    for s in range(8):
        a, b = _Toy(), _Toy()
        ga, gb = torch.Generator().manual_seed(s), torch.Generator().manual_seed(s)
        la = train.progress_loss(a, f, y0, gt, valid, 3, LW, 6, ga)
        lb = train.progress_loss(b, f, y0, gt, valid, 3, LW, 6, gb, window=6)
        assert torch.equal(la, lb) and torch.equal(ga.get_state(), gb.get_state()), \
            f"window = m changed the progress draw or loss at seed {s}"


def test_progress_window_caps_graded_steps_and_reaches_depth_m():
    f, y0, gt, valid = _batch()
    draws = []
    for s in range(300):
        m = _Toy()
        train.progress_loss(m, f, y0, gt, valid, 3, LW, 16, torch.Generator().manual_seed(s), window=4)
        draws.append(_draw(m))
    assert all(1 <= k <= 4 and n + k <= 16 for n, k in draws), "a draw broke k <= window or n + k <= m"
    assert max(n + k for n, k in draws) == 16 and max(k for _, k in draws) == 4
    assert max(n for n, _ in draws) == 15 and min(n for n, _ in draws) == 0


def test_progress_window_loss_is_the_last_step_and_detached_prefix_gets_no_gradient():
    f, y0, gt, valid = _batch()
    m = _Toy()
    loss = train.progress_loss(m, f, y0, gt, valid, 3, LW, 16, None, force=[9, 4], window=4)
    assert _draw(m) == (9, 4)
    assert torch.equal(loss, losses.step_loss(m.outs[-1], gt, valid, 3, LW)), "loss is not the last step's"
    loss.backward()
    assert m.init_w.grad is None, "the parameter used only before the window got a gradient"
    assert m.a.grad is not None and m.a.grad.abs() > 0


@pytest.mark.parametrize("force", [[0, 5], [13, 4], [16, 1], [3, 0]])
def test_progress_window_force_is_validated(force):
    f, y0, gt, valid = _batch()
    with pytest.raises(ValueError, match="window"):
        train.progress_loss(_Toy(), f, y0, gt, valid, 3, LW, 16, None, force=force, window=4)


def test_unroll_loss_passes_the_window():
    """unroll_loss hands config progress window to progress_loss: a force with k > window is refused there."""
    f, y0, gt, valid = _batch()
    m = _Toy()
    prog = {"m": 16, "alpha": 0.5, "window": 4}
    train.unroll_loss(m, f, y0, gt, valid, [1.0], 3, LW, config={"progress": {**prog, "force": [10, 4]}},
                      sig_gen=torch.Generator().manual_seed(0))
    assert m.grads == [True] + [False] * 10 + [True] * 4
    with pytest.raises(ValueError, match="window=4"):
        train.unroll_loss(_Toy(), f, y0, gt, valid, [1.0], 3, LW,
                          config={"progress": {**prog, "force": [0, 5]}},
                          sig_gen=torch.Generator().manual_seed(0))


def test_forward_backward_split_path_passes_the_window(monkeypatch):
    """forward_backward with grad_accum calls progress_loss itself; it must hand over the window too."""
    seen = []
    monkeypatch.setattr(train, "progress_loss",
                        lambda *a, **kw: seen.append((a, kw)) or torch.zeros((), requires_grad=True))
    monkeypatch.setattr(train, "unroll_loss", lambda *_a, **_kw: torch.zeros((), requires_grad=True))
    monkeypatch.setattr(train, "oof_y0", lambda _heads, f, _fold, hw: torch.zeros(f.shape[0], 1, *hw))
    cfg = {"epochs": 1, "step_weights": [1.0], "step_weights_k6": [1.0], "p_k6": 0.0, "cldice_iters": 3,
           "loss_weights": list(LW), "grad_accum": 2, "progress": {"m": 16, "alpha": 0.5, "window": 4}}
    lab = torch.ones(2, 8, 8, dtype=torch.uint8)
    train.forward_backward(_Toy(), torch.zeros(2, 3, 8, 8), lab, torch.tensor([0, 1]), None, cfg,
                           torch.Generator().manual_seed(0), torch.Generator().manual_seed(1))
    assert len(seen) == 2 and all(len(a) == 18 and a[14] == 4 and a[17] is None and not kw for a, kw in seen)


# --- late fixed point ---------------------------------------------------------------------------------------

def _late(model, cfg, seed=3, parts=None):
    f, y0, gt, valid = _batch()
    return train.unroll_loss(model, f, y0, gt, valid, [1.0], 3, LW, config=cfg,
                             sig_gen=torch.Generator().manual_seed(seed), parts=parts), gt


def test_late_fixed_point_is_zero_when_the_step_leaves_the_answer_unchanged():
    parts = {}
    on, _ = _late(_Toy(move=0.0), {"late_fixed_point": {"lam": 1.0, "nmax": 5}}, parts=parts)
    off, _ = _late(_Toy(move=0.0), {})
    assert parts["late_fixed_point"] == 0.0 and torch.equal(on, off)


def test_late_fixed_point_feeds_gt_after_a_detached_prefix_and_penalises_change():
    seen = []
    for s in range(40):
        m, parts = _Toy(), {}
        loss, gt = _late(m, {"late_fixed_point": {"lam": 1.0, "nmax": 5}}, seed=s, parts=parts)
        # step 0 is the unroll's (weights [1.0]); the rest is the late fixed-point block
        n, k = len(m.grads) - 2, 1
        assert m.grads == [True] + [False] * n + [True] * k, f"seed {s}: {m.grads}"
        assert torch.equal(m.fed[-1], 4 * (2 * gt - 1)), "the probed step was not fed the ground truth"
        assert parts["late_fixed_point"] == pytest.approx(float(losses.settle_loss(m.outs[-1], m.fed[-1],
                                                                                   _batch()[3])))
        assert parts["late_fixed_point"] > 0
        seen.append(n)
    assert set(seen) == set(range(6)), f"n should cover 0..nmax=5, got {sorted(set(seen))}"


def test_late_fixed_point_sends_no_gradient_into_the_prefix():
    """Only the late block contributes when the unroll weight is 0, so init_w (used only by initialize) must
    get no gradient once n >= 1."""
    s = next(s for s in range(50)
             if int(torch.randint(0, 6, (1,), generator=torch.Generator().manual_seed(s))))
    f, y0, gt, valid = _batch()
    m2 = _Toy()
    late = train.unroll_loss(m2, f, y0, gt, valid, [0.0], 3, LW, config={"late_fixed_point":
                             {"lam": 1.0, "nmax": 5}}, sig_gen=torch.Generator().manual_seed(s))
    late.backward()
    assert m2.grads[0] is True and m2.grads[-1] is True and len(m2.grads) >= 3
    assert m2.init_w.grad is None, "gradient reached the detached prefix (initialize)"
    assert m2.move.grad is not None and m2.move.grad.abs() > 0


def test_settle_loss_counts_only_valid_pixels_and_is_bounded():
    y_in = torch.full((1, 1, 4, 4), 4.0)
    y_out = y_in.clone()
    y_out[0, 0, 0, 0] = -4.0  # a flip on a valid pixel
    y_out[0, 0, 3, 3] = -4.0  # a flip on an ignore pixel
    valid = torch.ones(1, 1, 4, 4, dtype=torch.bool)
    valid[0, 0, 3, 3] = False
    d = float(torch.sigmoid(torch.tensor(4.0)) - torch.sigmoid(torch.tensor(-4.0))) ** 2
    assert float(losses.settle_loss(y_out, y_in, valid)) == pytest.approx(d / 15)
    assert float(losses.settle_loss(y_in, y_in, valid)) == 0.0


# --- config registry and checks -----------------------------------------------------------------------------

@pytest.mark.parametrize("extra,msg", [
    ({"progress": {"m": 16, "window": 0}}, "progress window"),
    ({"progress": {"m": 16, "window": 2.5}}, "progress window"),
    ({"late_fixed_point": {"lam": 1.0}}, "missing"), ({"late_fixed_point": {"lam": -1.0, "nmax": 3}}, "lam"),
    ({"late_fixed_point": {"lam": 1.0, "nmax": -1}}, "nmax"),
    ({"late_fixed_point": {"lam": 1.0, "nmax": 3, "x": 1}}, "unknown")])
def test_check_signals_refuses_bad_loop_options(extra, msg):
    with pytest.raises(ValueError, match=msg):
        train.check_signals({"epochs": 10, **extra})


def test_late_fixed_point_is_a_registered_key_and_needs_sig_gen():
    assert "late_fixed_point" in train.CONFIG_KEYS
    f, y0, gt, valid = _batch()
    with pytest.raises(ValueError, match="sig_gen"):
        train.unroll_loss(_Toy(), f, y0, gt, valid, [1.0], 3, LW,
                          config={"late_fixed_point": {"lam": 1.0, "nmax": 3}})


# --- screen arms --------------------------------------------------------------------------------------------

def test_w5k_option_values_and_probe():
    c = screen.make_config
    ref = c("w5e_ref")
    assert c("w5k_prog16")["progress"] == {**ref["progress"], "m": 16, "window": 4}
    assert c("w5k_latefp")["late_fixed_point"] == {"lam": 1.0, "nmax": 11}
    both = c("w5k_prog16_latefp")
    assert both["progress"] == c("w5k_prog16")["progress"]
    assert both["late_fixed_point"] == c("w5k_latefp")["late_fixed_point"]
    assert screen.probe_config("w5k_prog16")["progress"]["force"] == [0, 4]


@pytest.mark.parametrize("damp,refused", [(0.9, True), (1.0, False)])
def test_state_noise_is_refused_with_a_damp_that_makes_z_a_loop_state(damp, refused):
    cfg = {"epochs": 10, "v2": {"damp": damp}, "state_noise": {"p": 0.5, "sigma": 0.1}}
    if refused:
        with pytest.raises(ValueError, match=r"\['damp'\] cannot be combined with state_noise"):
            train.check_signals(cfg)
    else:
        train.check_signals(cfg)


@pytest.mark.parametrize("arm,v2", [("w5k_damp", {"damp": 0.9}), ("w5k_convex", {"readout": "convex"})])
def test_w5k_model_arms_build(arm, v2):
    from roadseg.v2 import build_v2
    cfg = screen.make_config(arm)
    assert cfg["v2"] == {**screen.make_config("w5e_ref")["v2"], **v2}
    train.check_signals(cfg)
    model = build_v2(8, cfg["model"], cfg["v2"])  # the builder roadseg/unrolled.py calls for a v2 config
    assert all(getattr(model.opts, k) == v for k, v in v2.items()), "the built model lost the arm's option"
