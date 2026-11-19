"""Wave-5 SAM (roadseg/train.py sam_backward, config "sam") and cross-step self-distillation
(losses.distill_loss, config "self_distill"), and the w5s_* arms. Each option absent must leave training bit
for bit as before (the pinned loss/gradient check is in tests/test_w5e_empty.py, OFF dict)."""
import json
import math

import pytest
import torch
from submission.model import K_FINAL, build_refiner

from roadseg import losses, train
from roadseg.encoders.dinov2 import H0Head
from scripts import screen
from tests.test_train import _Toy, v1_config

V1 = json.loads((screen.REPO / "configs" / "refiner_v1.json").read_text())
# every draw forward_backward makes is on: y0 noise, random K, grid flip, progress n / k
DRAWS = {"y0_noise": {"p": 1.0}, "random_k": {"kmax": 6}, "grid_flip": {"p": 1.0},
         "progress": {"m": 3, "alpha": 0.5}}


# --- sam_backward on a hand-computed quadratic --------------------------------------------------------------

A = torch.tensor([1.0, 3.0])  # L(w) = 0.5 * sum(A * w^2), so g(w) = A * w


def _quadratic(rho, adaptive, at_second=None):
    w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))

    def first():
        (0.5 * (A * w ** 2).sum()).backward()
        return "loss at w"

    def second():
        if at_second is not None:
            at_second.append(w.detach().clone())
        (0.5 * (A * w ** 2).sum()).backward()

    out = train.sam_backward([w], rho, adaptive, first, second, ())
    return w, out


@pytest.mark.parametrize("adaptive,e", [
    # g = (1, 6), ||g|| = sqrt(37): e = 0.1 * (1, 6) / sqrt(37)
    (False, [0.1 / math.sqrt(37), 0.6 / math.sqrt(37)]),
    # ASAM: |w| * g = (1, 12), norm sqrt(145); e = 0.1 * w^2 * g / sqrt(145) = 0.1 * (1, 24) / sqrt(145)
    (True, [0.1 / math.sqrt(145), 2.4 / math.sqrt(145)])])
def test_sam_step_is_the_optimizer_step_on_the_gradient_at_w_plus_e(adaptive, e):
    seen = []
    w, out = _quadratic(0.1, adaptive, seen)
    assert out == "loss at w"
    torch.testing.assert_close(seen[0], torch.tensor([1.0 + e[0], 2.0 + e[1]]))
    assert torch.equal(w.detach(), torch.tensor([1.0, 2.0])), "params not restored exactly to w"
    want_grad = torch.tensor([1.0 * (1.0 + e[0]), 3.0 * (2.0 + e[1])])  # g(w + e) = A * (w + e)
    torch.testing.assert_close(w.grad, want_grad)
    torch.optim.SGD([w], lr=1.0).step()
    torch.testing.assert_close(w.detach(), torch.tensor([1.0, 2.0]) - want_grad)


def test_sam_rho_zero_on_the_quadratic_keeps_the_gradient_at_w():
    w, _ = _quadratic(0.0, False)
    assert torch.equal(w.grad, torch.tensor([1.0, 6.0]))


def test_sam_skips_the_ascent_on_a_non_finite_gradient_norm():
    w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    calls = []

    def first():
        w.grad = torch.tensor([float("inf"), 1.0])

    train.sam_backward([w], 0.1, False, first, lambda: calls.append(1), ())
    assert not calls and torch.equal(w.detach(), torch.tensor([1.0, 2.0]))
    assert w.grad[0] == float("inf"), "the first-pass gradient must stay for the (unguarded) step"


def test_sam_raises_when_the_second_pass_draws_differently():
    w, gen = torch.nn.Parameter(torch.tensor([1.0, 2.0])), torch.Generator().manual_seed(0)

    def first():
        torch.rand(1, generator=gen)
        (w ** 2).sum().backward()

    def second():
        torch.rand(2, generator=gen)  # one draw more than the first pass
        (w ** 2).sum().backward()

    with pytest.raises(RuntimeError, match="same draws"):
        train.sam_backward([w], 0.1, False, first, second, (gen,))


def test_sam_leaves_params_without_a_gradient_alone():
    w, frozen = torch.nn.Parameter(torch.tensor([1.0, 2.0])), torch.nn.Parameter(torch.tensor([5.0]))
    seen = []

    def second():
        seen.append(frozen.detach().clone())
        (w ** 2).sum().backward()

    train.sam_backward([w, frozen], 0.1, True, lambda: (w ** 2).sum().backward(), second, ())
    assert frozen.grad is None and torch.equal(seen[0], torch.tensor([5.0]))


# --- sam_backward over forward_backward ---------------------------------------------------------------------

def _setup(extra):
    torch.manual_seed(0)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    model = build_refiner(8, K_FINAL).train()  # every parameter gets a grad (RECIPE's RGB guide does not)
    model.readout.weight.data.normal_(0, 0.05)
    lab = torch.ones(4, 64, 64, dtype=torch.uint8)
    lab[:2, 8:20, :] = 3
    lab[:2, :, 40:52] = 3
    lab[:, 56:, :8] = 0
    f = torch.rand(4, 8, 4, 4, generator=torch.Generator().manual_seed(7))
    gens = torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)
    cfg = {**V1, **extra}

    def fb(parts=None):
        return train.forward_backward(model, f, lab, torch.tensor([0, 1, 0, 1]), heads, cfg, *gens,
                                      parts=parts)
    return model, fb, gens


def _grads(model):
    return [p.grad.clone() for p in model.parameters() if p.grad is not None]


@pytest.mark.parametrize("extra", [DRAWS, {**DRAWS, "grad_accum": 2}])
def test_sam_rho_zero_equals_the_plain_step(extra):
    model, fb, gens = _setup(extra)
    plain_loss, plain_k = fb()
    plain, plain_states = _grads(model), [g.get_state() for g in gens]
    model, fb, gens = _setup(extra)
    loss, k = train.sam_backward(list(model.parameters()), 0.0, False, fb, fb, gens)
    assert (loss, k) == (plain_loss, plain_k)
    assert all(torch.equal(a, b) for a, b in zip(_grads(model), plain, strict=True))
    assert all(torch.equal(g.get_state(), s) for g, s in zip(gens, plain_states, strict=True))


def test_sam_second_pass_reuses_the_first_pass_draws(monkeypatch):
    calls, orig = [], train.unroll_loss

    def spy(model, f, y0, gt, valid, weights, *a, **kw):
        calls.append((f.clone(), y0.clone(), list(weights)))
        return orig(model, f, y0, gt, valid, weights, *a, **kw)

    monkeypatch.setattr(train, "unroll_loss", spy)
    model, fb, gens = _setup(DRAWS)
    w0 = [p.detach().clone() for p in model.parameters()]
    start = [g.get_state() for g in gens]
    train.sam_backward(list(model.parameters()), 0.05, False, fb, fb, gens)
    assert all(not torch.equal(g.get_state(), st) for g, st in zip(gens, start, strict=True)), \
        "a generator made no draw: the same-draws check is vacuous"
    assert len(calls) == 2
    (f1, y1, k1), (f2, y2, k2) = calls
    assert torch.equal(f1, f2) and torch.equal(y1, y2) and k1 == k2
    assert all(torch.equal(p, w) for p, w in zip(model.parameters(), w0, strict=True))
    model2, fb2, _ = _setup(DRAWS)
    fb2()
    assert any(not torch.equal(a, b) for a, b in zip(_grads(model), _grads(model2), strict=True)), \
        "rho 0.05 gave the plain gradient: the second pass did not run at w + e"


def test_sam_under_grad_accum_ascends_once_from_the_accumulated_gradient(monkeypatch):
    rho, extra = 0.05, {**DRAWS, "grad_accum": 2}
    model, fb, _ = _setup(extra)
    fb()
    g = _grads(model)
    w = [p.detach().clone() for p in model.parameters()]
    norm = math.sqrt(sum(float((x.double() ** 2).sum()) for x in g))
    want = [wi + rho * gi / norm for wi, gi in zip(w, g, strict=True)]  # every param has a grad here
    model, fb, gens = _setup(extra)
    n_unroll, orig = [], train.unroll_loss
    monkeypatch.setattr(train, "unroll_loss", lambda *a, **kw: n_unroll.append(1) or orig(*a, **kw))
    seen = []

    def second():
        seen.append([p.detach().clone() for p in model.parameters()])
        return fb()

    train.sam_backward(list(model.parameters()), rho, False, fb, second, gens)
    assert len(n_unroll) == 4, "expected 2 micro-batches x 2 passes"
    assert len(seen) == 1
    for got, exp in zip(seen[0], want, strict=True):
        torch.testing.assert_close(got, exp, rtol=1e-5, atol=1e-7)


def _fit(run_dir, extra, capsys):
    run_dir.mkdir()
    torch.manual_seed(0)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    cfg = {**v1_config(), "epochs": 2, "y0_noise": {"p": 1.0, "p_wipe": 0.5}, "progress": {"m": 3}, **extra}
    train.fit(cfg, _Toy(), heads, "cpu", run_dir, lambda: build_refiner(8))
    st = torch.load(run_dir / "resume.pt", weights_only=False)
    out = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("Y0_EMPTY")]
    return st, out


def test_fit_with_sam_rho_zero_equals_fit_without(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(train, "loader_workers", lambda: 0)
    a, out_a = _fit(tmp_path / "a", {}, capsys)
    b, out_b = _fit(tmp_path / "b", {"sam": {"rho": 0.0}}, capsys)
    c, _ = _fit(tmp_path / "c", {"sam": {"rho": 0.05}}, capsys)
    assert len(out_a) == 2 and out_a == out_b, "Y0_EMPTY counts differ (second pass counted?)"
    assert a["log"] == b["log"]
    for key in ("model", "ema"):
        assert all(torch.equal(a[key][n], b[key][n]) for n in a[key]), f"{key} differs at rho 0"
    assert any(not torch.equal(a["model"][n], c["model"][n]) for n in a["model"]), "rho 0.05 changed nothing"
    assert a["log"][0]["loss"] == c["log"][0]["loss"], "the logged loss must be the first pass's (at w)"


# --- self-distillation --------------------------------------------------------------------------------------

def _gt_valid():
    lab = torch.ones(2, 64, 64, dtype=torch.uint8)
    lab[:, 60:, :4] = 0
    lab[1, 10:14, :] = 3
    return losses.targets(lab)


def test_distill_loss_is_zero_with_zero_gradient_when_student_equals_teacher():
    _, valid = _gt_valid()
    y = torch.randn(2, 1, 64, 64, generator=torch.Generator().manual_seed(0)) * 4
    s = y.clone().requires_grad_(True)
    loss = losses.distill_loss(s, y, valid, tau=2.0)
    loss.backward()
    assert loss.item() == 0 and s.grad.abs().max() < 1e-7
    assert losses.distill_loss(y + 1.0, y, valid).item() > 0


def test_distill_loss_gradient_is_the_soft_target_bce_and_none_reaches_the_teacher():
    _, valid = _gt_valid()
    g = torch.Generator().manual_seed(1)
    s = torch.randn(2, 1, 64, 64, generator=g).requires_grad_(True)
    t = torch.randn(2, 1, 64, 64, generator=g).requires_grad_(True)
    losses.distill_loss(s, t, valid, tau=2.0).backward()
    assert t.grad is None
    # d/ds BCE(sigmoid(s / tau), q) = (sigmoid(s / tau) - q) / tau, averaged over the valid pixels
    q = torch.sigmoid(t.detach() / 2.0)
    want = (torch.sigmoid(s.detach() / 2.0) - q) / 2.0 * valid / valid.sum()
    torch.testing.assert_close(s.grad, want)
    assert s.grad[~valid.expand_as(s)].abs().max() == 0


def _unroll_spy(weights, steps, monkeypatch):
    torch.manual_seed(0)
    model = build_refiner(8).train()
    model.readout.weight.data.normal_(0, 0.05)
    ys, orig_step = [], model.step

    def step(f, state, y):
        state, y = orig_step(f, state, y)
        ys.append(y)
        return state, y

    model.step = step
    pairs, orig = [], losses.distill_loss
    monkeypatch.setattr(train, "distill_loss",
                        lambda s, t, *a, **kw: pairs.append((s, t)) or orig(s, t, *a, **kw))
    gt, valid = _gt_valid()
    f = torch.rand(2, 8, 4, 4, generator=torch.Generator().manual_seed(3))
    parts = {}
    cfg = {"self_distill": {"lam": 0.5, "steps": steps}}
    loss = train.unroll_loss(model, f, torch.zeros(2, 1, 64, 64), gt, valid, weights, 3, [1.0, 1.0, 0.5],
                             config=cfg, parts=parts)
    idx = [(next(i for i, y in enumerate(ys) if y is s), next(i for i, y in enumerate(ys) if y is t))
           for s, t in pairs]
    return loss, parts, idx


@pytest.mark.parametrize("weights,steps,want", [
    ([0.2, 0.2, 0.1, 0.5], [1, 2], [(0, 3), (1, 3)]),
    ([0.2, 0.2, 0.1, 0.5], [3], [(2, 3)]),
    ([0.2, 0.2, 0.5, 0.0], [1, 3], [(0, 2)]),  # teacher = last nonzero weight; step 3 is it, so skipped
    ([0.5, 0.5], [1, 2, 5], [(0, 1)]),  # random_k K = 2: step 2 is the teacher, step 5 not drawn
    ([1.0], [1, 2], []),
])
def test_self_distill_acts_on_listed_steps_before_the_last_weighted_one(weights, steps, want, monkeypatch):
    _, parts, idx = _unroll_spy(weights, steps, monkeypatch)
    assert sorted(idx) == want
    if want:
        assert parts["self_distill"] > 0
    else:
        assert "self_distill" not in parts


def test_self_distill_adds_its_part_to_the_unroll_loss(monkeypatch):
    with_sd, parts, _ = _unroll_spy([0.2, 0.2, 0.1, 0.5], [1, 2], monkeypatch)
    torch.manual_seed(0)
    model = build_refiner(8).train()
    model.readout.weight.data.normal_(0, 0.05)
    gt, valid = _gt_valid()
    f = torch.rand(2, 8, 4, 4, generator=torch.Generator().manual_seed(3))
    plain = train.unroll_loss(model, f, torch.zeros(2, 1, 64, 64), gt, valid, [0.2, 0.2, 0.1, 0.5], 3,
                              [1.0, 1.0, 0.5])
    assert with_sd.item() == pytest.approx(plain.item() + parts["self_distill"], rel=1e-6)


# --- config checks and arms ---------------------------------------------------------------------------------

@pytest.mark.parametrize("extra,msg", [
    ({"sam": {"adaptive": True}}, "missing"), ({"sam": {"rho": 0.05, "m": 2}}, "unknown"),
    ({"sam": {"rho": -0.1}}, "rho >= 0"), ({"sam": {"rho": 0.05, "adaptive": 1}}, "bool adaptive"),
    ({"self_distill": {"steps": [1]}}, "missing"), ({"self_distill": {"lam": -1.0}}, "lam >= 0"),
    ({"self_distill": {"lam": 0.5, "tau": 0.0}}, "tau > 0"),
    ({"self_distill": {"lam": 0.5, "steps": [0]}}, "1-based"),
    ({"self_distill": {"lam": 0.5, "steps": []}}, "non-empty")])
def test_check_signals_refuses_bad_sam_and_self_distill(extra, msg):
    with pytest.raises(ValueError, match=msg):
        train.check_signals({**V1, **extra})


def test_w5s_option_values():
    c = screen.make_config
    assert c("w5s_sam")["sam"] == {"rho": 0.05, "adaptive": False}
    assert c("w5s_asam")["sam"] == {"rho": 0.5, "adaptive": True}
    assert c("w5s_distill")["self_distill"] == {"lam": 0.5, "steps": [1, 2], "tau": 1.0}
    assert c("w5s_sam")["epochs"] == 10 and "grad_accum" not in c("w5s_sam")
