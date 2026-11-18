"""Wave 3 families B/C: state_noise, resid_focus, answer_subset mode "road", aux dir_w (direction head)."""
import numpy as np
import pytest
import torch
from submission.model import K_FINAL, MIDWAY, build_refiner

from roadseg import aux, signals, train
from roadseg.encoders.dinov2 import H0Head
from roadseg.losses import masked_bce, step_loss, targets

V1 = {"seed": 11, "step_weights": [0.2, 0.2, 0.1, 0.5], "step_weights_k6": [0.2, 0.2, 0.1, 0.4, 0.05, 0.05],
      "p_k6": 0.0, "loss_weights": [1.0, 1.0, 0.5], "cldice_iters": 4, "batch_size": 2, "lr": 3e-4,
      "weight_decay": 0.05, "epochs": 1, "warmup_steps": 2, "ema_decay": 0.999, "stress_fraction": 0.25,
      "grad_clip": 1.0}
LW = (1.0, 1.0, 0.5)


def _labels(n):
    lab = torch.ones(n, 64, 64, dtype=torch.uint8)
    lab[:, 8:20, :] = 3
    lab[:, :, 40:52] = 3
    lab[:, 56:, :8] = 0
    return lab


class _Scripted:
    """Stand-in model: initialize returns `state`, step i returns the i-th scripted logits; records the state
    each step received."""

    def __init__(self, state, logits):
        self.state, self.logits, self.seen, self.i = state, logits, [], 0

    def initialize(self, f, y0):
        return self.state

    def step(self, f, state, y):
        self.seen.append(state)
        self.i += 1
        return state, self.logits[self.i - 1]


# ---- defaults are bit-identical --------------------------------------------------------------------------

def test_default_unroll_loss_and_head_init_pinned_to_pre_wave3_values():
    """Literals measured on the commit before this change (7839900): the new keys absent change nothing."""
    torch.manual_seed(0)
    model = build_refiner(8, MIDWAY).eval()  # literals measured on the midway (strip) architecture
    model.readout.weight.data.normal_(0, 0.05)
    f = torch.rand(2, 8, 4, 4)
    lab = torch.ones(2, 64, 64, dtype=torch.uint8)
    lab[:, 16:48] = 3
    lab[1, :8] = 0
    gt, valid = targets(lab)
    y0 = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        plain = train.unroll_loss(model, f, y0, gt, valid, [0.3, 0.0, 0.7], 3, LW)
        g = torch.Generator().manual_seed(7)
        subset = train.unroll_loss(model, f, y0, gt, valid, [0.3, 0.4, 0.3], 3, LW,
                                   config={"answer_subset": {"pmax": 0.5}}, sig_gen=g)
    assert plain.item() == pytest.approx(3.1422841548919678, abs=1e-6)
    assert subset.item() == pytest.approx(2.806338310241699, abs=1e-6)
    assert float(torch.rand(1, generator=g)) == pytest.approx(0.6679388284683228, abs=1e-7)  # draws unchanged
    torch.manual_seed(1)
    heads = aux.AuxHeads(8)
    assert sum(float(p.double().sum()) for p in heads.parameters()) == pytest.approx(-17.151386673998786)


# ---- state_noise -----------------------------------------------------------------------------------------

def _noised_states(p, sigma=1.0, b=40):
    state = torch.randn(b, 30, 50) * torch.rand(b, 1, 1) * 3  # per-sample scales differ
    f, gt = torch.zeros(b, 8, 4, 4), torch.ones(b, 1, 8, 8)
    model = _Scripted(state, [torch.zeros(b, 1, 8, 8)])
    train.unroll_loss(model, f, torch.zeros(b, 1, 8, 8), gt, gt > 0, [1.0], 3, LW,
                      config={"state_noise": {"p": p, "sigma": sigma}},
                      sig_gen=torch.Generator().manual_seed(3))
    return state, model.seen[0]


def test_state_noise_changes_only_chosen_samples_with_scaled_std():
    state, got = _noised_states(0.5)
    changed = (got != state).flatten(1).any(1)
    assert 8 < int(changed.sum()) < 32  # roughly half of 40
    assert torch.equal(got[~changed], state[~changed])
    ratio = (got - state)[changed].flatten(1).std(1) / state[changed].flatten(1).std(1)
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=0.15)  # sigma = 1 x per-sample std


def test_state_noise_p_zero_and_one_and_absent_key():
    state, got = _noised_states(0.0)
    assert torch.equal(got, state)
    state, got = _noised_states(1.0)
    assert bool((got != state).flatten(1).any(1).all())
    b = 3
    state = torch.randn(b, 6, 6)
    model = _Scripted(state, [torch.zeros(b, 1, 8, 8)])
    gt = torch.ones(b, 1, 8, 8)
    train.unroll_loss(model, torch.zeros(b, 8, 4, 4), torch.zeros_like(gt), gt, gt > 0, [1.0], 3, LW)
    assert model.seen[0] is state  # no config key: the state object goes through untouched


def test_state_noise_draws_from_sig_gen_not_global_rng_and_requires_it():
    b = 2
    gt = torch.ones(b, 1, 8, 8)
    cfg = {"state_noise": {"p": 1.0, "sigma": 1.0}}
    model = _Scripted(torch.randn(b, 6, 6), [torch.zeros(b, 1, 8, 8)])
    with pytest.raises(ValueError, match="sig_gen"):
        train.unroll_loss(model, torch.zeros(b, 8, 4, 4), torch.zeros_like(gt), gt, gt > 0, [1.0], 3, LW,
                          config=cfg)
    torch.manual_seed(0)
    before = torch.get_rng_state()
    model = _Scripted(torch.randn(b, 6, 6), [torch.zeros(b, 1, 8, 8)])
    torch.set_rng_state(before)  # the global stream the main loop uses must not move across the call
    train.unroll_loss(model, torch.zeros(b, 8, 4, 4), torch.zeros_like(gt), gt, gt > 0, [1.0], 3, LW,
                      config=cfg, sig_gen=torch.Generator().manual_seed(1))
    assert torch.equal(torch.get_rng_state(), before)
    model2 = build_refiner(8, K_FINAL).eval()  # model.initialize itself stays deterministic (tensor z)
    f = torch.rand(1, 8, 4, 4)
    y0 = torch.zeros(1, 1, 64, 64)
    assert torch.equal(model2.initialize(f, y0), model2.initialize(f, y0))


def test_state_noise_applies_at_progress_start():
    b = 4
    state = torch.randn(b, 6, 6)
    model = _Scripted(state, [torch.zeros(b, 1, 8, 8)])
    gt = torch.ones(b, 1, 8, 8)
    train.progress_loss(model, torch.zeros(b, 8, 4, 4), torch.zeros_like(gt), gt, gt > 0, 3, LW, 3,
                        torch.Generator().manual_seed(2), force=[0, 1], state_noise={"p": 1.0, "sigma": 1.0})
    assert not torch.equal(model.seen[0], state)


# ---- resid_focus -----------------------------------------------------------------------------------------

def test_resid_focus_weights_step_loss_by_previous_step_error():
    """gt = road everywhere. Step 0 logits give p = 0.8 on the left half, 0.4 on the right (error 0.2 / 0.6,
    mean 0.4; step 1's own error is 0.5). Step 1 logits are 0 (BCE = ln 2 per pixel). So the added term is
    lam * ln2 * mean(err) = lam * ln2 * 0.4, scaled by the step weight 0.5; step 0 gets nothing."""
    gt = torch.ones(1, 1, 8, 8)
    y_a = torch.zeros(1, 1, 8, 8)
    y_a[..., :4], y_a[..., 4:] = float(np.log(4.0)), float(np.log(2 / 3))  # sigmoid = 0.8 / 0.4

    def run(cfg):
        model = _Scripted(torch.zeros(1, 4, 4), [y_a, torch.zeros(1, 1, 8, 8)])
        parts = {}
        loss = train.unroll_loss(model, torch.zeros(1, 8, 4, 4), torch.zeros_like(gt), gt, gt > 0, [0.5, 0.5],
                                 3, LW, config=cfg, parts=parts)
        return loss.item(), parts

    base, _ = run(None)
    got, parts = run({"resid_focus": {"lam": 2.0}})
    assert got - base == pytest.approx(0.5 * 2.0 * np.log(2.0) * 0.4, rel=1e-5)
    assert parts["resid_focus"] == pytest.approx(0.5 * 2.0 * np.log(2.0) * 0.4, rel=1e-5)


def test_resid_focus_ignores_invalid_pixels_and_detaches_the_weight():
    gt = torch.ones(1, 1, 8, 8)
    valid = torch.ones(1, 1, 8, 8, dtype=torch.bool)
    valid[..., :4] = False
    y_a = torch.zeros(1, 1, 8, 8, requires_grad=True)
    y_b = torch.zeros(1, 1, 8, 8, requires_grad=True)
    model = _Scripted(torch.zeros(1, 4, 4), [y_a * 1.0, y_b * 1.0])
    train.unroll_loss(model, torch.zeros(1, 8, 4, 4), torch.zeros_like(gt), gt, valid, [0.0, 1.0], 3, LW,
                      config={"resid_focus": {"lam": 1.0}}).backward()
    assert y_a.grad is None or float(y_a.grad.abs().sum()) == 0.0  # weight err_{i-1} carries no gradient
    assert float(y_b.grad[..., :4].abs().sum()) == 0.0 and float(y_b.grad[..., 4:].abs().sum()) > 0


def test_masked_bce_weight_default_is_unchanged_and_scales_the_loss():
    lg, gt = torch.randn(2, 1, 4, 4), (torch.rand(2, 1, 4, 4) > 0.5).float()
    valid = torch.rand(2, 1, 4, 4) > 0.3
    base = masked_bce(lg, gt, valid)
    assert masked_bce(lg, gt, valid, weight=torch.ones_like(lg)) == base
    triple = masked_bce(lg, gt, valid, weight=torch.full_like(lg, 3.0))
    assert triple == pytest.approx(3 * base.item(), rel=1e-6)


def test_step_loss_untouched_by_resid_focus_at_step_zero():
    torch.manual_seed(0)
    model = build_refiner(8).eval()
    f, lab = torch.rand(1, 8, 4, 4), _labels(1)
    gt, valid = targets(lab)
    y0 = torch.zeros(1, 1, 64, 64)
    with torch.no_grad():
        a = train.unroll_loss(model, f, y0, gt, valid, [1.0], 3, LW)
        b = train.unroll_loss(model, f, y0, gt, valid, [1.0], 3, LW, config={"resid_focus": {"lam": 5.0}})
        z, y = model.step(f, model.initialize(f, y0), y0)
    assert torch.equal(a, b) and a.item() == pytest.approx(step_loss(y, gt, valid, 3, LW).item())


# ---- answer_subset mode "road" ----------------------------------------------------------------------------

def _road_gt():
    gt = torch.zeros(2, 1, 64, 64)
    gt[0, 0, 28:36, :] = 1  # horizontal road
    gt[0, 0, :, 12:18] = 1  # crossing vertical road -> junction
    gt[1, 0, 50:58, 20:60] = 1  # sample 1: one short road
    return gt


def test_road_mode_touches_only_blocks_containing_road_and_some_road():
    gt = _road_gt()
    y, y0 = torch.full((2, 1, 64, 64), 5.0), torch.zeros(2, 1, 64, 64)
    near = torch.nn.functional.max_pool2d(gt, 4).repeat_interleave(4, -2).repeat_interleave(4, -1) > 0
    touched_any, fracs = False, []
    for seed in range(30):
        out = signals.answer_subset(y, y0, torch.Generator().manual_seed(seed), pmax=1.0, mode="road", gt=gt)
        changed = out != y
        assert not bool((changed & ~near).any()), seed
        touched_any |= bool(changed.any())
        fracs.append(float((changed & (gt > 0)).sum() / (gt > 0).sum()))
    assert touched_any and 0 < max(fracs) < 1.0 and min(fracs) < 0.5


def test_road_mode_pmax_zero_noroad_and_determinism():
    gt = _road_gt()
    y, y0 = torch.full((2, 1, 64, 64), 5.0), torch.zeros(2, 1, 64, 64)
    assert torch.equal(signals.answer_subset(y, y0, torch.Generator().manual_seed(0), pmax=0.0, mode="road",
                                             gt=gt), y)
    none = torch.zeros_like(gt)
    assert torch.equal(signals.answer_subset(y, y0, torch.Generator().manual_seed(0), pmax=1.0, mode="road",
                                             gt=none), y)
    a = signals.answer_subset(y, y0, torch.Generator().manual_seed(4), pmax=1.0, mode="road", gt=gt)
    b = signals.answer_subset(y, y0, torch.Generator().manual_seed(4), pmax=1.0, mode="road", gt=gt)
    assert torch.equal(a, b)


def test_block_mode_is_default_and_road_mode_arguments_are_checked():
    y, y0 = torch.full((2, 1, 64, 64), 5.0), torch.zeros(2, 1, 64, 64)
    a = signals.answer_subset(y, y0, torch.Generator().manual_seed(2), pmax=0.5)
    b = signals.answer_subset(y, y0, torch.Generator().manual_seed(2), pmax=0.5, mode="block")
    assert torch.equal(a, b) and bool((a != y).any())
    with pytest.raises(ValueError, match="mode"):
        signals.answer_subset(y, y0, torch.Generator(), mode="roads")
    with pytest.raises(ValueError, match="needs gt"):
        signals.answer_subset(y, y0, torch.Generator(), mode="road")


def test_unroll_loss_passes_gt_to_road_mode():
    torch.manual_seed(0)
    model = build_refiner(8).eval()
    model.readout.weight.data.normal_(0, 0.05)
    f, lab = torch.rand(2, 8, 4, 4), _labels(2)
    gt, valid = targets(lab)
    y0 = torch.randn(2, 1, 64, 64)
    cfg = {"answer_subset": {"pmax": 1.0, "mode": "road"}}
    with torch.no_grad():
        a = train.unroll_loss(model, f, y0, gt, valid, [0.5, 0.5], 3, LW, config=cfg,
                              sig_gen=torch.Generator().manual_seed(1))
        base = train.unroll_loss(model, f, y0, gt, valid, [0.5, 0.5], 3, LW)
    assert torch.isfinite(a) and not torch.equal(a, base)


# ---- aux dir_w ---------------------------------------------------------------------------------------------

def _band(kind, size=128, half=6):
    m = np.zeros((size, size), bool)
    if kind == "h":
        m[size // 2 - half:size // 2 + half, :] = True
    for i in range(size):
        if kind == "up":
            m[size - 1 - i, max(0, i - half):i + half] = True
    return m


@pytest.mark.parametrize("kind,vec", [("h", (1.0, 0.0)), ("up", (0.0, 1.0))])
def test_direction_target_is_doubled_angle_vector(kind, vec):
    """Horizontal road: t = 0 -> (1, 0); up-right diagonal: t = 45 deg -> (cos 90, sin 90) = (0, 1)."""
    v, valid = aux.direction_target(_band(kind))
    assert valid.sum() > 20 and not bool(v[:, ~valid].any())
    mid = v[:, valid].median(1).values
    assert torch.allclose(mid, torch.tensor(vec), atol=0.1)


def test_direction_target_is_blind_to_the_sign_of_the_tangent():
    """Angles t and t + 180 deg (the road traced the other way) must give one vector: the encoding is
    (cos 2t, sin 2t), checked on the pixel angles the target is built from."""
    deg = aux._tangent_field(_band("up"))[0]
    for shift in (180.0, -180.0):
        a, b = np.radians(2 * deg), np.radians(2 * (deg + shift))
        assert np.allclose(np.cos(a), np.cos(b)) and np.allclose(np.sin(a), np.sin(b))
    assert not np.allclose(np.cos(np.radians(2 * deg)), np.cos(np.radians(2 * (deg + 90.0))))


@pytest.mark.parametrize("kind", ["h", "up"])
def test_direction_target_rotates_with_signals_dihedral(kind):
    """Rotating the mask by t rotates the target field and, for rot90 (angle + 90 -> doubled + 180), negates
    the vector; rot180 (angle + 180) leaves the vector unchanged."""
    m = torch.from_numpy(_band(kind))
    v0, ok0 = aux.direction_target(m.numpy())
    for t, sign in ((3, -1.0), (4, 1.0), (5, -1.0)):
        v1, ok1 = aux.direction_target(signals.dihedral(m, t).numpy())
        both = ok1 & signals.dihedral(ok0, t)
        both[:8], both[-8:], both[:, :8], both[:, -8:] = False, False, False, False  # skeleton end effects
        assert both.sum() > 20, t
        want = sign * signals.dihedral(v0, t)
        assert torch.allclose(v1[:, both], want[:, both], atol=0.15), t


def test_aux_loss_direction_term_and_gradient_reach_the_head():
    torch.manual_seed(0)
    lab = _labels(2)
    tg = aux.batch_targets(lab, direction=True)
    assert tg["dir"].shape == (2, 2, 16, 16) and tg["dir_valid"].shape == (2, 16, 16)
    heads = aux.AuxHeads(8, direction=True)
    z = torch.randn(2, 16, 8)
    only_dir = aux.aux_loss(heads, z, (4, 4), tg, 0, 0, 0.7)
    base = aux.aux_loss(heads, z, (4, 4), tg, 0.5, 0.25)
    both = aux.aux_loss(heads, z, (4, 4), tg, 0.5, 0.25, 0.7)
    assert only_dir > 0 and torch.allclose(both, base + only_dir)
    only_dir.backward()
    assert float(heads.direction.weight.grad.abs().sum()) > 0 and heads.orient.weight.grad is None
    empty = aux.batch_targets(torch.ones(1, 64, 64, dtype=torch.uint8), direction=True)
    assert float(aux.aux_loss(heads, z[:1], (4, 4), empty, 0, 0, 1.0)) == 0.0
    with pytest.raises(ValueError, match="direction"):
        aux.AuxHeads(8).dir_logits(z, (4, 4))


class _DirToy(torch.utils.data.Dataset):
    epoch = 0

    def __init__(self):
        g = torch.Generator().manual_seed(5)
        self.f, self.lab = torch.rand(4, 8, 4, 4, generator=g).half(), _labels(4)
        self.aux, self.aux_dir = False, False

    def __len__(self):
        return 4

    def __getitem__(self, i):
        item = (self.f[i], self.lab[i], i % 2)
        if not self.aux:
            return item
        return (*item, aux.targets_from_labels(self.lab[i].numpy(), direction=self.aux_dir))


def _fit(tmp_path, cfg, steps=2):
    torch.manual_seed(0)
    tmp_path.mkdir(parents=True, exist_ok=True)
    ds = _DirToy()
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    train.fit(cfg, ds, heads, "cpu", tmp_path, lambda: build_refiner(8), max_steps=steps)
    return torch.load(tmp_path / "resume.pt", weights_only=False)


def test_fit_with_dir_w_trains_the_dir_head_and_keeps_checkpoints_model_only(tmp_path):
    from safetensors.torch import load_file
    st = _fit(tmp_path / "dir", {**V1, "aux": {"orient_w": 0.5, "conn_w": 0.5, "dir_w": 1.0}})
    st0 = _fit(tmp_path / "nodir", {**V1, "aux": {"orient_w": 0.5, "conn_w": 0.5}})
    assert {"direction.weight", "direction.bias"} <= set(st["aux_heads"])
    assert not any(k.startswith("direction") for k in st0["aux_heads"])
    for name in ("refiner_ema", "last"):
        assert set(load_file(str(tmp_path / "dir" / f"{name}.safetensors"))) == set(st["model"])
    torch.manual_seed(V1["seed"])
    init = aux.AuxHeads(build_refiner(8).d, direction=True)
    assert not torch.equal(init.direction.weight, st["aux_heads"]["direction.weight"])
    assert len(st["opt"]["param_groups"][1]["params"]) == 6


def test_grid_flip_recomputes_dir_targets(monkeypatch):
    seen, orig = [], aux.aux_loss

    def spy(h, z, hw, tg, *a):
        seen.append(set(tg))
        return orig(h, z, hw, tg, *a)

    monkeypatch.setattr(train, "aux_loss", spy)
    torch.manual_seed(0)
    model, lab = build_refiner(8).train(), _labels(2)
    heads = aux.AuxHeads(model.d, direction=True)
    cfg = {**V1, "aux": {"orient_w": 0.5, "conn_w": 0.5, "dir_w": 1.0}, "grid_flip": {"p": 1.0}}
    train.forward_backward(model, torch.rand(2, 8, 4, 4), lab, torch.tensor([0, 1]),
                           [H0Head(8).eval().requires_grad_(False) for _ in range(2)], cfg, torch.Generator(),
                           torch.Generator().manual_seed(1),
                           aux=(heads, aux.batch_targets(lab, direction=True)))
    assert seen and all({"dir", "dir_valid"} <= s for s in seen)


# ---- config validation -------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad,match", [
    ({"state_noise": {"p": 0.5}}, "missing"),
    ({"state_noise": {"p": 1.5, "sigma": 0.1}}, "state_noise"),
    ({"state_noise": {"p": 0.5, "sigma": -1}}, "state_noise"),
    ({"state_noise": {"p": 0.5, "sigma": 0.1, "q": 1}}, "unknown"),
    ({"resid_focus": {"lam": -1}}, "lam"),
    ({"resid_focus": {}}, "missing"),
    ({"answer_subset": {"mode": "roads"}}, "mode"),
    ({"aux": {"orient_w": 1, "conn_w": 0, "dir_w": -1}}, "dir_w"),
    ({"aux": {"orient_w": 1, "dir_w": 1}}, "missing"),
])
def test_check_signals_rejects_bad_wave3_values(bad, match):
    with pytest.raises(ValueError, match=match):
        train.check_signals(bad)


def test_check_signals_accepts_wave3_keys_and_config_keys_list_them():
    cfg = {"state_noise": {"p": 0.5, "sigma": 0.1}, "resid_focus": {"lam": 1.0},
           "answer_subset": {"pmax": 0.5, "mode": "road"}, "aux": {"orient_w": 1, "conn_w": 0, "dir_w": 0.5}}
    train.check_signals(cfg)
    assert {"state_noise", "resid_focus"} <= train.CONFIG_KEYS
    subkeys = train.SIGNAL_SUBKEYS["answer_subset"]
    assert "gt" not in subkeys and "mode" in subkeys
