"""V2Refiner (roadseg/v2.py): architecture options, CPU tests through the staff runner."""
import numpy as np
import pytest
import torch
from predict import predict_tensor  # staff
from submission.refiner import LoopRefiner

from roadseg.v2 import V2Options, V2Refiner, build_v2

C = 8


def _inputs(b=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, C, 4, 4, generator=g), torch.randn(b, 1, 64, 64, generator=g) * 3


def _run(model, f, y, k):
    z = model.initialize(f, y)
    outs = []
    for _ in range(k):
        z, y = model.step(f, z, y)
        outs.append((z, y))
    return outs


def _liven(model):
    """Readouts start near 0; make the output depend visibly on every layer."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith(("readout", "smooth")):
                p.normal_(0, 0.05)


def test_defaults_equal_loop_refiner():
    torch.manual_seed(0)
    v2, loop = V2Refiner(C).eval(), LoopRefiner(C).eval()
    sv, sl = v2.state_dict(), loop.state_dict()
    assert {k: v.shape for k, v in sv.items()} == {k: v.shape for k, v in sl.items()}
    _liven(loop)
    v2.load_state_dict(loop.state_dict())
    f, y0 = _inputs()
    with torch.no_grad():
        for (za, ya), (zb, yb) in zip(_run(v2, f, y0, 3), _run(loop, f, y0, 3), strict=True):
            assert torch.equal(za, zb) and torch.equal(ya, yb)
        assert not torch.equal(ya, y0)  # liveness


def test_defaults_same_init_stream():
    torch.manual_seed(3)
    a = V2Refiner(C).state_dict()
    torch.manual_seed(3)
    b = LoopRefiner(C).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in b)


OPTION_CASES = [
    ({"state": "none"}, {}), ({"gate": True}, {}), ({"smooth": True}, {}),
    ({"readout": "icnr"}, {}), ({"readout": "convex"}, {}), ({"readout": "twostage"}, {}),
    ({"ffn": "mixffn"}, {}), ({"local": "dw7"}, {}), ({"local": "strip"}, {}),
    ({"axial": True}, {}), ({"cap": 2.0}, {}), ({"placebo_param": True}, {}),
    ({}, {"n_global": 0}), ({}, {"depth": 1}), ({}, {"window": 4}), ({}, {"d": 96}),
    ({"axial": True, "ffn": "mixffn", "local": "strip"}, {"n_global": 0, "depth": 1}),
]


@pytest.mark.parametrize("opts,model", OPTION_CASES, ids=lambda x: ",".join(f"{k}={v}" for k, v in x.items()))
def test_each_option_builds_and_steps(opts, model):
    torch.manual_seed(0)
    m = build_v2(C, model, opts).eval()
    _liven(m)
    f, y0 = _inputs(b=2)
    with torch.no_grad():
        (_, y), = _run(m, f, y0, 1)
    assert y.shape == (2, 1, 64, 64) and torch.isfinite(y).all()
    assert not torch.equal(y, y0)  # liveness

    def base(_image):
        return f.clone(), y0.clone()
    trace, calls = predict_tensor(base, m, torch.zeros(2, 3, 64, 64), 3)
    assert calls == 3 and len(trace) == 4
    assert all(np.isfinite(t).all() for t in trace)


def test_backward_reaches_core_for_every_option():
    for opts, model in OPTION_CASES:
        torch.manual_seed(0)
        m = build_v2(C, model, opts).train()
        f, y0 = _inputs(b=2)
        (_, y), (_, y2) = _run(m, f, y0, 2)
        y2.square().mean().backward()
        missing = [n for n, p in m.core.named_parameters() if p.grad is None]
        assert not missing, (opts, model, missing)


@pytest.mark.parametrize("opts", [{"state": "none"}, {"gate": True}, {"state": "none", "gate": True}])
def test_prefix_consistency(opts):
    torch.manual_seed(0)
    m = build_v2(C, {}, opts).eval()
    _liven(m)
    f, y0 = _inputs()
    with torch.no_grad():
        k4, k2 = _run(m, f, y0, 4), _run(m, f, y0, 2)
    for (za, ya), (zb, yb) in zip(k4[:2], k2, strict=True):
        assert torch.equal(za, zb) and torch.equal(ya, yb)
    assert not torch.equal(k4[3][1], k4[1][1])


def test_state_none_ignores_state_content():
    torch.manual_seed(0)
    f, y0 = _inputs()
    none, carry = build_v2(C, {}, {"state": "none"}).eval(), build_v2(C, {}, {}).eval()
    carry.load_state_dict(none.state_dict())
    _liven(none)
    _liven(carry)
    carry.readout.load_state_dict(none.readout.state_dict())
    z = none.initialize(f, y0)
    with torch.no_grad():
        _, a = none.step(f, z, y0)
        _, b = none.step(f, torch.randn_like(z), y0)
        _, c = carry.step(f, torch.randn_like(z), y0)
    assert torch.equal(a, b)
    assert not torch.allclose(a, c)  # positive control: carry reads the state


def test_gate_update_rule():
    torch.manual_seed(0)
    m = build_v2(C, {}, {"gate": True}).eval()
    assert torch.all(m.gate.bias == -2)
    f, y0 = _inputs()
    with torch.no_grad():
        z = m.initialize(f, y0)
        z1, _ = m.step(f, z, y0)
        yt = m.ytok(m.unshuffle(torch.tanh(y0 / 4)).flatten(2).transpose(1, 2))
        x = z + torch.nn.functional.pad(m._context(f) + yt, (0, 0, 0, 4))
        c = m.core(x, 16, (4, 4))
        g = torch.sigmoid(m.gate(c))
    assert torch.allclose(z1, z + g * (c - z), atol=1e-6)


def test_delta_gate_update_rule():
    torch.manual_seed(0)
    m = build_v2(C, {}, {"delta_gate": True}).eval()
    assert torch.all(m.edit_gate.bias == 5) and torch.all(m.edit_gate.weight == 0)
    f, y0 = _inputs()
    with torch.no_grad():
        z = m.initialize(f, y0)
        _, y1 = m.step(f, z, y0)
        yt = m.ytok(m.unshuffle(torch.tanh(y0 / 4)).flatten(2).transpose(1, 2))
        x = z + torch.nn.functional.pad(m._context(f) + yt, (0, 0, 0, 4))
        c = m.core(x, 16, (4, 4))
        delta = m._decode(c[:, :16], 4, 4)
        gate = torch.sigmoid(m.shuffle(m.edit_gate(c[:, :16]).transpose(1, 2).reshape(c.shape[0], -1, 4, 4)))
        expected = y0 + 4 * torch.tanh(gate * delta / 4)
    assert torch.allclose(y1, expected, atol=1e-6)


def test_delta_gate_near_identity_at_init():
    """Weight 0 / bias 5 (sigmoid ~ 0.993): an untrained model is close to the ungated update, not
    suppressed to ~0 by an unlucky gate init (ReZero-style gates default the other way for a reason)."""
    torch.manual_seed(0)
    base = V2Refiner(C).eval()
    _liven(base)
    m = build_v2(C, {}, {"delta_gate": True}).eval()
    missing, unexpected = m.load_state_dict(base.state_dict(), strict=False)
    assert missing and not unexpected
    f, y0 = _inputs()
    with torch.no_grad():
        for (_, ya), (_, yb) in zip(_run(m, f, y0, 3), _run(base, f, y0, 3), strict=True):
            assert torch.allclose(ya, yb, atol=5e-2)
            assert not torch.equal(ya, yb)  # liveness: the gate still does something, just not much


IDENTITY_CASES = [{"smooth": True}, {"local": "dw7"}, {"local": "strip"}, {"placebo_param": True}]


@pytest.mark.parametrize("opts", IDENTITY_CASES)
def test_identity_inits(opts):
    torch.manual_seed(0)
    base = V2Refiner(C).eval()
    _liven(base)
    m = build_v2(C, {}, opts).eval()
    missing, unexpected = m.load_state_dict(base.state_dict(), strict=False)
    assert missing and not unexpected
    f, y0 = _inputs()
    with torch.no_grad():
        for (za, ya), (zb, yb) in zip(_run(m, f, y0, 3), _run(base, f, y0, 3), strict=True):
            assert torch.equal(za, zb) and torch.equal(ya, yb)


def test_placebo_shifts_init_stream_only():
    torch.manual_seed(0)
    a = V2Refiner(C)
    torch.manual_seed(0)
    b = build_v2(C, {}, {"placebo_param": True})
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sb) - set(sa) == {"placebo"} and torch.equal(sb["placebo"], torch.zeros(1))
    assert not torch.equal(sa["fproj.0.weight"], sb["fproj.0.weight"])  # stream shifted


def test_icnr_rows_equal():
    torch.manual_seed(0)
    w = build_v2(C, {}, {"readout": "icnr"}).readout.weight
    assert torch.equal(w, w[:1].expand_as(w)) and w.abs().max() < 1e-3 and w.abs().max() > 0


@pytest.mark.parametrize("readout", ["convex", "twostage"])
def test_new_readouts_start_near_zero(readout):
    torch.manual_seed(0)
    m = build_v2(C, {}, {"readout": readout}).eval()
    f, y0 = _inputs()
    with torch.no_grad():
        (_, y), = _run(m, f, y0, 1)
    d = (y - y0).abs().max()
    assert 0 < d < 1e-2


def test_convex_is_mask_weighted_neighbour_mix():
    torch.manual_seed(0)
    m = build_v2(C, {}, {"readout": "convex"}).eval()
    r = m.readout
    with torch.no_grad():
        r.mask.weight.zero_()
        r.mask.bias.zero_()  # uniform mask: delta = 3x3 mean of coarse, constant inside each token
        c = torch.randn(1, 16, 192)
        out = r(c, 4, 4)
        coarse = r.coarse(c).transpose(1, 2).reshape(1, 1, 4, 4)
        mean = torch.nn.functional.avg_pool2d(coarse, 3, 1, 1, count_include_pad=True)
    assert out.shape == (1, 1, 64, 64)
    up = mean.repeat_interleave(16, 2).repeat_interleave(16, 3)
    assert torch.allclose(out, up, atol=1e-6)


def test_cap():
    torch.manual_seed(0)
    m = build_v2(C, {}, {"cap": 2.0}).eval()
    with torch.no_grad():
        m.readout.weight.normal_(0, 10.0)
    f, y0 = _inputs()
    with torch.no_grad():
        (_, y), = _run(m, f, y0, 1)
    d = (y - y0).abs().max().item()
    assert 1.5 < d <= 2.0 + 1e-5


def test_axial_block_choice():
    assert build_v2(C, {"depth": 3}, {"axial": True}).axial_block == 1
    assert build_v2(C, {"depth": 1}, {"axial": True}).axial_block == 0
    assert build_v2(C, {"depth": 2}, {"axial": True}).axial_block == 0
    assert V2Refiner(C).axial_block is None


def test_axial_row_then_column_reaches_whole_grid():
    """One axial block lets a token see every grid token (row then column); a window block does not."""
    torch.manual_seed(0)
    model = {"depth": 1, "n_global": 0, "window": 4}
    for axial, expect_far in ((True, True), (False, False)):
        m = build_v2(C, model, {"axial": axial})
        x = torch.randn(1, 64, 192, requires_grad=True)
        m.core(x, 64, (8, 8))[0, 0].sum().backward()
        far = x.grad[0].abs().sum(-1).view(8, 8)[7, 7].item()
        assert (far > 0) == expect_far, (axial, far)


def test_unknown_option_rejected():
    with pytest.raises(ValueError):
        V2Options.from_dict({"gatee": True})
    with pytest.raises(ValueError):
        V2Options.from_dict({"readout": "bogus"})
    with pytest.raises(ValueError):
        V2Options.from_dict({"cap": 0})
    assert V2Options.from_dict({}) == V2Options()
    assert V2Options.from_dict({"gate": True, "cap": 2}).gate is True


def _count(m):
    return sum(p.numel() for p in m.parameters())


def test_param_caps():
    m = build_v2(C, {"d": 256, "depth": 6, "n_global": 16}, {"readout": "convex"})
    core, total = _count(m.core), _count(m)
    assert core <= 5e6 and total <= 1e7, (core, total)


def test_smooth_k5_is_zero_init_identity():
    torch.manual_seed(0)
    m = build_v2(C, {}, {"smooth": True, "smooth_k": 5}).eval()
    assert m.smooth.weight.shape == (1, 1, 5, 5) and not m.smooth.weight.any() and not m.smooth.bias.any()
    base = V2Refiner(C).eval()
    _liven(base)
    shared = {k: v for k, v in base.state_dict().items() if not k.startswith("smooth")}
    m.load_state_dict(shared, strict=False)
    f, y0 = _inputs()
    with torch.no_grad():
        for (za, ya), (zb, yb) in zip(_run(m, f, y0, 2), _run(base, f, y0, 2), strict=True):
            assert torch.equal(za, zb) and torch.equal(ya, yb)
    assert build_v2(C, {}, {"smooth": True}).smooth.weight.shape == (1, 1, 3, 3)


@pytest.mark.parametrize("bad", [{"smooth_k": 5},
                                 {"smooth": True, "smooth_k": 4},
                                 {"smooth": True, "smooth_k": True}, {"ytok": "bogus"}])
def test_new_option_values_rejected(bad):
    with pytest.raises(ValueError):
        V2Options.from_dict(bad)
    assert V2Options.from_dict({"smooth": True, "smooth_k": 5, "ytok": "skel"}).ytok == "skel"


def test_ytok_skel_shapes_and_param_count():
    plain, skel = build_v2(C, {}, {}), build_v2(C, {}, {"ytok": "skel"})
    assert skel.ytok.in_features == 512 and plain.ytok.in_features == 256
    assert _count(skel) - _count(plain) == 256 * skel.ytok.out_features
    assert set(skel.state_dict()) == set(plain.state_dict())


def test_ytok_skel_feeds_skeleton_and_is_deterministic():
    torch.manual_seed(0)
    m = build_v2(C, {}, {"ytok": "skel"}).eval()
    _, y0 = _inputs()
    y0 = torch.full_like(y0, -6)
    y0[..., 20:44, 28:36] = 6  # a vertical bar: skeleton is non-zero somewhere
    with torch.no_grad():
        a = m._answer_input(y0)
        assert a.shape == (1, 16, 512) and torch.equal(a, m._answer_input(y0))
        assert torch.equal(a[..., :256], m.unshuffle(torch.tanh(y0 / 4)).flatten(2).transpose(1, 2))
        assert a[..., 256:].abs().sum() > 0  # skeleton channels are live
        assert not a[..., 256:].isnan().any()


def test_ytok_skel_prefix_consistency_and_gradient():
    torch.manual_seed(0)
    m = build_v2(C, {}, {"ytok": "skel"}).eval()
    _liven(m)
    f, y0 = _inputs()
    with torch.no_grad():
        k4, k2, k1 = _run(m, f, y0, 4), _run(m, f, y0, 2), _run(m, f, y0, 1)
    for (za, ya), (zb, yb) in zip(k4[:2], k2, strict=True):
        assert torch.equal(za, zb) and torch.equal(ya, yb)
    assert torch.equal(k4[0][1], k1[0][1]) and not torch.equal(k4[3][1], k4[1][1])
    m.train()
    (_, _), (_, y2) = _run(m, f, y0, 2)
    y2.square().mean().backward()
    assert m.ytok.weight.grad[:, 256:].abs().sum() > 0  # gradient reaches the skeleton half of the tokeniser
