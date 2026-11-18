import numpy as np
import pytest
import torch
from baseline import DemoBaseline  # staff
from predict import predict_tensor  # staff
from submission.model import build_refiner
from submission.v2 import tokens_of


@pytest.fixture
def setup():
    torch.manual_seed(0)
    return DemoBaseline().eval(), build_refiner(5).eval(), torch.rand(1, 3, 128, 128)


def test_contract_core_once_and_prefix(setup):
    base, model, x = setup
    a, ca = predict_tensor(base, model, x, 2)
    b, cb = predict_tensor(base, model, x, 4)
    assert (ca, cb) == (2, 4) and (len(a), len(b)) == (3, 5)
    for u, v in zip(a, b[:3], strict=True):  # steps 0-2 of K=4 vs the K=2 run
        np.testing.assert_array_equal(u, v)


def test_k1_close_to_h0_at_init(setup):
    base, model, x = setup
    tr, _ = predict_tensor(base, model, x, 1)
    assert 0 < np.abs(tr[1] - tr[0]).max() < 1e-2


def test_state_changes_and_feedback_matters(setup):
    base, model, x = setup
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.05)      # make effects visible
        f, y0 = base(x)
        s0 = model.initialize(f, y0)
        s1, y1 = model.step(f, s0, y0)
        assert not torch.equal(tokens_of(s0), tokens_of(s1))
        _, ya = model.step(f, s1, y1)
        _, yb = model.step(f, s1, y0)
        assert not torch.equal(ya, yb)
        _, yc = model.step(f * 0.5, s1, y1)          # features are read every step
        assert not torch.equal(ya, yc)


def test_extrapolation_finite(setup):
    base, model, x = setup
    tr, calls = predict_tensor(base, model, x, 8)
    assert calls == 8 and np.isfinite(tr[-1]).all()


@pytest.mark.parametrize("shape", [(1, 3, 120, 120), (1, 3, 128, 100)])
def test_bad_shapes_raise(shape):
    model = build_refiner(5).eval()
    f = torch.rand(1, 5, shape[2] // 16, shape[3] // 16)
    y = torch.zeros(1, 1, *shape[2:])
    with pytest.raises(ValueError):
        model.initialize(f, y)
    good_y = torch.zeros(1, 1, f.shape[2] * 16, f.shape[3] * 16)
    with pytest.raises(ValueError):                 # step() checks on its own, too
        model.step(f, model.initialize(f, good_y), y)


def test_param_budget():
    from roadseg.active_encoder import CHANNELS  # budget follows the active encoder's width
    model = build_refiner(CHANNELS)
    core = sum(p.numel() for p in model.core.parameters())
    total = sum(p.numel() for p in model.parameters())
    assert core <= 5_000_000 and total <= 10_000_000


def test_initialize_does_not_call_core(setup):
    base, model, x = setup
    calls = []
    h = model.core.register_forward_hook(lambda *a: calls.append(1))
    model.initialize(*base(x))
    h.remove()
    assert calls == []
