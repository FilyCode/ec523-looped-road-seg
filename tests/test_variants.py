"""E1 control: AvgPoolRefiner (roadseg/variants.py), CPU tests through the staff runner."""
import numpy as np
import pytest
import torch
from baseline import DemoBaseline  # staff
from predict import predict_tensor  # staff
from submission.refiner import LoopRefiner

from roadseg import unrolled
from roadseg.variants import AvgPoolRefiner


def _n(m):
    return sum(p.numel() for p in m.parameters())


def test_avgpool_param_delta():
    assert _n(LoopRefiner(5)) - _n(AvgPoolRefiner(5)) == 48960  # Linear(256,192) - Linear(1,192)


def test_avgpool_prefix_and_core_calls():
    torch.manual_seed(0)
    model = AvgPoolRefiner(5).eval()
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.05)
    base, x = DemoBaseline().eval(), torch.rand(1, 3, 128, 128)
    a, ca = predict_tensor(base, model, x, 2)
    b, cb = predict_tensor(base, model, x, 4)
    assert (ca, cb) == (2, 4) and (len(a), len(b)) == (3, 5)
    for u, v in zip(a, b[:3], strict=True):
        np.testing.assert_array_equal(u, v)
    assert not np.array_equal(b[4], b[0])  # liveness: K=4 differs from K=0


def test_avgpool_ignores_within_token_layout():
    torch.manual_seed(0)
    f, y1 = torch.randn(1, 5, 4, 4), torch.randn(1, 1, 64, 64) * 3
    perm = torch.randperm(256)
    y2 = torch.nn.functional.pixel_shuffle(torch.nn.functional.pixel_unshuffle(y1, 16)[:, perm], 16)
    assert not torch.equal(y1, y2)
    new = AvgPoolRefiner(5).eval()
    old = LoopRefiner(5).eval()
    old.load_state_dict({k: v for k, v in new.state_dict().items() if not k.startswith("ytok.")}
                        | {k: v for k, v in old.state_dict().items() if k.startswith("ytok.")})
    with torch.no_grad():
        for m in (new, old):
            m.readout.weight.normal_(0, 0.05)
        old.readout.load_state_dict(new.readout.state_dict())
        z1, _ = new.step(f, new.initialize(f, y1), y1)
        z2, _ = new.step(f, new.initialize(f, y2), y2)
        assert torch.allclose(z1, z2, atol=1e-5)
        o1, _ = old.step(f, old.initialize(f, y1), y1)
        o2, _ = old.step(f, old.initialize(f, y2), y2)
        assert (o1 - o2).abs().max() > 1e-3  # positive control: the main tokeniser sees the layout


def test_builder_variants():
    cfg = {"variant": "avgpool", "p_k6": 0.1, "step_weights": [1] * 4, "step_weights_k6": [1] * 6}
    assert type(unrolled.builder(cfg, 5)()) is AvgPoolRefiner
    with pytest.raises(ValueError):
        unrolled.builder({**cfg, "variant": "nope"}, 5)
