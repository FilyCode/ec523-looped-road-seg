"""Wave 5k: V2Options.damp (damped step size, roadseg/v2.py), scripts/eval_long_k.py (K = 0..16 evaluation).

The model-level damp tests build a V2Refiner and run PixelShuffle: on a node without AVX2 they fail with
"Your CPU does not support FBGEMM" (run them in a CPU job with -l avx2, scripts/qsub/test_suite.qsub).
The update function, the option validation, the guard and the evaluation with a fake model do not need it."""
import json

import numpy as np
import pytest
import torch
from baseline import DemoBaseline  # staff
from make_demo import generate  # staff
from metrics import Counts, image_counts, summarize  # staff
from torch import nn

from roadseg.v2 import V2Options, V2Refiner, bounded_update
from scripts import eval_long_k

CAP = 4.0


def _delta_prev():
    g = torch.Generator().manual_seed(0)
    return torch.randn(1, 1, 8, 8, generator=g) * 3, torch.randn(1, 1, 8, 8, generator=g) * 3


def test_damp_off_and_gamma_one_equal_the_old_update_bit_exact():
    delta, prev = _delta_prev()
    old = prev + CAP * torch.tanh(delta / CAP)
    for t in (0, 1, 5, 16):
        assert torch.equal(bounded_update(prev, delta, CAP, 1.0, t), old)


def test_damp_does_not_touch_step_zero():
    delta, prev = _delta_prev()
    assert torch.equal(bounded_update(prev, delta, CAP, 0.5, 0), prev + CAP * torch.tanh(delta / CAP))


def test_damp_shrinks_the_step_by_gamma_to_the_t():
    delta, prev = _delta_prev()
    full = bounded_update(prev, delta, CAP, 1.0, 3) - prev
    assert full.abs().max() > 1  # liveness: the undamped step is not ~0
    damped = bounded_update(prev, delta, CAP, 0.5, 3) - prev
    assert torch.allclose(damped, full * 0.125, atol=1e-6)
    assert damped.abs().max() <= CAP * 0.125


def test_damp_total_reach_is_a_geometric_series():
    """Even with every step saturated, K steps move a logit by at most cap * (1 - gamma^K) / (1 - gamma)."""
    gamma, k = 0.9, 16
    y = torch.zeros(1)
    for t in range(k):
        y = bounded_update(y, torch.full((1,), 1e4), CAP, gamma, t)
    assert float(y) == pytest.approx(CAP * (1 - gamma ** k) / (1 - gamma), rel=1e-5)
    assert float(y) < CAP / (1 - gamma)


@pytest.mark.parametrize("bad", [0, 0.0, -0.5, 1.5, True, "0.9", None, float("nan")])
def test_damp_option_validation(bad):
    with pytest.raises(ValueError, match="damp"):
        V2Options(damp=bad)


def test_damp_default_is_off_and_accepts_an_int_one():
    assert V2Options().damp == 1.0 and V2Options(damp=1).damp == 1.0
    assert V2Options.from_dict({"damp": 0.9}).damp == 0.9


C = 8


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, C, 4, 4, generator=g), torch.randn(1, 1, 64, 64, generator=g) * 3


def _trace(model, f, y, k):
    z, out = model.initialize(f, y), []
    with torch.no_grad():
        for _ in range(k):
            z, y = model.step(f, z, y)
            out.append(y)
    return out, z


def _live(opts):
    torch.manual_seed(0)
    m = V2Refiner(C, opts=V2Options(**opts)).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.startswith("readout"):
                p.normal_(0, 0.05)
    return m


def test_model_damp_one_equals_default_and_keeps_z_a_tensor():
    a, b = _live({}), _live({"damp": 1.0})
    f, y0 = _inputs()
    (ya, _), (yb, zb) = _trace(a, f, y0, 3), _trace(b, f, y0, 3)
    assert isinstance(zb, torch.Tensor) and all(torch.equal(p, q) for p, q in zip(ya, yb, strict=True))
    assert not torch.equal(ya[-1], y0)  # liveness


def test_model_damp_shrinks_later_steps_only_and_carries_t():
    a, b = _live({}), _live({"damp": 0.5})
    f, y0 = _inputs()
    (ya, _), (yb, zb) = _trace(a, f, y0, 3), _trace(b, f, y0, 3)
    assert zb.t == 3
    assert torch.equal(ya[0], yb[0])  # t = 0: gamma^0 = 1
    # step 2 starts from the same y (step 1 equal) and is scaled by 0.5: tokens differ afterwards, so compare
    # only the first damped step against the undamped step from the same state
    step_a = (ya[1] - ya[0]).abs().max()
    step_b = (yb[1] - yb[0]).abs().max()
    assert step_b < step_a


def test_model_damp_composes_with_convex_readout_and_the_recipe():
    """The current recipe (rgb_readout, smooth, mixffn, dw7) with readout convex and damp builds and steps."""
    opts = {"rgb_readout": True, "smooth": True, "ffn": "mixffn", "local": "dw7", "readout": "convex",
            "damp": 0.9}
    torch.manual_seed(0)
    m = V2Refiner(C, d=48, depth=1, heads=6, opts=V2Options(**opts)).eval()
    g = torch.Generator().manual_seed(1)
    f = torch.cat([torch.randn(1, C, 4, 4, generator=g), torch.randn(1, 3 * 256, 4, 4, generator=g)], 1)
    ys, z = _trace(m, f, torch.randn(1, 1, 64, 64, generator=g), 2)
    assert z.t == 2 and all(torch.isfinite(y).all() for y in ys)


# ---- scripts/eval_long_k.py -------------------------------------------------------------------------

def test_guard_passes_on_equal_a_and_fails_on_a_mismatch():
    rep = {str(k): {"overall": {"quality": 0.5 + k / 100}} for k in (0, 1, 2, 4, 8)}
    ok = eval_long_k.check_guard({k: 0.5 + k / 100 + 5e-7 for k in (0, 1, 2, 4, 8, 12)}, rep)
    assert sorted(ok) == ["0", "1", "2", "4", "8"]
    with pytest.raises(eval_long_k.LongKGuardError, match=r"differs.*\['4'\]"):
        eval_long_k.check_guard({0: 0.5, 1: 0.51, 2: 0.52, 4: 0.54 + 2e-6, 8: 0.58}, rep)


def test_guard_refuses_when_no_k_is_comparable():
    with pytest.raises(eval_long_k.LongKGuardError, match="compared no K"):
        eval_long_k.check_guard({12: 0.5}, {"4": {"overall": {"quality": 0.5}}})


class _Fake(nn.Module):
    """z counts the steps; step t moves every logit by 3 (t - 1), so the mask depends on K."""

    def __init__(self):
        super().__init__()
        self.core = nn.Linear(1, 1)

    def initialize(self, features, logits):
        return torch.zeros(1)

    def step(self, features, z, y):
        self.core(z[:1])
        return z + 1, y + 3.0 * (z - 1.0)


def _fake_run(tmp_path):
    demo = generate(tmp_path / "demo")
    ks = (0, 1, 2, 3, 4)
    rows = json.loads((demo / "manifest.json").read_text())
    base, total = DemoBaseline(), {k: Counts() for k in ks}
    for r in rows:  # expected A per K from the staff metric on the fake model, outside eval_long_k
        from PIL import Image
        image = torch.from_numpy(np.asarray(Image.open(demo / r["image"]).convert("RGB"), np.float32) / 255.0)
        _, y = base(image.permute(2, 0, 1)[None])
        labels = np.asarray(Image.open(demo / r["label"]))
        for k in ks:
            yk = y + sum(3.0 * (t - 1.0) for t in range(k))
            total[k] = total[k] + image_counts(torch.sigmoid(yk)[0, 0].numpy().astype(np.float32), labels)
    run = tmp_path / "run"
    (run / "eval_dev").mkdir(parents=True)
    (run / "ckpt.safetensors").write_bytes(b"x")
    report = {"variant": "v2", "manifest": str(demo / "manifest.json"),
              "checkpoint": str(run / "ckpt.safetensors"),
              "v2_options": {}, "ordinary": {str(k): {"overall": summarize(total[k])} for k in ks}}
    (run / "eval_dev" / "report.json").write_text(json.dumps(report))
    return run, report, total


def _build(report, device):
    return DemoBaseline(), _Fake()


def test_eval_long_k_matches_the_staff_pipeline_and_writes_the_report(tmp_path):
    run, _, total = _fake_run(tmp_path)
    res = eval_long_k.evaluate_long_k(run, ks=(0, 1, 2, 3, 4), device="cpu", workers=1, build=_build)
    saved = json.loads((run / "eval_dev_longk" / "report.json").read_text())
    assert saved["K"] == res["K"] and saved["guard"]["0"]["abs_diff"] <= 1e-6
    assert len({v["A"] for v in res["K"].values()}) > 1  # liveness: K changes the masks
    for k, c in total.items():
        s = summarize(c)
        assert res["K"][str(k)]["counts"] == s["counts"]
        assert res["K"][str(k)]["biou"] == s["boundary_iou"]
    assert all(v["holes_le16"] == 0 for v in res["K"].values())  # fake logits are constant per region


def test_eval_long_k_guard_failure_writes_no_output(tmp_path):
    run, report, _ = _fake_run(tmp_path)
    report["ordinary"]["2"]["overall"]["quality"] += 1e-3
    (run / "eval_dev" / "report.json").write_text(json.dumps(report))
    with pytest.raises(eval_long_k.LongKGuardError):
        eval_long_k.evaluate_long_k(run, ks=(0, 1, 2, 3, 4), device="cpu", workers=1, build=_build)
    assert not (run / "eval_dev_longk").exists()


def test_active_encoder_follows_the_encoder_select_redirect():
    """D048: eval_long_k.py's active_encoder must be the same object roadseg.encoder_select exposes (so a
    side-track job's ROADSEG_ENCODER_MODULE redirect, T8, is honoured when loading the baseline) -- not a
    separately bound roadseg.active_encoder, which this script used to import directly."""
    from roadseg import encoder_select
    assert eval_long_k.active_encoder is encoder_select.active_encoder
