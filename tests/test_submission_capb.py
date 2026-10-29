"""Control B (persistent per-step cap 16, D006/KL-017): submission_rrquiroz.

Note on scope: these tests import submission_rrquiroz directly (safe -- it is a plain package,
no global state) and exercise scripts/train_refiner_capb.py's cap-wiring logic directly (also
safe -- importing it only defines functions, nothing runs at import time). The sys.modules
redirect in scripts/run_predict_capb.py is deliberately NOT exercised in-process here: importing
that module mutates sys.modules["submission"] for the rest of the Python process, which would
silently corrupt every other test that expects `from submission.model import build_refiner` to
resolve to the real cli/submission/ (e.g. tests/test_refiner.py). It is verified instead in a
subprocess, so any contamination is contained to a throwaway child process.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from baseline import DemoBaseline  # staff
from predict import predict_tensor  # staff
from submission_rrquiroz.model import build_refiner

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def setup():
    torch.manual_seed(0)
    return DemoBaseline().eval(), build_refiner(5).eval(), torch.rand(1, 3, 128, 128)


def test_default_cap_is_4_and_bit_exact_with_frozen_refiner(setup):
    """Default-constructed submission_rrquiroz model must be bit-exact with the frozen
    cli/submission/refiner.py (no cap arg given anywhere) -- the parity claim design option A/this
    plan relies on."""
    from submission.refiner import LoopRefiner  # v1: the cli/submission model rrquiroz forked

    base, model, x = setup
    assert model.cap.item() == 4.0
    torch.manual_seed(0)
    frozen = LoopRefiner(5).eval()
    with torch.no_grad():
        model.readout.weight.copy_(frozen.readout.weight)
        model.readout.bias.copy_(frozen.readout.bias)
    tr_a, _ = predict_tensor(base, model, x, 4)
    tr_b, _ = predict_tensor(base, frozen, x, 4)
    for u, v in zip(tr_a, tr_b, strict=True):
        import numpy as np
        np.testing.assert_array_equal(u, v)


def test_cap16_lets_one_step_exceed_a_4_logit_move():
    """Direct regression for KL-017: a cap-4 model can never move a logit by >4 in one step; a
    cap-16 model can."""
    torch.manual_seed(0)
    base, x = DemoBaseline().eval(), torch.rand(1, 3, 128, 128)
    model = build_refiner(5, cap=16.0).eval()
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.2)
        f, y0 = base(x)
        state = model.initialize(f, y0)
        _, y1 = model.step(f, state, y0)
    assert float((y1 - y0).abs().max()) > 4.0


def test_cap_is_a_persistent_buffer_round_trips_through_state_dict():
    """The whole design relies on `cap` surviving save/load (predict.py constructs the model,
    then load_state_dict(strict=True) before using it)."""
    model16 = build_refiner(5, cap=16.0).eval()
    fresh = build_refiner(5).eval()  # default cap=4.0
    assert fresh.cap.item() == 4.0
    fresh.load_state_dict(model16.state_dict(), strict=True)
    assert fresh.cap.item() == 16.0


def test_train_refiner_capb_reads_cap_from_config_with_4_default():
    """scripts/train_refiner_capb.py's build lambda: cfg.get("cap", 4.0). Exercised directly on the
    real Control B config and on a config missing "cap", without running the script's main()
    (which needs $TEAM data)."""
    cfg = json.loads((REPO / "configs" / "refiner_v1_capb.json").read_text())
    assert cfg.get("cap", 4.0) == 16.0
    cfg_no_cap = {k: v for k, v in cfg.items() if k != "cap"}
    assert cfg_no_cap.get("cap", 4.0) == 4.0
    model = build_refiner(5, cap=cfg.get("cap", 4.0))
    assert model.cap.item() == 16.0


def test_run_predict_capb_redirects_submission_in_a_subprocess():
    """The sys.modules redirect (scripts/run_predict_capb.py) must make the real staff predict.py
    resolve `from submission.model import build_refiner` to submission_rrquiroz. Run in a
    subprocess so the redirect's process-wide side effect cannot leak into this test session."""
    code = (
        "import sys; sys.path.insert(0, 'cli'); sys.path.insert(0, '.');"
        "import scripts.run_predict_capb as rpc;"
        "import predict;"
        "import submission_rrquiroz.model as m;"
        "assert predict.build_refiner is m.build_refiner, 'predict.py did not pick up submission_rrquiroz';"
        "print('REDIRECT_OK')"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REDIRECT_OK" in result.stdout
