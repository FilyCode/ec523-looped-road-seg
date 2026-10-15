import json

import numpy as np
import torch
from submission.model import build_refiner
from submission.refiner import LoopRefiner

from roadseg import cache
from scripts import gpu_checks as gc  # noqa: E402  (tests/conftest.py puts REPO on sys.path)


def test_cpu_smoke_runs_all_four_checks(tmp_path, capsys):
    out = tmp_path / "result.json"
    rc = gc.main(["--cpu-smoke", "--out", str(out)])
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("CHECK ")]
    assert [ln.split()[1] for ln in lines] == list(gc.CHECKS)          # exactly one line per check
    status = {ln.split()[1]: ln.split()[2] for ln in lines}
    assert status == {"prefix_bitexact": "PASS", "cache_equals_live": "PASS",
                      "memory_kmax": "SKIP", "overfit8": "PASS"}, lines
    assert rc == 0
    res = json.loads(out.read_text())
    assert res["mode"] == "cpu_smoke" and len(res["git_head"]) == 40
    assert set(res["checks"]) == set(gc.CHECKS)
    mem = res["checks"]["memory_kmax"]["numbers"]["runs"]
    assert [r["steps"] for r in mem] == [6, 4] and all(r["state"] == "no_cuda" for r in mem)
    ov = res["checks"]["overfit8"]["numbers"]
    assert all(r["last"] < 0.3 * r["first"] for r in ov["runs"])
    assert not torch.are_deterministic_algorithms_enabled()             # restored after the run


class _Leaky(LoopRefiner):
    """Hidden step counter that initialize() never resets: a K=4 run after a K=2 run diverges."""
    n = 0

    def step(self, features, state, previous_logits):
        self.n += 1
        z, y = super().step(features, state, previous_logits)
        return z, y + 0.01 * self.n


def test_prefix_check_can_fail():
    adapter, images = gc.smoke_adapter_and_images(2)
    torch.manual_seed(0)
    leaky = _Leaky(adapter.feature_channels).eval()
    status, detail, _ = gc.check_prefix(adapter, leaky, images)
    assert status == "FAIL" and "mismatch" in detail
    torch.manual_seed(0)
    frozen = build_refiner(adapter.feature_channels).eval()               # readout ~0: steps do nothing
    frozen.readout.weight.data.zero_()
    frozen.readout.bias.data.zero_()
    status, detail, _ = gc.check_prefix(adapter, frozen, images)
    assert status == "FAIL" and "do not change" in detail                # vacuous prefix is not a pass


def test_cache_check_can_fail(tmp_path):
    adapter, images = gc.smoke_adapter_and_images(2)
    good = gc.smoke_cache_items(adapter, images, tmp_path / "good")
    assert gc.check_cache(adapter, good)[0] == "PASS"
    bad = gc.smoke_cache_items(adapter, [x + 1 / 255 for x in images], tmp_path / "bad")
    # cache written from slightly different pixels, read back as if it were the live image
    items = [(x, p, k, s) for x, (_, p, k, s) in zip(images, bad, strict=True)]
    status, detail, _ = gc.check_cache(adapter, items)
    assert status == "FAIL" and "max_abs" in detail
    assert isinstance(cache.read(bad[0][1], bad[0][2], bad[0][3]), torch.Tensor)


def _fake(peaks):
    def run(batch, key):
        p = peaks[(batch, key)]
        return {"peak_gib": None, "state": "oom"} if p == "oom" else {"peak_gib": p, "state": "measured"}
    return run


def test_memory_check_threshold_and_fallback():
    k6, k4 = "step_weights_k6", "step_weights"
    st, detail, nums = gc.check_memory(_fake({(8, k6): 20.0, (8, k4): 15.0}), (8, 4), 32.0)
    assert st == "PASS" and nums["batch_used"] == 8 and "peak6=20.00" in detail and "peak4=15.00" in detail
    st, detail, nums = gc.check_memory(_fake({(8, k6): "oom", (8, k4): 40.0, (4, k6): 30.0, (4, k4): 20.0}),
                                       (8, 4), 32.0)
    assert st == "PASS" and nums["batch_used"] == 4 and "batch=4" in detail
    st, detail, nums = gc.check_memory(_fake({(8, k6): 40.0, (8, k4): 33.0, (4, k6): 33.0, (4, k4): 20.0}),
                                       (8, 4), 32.0)
    assert st == "FAIL" and "per_step" in detail and nums["batch_used"] is None


def test_overfit_judge_can_fail():
    log = [{"step": 0, "k": 4, "loss": 1.0}, {"step": 350, "k": 4, "loss": 0.2}]
    assert gc.judge_overfit(log, 4, 400)[0] == "PASS"
    assert gc.judge_overfit([dict(e, loss=0.5) if e["step"] else e for e in log], 4, 400)[0] == "FAIL"
    assert gc.judge_overfit(log, 1, 400)[0] == "FAIL"                     # wrong K was trained
    assert gc.judge_overfit(log, 4, 800)[0] == "FAIL"                     # stale log from another run
    assert gc.judge_overfit(log[:1], 4, 40)[0] == "FAIL"                  # one entry cannot show a trend
    assert gc.judge_overfit([log[0], dict(log[1], loss=float("nan"))], 4, 400)[0] == "FAIL"


def test_crash_becomes_one_fail_line(capsys):
    def boom():
        raise RuntimeError("no file\nsecond line")
    rec = gc.run_check("prefix_bitexact", boom)
    out = capsys.readouterr().out.splitlines()
    assert out == ["CHECK prefix_bitexact FAIL RuntimeError: no file second line"]
    assert rec["status"] == "FAIL"
    assert gc.exit_code({"a": rec}) == 1 and gc.exit_code({"a": {"status": "SKIP"}}) == 0
    assert np.isfinite(rec["seconds"])
