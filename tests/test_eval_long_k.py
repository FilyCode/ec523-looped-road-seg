"""scripts/eval_long_k.py (per-tile counts, fixed-point diagnostics) and scripts/k_curve_ci.py.

Evaluation tests use a tiny fake model on CPU (build/limit injection, as tests/test_w5k_longk.py); a node
without AVX2/FBGEMM is not needed for them (no PixelShuffle)."""
import json

import numpy as np
import pytest
from common import load_manifest  # staff
from test_w5k_longk import _build, _Fake, _fake_run

from scripts import eval_long_k, k_curve_ci, pinholes

KS = (0, 1, 2, 3, 4)


class _Static(_Fake):
    """Output never changes: step returns the incoming logits."""

    def step(self, features, z, y):
        self.core(z[:1])
        return z + 1, y


def _static_build(report, device):
    return _build(report, device)[0], _Static()


def _run(tmp_path, build, limit=None):
    """limit skips the guard against the moving fake's report (needed for a different model)."""
    run, _, total = _fake_run(tmp_path)
    res = eval_long_k.evaluate_long_k(run, ks=KS, device="cpu", workers=1, build=build, limit=limit)
    return run, res, total


def test_tiles_npz_holds_every_tile_and_sums_to_the_staff_totals(tmp_path):
    run, res, total = _run(tmp_path, _build)
    with np.load(run / "eval_dev_longk" / "tiles.npz") as z:
        counts, ids, fields = z["counts"], list(z["ids"]), list(z["fields"])
    manifest = json.loads((run / "eval_dev/report.json").read_text())["manifest"]
    manifest_ids = sorted(r["id"] for r in load_manifest(manifest))
    assert ids == manifest_ids and len(ids) >= 2  # no tile dropped; denominator: the manifest
    assert counts.shape == (len(manifest_ids), len(KS), len(pinholes.FIELDS)) and counts.dtype == np.int64
    assert fields == pinholes.FIELDS
    for j, k in enumerate(KS):  # oracle: staff image_counts summed in _fake_run
        assert dict(zip(fields, counts[:, j].sum(axis=0).tolist(), strict=True)) == vars(total[k])
        assert res["K"][str(k)]["counts"] == vars(total[k])


def test_flip_frac_is_zero_for_a_static_model_and_positive_for_a_moving_one(tmp_path):
    _, res, _ = _run(tmp_path / "static", _static_build, limit=2)
    assert "flip_frac" not in res["K"]["0"]  # K=0 has no previous step
    for k in KS[1:]:
        assert res["K"][str(k)]["flip_frac"] == 0.0 and res["K"][str(k)]["mean_abs_dp"] == 0.0
    _, moving, _ = _run(tmp_path / "moving", _build)
    assert max(moving["K"][str(k)]["flip_frac"] for k in KS[1:]) > 0
    # _Fake adds 3 * (t - 1) at step t: step index 1 (K=2 vs K=1) adds exactly 0, every other step moves p
    assert [moving["K"][str(k)]["mean_abs_dp"] > 0 for k in KS[1:]] == [True, False, True, True]
    assert all(0.0 <= moving["K"][str(k)]["flip_frac"] <= 1.0 for k in KS[1:])


def test_diagnostics_use_the_full_trace_when_only_some_ks_are_scored(tmp_path):
    run, _, _ = _fake_run(tmp_path / "a")
    full = eval_long_k.evaluate_long_k(run, ks=KS, device="cpu", workers=1, build=_build)
    run2, _, _ = _fake_run(tmp_path / "b")
    sparse = eval_long_k.evaluate_long_k(run2, ks=(0, 4), device="cpu", workers=1, build=_build)
    for key in ("flip_frac", "mean_abs_dp"):  # K=4 compared with K=3 although K=3 is not scored
        assert sparse["K"]["4"][key] == full["K"]["4"][key]


def test_report_keeps_its_old_keys_and_the_default_ks_are_unchanged(tmp_path):
    run, res, _ = _run(tmp_path, _build)
    saved = json.loads((run / "eval_dev_longk" / "report.json").read_text())
    old = {"A", "iou", "cldice", "biou", "holes_le16", "counts"}
    assert all(old <= set(v) for v in saved["K"].values()) and eval_long_k.DEFAULT_KS == tuple(range(17))
    assert eval_long_k.parse_ks(",".join(map(str, range(33))))[-1] == 32


# ---- k_curve_ci ---------------------------------------------------------------------------------------

N_TILES, N_RUNS, K32 = 12, 3, tuple(range(33))


def _npz(path, inter_by_k, run_offset):
    """Per-tile counts whose A depends only on the K-th intersection: valid=union=1000 per tile, clDice and
    BIoU saturated at 1, so A = 0.5 * intersection / union + 0.5."""
    c = np.zeros((N_TILES, len(K32), len(pinholes.FIELDS)), dtype=np.int64)
    f = {name: i for i, name in enumerate(pinholes.FIELDS)}
    c[..., f["valid"]] = c[..., f["union"]] = 1000
    for t in range(N_TILES):
        for j, k in enumerate(K32):
            c[t, j, f["intersection"]] = inter_by_k(k) + (t % 3) + run_offset
    for name in ("predicted_skeleton", "true_skeleton", "skeleton_precision_hits", "skeleton_recall_hits",
                 "boundary_intersection", "boundary_union"):
        c[..., f[name]] = 10
    np.savez(path, counts=c, ids=np.array([f"t{t}" for t in range(N_TILES)]), ks=np.array(K32),
             fields=np.array(pinholes.FIELDS))
    return path


def _curve(tmp_path, inter_by_k, name="x"):
    paths = [_npz(tmp_path / f"{name}{s}.npz", inter_by_k, s) for s in range(N_RUNS)]
    counts, ids, ks = k_curve_ci.load_group(paths)
    pairs = [("t0", "t1"), ("t2", "t3")]
    return k_curve_ci.curve({"main": counts}, ids, ks, pairs, n_boot=40)


def _rising(k):
    return 600 + 10 * min(k, 16) + (k > 16) * 5


def _dip(k):
    return _rising(k) - 60 * (k >= 11)


def test_verdict_passes_on_a_rising_curve_and_fails_on_a_dip(tmp_path):
    ok = _curve(tmp_path, _rising)
    assert ok["verdict"]["status"] == "PASS" and ok["verdict"]["failed"] == []
    assert ok["diff"]["2-1"]["ci95"][0] > 0  # liveness: the rise is measured, not zero
    bad = _curve(tmp_path, _dip, "d")
    assert bad["verdict"]["status"] == "FAIL"
    assert [f["diff"] for f in bad["verdict"]["failed"]] == ["A11-A10"]
    assert bad["verdict"]["failed"][0]["ci_lower"] < k_curve_ci.STEP_TOL


def test_verdict_fails_on_a_long_range_drop_after_k16(tmp_path):
    res = _curve(tmp_path, lambda k: _rising(k) - 40 * (k > 16))
    assert res["verdict"]["status"] == "FAIL"
    assert "A32-A16" in [f["diff"] for f in res["verdict"]["failed"]]


def test_verdict_is_undetermined_when_a_needed_k_is_missing():
    draws = np.zeros((5, 3))
    assert k_curve_ci.verdict([0, 1, 2], draws)["status"] == "UNDETERMINED"


def test_seed_spread_and_compare_group(tmp_path):
    paths = [_npz(tmp_path / f"m{s}.npz", _rising, 4 * s) for s in range(N_RUNS)]
    ctrl = [_npz(tmp_path / f"c{s}.npz", lambda k: _rising(k) - 20, 0) for s in range(N_RUNS)]
    (a, ids, ks), (b, _, _) = k_curve_ci.load_group(paths), k_curve_ci.load_group(ctrl)
    res = k_curve_ci.curve({"main": a, "compare": b}, ids, ks, [], n_boot=40)
    assert res["A"]["8"]["seed_std"] > 0 and len(res["A"]["8"]["per_seed"]) == N_RUNS
    d = res["vs"]["compare"]["8"]
    assert d["mean"] > 0.009 and d["ci95"][0] > 0  # ~ +20/1000 * 0.5 plus the seed offsets


def test_load_group_refuses_runs_with_different_tiles(tmp_path):
    a = _npz(tmp_path / "a.npz", _rising, 0)
    with np.load(a) as z:
        np.savez(tmp_path / "b.npz", counts=z["counts"], ids=z["ids"][::-1], ks=z["ks"], fields=z["fields"])
    with pytest.raises(ValueError, match="differ"):
        k_curve_ci.load_group([a, tmp_path / "b.npz"])


def test_cli_prints_the_verdict_line(tmp_path, capsys):
    paths = [str(_npz(tmp_path / f"r{s}.npz", _dip, s)) for s in range(2)]
    pairs = tmp_path / "pairs.json"
    pairs.write_text(json.dumps({"pairs": [{"a": "t0", "b": "t1"}]}))
    out = str(tmp_path / "o.json")
    k_curve_ci.main(["--runs", *paths, "--pairs", str(pairs), "--n-boot", "30", "--out", out])
    assert "MONOTONICITY FAIL" in capsys.readouterr().out
    assert json.loads((tmp_path / "o.json").read_text())["verdict"]["status"] == "FAIL"


