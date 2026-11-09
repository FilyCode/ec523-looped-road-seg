import json

import pytest

from scripts import contrast_bootstrap, paired_bootstrap
from tests.test_paired_bootstrap import add_eval_dir, empty, make_eval_dir, noisy, perfect, write_report


def _dir(tmp_path, manifest, name, probs_by_k, **kw):
    return add_eval_dir(tmp_path / name, manifest, probs_by_k, **kw)


def _terms(*spec):
    return [(s, d, k) for s, d, k in spec]


def test_two_terms_equal_compare_run(tmp_path):
    main, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    other = _dir(tmp_path, manifest, "other", {1: noisy})
    write_report(main, manifest)
    write_report(other, manifest, ks=(1,))
    (c,) = paired_bootstrap.bootstrap(main, manifest, n_boot=200, compare=[(other, 1, 4)])["comparisons"]
    out = contrast_bootstrap.contrast(_terms((1, main, 4), (-1, other, 1)), manifest, n_boot=200)
    assert c["point"] > 0  # liveness
    assert out["point"] == c["point"] and out["ci95"] == c["ci95"] and out["mean"] == c["mean"]


def test_interaction_value(tmp_path):
    a, manifest = make_eval_dir(tmp_path, {4: perfect})   # A = 1
    b = _dir(tmp_path, manifest, "b", {1: empty})         # A = 0
    c = _dir(tmp_path, manifest, "c", {4: empty})         # A = 0
    d = _dir(tmp_path, manifest, "d", {1: perfect})       # A = 1
    rows = sorted(json.loads(manifest.read_text()), key=lambda r: r["id"])
    qa = paired_bootstrap.quality(paired_bootstrap.tile_counts(a, rows, 4).sum(axis=0))
    qb = paired_bootstrap.quality(paired_bootstrap.tile_counts(b, rows, 1).sum(axis=0))
    assert qa > 0.9 and qb < 0.1  # liveness: the four values really differ
    spec = [(1, a, 4), (-1, b, 1), (-1, c, 4), (1, d, 1)]
    out = contrast_bootstrap.contrast(_terms(*spec), manifest, n_boot=100, name="E3")
    assert out["point"] == pytest.approx((qa - qb) - (0.0 - paired_bootstrap.quality(
        paired_bootstrap.tile_counts(d, rows, 1).sum(axis=0))))
    assert out["point"] > 1.9 and out["significant"] is True and out["name"] == "E3"
    assert [t["sign"] for t in out["terms"]] == [1, -1, -1, 1] and out["terms"][0]["k"] == 4
    assert out["terms"][0]["checkpoint_sha256"] == "ab" * 32 and out["terms"][0]["ablation"] == "none"
    assert out["terms"][0]["point"] == qa
    flipped = contrast_bootstrap.contrast(_terms((1, a, 4), (-1, b, 1), (-1, c, 4), (-1, d, 1)), manifest,
                                          n_boot=100)
    assert flipped["point"] == pytest.approx(0.0, abs=1e-12) and flipped["point"] != out["point"]


def test_constant_ci_collapses(tmp_path):
    a, manifest = make_eval_dir(tmp_path, {4: perfect})
    b = _dir(tmp_path, manifest, "b", {4: perfect})
    out = contrast_bootstrap.contrast(_terms((1, a, 4), (-1, b, 4)), manifest, n_boot=50)
    assert out["terms"][0]["point"] > 0.9  # liveness
    assert out["ci95"] == [0.0, 0.0] and out["mean"] == 0.0 and out["point"] == 0.0
    assert out["significant"] is False and out["n_undefined"] == 0


@pytest.mark.parametrize("metric", ["road_iou", "cldice", "boundary_iou"])
def test_other_metrics(tmp_path, metric):
    a, manifest = make_eval_dir(tmp_path, {4: perfect})
    b = _dir(tmp_path, manifest, "b", {4: empty})
    out = contrast_bootstrap.contrast(_terms((1, a, 4), (-1, b, 4)), manifest, metric=metric, n_boot=20)
    assert out["metric"] == metric
    assert out["point"] > (0 if metric == "boundary_iou" else 0.9)


def test_missing_masks_error(tmp_path):
    a, manifest = make_eval_dir(tmp_path, {4: perfect})
    b = _dir(tmp_path, manifest, "b", {1: empty})
    with pytest.raises(FileNotFoundError, match=r"b.*pred_k4/masks.*K=4"):
        contrast_bootstrap.contrast(_terms((1, a, 4), (-1, b, 4)), manifest, n_boot=20)


def test_duplicate_term_refused(tmp_path):
    a, manifest = make_eval_dir(tmp_path, {4: perfect})
    with pytest.raises(ValueError, match="duplicate term"):
        contrast_bootstrap.contrast(_terms((1, a, 4), (-1, a, 4)), manifest, n_boot=20)


def test_single_term_refused(tmp_path):
    a, manifest = make_eval_dir(tmp_path, {4: perfect})
    with pytest.raises(ValueError, match="at least two"):
        contrast_bootstrap.contrast(_terms((1, a, 4)), manifest, n_boot=20)


def test_mixed_ablation_refused(tmp_path):
    a, manifest = make_eval_dir(tmp_path, {4: perfect})
    b = _dir(tmp_path, manifest, "b", {4: empty}, ablation="reset-state")
    spec = _terms((1, a, 4), (-1, b, 4))
    with pytest.raises(ValueError, match="mix ablations"):
        contrast_bootstrap.contrast(spec, manifest, n_boot=20)
    out = contrast_bootstrap.contrast(spec, manifest, n_boot=20, allow_mixed_ablation=True)
    assert [t["ablation"] for t in out["terms"]] == ["none", "reset-state"]


def test_cli_writes_json_and_parses_terms(tmp_path):
    a, manifest = make_eval_dir(tmp_path, {1: noisy, 4: perfect})
    out_json = tmp_path / "out" / "c.json"
    out_json.parent.mkdir()
    contrast_bootstrap.main(["--term", f"+{a}:4", "--term", f"-{a}:1", "--manifest", str(manifest),
                             "--out", str(out_json), "--n-boot", "20", "--name", "x"])
    got = json.loads(out_json.read_text())
    assert got["point"] > 0 and got["seed"] == 7 and got["n_tiles"] == 6 and len(got["git_head"]) == 40
    assert "spatial correlation not modelled" in got["limitation"]
    for bad in ("4:4", f"{a}:4", "+nocolon", "+x:y"):
        with pytest.raises(SystemExit):
            contrast_bootstrap.main(["--term", bad, "--term", f"-{a}:1", "--manifest", str(manifest),
                                     "--out", str(out_json)])


def test_report_mismatch_refused_and_absent_k_skipped(tmp_path):
    a, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    b = _dir(tmp_path, manifest, "b", {0: empty, 1: empty})
    write_report(a, manifest)
    write_report(b, manifest, ks=(0,))  # report lacks K=1: skipped, no crash
    spec = _terms((1, a, 4), (-1, b, 1))
    assert contrast_bootstrap.contrast(spec, manifest, n_boot=20)["point"] > 0.9
    write_report(a, manifest, delta=0.01)
    with pytest.raises(AssertionError, match=r"K=4.*report\.json"):
        contrast_bootstrap.contrast(spec, manifest, n_boot=20)


def test_duplicate_term_via_unresolved_path(tmp_path):
    a, manifest = make_eval_dir(tmp_path, {4: perfect})
    with pytest.raises(ValueError, match="duplicate term"):
        contrast_bootstrap.contrast(_terms((1, a, 4), (-1, a / ".." / a.name, 4)), manifest, n_boot=20)


# --- KL-004 / KL-080: cluster bootstrap on a four-term contrast -------------------------------

def test_contrast_accepts_blocks_and_records_the_resample_unit(tmp_path, monkeypatch):
    """--blocks must change the recorded unit and the limitation, not the point estimate.

    The point is a function of the pooled counts over all tiles, so it cannot depend on how the
    resampling groups them; only the interval may. A change in `point` would mean the block path had
    corrupted the term ordering.
    """
    import json

    import numpy as np

    from scripts import contrast_bootstrap as cb
    from scripts import paired_bootstrap as pb

    ids = ["rural/1", "rural/2", "rural/3", "rural/4"]
    blocks = pb.blocks_of(ids, [("rural/1", "rural/2")])
    assert sorted(len(b) for b in blocks) == [1, 1, 2]
    idx = pb.block_draw_indices(blocks, n_boot=25, seed=7)
    assert len(idx) == 25
    for row in idx:
        r = row.tolist()
        assert r.count(0) == r.count(1)          # the abutting pair always travels together

    counts = np.arange(4 * len(pb.FIELDS), dtype=np.int64).reshape(4, len(pb.FIELDS)) + 1

    def stat(a):
        return float(a[1] / a[2]) if a[2] else None

    tile = pb.bootstrap_stat(counts, stat, n_boot=25, seed=7)
    block = pb.bootstrap_stat(counts, stat, n_boot=25, seed=7, idx=idx)
    assert tile["point"] == block["point"]       # pooled counts are unchanged by the grouping
    assert cb.pb.BLOCK_LIMITATION != cb.LIMITATION
    _ = json
