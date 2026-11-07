import json
import re

import numpy as np
import pytest
from PIL import Image

from scripts import paired_bootstrap  # noqa: E402  (tests/conftest.py puts REPO on sys.path)
from scripts import paired_bootstrap as pb  # the KL-004 block tests below

N_TILES = 6


def perfect(lab):
    return (lab == 3).astype(np.float32)


def empty(lab):
    return np.zeros(lab.shape, np.float32)


def same(lab):
    return (lab == 3).astype(np.float32) * 0.9


def noisy(lab):
    return ((lab == 3) & (np.arange(lab.size).reshape(lab.shape) % 3 > 0)).astype(np.float32)


def make_eval_dir(tmp_path, probs_by_k):
    """Synthetic manifest + pred_k{K}/masks/<id>.png as staff predict writes them ((prob >= 0.5) * 255).

    probs_by_k[k](labels) -> float32 map. No probabilities/ are written: the script must not need them."""
    (tmp_path / "labels").mkdir()
    rows = []
    for i in range(N_TILES):
        mask = np.zeros((64, 64), dtype=bool)
        mask[20:30, 4:60] = True
        mask[4:60, 10 + 6 * i:20 + 6 * i] = True
        lab = np.where(mask, 3, 1).astype(np.uint8)
        Image.fromarray(lab).save(tmp_path / "labels" / f"t{i}.png")
        rows.append({"id": f"urban/t{i}", "image": str(tmp_path / f"t{i}.png"),
                     "label": str(tmp_path / "labels" / f"t{i}.png"), "domain": "urban",
                     "condition": "ordinary"})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(rows))
    return add_eval_dir(tmp_path / "eval", manifest, probs_by_k), manifest


def add_eval_dir(ev, manifest, probs_by_k, sha="ab" * 32, ablation="none"):
    """pred_k{K}/masks/ for every tile of an existing manifest, plus pred_k4/run.json with checkpoint sha
    and ablation (staff predict always writes both)."""
    (ev / "pred_k4").mkdir(parents=True)
    (ev / "pred_k4" / "run.json").write_text(json.dumps({"checkpoint_sha256": sha, "ablation": ablation}))
    for k, fn in probs_by_k.items():
        for row in json.loads(manifest.read_text()):
            with Image.open(row["label"]) as im:
                lab = np.asarray(im)
            f = ev / f"pred_k{k}" / "masks" / f"{row['id']}.png"
            f.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((fn(lab) >= 0.5).astype(np.uint8) * 255).save(f)
    return ev


def test_perfect_vs_empty_ci_above_zero(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: empty, 1: empty, 4: perfect})
    out = paired_bootstrap.bootstrap(ev, manifest, n_boot=200)
    for key in ("A4_minus_A0", "A4_minus_A1"):
        assert out[key]["ci95"][0] > 0, key
        assert out[key]["mean"] > 0
    assert "spatial correlation not modelled" in out["limitation"]


def test_identical_sets_exactly_zero(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: same, 1: same, 4: same})
    out = paired_bootstrap.bootstrap(ev, manifest, n_boot=200)
    for key in ("A4_minus_A0", "A4_minus_A1"):
        assert out[key]["ci95"] == [0.0, 0.0] and out[key]["mean"] == 0.0


def test_main_writes_json_and_is_seeded(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    paired_bootstrap.main(["--eval-dir", str(ev), "--manifest", str(manifest), "--n-boot", "100"])
    a = json.loads((ev / "bootstrap.json").read_text())
    b = paired_bootstrap.bootstrap(ev, manifest, n_boot=100)
    assert a["A4_minus_A0"] == b["A4_minus_A0"] and a["seed"] == 7 and a["n_tiles"] == N_TILES


def write_report(ev, manifest, delta=0.0, ks=paired_bootstrap.KS, baseline="b0" * 32, ablation="none"):
    """report.json whose ordinary quality equals the pooled A per K (plus delta); ablation=None omits the key
    (report.json written before 919360b)."""
    rows = sorted(json.loads(manifest.read_text()), key=lambda r: r["id"])
    ordinary = {str(k): {"overall": {"quality": paired_bootstrap.quality(
        paired_bootstrap.tile_counts(ev, rows, k).sum(axis=0)) + delta}} for k in ks}
    rep = {"ordinary": ordinary, "checkpoint_sha256": "cd" * 32, "baseline_sha256": baseline}
    if ablation is not None:
        rep["ablation"] = ablation
    (ev / "report.json").write_text(json.dumps(rep))


def test_provenance_fields_written(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    paired_bootstrap.main(["--eval-dir", str(ev), "--manifest", str(manifest), "--n-boot", "20"])
    a = json.loads((ev / "bootstrap.json").read_text())
    assert len(a["git_head"]) == 40 and isinstance(a["git_dirty"], bool)
    assert a["checkpoint_sha256"] == "ab" * 32 and a["eval_dir"] == str(ev)


def test_report_json_matching_passes(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    write_report(ev, manifest)
    out = paired_bootstrap.bootstrap(ev, manifest, n_boot=20)
    assert out["A"]["4"] > out["A"]["0"]  # liveness: the compared values are not all zero


def test_report_json_mismatch_raises(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    write_report(ev, manifest, delta=0.01)
    with pytest.raises(AssertionError, match=r"K=0.*report\.json"):
        paired_bootstrap.bootstrap(ev, manifest, n_boot=20)


def test_missing_report_warns(tmp_path, capsys):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    paired_bootstrap.bootstrap(ev, manifest, n_boot=20)
    assert "WARNING" in capsys.readouterr().out


def test_checkpoint_sha_falls_back_to_report(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    (ev / "pred_k4" / "run.json").unlink()
    write_report(ev, manifest)
    assert paired_bootstrap.bootstrap(ev, manifest, n_boot=20)["checkpoint_sha256"] == "cd" * 32


def test_compare_identical_runs_exactly_zero(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: same, 1: same, 4: same})
    other = add_eval_dir(tmp_path / "other", manifest, {0: same, 1: same, 4: same}, sha="ef" * 32)
    write_report(ev, manifest)
    write_report(other, manifest)
    out = paired_bootstrap.bootstrap(ev, manifest, n_boot=200, compare=[(other, 1, 4)])
    (c,) = out["comparisons"]
    assert out["A"]["4"] > 0  # liveness: identical, but not identically zero
    assert c["ci95"] == [0.0, 0.0] and c["mean"] == 0.0 and c["point"] == 0.0
    assert c["k_main"] == 4 and c["k_other"] == 1
    assert c["main_eval_dir"] == str(ev) and c["other_eval_dir"] == str(other)
    assert c["main_checkpoint_sha256"] == "ab" * 32 and c["other_checkpoint_sha256"] == "ef" * 32


def test_compare_perfect_vs_empty_other_ci_above_zero(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: empty, 1: empty, 4: perfect})
    other = add_eval_dir(tmp_path / "other", manifest, {1: empty})
    write_report(ev, manifest)
    write_report(other, manifest, ks=(1,))
    out = paired_bootstrap.bootstrap(ev, manifest, n_boot=200, compare=[(other, 1, 4)])
    assert out["comparisons"][0]["ci95"][0] > 0
    assert out["A4_minus_A0"]["point"] == out["comparisons"][0]["point"]  # other K1 == main K0 (both empty)


def test_compare_other_report_mismatch_raises(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    other = add_eval_dir(tmp_path / "other", manifest, {0: noisy, 1: noisy, 4: noisy})
    write_report(ev, manifest)
    write_report(other, manifest, delta=0.01)
    with pytest.raises(AssertionError, match=r"K=1.*report\.json"):
        paired_bootstrap.bootstrap(ev, manifest, n_boot=20, compare=[(other, 1, 4)])


def test_compare_cli_writes_comparisons(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    other = add_eval_dir(tmp_path / "other", manifest, {1: noisy})
    write_report(ev, manifest)
    write_report(other, manifest, ks=(1,))
    paired_bootstrap.main(["--eval-dir", str(ev), "--manifest", str(manifest), "--n-boot", "20",
                           "--compare", f"{other}:1"])
    a = json.loads((ev / "bootstrap.json").read_text())
    assert a["comparisons"][0]["k_main"] == 4 and a["comparisons"][0]["k_other"] == 1
    assert a["comparisons"][0]["point"] > 0


def test_compare_missing_other_report_raises(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    other = add_eval_dir(tmp_path / "other", manifest, {1: noisy})
    write_report(ev, manifest)
    with pytest.raises(FileNotFoundError, match=re.escape(str(other / "report.json"))):
        paired_bootstrap.bootstrap(ev, manifest, n_boot=20, compare=[(other, 1, 4)])
    assert not (ev / "bootstrap.json").exists()


@pytest.mark.parametrize("other_baseline,same", [("b0" * 32, True), ("b1" * 32, False)])
def test_compare_records_both_baselines(tmp_path, other_baseline, same):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    other = add_eval_dir(tmp_path / "other", manifest, {1: noisy})
    write_report(ev, manifest, baseline="b0" * 32)
    write_report(other, manifest, ks=(1,), baseline=other_baseline)
    (c,) = paired_bootstrap.bootstrap(ev, manifest, n_boot=20, compare=[(other, 1, 4)])["comparisons"]
    assert c["main_baseline_sha256"] == "b0" * 32 and c["other_baseline_sha256"] == other_baseline
    assert c["same_baseline"] is same


@pytest.mark.parametrize("other_ablation,same", [("none", True), ("no-mask-feedback", False)])
def test_compare_records_both_ablations(tmp_path, other_ablation, same):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    other = add_eval_dir(tmp_path / "other", manifest, {1: noisy}, ablation=other_ablation)
    write_report(ev, manifest)
    write_report(other, manifest, ks=(1,), ablation=other_ablation)
    out = paired_bootstrap.bootstrap(ev, manifest, n_boot=20, compare=[(other, 1, 4)])
    (c,) = out["comparisons"]
    assert c["main_ablation"] == "none" and c["other_ablation"] == other_ablation
    assert c["same_ablation"] is same and out["ablation"] == "none"


def test_ablation_from_report_key_missing_is_none(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    (ev / "pred_k4" / "run.json").write_text(json.dumps({"checkpoint_sha256": "ab" * 32,
                                                         "ablation": "reset-state"}))
    write_report(ev, manifest, ablation=None)   # pre-919360b report.json: run_eval had no --ablation
    assert paired_bootstrap.bootstrap(ev, manifest, n_boot=20)["ablation"] == "none"
    write_report(ev, manifest, ablation="no-mask-feedback")
    assert paired_bootstrap.bootstrap(ev, manifest, n_boot=20)["ablation"] == "no-mask-feedback"


def test_ablation_without_report_from_run_json(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    (ev / "pred_k4" / "run.json").write_text(json.dumps({"checkpoint_sha256": "ab" * 32,
                                                         "ablation": "reset-state"}))
    paired_bootstrap.main(["--eval-dir", str(ev), "--manifest", str(manifest), "--n-boot", "20"])
    assert json.loads((ev / "bootstrap.json").read_text())["ablation"] == "reset-state"


def _old_bootstrap_pair(ev, manifest, hi_k, lo_k, n_boot, seed=7):
    """The pre-refactor algorithm, inlined: per-K quality over rng.integers draws on id-sorted tiles."""
    rows = sorted(json.loads(manifest.read_text()), key=lambda r: r["id"])
    c = {k: paired_bootstrap.tile_counts(ev, rows, k) for k in (hi_k, lo_k)}
    idx = np.random.default_rng(seed).integers(0, len(rows), size=(n_boot, len(rows)))
    d = (np.array([paired_bootstrap.quality(c[hi_k][i].sum(axis=0)) for i in idx])
         - np.array([paired_bootstrap.quality(c[lo_k][i].sum(axis=0)) for i in idx]))
    point = paired_bootstrap.quality(c[hi_k].sum(axis=0)) - paired_bootstrap.quality(c[lo_k].sum(axis=0))
    return point, float(d.mean()), [float(x) for x in np.percentile(d, [2.5, 97.5])]


def test_bootstrap_stat_matches_bootstrap(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: empty, 1: noisy, 4: perfect})
    rows = sorted(json.loads(manifest.read_text()), key=lambda r: r["id"])
    out = paired_bootstrap.bootstrap(ev, manifest, n_boot=200)
    f = len(paired_bootstrap.FIELDS)
    c4, c0 = (paired_bootstrap.tile_counts(ev, rows, k) for k in (4, 0))
    r = paired_bootstrap.bootstrap_stat(
        np.hstack([c4, c0]), lambda a: paired_bootstrap.quality(a[:f]) - paired_bootstrap.quality(a[f:]),
        n_boot=200)
    got = out["A4_minus_A0"]
    assert got["point"] > 0  # liveness: a real, nonzero contrast
    # identical, not approximately
    assert (r["point"], r["mean"], [r["lo"], r["hi"]]) == (got["point"], got["mean"], got["ci95"])
    assert r["n_tiles"] == N_TILES and r["n_undefined"] == 0
    for name, hi_k, lo_k in (("A4_minus_A0", 4, 0), ("A4_minus_A1", 4, 1)):  # vs the pre-refactor algorithm
        point, mean, ci = _old_bootstrap_pair(ev, manifest, hi_k, lo_k, 200)
        assert (out[name]["point"], out[name]["mean"], out[name]["ci95"]) == (point, mean, ci)


def test_constant_stat_ci_collapses():
    counts = np.arange(20).reshape(10, 2)
    r = paired_bootstrap.bootstrap_stat(counts, lambda a: 0.25, n_boot=50)
    assert (r["point"], r["lo"], r["hi"], r["mean"]) == (0.25, 0.25, 0.25, 0.25)
    assert r["n_tiles"] == 10 and r["n_undefined"] == 0


def test_undefined_draws_counted():
    counts = np.array([[1, 1]] + [[0, 1]] * 9)  # stat undefined when no tile 0 drawn (field 0 pools to 0)

    def stat(a):
        return None if a[0] == 0 else float(a[0])

    r = paired_bootstrap.bootstrap_stat(counts, stat, n_boot=300)
    idx = paired_bootstrap.draw_indices(10, 300, 7)
    expected = int((~(idx == 0).any(axis=1)).sum())
    assert 0 < expected and r["n_undefined"] == expected  # liveness: some, not all, draws undefined
    assert r["lo"] is None and r["hi"] is None and r["mean"] is None
    assert r["point"] == 1.0


# --- KL-004: cluster bootstrap over abutment components --------------------------------------

def test_blocks_of_groups_neighbours_and_isolates_singletons():
    ids = ["a", "b", "c", "d"]
    blocks = pb.blocks_of(ids, [("a", "b")])
    sizes = sorted(len(b) for b in blocks)
    assert sizes == [1, 1, 2]
    pair = next(b for b in blocks if len(b) == 2)
    assert sorted(pair.tolist()) == [0, 1]              # positions of a and b
    assert sum(len(b) for b in blocks) == len(ids)      # a partition: every tile exactly once


def test_blocks_of_drops_edges_leaving_the_split():
    """A dev tile abutting a holdout tile must not drag the holdout tile into a dev block."""
    blocks = pb.blocks_of(["a", "b"], [("a", "zz"), ("a", "b")])
    assert sorted(len(b) for b in blocks) == [2]
    assert sorted(blocks[0].tolist()) == [0, 1]


def test_blocks_of_is_a_partition_of_the_real_dev_split():
    import json
    from pathlib import Path

    from common import load_manifest
    repo = Path(__file__).resolve().parents[1]
    rows = sorted(load_manifest(repo / "splits" / "manifests" / "dev.json"), key=lambda r: r["id"])
    pairs = pb.load_pairs(repo / "splits" / "abutment_v1.json")
    blocks = pb.blocks_of([r["id"] for r in rows], pairs)
    seen = np.concatenate(blocks)
    assert sorted(seen.tolist()) == list(range(len(rows)))   # partition, no tile lost or doubled
    assert len(blocks) < len(rows)                           # and it really does group some of them
    assert json.loads((repo / "splits" / "abutment_v1.json").read_text())["cross_domain_pairs"] == 0


def test_block_draws_keep_members_together_and_vary_in_length():
    blocks = [np.array([0, 1, 2]), np.array([3])]
    idx = pb.block_draw_indices(blocks, n_boot=50, seed=7)
    assert len(idx) == 50
    for row in idx:
        r = row.tolist()
        assert r.count(0) == r.count(1) == r.count(2)   # the triple always arrives whole
        assert len(r) in (2, 4, 6)                      # 2 blocks drawn, sizes 1 or 3
    assert len({len(r) for r in idx}) > 1               # draw length genuinely varies


def test_block_draws_are_seeded():
    blocks = [np.array([0]), np.array([1, 2])]
    a = pb.block_draw_indices(blocks, n_boot=20, seed=7)
    b = pb.block_draw_indices(blocks, n_boot=20, seed=7)
    c = pb.block_draw_indices(blocks, n_boot=20, seed=8)
    assert all((x == y).all() for x, y in zip(a, b, strict=True))
    assert any(x.shape != y.shape or (x != y).any() for x, y in zip(a, c, strict=True))


def test_bootstrap_stat_accepts_block_draws_and_widens_a_correlated_interval():
    """Perfectly correlated neighbours: the cluster interval must be wider than the tile interval.

    Twelve tiles in four identical triples. Resampling tiles pretends there are 12 independent units;
    resampling triples admits there are 4. The point estimate is unchanged either way.
    """
    rng = np.random.default_rng(0)
    base = rng.integers(1, 50, size=(4, len(pb.FIELDS)))
    counts = np.repeat(base, 3, axis=0)                 # tiles 0-2 identical, 3-5 identical, ...
    blocks = [np.array([3 * i, 3 * i + 1, 3 * i + 2]) for i in range(4)]

    def stat(a):
        return float(a[1] / a[2]) if a[2] else None     # intersection / union, a ratio like IoU

    tile = pb.bootstrap_stat(counts, stat, n_boot=400, seed=7)
    block = pb.bootstrap_stat(counts, stat, n_boot=400, seed=7,
                              idx=pb.block_draw_indices(blocks, 400, 7))
    assert tile["point"] == block["point"]
    assert (block["hi"] - block["lo"]) > (tile["hi"] - tile["lo"])
