import json
from functools import reduce

import numpy as np
import pytest
from metrics import image_counts, summarize  # staff
from PIL import Image
from skimage.morphology import skeletonize

from scripts import width_recall as wr  # noqa: E402  (tests/conftest.py puts REPO and cli on sys.path)

H = W = 96


def band(w, r0=40, c0=4, c1=92):
    lab = np.ones((H, W), np.uint8)
    lab[r0:r0 + w, c0:c1] = 3
    return lab


@pytest.mark.parametrize("w,narrow", [(14, True), (15, True), (16, True), (17, False)])
def test_width_bins_boundary(w, narrow):
    lab = band(w)
    c = wr.tile_counts(lab == 3, lab)
    total = c["narrow_sk"] + c["wide_sk"]
    assert total > 40  # liveness: a real skeleton was binned
    # the 1-px end taper of Zhang skeletons stays on the same side of the bin edge
    assert (c["narrow_sk"] >= total - 6) if narrow else (c["wide_sk"] >= total - 6)
    assert (c["wide_sk"] == 0) if narrow else (c["narrow_sk"] <= 6)
    sk, w2 = wr.skeleton_w2(lab)
    expect = {14: 14, 15: 16, 16: 16, 17: 18}[w]
    assert set(np.unique(w2[:, 20:76][sk[:, 20:76]])) == {float(expect)}  # interior; road ends taper


def test_bins_sum_to_staff_hits():
    rng = np.random.default_rng(0)
    lab = np.ones((H, W), np.uint8)
    for _ in range(6):
        w, h = int(rng.integers(5, 30)), int(rng.integers(5, 30))
        r, c = int(rng.integers(0, H - 30)), int(rng.integers(0, W - 30))
        lab[r:r + int(rng.integers(30, 60)), c:c + w] = 3
        lab[r:r + h, c:c + int(rng.integers(30, 60))] = 3
    lab[:4] = 0  # ignore band
    pred = ((lab == 3) & (rng.random((H, W)) > 0.4)) | (rng.random((H, W)) > 0.97)
    c = wr.tile_counts(pred, lab)
    staff = image_counts(pred.astype(np.float32), lab)
    assert c["narrow_sk"] > 0 and c["wide_sk"] > 0 and c["narrow_hit"] > 0 and c["wide_hit"] > 0
    assert c["narrow_hit"] + c["wide_hit"] == staff.skeleton_recall_hits
    assert c["narrow_sk"] + c["wide_sk"] == staff.true_skeleton
    assert c["narrow_hit2"] >= c["narrow_hit"] and c["wide_hit2"] >= c["wide_hit"]


def test_blockify_control():
    lab = band(8, r0=28)
    blocks = (lab == 3).reshape(H // 16, 16, W // 16, 16).any(axis=(1, 3))
    pred = np.kron(blocks, np.ones((16, 16), bool))
    c = wr.tile_counts(pred, lab)
    m = wr.metrics(np.array([c[f] for f in wr.WIDTH_FIELDS] + [0] * len(wr.pb.FIELDS), float))
    assert c["narrow_sk"] > 40 and m["narrow_recall"] == 1.0
    assert m["narrow_width_ratio"] > 1.5  # 16-px token band on an 8-px road
    g = wr.tile_counts(lab == 3, lab)
    assert g["narrow_w2_pred_sum"] == g["narrow_w2_true_sum"] > 0  # GT itself: ratio exactly 1
    mg = wr.metrics(np.array([g[f] for f in wr.WIDTH_FIELDS] + [0] * len(wr.pb.FIELDS), float))
    assert mg["narrow_width_ratio"] == 1.0


def test_tolerant_recall():
    lab = band(3, r0=30)
    pred = np.roll(lab == 3, 2, axis=0)  # shifted 2 px: centre line no longer on prediction
    c = wr.tile_counts(pred, lab)
    assert c["narrow_sk"] > 40
    assert c["narrow_hit"] == 0 and c["narrow_hit2"] == c["narrow_sk"]


def test_no_road_tile():
    lab = np.ones((H, W), np.uint8)
    c = wr.tile_counts(np.ones((H, W), bool), lab)
    assert all(v == 0 for v in c.values())
    m = wr.metrics(np.zeros(len(wr.FIELDS)))
    assert all(v is None for v in m.values())
    cell = wr.cell(np.zeros((0, len(wr.FIELDS))))
    assert cell["narrow_recall"] is None and cell["n_tiles"] == 0 and cell["n_narrow_sk_px"] == 0


# ---- CLI-level fixtures -------------------------------------------------------------------------------

N_TILES = 4
VAR = {"x": "looped", "y": "avgpool"}
GT = lambda k, lab: lab == 3  # noqa: E731


def make_manifest(tmp_path, width=6):
    (tmp_path / "labels").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(N_TILES):
        lab = band(width, r0=30 + 4 * i)
        f = tmp_path / "labels" / f"t{i}.png"
        Image.fromarray(lab).save(f)
        rows.append({"id": f"{'rural' if i % 2 else 'urban'}/t{i}", "image": str(f), "label": str(f),
                     "domain": "rural" if i % 2 else "urban", "condition": "ordinary"})
    m = tmp_path / "manifest.json"
    m.write_text(json.dumps(rows))
    return m, rows


def write_eval(root, rows, preds, ablation="none", sha="ab" * 32, ks=(1, 4), variant="looped", seed=11,
               train_run=True):
    """preds(k, lab) -> bool mask written as the staff mask; report.json links to a run.json with the seed."""
    for k in ks:
        for r in rows:
            with Image.open(r["label"]) as im:
                lab = np.asarray(im)
            f = root / f"pred_k{k}" / "masks" / f"{r['id']}.png"
            f.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(preds(k, lab).astype(np.uint8) * 255).save(f)
    report = {"ablation": ablation, "variant": variant, "checkpoint_sha256": sha}
    if train_run:
        (root / "run.json").write_text(json.dumps({"config": {"seed": seed}}))
        report["train_run"] = str(root / "run.json")
    (root / "report.json").write_text(json.dumps(report))
    return root


def cut(lab, c):
    p = lab == 3
    p[:, c:] = False
    return p


def two_arms(tmp_path, rows, gain=None, seeds=(11, 12, 13), variants=VAR):
    """x/y arms, one dir per seed; K1 predicts cols < 40, K4 cols < 40 + gain[arm][i]."""
    gain = gain or {"x": [40] * len(seeds), "y": [0] * len(seeds)}
    def pred(g):
        return lambda k, lab: cut(lab, 40 if k == 1 else 40 + g)

    return {n: [write_eval(tmp_path / f"{n}{sd}", rows, pred(gain[n][i]), variant=variants[n], seed=sd,
                           sha=f"{n}{sd}" * 8) for i, sd in enumerate(seeds)] for n in ("x", "y")}


def test_missing_k_errors(tmp_path):
    m, rows = make_manifest(tmp_path)
    a = write_eval(tmp_path / "a", rows, GT, ks=(1,))
    b = write_eval(tmp_path / "b", rows, GT, variant="avgpool")
    with pytest.raises(FileNotFoundError, match=r"a.*K=4") as e:
        wr.analyse({"x": [a], "y": [b]}, m, [1, 4], n_boot=5)
    assert str(a) in str(e.value)


def test_ablation_role_refused(tmp_path):
    m, rows = make_manifest(tmp_path)
    arms = two_arms(tmp_path, rows, seeds=(11,))
    bad = write_eval(tmp_path / "bad", rows, GT, ablation="reset-state", seed=11)
    with pytest.raises(ValueError, match="needs 'none'"):
        wr.analyse({"x": [bad], "y": arms["y"]}, m, [1, 4], n_boot=5)
    with pytest.raises(ValueError, match="needs 'reset-state'"):
        wr.analyse(arms, m, [1, 4], {"x": arms["x"], "y": arms["y"]}, n_boot=5)


def test_arm_roles_refused(tmp_path):
    m, rows = make_manifest(tmp_path)
    arms = two_arms(tmp_path, rows, seeds=(11, 12))
    with pytest.raises(ValueError, match="expected .*looped.*avgpool"):  # swapped arm order flips every sign
        wr.analyse({"y": arms["y"], "x": arms["x"]}, m, [1, 4], n_boot=5)
    ok = wr.analyse({"y": arms["y"], "x": arms["x"]}, m, [1, 4], n_boot=5,
                    expect_variants=("avgpool", "looped"))
    assert ok["variants"] == {"y": "avgpool", "x": "looped"}
    same = two_arms(tmp_path / "same", *[make_manifest(tmp_path / "same")[1]], seeds=(11, 12),
                    variants={"x": "looped", "y": "looped"})
    with pytest.raises(ValueError, match="both variant 'looped'"):
        wr.analyse(same, make_manifest(tmp_path / "same")[0], [1, 4], n_boot=5)
    mixed = {"x": [arms["x"][0], write_eval(tmp_path / "mix", rows, GT, variant="avgpool", seed=12)],
             "y": arms["y"]}
    with pytest.raises(ValueError, match="mixes variants"):
        wr.analyse(mixed, m, [1, 4], n_boot=5)


def test_seed_resolution_errors(tmp_path):
    m, rows = make_manifest(tmp_path)
    arms = two_arms(tmp_path, rows, seeds=(11, 12))
    nolink = write_eval(tmp_path / "nolink", rows, GT, seed=12, train_run=False)
    with pytest.raises(ValueError, match="nolink.*no train_run"):
        wr.analyse({"x": [arms["x"][0], nolink], "y": arms["y"]}, m, [1, 4], n_boot=5)
    (tmp_path / "x12" / "run.json").write_text("{}")  # unreadable seed
    with pytest.raises(ValueError, match="x12.*config.seed"):
        wr.analyse(arms, m, [1, 4], n_boot=5)
    other = write_eval(tmp_path / "y13", rows, GT, variant="avgpool", seed=13)
    arms = two_arms(tmp_path / "u", make_manifest(tmp_path / "u")[1], seeds=(11, 12))
    with pytest.raises(ValueError, match="same seed set"):
        wr.analyse({"x": arms["x"], "y": [arms["y"][0], other]}, m, [1, 4], n_boot=5)


def test_seed_pairing(tmp_path):
    m, rows = make_manifest(tmp_path)
    arms = two_arms(tmp_path, rows, {"x": [40, 30, 20], "y": [0, 0, 0]})
    res = wr.analyse(arms, m, [1, 4], n_boot=50)
    key = "all/s{}/D_narrow_recall_K4_minus_K1"
    pts = [res["contrasts"][key.format(s)]["point"] for s in (11, 12, 13)]
    assert all(p is not None and p > 0 for p in pts) and pts[0] > pts[1] > pts[2]  # liveness + seed order
    s = res["summary"]["all/D_narrow_recall_K4_minus_K1"]
    assert s["n_seeds"] == 3 and s["state"] == "all_positive"
    assert s["mean_of_seeds"] == pytest.approx(np.mean(pts))
    assert res["contrasts"][key.format(11)]["n_tiles"] == N_TILES
    assert res["contrasts"]["all/s11/K1_diff_narrow_recall"]["point"] == 0.0  # same K=1 predictions
    # per-arm gains share the draws and add up to D
    gx = res["contrasts"]["all/s11/x/gain_narrow_recall_K4_minus_K1"]
    gy = res["contrasts"]["all/s11/y/gain_narrow_recall_K4_minus_K1"]
    assert gx["point"] > 0 and gy["point"] == 0.0 and gx["lo"] is not None
    assert gx["point"] - gy["point"] == pytest.approx(pts[0])
    # misordered dir lists pair by seed, not position
    rev = {"x": arms["x"], "y": arms["y"][::-1]}
    res2 = wr.analyse(rev, m, [1, 4], n_boot=50)
    assert [res2["contrasts"][key.format(s)]["point"] for s in (11, 12, 13)] == pts
    # a seed whose arm2 gains more than arm1 flips the rule
    m2, rows2 = make_manifest(tmp_path / "flip")
    flip = two_arms(tmp_path / "flip", rows2, gain={"x": [40, 30, 0], "y": [0, 0, 10]})
    s2 = wr.analyse(flip, m2, [1, 4], n_boot=50)
    assert s2["summary"]["all/D_narrow_recall_K4_minus_K1"]["state"] == "not_all_positive"


def test_reset_state_interaction(tmp_path):
    m, rows = make_manifest(tmp_path)
    lab = np.asarray(Image.open(rows[0]["label"]))
    sg = skeletonize(lab == 3, method="zhang")

    def loss(c):  # normal K4 = GT (clDice 1); reset K4 cut at col c: precision 1, recall r
        r = sg[:, :c].sum() / sg.sum()
        return 1 - 2 * r / (1 + r)

    cuts = {"x": [60, 50, 70], "y": [30, 40, 20]}  # arm y (arm2) loses more under reset-state
    seeds = (11, 12, 13)
    sha = lambda n, sd: f"{n}{sd}" * 8  # noqa: E731
    # normal K1 differs from normal K4 (K1 = cut at 20, K4 = GT): a term reading K1 for K4 changes the value
    arms = {n: [write_eval(tmp_path / f"{n}n{sd}", rows, lambda k, lab: cut(lab, 20) if k == 1 else lab == 3,
                           sha=sha(n, sd), variant=VAR[n], seed=sd) for sd in seeds] for n in cuts}
    reset = {n: [write_eval(tmp_path / f"{n}r{sd}", rows, lambda k, lab, c=c: cut(lab, c),
                            ablation="reset-state", sha=sha(n, sd), ks=(4,), variant=VAR[n], seed=sd)
                 for sd, c in zip(seeds, cuts[n], strict=True)] for n in cuts}
    res = wr.analyse(arms, m, [1, 4], reset, n_boot=50)
    for i, sd in enumerate(seeds):
        want = loss(cuts["y"][i]) - loss(cuts["x"][i])  # arm2 - arm1, hand-derived from r = hits / skeleton
        got = res["contrasts"][f"all/s{sd}/reset_interaction_cldice_loss_K4"]["point"]
        assert want > 0.1 and got == pytest.approx(want, abs=1e-12), (sd, want, got)
        for n in cuts:  # per-arm loss with CI
            r = res["contrasts"][f"all/s{sd}/{n}/reset_cldice_loss_K4"]
            assert r["point"] == pytest.approx(loss(cuts[n][i]), abs=1e-12) and r["lo"] is not None
    summ = res["summary"]["all/reset_interaction_cldice_loss_K4"]
    assert summ["state"] == "all_positive"
    assert summ["mean_of_seeds"] == pytest.approx(np.mean([loss(c2) - loss(c1) for c1, c2 in
                                                           zip(cuts["x"], cuts["y"], strict=True)]))
    # reset dirs pair by seed, not position
    res_rev = wr.analyse(arms, m, [1, 4], {n: v[::-1] for n, v in reset.items()}, n_boot=50)
    assert res_rev["contrasts"] == res["contrasts"]
    # a reset dir of a different checkpoint than its pair is refused
    other = write_eval(tmp_path / "other", rows, GT, ablation="reset-state", sha="ff" * 32, ks=(4,),
                       variant="looped", seed=11)
    with pytest.raises(ValueError, match="checkpoint differs"):
        wr.analyse(arms, m, [1, 4], {"x": [other] + reset["x"][1:], "y": reset["y"]}, n_boot=5)


def test_empty_prediction_matches_staff(tmp_path):
    m, rows = make_manifest(tmp_path)
    empty = lambda k, lab: np.zeros(lab.shape, bool)  # noqa: E731
    arms = {"x": [write_eval(tmp_path / "x", rows, empty)],
            "y": [write_eval(tmp_path / "y", rows, empty, variant="avgpool")]}
    out = tmp_path / "o.json"
    wr.main(["--arm", f"x={arms['x'][0]}", "--arm", f"y={arms['y'][0]}", "--manifest", str(m),
             "--out", str(out), "--n-boot", "20"])
    res = json.loads(out.read_text())
    c = res["metrics"]["normal/x/s11/K4/all"]
    zeros = np.zeros((H, W), np.float32)
    staff = summarize(reduce(lambda x, y: x + y,
                             (image_counts(zeros, np.asarray(Image.open(r["label"]))) for r in rows)))
    # empty prediction on a road tile: staff gives 0.0, not None
    assert staff["cldice"] == 0.0 and c["cldice"] == 0.0
    assert c["iou"] == 0.0 and c["narrow_recall"] == 0.0 and c["narrow_width_ratio"] is None
    assert c["n_narrow_sk_px"] > 0 and c["n_tiles"] == N_TILES


def test_empty_pool_is_none_in_json(tmp_path):
    m, rows = make_manifest(tmp_path, width=30)  # wide roads only: the narrow pool is empty
    arms = {"x": [write_eval(tmp_path / "x", rows, GT)],
            "y": [write_eval(tmp_path / "y", rows, GT, variant="avgpool")]}
    res = wr.analyse(arms, m, [1, 4], n_boot=20)
    c = res["metrics"]["normal/x/s11/K4/all"]
    assert c["n_narrow_sk_px"] == 0 and c["n_wide_sk_px"] > 0 and c["wide_recall"] == 1.0
    assert c["narrow_recall"] is None and c["narrow_width_ratio"] is None
    assert res["contrasts"]["all/s11/D_narrow_recall_K4_minus_K1"]["point"] is None
    assert res["summary"]["all/D_narrow_recall_K4_minus_K1"]["state"] == "undefined"
    json.dumps(res, allow_nan=False)


def test_relative_reduction_narrow_recall(tmp_path):
    """Horizontal band, one skeleton px per interior column: gain = (cols added) / n_sk, so with arm1 adding
    40 cols and arm2 20 / 0 / 40 the reduction 1 - g2/g1 is 0.5 / 1.0 / 0.0 exactly; mean over seeds."""
    m, rows = make_manifest(tmp_path)
    arms = two_arms(tmp_path, rows, {"x": [40, 40, 40], "y": [20, 0, 40]})
    res = wr.analyse(arms, m, [1, 4], n_boot=50)
    key = "all/s{}/relative_reduction_narrow_recall_K4_minus_K1"
    pts = [res["contrasts"][key.format(s)] for s in (11, 12, 13)]
    assert [p["point"] for p in pts] == pytest.approx([0.5, 1.0, 0.0])
    assert all(p["n_undefined"] == 0 and p["lo"] is not None for p in pts)
    assert pts[0]["lo"] == pytest.approx(0.5) and pts[0]["hi"] == pytest.approx(0.5)  # same on every tile
    gx = res["contrasts"]["all/s11/x/gain_narrow_recall_K4_minus_K1"]["point"]
    gy = res["contrasts"]["all/s11/y/gain_narrow_recall_K4_minus_K1"]["point"]
    assert gx > 0 and 1 - gy / gx == pytest.approx(0.5)
    assert res["summary"]["all/relative_reduction_narrow_recall_K4_minus_K1"]["mean_of_seeds"] == \
        pytest.approx(0.5)


def test_relative_reduction_undefined_when_main_gain_zero(tmp_path):
    m, rows = make_manifest(tmp_path)
    arms = two_arms(tmp_path, rows, {"x": [0, 0, 0], "y": [20, 20, 20]})
    res = wr.analyse(arms, m, [1, 4], n_boot=50)
    r = res["contrasts"]["all/s11/relative_reduction_narrow_recall_K4_minus_K1"]
    assert r["point"] is None and r["n_undefined"] == 50 and r["lo"] is None
    assert res["summary"]["all/relative_reduction_narrow_recall_K4_minus_K1"]["mean_of_seeds"] is None
