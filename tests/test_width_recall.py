import json

import numpy as np
import pytest
from metrics import image_counts  # staff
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


def make_manifest(tmp_path):
    (tmp_path / "labels").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(N_TILES):
        lab = band(6, r0=30 + 4 * i)
        f = tmp_path / "labels" / f"t{i}.png"
        Image.fromarray(lab).save(f)
        rows.append({"id": f"{'rural' if i % 2 else 'urban'}/t{i}", "image": str(f), "label": str(f),
                     "domain": "rural" if i % 2 else "urban",
                     "condition": "ordinary"})
    m = tmp_path / "manifest.json"
    m.write_text(json.dumps(rows))
    return m, rows


def write_eval(root, rows, preds, ablation="none", sha="ab" * 32, ks=(1, 4)):
    """preds(k, lab) -> bool mask written as the staff mask."""
    for k in ks:
        for r in rows:
            with Image.open(r["label"]) as im:
                lab = np.asarray(im)
            f = root / f"pred_k{k}" / "masks" / f"{r['id']}.png"
            f.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(preds(k, lab).astype(np.uint8) * 255).save(f)
    (root / "report.json").write_text(json.dumps({"ablation": ablation, "variant": "looped",
                                                  "checkpoint_sha256": sha}))
    return root


def cut(lab, c):
    p = lab == 3
    p[:, c:] = False
    return p


def test_missing_k_errors(tmp_path):
    m, rows = make_manifest(tmp_path)
    a = write_eval(tmp_path / "a", rows, lambda k, lab: lab == 3, ks=(1,))
    b = write_eval(tmp_path / "b", rows, lambda k, lab: lab == 3)
    with pytest.raises(FileNotFoundError, match=r"a.*K=4") as e:
        wr.analyse({"x": [a], "y": [b]}, m, [1, 4], n_boot=5)
    assert str(a) in str(e.value)


def test_unequal_arm_counts_and_ablation_role_refused(tmp_path):
    m, rows = make_manifest(tmp_path)
    ds = [write_eval(tmp_path / f"d{i}", rows, lambda k, lab: lab == 3) for i in range(3)]
    with pytest.raises(ValueError, match="unequal"):
        wr.analyse({"x": ds[:2], "y": ds[2:]}, m, [1, 4], n_boot=5)
    bad = write_eval(tmp_path / "bad", rows, lambda k, lab: lab == 3, ablation="reset-state")
    with pytest.raises(ValueError, match="needs 'none'"):
        wr.analyse({"x": [bad], "y": [ds[0]]}, m, [1, 4], n_boot=5)
    with pytest.raises(ValueError, match="needs 'reset-state'"):
        wr.analyse({"x": [ds[0]], "y": [ds[1]]}, m, [1, 4], {"x": [ds[2]], "y": [ds[2]]}, n_boot=5)


def seeded_arms(tmp_path, gain1, gain2):
    """arm x / y dirs per seed; K1 predicts cols < 40, K4 predicts cols < 40 + gain (gain per seed)."""
    m, rows = make_manifest(tmp_path)
    arms = {}
    for name, gains in (("x", gain1), ("y", gain2)):
        arms[name] = [write_eval(tmp_path / f"{name}{s}", rows,
                                 lambda k, lab, g=g: cut(lab, 40 if k == 1 else 40 + g))
                      for s, g in enumerate(gains)]
    return m, arms


def test_seed_pairing(tmp_path):
    m, arms = seeded_arms(tmp_path, [40, 30, 20], [0, 0, 0])
    res = wr.analyse(arms, m, [1, 4], n_boot=50)
    key = "all/seed{}/D_narrow_recall_K4_minus_K1"
    pts = [res["contrasts"][key.format(s)]["point"] for s in range(3)]
    assert all(p is not None and p > 0 for p in pts) and pts[0] > pts[1] > pts[2]  # liveness + seed order
    s = res["summary"]["all/D_narrow_recall_K4_minus_K1"]
    assert s["n_seeds"] == 3 and s["state"] == "all_positive"
    assert s["mean_of_seeds"] == pytest.approx(np.mean(pts))
    assert res["contrasts"][key.format(0)]["n_tiles"] == N_TILES
    assert res["contrasts"]["all/seed0/K1_diff_narrow_recall"]["point"] == 0.0  # same K=1 predictions
    # a seed whose arm2 gains more than arm1 flips the rule
    m2, arms2 = seeded_arms(tmp_path / "flip", [40, 30, 0], [0, 0, 10])
    s2 = wr.analyse(arms2, m2, [1, 4], n_boot=50)["summary"]["all/D_narrow_recall_K4_minus_K1"]
    assert s2["state"] == "not_all_positive"


def test_reset_state_interaction(tmp_path):
    m, rows = make_manifest(tmp_path)
    lab = np.asarray(Image.open(rows[0]["label"]))
    sg = skeletonize(lab == 3, method="zhang")
    gt = lambda k, lab: lab == 3  # noqa: E731

    def loss(c):  # normal K4 = GT (clDice 1); reset K4 cut at col c: precision 1, recall r
        r = sg[:, :c].sum() / sg.sum()
        return 1 - 2 * r / (1 + r)

    cuts = {"x": [60, 50, 70], "y": [30, 40, 20]}  # arm y (arm2) loses more under reset-state
    sha = lambda n, s: f"{n}{s}" * 16  # noqa: E731
    arms = {n: [write_eval(tmp_path / f"{n}n{s}", rows, gt, sha=sha(n, s)) for s in range(3)] for n in cuts}
    reset = {n: [write_eval(tmp_path / f"{n}r{s}", rows, lambda k, lab, c=c: cut(lab, c),
                            ablation="reset-state", sha=sha(n, s), ks=(4,)) for s, c in enumerate(cuts[n])]
             for n in cuts}
    res = wr.analyse(arms, m, [1, 4], reset, n_boot=50)
    for s in range(3):
        want = loss(cuts["y"][s]) - loss(cuts["x"][s])  # arm2 - arm1, hand-derived from r = hits / skeleton
        got = res["contrasts"][f"all/seed{s}/reset_interaction_cldice_loss_K4"]["point"]
        assert want > 0.1 and got == pytest.approx(want, abs=1e-12), (s, want, got)
    summ = res["summary"]["all/reset_interaction_cldice_loss_K4"]
    assert summ["state"] == "all_positive"
    assert summ["mean_of_seeds"] == pytest.approx(np.mean([loss(c2) - loss(c1) for c1, c2 in
                                                           zip(cuts["x"], cuts["y"], strict=True)]))
    # swapping the arm order flips the sign
    sw = wr.analyse({"y": arms["y"], "x": arms["x"]}, m, [1, 4], {"y": reset["y"], "x": reset["x"]},
                    n_boot=50)
    assert sw["summary"]["all/reset_interaction_cldice_loss_K4"]["state"] == "not_all_positive"
    # a reset dir of a different checkpoint than its pair is refused
    other = write_eval(tmp_path / "other", rows, gt, ablation="reset-state", sha="ff" * 32, ks=(4,))
    with pytest.raises(ValueError, match="checkpoint differs"):
        wr.analyse(arms, m, [1, 4], {"x": [other] + reset["x"][1:], "y": reset["y"]}, n_boot=5)


def test_undefined_is_none_in_json(tmp_path):
    m, rows = make_manifest(tmp_path)
    empty = lambda k, lab: np.zeros(lab.shape, bool)  # noqa: E731
    arms = {n: [write_eval(tmp_path / n, rows, empty)] for n in ("x", "y")}
    out = tmp_path / "o.json"
    wr.main(["--arm", f"x={arms['x'][0]}", "--arm", f"y={arms['y'][0]}", "--manifest", str(m),
             "--out", str(out), "--n-boot", "20"])
    res = json.loads(out.read_text())
    c = res["metrics"]["normal/x/0/K4/all"]
    assert c["narrow_recall"] == 0.0 and c["narrow_width_ratio"] is None and c["cldice"] is None
    assert c["n_narrow_sk_px"] > 0 and c["n_tiles"] == N_TILES
    assert res["contrasts"]["all/seed0/D_cldice_K4_minus_K1"]["point"] is None
    assert res["summary"]["all/D_cldice_K4_minus_K1"]["state"] == "undefined"
