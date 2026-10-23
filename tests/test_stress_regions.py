import json

import numpy as np
import pytest
from PIL import Image

from scripts import stress_regions as sr  # noqa: E402  (tests/conftest.py puts REPO on sys.path)

F = sr.FIELDS


def lab_road(rows=(28, 36), cols=(0, 64)):
    lab = np.ones((64, 64), np.uint8)
    lab[rows[0]:rows[1], cols[0]:cols[1]] = 3
    return lab


def test_rect_at_edge_clipped():
    lab = lab_road()
    rc = sr.region_counts(lab == 3, lab, [50, 50, 30, 30], margin=32)  # runs off the corner
    assert rc["box"]["valid"] == 14 * 14
    assert rc["affected"]["valid"] == (64 - 18) * (64 - 18)  # grown to x,y >= 18, clipped at 64
    rc = sr.region_counts(lab == 3, lab, [0, 0, 10, 10], margin=32)  # grown past the origin: no wrap
    assert rc["affected"]["valid"] == 42 * 42
    rc = sr.region_counts(lab == 3, lab, [100, 100, 10, 10], margin=0)  # wholly outside: empty, no crash
    assert rc["box"]["valid"] == 0 and rc["outside"]["valid"] == 64 * 64


def test_regions_partition():
    lab = lab_road()
    lab[0:3, :] = 0  # ignore band: valid px differ from tile area
    pred = np.zeros((64, 64), bool)
    pred[26:40, 5:50] = True
    rc = sr.region_counts(pred, lab, [20, 20, 16, 16], margin=8)
    assert rc["tile"]["valid"] == (lab != 0).sum()
    for f in F:
        assert rc["affected"][f] + rc["outside"][f] == rc["tile"][f], f
        assert rc["box"][f] <= rc["affected"][f], f
    assert rc["tile"]["tp"] > 0 and rc["tile"]["fp"] > 0 and rc["tile"]["fn"] > 0  # liveness


def test_road_free_box_precision_none_fp_rate_exact():
    lab = np.ones((64, 64), np.uint8)
    pred = np.zeros((64, 64), bool)
    rc = sr.region_counts(pred, lab, [10, 10, 10, 10])
    m = sr.metrics(rc["box"])
    assert m["precision"] is None and m["iou"] is None and m["recall"] is None
    assert m["cldice"] == 1.0  # staff ratio: 0/0 skeleton precision and recall -> 1.0 each
    assert m["fp_rate"] == 0.0
    pred[10:15, 10:20] = True  # 50 of 100 box pixels
    rc = sr.region_counts(pred, lab, [10, 10, 10, 10])
    m = sr.metrics(rc["box"])
    assert rc["box"]["fp"] == 50 and m["fp_rate"] == 0.5 and m["precision"] == 0.0 and m["iou"] == 0.0


def test_region_cldice_full_tile_skeleton():
    lab = lab_road((28, 36), (0, 64))  # horizontal road crossing the box border
    pred = (lab == 3)
    pred[:, 30:34] = False  # gap inside the box
    rect = [24, 20, 16, 24]  # x 24..40
    rc = sr.region_counts(pred, lab, rect, margin=0)
    from skimage.morphology import skeletonize
    sg = skeletonize(lab == 3, method="zhang")
    sp = skeletonize(pred, method="zhang")
    box = np.zeros((64, 64), bool)
    box[20:44, 24:40] = True
    assert rc["box"]["sk_true"] == (sg & box).sum() > 0
    assert rc["box"]["sk_true_hit"] == (sg & box & pred).sum()
    assert rc["box"]["sk_true_hit"] < rc["box"]["sk_true"]  # gap seen
    assert rc["box"]["sk_pred"] == (sp & box).sum()
    assert rc["box"]["sk_pred_hit"] == (sp & box & (lab == 3)).sum()
    # a skeleton cropped to the box would lose the road-end pixels: full-tile skeleton differs from crop
    crop = skeletonize((lab == 3)[20:44, 24:40], method="zhang").sum()
    assert crop != rc["box"]["sk_true"]
    m = sr.metrics(rc["box"])
    assert 0 < m["cldice"] < 1


def test_paste_gt_control():
    lab = lab_road((20, 40), (0, 64))
    rect = [16, 16, 32, 32]
    pred = np.zeros((64, 64), bool)
    box = lab[16:48, 16:48] == 3
    pred[16:48, 16:48] = box
    rc = sr.region_counts(pred, lab, rect, margin=4)
    assert sr.metrics(rc["box"])["iou"] == 1.0
    assert sr.metrics(rc["outside"])["iou"] == 0.0 and rc["outside"]["tp"] == 0 and rc["outside"]["fn"] > 0


def _write_run(root, rows, preds, stress_ks, clean_ks, sha="ab" * 32, clean_sha=None, ablation="none",
               clean_ablation="none"):
    """root/stress_data/manifest.json + pred_stress_k{K}/masks/<id>.png; root/clean/pred_k{K}/masks.

    run.json (checkpoint sha) as staff predict writes it: pred_stress_k{min}/ and clean/pred_k4/."""
    (root / "stress_data").mkdir(parents=True)
    (root / "stress_data" / "manifest.json").write_text(json.dumps(rows))
    for tag, ks, base in (("stress", stress_ks, root), ("clean", clean_ks, root / "clean")):
        for k in ks:
            for r in rows:
                with Image.open(r["label"]) as im:
                    lab = np.asarray(im)
                sub = f"pred_stress_k{k}" if tag == "stress" else f"pred_k{k}"
                f = base / sub / "masks" / f"{r['id']}.png"
                f.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(preds(tag, k, r, lab).astype(np.uint8) * 255).save(f)
    run_dirs = ((root / f"pred_stress_k{min(stress_ks)}", sha, ablation),
                (root / "clean" / "pred_k4", clean_sha or sha, clean_ablation))
    for d, run_sha, abl in run_dirs:
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps({"checkpoint_sha256": run_sha, "ablation": abl}))


def make_rows(tmp_path, n_occ=4, n_blur=1):
    (tmp_path / "labels").mkdir(exist_ok=True)
    rows = []
    for i in range(n_occ + n_blur):
        lab = lab_road((26 + i, 38 + i), (0, 64)) if i % 2 == 0 else np.ones((64, 64), np.uint8)
        f = tmp_path / "labels" / f"t{i}.png"
        Image.fromarray(lab).save(f)
        corr = ({"kind": "occlusion", "rectangle_xywh": [20, 20, 24, 24]} if i < n_occ
                else {"kind": "blur", "sigma": 1.5})
        rows.append({"id": f"urban/t{i}", "image": str(f), "label": str(f), "domain": "urban",
                     "condition": "stress", "corruption": corr})
    return rows


def good_preds(tag, k, r, lab):
    """K improves inside the box on stress; clean is perfect."""
    gt = lab == 3
    if tag == "clean" or k >= 4:
        return gt
    out = gt.copy()
    out[20:44, 20:44] = False if k == 0 else out[20:44, 20:44]
    return out


def test_mixed_stress_manifest_refused(tmp_path):
    rows = make_rows(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    _write_run(a, rows, good_preds, (0, 1, 4), (0, 1, 4))
    rows2 = [dict(r) for r in rows]
    rows2[0] = {**rows2[0], "corruption": {"kind": "occlusion", "rectangle_xywh": [21, 20, 24, 24]}}
    _write_run(b, rows2, good_preds, (0, 1, 4), (0, 1, 4))
    with pytest.raises(ValueError, match="mixed stress manifests"):
        sr.analyse({"a": a, "b": b}, {"a": a / "clean", "b": b / "clean"}, [0, 1, 4], n_boot=5)


def test_missing_stress_k_errors(tmp_path):
    rows = make_rows(tmp_path)
    a = tmp_path / "a"
    _write_run(a, rows, good_preds, (0, 1), (0, 1, 4))
    with pytest.raises(FileNotFoundError, match=r"pred_stress_k4.*K=4"):
        sr.analyse({"a": a}, {"a": a / "clean"}, [0, 1, 4], n_boot=5)


def test_missing_clean_k_errors(tmp_path):
    rows = make_rows(tmp_path)
    a = tmp_path / "a"
    _write_run(a, rows, good_preds, (0, 1, 4), (0, 1))
    with pytest.raises(FileNotFoundError, match=r"pred_k4.*K=4"):
        sr.analyse({"a": a}, {"a": a / "clean"}, [0, 1, 4], n_boot=5)


def test_analyse_end_to_end_and_none_for_empty_pools(tmp_path):
    rows = make_rows(tmp_path)  # t0,t2 road-bearing (box contains road), t1,t3 road-free; t4 blur
    a, b = tmp_path / "a", tmp_path / "b"
    _write_run(a, rows, good_preds, (0, 1, 4), (0, 1, 4))
    _write_run(b, rows, lambda tag, k, r, lab: lab == 3, (0, 1, 4), (0, 1, 4))
    out = sr.analyse({"a": a, "b": b}, {"a": a / "clean", "b": b / "clean"}, [0, 1, 4], n_boot=50)
    assert len(out["git_head"]) == 40 and out["provenance"]["a"]["checkpoint_sha256"] == "ab" * 32
    assert out["n_tiles"]["occlusion"] == {"all": 4, "road_bearing": 2, "road_free": 2}
    assert out["n_tiles"]["shadow"] == {"all": 0, "road_bearing": 0, "road_free": 0}
    k0 = out["metrics"]["a/stress/K0/occlusion/box/road_bearing"]
    k4 = out["metrics"]["a/stress/K4/occlusion/box/road_bearing"]
    assert k4["iou"] == 1.0 and k0["iou"] < 1.0 and k0["n_tiles"] == 2 and k0["n_valid_px"] > 0
    free = out["metrics"]["a/stress/K4/occlusion/box/road_free"]
    assert free["precision"] is None and free["fp_rate"] == 0.0 and free["n_tiles"] == 2
    blur = out["metrics"]["a/stress/K4/blur/tile/all"]
    assert blur["n_tiles"] == 1 and blur["iou"] == 1.0  # whole-tile only; no box/affected/outside cells
    assert "a/stress/K4/blur/box/all" not in out["metrics"]
    gain = out["contrasts"]["a/occlusion/box_iou_gain_K4_minus_K0"]
    assert gain["point"] > 0 and gain["lo"] > 0 and gain["n_tiles"] == 2
    cross = out["contrasts"]["a_K4_minus_K0__vs__b_K4_minus_K0/occlusion/box_iou"]
    assert cross["point"] == gain["point"]  # b is perfect at every K: its K4-K0 gain is 0
    assert out["contrasts"]["a/shadow/box_iou_gain_K4_minus_K0"]["point"] is None  # empty pool
    assert [g["id"] for g in out["gains"]] == ["urban/t0", "urban/t2"]
    json.dumps(out)


def test_contrasts_share_draws():
    """Two contrasts on identical tiles use identical idx: same terms in a different order agree exactly."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 20, size=(15, len(F)))
    b = rng.integers(0, 20, size=(15, len(F)))
    r1 = sr.contrast([(1, a), (-1, b)], sr._metric("fp_rate"), 100, 7)
    r2 = sr.contrast([(-1, b), (1, a)], sr._metric("fp_rate"), 100, 7)
    assert r1["n_undefined"] == 0 and r1["lo"] == r2["lo"] and r1["hi"] == r2["hi"]


# --- hand-computed contrasts -------------------------------------------------------------------------
# Road tile: GT road rows 28:36 over the full width. Box = x 20:44, y 20:44; margin 4 -> affected x,y 16:48.
# Road px in box = 8 * 24 = 192; outside (x 0:16 and 48:64) = 8 * 32 = 256. No FP: IoU = 1 - dropped / road.
# stress K0=K1: box cols 20:44 dropped (box IoU 0), outside cols 0:16 dropped (IoU 0.5); stress K4 perfect.
# clean  K0=K1: box cols 20:32 dropped (box IoU 0.5), outside cols 0:8 dropped (IoU 0.75); clean K4 perfect.
#   stress gain: box 1.0, outside 0.5; clean gain: box 0.5, outside 0.25.
#   locality DiD = 1.0 - 0.5 = 0.5; clean-referenced = (1.0 - 0.5) - (0.5 - 0.25) = 0.25.
# Road-free tile (no road): stress K4 has 96 FP px in the box, K1 has 24, K0 none; box = 576 px.
#   fp-rate change K4-K1 = 96/576 - 24/576 = 0.125; K4-K0 = 96/576.
DROPS = {("stress", 0): [(20, 44), (0, 16)], ("stress", 1): [(20, 44), (0, 16)],
         ("clean", 0): [(20, 32), (0, 8)], ("clean", 1): [(20, 32), (0, 8)]}


def contrast_preds(tag, k, r, lab):
    pred = lab == 3
    if r["id"].endswith("road"):
        for c0, c1 in DROPS.get((tag, k), []):
            pred[28:36, c0:c1] = False
    elif tag == "stress":
        pred[:] = False
        pred[20:21, 20:44] = k == 1 or k == 4
        if k == 4:
            pred[20:24, 20:44] = True
    return pred


def contrast_rows(tmp_path):
    (tmp_path / "labels").mkdir(exist_ok=True)
    rows = []
    for name, lab in (("road", lab_road((28, 36), (0, 64))), ("free", np.ones((64, 64), np.uint8))):
        f = tmp_path / "labels" / f"{name}.png"
        Image.fromarray(lab).save(f)
        rows.append({"id": f"urban/{name}", "image": str(f), "label": str(f), "domain": "urban",
                     "condition": "stress",
                     "corruption": {"kind": "occlusion", "rectangle_xywh": [20, 20, 24, 24]}})
    return rows


def run_contrasts(tmp_path, models=("a",), control_ks=None):
    rows = contrast_rows(tmp_path)
    dirs = {}
    for m in models:
        dirs[m] = tmp_path / m
        _write_run(dirs[m], rows, contrast_preds, (0, 1, 4), (0, 1, 4))
    return sr.analyse(dirs, {m: d / "clean" for m, d in dirs.items()}, [0, 1, 4], margin=4, n_boot=20,
                      control_ks=control_ks)


def test_locality_and_clean_referenced_did_values(tmp_path):
    C = run_contrasts(tmp_path)["contrasts"]
    gain = C["a/occlusion/box_iou_gain_K4_minus_K0"]
    assert gain["point"] == pytest.approx(1.0)
    assert C["a/occlusion/locality_did_K4_minus_K0"]["point"] == pytest.approx(0.5)
    assert C["a/occlusion/clean_referenced_did_K4_minus_K0"]["point"] == pytest.approx(0.25)
    assert C["a/occlusion/locality_did_K4_minus_K1"]["point"] == pytest.approx(0.5)
    assert C["a/occlusion/clean_referenced_did_K4_minus_K1"]["point"] == pytest.approx(0.25)


def test_road_free_fp_rate_change_values(tmp_path):
    out = run_contrasts(tmp_path)
    C = out["contrasts"]
    r = C["a/occlusion/road_free_fp_rate_change_K4_minus_K1"]
    assert r["point"] == pytest.approx(72 / 576) and r["n_tiles"] == 1 and r["n_valid_px"] == 576
    assert C["a/occlusion/road_free_fp_rate_change_K4_minus_K0"]["point"] == pytest.approx(96 / 576)
    assert out["metrics"]["a/stress/K1/occlusion/box/road_free"]["counts"]["fp"] == 24


def test_cross_model_comparison_k_per_model(tmp_path):
    out = run_contrasts(tmp_path, models=("a", "b", "c"), control_ks={"b": 1})
    C = out["contrasts"]
    assert out["control_ks"] == {"a": 4, "b": 1, "c": 4}
    # b: K1 == K0 so its gain is 0 -> contrast = main gain 1.0; c: K4 gain = main's -> 0.0
    assert C["a_K4_minus_K0__vs__b_K1_minus_K0/occlusion/box_iou"]["point"] == pytest.approx(1.0)
    assert C["a_K4_minus_K0__vs__c_K4_minus_K0/occlusion/box_iou"]["point"] == pytest.approx(0.0)
    assert not any("b_K4" in k or "c_K1" in k for k in C)


def test_comparison_k_must_be_in_ks(tmp_path):
    with pytest.raises(ValueError, match="comparison K"):
        run_contrasts(tmp_path, models=("a", "b"), control_ks={"b": 2})


def test_parse_model_k_suffix():
    assert sr.parse_model("A=/x/y:1")[2] == 1 and sr.parse_model("A=/x/y")[2] == 4
    assert str(sr.parse_model("A=/x/y:1")[1]) == "/x/y"


def test_clean_dir_checkpoint_mismatch_refused(tmp_path):
    rows = make_rows(tmp_path)
    a = tmp_path / "a"
    _write_run(a, rows, good_preds, (0, 1, 4), (0, 1, 4), sha="ab" * 32, clean_sha="cd" * 32)
    with pytest.raises(ValueError, match="different checkpoints"):
        sr.analyse({"a": a}, {"a": a / "clean"}, [0, 1, 4], n_boot=5)


def test_clean_dir_ablation_mismatch_refused(tmp_path):
    rows = make_rows(tmp_path)
    a, b = tmp_path / "a", tmp_path / "b"
    _write_run(a, rows, good_preds, (0, 1, 4), (0, 1, 4), ablation="no-mask-feedback", clean_ablation="none")
    with pytest.raises(ValueError, match=r"ablation.*no-mask-feedback.*none") as e:
        sr.analyse({"a": a}, {"a": a / "clean"}, [0, 1, 4], n_boot=5)
    assert str(a) in str(e.value) and str(a / "clean") in str(e.value)
    _write_run(b, rows, good_preds, (0, 1, 4), (0, 1, 4), ablation="no-mask-feedback",
               clean_ablation="no-mask-feedback")
    out = sr.analyse({"b": b}, {"b": b / "clean"}, [0, 1, 4], n_boot=5)
    assert out["provenance"]["b"]["ablation"] == "no-mask-feedback"
    assert out["provenance"]["b"]["clean_ablation"] == "no-mask-feedback"


def test_region_cldice_staff_convention():
    """cli/metrics.py summarize: skeleton precision/recall via ratio (0/0 -> 1.0), clDice 0.0 if p+r == 0."""
    lab = lab_road((28, 36), (0, 64))
    rect = [20, 20, 24, 24]
    # empty prediction on a road box: p = 0/0 -> 1.0, r = 0/n -> 0.0 -> clDice 2*1*0/1 = 0.0
    m = sr.metrics(sr.region_counts(np.zeros((64, 64), bool), lab, rect)["box"])
    assert m["cldice"] == 0.0
    # prediction only off-road in a road box: p = 0/n = 0, r = 0 -> p + r == 0 -> 0.0
    off = np.zeros((64, 64), bool)
    off[38:42, 20:44] = True
    rc = sr.region_counts(off, lab, rect)["box"]
    assert rc["sk_pred"] > 0 and rc["sk_pred_hit"] == 0 and rc["sk_true"] > 0
    assert sr.metrics(rc)["cldice"] == 0.0
    # road-free box, empty prediction: 0/0 on both sides -> 1.0
    free = np.ones((64, 64), np.uint8)
    assert sr.metrics(sr.region_counts(np.zeros((64, 64), bool), free, rect)["box"])["cldice"] == 1.0
    # no valid pixels in the region at all -> None
    far = sr.region_counts(np.zeros((64, 64), bool), lab, [100, 100, 10, 10])["box"]
    assert far["valid"] == 0 and sr.metrics(far)["cldice"] is None


# --- per-model gains and share of the main gain (spec E2) ---------------------------------------------
# Same road tile as above (box road 192 px, outside road 256 px). Main a: stress K0 drops box + cols 0:16;
# stress K4 perfect -> box gain 1.0, outside gain 0.5. Control b: same K0, K4 recovers box cols 20:32 only
# (box IoU 0.5), outside perfect -> box gain 0.5, outside gain 0.5, share 0.5 / 1.0 = 0.5.
# Control c: K1 == K0 -> gain 0 -> share 0.0. Control d: K4 perfect (as main).
def _model_preds(model):
    def preds(tag, k, r, lab):
        pred = lab == 3
        if not r["id"].endswith("road") or tag == "clean":
            return pred
        if k == 0 or (model == "c" and k == 1):
            pred[28:36, 20:44] = False
            pred[28:36, 0:16] = False
        elif k == 4 and model == "b":
            pred[28:36, 32:44] = False
        return pred
    return preds


def run_models(tmp_path, models, control_ks=None, perfect_main=False):
    rows = contrast_rows(tmp_path)
    dirs = {}
    for m in models:
        dirs[m] = tmp_path / m
        fn = (lambda tag, k, r, lab: lab == 3) if perfect_main and m == "a" else _model_preds(m)
        _write_run(dirs[m], rows, fn, (0, 1, 4), (0, 1, 4))
    return sr.analyse(dirs, {m: d / "clean" for m, d in dirs.items()}, [0, 1, 4], margin=4, n_boot=20,
                      control_ks=control_ks)


def test_per_model_gains_and_share_values(tmp_path):
    C = run_models(tmp_path, ("a", "b", "c", "d"), control_ks={"c": 1})["contrasts"]
    assert C["a/occlusion/outside_iou_gain_K4_minus_K0"]["point"] == pytest.approx(0.5)
    assert C["b/occlusion/box_iou_gain_K4_minus_K0"]["point"] == pytest.approx(0.5)
    assert C["b/occlusion/outside_iou_gain_K4_minus_K0"]["point"] == pytest.approx(0.5)
    assert C["c/occlusion/box_iou_gain_K1_minus_K0"]["point"] == pytest.approx(0.0)
    assert C["c/occlusion/outside_iou_gain_K1_minus_K0"]["point"] == pytest.approx(0.0)
    share = C["b/occlusion/box_gain_share_of_a_K4_minus_K0"]
    assert share["point"] == pytest.approx(0.5) and share["lo"] == pytest.approx(0.5)
    assert share["hi"] == pytest.approx(0.5) and share["n_undefined"] == 0 and share["n_tiles"] == 1
    assert C["c/occlusion/box_gain_share_of_a_K4_minus_K0"]["point"] == pytest.approx(0.0)
    gd, ga = (C[f"{m}/occlusion/box_iou_gain_K4_minus_K0"]["point"] for m in "da")
    assert C["d/occlusion/box_gain_share_of_a_K4_minus_K0"]["point"] == pytest.approx(gd / ga)


def test_share_none_and_counted_when_main_gain_zero(tmp_path):
    C = run_models(tmp_path, ("a", "b"), perfect_main=True)["contrasts"]
    assert C["a/occlusion/box_iou_gain_K4_minus_K0"]["point"] == 0.0  # main perfect at every K
    share = C["b/occlusion/box_gain_share_of_a_K4_minus_K0"]
    assert share["point"] is None and share["n_undefined"] == 20 and share["lo"] is None
