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
    assert m["precision"] is None and m["iou"] is None and m["recall"] is None and m["cldice"] is None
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


def _write_run(root, rows, preds, stress_ks, clean_ks, seed_tag="a"):
    """root/stress_data/manifest.json + pred_stress_k{K}/masks/<id>.png; root/clean/pred_k{K}/masks."""
    (root / "stress_data").mkdir(parents=True)
    (root / "stress_data" / "manifest.json").write_text(json.dumps(rows) + f"\n// {seed_tag}" * 0)
    for tag, ks, base in (("stress", stress_ks, root), ("clean", clean_ks, root / "clean")):
        for k in ks:
            for r in rows:
                with Image.open(r["label"]) as im:
                    lab = np.asarray(im)
                sub = f"pred_stress_k{k}" if tag == "stress" else f"pred_k{k}"
                f = base / sub / "masks" / f"{r['id']}.png"
                f.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(preds(tag, k, r, lab).astype(np.uint8) * 255).save(f)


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
    cross = out["contrasts"]["a_K4_minus_K0__vs__b_K1_minus_K0/occlusion/box_iou"]
    assert cross["point"] == gain["point"]  # b is perfect at every K: its K1-K0 gain is 0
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
