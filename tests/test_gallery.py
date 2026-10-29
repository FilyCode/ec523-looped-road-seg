import json

import numpy as np
from baseline import DemoBaseline  # staff
from common import load_manifest  # staff
from make_demo import generate  # staff
from PIL import Image

from scripts import gallery, run_eval  # noqa: E402  (tests/conftest.py puts REPO on sys.path)


def demo_loader(checkpoint, device):
    return DemoBaseline()


def test_gallery_png_has_five_columns(tmp_path):
    demo = generate(tmp_path / "demo")
    ev = tmp_path / "out"
    run_eval.evaluate_all(demo / "model.safetensors", demo / "model.safetensors", demo / "manifest.json",
                          ev, stress_seed=1002, device="cpu", ks=(0, 1, 2, 4), loader=demo_loader,
                          keep_probs=(), variant="submission")  # gallery reads masks/ only
    # the untrained demo model leaves K=0 and K=4 identical; make tile 0 a clear gain and tile 1 a clear drop
    for image_id, (m0, m4) in {"synthetic_0": (0, 255), "synthetic_1": (255, 0)}.items():
        row = next(r for r in load_manifest(demo / "manifest.json") if r["id"] == image_id)
        with Image.open(row["label"]) as im:
            gt = (np.asarray(im) == 3) * 255
        for k, v in ((0, m0), (4, m4)):
            mask = (gt if v else 0 * gt).astype(np.uint8)
            Image.fromarray(mask).save(ev / f"pred_k{k}" / "masks" / f"{image_id}.png")
    written = gallery.main(["--eval-dir", str(ev), "--manifest", str(demo / "manifest.json"),
                            "--n", "12", "--tile", "48"])
    assert {p.name for p in written} == {"largest_drop.png", "largest_gain.png"}
    assert (ev / "gallery" / "largest_drop.txt").read_text().startswith("synthetic_1\t-")
    assert all(p.exists() and p.parent == ev / "gallery" for p in written)
    for p in written:
        with Image.open(p) as im:
            w, h = im.size
        assert w == 5 * 48 and h % 48 == 0 and h >= 48


def test_rows_select_extremes_without_duplicates():
    deltas = {f"t{i}": float(i - 15) for i in range(30)}
    drops, gains = gallery.select(deltas, 12)
    assert drops == [f"t{i}" for i in range(12)]
    assert gains == [f"t{i}" for i in range(29, 17, -1)]
    drops, gains = gallery.select({"a": -1.0, "b": 2.0}, 12)
    assert drops == ["a"] and gains == ["b"]


def test_select_only_takes_the_right_sign():
    drops, gains = gallery.select({"a": 0.0, "b": 0.3, "c": 0.1, "d": 0.0}, 12)
    assert drops == [] and gains == ["b", "c"]  # no tile got worse: no "largest drop"; zeros are neither
    drops, gains = gallery.select({"a": 0.0, "b": -0.3}, 12)
    assert drops == ["b"] and gains == []


def test_difference_panel_colours():
    truth = np.array([[True, True, False, False, True]])
    p0 = np.array([[True, False, False, True, True]])
    p4 = np.array([[True, True, True, False, True]])
    valid = np.array([[True, True, True, True, False]])
    d = gallery.diff_panel(p0, p4, truth, valid)
    assert d.shape == (1, 5, 3)
    assert tuple(d[0, 1]) == gallery.GREEN       # wrong at K=0, right at K=4
    assert tuple(d[0, 2]) == gallery.RED         # right at K=0, wrong at K=4
    assert tuple(d[0, 3]) == gallery.GREEN
    assert tuple(d[0, 0]) == gallery.GREY        # same at both
    assert tuple(d[0, 4]) == (0, 0, 0)           # ignore label


# ---- unselected (random) gallery and pinhole crop -------------------------------------------------

def test_sample_ids_is_deterministic_and_order_independent():
    ids = [f"t{i}" for i in range(50)]
    a = gallery.sample_ids(ids, 6, 7)
    assert a == gallery.sample_ids(list(reversed(ids)), 6, 7)  # sorted first: input order is irrelevant
    assert len(set(a)) == 6 and set(a) <= set(ids)
    assert a != gallery.sample_ids(ids, 6, 8)
    assert len(gallery.sample_ids(ids, 100, 7)) == 50  # N larger than the pool: take all


def test_shown_ks_reports_missing(tmp_path):
    for k in (0, 4):
        (tmp_path / f"pred_k{k}" / "masks").mkdir(parents=True)
    shown, missing = gallery.shown_ks(tmp_path, (0, 1, 4, 8))
    assert shown == [0, 4] and missing == [1, 8]


def _holey(h=300, w=300):
    m = np.ones((h, w), bool)
    m[:, :] = True
    return m


def test_densest_hole_window_finds_the_dense_cluster():
    m = _holey()
    for y in range(200, 240, 8):          # 5x5 pinholes of 3x3 around (200..232, 100..132)
        for x in range(100, 140, 8):
            m[y:y + 3, x:x + 3] = False
    m[10:13, 10:13] = False               # a lone hole elsewhere
    m[50:150, 250:299] = False            # large background region: not a hole (> 16 px)
    y0, x0, n = gallery.densest_hole_window(m, size=128, max_hole=16)
    assert n == 25
    assert y0 <= 200 and y0 + 128 > 232 and x0 <= 100 and x0 + 128 > 132


def test_holes_touching_border_or_large_are_not_counted():
    m = _holey(64, 64)
    m[0:3, 0:3] = False                   # touches border
    m[20:40, 20:40] = False               # 20x20: larger than 16 px
    m[50:52, 50:52] = False               # real pinhole
    _, _, n = gallery.densest_hole_window(m, size=32, max_hole=16)
    assert n == 1
    assert gallery.pinholes(m).sum() == 1


def test_pinholes_on_empty_and_full_masks():
    assert gallery.pinholes(np.zeros((20, 20), bool)).sum() == 0  # all background touches the border
    assert gallery.pinholes(np.ones((20, 20), bool)).sum() == 0   # no background at all
    assert gallery.densest_hole_window(np.zeros((20, 20), bool), size=8)[2] == 0


def test_random_mode_writes_outputs_and_ignores_missing_k(tmp_path, capsys):
    demo = generate(tmp_path / "demo")
    ev = tmp_path / "out"
    run_eval.evaluate_all(demo / "model.safetensors", demo / "model.safetensors", demo / "manifest.json",
                          ev, stress_seed=1002, device="cpu", ks=(0, 4), loader=demo_loader, keep_probs=(),
                          variant="submission")
    man = str(demo / "manifest.json")
    out = tmp_path / "g"
    written = gallery.main(["--eval-dir", str(ev), "--manifest", man, "--random", "2", "--seed", "7",
                            "--tile", "32", "--pinhole-crop", "--out-dir", str(out)])
    err = capsys.readouterr().err
    assert "K=1" in err and "K=8" in err  # missing K named on stderr
    names = {p.name for p in written}
    assert {"random_seed7.png", "pinhole_seed7.png"} <= names
    side = json.loads((out / "random_seed7.json").read_text())
    assert side["seed"] == 7 and len(side["ids"]) == 2 and side["ks"] == [0, 4] and side["git_head"]
    txt = (out / "random_seed7.txt").read_text().splitlines()
    assert [ln.split("\t")[0] for ln in txt] == side["ids"]
    with Image.open(out / "random_seed7.png") as im:
        assert im.size == ((2 + 2) * 32, 2 * 32)  # RGB | GT | K0 | K4 per tile
