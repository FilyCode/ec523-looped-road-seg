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
                          keep_probs=())  # no probabilities on disk: the gallery reads masks/ only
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
