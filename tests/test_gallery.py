import numpy as np
import pytest
import torch
from baseline import DemoBaseline  # staff
from make_demo import generate  # staff
from PIL import Image

from scripts import gallery, run_eval  # noqa: E402  (tests/conftest.py puts REPO on sys.path)


def demo_loader(checkpoint, device):
    return DemoBaseline()


@pytest.fixture
def restore_determinism():
    """Staff predict.main turns torch deterministic mode on globally; do not leak it to other tests."""
    prev = torch.are_deterministic_algorithms_enabled()
    yield
    torch.use_deterministic_algorithms(prev)


def test_gallery_png_has_five_columns(tmp_path, restore_determinism):
    demo = generate(tmp_path / "demo")
    ev = tmp_path / "out"
    run_eval.evaluate_all(demo / "model.safetensors", demo / "model.safetensors", demo / "manifest.json",
                          ev, stress_seed=1002, device="cpu", ks=(0, 1, 2, 4), loader=demo_loader,
                          keep_probs=(0, 4))
    written = gallery.main(["--eval-dir", str(ev), "--manifest", str(demo / "manifest.json"),
                            "--n", "12", "--tile", "48"])
    assert written and all(p.exists() and p.parent == ev / "gallery" for p in written)
    for p in written:
        with Image.open(p) as im:
            w, h = im.size
        assert w == 5 * 48 and h % 48 == 0 and h >= 48


def test_rows_select_extremes_without_duplicates():
    deltas = {f"t{i}": float(i) for i in range(30)}
    drops, gains = gallery.select(deltas, 12)
    assert drops == [f"t{i}" for i in range(12)]
    assert gains == [f"t{i}" for i in range(29, 17, -1)]
    drops, gains = gallery.select({"a": -1.0, "b": 2.0}, 12)
    assert set(drops).isdisjoint(gains) and set(drops) | set(gains) == {"a", "b"}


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
