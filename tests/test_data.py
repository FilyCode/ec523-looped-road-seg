import numpy as np
import pytest
from PIL import Image

from roadseg import data, paths


def make_tree(root, n_urban=6, n_rural=9):
    for split in ("Train", "Val"):
        for dom, n in (("Urban", n_urban), ("Rural", n_rural)):
            (root / split / dom / "images_png").mkdir(parents=True)
            (root / split / dom / "masks_png").mkdir(parents=True)
            for i in range(n):
                rgb = np.full((32, 32, 3), i, np.uint8)
                lab = np.full((32, 32), 3 if i % 2 else 1, np.uint8)
                Image.fromarray(rgb).save(root / split / dom / "images_png" / f"{i}.png")
                Image.fromarray(lab).save(root / split / dom / "masks_png" / f"{i}.png")
    return root


def test_split_is_stratified_and_deterministic(tmp_path):
    tiles = data.scan(make_tree(tmp_path / "ds"))
    a = data.assign_split(tiles, seed=7)
    b = data.assign_split(tiles, seed=7)
    assert [t.split for t in a] == [t.split for t in b]
    for dom, n in (("urban", 6), ("rural", 9)):
        val = [t for t in a if t.domain == dom and t.split in ("dev", "holdout")]
        assert len(val) == n
        assert sum(t.split == "dev" for t in val) == round(2 * n / 3)
    assert {t.split for t in a if t.image.parts[-4] == "Train"} == {"train"}


def test_split_roundtrip_and_verify(tmp_path):
    tiles = data.assign_split(data.scan(make_tree(tmp_path / "ds")), seed=7)
    data.write_split(tiles, tmp_path / "s.csv")
    back = data.read_split(tmp_path / "s.csv")
    assert back == tiles
    data.verify_split(back)
    Image.fromarray(np.full((32, 32, 3), 255, np.uint8)).save(back[0].image)  # differs from all fixtures
    with pytest.raises(ValueError, match="sha256"):
        data.verify_split(back)


def test_staff_manifest_rows(tmp_path):
    tiles = data.assign_split(data.scan(make_tree(tmp_path / "ds")), seed=7)
    rows = data.staff_manifest(tiles, "dev")
    assert rows and all(r["condition"] == "ordinary" for r in rows)
    assert {r["domain"] for r in rows} == {"urban", "rural"}
    assert all(r["id"].split("/")[0] == r["domain"] for r in rows)


def test_forced_dev_tiles_never_in_holdout(tmp_path):
    tiles = data.scan(make_tree(tmp_path / "ds"))
    forced = {("urban", f"{i}.png") for i in range(4)} | {("rural", f"{i}.png") for i in range(6)}
    out = data.assign_split(tiles, seed=7, forced_dev=frozenset(forced))
    for t in out:
        if (t.domain, t.name) in forced and t.split != "train":
            assert t.split == "dev"
    assert sum(t.split == "dev" and t.domain == "urban" for t in out) == 4   # size unchanged: round(2*6/3)


def test_fold_of_is_two_balanced_blocks(tmp_path):
    tiles = [data.Tile("train", "urban", f"{i}.png", None, None, "", "") for i in range(256)]
    folds = [data.fold_of(t) for t in tiles]
    assert folds[:64] == [0] * 64 and folds[64:128] == [1] * 64 and sum(folds) == 128


def test_staff_seed_refused():
    with pytest.raises(ValueError):
        paths.assert_not_staff_seed(523)
