import numpy as np
import pytest
from PIL import Image
from safetensors.torch import save_file

from roadseg import data
from roadseg.encoders import dinov2
from scripts import train_h0_shard as ths
from scripts.w3_arms import Arm


def _write_tile(tmp_path, split, domain, stem, img_px=56, road_px=4):
    """The image file is small for speed (encode_any resizes to the arm's img_size regardless of the file's
    native size); the mask is the real staff 1024x1024 (encode_tiles's label tensor assumes that, like the
    real dataset)."""
    img_dir = tmp_path / split / domain / "images_png"
    mask_dir = tmp_path / split / domain / "masks_png"
    img_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    rgb = np.random.randint(0, 255, (img_px, img_px, 3), dtype=np.uint8)
    mask = np.zeros((1024, 1024), dtype=np.uint8)
    mask[:road_px] = 3  # a little road
    Image.fromarray(rgb).save(img_dir / f"{stem}.png")
    Image.fromarray(mask).save(mask_dir / f"{stem}.png")
    return data.Tile(split, domain, f"{stem}.png", img_dir / f"{stem}.png", mask_dir / f"{stem}.png",
                     data.sha256(img_dir / f"{stem}.png"), data.sha256(mask_dir / f"{stem}.png"))


def _tiny_arm(tmp_path, mode="last", n_layers=1, img_size=56):
    vit = dinov2.build_vit("vit_base_patch14_dinov2.lvd142m", img_size)
    weights = tmp_path / "e.safetensors"
    save_file(vit.state_dict(), str(weights))
    return Arm("t", "vit_base_patch14_dinov2.lvd142m", img_size, weights, mode, n_layers=n_layers)


def test_shard_tiles_splits_by_the_manifest(tmp_path):
    t1 = _write_tile(tmp_path, "train", "rural", "1")
    t2 = _write_tile(tmp_path, "dev", "rural", "2")
    shard = {"tiles": {data.tile_id(t1): "train", data.tile_id(t2): "dev"}}
    train, dev = ths.shard_tiles([t1, t2], shard)
    assert train == [t1] and dev == [t2]


def test_shard_tiles_raises_on_an_unknown_id():
    t1 = data.Tile("train", "rural", "1.png", "i", "m", "h1", "h2")
    with pytest.raises(ValueError):
        ths.shard_tiles([t1], {"tiles": {"rural/999": "train"}})


def test_encode_tiles_last_mode_shapes(tmp_path):
    arm = _tiny_arm(tmp_path, mode="last")
    tiles = [_write_tile(tmp_path, "train", "rural", str(i)) for i in range(3)]
    feats, labels, domains, geom = ths.encode_tiles(arm, tiles, "cpu", batch=2)
    assert feats.shape == (3, geom["channels"], geom["grid"], geom["grid"])
    assert labels.shape == (3, 1024, 1024)
    assert domains == ["rural", "rural", "rural"]
    assert geom["channels"] == 768 and geom["patch"] == 14


def test_encode_tiles_multilayer_mode_shapes(tmp_path):
    arm = _tiny_arm(tmp_path, mode="multilayer", n_layers=4)
    tiles = [_write_tile(tmp_path, "train", "urban", str(i)) for i in range(2)]
    feats, labels, domains, geom = ths.encode_tiles(arm, tiles, "cpu", batch=4)
    assert feats.shape[1] == 4 * 768 == geom["channels"]


def test_run_end_to_end_cpu_smoke(tmp_path):
    """encode -> train_h0.fit -> train_h0.score on a 4-tile shard, no GPU needed: the pipeline `run()`
    wires together (at the real 64x64 grid, `run()` itself is exercised by the qsub smoke job -- too slow
    to run here at full image size, so this test proves the wiring at a tiny image size instead)."""
    from roadseg import train_h0

    arm = _tiny_arm(tmp_path, mode="last")
    train = [_write_tile(tmp_path, "train", "rural", f"tr{i}") for i in range(2)]
    dev = [_write_tile(tmp_path, "dev", "rural", f"dv{i}") for i in range(2)]
    shard = {"tiles": {data.tile_id(t): "train" for t in train} | {data.tile_id(t): "dev" for t in dev}}
    train_got, dev_got = ths.shard_tiles(train + dev, shard)
    assert train_got == train and dev_got == dev

    ftr, ltr, _, geom = ths.encode_tiles(arm, train_got, "cpu", batch=2)
    fdev, ldev, ddev, _ = ths.encode_tiles(arm, dev_got, "cpu", batch=2)
    head = train_h0.fit(ftr, ltr, seed=1, epochs=1, bs=2, device="cpu", tag="smoke")
    score = train_h0.score(head, fdev, ldev, ddev)
    assert 0.0 <= ths.overall_a(score) <= 1.0
    assert geom["grid"] == 4  # 56 // 14: the contract's 64x64 is checked by run(), not encode_tiles
