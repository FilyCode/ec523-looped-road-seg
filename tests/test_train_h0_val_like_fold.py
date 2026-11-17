import json

from scripts import train_h0_val_like_fold as hvlf  # noqa: E402


def test_combined_tiles_is_train_plus_holdout_only_components(tmp_path, monkeypatch):
    csv_path = tmp_path / "roadseg_v1.csv"
    csv_path.write_text(
        "split,domain,name,image,mask,image_sha256,mask_sha256\n"
        "train,rural,1.png,img,msk,sha,sha\n"
        "dev,rural,2.png,img,msk,sha,sha\n"
        "holdout,rural,3.png,img,msk,sha,sha\n"
        "holdout,rural,4.png,img,msk,sha,sha\n"
    )
    abutment_path = tmp_path / "abutment.json"
    # rural/2 (dev) abuts rural/3 (holdout): that component is mixed, excluded. rural/4 is isolated holdout.
    pairs = [{"a": "rural/2", "b": "rural/3", "dir": "h", "mad": 1.0}]
    abutment_path.write_text(json.dumps({"pairs": pairs}))

    tiles = hvlf.combined_tiles(csv_path, abutment_path)
    ids = sorted(hvlf.data.tile_id(t) for t in tiles)
    assert ids == ["rural/1", "rural/4"]
    assert all(t.split in ("train", "holdout") for t in tiles)
