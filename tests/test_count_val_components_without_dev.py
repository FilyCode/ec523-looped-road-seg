import json

from scripts import count_val_components_without_dev as cvc  # noqa: E402


def test_origins_keys_by_domain_and_stem(tmp_path):
    csv_path = tmp_path / "roadseg_v1.csv"
    csv_path.write_text(
        "split,domain,name,image,mask,image_sha256,mask_sha256\n"
        "dev,rural,1.png,img,msk,sha,sha\n"
        "holdout,rural,2.png,img,msk,sha,sha\n"
        "train,urban,3.png,img,msk,sha,sha\n"
    )
    out = cvc.origins(csv_path)
    assert out == {"rural/1": "dev", "rural/2": "holdout", "urban/3": "train"}


def test_run_separates_dev_only_mixed_and_holdout_only_components(tmp_path):
    """Graph: {dev/1 - holdout/2} mixed; {holdout/3} isolated, holdout-only; {dev/4} isolated, dev-only.
    Train tiles never abut anything here (dataset fact, not re-derived)."""
    csv_path = tmp_path / "roadseg_v1.csv"
    csv_path.write_text(
        "split,domain,name,image,mask,image_sha256,mask_sha256\n"
        "dev,rural,1.png,img,msk,sha,sha\n"
        "holdout,rural,2.png,img,msk,sha,sha\n"
        "holdout,rural,3.png,img,msk,sha,sha\n"
        "dev,rural,4.png,img,msk,sha,sha\n"
        "train,rural,5.png,img,msk,sha,sha\n"
    )
    abutment_path = tmp_path / "abutment.json"
    pairs = [{"a": "rural/1", "b": "rural/2", "dir": "h", "mad": 1.0}]
    abutment_path.write_text(json.dumps({"pairs": pairs}))

    out_path = tmp_path / "out.json"
    result = cvc.run(csv_path, abutment_path, out_path)

    assert result["n_components"] == 3
    assert result["n_mixed_dev_holdout_components"] == 1 and result["n_mixed_dev_holdout_tiles"] == 2
    assert result["n_holdout_only_components"] == 1 and result["n_holdout_only_tiles"] == 1
    assert result["n_dev_only_components"] == 1 and result["n_dev_only_tiles"] == 1
    assert result["holdout_only_tile_ids"] == ["rural/3"]
    assert json.loads(out_path.read_text())["n_holdout_only_tiles"] == 1


def test_matches_kl118_on_the_real_split(tmp_path):
    """KL-118: 76 components, 1349 tiles mix dev and holdout. Pinned regression against the real data files
    so a future change to splits/abutment_v1.json or roadseg_v1.csv is caught, not silently drifted past."""
    result = cvc.run(str(cvc._bootstrap.REPO / "splits" / "roadseg_v1.csv"),
                     str(cvc._bootstrap.REPO / "splits" / "abutment_v1.json"))
    assert result["n_mixed_dev_holdout_components"] == 76
    assert result["n_mixed_dev_holdout_tiles"] == 1349
    assert result["n_holdout_only_tiles"] == 86
