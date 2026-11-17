import json

import numpy as np
from PIL import Image

from scripts import h0_recall_by_origin as hro  # noqa: E402  (tests/conftest.py puts REPO on sys.path)


def _label(road):
    lab = np.ones((8, 8), np.uint8)  # 1 = valid background
    if road:
        lab[2:4, 2:4] = 3            # a small road patch
    return lab


def _mask(road_predicted):
    m = np.zeros((8, 8), np.uint8)
    if road_predicted:
        m[2:4, 2:4] = 255
    return m


def test_origin_lookup_keys_by_domain_and_stem(tmp_path):
    csv_path = tmp_path / "roadseg_v1.csv"
    csv_path.write_text(
        "split,domain,name,image,mask,image_sha256,mask_sha256\n"
        "dev,rural,2522.png,img,msk,sha,sha\n"
        "train,urban,7.png,img,msk,sha,sha\n"
    )
    out = hro.origin_lookup(csv_path)
    assert out == {"rural/2522": "dev", "urban/7": "train"}


def test_tile_stats_empty_road_iou(tmp_path):
    lab_path, mask_path = tmp_path / "lab.png", tmp_path / "mask.png"
    Image.fromarray(_label(road=True)).save(lab_path)
    Image.fromarray(_mask(road_predicted=False)).save(mask_path)
    stats = hro.tile_stats(lab_path, mask_path)
    assert stats == {"gt_road_px": 4, "pred_road_px": 0, "empty": True, "road_iou": 0.0}


def test_tile_stats_perfect_overlap(tmp_path):
    lab_path, mask_path = tmp_path / "lab.png", tmp_path / "mask.png"
    Image.fromarray(_label(road=True)).save(lab_path)
    Image.fromarray(_mask(road_predicted=True)).save(mask_path)
    stats = hro.tile_stats(lab_path, mask_path)
    assert stats == {"gt_road_px": 4, "pred_road_px": 4, "empty": False, "road_iou": 1.0}


def test_tile_stats_no_gt_road_no_division_by_zero(tmp_path):
    lab_path, mask_path = tmp_path / "lab.png", tmp_path / "mask.png"
    Image.fromarray(_label(road=False)).save(lab_path)
    Image.fromarray(_mask(road_predicted=False)).save(mask_path)
    stats = hro.tile_stats(lab_path, mask_path)
    assert stats == {"gt_road_px": 0, "pred_road_px": 0, "empty": True, "road_iou": None}


def test_run_and_summarize_end_to_end(tmp_path, monkeypatch):
    """2 folds, rural road-bearing tiles only: fold 0 has one dev-origin empty tile and one train-origin
    non-empty tile; fold 1 has one holdout-origin empty tile. summarize() should report the right shares."""
    csv_path = tmp_path / "roadseg_v1.csv"
    csv_path.write_text(
        "split,domain,name,image,mask,image_sha256,mask_sha256\n"
        "dev,rural,1.png,img,msk,sha,sha\n"
        "train,rural,2.png,img,msk,sha,sha\n"
        "holdout,rural,3.png,img,msk,sha,sha\n"
    )
    specs = {0: [("rural/1", False), ("rural/2", True)], 1: [("rural/3", False)]}
    for k, tiles in specs.items():
        manifest_rows = []
        for tid, predicted in tiles:
            lab_path = tmp_path / f"lab_{tid.replace('/', '_')}.png"
            Image.fromarray(_label(road=True)).save(lab_path)
            mask_path = tmp_path / f"fold{k}" / "eval_cv" / "pred_k0" / "masks" / f"{tid}.png"
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(_mask(road_predicted=predicted)).save(mask_path)
            manifest_rows.append({"id": tid, "domain": "rural", "condition": "ordinary",
                                  "image": str(lab_path), "label": str(lab_path)})
        (tmp_path / f"manifest_fold{k}.json").write_text(json.dumps(manifest_rows))

    monkeypatch.setattr(hro, "git_state", lambda: {"head": "deadbeef", "dirty": False})
    rows = hro.run(cv_dir_template=str(tmp_path / "fold{k}"),
                   manifest_template=str(tmp_path / "manifest_fold{k}.json"),
                   roadseg_csv=csv_path, out_path=tmp_path / "out.json", folds=range(2))
    assert len(rows) == 3
    overall, per_fold = hro.summarize(rows)
    assert overall == {"dev": {"n": 1, "n_empty": 1, "share_empty": 1.0},
                       "holdout": {"n": 1, "n_empty": 1, "share_empty": 1.0},
                       "train": {"n": 1, "n_empty": 0, "share_empty": 0.0}}
    assert per_fold[0] == {"dev": {"n": 1, "n_empty": 1}, "train": {"n": 1, "n_empty": 0}}
    assert per_fold[1] == {"holdout": {"n": 1, "n_empty": 1}}
    written = json.loads((tmp_path / "out.json").read_text())
    assert len(written["rows"]) == 3 and written["git"] == {"head": "deadbeef", "dirty": False}
