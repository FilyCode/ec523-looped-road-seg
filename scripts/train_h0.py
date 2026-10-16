#!/usr/bin/env python3
"""Fit H0 (full Train), two fold heads for out-of-fold y0, and H0' (refiner loss mix); score on dev."""
import copy
import json

import _bootstrap  # noqa: F401
import torch
from safetensors.torch import save_file

from roadseg import active_encoder as ae
from roadseg import cache, data, paths, runlog, train_h0


def load(tiles, key):
    # Preallocate and fill: torch.stack(list) would hold two copies (~32 GB for Train).
    feats = torch.empty(len(tiles), ae.CHANNELS, ae.GRID, ae.GRID, dtype=torch.float16)
    labels = torch.empty(len(tiles), 1024, 1024, dtype=torch.uint8)
    for i, t in enumerate(tiles):
        feats[i] = cache.read(cache.path_for(paths.TEAM / "features", key, t), key, t.image_sha256)
        labels[i] = torch.from_numpy(data.load_tile(t)[1])
    return feats, labels, [t.domain for t in tiles]


def save_head(tag, h):
    tensors = {f"head.{n}": v.contiguous().cpu() for n, v in h.state_dict().items()}
    save_file(tensors, str(ae.h0_file(tag)))


def overall_a(s):
    return round(s["overall"]["quality"], 4)


def main():
    key = ae.cache_key()
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    iters = json.loads((_bootstrap.REPO / "configs" / "refiner_v1.json").read_text())["cldice_iters"]
    run_dir = paths.TEAM / "runs" / f"h0_v1_{ae.NAME}"
    rec = runlog.start(run_dir, {"seeds": {"full": 1, "fold0": 2, "fold1": 3, "mix": 4},
                                 "epochs": 40, "bs": 8,
                                 "lr": 1e-3, "cldice_iters": iters, "encoder_key": key.__dict__})
    train = [t for t in tiles if t.split == "train"]
    ftr, ltr, _ = load(train, key)
    folds = torch.tensor([data.fold_of(t) for t in train])
    print("FOLD_SIZES", [int((folds == k).sum()) for k in (0, 1)])   # fold balance is unverified on real ids
    # Save each head as soon as it is fitted: a later failure must not discard trained heads.
    head = train_h0.fit(ftr, ltr, seed=1, tag="full")
    ae.save_baseline(copy.deepcopy(head))          # save_baseline moves its argument to CPU in place
    fold_heads = []
    for k in (0, 1):
        fold_heads.append(train_h0.fit(ftr[folds == k], ltr[folds == k], seed=2 + k, tag=f"fold{k}"))
        save_head(f"fold{k}", fold_heads[k])
    head_mix = train_h0.fit(ftr, ltr, seed=4, loss="mix", iters=iters, tag="mix")
    save_head("mix", head_mix)
    # out-of-fold calibration on Train: tiles of fold k scored by the head trained on the other fold
    cal_oof = {k: train_h0.calibration(fold_heads[1 - k], ftr[folds == k], ltr[folds == k]) for k in (0, 1)}
    del ftr, ltr
    fdev, ldev, ddev = load([t for t in tiles if t.split == "dev"], key)
    s_dev, s_mix = train_h0.score(head, fdev, ldev, ddev), train_h0.score(head_mix, fdev, ldev, ddev)
    cal_dev = train_h0.calibration(head, fdev, ldev)
    ae.BASELINE_FILE.stat()                        # saved after the first fit; fail loudly if absent
    runlog.finish(run_dir, rec, {"dev_h0": s_dev, "dev_h0_mix": s_mix,
                                 "calibration": {"train_oof": cal_oof, "dev": cal_dev},
                                 "note": "OOF removes stacking overfit; it does not remove district shift",
                                 "fold_sizes": [int((folds == k).sum()) for k in (0, 1)],
                                 "baseline_file": str(ae.BASELINE_FILE),
                                 "baseline_sha256": data.sha256(ae.BASELINE_FILE)})
    print(f"H0_DONE dev_A={overall_a(s_dev)} dev_A_mix={overall_a(s_mix)} "
          f"ece_oof={[round(c['ece'], 4) for c in cal_oof.values()]} ece_dev={round(cal_dev['ece'], 4)}")


if __name__ == "__main__":
    main()
