#!/usr/bin/env python3
"""Fit H0 (full Train), two fold heads for out-of-fold y0, and H0' (refiner loss mix); score on dev.
--fold-scheme region_v1: only the two fold heads, on the region folds (data.FOLD_SCHEMES), saved as a separate
head set (data.FOLD_HEADS) and scored out of fold on Train.
--fold-scheme cv5_v1: the 15 CV heads (data.cv_head_sets: one without each fold, one without each fold pair)
on all labelled tiles, seeds CV_SEED0 + index (20..34), each scored on each fold it excluded."""
import argparse
import copy
import json
from collections import Counter

import _bootstrap  # noqa: F401
import torch
from safetensors.torch import save_file

from roadseg import cache, data, paths, runlog, train_h0
from roadseg.encoder_select import active_encoder as ae


def load(tiles, key):
    # Preallocate and fill: torch.stack(list) would hold two copies (~32 GB for Train).
    feats = torch.empty(len(tiles), ae.CHANNELS, ae.GRID, ae.GRID, dtype=torch.float16)
    labels = torch.empty(len(tiles), 1024, 1024, dtype=torch.uint8)
    for i, t in enumerate(tiles):
        feats[i] = cache.read(cache.path_for(paths.TEAM / "features", key, t), key, t.image_sha256)
        labels[i] = torch.from_numpy(data.load_tile(t)[1])
    return feats, labels, [t.domain for t in tiles]


def save_head(tag, h, metadata=None):
    tensors = {f"head.{n}": v.contiguous().cpu() for n, v in h.state_dict().items()}
    save_file(tensors, str(ae.h0_file(tag)), metadata=metadata)


def overall_a(s):
    return round(s["overall"]["quality"], 4)


def fold_heads_only(scheme, key, train, run_dir):
    """Region-scheme fold heads (same seeds 2/3 and recipe as the id64 ones), Train OOF score per fold."""
    rec = runlog.start(run_dir, {"seeds": {"fold0": 2, "fold1": 3}, "epochs": 40, "bs": 8, "lr": 1e-3,
                                 "fold_scheme": scheme, "encoder_key": key.__dict__})
    ftr, ltr, dtr = load(train, key)
    folds = torch.tensor([data.fold_of(t, scheme) for t in train])
    print("FOLD_SIZES", [int((folds == k).sum()) for k in (0, 1)])
    heads, tags = [], [f"{data.FOLD_HEADS[scheme]}{k}" for k in (0, 1)]
    for k in (0, 1):
        heads.append(train_h0.fit(ftr[folds == k], ltr[folds == k], seed=2 + k, tag=tags[k]))
        save_head(tags[k], heads[k], {"fold_scheme": scheme})
    doms = {k: [d for d, f in zip(dtr, folds.tolist(), strict=True) if f == k] for k in (0, 1)}
    sizes = {k: dict(sorted(Counter(doms[k]).items())) for k in (0, 1)}
    # out of fold: the tiles of fold k scored by the head trained on the other fold
    oof = {k: train_h0.score(heads[1 - k], ftr[folds == k], ltr[folds == k], doms[k]) for k in (0, 1)}
    runlog.finish(run_dir, rec, {"train_oof": oof, "fold_sizes": sizes,
                                 "head_files": {t: str(ae.h0_file(t)) for t in tags},
                                 "fold_file_sha256": data.sha256(data.FOLD_FILES[scheme])})
    print(f"H0_FOLDS_DONE scheme={scheme} oof_A={[overall_a(oof[k]) for k in (0, 1)]} sizes={sizes}")


CV_SEED0 = 20  # CV head i of data.cv_head_sets gets seed CV_SEED0 + i (cv5_v1: 20..34; never 523)


def cv_heads(scheme, key, tiles, run_dir):
    """The H0 heads of a CV scheme, fold-head recipe (40 epochs, bs 8, lr 1e-3), all features in RAM once
    (each head indexes its rows). Each head is saved with fold_scheme, excluded_folds, seed and git state, and
    scored on each excluded fold alone (out of fold)."""
    sets = data.cv_head_sets(scheme)
    tags = [data.cv_head_tag(scheme, ex) for ex in sets]
    seeds = {tag: CV_SEED0 + i for i, tag in enumerate(tags)}
    for s in seeds.values():
        paths.assert_not_staff_seed(s)
    rec = runlog.start(run_dir, {"seeds": seeds, "epochs": 40, "bs": 8, "lr": 1e-3, "fold_scheme": scheme,
                                 "encoder_key": key.__dict__})
    fold_sha = data.sha256(data.FOLD_FILES[scheme])
    feats, labels, doms = load(tiles, key)
    folds = torch.tensor([data.fold_of(t, scheme) for t in tiles])
    pairs = list(zip(doms, folds.tolist(), strict=True))
    sizes = {str(k): dict(sorted(Counter(d for d, f in pairs if f == k).items()))
             for k in range(data.CV_FOLDS[scheme])}
    print("FOLD_SIZES", sizes, flush=True)
    meta = {"fold_scheme": scheme, **{k: str(v) for k, v in runlog.git_state().items()},
            "fold_file_sha256": fold_sha}
    out = {}
    for ex, tag in zip(sets, tags, strict=True):
        rows = torch.nonzero(~torch.isin(folds, torch.tensor(ex))).flatten()
        head = train_h0.fit(feats, labels, seed=seeds[tag], tag=tag, rows=rows)
        save_head(tag, head, {**meta, "excluded_folds": ",".join(map(str, ex)), "seed": str(seeds[tag])})
        oof = {str(k): train_h0.score(head, feats, labels, doms, rows=torch.nonzero(folds == k).flatten())
               for k in ex}
        out[tag] = {"excluded_folds": list(ex), "seed": seeds[tag], "n_train": len(rows),
                    "file": str(ae.h0_file(tag)), "oof": oof}
        print(f"H0_CV_HEAD tag={tag} n_train={len(rows)} oof_A={ {k: overall_a(v) for k, v in oof.items()} }",
              flush=True)
    runlog.finish(run_dir, rec, {"heads": out, "fold_sizes": sizes, "fold_file_sha256": fold_sha})
    print(f"H0_CV_DONE scheme={scheme} heads={len(out)}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold-scheme", default="id64", choices=data.FOLD_SCHEMES,
                   help="id64: every head (full, folds, mix); region_v1: the two fold heads only; "
                        "cv5_v1: the 15 CV heads on all labelled tiles")
    a = p.parse_args()
    key = ae.cache_key()
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    if a.fold_scheme in data.CV_FOLDS:
        cv_heads(a.fold_scheme, key, tiles, paths.TEAM / "runs" / f"h0_{a.fold_scheme}_{ae.NAME}")
        return
    train = [t for t in tiles if t.split == "train"]
    if a.fold_scheme != "id64":
        fold_heads_only(a.fold_scheme, key, train, paths.TEAM / "runs" / f"h0_{a.fold_scheme}_{ae.NAME}")
        return
    iters = json.loads((_bootstrap.REPO / "configs" / "refiner_v1.json").read_text())["cldice_iters"]
    run_dir = paths.TEAM / "runs" / f"h0_v1_{ae.NAME}"
    rec = runlog.start(run_dir, {"seeds": {"full": 1, "fold0": 2, "fold1": 3, "mix": 4},
                                 "epochs": 40, "bs": 8,
                                 "lr": 1e-3, "cldice_iters": iters, "encoder_key": key.__dict__})
    ftr, ltr, _ = load(train, key)
    folds = torch.tensor([data.fold_of(t) for t in train])
    print("FOLD_SIZES", [int((folds == k).sum()) for k in (0, 1)])   # fold balance is unverified on real ids
    # Save each head as soon as it is fitted: a later failure must not discard trained heads.
    head = train_h0.fit(ftr, ltr, seed=1, tag="full")
    ae.save_baseline(copy.deepcopy(head))          # save_baseline moves its argument to CPU in place
    fold_heads = []
    for k in (0, 1):
        fold_heads.append(train_h0.fit(ftr[folds == k], ltr[folds == k], seed=2 + k, tag=f"fold{k}"))
        save_head(f"fold{k}", fold_heads[k], {"fold_scheme": "id64"})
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
