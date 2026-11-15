#!/usr/bin/env python3
"""W2 follow-up (D038): the two clDice-mix out-of-fold H0 heads a "w3_gridd4 trained on a better y0"
refiner run needs. D036 found clDice-mix is the only H0 variant that clears its bar; this trains it as
an id64 two-fold split (same split/seeds as today's production fold0/fold1) so it can feed oof_y0 the
same way, but saved under a new tag (`mix_fold{k}`) -- it never overwrites `fold0`/`fold1`, the files
every other running job's oof_y0 depends on.

Usage: train_h0_mixfold.py [--run-dir $TEAM/runs/h0_mixfold_<active-encoder-name>] [--device cuda]
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap

from roadseg import active_encoder as ae
from roadseg import cache, data, paths, runlog, train_h0

TAG_PREFIX = "mix_fold"


def load(tiles, key):
    """Same as scripts/train_h0.py:load / scripts/train_h0_w2.py:load -- duplicated, not imported: that
    module's bare `import _bootstrap` only resolves when it is run as a script, not under pytest."""
    feats = torch.empty(len(tiles), ae.CHANNELS, ae.GRID, ae.GRID, dtype=torch.float16)
    labels = torch.empty(len(tiles), 1024, 1024, dtype=torch.uint8)
    for i, t in enumerate(tiles):
        feats[i] = cache.read(cache.path_for(paths.TEAM / "features", key, t), key, t.image_sha256)
        labels[i] = torch.from_numpy(data.load_tile(t)[1])
    return feats, labels, [t.domain for t in tiles]


def save_head(tag, h, metadata):
    tensors = {f"head.{n}": v.contiguous().cpu() for n, v in h.state_dict().items()}
    save_file(tensors, str(ae.h0_file(tag)), metadata=metadata)


def overall_a(s):
    return round(s["overall"]["quality"], 4)


def run(device, run_dir):
    key = ae.cache_key()
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    train = [t for t in tiles if t.split == "train"]
    iters = json.loads((_bootstrap.REPO / "configs" / "refiner_v1.json").read_text())["cldice_iters"]
    rec = runlog.start(run_dir, {"seeds": {"mix_fold0": 2, "mix_fold1": 3}, "epochs": 40, "bs": 8,
                                 "lr": 1e-3, "loss": "mix", "cldice_iters": iters, "fold_scheme": "id64",
                                 "encoder_key": key.__dict__})
    ftr, ltr, dtr = load(train, key)
    folds = torch.tensor([data.fold_of(t) for t in train])  # id64, same split as production fold0/fold1
    tags = [f"{TAG_PREFIX}{k}" for k in (0, 1)]
    heads = []
    for k in (0, 1):
        heads.append(train_h0.fit(ftr[folds == k], ltr[folds == k], seed=2 + k, loss="mix", iters=iters,
                                  device=device, tag=tags[k]))
        save_head(tags[k], heads[k], {"fold_scheme": "id64"})
    doms = {k: [d for d, f in zip(dtr, folds.tolist(), strict=True) if f == k] for k in (0, 1)}
    # out of fold: the tiles of fold k scored by the head trained on the other fold (same as fold_heads_only)
    oof = {k: train_h0.score(heads[1 - k], ftr[folds == k], ltr[folds == k], doms[k]) for k in (0, 1)}
    runlog.finish(run_dir, rec, {"train_oof": oof, "head_files": {t: str(ae.h0_file(t)) for t in tags}})
    files = [str(ae.h0_file(t)) for t in tags]
    print(f"H0_MIXFOLD_DONE oof_A={[overall_a(oof[k]) for k in (0, 1)]} files={files}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=paths.TEAM / "runs" / f"h0_mixfold_{ae.NAME}")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    run(a.device, a.run_dir)


if __name__ == "__main__":
    main()
