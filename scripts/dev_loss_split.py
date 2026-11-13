"""Per-tile split of the K=4 dev loss into BCE / Lovasz / soft clDice, for several checkpoints of one run.

KL-129 / anomaly finding F4: the dev validation loss of the 60-epoch run rises ~2.5x after epoch 9 while
CV-fold loss does not. Is the rise carried by few tiles (a dev-specific shift) or spread evenly while the
logits grow (a loss-calibration effect)? Per tile and checkpoint this writes the three terms of
roadseg.losses.step_loss (weighted by config loss_weights; each term is that module's own function, on one
tile at a time, masked by valid pixels as in training), their sum, and mean |logit| on false-positive,
false-negative and correct valid pixels (road = logit >= 0, the staff threshold 0.5). Summary: per
checkpoint means; between the first checkpoint and each later one, the share of the total loss increase
carried by the 10% of tiles with the largest increase, overall and per domain, per term.

--y0 baseline: first guess from the baseline head, as roadseg/devval.py does for dev validation. --y0 fold:
first guess from the id64 fold heads of the config, as roadseg/train.py oof_y0 does in 2-fold training
(every dev tile is in neither fold; the pick follows data.fold_of).

Sanity (printed and stored per checkpoint): devval's val_loss is step_loss on batches of 4 consecutive dev
tiles, NOT a mean of per-tile losses (BCE pools pixels and clDice pools the batch). So the script also
computes that batch-of-4 mean, "devval_batch_loss", which must match epoch_log.json val_loss of the
checkpoint's epoch when the checkpoint is that epoch's EMA (refiner_ema.safetensors of a finished run: the
last epoch; refiner_ema_best.safetensors: its metadata "epoch") and y0 is baseline. The per-tile mean
differs from it by construction. Small float differences are expected (cuDNN, batch composition is the
same).

Usage: dev_loss_split.py --train-run RUN_DIR
       --checkpoints refiner_ema_best.safetensors,refiner_ema.safetensors
       --manifest splits/manifests/dev.json --y0 baseline|fold --out OUT.json [--batch-size 4]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root and cli/ on sys.path)
import torch
from common import load_manifest, write_json  # staff

from roadseg import runlog
from roadseg.losses import lovasz_hinge, masked_bce, soft_cldice, step_loss, targets

STEPS = 4
DOMAINS = ("urban", "rural")
TERMS = ("bce", "lovasz", "cldice", "total")
TOP_FRAC = 0.1


def loss_terms(logits, gt, valid, iters, w):
    """Weighted step_loss terms of the batch given, and `total` = step_loss on the same inputs (floats).
    Called with one tile ([1,1,H,W]) the three terms add up to the tile's own loss."""
    return {"bce": float(w[0] * masked_bce(logits, gt, valid)),
            "lovasz": float(w[1] * lovasz_hinge(logits, gt, valid)),
            "cldice": float(w[2] * soft_cldice(logits, gt, valid, iters)),
            "total": float(step_loss(logits, gt, valid, iters, w))}


def logit_buckets(logits, gt, valid):
    """Sum of |logit| and pixel count over valid pixels that are false positive (logit >= 0, not road), false
    negative (logit < 0, road) and correct. {"fp": [sum, n], "fn": [sum, n], "ok": [sum, n]}."""
    lg, road, v = logits.float(), gt > 0.5, valid
    pred = lg >= 0
    out = {}
    for name, sel in (("fp", pred & ~road), ("fn", ~pred & road), ("ok", pred == road)):
        m = sel & v
        out[name] = [float(lg.abs()[m].sum()), int(m.sum())]
    return out


def mean_abs_logit(sum_n):
    """Mean |logit| of a [sum, n] bucket, None when the bucket holds no pixel."""
    return sum_n[0] / sum_n[1] if sum_n[1] else None


def top_share(deltas, frac=TOP_FRAC):
    """{"n", "n_top", "total_increase", "top_increase", "share"}: share of the summed per-tile increase
    carried by the ceil(frac n) tiles with the largest increase. share is None when the summed increase is
    <= 0 (the loss did not rise, so a share of it is undefined). Sums include tiles whose loss fell."""
    d = sorted(deltas, reverse=True)
    k = max(1, math.ceil(frac * len(d))) if d else 0
    total, top = sum(d), sum(d[:k])
    return {"n": len(d), "n_top": k, "total_increase": total, "top_increase": top,
            "share": top / total if total > 0 else None}


def compare(tiles, first, other):
    """Per term, top_share of (other - first) over all tiles and per domain.
    tiles: [{"id", "domain", "ck": {name: {"terms": {...}}}}]."""
    out = {}
    for term in TERMS:
        out[term] = {"overall": top_share([t["ck"][other]["terms"][term] - t["ck"][first]["terms"][term]
                                           for t in tiles])}
        for dom in DOMAINS:
            out[term][dom] = top_share([t["ck"][other]["terms"][term] - t["ck"][first]["terms"][term]
                                        for t in tiles if t["domain"] == dom])
    return out


def checkpoint_summary(tiles, name):
    """Mean per-tile terms and pooled mean |logit| per bucket for one checkpoint."""
    out = {"mean_terms": {k: sum(t["ck"][name]["terms"][k] for t in tiles) / len(tiles) for k in TERMS}}
    for b in ("fp", "fn", "ok"):
        tot = [sum(t["ck"][name]["buckets"][b][i] for t in tiles) for i in (0, 1)]
        out[f"mean_abs_logit_{b}"] = mean_abs_logit(tot)
        out[f"n_px_{b}"] = tot[1]
    return out


@torch.no_grad()
def score_checkpoint(model, batches, cfg, y0_fn, device):
    """Per tile terms/buckets and the batch-level step_loss mean (devval's val_loss) for the loaded model.
    batches: iterable of (tile ids, f, lab, rgb, fold); y0_fn(f, fold, hw) -> y0 logits."""
    from submission.v2 import with_rgb
    per_tile, batch_sum, n = {}, 0.0, 0
    for ids, f, lab, rgb, fold in batches:
        y0 = y0_fn(f, fold, lab.shape[-2:])
        if rgb is not None:
            f = with_rgb(f, rgb.to(device).float())
        gt, valid = targets(lab)
        state, y = model.initialize(f, y0), y0
        for _ in range(STEPS):
            state, y = model.step(f, state, y0 if cfg.get("feedback") == "initial" else y)
        iters, w = cfg["cldice_iters"], cfg["loss_weights"]
        batch_sum += float(step_loss(y, gt, valid, iters, w)) * len(lab)
        n += len(lab)
        for i, tid in enumerate(ids):
            s = slice(i, i + 1)
            per_tile[tid] = {"terms": loss_terms(y[s], gt[s], valid[s], iters, w),
                             "buckets": logit_buckets(y[s], gt[s], valid[s])}
    return per_tile, batch_sum / n


def _epoch_of(run_dir, ckpt):
    """(epoch, how): metadata "epoch" of the file if present, else the last epoch_log entry (a finished run's
    refiner_ema.safetensors is the last epoch's EMA)."""
    from safetensors import safe_open
    with safe_open(str(Path(run_dir) / ckpt), "pt") as f:
        meta = (f.metadata() or {}).get("epoch")
    if meta is not None:
        return int(meta), "file metadata"
    log = json.loads((Path(run_dir) / "epoch_log.json").read_text())
    return int(log[-1]["epoch"]), "last epoch_log entry (file has no epoch metadata)"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-run", type=Path, required=True)
    p.add_argument("--checkpoints", required=True, help="comma list of files in the run dir; first = base")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--y0", choices=("baseline", "fold"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4, help="devval's batch size (groups the batch loss)")
    p.add_argument("--device", default="cuda", help="cuda for the real run; cpu only for a --limit smoke "
                   "with --y0 baseline (the fold heads load onto cuda)")
    p.add_argument("--limit", type=int, default=None, help="first N dev tiles (smoke; the sanity vs "
                   "epoch_log is then meaningless)")
    a = p.parse_args(argv)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("dev_loss_split.py needs a GPU (K=4 unroll of 1112 tiles); run it under qsub")
    if a.device != "cuda" and a.y0 == "fold":
        raise ValueError("--y0 fold loads the fold heads onto cuda: use --device cuda")
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # train_refiner does `import _bootstrap`
    import train_refiner

    from roadseg import active_encoder as ae
    from roadseg import data, train, unrolled
    from roadseg.encoders.dinov2 import h0_logits

    cfg = json.loads((a.train_run / "run.json").read_text())["config"]
    scheme = cfg.get("fold_scheme", "id64")
    if scheme in data.CV_FOLDS:
        raise ValueError(f"config fold_scheme {scheme!r} is a CV scheme; this probe is for two-fold dev runs")
    ckpts = a.checkpoints.split(",")
    dev_ids = [r["id"] for r in load_manifest(a.manifest)]
    all_tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    tiles = [t for t in all_tiles if data.tile_id(t) in set(dev_ids)]
    if len(tiles) != len(dev_ids):
        raise ValueError(f"manifest holds {len(dev_ids)} ids but {len(tiles)} are in splits/roadseg_v1.csv")
    key = ae.cache_key()
    val = train_refiner.dev_validator({**cfg, "val_every": 1}, unrolled.builder(cfg, ae.CHANNELS),
                                      all_tiles, key, a.device)
    val.tiles = tiles[:a.limit] if a.limit else tiles
    tiles = val.tiles
    if a.y0 == "baseline":
        def y0_fn(f, fold, hw):
            return h0_logits(val.head, f, hw)
    else:
        heads = train_refiner.load_fold_heads(cfg)

        def y0_fn(f, fold, hw):
            return train.oof_y0(heads, f, fold, hw)

    def batches():
        for i in range(0, len(tiles), a.batch_size):
            chunk = tiles[i:i + a.batch_size]
            f, lab, rgb = val._batch(chunk)
            fold = torch.tensor([data.fold_of(t, scheme) for t in chunk])
            yield [data.tile_id(t) for t in chunk], f, lab, rgb, fold

    from safetensors.torch import load_file
    t0, per, summary = time.time(), {}, {}
    log = {e["epoch"]: e for e in json.loads((a.train_run / "epoch_log.json").read_text())}
    for name in ckpts:
        val.model.load_state_dict(load_file(str(a.train_run / name)))
        per[name], batch_loss = score_checkpoint(val.model, batches(), cfg, y0_fn, a.device)
        epoch, how = _epoch_of(a.train_run, name)
        by = [{"id": data.tile_id(t), "domain": t.domain, "ck": {name: per[name][data.tile_id(t)]}}
              for t in tiles]
        summary[name] = {**checkpoint_summary(by, name), "epoch": epoch, "epoch_source": how,
                         "devval_batch_loss": batch_loss, "epoch_log_val_loss": log[epoch]["val_loss"]}
        s = summary[name]
        print(f"{name} epoch {epoch} ({how}) y0={a.y0}: devval-style batch loss {batch_loss:.4f} vs "
              f"epoch_log val_loss {s['epoch_log_val_loss']:.4f}; per-tile mean "
              f"{s['mean_terms']['total']:.4f}; "
              f"mean|logit| fp {s['mean_abs_logit_fp']} fn {s['mean_abs_logit_fn']} "
              f"ok {s['mean_abs_logit_ok']}", flush=True)
    rows = [{"id": data.tile_id(t), "domain": t.domain, "ck": {n: per[n][data.tile_id(t)] for n in ckpts}}
            for t in tiles]
    cmp = {f"{ckpts[0]} -> {c}": compare(rows, ckpts[0], c) for c in ckpts[1:]}
    write_json(a.out, {**runlog.git_state(), "train_run": str(a.train_run), "manifest": str(a.manifest),
                       "y0": a.y0, "checkpoints": ckpts, "n_tiles": len(rows),
                       "loss_weights": cfg["loss_weights"], "baseline_matches_devval": a.y0 == "baseline",
                       "seconds": round(time.time() - t0, 1),
                       "summary": summary, "comparison": cmp, "tiles": rows})
    for k, c in cmp.items():
        for term in TERMS:
            o = c[term]["overall"]
            print(f"{k} {term}: total increase {o['total_increase']:.1f}, top {TOP_FRAC:.0%} tiles carry "
                  f"{o['share']}")


if __name__ == "__main__":
    main()
