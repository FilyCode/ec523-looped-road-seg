#!/usr/bin/env python3
"""E4 / F3 gate test: can the refiner move on an empty-first-guess tile if it is seeded? (GPU, eval-only)

Pre-registered in `experiments/E4_f3_gate_test_rocio.md` (D009; committed before this script existed).
KL-018's last open question: the refiner adds almost no road on the 198 empty-first-guess tiles, but
"cannot move" is a premise, not a measurement. Two accounts survive -- a learned tile-level gate, or
features with no road evidence for any refiner to amplify.

Three arms at K=4, nothing trained, only the `y` fed to step 1 substituted (via step_diagnostics.step_masks):

  A seeded-missed   empty first guess        real (empty) y0, plus one seed disc on a GT road pixel
  B found-baseline  non-empty first guess    real y0, untouched -- the harness sanity arm
  C blanked-found   non-empty first guess    y0 replaced by its own background level, plus the same seed

C is the decisive control: it makes a tile the refiner demonstrably handles look as empty as a missed one.
If emptiness itself is the brake, C fails too.

Primary measure: skeleton recall of GT road OUTSIDE the seed disc -- the seed merely persisting must not
count as recovery. Seed magnitude is the tile's own mean |y0| ("y0scale", the convention
step_diagnostics.gt_injection already uses); the disc centre is drawn seeded from the GT road skeleton.

Usage: f3_gate.py --run $TEAM/runs/<run> --manifest splits/manifests/dev.json --out OUT.json
       [--radius 16 --k 4 --n-found 198 --limit N]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.morphology import skeletonize

try:
    from scripts import _bootstrap
    from scripts import step_diagnostics as sd
except ImportError:
    import _bootstrap
    import step_diagnostics as sd
from common import load_manifest, write_json  # staff
from metrics import Counts, summarize  # staff

from roadseg.runlog import git_state  # noqa: E402

_ = _bootstrap
ROAD, IGNORE = 3, 0
SEED = 523_004          # picks the disc centres and the found-tile sample only
FIELDS = sd.FIELDS


def disc(shape, cy, cx, radius):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= radius * radius


def pick_centre(gt_skel, rng):
    """A GT-road skeleton pixel to seed on; the skeleton, not the area, so the seed sits on a centreline."""
    ys, xs = np.nonzero(gt_skel)
    i = int(rng.integers(len(ys)))
    return int(ys[i]), int(xs[i])


def outside_recall(pred, gt_skel, outside):
    """Share of GT skeleton pixels outside the seed disc that the prediction covers."""
    denom = int((gt_skel & outside).sum())
    if denom == 0:
        return None, 0
    return float((pred & gt_skel & outside).sum()) / denom, denom


def arm_tiles(eval_dir, rows):
    """(missed, found): road-bearing dev tiles split by whether the stored K=0 mask is empty (KL-018)."""
    missed, found = [], []
    for row in rows:
        with Image.open(row["label"]) as im:
            lab = np.asarray(im)
        if not ((lab == ROAD) & (lab != IGNORE)).any():
            continue                               # no GT road: not a miss either way (KL-098)
        with Image.open(Path(eval_dir) / "pred_k0" / "masks" / f"{row['id']}.png") as im:
            empty = not (np.asarray(im) > 0).any()
        (missed if empty else found).append(row)
    return missed, found


def run_tile(model, base, row, device, arm, radius, k, rng):
    with Image.open(row["image"]) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    with Image.open(row["label"]) as im:
        lab = np.asarray(im)
    gt = (lab == ROAD) & (lab != IGNORE)
    gt_skel = skeletonize(gt, method="zhang")
    if not gt_skel.any():
        return None
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].to(device)
    with torch.inference_mode():
        f, y0 = base(x)

    inject, seeded = None, np.zeros_like(gt)
    if arm != "B":
        cy, cx = pick_centre(gt_skel, rng)
        seeded = disc(gt.shape, cy, cx, radius)
        scale = float(y0.abs().mean())             # the tile's own logit scale ("y0scale")
        d = torch.from_numpy(seeded).to(y0.device)[None, None]
        base_y = y0 if arm == "A" else torch.full_like(y0, float(y0.median()))
        inject = {1: torch.where(d, torch.full_like(y0, scale), base_y)}

    masks = sd.step_masks(model, f, y0 if arm != "C" else torch.full_like(y0, float(y0.median())),
                          (k,), inject=inject)
    pred = masks[k][0, 0].cpu().numpy()
    outside = ~seeded
    rec, denom = outside_recall(pred, gt_skel, outside)
    return {"tile": row["id"], "domain": row["domain"], "outside_recall": rec, "outside_skel": denom,
            "pred_px_outside": int((pred & outside).sum()), "gt_px": int(gt.sum()),
            "counts": sd._staff_counts(pred, lab)}


def run(run_dir, manifest, out_path, radius, k, n_found, limit, device):
    from roadseg import active_encoder
    t0 = time.time()
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    if limit:
        rows = rows[:limit]
    eval_dir = Path(run_dir) / "eval_dev"
    missed, found = arm_tiles(eval_dir, rows)
    rng = np.random.default_rng(SEED)
    if n_found and len(found) > n_found:
        found = [found[i] for i in sorted(rng.choice(len(found), size=n_found, replace=False))]

    base = active_encoder.load_baseline(active_encoder.BASELINE_FILE, device)
    model = sd._load_refiner(run_dir, base.feature_channels, device)

    arms = {"A": ("seeded-missed", missed), "B": ("found-baseline", found), "C": ("blanked-found", found)}
    out = {}
    for name, (label, tiles) in arms.items():
        rng_arm = np.random.default_rng(SEED + ord(name))   # same centres for B/C is irrelevant: B has none
        per, total = [], np.zeros(len(FIELDS), dtype=np.int64)
        for row in tiles:
            r = run_tile(model, base, row, device, name, radius, k, rng_arm)
            if r is None:
                continue
            total += r.pop("counts")
            per.append(r)
        rec = [p["outside_recall"] for p in per if p["outside_recall"] is not None]
        out[name] = {"label": label, "n_tiles": len(per),
                     "outside_recall_mean": float(np.mean(rec)) if rec else None,
                     "outside_recall_median": float(np.median(rec)) if rec else None,
                     "pooled_outside_recall": (
                         float(sum(p["outside_recall"] * p["outside_skel"] for p in per
                                   if p["outside_recall"] is not None)
                               / sum(p["outside_skel"] for p in per)) if rec else None),
                     "A": summarize(Counts(**dict(zip(FIELDS, total.tolist(), strict=True))))["quality"],
                     "pred_px_outside_median": float(np.median([p["pred_px_outside"] for p in per])),
                     "tiles": per}
    res = {**git_state(), "run_dir": str(run_dir), "manifest": str(manifest), "k": k, "radius": radius,
           "seed": SEED, "device": device, "n_missed": len(missed), "n_found": len(found),
           "arms": out, "seconds": round(time.time() - t0, 1),
           "prereg": "experiments/E4_f3_gate_test_rocio.md",
           "limitation": ("one checkpoint, one K, one seed-disc size and magnitude; the seed is an "
                          "out-of-distribution intervention the model never saw in training. Tile counts "
                          "are not bootstrapped (KL-004 applies if a contrast lands near its boundary).")}
    write_json(out_path, res)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True,
                   help="a training run dir with eval_dev/ and EMA weights")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--radius", type=int, default=16, help="seed disc radius in px (16 = one token)")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--n-found", type=int, default=198, help="found tiles sampled, to match the missed count")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    res = run(a.run, a.manifest, a.out, a.radius, a.k, a.n_found, a.limit, a.device)
    print(f"missed {res['n_missed']}  found {res['n_found']}  radius {res['radius']}  K={res['k']}")
    def fmt(x):
        return f"{x:.4f}" if x is not None else "  n/a "

    for n in ("A", "B", "C"):
        v = res["arms"][n]
        print(f"  {n} {v['label']:16} n={v['n_tiles']:4d}  "
              f"outside recall pooled {fmt(v['pooled_outside_recall'])}"
              f"  mean {fmt(v['outside_recall_mean'])}  A {v['A']:.4f}"
              f"  pred px outside (median) {v['pred_px_outside_median']:.0f}")
    a_, c_ = res["arms"]["A"]["pooled_outside_recall"], res["arms"]["C"]["pooled_outside_recall"]
    if a_ is not None and c_ is not None:
        print(f"  primary contrast C - A = {c_ - a_:+.4f}")
    return res


if __name__ == "__main__":
    main()
