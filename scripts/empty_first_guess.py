#!/usr/bin/env python3
"""KL-018: why is the K=0 mask empty on tiles that do have ground-truth road? (CPU-only)

Splits dev tiles into `missed` (K=0 mask has no road pixel, GT road present) and `found` (K=0 mask
non-empty, GT road present). Tiles with no GT road are dropped from both groups, so nothing here pools
correctly-empty tiles with missed ones (KL-098). The empty flag is label-free and comes from
`scripts/strata.py:empty_first_guess` (pred_k0/masks only), the same rule the strata table uses.

Instruments (shared with E1, D011): GT road = label 3, valid = label != 0; GT skeleton = Zhang skeleton of
GT road; w2 = 2*EDT(GT road) at each skeleton pixel; narrow = w2 <= --narrow-max (16). EDT treats the tile
edge as foreground, so a road along the edge reads about +2 px wider (KL-086); this applies to both groups.
Border distance is the Chebyshev-style min distance of a pixel to the nearest of the four tile edges.

Three questions, in order:
  1. marginal   - width and border-distance histograms per group, plus per-tile road-area percentiles.
  2. matched    - the same narrow share inside road-area bins, over all tiles and over rural only. The
                  marginal width gap is confounded: missed tiles also hold far less road, and small-area
                  tiles are narrow in both groups. A width effect must survive this to be real.
  3. inverted   - miss rate per (area bin x per-tile narrow quartile). If width matters on its own, the
                  miss rate rises along a row at fixed area.
With --probs, also reads pred_k0/probabilities/<id>.npy over the missed tiles: the p histogram on GT road
vs non-road, and the pooled road IoU that lowering the 0.5 threshold would recover. Probabilities are not
kept by default (KL-030); the section is skipped, not failed, when the directory is absent.
With --review-dir, writes a seeded sample of missed tiles as image|GT-overlay PNGs plus review.csv, for the
hand-scoring KL-018's fix trigger asks for (verdict: real-missed / occluded / bad-label / unsure).

Usage: empty_first_guess.py --eval-dir $TEAM/runs/refiner_v1_s11/eval_dev
       --manifest splits/manifests/dev.json --out OUT.json [--probs] [--review-dir DIR] [--workers 4]
"""
import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import load_manifest, write_json  # staff

from roadseg.runlog import git_state  # noqa: E402
from scripts.strata import empty_first_guess  # noqa: E402

_ = _bootstrap
ROAD, IGNORE = 3, 0                       # staff label encoding (handout section 5)
W_BINS = (0, 8, 16, 32, 64, np.inf)       # width of GT road at skeleton pixels, in pixels
D_BINS = (0, 16, 32, 64, 128, np.inf)     # distance to the nearest tile edge, in pixels
A_BINS = (0, 2_000, 8_000, 20_000, 50_000, 120_000, np.inf)   # GT road pixels per tile
P_BINS = (0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1.01)     # first-guess probability
THRESH = (0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02)
NARROW_MAX = 16                           # E1's narrow definition; w2 <= 16 is at most one 16 px token
N_REVIEW, REVIEW_SEED = 25, 523_025       # 523 is the staff stress seed; this only picks tiles to look at
LIMITATION = ("descriptive counts, no bootstrap: tile-level variability is not quantified. One eval dir "
              "(one training seed). Groups are defined by the K=0 mask, so group membership and road area "
              "are not independent; read the matched sections, not the marginal width gap.")


def _edges(bins):
    """Bin edges for the JSON: the open upper edge is null, since staff write_json forbids inf."""
    return [None if np.isinf(b) else float(b) for b in bins]


def _names(bins, unit="px"):
    out = [f"<={bins[1]:g}{unit}"]
    out += [f"{bins[i]:g}-{bins[i + 1]:g}" for i in range(1, len(bins) - 2)]
    return out + [f">{bins[-2]:g}"]


W_NAMES, D_NAMES, A_NAMES = _names(W_BINS), _names(D_BINS), _names(A_BINS)


def tile_stats(label_path):
    """Per-tile GT geometry, or None when the tile holds no GT road (dropped from both groups)."""
    with Image.open(label_path) as im:
        lab = np.asarray(im)
    road, valid = lab == ROAD, lab != IGNORE
    road &= valid
    if not road.any():
        return None
    h, w = road.shape
    sk = skeletonize(road, method="zhang")
    if not sk.any():                        # no centreline to measure; keeps median_w2 out of NaN
        return None
    w2 = np.where(sk, 2.0 * distance_transform_edt(road), 0.0)
    yy, xx = np.mgrid[0:h, 0:w]
    d_edge = np.minimum(np.minimum(yy, h - 1 - yy), np.minimum(xx, w - 1 - xx))
    return {"n_road": int(road.sum()), "n_skel": int(sk.sum()),
            "w_hist": np.histogram(w2[sk], bins=W_BINS)[0],
            "d_road_hist": np.histogram(d_edge[road], bins=D_BINS)[0],
            "d_skel_hist": np.histogram(d_edge[sk], bins=D_BINS)[0],
            "median_w2": float(np.median(w2[sk]))}


def narrow_share(w_hist):
    """Percent of skeleton pixels with w2 <= NARROW_MAX, over a single tile or a stack of tiles."""
    h = np.atleast_2d(w_hist)
    n_narrow = h[:, : int(np.searchsorted(W_BINS, NARROW_MAX))].sum()
    return float(100.0 * n_narrow / h.sum()) if h.sum() else None


def hist_block(hist, names):
    total = int(hist.sum())
    return {"total": total, "counts": dict(zip(names, hist.tolist(), strict=True)),
            "percent": {n: (round(100.0 * int(v) / total, 2) if total else None)
                        for n, v in zip(names, hist, strict=True)}}


def marginal(stats):
    """Width, border and area summary for one group of tiles."""
    w = np.stack([s["w_hist"] for s in stats])
    area = np.array([s["n_road"] for s in stats])
    return {"tiles": len(stats), "n_road_px": int(area.sum()),
            "n_skeleton_px": int(sum(s["n_skel"] for s in stats)),
            "narrow_share_pct": narrow_share(w),
            "median_of_per_tile_median_w2": float(np.median([s["median_w2"] for s in stats])),
            "width_at_skeleton": hist_block(w.sum(0), W_NAMES),
            "border_distance_road": hist_block(np.sum([s["d_road_hist"] for s in stats], 0), D_NAMES),
            "border_distance_skeleton": hist_block(np.sum([s["d_skel_hist"] for s in stats], 0), D_NAMES),
            "road_px_per_tile": {q: float(np.percentile(area, q)) for q in (10, 25, 50, 75, 90)}}


def matched(w_hist, area_bin, miss, sel=None):
    """Narrow share per road-area bin for both groups, and their difference."""
    sel = np.ones(len(miss), bool) if sel is None else sel
    rows = []
    for i, name in enumerate(A_NAMES):
        a, b = miss & sel & (area_bin == i), (~miss) & sel & (area_bin == i)
        sa, sb = narrow_share(w_hist[a]) if a.any() else None, narrow_share(w_hist[b]) if b.any() else None
        rows.append({"area_bin": name, "n_missed": int(a.sum()), "n_found": int(b.sum()),
                     "narrow_pct_missed": sa, "narrow_pct_found": sb,
                     "gap_pp": (round(sa - sb, 2) if sa is not None and sb is not None else None)})
    return rows


def inverted(area_bin, narrow_q, miss):
    """Miss rate per (area bin x per-tile narrow quartile): does width predict the miss at fixed area?"""
    rows = []
    for i, name in enumerate(A_NAMES):
        cells = []
        for q in range(4):
            sel = (area_bin == i) & (narrow_q == q)
            cells.append({"n": int(sel.sum()),
                          "miss_rate_pct": (round(100.0 * miss[sel].mean(), 1) if sel.any() else None)})
        here = area_bin == i
        rows.append({"area_bin": name, "n": int(here.sum()), "quartiles_wide_to_narrow": cells,
                     "miss_rate_pct": round(100.0 * miss[here].mean(), 1) if here.any() else None})
    return rows


def _probs(args):
    eval_dir, row = args
    with Image.open(row["label"]) as im:
        lab = np.asarray(im)
    gt, valid = (lab == ROAD) & (lab != IGNORE), lab != IGNORE
    p = np.load(Path(eval_dir) / "pred_k0" / "probabilities" / f"{row['id']}.npy").astype(np.float32)
    inter = np.array([int(((p >= t) & valid & gt).sum()) for t in THRESH], np.int64)
    union = np.array([int((((p >= t) & valid) | gt).sum()) for t in THRESH], np.int64)
    r, b = p[gt], p[(~gt) & valid]
    return (np.histogram(r, bins=P_BINS)[0], np.histogram(b, bins=P_BINS)[0],
            float(r.sum()), r.size, float(b.sum()), b.size, inter, union, float(r.max()))


def first_guess_probs(eval_dir, rows, workers):
    """What the first guess holds on the missed tiles: is the road there, just under threshold?"""
    if not (Path(eval_dir) / "pred_k0" / "probabilities").is_dir():
        return {"status": "skipped", "reason": "pred_k0/probabilities absent (not kept by default, KL-030)"}
    with Pool(workers) as pool:
        out = list(pool.imap(_probs, [(eval_dir, r) for r in rows], chunksize=4))
    hr = np.sum([o[0] for o in out], 0)
    hb = np.sum([o[1] for o in out], 0)
    s_r, n_r = sum(o[2] for o in out), sum(o[3] for o in out)
    s_b, n_b = sum(o[4] for o in out), sum(o[5] for o in out)
    inter, union = np.sum([o[6] for o in out], 0), np.sum([o[7] for o in out], 0)
    mx = np.array([o[8] for o in out])
    names = [f"[{P_BINS[i]:.2f},{P_BINS[i + 1]:.2f})" for i in range(len(P_BINS) - 1)]
    return {"status": "ok", "tiles": len(rows),
            "p_on_gt_road": hist_block(hr, names), "p_on_non_road": hist_block(hb, names),
            "mean_p_road": round(s_r / n_r, 6), "mean_p_non_road": round(s_b / n_b, 6),
            "separation": round(s_r / n_r - s_b / n_b, 6),
            "pooled_road_iou_at_threshold": {str(t): round(float(i) / float(u), 6) if u else None
                                             for t, i, u in zip(THRESH, inter, union, strict=True)},
            "tiles_whose_best_road_pixel_is_below": {str(t): int((mx < t).sum()) for t in (0.5, 0.3, 0.1)}}


def write_review(out_dir, rows, stats, n, seed):
    """Seeded sample of missed tiles as image|GT-overlay PNGs plus review.csv for hand-scoring."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pick = sorted(np.random.default_rng(seed).choice(len(rows), size=min(n, len(rows)), replace=False))
    picked = []
    with open(out_dir / "review.csv", "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["tile", "png", "road_px", "median_w2",
                      "verdict (real-missed / occluded / bad-label / unsure)", "note"])
        for i in pick:
            row = rows[i]
            with Image.open(row["image"]) as im:
                img = np.asarray(im.convert("RGB"))
            with Image.open(row["label"]) as im:
                lab = np.asarray(im)
            road = (lab == ROAD) & (lab != IGNORE)
            overlay = img.copy()
            overlay[road] = (255, 0, 0)
            blend = (0.5 * overlay + 0.5 * img).astype(np.uint8)
            png = f"{row['id'].replace('/', '_')}.png"
            Image.fromarray(np.concatenate([img, blend], axis=1)).save(out_dir / png)
            picked.append({"tile": row["id"], "png": png, "road_px": stats[i]["n_road"],
                           "median_w2": round(stats[i]["median_w2"], 1)})
            wtr.writerow([row["id"], png, stats[i]["n_road"], f"{stats[i]['median_w2']:.1f}", "", ""])
    return {"dir": str(out_dir), "n": len(picked), "seed": seed,
            "verdicts": ["real-missed", "occluded", "bad-label", "unsure"], "sample": picked}


def run(eval_dir, manifest, out_dir=None, probs=False, workers=4, n_review=N_REVIEW, seed=REVIEW_SEED):
    t0 = time.time()
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    flags = empty_first_guess(eval_dir, rows)           # label-free, same rule as the strata table
    with Pool(workers) as pool:
        stats = list(pool.imap(tile_stats, [r["label"] for r in rows], chunksize=4))

    keep = [i for i, s in enumerate(stats) if s is not None]
    kept = [stats[i] for i in keep]
    kept_rows = [rows[i] for i in keep]
    miss = flags[keep]
    domain = np.array([r["domain"] for r in kept_rows])
    area = np.array([s["n_road"] for s in kept])
    w_hist = np.stack([s["w_hist"] for s in kept])
    area_bin = np.digitize(area, A_BINS) - 1
    per_tile_narrow = np.array([narrow_share(h) for h in w_hist])
    narrow_q = np.digitize(per_tile_narrow, np.percentile(per_tile_narrow, [25, 50, 75]))

    missed_rows = [r for r, m in zip(kept_rows, miss, strict=True) if m]
    missed_stats = [s for s, m in zip(kept, miss, strict=True) if m]
    res = {**git_state(), "manifest": str(manifest), "eval_dir": str(eval_dir),
           "n_tiles_in_manifest": len(rows), "n_tiles_with_gt_road": len(kept),
           "n_empty_first_guess": int(flags.sum()),
           "n_empty_first_guess_without_gt_road": int(flags.sum() - miss.sum()),
           "bins": {"width_w2": _edges(W_BINS), "border_distance": _edges(D_BINS),
                    "road_area": _edges(A_BINS), "narrow_max": NARROW_MAX,
                    "note": "null is the open upper edge (staff write_json forbids inf)"},
           "groups": {
               "missed": marginal(missed_stats),
               "found": marginal([s for s, m in zip(kept, miss, strict=True) if not m])},
           "by_domain": {d: {"missed": int((miss & (domain == d)).sum()),
                             "found": int(((~miss) & (domain == d)).sum())} for d in ("rural", "urban")},
           "matched_narrow_share_by_area": matched(w_hist, area_bin, miss),
           "matched_narrow_share_by_area_rural_only": matched(w_hist, area_bin, miss, domain == "rural"),
           "miss_rate_by_area_and_narrow_quartile": inverted(area_bin, narrow_q, miss),
           "first_guess_probabilities": (first_guess_probs(eval_dir, missed_rows, workers) if probs
                                         else {"status": "not_requested"}),
           "limitation": LIMITATION}
    if out_dir:
        res["review"] = write_review(out_dir, missed_rows, missed_stats, n_review, seed)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", type=Path, required=True, help="a run_eval out dir with pred_k0/masks")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--probs", action="store_true", help="also read pred_k0/probabilities (KL-030)")
    p.add_argument("--review-dir", type=Path, default=None, help="write the hand-scoring sample here")
    p.add_argument("--n-review", type=int, default=N_REVIEW)
    p.add_argument("--review-seed", type=int, default=REVIEW_SEED)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    res = run(a.eval_dir, a.manifest, a.review_dir, a.probs, a.workers, a.n_review, a.review_seed)
    write_json(a.out, res)

    g = res["groups"]
    print(f"tiles with GT road {res['n_tiles_with_gt_road']}  missed {g['missed']['tiles']}  "
          f"found {g['found']['tiles']}  (empty without GT road: "
          f"{res['n_empty_first_guess_without_gt_road']})")
    for name in ("missed", "found"):
        b = g[name]
        near = sum(b["border_distance_road"]["percent"][n] or 0 for n in D_NAMES[:2])
        print(f"  {name:7} narrow {b['narrow_share_pct']:5.1f}%  median w2 "
              f"{b['median_of_per_tile_median_w2']:5.1f}  road<=32px from edge {near:5.1f}%  "
              f"median road {b['road_px_per_tile'][50]:>9,.0f} px")
    def pct(v):
        return f"{v:5.1f}" if v is not None else "    -"

    print("narrow share per road-area bin (missed / found / gap pp)")
    for r in res["matched_narrow_share_by_area"]:
        print(f"  {r['area_bin']:>9} {pct(r['narrow_pct_missed'])} (n={r['n_missed']:3d})  "
              f"{pct(r['narrow_pct_found'])} (n={r['n_found']:3d})  {pct(r['gap_pp'])}")
    print("miss rate per area bin")
    for r in res["miss_rate_by_area_and_narrow_quartile"]:
        print(f"  {r['area_bin']:>9} {pct(r['miss_rate_pct'])}%   by narrow quartile (wide->narrow): "
              + " ".join(f"{c['miss_rate_pct']!s:>5}({c['n']:3d})" for c in r["quartiles_wide_to_narrow"]))
    fg = res["first_guess_probabilities"]
    if fg["status"] == "ok":
        print(f"first guess on missed tiles: mean p road {fg['mean_p_road']:.4f} vs non-road "
              f"{fg['mean_p_non_road']:.4f}; pooled road IoU at p>=0.02 "
              f"{fg['pooled_road_iou_at_threshold']['0.02']:.4f}")
    if "review" in res:
        print(f"review sample: {res['review']['n']} PNGs + review.csv in {res['review']['dir']}")
    return res


if __name__ == "__main__":
    main()
