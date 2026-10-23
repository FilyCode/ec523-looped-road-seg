#!/usr/bin/env python3
"""E2: region metrics and paired contrasts for stress predictions (CPU-only, files on disk).

Reads, per model, a run_eval out dir: stress_data/manifest.json (staff make_stress rows; shadow and
occlusion carry corruption.rectangle_xywh = [x, y, w, h]) and pred_stress_k{K}/masks/<id>.png (staff
masks, prob >= 0.5); and the same model's ordinary eval dir (--clean) with pred_k{K}/masks/<id>.png.
Refuses dirs whose stress manifests differ.

Regions (D012): box = rectangle; affected = box grown by --margin (32 px = 2 tokens), clipped to the
tile; outside = tile minus affected; tile = whole tile. clDice uses the Zhang skeleton of the full
tile (staff rule), with skeleton pixels and hits counted inside the region. GT road = label 3,
valid = label != 0, prediction = mask & valid. Strata: road_bearing = GT road inside box;
road_free = no GT road inside affected; all = every tile of the family (blur has no rectangle: region
tile only). Every undefined value is None (never 1.0), except region clDice, which follows the
staff convention (0/0 skeleton precision or recall = 1.0, clDice 0.0 if p+r == 0; None only with no
valid px). Contrasts are paired tile bootstraps (paired_bootstrap.bootstrap_stat, 2000 draws, seed 7,
shared draws) over id-sorted tiles; one training run per arm, so intervals are conditional on it and
tile-level only.
Usage: stress_regions.py --model main=DIR [--model control=DIR] --clean main=ORDINARY_DIR [...]
       --ks 0,1,2,4 --out OUT.json
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import load_manifest, read_json, write_json  # staff

from roadseg.runlog import git_state  # noqa: E402
from scripts.paired_bootstrap import ablation_of, bootstrap_stat, checkpoint_sha256  # noqa: E402

_ = _bootstrap
FIELDS = ["tp", "fp", "fn", "valid", "sk_true", "sk_true_hit", "sk_pred", "sk_pred_hit", "pred_px"]
REGIONS = ("box", "affected", "outside", "tile")
FAMILIES = ("occlusion", "shadow", "blur")
RECT_FAMILIES = ("occlusion", "shadow")
STRATA = ("all", "road_bearing", "road_free")
LIMITATION = "tile bootstrap conditional on one training run per arm; spatial correlation not modelled"


def _clip_rect(rect, shape, grow=0):
    """[x, y, w, h] grown by grow on every side, clipped to the tile -> (y0, y1, x0, x1), possibly empty."""
    x, y, w, h = (int(v) for v in rect)
    height, width = shape
    x0, x1 = min(max(x - grow, 0), width), min(max(x + w + grow, 0), width)
    y0, y1 = min(max(y - grow, 0), height), min(max(y + h + grow, 0), height)
    return y0, max(y0, y1), x0, max(x0, x1)


def region_counts(pred, labels, rect, margin=32, sk_true=None):
    """Counts per region -> {region: {field: int}}. pred: bool/0-1 mask; labels: 2-D int label map.

    rect None (blur) gives only "tile". sk_true: optional precomputed Zhang skeleton of GT road
    (K-independent)."""
    labels = np.asarray(labels)
    valid = labels != 0
    pred = (np.asarray(pred) > 0) & valid
    truth = labels == 3
    if sk_true is None:
        sk_true = skeletonize(truth, method="zhang")
    sk_pred = skeletonize(pred, method="zhang")
    masks = {"tile": np.ones(labels.shape, bool)}
    if rect is not None:
        box, affected = np.zeros(labels.shape, bool), np.zeros(labels.shape, bool)
        y0, y1, x0, x1 = _clip_rect(rect, labels.shape)
        box[y0:y1, x0:x1] = True
        y0, y1, x0, x1 = _clip_rect(rect, labels.shape, grow=margin)
        affected[y0:y1, x0:x1] = True
        masks.update(box=box, affected=affected, outside=~affected)
    n = lambda x: int(np.count_nonzero(x))  # noqa: E731
    out = {}
    for name, m in masks.items():
        out[name] = {"tp": n(m & pred & truth), "fp": n(m & pred & ~truth), "fn": n(m & ~pred & truth),
                     "valid": n(m & valid), "sk_true": n(m & sk_true), "sk_true_hit": n(m & sk_true & pred),
                     "sk_pred": n(m & sk_pred), "sk_pred_hit": n(m & sk_pred & truth), "pred_px": n(m & pred)}
    return out


def _div(a, b):
    return a / b if b else None


def metrics(c):
    """Pooled counts (dict or FIELDS-ordered array) -> metrics; None where the pool is empty.

    clDice follows the staff rule (cli/metrics.py summarize): skeleton precision and recall via `ratio`
    (0/0 -> 1.0), clDice 0.0 when p + r == 0; None only when the region has no valid pixels."""
    c = dict(zip(FIELDS, (int(v) for v in c), strict=True)) if not isinstance(c, dict) else c
    p = c["sk_pred_hit"] / c["sk_pred"] if c["sk_pred"] else 1.0  # staff ratio: 0/0 -> 1.0
    r = c["sk_true_hit"] / c["sk_true"] if c["sk_true"] else 1.0
    cl = None if not c["valid"] else (2 * p * r / (p + r) if p + r else 0.0)
    return {"iou": _div(c["tp"], c["tp"] + c["fp"] + c["fn"]), "precision": _div(c["tp"], c["tp"] + c["fp"]),
            "recall": _div(c["tp"], c["tp"] + c["fn"]), "cldice": cl,
            "fp_rate": _div(c["fp"], c["valid"])}


def _metric(name):
    return lambda a: metrics(a)[name]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_named(text):
    name, sep, d = text.partition("=")
    if not sep or not name or not d:
        raise argparse.ArgumentTypeError(f"wants NAME=DIR, got {text!r}")
    return name, Path(d)


def parse_model(text):
    """NAME=DIR[:K] -> (name, Path, K); K is the step count this model is contrasted at (default 4)."""
    name, d = parse_named(text)
    head, sep, tail = str(d).rpartition(":")
    if sep and tail.isdigit():
        return name, Path(head), int(tail)
    return name, d, 4


def stress_checkpoint_sha256(stress_dir, ks):
    """Checkpoint hash from staff predict's pred_stress_k{K}/run.json (first K that has one)."""
    for k in ks:
        f = Path(stress_dir) / f"pred_stress_k{k}" / "run.json"
        if f.exists():
            return read_json(f)["checkpoint_sha256"]
    raise FileNotFoundError(f"no checkpoint_sha256 source (pred_stress_k{{K}}/run.json) in {stress_dir}")


def stress_ablation(stress_dir, ks):
    """Ablation of a stress dir: report.json, else pred_stress_k{K}/run.json (first K that has one)."""
    try:
        return ablation_of(stress_dir)
    except FileNotFoundError:
        pass
    for k in ks:
        f = Path(stress_dir) / f"pred_stress_k{k}" / "run.json"
        if f.exists() and "ablation" in read_json(f):
            return read_json(f)["ablation"]
    return None


def provenance(stress_dir, clean_dir, ks):
    """Per-model checkpoint/variant/ablation (stress and clean); refuses stress and clean dirs of different
    checkpoints or ablations (a clean-referenced contrast needs the same model on both sides)."""
    sha_s, sha_c = stress_checkpoint_sha256(stress_dir, ks), checkpoint_sha256(clean_dir)
    if sha_s != sha_c:
        raise ValueError(f"{stress_dir} (stress) and {clean_dir} (clean) have different checkpoints: "
                         f"{sha_s[:12]} vs {sha_c[:12]}; --clean must be the same model's ordinary eval dir")
    ablation, clean_ablation = stress_ablation(stress_dir, ks), ablation_of(clean_dir)
    if ablation != clean_ablation:
        raise ValueError(f"{stress_dir} (stress, ablation {ablation!r}) and {clean_dir} (clean, ablation "
                         f"{clean_ablation!r}) differ in ablation; --clean must be the same model's ordinary "
                         "eval dir run with the same --ablation")
    report = Path(stress_dir) / "report.json"
    variant = read_json(report).get("variant") if report.exists() else None
    return {"checkpoint_sha256": sha_s, "variant": variant, "ablation": ablation,
            "clean_ablation": clean_ablation}


def check_same_stress(dirs):
    """Refuse unless every stress manifest.json has the same sha256; returns the sha."""
    shas = {str(d): _sha(Path(d) / "stress_data" / "manifest.json") for d in dirs}
    if len(set(shas.values())) != 1:
        raise ValueError("mixed stress manifests (seed or source differ), refusing: "
                         + ", ".join(f"{d}={s[:12]}" for d, s in shas.items()))
    return next(iter(shas.values()))


def _mask_dir(base, sub, k):
    d = Path(base) / sub / "masks"
    if not d.is_dir():
        raise FileNotFoundError(f"{base}: missing {sub}/masks for K={k} ({d})")
    return d


def _load_mask(d, base, sub, k, row):
    f = d / f"{row['id']}.png"
    if not f.exists():
        raise FileNotFoundError(f"{base}: {sub}/masks lacks tile {row['id']} for K={k} ({f})")
    with Image.open(f) as im:
        return np.asarray(im) > 0


def stress_rows(stress_dir):
    rows = sorted(load_manifest(Path(stress_dir) / "stress_data" / "manifest.json"), key=lambda r: r["id"])
    for r in rows:
        kind = r["corruption"]["kind"]
        if kind not in FAMILIES:
            raise ValueError(f"{r['id']}: unknown corruption kind {kind!r}")
        if kind in RECT_FAMILIES and "rectangle_xywh" not in r["corruption"]:
            raise ValueError(f"{r['id']}: {kind} row without rectangle_xywh")
    return rows


def tile_table(rows, stress_dir, clean_dir, ks, margin):
    """{(source, k): {id: {region: FIELDS-ordered int array}}} for source in stress/clean."""
    sources = (("stress", stress_dir, "pred_stress_k{}"), ("clean", clean_dir, "pred_k{}"))
    dirs = {(src, k): _mask_dir(base, sub.format(k), k) for k in ks for src, base, sub in sources}
    table = {key: {} for key in dirs}
    for row in rows:
        with Image.open(row["label"]) as im:
            labels = np.asarray(im)
        rect = row["corruption"].get("rectangle_xywh")
        sk = skeletonize(labels == 3, method="zhang")
        for (src, k), d in dirs.items():
            base, sub = (stress_dir, f"pred_stress_k{k}") if src == "stress" else (clean_dir, f"pred_k{k}")
            rc = region_counts(_load_mask(d, base, sub, k, row), labels, rect, margin, sk_true=sk)
            table[(src, k)][row["id"]] = {reg: np.array([c[f] for f in FIELDS], dtype=np.int64)
                                          for reg, c in rc.items()}
    return table


def strata_ids(rows, table, ks):
    """{family: {stratum: [ids]}}; strata come from the (K-independent) GT counts of the first stress K."""
    ref = table[("stress", ks[0])]
    tp, fn = FIELDS.index("tp"), FIELDS.index("fn")
    out = {f: {s: [] for s in STRATA} for f in FAMILIES}
    for r in rows:
        fam, rid = r["corruption"]["kind"], r["id"]
        out[fam]["all"].append(rid)
        if fam in RECT_FAMILIES:
            def gt(reg, rid=rid):
                return int(ref[rid][reg][tp] + ref[rid][reg][fn])

            if gt("box") > 0:
                out[fam]["road_bearing"].append(rid)
            if gt("affected") == 0:
                out[fam]["road_free"].append(rid)
    return out


def _stack(table, src, k, ids, region):
    return np.array([table[(src, k)][i][region] for i in ids], dtype=np.int64).reshape(len(ids), len(FIELDS))


def cell(arr, n_boxes_or_tiles):
    """One pooled report cell: counts, px, n, metrics."""
    pooled = arr.sum(axis=0) if len(arr) else np.zeros(len(FIELDS), np.int64)
    c = dict(zip(FIELDS, (int(v) for v in pooled), strict=True))
    m = metrics(c)
    n = {"n_tiles": n_boxes_or_tiles, "n_valid_px": c["valid"], "n_gt_road_px": c["tp"] + c["fn"],
         "n_pred_px": c["pred_px"]}
    return {**n, "counts": c, **m, "fp_count_per_tile": _div(c["fp"], n_boxes_or_tiles)}


def contrast(terms, metric, n_boot, seed, combine=None):
    """terms: [(coef, counts array)] on the same tiles; stat = sum coef * metric(pooled), None if any is.

    combine, if given, replaces the signed sum: combine([metric(pooled) per term]) -> float or None (e.g. a
    ratio of gains); None draws are counted in n_undefined."""
    n = len(terms[0][1])
    f = len(FIELDS)
    if n == 0:
        return {"point": None, "mean": None, "lo": None, "hi": None, "n_tiles": 0, "n_undefined": 0,
                "n_valid_px": 0}

    def stat(a):
        vals = [metric(a[i * f:(i + 1) * f]) for i in range(len(terms))]
        if any(v is None for v in vals):
            return None
        if combine is not None:
            return combine(vals)
        return sum(c * v for (c, _), v in zip(terms, vals, strict=True))

    r = bootstrap_stat(np.hstack([t[1] for t in terms]), stat, n_boot, seed)
    r["n_valid_px"] = int(terms[0][1][:, FIELDS.index("valid")].sum())
    return r


def analyse(models, cleans, ks, margin=32, n_boot=2000, seed=7, main=None, control_ks=None):
    """models/cleans: {name: dir}; control_ks: {name: K} the step count a non-main model is contrasted at
    (default 4). Returns the JSON-able result."""
    if not models:
        raise ValueError("need at least one --model")
    if set(models) - set(cleans):
        raise ValueError(f"--clean missing for models {sorted(set(models) - set(cleans))}")
    need = {0, 1, 4} - set(ks)
    if need:
        raise ValueError(f"--ks must include {sorted(need)} for the E2 contrasts")
    ks = sorted(ks)
    control_ks = {name: (control_ks or {}).get(name, 4) for name in models}
    bad = {n: k for n, k in control_ks.items() if k not in ks}
    if bad:
        raise ValueError(f"comparison K of {bad} not in --ks {ks}")
    sha = check_same_stress(models.values())
    prov = {name: provenance(models[name], cleans[name], ks) for name in models}
    rows = stress_rows(next(iter(models.values())))
    for d in models.values():
        if [r["id"] for r in stress_rows(d)] != [r["id"] for r in rows]:
            raise ValueError(f"{d}: stress tile ids differ")
    tables = {name: tile_table(rows, models[name], cleans[name], ks, margin) for name in models}
    ids = strata_ids(rows, tables[next(iter(models))], ks)
    main = main or next(iter(models))
    out = {**git_state(), "provenance": prov, "control_ks": control_ks, "stress_manifest_sha256": sha,
           "ks": ks, "margin": margin, "n_boot": n_boot, "seed": seed,
           "limitation": LIMITATION, "main": main, "models": {n: str(d) for n, d in models.items()},
           "clean": {n: str(d) for n, d in cleans.items()},
           "n_tiles": {f: {s: len(v) for s, v in ids[f].items()} for f in FAMILIES},
           "metrics": {}, "gains": [], "contrasts": {}}
    for name in models:
        for k in ks:
            for src in ("stress", "clean"):
                for fam in FAMILIES:
                    for s in STRATA:
                        for reg in (REGIONS if fam in RECT_FAMILIES else ("tile",)):
                            if fam == "blur" and s != "all":
                                continue
                            key = f"{name}/{src}/K{k}/{fam}/{reg}/{s}"
                            out["metrics"][key] = cell(_stack(tables[name], src, k, ids[fam][s], reg),
                                                       len(ids[fam][s]))
    t = tables[main]
    for fam in RECT_FAMILIES:
        for i in ids[fam]["road_bearing"]:
            row = {"id": i, "family": fam, "box_iou": {}}
            for k in ks:
                row["box_iou"][str(k)] = metrics(t[("stress", k)][i]["box"])["iou"]
            for hi, lo in ((4, 0), (4, 1)):
                a, b = row["box_iou"][str(hi)], row["box_iou"][str(lo)]
                row[f"gain_K{hi}_minus_K{lo}"] = None if a is None or b is None else a - b
            out["gains"].append(row)

    def st(name, k, fam, s, reg, src="stress"):
        return _stack(tables[name], src, k, ids[fam][s], reg)

    C = out["contrasts"]
    for fam in RECT_FAMILIES:
        rb = "road_bearing"
        for hi, lo in ((4, 0), (4, 1)):
            C[f"{main}/{fam}/box_iou_gain_K{hi}_minus_K{lo}"] = contrast(
                [(1, st(main, hi, fam, rb, "box")), (-1, st(main, lo, fam, rb, "box"))], _metric("iou"),
                n_boot, seed)
        for hi, lo in ((4, 0), (4, 1)):
            gain_box = [(1, st(main, hi, fam, rb, "box")), (-1, st(main, lo, fam, rb, "box"))]
            gain_out = [(-1, st(main, hi, fam, rb, "outside")), (1, st(main, lo, fam, rb, "outside"))]
            C[f"{main}/{fam}/locality_did_K{hi}_minus_K{lo}"] = contrast(
                gain_box + gain_out, _metric("iou"), n_boot, seed)
            clean_box = [(-1, st(main, hi, fam, rb, "box", "clean")),
                         (1, st(main, lo, fam, rb, "box", "clean"))]
            clean_out = [(1, st(main, hi, fam, rb, "outside", "clean")),
                         (-1, st(main, lo, fam, rb, "outside", "clean"))]
            C[f"{main}/{fam}/clean_referenced_did_K{hi}_minus_K{lo}"] = contrast(
                gain_box + gain_out + clean_box + clean_out, _metric("iou"), n_boot, seed)
        for hi, lo in ((4, 1), (4, 0)):
            C[f"{main}/{fam}/road_free_fp_rate_change_K{hi}_minus_K{lo}"] = contrast(
                [(1, st(main, hi, fam, "road_free", "box")), (-1, st(main, lo, fam, "road_free", "box"))],
                _metric("fp_rate"), n_boot, seed)
        rb = "road_bearing"
        C[f"{main}/{fam}/outside_iou_gain_K4_minus_K0"] = contrast(
            [(1, st(main, 4, fam, rb, "outside")), (-1, st(main, 0, fam, rb, "outside"))], _metric("iou"),
            n_boot, seed)
        for other in models:
            if other == main:
                continue
            ck = control_ks[other]
            for reg in ("box", "outside"):  # per-model gains at that model's comparison K (spec E2)
                C[f"{other}/{fam}/{reg}_iou_gain_K{ck}_minus_K0"] = contrast(
                    [(1, st(other, ck, fam, rb, reg)), (-1, st(other, 0, fam, rb, reg))], _metric("iou"),
                    n_boot, seed)
            # share of the main model's occlusion-box gain: ratio of pooled gains on the shared draws
            C[f"{other}/{fam}/box_gain_share_of_{main}_K4_minus_K0"] = contrast(
                [(1, st(other, ck, fam, rb, "box")), (1, st(other, 0, fam, rb, "box")),
                 (1, st(main, 4, fam, rb, "box")), (1, st(main, 0, fam, rb, "box"))], _metric("iou"),
                n_boot, seed,
                combine=lambda v: None if v[2] - v[3] == 0 else (v[0] - v[1]) / (v[2] - v[3]))
            C[f"{main}_K4_minus_K0__vs__{other}_K{ck}_minus_K0/{fam}/box_iou"] = contrast(
                [(1, st(main, 4, fam, "road_bearing", "box")),
                 (-1, st(main, 0, fam, "road_bearing", "box")),
                 (-1, st(other, ck, fam, "road_bearing", "box")),
                 (1, st(other, 0, fam, "road_bearing", "box"))],
                _metric("iou"), n_boot, seed)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=parse_model, action="append", required=True,
                   help="NAME=run_eval out dir[:K] (stress_data/, pred_stress_k{K}/); first is the main"
                        " model; K (default 4) is the step count a control is contrasted at, e.g. A=DIR:1")
    p.add_argument("--clean", type=parse_named, action="append", required=True,
                   help="NAME=the same model's ordinary eval dir (pred_k{K}/)")
    p.add_argument("--ks", default="0,1,2,4")
    p.add_argument("--margin", type=int, default=32)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--main", default=None, help="main model name (default: first --model)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    res = analyse({n: d for n, d, _ in a.model}, dict(a.clean), [int(k) for k in a.ks.split(",")], a.margin,
                  a.n_boot, a.seed, a.main, {n: k for n, _, k in a.model})
    write_json(a.out, res)
    print(f"wrote {a.out}: {len(res['metrics'])} metric cells, {len(res['contrasts'])} contrasts")
    return res


if __name__ == "__main__":
    main()
