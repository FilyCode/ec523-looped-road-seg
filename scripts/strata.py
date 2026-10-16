#!/usr/bin/env python3
"""A(K) per stratum domain x empty first guess (pred_k0 mask has no road pixel; label-free) for one eval dir.

Uses every K with pred_k{K}/masks/ present; pools staff image_counts per stratum with staff summarize.
An empty stratum is reported with n=0 and A=None. Writes <eval-dir>/strata.json.
Usage: strata.py --eval-dir DIR --manifest splits/manifests/dev.json
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from scripts import _bootstrap
    from scripts.paired_bootstrap import (
        FIELDS,
        ablation_of,
        check_against_report,
        checkpoint_sha256,
        quality,
        tile_counts,
    )
except ImportError:
    import _bootstrap
    from paired_bootstrap import (
        FIELDS,
        ablation_of,
        check_against_report,
        checkpoint_sha256,
        quality,
        tile_counts,
    )
from common import load_manifest, write_json  # staff

from roadseg.runlog import git_state  # noqa: E402

_ = _bootstrap
DOMAINS = ("urban", "rural")  # staff evaluate's domains


def present_ks(eval_dir):
    return sorted(int(p.parent.name[len("pred_k"):]) for p in Path(eval_dir).glob("pred_k*/masks"))


def empty_first_guess(eval_dir, rows):
    """Per tile: True if the K=0 mask has no road pixel. Reads masks only, never labels."""
    flags = []
    for row in rows:
        with Image.open(Path(eval_dir) / "pred_k0" / "masks" / f"{row['id']}.png") as im:
            flags.append(not (np.asarray(im) > 0).any())
    return np.array(flags, dtype=bool)


def pooled(counts, ks, sel):
    """n, A per K (None if no tile) and summed staff counts per K over the tiles in sel."""
    totals = {k: counts[k][sel].sum(axis=0) for k in ks}
    return {"n": int(sel.sum()),
            "A": {str(k): quality(totals[k]) if sel.any() else None for k in ks},
            "counts": {str(k): dict(zip(FIELDS, totals[k].tolist(), strict=True)) for k in ks}}


def strata(eval_dir, manifest):
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    ks = present_ks(eval_dir)
    if 0 not in ks:
        raise FileNotFoundError(f"{eval_dir}/pred_k0/masks missing: the empty-first-guess flag needs K=0")
    counts = {k: tile_counts(eval_dir, rows, k) for k in ks}
    flags = empty_first_guess(eval_dir, rows)
    domain = np.array([r["domain"] for r in rows])
    overall = pooled(counts, ks, np.ones(len(rows), dtype=bool))
    check_against_report(eval_dir, {k: overall["A"][str(k)] for k in ks})
    cells = [{"domain": d, "empty_first_guess": e, **pooled(counts, ks, (domain == d) & (flags == e))}
             for d in DOMAINS for e in (True, False)]
    return {**git_state(), "checkpoint_sha256": checkpoint_sha256(eval_dir),
            "ablation": ablation_of(eval_dir), "eval_dir": str(eval_dir),
            "manifest": str(manifest), "ks": ks, "overall": overall, "strata": cells,
            "empty_first_guess": {r["id"]: bool(f) for r, f in zip(rows, flags, strict=True)}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    a = p.parse_args(argv)
    res = strata(a.eval_dir, a.manifest)
    write_json(a.eval_dir / "strata.json", res)
    for s in [{"domain": "all", "empty_first_guess": "-", **res["overall"]}] + res["strata"]:
        a_str = "  ".join(f"A{k}=" + ("  n/a " if v is None else f"{v:.4f}") for k, v in s["A"].items())
        print(f"{s['domain']:5s} empty_k0={s['empty_first_guess']!s:5s} n={s['n']:5d}  {a_str}")
    return res


if __name__ == "__main__":
    main()
