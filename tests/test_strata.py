import json

import numpy as np
from PIL import Image

from scripts import strata  # noqa: E402  (tests/conftest.py puts REPO on sys.path)

# (id, domain, label has road, K=0 mask, K=1 mask); "road" = the label's road pixels, "none" = empty mask
TILES = [("urban/a", "urban", True, "none", "road"),   # empty first guess although the label has road
         ("urban/b", "urban", False, "road", "road"),  # label has no road: K=0 mask = a fixed square
         ("urban/c", "urban", True, "road", "none"),   # K=1 empty does not make the first guess empty
         ("urban/d", "urban", True, "road", "road"),
         ("rural/e", "rural", True, "road", "road"),   # no rural tile has an empty first guess
         ("rural/f", "rural", True, "half", "road")]


def make_eval_dir(tmp_path):
    rows, ev = [], tmp_path / "eval"
    for image_id, domain, has_road, *masks in TILES:
        lab = np.ones((64, 64), np.uint8)
        if has_road:
            lab[20:30, 4:60] = 3
        f = tmp_path / "labels" / f"{image_id}.png"
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(lab).save(f)
        rows.append({"id": image_id, "image": str(f), "label": str(f), "domain": domain,
                     "condition": "ordinary"})
        for k, kind in zip((0, 1), masks, strict=True):
            m = np.zeros((64, 64), bool)
            if kind == "road":
                m = lab == 3 if has_road else m
                m[0:8, 0:8] |= not has_road
            elif kind == "half":
                m[20:30, 4:32] = True
            out = ev / f"pred_k{k}" / "masks" / f"{image_id}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m.astype(np.uint8) * 255).save(out)
    (ev / "pred_k4").mkdir()
    (ev / "pred_k4" / "run.json").write_text(json.dumps({"checkpoint_sha256": "ab" * 32,
                                                         "ablation": "no-mask-feedback"}))
    (ev / "pred_stress_k4" / "masks").mkdir(parents=True)  # must not be taken for a K
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(rows))
    return ev, manifest


def by_key(out):
    return {(s["domain"], s["empty_first_guess"]): s for s in out["strata"]}


def test_flag_from_k0_masks_only(tmp_path):
    ev, manifest = make_eval_dir(tmp_path)
    out = strata.strata(ev, manifest)
    assert out["ks"] == [0, 1]
    assert out["empty_first_guess"] == {"urban/a": True, "urban/b": False, "urban/c": False,
                                        "urban/d": False, "rural/e": False, "rural/f": False}
    s = by_key(out)
    assert s[("urban", True)]["n"] == 1 and s[("urban", False)]["n"] == 3 and s[("rural", False)]["n"] == 2


def test_strata_counts_add_up_to_overall(tmp_path):
    ev, manifest = make_eval_dir(tmp_path)
    out = strata.strata(ev, manifest)
    assert out["overall"]["n"] == len(TILES) == sum(s["n"] for s in out["strata"])
    for k in ("0", "1"):
        for field, total in out["overall"]["counts"][k].items():
            assert total == sum(s["counts"][k][field] for s in out["strata"]), (k, field)
    assert 0 < out["overall"]["A"]["0"] < 1  # liveness: the pooled counts are not all zero


def test_empty_stratum_reported_without_crash(tmp_path):
    ev, manifest = make_eval_dir(tmp_path)
    s = by_key(strata.strata(ev, manifest))[("rural", True)]
    assert s["n"] == 0 and s["A"] == {"0": None, "1": None}
    assert all(v == 0 for v in s["counts"]["0"].values())


def test_main_writes_strata_json_with_provenance(tmp_path):
    ev, manifest = make_eval_dir(tmp_path)
    strata.main(["--eval-dir", str(ev), "--manifest", str(manifest)])
    a = json.loads((ev / "strata.json").read_text())
    assert a["checkpoint_sha256"] == "ab" * 32 and len(a["git_head"]) == 40
    assert a["eval_dir"] == str(ev) and len(a["strata"]) == 4
    assert a["ablation"] == "no-mask-feedback"   # from staff pred_k4/run.json (no report.json here)
