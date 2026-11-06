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


# --- KL-098: the empty-first-guess cells pool correctly-empty tiles with missed ones ----------

# (id, domain, label has road, K=0 mask) covering all four (empty first guess x GT road) combinations
KL098_TILES = [("rural/m", "rural", True, "none"),    # missed: no first guess although there is road
               ("rural/n", "rural", False, "none"),   # correctly empty: no road to find
               ("rural/p", "rural", True, "road"),    # found
               ("urban/q", "urban", False, "road")]   # false positive on a road-free tile


def make_kl098_dir(tmp_path):
    rows, ev = [], tmp_path / "ev098"
    for image_id, domain, has_road, kind in KL098_TILES:
        lab = np.ones((64, 64), np.uint8)
        if has_road:
            lab[20:30, 4:60] = 3
        f = tmp_path / "lab098" / f"{image_id}.png"
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(lab).save(f)
        rows.append({"id": image_id, "image": str(f), "label": str(f), "domain": domain,
                     "condition": "ordinary"})
        m = np.zeros((64, 64), bool)
        if kind == "road":
            m = (lab == 3) if has_road else m
            m[0:8, 0:8] |= not has_road
        out = ev / "pred_k0" / "masks" / f"{image_id}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(m.astype(np.uint8) * 255).save(out)
    (ev / "pred_k4").mkdir(parents=True)        # checkpoint_sha256 source, as in make_eval_dir
    (ev / "pred_k4" / "run.json").write_text(json.dumps({"checkpoint_sha256": "cd" * 32,
                                                         "ablation": "none"}))
    manifest = tmp_path / "manifest098.json"
    manifest.write_text(json.dumps(rows))
    return ev, manifest


def by_road_key(out):
    return {(s["domain"], s["empty_first_guess"], s["gt_road"]): s for s in out["strata_by_gt_road"]}


def test_gt_road_flag_is_label_side_and_independent_of_the_mask(tmp_path):
    out = strata.strata(*make_kl098_dir(tmp_path))
    assert out["gt_road"] == {"rural/m": True, "rural/n": False, "rural/p": True, "urban/q": False}
    assert out["empty_first_guess"] == {"rural/m": True, "rural/n": True,
                                        "rural/p": False, "urban/q": False}


def test_empty_first_guess_cell_splits_into_missed_and_correctly_empty(tmp_path):
    """The point of KL-098: one rural cell of n=2 is really one miss and one tile with nothing to find."""
    out = strata.strata(*make_kl098_dir(tmp_path))
    assert by_key(out)[("rural", True)]["n"] == 2            # the pooled cell, as before
    s = by_road_key(out)
    assert s[("rural", True, True)]["n"] == 1                # missed
    assert s[("rural", True, False)]["n"] == 1               # correctly empty


def test_split_cells_add_up_to_the_unsplit_cells_and_to_overall(tmp_path):
    out = strata.strata(*make_kl098_dir(tmp_path))
    assert sum(s["n"] for s in out["strata_by_gt_road"]) == out["overall"]["n"] == len(KL098_TILES)
    for cell in out["strata"]:
        pair = [s for s in out["strata_by_gt_road"]
                if s["domain"] == cell["domain"] and s["empty_first_guess"] == cell["empty_first_guess"]]
        assert sum(s["n"] for s in pair) == cell["n"]
        for k in [str(x) for x in out["ks"]]:
            for field, total in cell["counts"][k].items():
                assert total == sum(s["counts"][k][field] for s in pair), (cell["domain"], k, field)


def test_a_correctly_empty_tile_contributes_no_road_counts(tmp_path):
    """Its A is undefined-by-ratio, which is exactly why pooling it with a miss is misleading."""
    s = by_road_key(strata.strata(*make_kl098_dir(tmp_path)))[("rural", True, False)]
    assert s["counts"]["0"]["intersection"] == 0 and s["counts"]["0"]["union"] == 0


def test_the_original_strata_list_is_unchanged_for_existing_readers(tmp_path):
    out = strata.strata(*make_kl098_dir(tmp_path))
    assert all(set(c) == set(out["strata"][0]) for c in out["strata"])
    assert "gt_road" not in out["strata"][0]
