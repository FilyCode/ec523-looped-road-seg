import json

import pytest
import torch

from roadseg import active_encoder as ae
from roadseg import train, unrolled
from roadseg.v2 import V2Options
from scripts import screen  # noqa: E402  (tests/conftest.py puts REPO on sys.path)

V1 = json.loads((screen.REPO / "configs" / "refiner_v1.json").read_text())
NON_TRAINING = {"name", "model", "v2", "variant"}  # read by the builder / run log, not by fit


def _report(runs, run, score):
    d = runs / run / "eval_dev"
    d.mkdir(parents=True)
    (d / "report.json").write_text(json.dumps({"score": score}))


# --- arm table --------------------------------------------------------------------------------------------

def test_arm_counts_and_kinds():
    assert len(screen.ARMS) == 40 and "base" not in screen.ARMS
    assert set(screen.ARMS) == set(screen.KINDS)
    counts = {}
    for k in screen.KINDS.values():
        counts[k] = counts.get(k, 0) + 1
    assert counts == {"simplify": 5, "diagnostic": 1, "readout": 4, "addition": 26, "combo": 2, "placebo": 2}
    assert screen.KINDS["nostate"] == "diagnostic"
    assert {a for a, k in screen.KINDS.items() if k == "readout"} == {"smooth", "icnr", "convex", "twostage"}
    assert {a for a, k in screen.KINDS.items() if k == "combo"} == {"kitchen", "big"}
    assert {a for a, k in screen.KINDS.items() if k == "placebo"} == {"placebo_draw", "placebo_param"}


@pytest.mark.parametrize("arm,path,value", [
    ("edgeloss", ("edge_w",), 30), ("kitchen", ("edge_w",), 30),  # owner ruling 2026-10-26
    ("cap16", ("v2", "cap"), 16), ("d256", ("model", "heads"), 8), ("randk", ("p_k6",), 0),
    ("randk", ("random_k", "kmax"), 6), ("nostate", ("v2", "state"), "none"),
    ("big", ("v2", "readout"), "convex"), ("big", ("model", "n_global"), 16),
    ("nocldice", ("loss_weights",), [1.0, 1.0, 0.0]), ("cldice03", ("loss_weights",), [1.0, 1.0, 0.3]),
    ("progress", ("progress",), {"m": 6, "alpha": 0.5}), ("y0noise", ("y0_noise",), {"p": 0.5}),
])
def test_arm_values(arm, path, value):
    cfg = screen.make_config(arm)
    for p in path:
        cfg = cfg[p]
    assert cfg == value


@pytest.mark.parametrize("arm", ["edgeloss", "kitchen"])
def test_edge_weight_is_30(arm):
    assert float(screen.make_config(arm)["edge_w"]) == 30.0


def test_every_arm_differs_from_v1_and_variant_rule():
    for arm, over in screen.ARMS.items():
        cfg = screen.make_config(arm)
        assert cfg["name"] == f"v2s_{arm}"
        strip = {k: v for k, v in cfg.items() if k not in ("name", "variant")}
        assert strip != {k: v for k, v in V1.items() if k != "name"}, arm
        wants_v2 = "model" in over or "v2" in over
        assert cfg["variant"] == ("v2" if wants_v2 else "looped"), arm
        # deep merge keeps the untouched v1 model keys
        assert set(cfg["model"]) == set(V1["model"]), arm


def test_every_config_builds_and_validates():
    for arm in screen.ARMS:
        cfg = screen.make_config(arm)
        V2Options.from_dict(cfg.get("v2", {}))
        train.check_signals(cfg)
        model = unrolled.builder(cfg, ae.CHANNELS)()
        core = sum(p.numel() for p in model.core.parameters())
        assert core <= 5_000_000, (arm, core)  # plan cap: core <= 5M parameters
        assert sum(p.numel() for p in model.parameters()) <= 10_000_000, arm


def test_model_overrides_reach_the_built_model():
    """A model override under the looped builder would be ignored silently (build_refiner takes no config)."""
    v1_total = sum(p.numel() for p in unrolled.builder(V1, ae.CHANNELS)().parameters())
    for arm, over in screen.ARMS.items():
        if "model" in over:
            m = unrolled.builder(screen.make_config(arm), ae.CHANNELS)()
            assert sum(p.numel() for p in m.parameters()) != v1_total, arm


def test_every_training_key_is_read_by_fit():
    for arm, over in screen.ARMS.items():
        assert set(over) - NON_TRAINING <= train.CONFIG_KEYS, arm
        assert set(screen.make_config(arm)) - NON_TRAINING <= train.CONFIG_KEYS, arm


def test_make_configs_refuses_changed_file(tmp_path):
    paths = screen.make_configs(tmp_path)
    assert len(paths) == 40 and (tmp_path / "gate.json").exists()
    assert screen.make_configs(tmp_path) == paths  # identical content: fine
    (tmp_path / "gate.json").write_text("{}")
    with pytest.raises(FileExistsError, match="gate"):
        screen.make_configs(tmp_path)


# --- manifest and array-task stages -----------------------------------------------------------------------

def test_manifest_rows_and_sha(tmp_path):
    cfg_dir = tmp_path / "cfg"
    screen.make_configs(cfg_dir)
    rows = screen.manifest_rows(cfg_dir, seeds=[11], exclude=["flipcache"])
    assert len(rows) == 39 and all(r["seed"] == 11 for r in rows)
    assert "flipcache" not in {r["arm"] for r in rows}
    gate = next(r for r in rows if r["arm"] == "gate")
    assert gate["run"] == "v2s_gate_s11" and gate["variant"] == "v2"
    assert gate["config_sha256"] == screen.sha256_file(cfg_dir / "gate.json")
    out = screen.write_manifest(tmp_path / "m.tsv", rows)
    assert screen.task_line(out, 1)["arm"] == rows[0]["arm"]
    assert screen.task_line(out, 39)["arm"] == rows[-1]["arm"]
    with pytest.raises(IndexError):
        screen.task_line(out, 40)
    (cfg_dir / rows[0]["arm"]).with_suffix(".json").write_text("{}")  # config changed after the manifest
    with pytest.raises(ValueError, match="sha256"):
        screen.task_line(out, 1)


def test_manifest_refuses_base_unknown_and_staff_seed(tmp_path):
    screen.make_configs(tmp_path)
    with pytest.raises(ValueError, match="base"):
        screen.manifest_rows(tmp_path, seeds=[11], arms=["base"])
    with pytest.raises(ValueError, match="nope"):
        screen.manifest_rows(tmp_path, seeds=[11], arms=["nope"])
    with pytest.raises(ValueError):
        screen.manifest_rows(tmp_path, seeds=[523], arms=["gate"])
    rows = screen.manifest_rows(tmp_path, seeds=[12, 13], arms=["gate", "conn"])
    assert [(r["arm"], r["seed"]) for r in rows] == [("gate", 12), ("conn", 12), ("gate", 13), ("conn", 13)]


def test_manifest_refuses_stale_config(tmp_path):
    screen.make_configs(tmp_path)
    (tmp_path / "gate.json").write_text("{}")
    with pytest.raises(ValueError, match="gate"):
        screen.manifest_rows(tmp_path, seeds=[11], arms=["gate"])


def test_write_manifest_refuses_overwrite_with_other_rows(tmp_path):
    screen.make_configs(tmp_path / "cfg")
    a = screen.manifest_rows(tmp_path / "cfg", seeds=[11], arms=["gate"])
    b = screen.manifest_rows(tmp_path / "cfg", seeds=[11], arms=["conn"])
    screen.write_manifest(tmp_path / "m.tsv", a)
    screen.write_manifest(tmp_path / "m.tsv", a)
    with pytest.raises(FileExistsError):
        screen.write_manifest(tmp_path / "m.tsv", b)


def test_train_action_b1(tmp_path):
    run = tmp_path / "r"
    assert screen.train_action(run) is screen.TrainAction.FRESH
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"config": {}}))
    assert screen.train_action(run) is screen.TrainAction.FRESH  # crashed before the first checkpoint
    (run / "resume.pt").write_bytes(b"x")
    assert screen.train_action(run) is screen.TrainAction.RESUME
    (run / "run.json").write_text(json.dumps({"config": {}, "metrics": {"last_loss": 1.0}}))
    assert screen.train_action(run) is screen.TrainAction.SKIP


def test_prep_eval_i3(tmp_path):
    run = tmp_path / "r"
    run.mkdir()
    assert screen.prep_eval(run) is screen.EvalAction.RUN
    (run / "eval_dev" / "pred_k0").mkdir(parents=True)  # a crashed eval
    assert screen.prep_eval(run, now=1234) is screen.EvalAction.RUN
    assert not (run / "eval_dev").exists() and (run / "eval_dev.partial.1234" / "pred_k0").is_dir()
    (run / "eval_dev").mkdir()
    (run / "eval_dev" / "report.json").write_text("{}")
    assert screen.prep_eval(run) is screen.EvalAction.SKIP
    assert (run / "eval_dev" / "report.json").exists()


# --- promotion --------------------------------------------------------------------------------------------

def test_margin():
    assert screen.margin() == 0.25


def test_promote_fixture(tmp_path):
    for s, sc in zip((11, 12, 13), (49.7, 49.4, 49.1), strict=True):  # mean 49.4 -> threshold 49.15
        _report(tmp_path, f"v2s_base_s{s}", sc)
    _report(tmp_path, "v2s_gate_s11", 49.15)  # at the threshold: promoted
    _report(tmp_path, "v2s_conn_s11", 49.14)  # below: dropped
    _report(tmp_path, "v2s_d96_s11", 50.0)
    _report(tmp_path, "v2s_axial_s11", None)  # report without a score: missing, not dropped
    res = screen.promote(tmp_path, ["gate", "conn", "d96", "axial", "dw7"])
    st = {a: r.status for a, r in res.items()}
    assert st == {"gate": screen.Promotion.PROMOTED, "conn": screen.Promotion.DROPPED,
                  "d96": screen.Promotion.PROMOTED, "axial": screen.Promotion.MISSING,
                  "dw7": screen.Promotion.MISSING}
    assert res["dw7"].score is None and res["gate"].threshold == pytest.approx(49.15)


def test_promote_needs_all_base_seeds(tmp_path):
    for s in (11, 12):
        _report(tmp_path, f"v2s_base_s{s}", 49.0)
    with pytest.raises(FileNotFoundError, match="v2s_base_s13"):
        screen.promote(tmp_path, ["gate"])


def test_promote_cli_names(tmp_path, capsys):
    for s in (11, 12, 13):
        _report(tmp_path, f"v2s_base_s{s}", 49.0)
    _report(tmp_path, "v2s_gate_s11", 49.0)
    _report(tmp_path, "v2s_conn_s11", 40.0)
    assert screen.main(["promote", "--runs", str(tmp_path), "--arms", "gate,conn", "--names"]) == 0
    assert capsys.readouterr().out.strip() == "gate"


# --- smoke helpers ----------------------------------------------------------------------------------------

def test_probe_config_forces_largest_draw():
    p = screen.probe_config("progress")
    assert p["p_k6"] == 1.0 and p["progress"]["force"] == [0, 6]
    train.check_signals(p)
    assert "force" not in screen.probe_config("gate").get("progress", {})
    assert screen.probe_config("gate")["p_k6"] == 1.0


def test_probe_config_forces_random_k_to_kmax():
    """p_k6 = 1 has no effect on random_k (pick_weights returns before reading it): the probe must instead
    replace step_weights with kmax equal weights, the worst-case unroll length."""
    p = screen.probe_config("w5s_randk8")
    assert "random_k" not in p
    assert p["step_weights"] == p["step_weights_k6"] == [0.125] * 8
    train.check_signals(p)
    g, s = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    assert len(train.pick_weights(g, p, s)) == 8


def test_smoke_manifest_two_per_domain(tmp_path):
    rows = json.loads(screen.smoke_manifest(tmp_path / "m.json").read_text())
    assert len(rows) == 4 and sorted({r["domain"] for r in rows}) == ["rural", "urban"]


def _loss_log(run, values):
    run.mkdir(parents=True)
    log = [{"step": i, "k": 4, "loss": v} for i, v in enumerate(values)]
    (run / "loss_log.json").write_text(json.dumps(log))
    (run / "refiner_ema.safetensors").write_bytes(b"w")


def test_compare_logs_m5(tmp_path):
    _loss_log(tmp_path / "a", [1.0, 0.5])
    _loss_log(tmp_path / "b", [1.0, 0.5])
    _loss_log(tmp_path / "c", [1.0, 0.5000001])
    assert screen.compare_logs(tmp_path / "a", tmp_path / "b")["equal"] is True
    r = screen.compare_logs(tmp_path / "a", tmp_path / "c")
    assert r["equal"] is False and r["max_abs_diff"] == pytest.approx(1e-7)
    with pytest.raises(FileNotFoundError):
        screen.compare_logs(tmp_path / "a", tmp_path / "missing")


def test_smoke_check(tmp_path):
    run, probe = tmp_path / "r", tmp_path / "p"
    for d in (run, probe):
        d.mkdir()
        (d / "run.json").write_text(json.dumps({"metrics": {}, "peak_cuda_gib": 3.5}))
    assert screen.smoke_check(run, probe)["ok"] is False  # no eval report yet
    (run / "eval_smoke").mkdir()
    (run / "eval_smoke" / "report.json").write_text(json.dumps({"score": 12.0}))
    r = screen.smoke_check(run, probe)
    assert r["ok"] is True and r["peak_cuda_gib"] == 3.5 and r["probe_peak_cuda_gib"] == 3.5


# --- fix round 1 ------------------------------------------------------------------------------------------

def _base(runs, score=49.0):
    for s in (11, 12, 13):
        _report(runs, f"v2s_base_s{s}", score)


def test_promote_by_rule_for_placebo_and_readout(tmp_path):
    """Controller ruling (ii): placebo and readout arms always get s12/s13; the score status stays visible."""
    _base(tmp_path)  # threshold 48.75
    _report(tmp_path, "v2s_placebo_draw_s11", 40.0)
    _report(tmp_path, "v2s_gate_s11", 40.0)
    res = screen.promote(tmp_path, ["placebo_draw", "icnr", "gate"])
    assert res["placebo_draw"].status is screen.Promotion.PROMOTED_BY_RULE
    assert res["placebo_draw"].score_status is screen.Promotion.DROPPED
    assert res["icnr"].status is screen.Promotion.PROMOTED_BY_RULE  # s11 report missing
    assert res["icnr"].score_status is screen.Promotion.MISSING
    assert res["gate"].status is screen.Promotion.DROPPED


def test_promote_names_includes_rule_arms(tmp_path, capsys):
    _base(tmp_path)
    _report(tmp_path, "v2s_placebo_draw_s11", 40.0)
    _report(tmp_path, "v2s_gate_s11", 49.0)
    rc = screen.main(["promote", "--runs", str(tmp_path), "--arms", "gate,placebo_draw,icnr", "--names"])
    assert rc == 0 and capsys.readouterr().out.strip() == "gate,placebo_draw,icnr"


def test_promote_names_fails_on_missing_or_empty(tmp_path, capsys):
    _base(tmp_path)
    _report(tmp_path, "v2s_gate_s11", 40.0)
    assert screen.main(["promote", "--runs", str(tmp_path), "--arms", "gate,conn", "--names"]) != 0  # conn
    assert capsys.readouterr().out.strip() == ""  # nothing a $(...) could expand into a manifest
    assert screen.main(["promote", "--runs", str(tmp_path), "--arms", "gate", "--names"]) != 0  # empty
    assert capsys.readouterr().out.strip() == ""


@pytest.mark.parametrize("cmd", [["manifest", "--seeds", "11", "--tag", "x"], ["promote"], ["list-arms"]])
def test_explicit_empty_arms_refused(cmd):
    with pytest.raises(SystemExit) as e:
        screen.main([*cmd, "--arms", ""])
    assert e.value.code != 0


def test_duplicates_refused(tmp_path):
    screen.make_configs(tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        screen.manifest_rows(tmp_path, seeds=[11], arms=["gate", "gate"])
    with pytest.raises(ValueError, match="duplicate"):
        screen.manifest_rows(tmp_path, seeds=[11, 11], arms=["gate"])


def test_m5_gates_on_weights_too(tmp_path):
    _loss_log(tmp_path / "a", [1.0, 0.5])
    _loss_log(tmp_path / "b", [1.0, 0.5])
    (tmp_path / "b" / "refiner_ema.safetensors").write_bytes(b"other")
    r = screen.compare_logs(tmp_path / "a", tmp_path / "b")
    assert r["equal"] is True and r["weights_equal"] is False and r["ok"] is False
    assert screen.main(["compare-logs", str(tmp_path / "a"), str(tmp_path / "b")]) == 1


def test_task_line_refuses_other_head(tmp_path):
    screen.make_configs(tmp_path / "cfg")
    rows = screen.manifest_rows(tmp_path / "cfg", seeds=[11], arms=["gate"])
    m = screen.write_manifest(tmp_path / "m.tsv", rows, head="a" * 40)
    assert screen.task_line(m, 1, head="a" * 40)["arm"] == "gate"
    with pytest.raises(ValueError, match="HEAD"):
        screen.task_line(m, 1, head="b" * 40)
    assert screen.write_manifest(tmp_path / "n.tsv", rows).read_text().startswith(
        f"#git_head={screen.git_head()}\n")


def test_screen_run_qsub_keeps_no_probabilities():
    # F1: ~15 GB per run at run_eval's default --keep-probs 0,1,4; the screen reads only pred_*/masks
    text = (screen.REPO / "scripts" / "qsub" / "screen_run.qsub").read_text()
    call = text.split("scripts/run_eval.py")[1].split("else")[0]
    assert '--keep-probs ""' in call
    from scripts import run_eval
    assert run_eval.parse_ks("") == ()  # empty means keep none


# --- wave 2: leave-one-out from kitchen (plan 2026-10-28-wave2-loo) --------------------------------------

def test_wave2_arms_are_kitchen_with_one_change():
    k = screen.make_config("kitchen")
    assert set(screen.WAVE2) == set(screen.KINDS2) and len(screen.WAVE2) == 11
    assert not set(screen.WAVE2) & set(screen.ARMS)
    drops = {"k_nosmooth": ("v2", "smooth"), "k_nogate": ("v2", "gate"), "k_nomixffn": ("v2", "ffn"),
             "k_nolocal": ("v2", "local"), "k_noy0noise": ("y0_noise",), "k_noprogress": ("progress",),
             "k_noedge": ("edge_w",), "k_noorient": ("aux",)}
    for arm, path in drops.items():
        cfg = screen.make_config(arm)
        assert screen.KINDS2[arm] == "loo"
        want = json.loads(json.dumps(k))
        node = want
        for p in path[:-1]:
            node = node[p]
        del node[path[-1]]
        want["name"] = f"v2s_{arm}"
        assert cfg == want, arm
    s = screen.make_config("k_strip")
    assert s["v2"]["local"] == "strip" and screen.KINDS2["k_strip"] == "swap"
    assert {**s, "v2": {**s["v2"], "local": "dw7"}, "name": "v2s_kitchen"} == k
    p = screen.make_config("k_placebo")
    assert p["placebo_draw"] is True and screen.KINDS2["k_placebo"] == "placebo"


def test_wave2_not_in_default_selection_but_selectable(tmp_path):
    assert screen._select() == list(screen.ARMS)
    assert screen._select(["k_nogate", "kitchen"]) == ["k_nogate", "kitchen"]
    screen.make_configs(tmp_path, arms=list(screen.WAVE2))
    rows = screen.manifest_rows(tmp_path, [11], arms=list(screen.WAVE2))
    assert [r["run"] for r in rows][:2] == ["v2s_k_nosmooth_s11", "v2s_k_nogate_s11"] and len(rows) == 11
    assert {r["variant"] for r in rows} == {"v2"}


def test_list_arms_wave2(capsys):
    assert screen.main(["list-arms", "--wave", "2"]) == 0
    assert capsys.readouterr().out.split() == list(screen.WAVE2)


def test_wave2_final_recipe_is_kitchen_minus_gate_and_edge():
    """D018 amendment 2 outcome (2026-10-29): gate and edge loss removable, the rest kept, dw7 stays."""
    k, f = screen.make_config("kitchen"), screen.make_config("k_final")
    assert screen.KINDS2["k_final"] == "final"
    assert "gate" not in f["v2"] and "edge_w" not in f
    del k["v2"]["gate"], k["edge_w"]
    assert {**f, "name": "v2s_kitchen"} == k


# --- wave 3: the reference recipe with one change each (plan 2026-10-28-wave3, D021) ----------------------

def _flat(d, prefix=()):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, (*prefix, k)))
        else:
            out[(*prefix, k)] = v
    return out


def _changed(cfg, ref):
    """{leaf path: value in cfg} for every leaf of cfg that is absent from ref or differs; ref-only leaves are
    reported as None, so a dropped key shows up."""
    a, b = _flat({k: v for k, v in cfg.items() if k not in ("name", "variant")}), \
        _flat({k: v for k, v in ref.items() if k not in ("name", "variant")})
    return {**{p: v for p, v in a.items() if b.get(p, object()) != v}, **{p: None for p in b if p not in a}}


# arm -> the leaves that differ from the reference (identification arms: from v1, see test below)
W3_CHANGE = {
    "w3_gridflip": {("grid_flip", "p"): 0.5},
    "w3_gridd4": {("grid_flip", "p"): 0.5, ("grid_flip", "group"): "d4"},
    "w3_flipcache": {("flip_cache", "p"): 0.5},
    "w3_rotcache": {("rot_cache", "p"): 0.5},
    "w3_featmask": {("feat_mask", "p"): 0.5},
    "w3_y0strong": {("y0_noise", "p"): 0.8, ("y0_noise", "erase_px"): [48, 192],
                    ("y0_noise", "gap_px"): [6, 24], ("y0_noise", "blob_px"): [24, 96],
                    ("y0_noise", "width"): [6, 18]},
    "w3_subsetroad": {("answer_subset", "pmax"): 0.5, ("answer_subset", "mode"): "road"},
    "w3_znoise": {("state_noise", "p"): 0.5, ("state_noise", "sigma"): 0.5},
    "w3_resid": {("resid_focus", "lam"): 1.0},
    "w3_stress50": {("stress_fraction",): 0.5},
    "w3_conn": {("aux", "conn_w"): 0.5},
    "w3_dirfield": {("aux", "dir_w"): 0.5},
    "w3_skelrecall": {("skel_recall_w",): 0.5},
    "w3_skeltok": {("v2", "ytok"): "skel"},
    "w3_cldice07": {("loss_weights",): [1.0, 1.0, 0.7]},
    "w3_icnr": {("v2", "readout"): "icnr"},
    "w3_convex": {("v2", "readout"): "convex"},
    "w3_twostage": {("v2", "readout"): "twostage"},
    "w3_smooth5": {("v2", "smooth_k"): 5},
    "w3_depth1": {("model", "depth"): 1},
    "w3_noglobal": {("model", "n_global"): 0},
    "w3_d96": {("model", "d"): 96},
    "w3_window4": {("model", "window"): 4},
    "w3_axial": {("v2", "axial"): True},
    "w3_d256": {("model", "d"): 256, ("model", "heads"): 8},
    "w3_depth6": {("model", "depth"): 6},
    "w3_global16": {("model", "n_global"): 16},
    "w3_big": {("model", "d"): 256, ("model", "heads"): 8, ("model", "depth"): 6, ("model", "n_global"): 16,
               ("v2", "axial"): True, ("grad_accum",): 2},
    "w3_placebo_draw": {("placebo_draw",): True},
    "w3_placebo_param": {("v2", "placebo_param"): True},
}


def test_wave3_counts_and_kinds():
    assert screen.W3_REF == "k_final"
    assert len(screen.WAVE3) == 32 and set(screen.WAVE3) == set(screen.KINDS3)
    assert not set(screen.WAVE3) & (set(screen.ARMS) | set(screen.WAVE2))
    assert all(a.startswith("w3_") for a in screen.WAVE3)
    by_kind = {}
    for a, k in screen.KINDS3.items():
        by_kind.setdefault(k, set()).add(a)
    counts = {k: len(v) for k, v in by_kind.items()}
    assert counts == {"addition": 20, "readout": 4, "simplify": 4, "ident": 2, "placebo": 2}
    assert by_kind["simplify"] == {"w3_depth1", "w3_noglobal", "w3_d96", "w3_window4"}
    assert by_kind["readout"] == {"w3_icnr", "w3_convex", "w3_twostage", "w3_smooth5"}
    assert by_kind["ident"] == {"w3_ktrain", "w3_karch"}
    assert by_kind["placebo"] == {"w3_placebo_draw", "w3_placebo_param"}


def test_wave3_arms_differ_from_the_reference_in_exactly_the_stated_keys():
    ref = screen.make_config(screen.W3_REF)
    assert set(W3_CHANGE) | {"w3_ktrain", "w3_karch"} == set(screen.WAVE3)  # edge10 absent for k_final
    for arm, want in W3_CHANGE.items():
        assert _changed(screen.make_config(arm), ref) == want, arm


def test_wave3_reference_parts_are_kept():
    """conn / dirfield keep the reference's orient_w; smooth5 keeps its smoother (smooth_k needs smooth)."""
    ref = screen.make_config(screen.W3_REF)
    assert ref["aux"]["orient_w"] == 0.5
    for arm in ("w3_conn", "w3_dirfield"):
        assert screen.make_config(arm)["aux"]["orient_w"] == ref["aux"]["orient_w"], arm
    assert screen.make_config("w3_smooth5")["v2"]["smooth"] is True


def test_wave3_identification_pair_is_relative_to_v1():
    k = screen.make_config("kitchen")
    train_only = screen.make_config("w3_ktrain")
    assert train_only["variant"] == "looped" and "v2" not in train_only and "model" in train_only
    assert _changed(train_only, V1) == {
        ("y0_noise", "p"): 0.5, ("progress", "m"): 6, ("progress", "alpha"): 0.5, ("edge_w",): 30.0,
        ("aux", "orient_w"): 0.5, ("aux", "conn_w"): 0.0}
    arch = screen.make_config("w3_karch")
    assert arch["variant"] == "v2" and arch["v2"] == k["v2"]
    assert _changed(arch, V1) == {("v2", "smooth"): True, ("v2", "gate"): True, ("v2", "ffn"): "mixffn",
                                  ("v2", "local"): "dw7"}


def test_wave3_edge10_only_when_the_reference_keeps_the_edge_loss():
    assert "w3_edge10" not in screen.WAVE3  # k_final has no edge loss
    arms, kinds = screen.build_wave3("kitchen")
    assert len(arms) == 33 and kinds["w3_edge10"] == "readout"
    cfg = screen._merge(V1, arms["w3_edge10"])
    assert _changed(cfg, screen._merge(V1, screen.ARMS["kitchen"])) == {("edge_w",): 10.0}
    assert len(screen.build_wave3("k_final")[0]) == 32


def test_every_wave3_config_builds_and_validates():
    for arm in screen.WAVE3:
        cfg = screen.make_config(arm)
        assert cfg["name"] == f"v2s_{arm}"
        V2Options.from_dict(cfg.get("v2", {}))
        train.check_signals(cfg)
        assert set(cfg) - NON_TRAINING <= train.CONFIG_KEYS, arm
        if cfg["variant"] == "v2":  # the model of every v2 arm builds on CPU
            model = unrolled.builder(cfg, ae.CHANNELS)()
            assert sum(p.numel() for p in model.core.parameters()) > 0, arm


def test_wave3_not_in_default_selection_but_selectable(tmp_path, capsys):
    assert screen._select() == list(screen.ARMS)
    paths = screen.make_configs(tmp_path, arms=list(screen.WAVE3))
    assert len(paths) == 32
    rows = screen.manifest_rows(tmp_path, [11], arms=list(screen.WAVE3))
    assert [r["run"] for r in rows][:2] == ["v2s_w3_gridflip_s11", "v2s_w3_gridd4_s11"] and len(rows) == 32
    assert screen.main(["list-arms", "--wave", "3"]) == 0
    assert capsys.readouterr().out.split() == list(screen.WAVE3)
    out = tmp_path / "cli"
    assert screen.main(["make-configs", "--wave", "3", "--out", str(out)]) == 0
    assert len(list(out.glob("w3_*.json"))) == 32


def _ref(runs, scores=(50.0, 49.0, 48.0)):
    for s, sc in zip((11, 12, 13), scores, strict=True):
        _report(runs, f"v2s_{screen.W3_REF}_s{s}", sc)


def test_promote_wave3_threshold_and_rule_kinds(tmp_path):
    _ref(tmp_path)  # mean 49.0 -> threshold 48.75
    for arm, sc in (("w3_gridflip", 48.75), ("w3_gridd4", 48.7), ("w3_icnr", 10.0), ("w3_ktrain", 10.0),
                    ("w3_placebo_draw", 10.0)):
        _report(tmp_path, f"v2s_{arm}_s11", sc)
    res = screen.promote(tmp_path, wave=3)
    assert list(res) == list(screen.WAVE3) and res["w3_gridflip"].threshold == 48.75
    assert res["w3_gridflip"].status is screen.Promotion.PROMOTED  # equal to the threshold
    assert res["w3_gridd4"].status is screen.Promotion.DROPPED
    assert res["w3_featmask"].status is screen.Promotion.MISSING
    for arm in ("w3_icnr", "w3_ktrain", "w3_placebo_draw", "w3_karch"):  # readout, ident, placebo: always
        assert res[arm].status is screen.Promotion.PROMOTED_BY_RULE, arm
    assert res["w3_icnr"].score_status is screen.Promotion.DROPPED


def test_promote_wave3_needs_all_reference_seeds(tmp_path):
    _report(tmp_path, f"v2s_{screen.W3_REF}_s11", 50.0)
    _report(tmp_path, f"v2s_{screen.W3_REF}_s12", 49.0)
    _report(tmp_path, "v2s_base_s13", 48.0)  # base is not the wave-3 reference
    with pytest.raises(FileNotFoundError, match=f"v2s_{screen.W3_REF}_s13"):
        screen.promote(tmp_path, wave=3)


def test_promote_wave3_cli_names(tmp_path, capsys):
    _ref(tmp_path)
    _report(tmp_path, "v2s_w3_gridflip_s11", 49.0)
    _report(tmp_path, "v2s_w3_gridd4_s11", 40.0)
    arms = "w3_gridflip,w3_gridd4,w3_icnr"
    assert screen.main(["promote", "--runs", str(tmp_path), "--wave", "3", "--arms", arms, "--names"]) == 0
    assert capsys.readouterr().out.strip() == "w3_gridflip,w3_icnr"


# --- wave 4: the best wave-3 arm (w3_gridd4) with one change each (owner 2026-11-02) -----------------------
def test_wave4_arms_are_the_reference_with_one_change():
    ref = screen.WAVE3[screen.W4_REF]
    assert screen.W4_REF == "w3_gridd4" and set(screen.WAVE4) == set(screen.KINDS4)
    assert not set(screen.WAVE4) & (set(screen.ARMS) | set(screen.WAVE2) | set(screen.WAVE3))
    w = screen.WAVE4["w4_window4"]
    assert w["model"]["window"] == 4 and w["grid_flip"] == {"p": 0.5, "group": "d4"}
    assert {k: v for k, v in w.items() if k != "model"} == {k: v for k, v in ref.items() if k != "model"}
    assert screen.WAVE4["w4_placebo_draw"] == {**ref, "placebo_draw": True}
    assert {a: k for a, k in screen.KINDS4.items() if not a.startswith("w4s_")} == {
        "w4_window4": "addition", "w4_placebo_draw": "placebo", "w4_placebo_param": "placebo",
        "w4_enrich": "addition", "w4_rgb": "addition", "w4_rgb_window4": "addition",
        "w4_rgb_stepcount": "addition", "w4_rgb_window4_stepcount": "addition",
        "w4_rgb_enrich_color": "addition", "w4_rgb_enrich_color_stepcount": "addition",
        "w4_rgb_placebo_draw": "rgb_placebo",
        "w4_rgb_placebo_param": "rgb_placebo",
        "w4_rgb_e60": "diagnostic", "w4_rgb_enrich_color_e60": "diagnostic",  # T9, owner 2026-11-06
        "w4_rgb_enrich_color_e60s45": "diagnostic",  # CV epoch choice, owner 2026-11-07
        "w4_rgb_enrich_color_e60s33": "diagnostic",  # final all-data model, owner 2026-11-09
        "w4_rgb_enrich_color_window4": "addition",  # window-4 re-test, owner 2026-11-11
        "w4_rgb_enrich_color_e30s15": "diagnostic", "w4_rgb_enrich_color_e30s22": "diagnostic",  # F2
        "x2r_dup": "diagnostic", "x2r_gridmirror": "diagnostic",  # two copies on the real recipe
        "x4r_combo": "diagnostic",  # four copies, 15 epochs
        **{f"x2_{name}": "diagnostic" for name, _, _ in screen.X2_ARMS}}  # two copies, owner 2026-11-06


def test_wave4_short_controls_differ_from_full_only_in_epochs():
    assert screen.W4_SHORT_EPOCHS == 10
    for short, full in (("w4s_placebo_draw", "w4_placebo_draw"), ("w4s_placebo_param", "w4_placebo_param")):
        assert screen.WAVE4[short] == {**screen.WAVE4[full], "epochs": 10}
    assert screen.WAVE4["w4s_ref"] == {**screen.WAVE3[screen.W4_REF], "epochs": 10}
    assert screen.make_config("w4s_ref")["epochs"] == 10
    assert screen.make_config("w4_window4")["epochs"] == 30


def test_wave4_configs_and_manifest(tmp_path, capsys):
    assert screen.main(["list-arms", "--wave", "4"]) == 0
    assert capsys.readouterr().out.split() == list(screen.WAVE4)
    paths = screen.make_configs(tmp_path, arms=list(screen.WAVE4))
    assert len(paths) == len(screen.WAVE4) == 39
    rows = screen.manifest_rows(tmp_path, [11, 12, 13], arms=list(screen.WAVE4))
    assert len(rows) == 3 * len(screen.WAVE4)


def test_wave4_enrich_arms_replace_grid_flip():
    ref = screen.WAVE3[screen.W4_REF]
    for arm, epochs in (("w4s_enrich", 10), ("w4_enrich", None)):
        cfg = screen.WAVE4[arm]
        assert "grid_flip" not in cfg and cfg["enrich"] == screen.W4_ENRICH
        rest = {k: v for k, v in cfg.items() if k not in ("enrich", "epochs")}
        assert rest == {k: v for k, v in ref.items() if k != "grid_flip"}
        assert cfg.get("epochs") == epochs
        screen.make_config(arm)  # check_signals accepts it


def test_wave4_rgb_arms_are_the_reference_plus_rgb_readout():
    ref = screen.WAVE3[screen.W4_REF]
    want = {**ref, "v2": {**ref["v2"], "rgb_readout": True}}
    assert screen.WAVE4["w4_rgb"] == want
    assert screen.WAVE4["w4s_rgb"] == {**want, "epochs": screen.W4_SHORT_EPOCHS}
    assert screen.KINDS4["w4s_rgb"] == "short_addition"
    cfg = screen.make_config("w4s_rgb")
    assert cfg["variant"] == "v2" and cfg["epochs"] == 10 and train.needs_rgb(cfg)
    assert not train.needs_rgb(screen.make_config("w4s_ref"))



def test_wave4_rgb_enrich_color_keeps_grid_flips():
    cfg = screen.make_config("w4_rgb_enrich_color")
    assert cfg["grid_flip"] == {"p": 0.5, "group": "d4"}
    assert cfg["enrich"] == {**screen.W4_ENRICH, "d4": False}
    assert cfg["v2"]["rgb_readout"] is True and cfg["epochs"] == 30


def test_wave4_rgb_placebos_are_rgb_base_with_the_placebo_change_and_not_pooled_with_placebo_kind():
    ref = screen.WAVE3[screen.W4_REF]
    rgb = {**ref["v2"], "rgb_readout": True}
    assert screen.WAVE4["w4_rgb_placebo_draw"] == {**ref, "v2": rgb, "placebo_draw": True}
    assert screen.WAVE4["w4_rgb_placebo_param"] == {**ref, "v2": {**rgb, "placebo_param": True}}
    for arm in ("w4_rgb_placebo_draw", "w4_rgb_placebo_param"):
        assert screen.KINDS4[arm] == "rgb_placebo" != "placebo"
        assert screen.make_config(arm)["epochs"] == 30
        assert screen.ALL_KINDS[arm] in screen.RULE_KINDS  # promoted to s12/s13 like the other placebos


def test_wave4_enrich_half_is_half_strength_short():
    cfg = screen.WAVE4["w4s_enrich_half"]
    assert cfg["enrich"] == {k: v / 2 for k, v in screen.W4_ENRICH.items()} and cfg["epochs"] == 10
    assert {k: v for k, v in cfg.items() if k != "enrich"} == {
        k: v for k, v in screen.WAVE4["w4s_enrich"].items() if k != "enrich"}
    screen.make_config("w4s_enrich_half")


def test_wave4_enrich_color_keeps_grid_flip_and_turns_pixel_d4_off():
    ref = screen.WAVE3[screen.W4_REF]
    cfg = screen.WAVE4["w4s_enrich_color"]
    assert cfg["grid_flip"] == ref["grid_flip"] and cfg["epochs"] == 10
    assert cfg["enrich"] == {**screen.W4_ENRICH, "d4": False}
    assert {k: v for k, v in cfg.items() if k not in ("enrich", "epochs")} == ref
    assert screen.KINDS4["w4s_enrich_color"] == "short_addition"
    assert screen.make_config("w4s_enrich_color")["enrich"]["d4"] is False


def test_wave4_mirror_arms_put_pixel_mirrors_before_the_encoder():
    ref = screen.WAVE3[screen.W4_REF]
    enr = {**screen.W4_ENRICH, "d4": "mirrors"}
    only, both = screen.WAVE4["w4s_enrich_mirror"], screen.WAVE4["w4s_enrich_mirror_grid"]
    assert only["epochs"] == both["epochs"] == 10
    assert only["enrich"] == both["enrich"] == enr
    assert "grid_flip" not in only and both["grid_flip"] == ref["grid_flip"]
    assert {k: v for k, v in only.items() if k not in ("enrich", "epochs")} == {
        k: v for k, v in ref.items() if k != "grid_flip"}
    assert {k: v for k, v in both.items() if k not in ("enrich", "epochs")} == ref
    assert screen.KINDS4["w4s_enrich_mirror"] == screen.KINDS4["w4s_enrich_mirror_grid"] == "short_addition"
    screen.make_config("w4s_enrich_mirror")
    screen.make_config("w4s_enrich_mirror_grid")


def test_x2_arms_add_one_copy_to_the_short_base_without_grid_flip():
    ref = screen.WAVE3[screen.W4_REF]
    want = {"dup": ("none", False), "color": ("none", True), "mirror": ("mirror", False),
            "rotate": ("rotate", False), "mirror_color": ("mirror", True), "rotate_color": ("rotate", True),
            "gridmirror": ("grid_mirror", False)}
    for name, (geometry, colour) in want.items():
        cfg = screen.make_config(f"x2_{name}")
        assert screen.KINDS4[f"x2_{name}"] == "diagnostic"
        assert cfg["copies"] == {"n": 2, "geometry": geometry, "colour": colour}
        assert cfg["enrich"] == {**screen.W4_ENRICH, "d4": False} and cfg["epochs"] == 10
        assert "grid_flip" not in cfg
        over = screen.WAVE4[f"x2_{name}"]
        rest = {k: v for k, v in over.items() if k not in ("enrich", "copies", "epochs")}
        assert rest == {k: v for k, v in ref.items() if k != "grid_flip"}
    assert {a for a in screen.WAVE4 if a.startswith("x2_")} == {f"x2_{n}" for n in want}


def test_wave4_rgb_combination_arms_carry_the_intended_options():
    ref = screen.WAVE3[screen.W4_REF]
    # the base lacks both changes
    assert ref.get("model", {}).get("window") != 4 and not ref["v2"].get("step_count")
    for arm, window4, steps in (("w4_rgb_window4", True, False), ("w4_rgb_stepcount", False, True),
                                ("w4_rgb_window4_stepcount", True, True)):
        cfg = screen.make_config(arm)
        assert screen.KINDS4[arm] == "addition" and cfg["epochs"] == 30
        assert cfg["v2"]["rgb_readout"] is True and train.needs_rgb(cfg)
        assert bool(cfg["v2"].get("step_count")) is steps
        assert (cfg["model"].get("window") == 4) is window4
        assert cfg["grid_flip"] == ref["grid_flip"]


# --- W-loop (D037): w4_rgb with one change each, 10-epoch short screen -------------------------------------
def test_wave5_arms_are_the_rgb_base_with_one_change():
    ref = screen.WAVE4[screen.W5_REF]
    assert screen.W5_REF == "w4_rgb" and set(screen.WAVE5) == set(screen.KINDS5)
    assert not set(screen.WAVE5) & (set(screen.ARMS) | set(screen.WAVE2) | set(screen.WAVE3)
                                    | set(screen.WAVE4))
    assert screen.WAVE5["w5s_ref"] == {**ref, "epochs": 10}
    assert screen.WAVE5["w5s_placebo_draw"] == {**ref, "placebo_draw": True, "epochs": 10}
    assert screen.WAVE5["w5s_placebo_param"] == {**ref, "v2": {**ref["v2"], "placebo_param": True},
                                                 "epochs": 10}
    assert screen.KINDS5 == {"w5s_ref": "short_control", "w5s_placebo_draw": "short_control",
                             "w5s_placebo_param": "short_control", "w5s_deltagate": "short_addition",
                             "w5s_randk8": "short_addition", "w5s_cldice2": "short_addition"}


def test_wave5_arms_carry_exactly_their_one_change():
    ref = screen.WAVE4[screen.W5_REF]
    gate = screen.WAVE5["w5s_deltagate"]
    assert gate["v2"] == {**ref["v2"], "delta_gate": True} and gate["epochs"] == 10
    assert {k: v for k, v in gate.items() if k not in ("v2", "epochs")} == \
        {k: v for k, v in ref.items() if k not in ("v2", "epochs")}
    randk = screen.WAVE5["w5s_randk8"]
    assert randk["random_k"] == {"kmax": 8} and randk["p_k6"] == 0.0 and randk["epochs"] == 10
    # measured 39.3 GiB at grad_accum 1 (smoke 8541124), over the 32 GiB target
    assert randk["grad_accum"] == 2
    assert randk["v2"] == ref["v2"]
    cldice = screen.WAVE5["w5s_cldice2"]
    assert cldice["cldice_from_step"] == 2 and cldice["epochs"] == 10
    assert cldice["v2"] == ref["v2"]


def test_wave5_configs_are_10_epoch_rgb_base_and_validate():
    for arm in screen.WAVE5:
        cfg = screen.make_config(arm)
        assert cfg["epochs"] == 10
        assert cfg["v2"]["rgb_readout"] is True and train.needs_rgb(cfg)
        assert cfg["grid_flip"] == screen.WAVE4[screen.W5_REF]["grid_flip"]  # unchanged from the RGB base


def test_wave5_list_arms(capsys):
    assert screen.main(["list-arms", "--wave", "5"]) == 0
    assert capsys.readouterr().out.split() == list(screen.WAVE5)


def test_x2r_arms_double_the_real_recipe_with_a_colour_copy_and_validate_every_epoch():
    base = screen.WAVE4["w4_rgb_enrich_color"]
    for arm, geometry in (("x2r_dup", "none"), ("x2r_gridmirror", "grid_mirror")):
        cfg = screen.make_config(arm)  # make_config runs train.check_signals
        assert screen.KINDS4[arm] == "diagnostic"
        assert cfg["copies"] == {"n": 2, "geometry": geometry, "colour": True}
        assert cfg["val_every"] == 1 and cfg["epochs"] == 30
        assert "grid_flip" not in cfg and "grid_flip" in base
        rest = {k: v for k, v in screen.WAVE4[arm].items() if k not in ("copies", "val_every", "grid_flip")}
        assert rest == {k: v for k, v in base.items() if k != "grid_flip"}


def test_x4r_combo_is_x2r_gridmirror_with_four_listed_copies_and_15_epochs():
    cfg = screen.make_config("x4r_combo")  # make_config runs train.check_signals
    assert screen.KINDS4["x4r_combo"] == "diagnostic"
    assert cfg["copies"] == {"n": 4, "geometry": ["grid_mirror", "rotate", "mirror"], "colour": [True] * 3}
    assert cfg["epochs"] == 15
    differing = {k for k in {**screen.WAVE4["x2r_gridmirror"], **screen.WAVE4["x4r_combo"]}
                 if screen.WAVE4["x2r_gridmirror"].get(k) != screen.WAVE4["x4r_combo"].get(k)}
    assert differing == {"copies", "epochs"}
