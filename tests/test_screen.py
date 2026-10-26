import json

import pytest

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
    ("edgeloss", ("edge_w",), 10), ("kitchen", ("edge_w",), 10),  # controller ruling (D7), not 1.0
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
    screen.main(["promote", "--runs", str(tmp_path), "--arms", "gate,conn,dw7", "--names"])
    assert capsys.readouterr().out.strip() == "gate"


# --- smoke helpers ----------------------------------------------------------------------------------------

def test_probe_config_forces_largest_draw():
    p = screen.probe_config("progress")
    assert p["p_k6"] == 1.0 and p["progress"]["force"] == [0, 6]
    train.check_signals(p)
    assert "force" not in screen.probe_config("gate").get("progress", {})
    assert screen.probe_config("gate")["p_k6"] == 1.0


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
