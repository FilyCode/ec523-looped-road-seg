"""T10 CV runner (scripts/screen.py): candidate arms -> per-round configs, fold manifests, per-fold eval
baselines, CV manifest rows read by screen_run.qsub."""
import json
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from roadseg import active_encoder as ae
from roadseg import data
from roadseg.encoders import dinov2
from scripts import screen

SPLIT = data.REPO / "splits" / "roadseg_v1.csv"


def test_stepcount_candidate_is_rgb_enrich_color_plus_step_count():
    base, arm = screen.WAVE4["w4_rgb_enrich_color"], screen.WAVE4["w4_rgb_enrich_color_stepcount"]
    assert {k: v for k, v in arm.items() if k != "v2"} == {k: v for k, v in base.items() if k != "v2"}
    assert arm["v2"] == {**base["v2"], "step_count": True} and base["v2"].get("step_count") is not True
    assert screen.KINDS4["w4_rgb_enrich_color_stepcount"] == "addition"
    cfg = screen.make_config("w4_rgb_enrich_color_stepcount")
    assert cfg["v2"]["rgb_readout"] is True and cfg["enrich"]["d4"] is False and cfg["epochs"] == 30


def test_cv_candidates_are_the_owner_three():
    assert screen.CV_ARMS == ("w4_rgb", "w4_rgb_enrich_color", "w4_rgb_enrich_color_stepcount")
    assert screen.CV_SEED == 11 and screen.CV_SCHEME == "cv5_v1"


@pytest.mark.parametrize("cv_round", [0, 4, "final"])
def test_cv_config_is_the_arm_config_plus_the_cv_keys(cv_round):
    cfg = screen.make_cv_config("w4_rgb", cv_round)
    assert cfg["fold_scheme"] == "cv5_v1" and cfg["cv_round"] == cv_round
    assert cfg["name"] == ("cv5_w4_rgb_final" if cv_round == "final" else f"cv5_w4_rgb_r{cv_round}")
    rest = {k: v for k, v in cfg.items() if k not in ("fold_scheme", "cv_round", "name")}
    assert rest == {k: v for k, v in screen.make_config("w4_rgb").items() if k != "name"}


@pytest.mark.parametrize("bad", [5, -1, True, "3"])
def test_cv_config_refuses_a_round_outside_the_scheme(bad):
    with pytest.raises(ValueError, match="cv_round"):
        screen.make_cv_config("w4_rgb", bad)


@pytest.fixture
def tr(monkeypatch):
    monkeypatch.syspath_prepend(str(data.REPO / "scripts"))
    monkeypatch.delitem(sys.modules, "train_refiner", raising=False)
    import train_refiner
    return train_refiner


@pytest.fixture(scope="module")
def tiles():
    return data.read_split(SPLIT)


@pytest.mark.parametrize("k", range(5))
def test_scored_fold_is_the_fold_manifest_and_never_a_training_tile(tr, tiles, k):
    """train_refiner's training set for the round-k config and the round-k eval manifest are disjoint and
    together cover all 4191 labelled tiles."""
    train_ids = {data.tile_id(t) for t in tr.training_tiles(screen.make_cv_config("w4_rgb", k), tiles)}
    scored = [r["id"] for r in screen.cv_fold_rows(k, tiles)]
    assert len(tiles) == 4191 and len(set(scored)) == len(scored) > 800
    assert not train_ids & set(scored)
    assert train_ids | set(scored) == {data.tile_id(t) for t in tiles}
    assert {t.split for t in tiles if data.tile_id(t) in set(scored)} == {"train", "dev", "holdout"}


def test_final_config_trains_on_every_labelled_tile(tr, tiles):
    assert len(tr.training_tiles(screen.make_cv_config("w4_rgb", "final"), tiles)) == 4191


def test_committed_fold_manifests_are_current(tiles):
    for k in range(5):
        path = screen.cv_fold_manifest_path(k)
        assert path.read_text() == screen.cv_fold_text(k, tiles), f"{path} is stale: rerun cv-fold-manifests"
        assert "holdout" not in path.name  # run_eval refuses manifest names with "holdout" (KL-122)


def _cv_setup(tmp_path, arms=("w4_rgb",), rounds=(0, 1)):
    screen.make_cv_configs(tmp_path / "cfg", arms, rounds)
    return screen.cv_manifest_rows(tmp_path / "cfg", arms, rounds)


def test_cv_manifest_rows_round_major_with_eval_manifest(tmp_path):
    rows = _cv_setup(tmp_path, ("w4_rgb", "w4_rgb_enrich_color"), (0, 1))
    assert [(r["arm"], r["cv_round"]) for r in rows] == [("w4_rgb", 0), ("w4_rgb_enrich_color", 0),
                                                         ("w4_rgb", 1), ("w4_rgb_enrich_color", 1)]
    assert {r["seed"] for r in rows} == {11} and rows[2]["run"] == "cv5_w4_rgb_r1"
    assert rows[2]["eval_manifest"] == "splits/manifests/cv5_v1_fold1.json"
    assert rows[2]["eval_manifest_sha256"] == data.sha256(screen.cv_fold_manifest_path(1))


def test_cv_manifest_refuses_final_and_stale_config(tmp_path):
    screen.make_cv_configs(tmp_path / "cfg", ["w4_rgb"], ["final", 0])
    with pytest.raises(ValueError, match="final.*no eval"):
        screen.cv_manifest_rows(tmp_path / "cfg", ["w4_rgb"], ["final"])
    (tmp_path / "cfg" / "cv5_w4_rgb_r0.json").write_text("{}")
    with pytest.raises(ValueError, match="missing or stale"):
        screen.cv_manifest_rows(tmp_path / "cfg", ["w4_rgb"], [0])


def test_cv_manifest_refuses_a_fold_manifest_that_differs_from_the_fold_file(tmp_path, monkeypatch):
    screen.make_cv_configs(tmp_path / "cfg", ["w4_rgb"], [1])
    stale = tmp_path / "fold1.json"
    stale.write_text(screen.cv_fold_manifest_path(0).read_text())  # fold 0's rows under fold 1's name
    monkeypatch.setattr(screen, "cv_fold_manifest_path", lambda k: stale)
    with pytest.raises(ValueError, match="differs from the fold file"):
        screen.cv_manifest_rows(tmp_path / "cfg", ["w4_rgb"], [1])


def test_task_line_reads_cv_rows_and_screen_rows(tmp_path):
    rows = _cv_setup(tmp_path)
    m = screen.write_manifest(tmp_path / "cv.tsv", rows, head="a" * 40, cols=screen.CV_MANIFEST_COLS)
    r = screen.task_line(m, 2, head="a" * 40)
    assert (r["run"], r["cv_round"], r["eval_name"]) == ("cv5_w4_rgb_r1", 1, "eval_cv")
    assert r["eval_manifest"] == "splits/manifests/cv5_v1_fold1.json"
    screen.make_configs(tmp_path / "scfg", ["gate"])
    s = screen.write_manifest(tmp_path / "s.tsv", screen.manifest_rows(tmp_path / "scfg", [11], ["gate"]),
                              head="a" * 40)
    r = screen.task_line(s, 1, head="a" * 40)
    assert (r["cv_round"], r["eval_manifest"], r["eval_name"]) == (None, "splits/manifests/dev.json",
                                                                   "eval_dev")


def test_task_line_refuses_a_changed_eval_manifest(tmp_path):
    rows = _cv_setup(tmp_path, rounds=(0,))
    rows[0]["eval_manifest_sha256"] = "0" * 64
    m = screen.write_manifest(tmp_path / "cv.tsv", rows, head="a" * 40, cols=screen.CV_MANIFEST_COLS)
    with pytest.raises(ValueError, match="eval manifest sha256 mismatch"):
        screen.task_line(m, 1, head="a" * 40)


def test_task_line_refuses_an_unknown_header(tmp_path):
    (tmp_path / "m.tsv").write_text(f"#git_head={'a' * 40}\n#arm\tseed\n")
    with pytest.raises(ValueError, match="header"):
        screen.task_line(tmp_path / "m.tsv", 1, head="a" * 40)


def test_task_line_cli_prints_seven_fields(tmp_path, monkeypatch, capsys):
    rows = _cv_setup(tmp_path, rounds=(3,))
    m = screen.write_manifest(tmp_path / "cv.tsv", rows, head="a" * 40, cols=screen.CV_MANIFEST_COLS)
    monkeypatch.setattr(screen, "git_head", lambda: "a" * 40)
    assert screen.main(["task-line", "--manifest", str(m), "--index", "1"]) == 0
    arm, seed, cfg, run, variant, ev_manifest, ev_name = capsys.readouterr().out.split()
    assert (arm, seed, run, variant, ev_manifest, ev_name) == (
        "w4_rgb", "11", "cv5_w4_rgb_r3", "v2", "splits/manifests/cv5_v1_fold3.json", "eval_cv")


# --- per-fold eval baseline: encoder + head x{k} ----------------------------------------------------------
@pytest.fixture
def heads(monkeypatch, tmp_path):
    monkeypatch.setattr(ae, "h0_file", lambda tag: tmp_path / f"h0_{tag}.safetensors")
    monkeypatch.setattr(ae, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(ae, "CHANNELS", 8)
    (tmp_path / "encoder.safetensors").write_bytes(b"enc")
    monkeypatch.setattr(ae, "ENCODER_FILE", tmp_path / "encoder.safetensors")
    for i, ex in enumerate(data.cv_head_sets("cv5_v1")):
        torch.manual_seed(i)
        h = dinov2.H0Head(8)
        save_file({f"head.{n}": v.contiguous() for n, v in h.state_dict().items()},
                  str(ae.h0_file(data.cv_head_tag("cv5_v1", ex))),
                  metadata={"fold_scheme": "cv5_v1", "excluded_folds": ",".join(map(str, ex))})
    return tmp_path


def _vit(device):
    torch.manual_seed(99)
    return torch.nn.Linear(2, 2)


def test_cv_baseline_holds_head_k_and_passes_its_check(heads):
    path = screen.ensure_cv_baseline(2, load_encoder=_vit)
    assert path == heads / "baseline_h0_cv5_v1_x2.safetensors"
    sd, head = load_file(str(path)), load_file(str(ae.h0_file("cv5_v1_x2")))
    assert all(torch.equal(sd[n], v) for n, v in head.items()) and "vit.weight" in sd
    mtime = path.stat().st_mtime_ns
    assert screen.ensure_cv_baseline(2, load_encoder=lambda d: pytest.fail("rebuilt")) == path
    assert path.stat().st_mtime_ns == mtime


def test_cv_baseline_check_refuses_a_pair_head(heads):
    # head x02 never saw fold 0 either, but the scored fold must get y0 from head x0 (4 training folds)
    wrong = heads / "wrong.safetensors"
    screen.build_cv_baseline(0, path=wrong, load_encoder=_vit, head_tag="cv5_v1_x02")
    with pytest.raises(ValueError, match=r"excluded folds \[0, 2\].*only fold 0"):
        screen.check_cv_baseline(wrong, 0)


def test_cv_baseline_check_refuses_a_head_that_saw_the_fold(heads):
    wrong = heads / "wrong.safetensors"
    screen.build_cv_baseline(1, path=wrong, load_encoder=_vit)
    with pytest.raises(ValueError, match=r"excluded folds \[1\] but must exclude \[3\]"):
        screen.check_cv_baseline(wrong, 3)


def test_cv_baseline_check_refuses_head_tensors_other_than_the_head_file(heads):
    path = screen.ensure_cv_baseline(4, load_encoder=_vit)
    torch.manual_seed(1234)
    other = dinov2.H0Head(8)
    save_file({f"head.{n}": v.contiguous() for n, v in other.state_dict().items()},
              str(ae.h0_file("cv5_v1_x4")), metadata={"fold_scheme": "cv5_v1", "excluded_folds": "4"})
    with pytest.raises(ValueError, match="head tensors differ"):
        screen.ensure_cv_baseline(4, load_encoder=_vit)
    assert path.exists()  # a failed check never rebuilds over the file


def test_cv_baseline_needs_the_head_file(heads):
    ae.h0_file("cv5_v1_x0").unlink()
    with pytest.raises(FileNotFoundError, match="h0_cv5_v1_x0"):
        screen.ensure_cv_baseline(0, load_encoder=_vit)


def test_eval_baseline_of_a_screen_row_is_the_default_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(ae, "BASELINE_FILE", tmp_path / "b.safetensors")
    with pytest.raises(FileNotFoundError, match="b.safetensors"):
        screen.eval_baseline({"cv_round": None})
    (tmp_path / "b.safetensors").write_bytes(b"x")
    assert screen.eval_baseline({"cv_round": None}) == tmp_path / "b.safetensors"


def test_prep_eval_cli_takes_the_eval_name(tmp_path, capsys):
    (tmp_path / "eval_cv").mkdir()
    (tmp_path / "eval_cv" / "report.json").write_text(json.dumps({"score": 1.0}))
    assert screen.main(["prep-eval", "--eval-name", "eval_cv", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "skip"


# --- per-epoch validation of a CV round (train_refiner.dev_validator, config val_every) --------------------
def _validator(tr, cfg, tiles):
    from submission.model import build_refiner
    return tr.dev_validator({"cldice_iters": 3, "loss_weights": [1.0, 1.0, 0.5], **cfg},
                            lambda: build_refiner(8), tiles, None, device="cpu")


def _head_tensors(module):
    return {f"head.{n}": v for n, v in module.state_dict().items()}


@pytest.mark.parametrize("k", [0, 3])
def test_cv_round_validator_scores_the_eval_cv_tiles_with_the_eval_cv_head(tr, heads, tiles, k):
    v = _validator(tr, {"fold_scheme": "cv5_v1", "cv_round": k, "val_every": 1}, tiles)
    got = [data.tile_id(t) for t in v.tiles]
    assert len(got) == len(set(got)) > 800
    assert set(got) == {r["id"] for r in screen.cv_fold_rows(k, tiles)}  # the round-k eval manifest
    assert {t.split for t in v.tiles} == {"train", "dev", "holdout"}
    assert not set(got) & {data.tile_id(t) for t in tr.training_tiles(screen.make_cv_config("w4_rgb", k),
                                                                       tiles)}
    # the head of the eval baseline screen_run.qsub builds for this round (encoder + head x{k})
    base = load_file(str(screen.build_cv_baseline(k, heads / "b.safetensors", load_encoder=_vit)))
    want = {n: t for n, t in base.items() if n.startswith("head.")}
    have = _head_tensors(v.head)
    assert have.keys() == want.keys() and all(torch.equal(have[n], want[n]) for n in want)
    other = load_file(str(ae.h0_file(data.cv_head_tag("cv5_v1", ((k + 1) % 5,)))))
    assert not all(torch.equal(have[n], other[n]) for n in want)  # the fixture's heads differ


def test_cv_final_round_with_val_every_is_refused(tr, tiles):
    with pytest.raises(ValueError, match="cv_round is 'final'.*no tile is held out"):
        _validator(tr, {"fold_scheme": "cv5_v1", "cv_round": "final", "val_every": 1}, tiles)
    assert _validator(tr, {"fold_scheme": "cv5_v1", "cv_round": "final"}, tiles) is None


def test_two_fold_validator_keeps_every_dev_tile_and_the_baseline_head(tr, heads, tiles, monkeypatch):
    torch.manual_seed(7)
    h = dinov2.H0Head(8)
    save_file({**_head_tensors(h), "vit.weight": torch.zeros(2)}, str(heads / "baseline.safetensors"))
    monkeypatch.setattr(ae, "BASELINE_FILE", heads / "baseline.safetensors")
    v = _validator(tr, {"val_every": 1}, tiles)
    assert [data.tile_id(t) for t in v.tiles] == [data.tile_id(t) for t in tiles if t.split == "dev"]
    assert all(torch.equal(a, b) for a, b in zip(v.head.state_dict().values(), h.state_dict().values(),
                                                 strict=True))


def test_stop_epoch_arm_makes_valid_cv_configs_for_five_rounds(tmp_path, capsys):
    arm = "w4_rgb_enrich_color_e60s45"
    assert screen.main(["cv-make-configs", "--out", str(tmp_path), "--arms", arm,
                        "--rounds", "0,1,2,3,4"]) == 0
    assert len(capsys.readouterr().out.split()) == 5
    for k in range(5):
        cfg = json.loads((tmp_path / f"cv5_{arm}_r{k}.json").read_text())
        assert (cfg["cv_round"], cfg["fold_scheme"]) == (k, "cv5_v1")
        assert (cfg["epochs"], cfg["stop_epoch"], cfg["val_every"]) == (60, 45, 1)
    assert len(screen.cv_manifest_rows(tmp_path, [arm], [0, 1, 2, 3, 4])) == 5
