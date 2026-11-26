"""The encoder is recorded in CV/screen manifests and checked by task-line, eval-baseline and train-action
(review F1): a submit without ROADSEG_ENCODER_MODULE must not silently train on another encoder."""
import json

import pytest

from roadseg import active_encoder
from scripts import screen

H = "a" * 40


def _rows(tmp_path):
    screen.make_configs(tmp_path / "cfg", ["gate"])
    return screen.manifest_rows(tmp_path / "cfg", [11], ["gate"])


def test_default_encoder_constant_is_the_default_module_name():
    assert screen.DEFAULT_ENCODER == active_encoder.NAME


def test_manifest_records_the_active_encoder(tmp_path, monkeypatch):
    monkeypatch.setattr(screen.ae, "NAME", "enc_x")
    m = screen.write_manifest(tmp_path / "m.tsv", _rows(tmp_path), head=H)
    assert m.read_text().splitlines()[1] == "#encoder=enc_x"


def test_task_line_accepts_a_matching_encoder_and_refuses_a_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(screen.ae, "NAME", "enc_x")
    m = screen.write_manifest(tmp_path / "m.tsv", _rows(tmp_path), head=H)
    assert screen.task_line(m, 1, head=H)["arm"] == "gate"
    monkeypatch.setattr(screen.ae, "NAME", "enc_y")
    with pytest.raises(ValueError, match="ROADSEG_ENCODER_MODULE"):
        screen.task_line(m, 1, head=H)


def test_eval_baseline_cli_refuses_a_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(screen.ae, "NAME", "enc_x")
    m = screen.write_manifest(tmp_path / "m.tsv", _rows(tmp_path), head=H)
    monkeypatch.setattr(screen, "git_head", lambda: H)
    monkeypatch.setattr(screen.ae, "NAME", "enc_y")
    with pytest.raises(ValueError, match="enc_x"):
        screen.main(["eval-baseline", "--manifest", str(m), "--index", "1"])


def test_legacy_manifest_without_encoder_line_means_the_default_encoder(tmp_path, monkeypatch):
    m = screen.write_manifest(tmp_path / "m.tsv", _rows(tmp_path), head=H)
    lines = m.read_text().splitlines(keepends=True)
    assert lines[1].startswith("#encoder=")
    legacy = tmp_path / "legacy.tsv"
    legacy.write_text("".join(lines[:1] + lines[2:]))
    monkeypatch.setattr(screen.ae, "NAME", screen.DEFAULT_ENCODER)
    assert screen.task_line(legacy, 1, head=H)["arm"] == "gate"
    monkeypatch.setattr(screen.ae, "NAME", "enc_y")
    with pytest.raises(ValueError, match="legacy"):
        screen.task_line(legacy, 1, head=H)


def test_train_action_refuses_a_finished_run_of_another_encoder(tmp_path, monkeypatch):
    run = tmp_path / "r"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"config": {"encoder": "enc_x"}, "metrics": {"last_loss": 1.0}}))
    monkeypatch.setattr(screen.ae, "NAME", "enc_x")
    assert screen.train_action(run) is screen.TrainAction.SKIP
    monkeypatch.setattr(screen.ae, "NAME", "enc_y")
    with pytest.raises(ValueError, match="enc_x"):
        screen.train_action(run)


def test_submit_vars_names_the_module_only_when_not_default(monkeypatch):
    monkeypatch.delenv("ROADSEG_ENCODER_MODULE", raising=False)
    assert screen.submit_vars("m.tsv") == "MANIFEST=m.tsv"
    monkeypatch.setenv("ROADSEG_ENCODER_MODULE", "roadseg.active_encoder")
    assert screen.submit_vars("m.tsv") == "MANIFEST=m.tsv"
    monkeypatch.setenv("ROADSEG_ENCODER_MODULE", "roadseg.encoders.side_v3l")
    assert screen.submit_vars("m.tsv") == "MANIFEST=m.tsv,ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l"
