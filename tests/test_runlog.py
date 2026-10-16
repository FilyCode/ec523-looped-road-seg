import json
import os

from roadseg import runlog


def fake_clock(monkeypatch, times, heads):
    """time.time() pops from times; git_state() pops a head from heads."""
    monkeypatch.setattr(runlog.time, "time", lambda: times.pop(0))
    monkeypatch.setattr(runlog, "git_state", lambda: {"git_head": heads.pop(0), "git_dirty": False})


def test_resume_sums_segments_not_the_gap(tmp_path, monkeypatch):
    fake_clock(monkeypatch, [1000.0, 50000.0, 50000.0 + 1800], ["aaa", "bbb"])
    run_dir = tmp_path / "run"
    rec = runlog.start(run_dir, {"seed": 1})
    (run_dir / "resume.pt").write_bytes(b"x")  # killed run: last checkpoint written at 1000 + 3600
    os.utime(run_dir / "resume.pt", (1000.0 + 3600, 1000.0 + 3600))
    rec = runlog.resume(run_dir)
    runlog.finish(run_dir, rec, {"last_loss": 0.1})
    out = json.loads((run_dir / "run.json").read_text())
    assert [s["git_head"] for s in out["segments"]] == ["aaa", "bbb"]
    assert out["gpu_hours"] == (3600 + 1800) / 3600  # the 46400 s gap is not counted
    assert out["metrics"] == {"last_loss": 0.1}


def test_fresh_run_has_one_segment(tmp_path, monkeypatch):
    fake_clock(monkeypatch, [10.0, 10.0 + 7200], ["aaa"])
    rec = runlog.start(tmp_path / "run", {})
    runlog.finish(tmp_path / "run", rec, {})
    out = json.loads((tmp_path / "run" / "run.json").read_text())
    assert len(out["segments"]) == 1 and out["gpu_hours"] == 2.0
