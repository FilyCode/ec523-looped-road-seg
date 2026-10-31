"""scripts/disk_cleanup.py on fake team trees (tmp dirs); no real data, no SGE."""
import csv
import json
import os

import pytest

from scripts import disk_cleanup as dc

SHARED_ROWS = [{"id": "urban/1", "domain": "urban", "condition": "stress", "image": "images/urban/1.png",
                "label": "/x/1.png", "corruption": {"kind": "blur", "sigma_pixels": 1.5}},
               {"id": "rural/2", "domain": "rural", "condition": "stress", "image": "images/rural/2.png",
                "label": "/x/2.png", "corruption": {"kind": "shadow", "brightness_factor": 0.4}}]


def put(path, data=b"x" * 10):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def make_stress_dir(d, rows=SHARED_ROWS, abs_images=False, size=100):
    for r in rows:
        put(d / "images" / f"{r['id']}.png", b"p" * size)
    out = [{**r, "image": str(d / r["image"]) if abs_images else r["image"]} for r in rows]
    (d / "manifest.json").write_text(json.dumps(out))


@pytest.fixture
def team(tmp_path):
    t = tmp_path / "team"
    shared = t / "stress" / "shared"
    make_stress_dir(shared)
    return t, shared


def scan(t, shared, only=None, qstat=lambda: [], **kw):
    return dc.collect(t, only=only or dc.CATEGORIES, shared_stress=shared, qstat_names=qstat, **kw)


def acts(items, category):
    return {i.path.name if i.path.name != "images" else i.path.parent.parent.parent.name: i.action
            for i in items if i.category == category}


def test_stress_images_deleted_only_when_manifest_proves_identical(team):
    t, shared = team
    make_stress_dir(t / "runs" / "same" / "eval_dev" / "stress_data", abs_images=True)  # image paths ignored
    make_stress_dir(t / "runs" / "param" / "eval_dev" / "stress_data",
                    rows=[{**SHARED_ROWS[0], "corruption": {"kind": "blur", "sigma_pixels": 1.6}},
                          SHARED_ROWS[1]])
    make_stress_dir(t / "runs" / "short" / "eval_dev" / "stress_data",
                    size=50)  # same manifest, different bytes
    items = scan(t, shared, only=["stress_images"])
    assert acts(items, "stress_images") == {"same": "delete", "param": "kept_mismatch",
                                            "short": "kept_mismatch"}
    same = next(i for i in items if "same" in i.path.parts)
    assert same.bytes == 200 and same.files == 2
    assert not any("manifest.json" in str(i.path) for i in items)  # each run keeps its manifest.json


def test_stress_images_symlink_from_shared_runs_is_not_a_candidate(team):
    t, shared = team
    sd = t / "runs" / "new" / "eval_dev" / "stress_data"
    sd.mkdir(parents=True)
    (sd / "manifest.json").write_text((shared / "manifest.json").read_text())
    os.symlink(shared / "images", sd / "images")
    assert scan(t, shared, only=["stress_images"]) == []


def test_stress_images_needs_the_shared_set(team):
    t, shared = team
    make_stress_dir(t / "runs" / "r" / "eval_dev" / "stress_data")
    with pytest.raises(FileNotFoundError, match="--make-shared-stress"):
        scan(t, t / "stress" / "absent", only=["stress_images"])


def test_other_users_paths_are_skipped(team, monkeypatch):
    t, shared = team
    make_stress_dir(t / "runs" / "mine" / "eval_dev" / "stress_data")
    make_stress_dir(t / "runs" / "theirs" / "eval_dev" / "stress_data")
    put(t / "runs" / "theirs" / "resume.pt")
    put(t / "runs" / "theirs" / "eval_dev" / "report.json", b"{}")
    real = dc.owned

    monkeypatch.setattr(dc, "owned", lambda p: "theirs" not in p.parts and real(p))
    items = scan(t, shared, only=["stress_images", "resume_state"])
    got = {(i.path.relative_to(t).parts[1], i.category): i.action for i in items}
    assert got[("theirs", "stress_images")] == "skipped_not_owner"
    assert got[("theirs", "resume_state")] == "skipped_not_owner"
    assert got[("mine", "stress_images")] == "delete"


def test_aug_caches_refused_while_a_screen_job_is_queued(team):
    t, shared = team
    base = t / "features" / "dinov2_b14_896-fc36ed41d8f5"
    for v in ("aug_hflip", "aug_rot90", "clean"):
        put(base / v / "train" / "a.safetensors", b"f" * 7)
    items = scan(t, shared, only=["aug_caches"])
    assert {i.path.name: i.action for i in items} == {"aug_hflip": "delete", "aug_rot90": "delete"}
    items = scan(t, shared, only=["aug_caches"], qstat=lambda: ["rs_cache", "rs_screen_w3"])
    assert {i.action for i in items} == {"refused"} and "rs_screen" in items[0].reason
    ok = scan(t, shared, only=["aug_caches"], qstat=lambda: ["rs_eval", "other"])
    assert {i.action for i in ok} == {"delete"}


def test_qstat_failure_refuses_rather_than_assuming_no_jobs(team, monkeypatch):
    t, shared = team
    put(t / "features" / "dinov2_b14_896-fc36ed41d8f5" / "aug_hflip" / "a", b"1")

    def boom():
        raise RuntimeError("qstat not found")
    items = scan(t, shared, only=["aug_caches"], qstat=boom)
    assert [i.action for i in items] == ["refused"] and "qstat" in items[0].reason


def test_resume_state_only_for_finished_and_evaluated_runs(team):
    t, shared = team
    put(t / "runs" / "done" / "resume.pt", b"r" * 5)
    put(t / "runs" / "done" / "eval_dev" / "report.json", b"{}")
    put(t / "runs" / "running" / "resume.pt")
    put(t / "runs" / "noreport" / "resume.pt")
    (t / "runs" / "noreport" / "eval_dev").mkdir()
    items = scan(t, shared, only=["resume_state"])
    assert [(i.path.parent.name, i.action, i.bytes) for i in items] == [("done", "delete", 5)]


def test_smoke_heavy_removes_weights_and_pred_dirs_keeps_text(team):
    t, shared = team
    s = t / "runs" / "v2smoke_a"
    for n in ("last.safetensors", "resume.pt", "run.json", "train.log", "notes.txt"):
        put(s / n)
    put(s / "eval_dev" / "pred_k4" / "masks" / "a.png")
    put(s / "eval_dev" / "report.json")
    put(t / "runs" / "smoke_b" / "x.safetensors")
    put(t / "runs" / "v2s_real" / "last.safetensors")  # not a smoke dir
    items = scan(t, shared, only=["smoke_heavy"])
    got = {i.path.relative_to(t / "runs").as_posix() for i in items}
    assert got == {"v2smoke_a/last.safetensors", "v2smoke_a/resume.pt", "v2smoke_a/eval_dev/pred_k4",
                   "smoke_b/x.safetensors"}


def fake_run(t, name, analysed=True, pred=("pred_k4", "pred_stress_k4")):
    ev = t / "runs" / name / "eval_dev"
    for p in pred:
        put(ev / p / "masks" / "a.png", name.encode() * 3)
        put(ev / p / "run.json", b"{}")
    put(ev / "report.json", b"{}")
    if analysed:
        for f in dc.ANALYSIS_FILES:
            put(ev / f, b"{}")
    return ev


def test_pred_pack_excludes_unanalysed_and_keep_list_runs(team):
    t, shared = team
    fake_run(t, "v2s_other_s11")
    fake_run(t, "v2s_w3_gridd4_s12")  # keep-list
    fake_run(t, "refiner_v1_s11")
    fake_run(t, "h0_foo")
    fake_run(t, "v2s_w3_x_s12", analysed=False)  # wave-3 r2: analysis files missing
    ev = fake_run(t, "v2s_part_s11", analysed=False)
    for f in dc.ANALYSIS_FILES[:2]:
        put(ev / f, b"{}")  # two of three is still not done
    items = scan(t, shared, only=["pred_pack"])
    assert {(i.path.parts[-3], i.path.name, i.action) for i in items} == {
        ("v2s_other_s11", "pred_k4", "pack"), ("v2s_other_s11", "pred_stress_k4", "pack")}


def tree_state(root):
    return {p.relative_to(root).as_posix(): (p.read_bytes(), int(p.stat().st_mtime))
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_apply_packs_and_unpack_restores_byte_identically(team):
    t, shared = team
    ev = fake_run(t, "v2s_other_s11")
    before = tree_state(ev / "pred_k4")
    assert before
    log = dc.run(t, only=["pred_pack"], apply=True, shared_stress=shared, qstat_names=lambda: [],
                 today="2026-10-31")
    assert not (ev / "pred_k4").exists() and not (ev / "pred_stress_k4").exists()
    archives = sorted(p.name for p in ev.glob("pred_*.tar.*"))
    assert len(archives) == 2 and archives[0].startswith("pred_k4.tar.")
    rows = list(csv.reader((t / "cleanup_log_2026-10-31.tsv").open(), delimiter="\t"))
    assert rows[0] == ["path", "bytes", "category", "reason"] and len(rows) == 3
    assert log == t / "cleanup_log_2026-10-31.tsv"
    (ev / "pred_k4").mkdir()
    with pytest.raises(FileExistsError, match="pred_k4"):
        dc.unpack(t / "runs" / "v2s_other_s11")  # never extracts over an existing directory
    (ev / "pred_k4").rmdir()
    dc.unpack(t / "runs" / "v2s_other_s11")
    assert tree_state(ev / "pred_k4") == before
    assert not list(ev.glob("pred_*.tar.*"))
    with pytest.raises(FileNotFoundError, match="no pred_"):
        dc.unpack(t / "runs" / "v2s_other_s11")


def test_dry_run_deletes_nothing_and_writes_candidate_tsv(team, capsys):
    t, shared = team
    make_stress_dir(t / "runs" / "same" / "eval_dev" / "stress_data")
    put(t / "runs" / "same" / "resume.pt")
    put(t / "runs" / "same" / "eval_dev" / "report.json", b"{}")
    dc.run(t, only=dc.CATEGORIES, apply=False, shared_stress=shared, qstat_names=lambda: [],
           today="2026-10-31")
    assert (t / "runs" / "same" / "resume.pt").exists()
    assert (t / "runs" / "same" / "eval_dev" / "stress_data" / "images").is_dir()
    assert not (t / "cleanup_log_2026-10-31.tsv").exists()
    tsv = list(csv.DictReader((t / "cleanup_candidates_2026-10-31.tsv").open(), delimiter="\t"))
    assert {r["category"] for r in tsv} == {"stress_images", "resume_state"}
    assert "stress_images" in capsys.readouterr().out


def test_apply_deletes_candidates_and_logs_each(team):
    t, shared = team
    make_stress_dir(t / "runs" / "same" / "eval_dev" / "stress_data")
    make_stress_dir(t / "runs" / "diff" / "eval_dev" / "stress_data", size=1)
    put(t / "runs" / "same" / "resume.pt")
    put(t / "runs" / "same" / "eval_dev" / "report.json", b"{}")
    dc.run(t, only=["stress_images", "resume_state"], apply=True, shared_stress=shared,
           qstat_names=lambda: [], today="2026-10-31")
    assert not (t / "runs" / "same" / "resume.pt").exists()
    assert not (t / "runs" / "same" / "eval_dev" / "stress_data" / "images").exists()
    assert (t / "runs" / "same" / "eval_dev" / "stress_data" / "manifest.json").exists()
    assert (t / "runs" / "diff" / "eval_dev" / "stress_data" / "images").is_dir()  # kept_mismatch
    rows = list(csv.DictReader((t / "cleanup_log_2026-10-31.tsv").open(), delimiter="\t"))
    assert sorted(r["category"] for r in rows) == ["resume_state", "stress_images"]


def test_only_selects_categories_and_rejects_unknown(team):
    t, shared = team
    put(t / "runs" / "d" / "resume.pt")
    put(t / "runs" / "d" / "eval_dev" / "report.json", b"{}")
    assert scan(t, shared, only=["smoke_heavy"]) == []
    with pytest.raises(SystemExit):
        dc.main(["--team", str(t), "--only", "nope"])
