#!/usr/bin/env python3
"""Disk cleanup of $TEAM (course TA asked us to cut disk use; owner-approved 2026-10-31, D023).

Usage: disk_cleanup.py [--team DIR] [--only a,b] [--apply] [--make-shared-stress]
       disk_cleanup.py unpack RUN_DIR

Dry run by default: prints bytes / files per category and action and writes every candidate to
$TEAM/cleanup_candidates_<date>.tsv. --apply deletes / packs and writes $TEAM/cleanup_log_<date>.tsv
(path, bytes, category, reason). Paths not owned by the current user are listed as skipped_not_owner and
never touched. Categories (--only takes a comma list):

  stress_images  <run>/eval_*/stress_data/images, only when that run's manifest.json equals the shared stress
                 set's manifest ignoring image paths AND every image file has the shared file's byte size
                 (else kept_mismatch). Each run keeps its manifest.json. The shared set is $TEAM/stress/
                 eval_<dev manifest sha12>_seed<stress seed> (scripts/run_eval.py ensure_shared_stress); if it
                 does not exist the script stops and says so; --make-shared-stress creates it first.
  aug_caches     features/<active encoder>-fc36ed41d8f5/aug_{hflip,vflip,rot90,rot180,rot270}; refused while a
                 queued/running job of this user has a name starting rs_screen (or if qstat fails).
  resume_state   <run>/resume.pt of runs whose eval_dev/report.json exists.
  smoke_heavy    *.safetensors, *.pt and pred_* dirs inside runs/v2smoke_* and runs/smoke*; json/log/txt stay.
  pred_pack      <run>/eval_*/pred_* -> pred_<name>.tar.zst (tar.gz if no zstd binary), dir then removed,
                 only for
                 runs with bootstrap.json, strata.json and fill16.json in eval_dev and not on KEEP_RUNS.
                 `unpack RUN_DIR` restores the directories (contents identical;
                 mtimes to the second, the tar resolution).
"""
import argparse
import csv
import fnmatch
import getpass
import os
import shutil
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import read_json  # staff

from roadseg import active_encoder
from roadseg.paths import DEV_STRESS_SEED, TEAM

CATEGORIES = ("stress_images", "aug_caches", "resume_state", "smoke_heavy", "pred_pack")
ACTED = ("delete", "pack")  # every other action is only listed
# the aug caches were built for this encoder and cache-key hash (scripts/build_cache.py); pinned so a
# later encoder switch never widens what this category deletes
AUG_ENCODER_DIR = f"{active_encoder.NAME}-fc36ed41d8f5"
AUG_NAMES = ("aug_hflip", "aug_vflip", "aug_rot90", "aug_rot180", "aug_rot270")
SCREEN_JOB_PREFIX = "rs_screen"
ANALYSIS_FILES = ("bootstrap.json", "strata.json", "fill16.json")
KEEP_RUNS = ("refiner_v1_s11", "h0_*", "v2s_k_final_*", "v2s_k_noedge_*", "v2s_k_nogate_*", "v2s_kitchen_*",
             "v2s_w3_gridd4_*", "v2s_w3_window4_*", "v2s_w3_gridflip_*", "v2s_w3_znoise_*")
SMOKE_RUNS = ("v2smoke_*", "smoke*")
DEV_MANIFEST = _bootstrap.REPO / "splits" / "manifests" / "dev.json"
_ = _bootstrap


@dataclass
class Item:
    path: Path
    bytes: int
    files: int
    category: str
    reason: str
    action: str  # delete | pack | kept_mismatch | skipped_not_owner | refused


def owned(path):
    return os.lstat(path).st_uid == os.geteuid()


def du(path):
    """(bytes, files) under path, symlinks counted as themselves, never followed."""
    path = Path(path)
    if path.is_symlink() or path.is_file():
        return os.lstat(path).st_size, 1
    total = files = 0
    for root, _dirs, names in os.walk(path):
        for n in names:
            total += os.lstat(os.path.join(root, n)).st_size
            files += 1
    return total, files


def queued_job_names():
    """Names of this user's queued/running SGE jobs (qstat -u USER); RuntimeError if qstat fails."""
    try:
        r = subprocess.run(["qstat", "-u", getpass.getuser()], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"qstat could not be run: {e}") from e
    if r.returncode != 0:
        raise RuntimeError(f"qstat exited {r.returncode}: {r.stderr.strip()}")
    lines = r.stdout.splitlines()
    return [ln.split()[2] for ln in lines[2:] if len(ln.split()) > 3]  # 2 header lines, job-ID prior name


def _item(path, category, reason, action, run_dir=None):
    path = Path(path)
    size, files = du(path)
    if not owned(path) or (run_dir is not None and not owned(run_dir)):
        action, reason = "skipped_not_owner", f"not owned by uid {os.geteuid()}; {reason}"
    return Item(path, size, files, category, reason, action)


def _runs(team):
    root = Path(team) / "runs"
    return sorted(d for d in root.iterdir() if d.is_dir() and not d.is_symlink()) if root.is_dir() else []


def _evals(run):
    return sorted(d for d in run.glob("eval_*") if d.is_dir() and not d.is_symlink())


def _strip(rows):
    return [{k: v for k, v in r.items() if k != "image"} for r in rows]


def stress_identical(stress_data, shared):
    """(True, why) iff stress_data/manifest.json equals the shared manifest ignoring image paths and every
    shared image has a same-size file under stress_data."""
    mine, theirs = read_json(stress_data / "manifest.json"), read_json(shared / "manifest.json")
    if _strip(mine) != _strip(theirs):
        return False, "manifest.json differs from the shared set (ids, labels or corruption params)"
    for row in theirs:
        a, b = shared / row["image"], stress_data / row["image"]
        if not b.is_file() or b.stat().st_size != a.stat().st_size:
            return False, f"image {row['image']} missing or of a different size than the shared set's"
    return True, f"manifest.json equals {shared.name} ignoring image paths; all image sizes match"


def _stress_items(team, shared):
    shared = Path(shared)
    if not (shared / "manifest.json").is_file():
        raise FileNotFoundError(f"shared stress set {shared} does not exist: create it with "
                                "`python scripts/disk_cleanup.py --make-shared-stress --only stress_images` "
                                "(or run scripts/run_eval.py once with the default --stress-root)")
    jobs = [(run, ev / "stress_data") for run in _runs(team) for ev in _evals(run)
            if (ev / "stress_data" / "images").is_dir() and not (ev / "stress_data" / "images").is_symlink()
            and (ev / "stress_data" / "manifest.json").is_file()]

    def one(job):
        run, sd = job
        ok, why = stress_identical(sd, shared)
        return _item(sd / "images", "stress_images", why, "delete" if ok else "kept_mismatch", run)
    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(one, jobs))


def _aug_items(team, qstat_names):
    base = Path(team) / "features" / AUG_ENCODER_DIR
    dirs = [base / n for n in AUG_NAMES if (base / n).is_dir()]
    if not dirs:
        return []
    try:
        busy = [n for n in qstat_names() if n.startswith(SCREEN_JOB_PREFIX)]
        refusal = (f"{len(busy)} {SCREEN_JOB_PREFIX}* job(s) queued/running ({busy[0]}): it may read the "
                   "cache") if busy else None
    except RuntimeError as e:
        refusal = f"cannot tell whether {SCREEN_JOB_PREFIX}* jobs are queued/running: {e}"
    return [_item(d, "aug_caches", refusal or "flip_cache/rot_cache training caches; re-encode with "
                  "scripts/qsub/build_cache.qsub (D023)", "refused" if refusal else "delete") for d in dirs]


def _resume_items(team):
    return [_item(run / "resume.pt", "resume_state",
                  "run finished and evaluated (eval_dev/report.json); screen.train_action skips on run.json "
                  "metrics, train.fit reads resume.pt only with resume=True", "delete", run)
            for run in _runs(team)
            if (run / "resume.pt").is_file() and (run / "eval_dev" / "report.json").is_file()]


def _smoke_items(team):
    out = []
    for run in _runs(team):
        if not any(fnmatch.fnmatch(run.name, p) for p in SMOKE_RUNS):
            continue
        for root, dirs, names in os.walk(run):
            for d in list(dirs):
                if d.startswith("pred_"):
                    dirs.remove(d)
                    if not os.path.islink(os.path.join(root, d)):
                        out.append(_item(os.path.join(root, d), "smoke_heavy", "smoke run mask dir", "delete",
                                         run))
            for n in names:
                p = os.path.join(root, n)
                if n.endswith((".safetensors", ".pt")) and not os.path.islink(p):
                    out.append(_item(p, "smoke_heavy", "smoke run weights/state", "delete", run))
    return out


def _pack_items(team):
    out = []
    for run in _runs(team):
        if any(fnmatch.fnmatch(run.name, p) for p in KEEP_RUNS):
            continue
        dev = run / "eval_dev"
        if not all((dev / f).is_file() for f in ANALYSIS_FILES):
            continue
        for ev in _evals(run):
            out += [_item(d, "pred_pack", f"mask analysis done ({', '.join(ANALYSIS_FILES)} present); "
                          "restore with disk_cleanup.py unpack", "pack", run)
                    for d in sorted(ev.glob("pred_*")) if d.is_dir() and not d.is_symlink()]
    return out


def collect(team, only, shared_stress, qstat_names=queued_job_names):
    items = []
    if "stress_images" in only:
        items += _stress_items(team, shared_stress)
    if "aug_caches" in only:
        items += _aug_items(team, qstat_names)
    if "resume_state" in only:
        items += _resume_items(team)
    if "smoke_heavy" in only:
        items += _smoke_items(team)
    if "pred_pack" in only:
        items += _pack_items(team)
    return items


def _names(arc):
    with _open_archive(arc) as tf:
        return sorted(m.name for m in tf)


class _open_archive:
    """Context manager: a streaming-read TarFile of a .tar.zst / .tar.gz."""

    def __init__(self, arc):
        self.arc, self.proc = Path(arc), None

    def __enter__(self):
        if self.arc.name.endswith(".tar.zst"):
            self.proc = subprocess.Popen(["zstd", "-q", "-dc", str(self.arc)], stdout=subprocess.PIPE)
            self.tf = tarfile.open(fileobj=self.proc.stdout, mode="r|")
        else:
            self.tf = tarfile.open(self.arc, "r|gz")
        return self.tf

    def __exit__(self, exc_type, *_):
        self.tf.close()
        if self.proc is not None:
            self.proc.stdout.close()
            rc = self.proc.wait()
            if rc != 0 and exc_type is None:
                raise OSError(f"zstd -dc {self.arc} exited {rc}")


def _tree_names(d):
    d = Path(d)
    return sorted([d.name] + [f"{d.name}/{p.relative_to(d).as_posix()}" for p in d.rglob("*")])


def pack_dir(d):
    """Archive d as d.tar.zst next to it (d.tar.gz without a zstd binary), verify the archive lists exactly
    d's tree, return its path; d itself is not removed."""
    d = Path(d)
    zstd = shutil.which("zstd")
    arc = d.with_name(d.name + (".tar.zst" if zstd else ".tar.gz"))
    part = arc.with_name(".partial_" + arc.name)  # keeps the suffix the reader keys on
    try:
        if zstd:
            with open(part, "wb") as fh:
                proc = subprocess.Popen([zstd, "-q", "-T4", "-3"], stdin=subprocess.PIPE, stdout=fh)
                with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
                    tf.add(d, arcname=d.name)
                proc.stdin.close()
                if proc.wait() != 0:
                    raise OSError(f"zstd failed packing {d}")
        else:
            with tarfile.open(part, "w:gz") as tf:
                tf.add(d, arcname=d.name)
        if _names(part) != _tree_names(d):
            raise OSError(f"archive of {d} does not list the same members as the directory")
        os.replace(part, arc)
    finally:
        if part.exists():
            part.unlink()
    return arc


def unpack(run):
    """Restore every eval_*/pred_*.tar.* of run to its directory (never over an existing one), then remove the
    archive. FileNotFoundError if the run has no archive."""
    run = Path(run)
    done = []
    for ev in _evals(run):
        for arc in sorted(ev.glob("pred_*.tar.zst")) + sorted(ev.glob("pred_*.tar.gz")):
            target = ev / arc.name.split(".tar.")[0]
            if target.exists():
                raise FileExistsError(f"{target} exists; refusing to unpack {arc.name} over it")
            tmp = ev / f".unpack_{target.name}"
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir()
            with _open_archive(arc) as tf:
                tf.extractall(tmp, filter="data")
            os.rename(tmp / target.name, target)
            tmp.rmdir()
            arc.unlink()
            done.append(target)
    if not done:
        raise FileNotFoundError(f"no pred_*.tar.zst / pred_*.tar.gz archives under {run}/eval_*")
    return done


def _write_tsv(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(header)
        w.writerows(rows)


def _summary(items):
    agg = {}
    for i in items:
        a = agg.setdefault((i.category, i.action), [0, 0, 0])
        a[0] += 1
        a[1] += i.files
        a[2] += i.bytes
    lines = [f"{'category':14} {'action':18} {'items':>7} {'files':>10} {'bytes':>16}  GiB"]
    for (cat, act), (n, f, b) in sorted(agg.items()):
        lines.append(f"{cat:14} {act:18} {n:7d} {f:10d} {b:16d}  {b / 2**30:.1f}")
    return "\n".join(lines)


def _apply(item, team):
    path = item.path
    top = Path(team).resolve().parts
    if Path(os.path.realpath(path.parent)).parts[:len(top)] != top:
        raise ValueError(f"{path} is outside {team}")
    if not owned(path):
        raise PermissionError(f"{path} is not owned by the current user")
    if item.action == "pack":
        arc = pack_dir(path)
        shutil.rmtree(path)
        return f"{item.reason}; packed to {arc.name}"
    if path.is_symlink():
        raise ValueError(f"{path} is a symlink; not deleting")
    shutil.rmtree(path) if path.is_dir() else path.unlink()
    return item.reason


def run(team, only, apply, shared_stress, qstat_names=queued_job_names, today=None, candidates=None):
    """Dry run (default) or apply; returns the log path when applying else the candidates path. Raises
    RuntimeError after finishing if any action failed (failures are in the log)."""
    team = Path(team)
    today = today or time.strftime("%Y-%m-%d")
    items = collect(team, only, shared_stress, qstat_names)
    cand = Path(candidates) if candidates else team / f"cleanup_candidates_{today}.tsv"
    _write_tsv(cand, ["path", "bytes", "files", "category", "action", "reason"],
               [(i.path, i.bytes, i.files, i.category, i.action, i.reason) for i in items])
    print(_summary(items))
    print(f"candidates: {cand}")
    if not apply:
        return cand
    log, failed = team / f"cleanup_log_{today}.tsv", 0
    rows = []
    for i in (i for i in items if i.action in ACTED):
        try:
            rows.append((i.path, i.bytes, i.category, _apply(i, team)))
        except Exception as e:  # recorded, then the next item runs; reported as a failure at the end
            failed += 1
            rows.append((i.path, i.bytes, i.category, f"ERROR not applied: {type(e).__name__}: {e}"))
    _write_tsv(log, ["path", "bytes", "category", "reason"], rows)
    print(f"applied {len(rows) - failed}, failed {failed}; log: {log}")
    if failed:
        raise RuntimeError(f"{failed} action(s) failed; see {log}")
    return log


def main(argv=None):
    argv = list(os.sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["unpack"]:
        p = argparse.ArgumentParser(prog="disk_cleanup.py unpack")
        p.add_argument("run", type=Path)
        for d in unpack(p.parse_args(argv[1:]).run):
            print("restored", d)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--team", type=Path, default=TEAM)
    p.add_argument("--only", default=",".join(CATEGORIES), help="comma list of: " + ", ".join(CATEGORIES))
    p.add_argument("--apply", action="store_true", help="delete / pack (default: dry run)")
    p.add_argument("--stress-seed", type=int, default=DEV_STRESS_SEED)
    p.add_argument("--stress-manifest", type=Path, default=DEV_MANIFEST)
    p.add_argument("--make-shared-stress", action="store_true",
                   help="create the shared stress set for --stress-manifest / --stress-seed if absent")
    a = p.parse_args(argv)
    only = [c for c in a.only.split(",") if c]
    bad = [c for c in only if c not in CATEGORIES]
    if bad:
        p.error(f"unknown categories {bad}; choose from {CATEGORIES}")
    from scripts import run_eval  # lazy: imports torch and the staff package
    shared = a.team / "stress" / run_eval.shared_stress_name(a.stress_manifest, a.stress_seed)
    if a.make_shared_stress:
        run_eval.ensure_shared_stress(a.stress_manifest, a.stress_seed, a.team / "stress")
    run(a.team, only, a.apply, shared)


if __name__ == "__main__":
    main()
