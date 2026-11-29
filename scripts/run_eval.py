#!/usr/bin/env python3
"""One command: predict K=0,1,2,4,6,8 on a manifest + stress K=4 -> staff evaluate -> staff score.

Usage: run_eval.py --checkpoint C --baseline B --manifest splits/manifests/dev.json --out DIR
       [--stress-seed 1002] [--device cuda] [--keep-probs 0,1,4] [--ablation no-mask-feedback]
       [--variant looped|submission|untied|avgpool|v2|untied_v2 (v2, untied_v2 need --train-run)]
       [--ks 0,1,2,4,6,8 | ''] [--stress-ks 4 | 0,1,2,4 | '']

--ks overrides the ordinary K list ('' = none); --stress-ks (default 4) lists the K predicted on the stress
set, written as pred_stress_k{K}/ and eval_stress_k{K}.json, summarised in report["stress_by_k"][K]
(report["stress"] stays the K=4 entry, null if K=4 not run).
The stress set is generated once (shared across runs under --stress-root, default $TEAM/stress; see
ensure_shared_stress; --no-shared-stress writes it into --out). The score needs ordinary K 1, 2, 4
and stress K 4 with ablation none; otherwise "score" is null with a "score_note".

--ablation is passed to the staff runner for every K and the stress run. Staff score.combine refuses
diagnostic ablations, so with an ablation other than "none" report.json has "score": null and a
"score_note"; the per-K and stress results are written as usual.

--variant looped (default) evaluates refiner v1 (LoopRefiner, cli/submission/refiner.py) with
predict.build_refiner replaced; --variant submission runs the staff runner untouched, i.e. the hand-in model
of cli/submission/model.py build_refiner (screen arm strip since 2026-10-28). Before any directory is
created, the checkpoint's keys and shapes are checked against the variant's model (ValueError naming the
missing / unexpected keys), so a v1 checkpoint never reaches the staff loader under the wrong variant.

--variant untied evaluates control C (roadseg/unrolled.py, 4 untied cores; a control, never a
submission): the staff runner is run unchanged with predict.build_refiner replaced for each call,
K is limited to 0,1,2,4, --ablation reset-state is refused (it would reset the step counter every
step), and report.json records "variant", "variant_note" and "unrolled_code_sha256" (the staff
run.json source hash covers cli/submission/ only). The output layout is the same, so
paired_bootstrap.py and strata.py read it unchanged.

--variant untied_v2 evaluates the untied control of the v2 refiner (4 untied V2 cores; K <= 4, default
Ks 0,1,2,4; reset-state refused; needs --train-run like v2; a control, never a submission).

--variant avgpool evaluates hypothesis E1's control (roadseg/variants.py, 16x16 average-pool answer
tokeniser; a control, never a submission) with the looped K list; report.json records "variant_note"
and "variant_code_sha256" (the run.json source hash does not cover roadseg/variants.py).

--variant v2 evaluates a roadseg/v2.py arm (looped K list): the architecture options are read from the
config in the --train-run run.json (required; ValueError before any directory is created); report.json
records "v2_options", "variant_note" and "variant_code_sha256" (sha256 of roadseg/v2.py).

RGB readout (v2 option rgb_readout, or RECIPE["v2"]["rgb_readout"] for --variant submission): the baseline
loader is wrapped in cli/submission/v2.py RGBFeatures, so the staff runner's features carry the RGB tile as
3 * 16^2 extra channels (report.json "rgb_features": true). The checkpoint check is unchanged: fproj reads the
encoder channels only.
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

try:
    from scripts import _bootstrap, run_predict
except ImportError:
    import _bootstrap
    import run_predict
from common import fresh_directory, load_manifest, read_json, sha256, write_json  # staff
from evaluate import evaluate  # staff
from make_stress import generate as make_stress  # staff
from safetensors import safe_open
from score import combine  # staff
from submission.model import RECIPE, build_refiner
from submission.refiner import LoopRefiner
from submission.v2 import RGBFeatures

from roadseg import unrolled
from roadseg.encoder_select import active_encoder
from roadseg.paths import DEV_STRESS_SEED, TEAM, assert_not_staff_seed
from roadseg.runlog import git_state
from roadseg.v2 import build_v2
from roadseg.variants import AvgPoolRefiner

_ = _bootstrap
ABLATIONS = ("none", "reset-state", "no-mask-feedback")  # staff predict.py --ablation choices
DEFAULT_KS = {"looped": (0, 1, 2, 4, 6, 8), "untied": (0, 1, 2, 4)}
DEFAULT_KS["avgpool"] = DEFAULT_KS["looped"]
DEFAULT_KS["untied_v2"] = DEFAULT_KS["untied"]
DEFAULT_KS["v2"] = DEFAULT_KS["submission"] = DEFAULT_KS["looped"]
# submission: the staff runner's own build_refiner (not replaced); v2: built per run from the train-run config
BUILDS = {"looped": LoopRefiner, "submission": build_refiner, "untied": unrolled.UntiedRefiner,
          "avgpool": AvgPoolRefiner, "v2": None, "untied_v2": None}


def check_checkpoint(checkpoint, variant, build):
    """ValueError unless the checkpoint's keys and shapes equal those of build(its feature channels)."""
    with safe_open(str(checkpoint), framework="pt") as f:
        have = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    if "fproj.0.weight" not in have:
        raise ValueError(f"checkpoint {checkpoint} has no fproj.0.weight: not a refiner checkpoint")
    model = build(have["fproj.0.weight"][1])
    want = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    if have != want:
        missing, unexpected = sorted(set(want) - set(have)), sorted(set(have) - set(want))
        shapes = sorted(k for k in set(want) & set(have) if want[k] != have[k])
        raise ValueError(
            f"checkpoint {checkpoint} does not fit variant {variant!r} ({type(model).__name__}): "
            f"{len(missing)} missing keys {missing[:3]}, {len(unexpected)} unexpected keys {unexpected[:3]}, "
            f"{len(shapes)} wrong shapes {shapes[:3]}; "
            "refiner v1 checkpoints use --variant looped, the hand-in model --variant submission")


STRESS_ROOT = TEAM / "stress"


def shared_stress_name(manifest, seed):
    return f"eval_{sha256(manifest)[:12]}_seed{int(seed)}"


def ensure_shared_stress(manifest, seed, root):
    """The staff stress set for (manifest bytes, seed), generated once under root/eval_<sha12>_seed<seed>/.

    Built in a temp sibling and renamed into place; a job that loses the rename race discards its copy and
    uses the winner's. An existing set is reused only if its manifest.json sha256 equals the .sha256 written
    at creation (ValueError otherwise; nothing is regenerated over it)."""
    root = Path(root)
    final = root / shared_stress_name(manifest, seed)
    if not final.exists():
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / f".tmp_{final.name}_{os.getpid()}_{int(time.time())}"
        try:
            made = make_stress(manifest, tmp, seed)
            (tmp / ".sha256").write_text(sha256(made) + "\n")
            try:
                os.rename(tmp, final)
            except OSError:
                if not final.exists():
                    raise
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
    recorded = (final / ".sha256").read_text().strip() if (final / ".sha256").is_file() else None
    if recorded is None or sha256(final / "manifest.json") != recorded:
        raise ValueError(f"shared stress set {final}: manifest.json does not match the sha256 recorded at "
                         "creation (.sha256); delete the directory to regenerate it")
    return final


def use_shared_stress(manifest, seed, root, stress_dir):
    """Per-run stress_data/ = a copy of the shared manifest.json (rows unchanged, image paths relative) and
    an images symlink to the shared images, so every consumer of <out>/stress_data keeps working."""
    shared = ensure_shared_stress(manifest, seed, root)
    stress_dir = fresh_directory(stress_dir)
    shutil.copyfile(shared / "manifest.json", stress_dir / "manifest.json")
    os.symlink(shared / "images", stress_dir / "images")
    return stress_dir / "manifest.json"


def link_inputs(manifest, dest):
    for row in read_json(manifest):
        link = dest / f"{row['id']}.png"
        link.parent.mkdir(parents=True, exist_ok=True)
        src = Path(row["image"])
        if not src.is_absolute():
            src = (Path(manifest).parent / src).resolve()
        os.symlink(src, link)
    return dest


def _run(checkpoint, baseline_file, inputs, pred_dir, k, device, loader, ablation, build=None):
    t0 = time.time()
    run_predict.main(["--checkpoint", str(checkpoint), "--baseline", str(baseline_file),
                      "--input", str(inputs), "--output", str(pred_dir), "--steps", str(k),
                      "--device", device, "--ablation", ablation], loader=loader, build=build)
    return time.time() - t0, read_json(pred_dir / "run.json")["peak_cuda_allocated_bytes"]


def evaluate_all(checkpoint, baseline_file, manifest, out_dir, stress_seed, device,
                 ks=None, loader=None, allow_holdout=False, train_run=None,
                 keep_probs=(0, 1, 4), ablation="none", variant="looped", stress_ks=(4,),
                 stress_root=None):
    assert_not_staff_seed(stress_seed)
    if ablation not in ABLATIONS:
        raise ValueError(f"ablation must be one of {ABLATIONS}, got {ablation!r}")
    if variant not in unrolled.VARIANTS:
        raise ValueError(f"variant must be one of {unrolled.VARIANTS}, got {variant!r}")
    ks = DEFAULT_KS[variant] if ks is None else tuple(ks)
    stress_ks = tuple(stress_ks)
    if variant in ("untied", "untied_v2"):
        if max(ks + stress_ks, default=0) > unrolled.N_CORES:
            raise ValueError(f"variant {variant} has {unrolled.N_CORES} cores: "
                             f"K must be <= {unrolled.N_CORES}, got ks={ks} stress_ks={stress_ks}")
        if ablation == "reset-state":
            raise ValueError(f"variant {variant} refuses ablation reset-state: initialize() every step "
                             "resets the step counter, so every step would run cores[0]")
    if variant in ("v2", "untied_v2") and not train_run:
        raise ValueError(f"variant {variant} needs train_run (the training run.json holding its config): "
                         "the architecture options are not stored in the checkpoint")
    build = BUILDS[variant]
    v2_cfg = {}
    if variant in ("v2", "untied_v2"):
        v2_cfg = read_json(Path(train_run))["config"]
        make = build_v2 if variant == "v2" else unrolled.build_untied_v2

        def build(fc):
            return make(fc, v2_cfg["model"], v2_cfg.get("v2", {}))
    if "holdout" in Path(manifest).name and not allow_holdout:
        raise ValueError("Holdout is opened only for midway/final numbers: pass --allow-holdout")
    loader = loader or active_encoder.load_baseline
    own = {"v2": v2_cfg.get("v2", {}), "untied_v2": v2_cfg.get("v2", {}), "submission": RECIPE["v2"]}
    rgb = bool(own.get(variant, {}).get("rgb_readout"))
    if rgb:
        inner = loader

        def loader(path, device):
            return RGBFeatures(inner(path, device))
    out = Path(out_dir)
    ckpt_sha, base_sha = sha256(checkpoint), sha256(baseline_file)
    check_checkpoint(checkpoint, variant, build)
    if variant == "submission":
        build = None  # the staff runner's own loader, untouched
    for r in load_manifest(manifest):  # validate before any directory is created
        for key in ("image", "label"):
            if not Path(r[key]).exists():
                raise FileNotFoundError(f"Manifest {key} missing: {r[key]}")
    fresh_directory(out)
    report = {"official": False, "note": "dev number from our own split; not a leaderboard score",
              "checkpoint": str(checkpoint), "checkpoint_sha256": ckpt_sha,
              "baseline": str(baseline_file), "baseline_sha256": base_sha,
              "encoder_code_sha256": _encoder_code_hash(), **git_state(), "train_run": train_run,
              "manifest": str(manifest), "stress_seed": stress_seed, "ablation": ablation,
              "variant": variant, "rgb_features": rgb, "ordinary": {}, "stress_by_k": {}, "runs": {}}
    if variant == "untied":
        report["variant_note"] = ("control C, not a submission: 4 untied cores (roadseg/unrolled.py), run "
                                  "through the staff runner with predict.build_refiner replaced; "
                                  "submission_source_sha256 in run.json does not cover roadseg/unrolled.py")
        report["unrolled_code_sha256"] = sha256(_bootstrap.REPO / "roadseg" / "unrolled.py")
    if variant == "untied_v2":
        report["variant_note"] = ("control, not a submission: the v2 refiner with 4 untied cores "
                                  "(roadseg/unrolled.py UntiedV2Refiner), options from the training run.json "
                                  "config, run through the staff runner with predict.build_refiner replaced; "
                                  "submission_source_sha256 in run.json does not cover roadseg/unrolled.py")
        report["v2_options"] = v2_cfg.get("v2", {})
        report["unrolled_code_sha256"] = sha256(_bootstrap.REPO / "roadseg" / "unrolled.py")
    if variant == "avgpool":
        report["variant_note"] = ("E1 control, not a submission: 16x16 average-pool answer tokeniser "
                                  "(roadseg/variants.py), run through the staff runner with "
                                  "predict.build_refiner replaced; submission_source_sha256 in run.json "
                                  "does not cover roadseg/variants.py")
        report["variant_code_sha256"] = sha256(_bootstrap.REPO / "roadseg" / "variants.py")
    if variant == "v2":
        report["variant_note"] = ("v2 arm, not a submission: options from the training run.json config "
                                  "(roadseg/v2.py), run through the staff runner with predict.build_refiner "
                                  "replaced; submission_source_sha256 in run.json does not cover "
                                  "roadseg/v2.py")
        report["v2_options"] = v2_cfg.get("v2", {})
        report["variant_code_sha256"] = sha256(_bootstrap.REPO / "roadseg" / "v2.py")
    inputs = link_inputs(manifest, out / "inputs")
    for k in ks:
        sec, peak = _run(checkpoint, baseline_file, inputs, out / f"pred_k{k}", k, device, loader, ablation,
                         build)
        ev = evaluate(manifest, out / f"pred_k{k}")
        write_json(out / f"eval_k{k}.json", ev)
        report["ordinary"][str(k)] = {"overall": ev["overall"], "by_domain": ev["by_domain"]}
        report["runs"][f"ordinary_k{k}"] = {"seconds": sec, "peak_cuda_bytes": peak}
    evs = {}
    if stress_ks and stress_root is not None:  # one shared set per (manifest, seed); out/stress_data links it
        stress_manifest = use_shared_stress(manifest, stress_seed, stress_root, out / "stress_data")
    elif stress_ks:  # generated once per out dir, before any stress K
        stress_manifest = make_stress(manifest, out / "stress_data", stress_seed)
    for k in stress_ks:
        sec, peak = _run(checkpoint, baseline_file, out / "stress_data" / "images", out / f"pred_stress_k{k}",
                         k, device, loader, ablation, build)
        evs[k] = evaluate(stress_manifest, out / f"pred_stress_k{k}")
        write_json(out / f"eval_stress_k{k}.json", evs[k])
        report["stress_by_k"][str(k)] = {"overall": evs[k]["overall"], "by_domain": evs[k]["by_domain"],
                                         "by_corruption": evs[k]["by_corruption"]}
        report["runs"][f"stress_k{k}"] = {"seconds": sec, "peak_cuda_bytes": peak}
    report["stress"] = report["stress_by_k"]["4"] if 4 in evs else None
    missing = [f"ordinary K={k}" for k in (1, 2, 4) if k not in ks] + \
              ([] if 4 in stress_ks else ["stress K=4"])
    if ablation != "none":  # staff combine raises "Protocol mismatch" for any other
        report["score"] = None
        report["score_note"] = (f"no leaderboard score: staff score.combine refuses ablation={ablation!r}; "
                                "compare the per-K and stress results instead")
    elif missing:
        report["score"] = None
        report["score_note"] = ("no leaderboard score: staff score.combine needs ordinary K 1, 2, 4 and "
                                f"stress K 4; missing {', '.join(missing)}")
    else:
        comps = [read_json(out / f"eval_k{k}.json") for k in (1, 2, 4)] + [evs[4]]
        report["score"] = combine(comps)["score"]
    report["gpu_hours"] = sum(r["seconds"] for r in report["runs"].values()) / 3600.0
    write_json(out / "report.json", report)
    for k in ks:  # ~4 MiB per tile per K; keep only the K in --keep-probs
        if k not in keep_probs:
            shutil.rmtree(out / f"pred_k{k}" / "probabilities")
    for k in stress_ks:
        shutil.rmtree(out / f"pred_stress_k{k}" / "probabilities")
    return report


def _encoder_code_hash():
    import hashlib
    h = hashlib.sha256()
    for f in sorted((_bootstrap.REPO / "roadseg" / "encoders").glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def parse_ks(text):
    return tuple(int(x) for x in text.split(",") if x.strip())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--baseline", type=Path, default=active_encoder.BASELINE_FILE)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stress-seed", type=int, default=DEV_STRESS_SEED)
    p.add_argument("--device", default="cuda")
    p.add_argument("--keep-probs", type=parse_ks, default=(0, 1, 4),
                   help="comma list of K whose probabilities are kept on disk (default 0,1,4)")
    p.add_argument("--ks", type=parse_ks, default=None,
                   help="comma list of ordinary K (default: the variant's list; '' = none)")
    p.add_argument("--stress-ks", type=parse_ks, default=(4,),
                   help="comma list of K to predict on the stress set (default 4; '' = none)")
    p.add_argument("--stress-root", type=Path, default=STRESS_ROOT,
                   help="shared stress sets live in ROOT/eval_<manifest sha12>_seed<seed>/ (default"
                        " $TEAM/stress);"
                        " out/stress_data/ gets the manifest and an images symlink")
    p.add_argument("--no-shared-stress", action="store_true",
                   help="generate the stress set inside --out (1.4 GB per run), as before")
    p.add_argument("--allow-holdout", action="store_true")
    p.add_argument("--train-run", help="path of the training run.json this checkpoint came from")
    p.add_argument("--ablation", choices=ABLATIONS, default="none",
                   help="staff runner ablation for every run (score is null unless none)")
    p.add_argument("--variant", choices=unrolled.VARIANTS, default="looped",
                   help="looped: refiner v1; submission: the staff loader (cli/submission, the hand-in"
                        " model); untied: control C (4 untied cores, K 0,1,2,4); avgpool: E1 control"
                        " (16x16 avg-pool tokeniser, looped K list); both are controls, not submissions;"
                        " v2: arm built from the --train-run config (required)")
    a = p.parse_args()
    rep = evaluate_all(a.checkpoint, a.baseline, a.manifest, a.out, a.stress_seed, a.device,
                       allow_holdout=a.allow_holdout, train_run=a.train_run, keep_probs=a.keep_probs,
                       ablation=a.ablation, variant=a.variant, ks=a.ks, stress_ks=a.stress_ks,
                       stress_root=None if a.no_shared_stress else a.stress_root)
    score = None if rep["score"] is None else round(rep["score"], 3)
    print(json.dumps({k: round(v["overall"]["quality"], 4) for k, v in rep["ordinary"].items()}),
          "stress", json.dumps({k: round(v["overall"]["quality"], 4) for k, v in rep["stress_by_k"].items()}),
          "SCORE", score)


if __name__ == "__main__":
    main()
