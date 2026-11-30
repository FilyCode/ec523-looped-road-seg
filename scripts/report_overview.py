#!/usr/bin/env python3
"""Report overview: one grouped table of every refiner recipe/test on dev, plus per-chapter figures.

Usage: report_overview.py [--runs $TEAM/runs] [--out-md docs/REPORT_OVERVIEW.md]
                          [--fig-dir docs/figures/report] [--no-figures]

Writes <fig-dir>/overview.csv on every run, also with --out-md pointing elsewhere or --no-figures; to
render into scratch without touching the tracked CSV, pass --fig-dir <scratch dir> as well.

Reads (read-only) every <runs>/<run>/run.json whose name is <arm>_s<seed> with arm v2s_*, refiner_v1* or
tblst800_*; the dev report is <run>/eval_dev/report.json, else any <runs>/eval_*/report.json whose
"train_run" names that run (separate eval folders). Long-K curves: eval_dev_longk32/ or eval_dev_longk/
report.json ("K" -> {"A"}) next to the dev report. Seeds of one arm are one row (mean, sd, per seed, n).

Control of a row (derived, not hand-typed; choose_control): adopted-path milestones (MILESTONES) are
compared with the earlier scored milestone whose recipe config differs in the fewest keys (same schedule
first, then any; ties: the later one); every other arm with the scored candidate (milestones + REF_ARMS +
EXTRA_CANDIDATES) of the same (epochs, stop_epoch), first trained no later than CHRONO_SLACK_S after the
arm, whose recipe config differs in the fewest keys (ties: the later candidate; no same-schedule candidate:
any schedule). "change vs control" = the differing config keys (run.json config, flattened; NON_RECIPE keys
ignored). Theme = NAME_THEMES, else the first THEMES entry whose pattern matches a changed key. Verdict:
adopted (milestone), control (reference or placebo), pending (no dev report), removal adopted (every changed
key turns a component off, set -> None/False/0/absent, and the latest scored milestone that started after
the arm has it absent/off: scored_removal), change adopted (every changed key/value is one a scored
milestone introduced and no later milestone overwrote; removals that a milestone made count), else not
adopted.
Reference recipe (adopted_then): the scored milestone, other than the arm, current at the arm's first start
(latest first start not after it), the latest one with the arm's (epochs, stop_epoch) if there is one,
else the current one (the column says which; a row older than every milestone uses the earliest).
"Δ vs adopted recipe then" = Δ vs the reference, same rule.
Both Δ columns are computed on the seeds the arm and the comparison have in common (mean of the per-seed
differences; the "Δ basis" columns print shared/arm seeds). With no shared seed the Δ is the difference of
the two means over different seeds and the basis column says "UNPAIRED" (seed sd is ~0.25-0.3 score points,
so an unpaired Δ is not comparable to a paired one).
Steps = last step of loss_log.json (mean over seeds), else (stop_epoch or epochs) x copies.n;
"steps confound" lists the references (control, adopted recipe then) that the arm trains more than STEP_TOL
times as many steps as. Decision ref = the DECISIONS.md sections whose text names the arm (stem without
"v2s_", word-bounded): first match with its title line, later matches by number.

A_K = ordinary[K].overall.quality x 100 (staff quality, dev). G = A4 - A1. Score = report "score".
CHAPTERS / RECIPES / FINAL_CANDIDATES below map arms to figure chapters; edit them, not the plotting code.
"""

import argparse
import csv
import re
import statistics
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from scripts import _bootstrap, plot_curve
    from scripts.midway_figures import OI
    from scripts.results_tables import dig, read
except ImportError:
    import _bootstrap
    import plot_curve
    from midway_figures import OI
    from results_tables import dig, read

REPO = _bootstrap.REPO
RUNS = Path("/projectnb/ec523kb/students/phitro/team_shared/runs")
RUN_RE = re.compile(r"^(?P<arm>(?:v2s_|refiner_v1|tblst800_)[A-Za-z0-9_]*?)_s(?P<seed>\d+)$")
NON_RECIPE = frozenset({"name", "seed", "val_every", "log_gnorm", "overfit", "max_steps"})
KS = (0, 1, 2, 4, 8)
STEP_TOL = 1.02  # loss_log is every 50 steps: ratios within 2 % are the same budget
CHRONO_SLACK_S = 86400  # a control may start up to one day after the arm's last seed (same submission wave)

# ---- arm -> role / chapter config (the only place to move arms) -------------------------------------
# Adopted path, in order (DECISIONS D020, D021, D025, D031, D032, D040, D044, D046, D053, D061);
# label = figure label.
MILESTONES = (
    ("refiner_v1", "refiner_v1"),
    ("v2s_strip", "strip (midway)"),
    ("v2s_k_final", "k_final (wave 2)"),
    ("v2s_w3_gridd4", "gridd4 (wave 3)"),
    ("v2s_w4_rgb", "+RGB readout"),
    ("v2s_w4_rgb_enrich_color", "+colour enrich (30 ep)"),
    ("v2s_w4_rgb_enrich_color_e60s33", "e60 stop 33 (v1)"),
    ("v2s_w5g_prog16", "+prog16 (v2)"),
    ("v2s_w4_rgb_enrich_color_e60s33_val_like", "v1 + val_like H0"),
    ("v2s_w4_rgb_enrich_color_e60s33_v3l", "v1 + DINOv3-L"),
    ("v2s_w5g_prog16_v3l", "v2 + DINOv3-L"),
    ("v2s_w6_lr5e4_hole2_v3l", "+hole loss, lr 5e-4 (D053)"),
    ("v2s_w9_tversky_lr5e4_hole2_v3l", "+Tversky = frozen (D061)"),
)
# Not milestones (2026-11-23): v1 + val_like + DINOv3-L failed its switch rule (D050), and
# v2 + val_like + hole2 was never adopted; both stay FINAL_CANDIDATES, shown as tested arms.
# Cells that are queued/training and have no run folder yet: shown as pending rows (name, what it tests).
PLANNED_ARMS = ()  # 2026-11-28: nothing queued (the w6b runs exist)
REF_ARMS = ("v2s_base", "v2s_w4s_ref", "v2s_w5e_ref", "v2s_w5s_ref")
# Also control candidates, but keep their own verdict: kitchen = base of the k_* ablations (screen.py _K);
# x2_dup / x2r_dup = the two-copies controls (screen.py X2_ARMS / x2r comment).
EXTRA_CANDIDATES = ("v2s_kitchen", "v2s_x2_dup", "v2s_x2r_dup")
# Recipe at each stage for the (b) panels; HIGHEST = best mean score among FINAL_CANDIDATES with >= 2 seeds
# (a ranking by mean, not a decision: gaps between candidates are inside one seed sd).
HIGHEST = "highest dev mean"
RECIPES = {
    "refiner_v1": "refiner_v1",
    "midway": "v2s_strip",
    "v1 (30 ep)": "v2s_w4_rgb_enrich_color",
    "v1": "v2s_w4_rgb_enrich_color_e60s33",
    "v2": "v2s_w5g_prog16",
}
FINAL_CANDIDATES = (
    "v2s_w5g_prog16_v3l",
    "v2s_w5g_prog16_val_like_v3l",
    "v2s_w4_rgb_enrich_color_e60s33_val_like_v3l",
    "v2s_w6b_vl_prog16_hole2",
    "v2s_w6_lr5e4_hole2_v3l",
    "v2s_w9_tversky_lr5e4_hole2_v3l",
)
MIDWAY_SEED = 13  # D020: strip s13 was the midway model
# Arms trained for K=1 only (one-step controls, cap-B): their dev score is measured at K>1, outside the
# trained K, so the (a) "tests" panels do not plot them (REPORT_FACTS 0.4).
K1_ONLY_ARM = re.compile(r"_k1(?!\d)|capb")
K1_ONLY_NOTE = "K=1-trained controls not shown:\nscored outside trained K; see REPORT_FACTS 0.4"
# The frozen final recipe: where HIGHEST resolves to it, the figures call it by this label.
FROZEN_ARM = "v2s_w9_tversky_lr5e4_hole2_v3l"
FROZEN_LABEL = "final (frozen) recipe, DINOv3-L"
FOOTER = "dev 1112 tiles, seeds 11-13, selection-time (KL-147)"
WIDTH_RESULT = "e1_width_recall/result.json"
# Chapters: tests = regex over arm names (first chapter that matches owns the arm); delta_vs = fixed
# reference for panel (a) (None = the row's matched control); second = second panel metric of (a);
# compare = RECIPES keys of panel (b); longk = panel (b) uses long-K curves.
CHAPTERS = (
    {
        "key": "ch1",
        "title": "Before the midway (Oct)",
        "tests": r"^(refiner_v1_.*|v2s_(?!w\d|x\d).*|v2s_w3_.*)$",
        "delta_vs": "refiner_v1",
        "second": "G",
        "compare": ("refiner_v1", "midway"),
        "longk": False,
    },
    {
        "key": "ch2",
        "title": "Wave 4 (early Nov)",
        "tests": r"^v2s_(w4s?_(?!.*(val_like|v3l)).*|x\d.*)$",
        "delta_vs": None,
        "second": "G",
        "compare": ("midway", "v1 (30 ep)", "v1"),
        "longk": False,
    },
    {
        "key": "ch3",
        "title": "Making the loop work (mid Nov)",
        "tests": r"^v2s_(w5k_.*|w5[efg]_(stay|prog16|k8).*|w5s_randk8|w6_hole.*)$",
        "delta_vs": None,
        "second": "K8-K4",
        "compare": ("v1", "v2"),
        "longk": True,
    },
    {
        "key": "ch4",
        "title": "Encoder and first guess (late Nov)",
        "tests": r"^(v2s_|refiner_v1_|tblst800_).*$",
        "delta_vs": None,
        "second": "G",
        "compare": ("v1", "v2", HIGHEST),
        "longk": False,
    },
)
SUMMARY_RECIPES = ("midway", "v1", "v2", HIGHEST)
# Architecture search (Ch1 panel c and its md section): ch1 rows whose changed keys match ARCH_KEYS; a
# "variant" change counts only to a value outside ARCH_PLAIN_VARIANTS (looped/v2 are the plain builders).
ARCH_KEYS = r"^(model\.|v2\.(local|ffn|smooth|smooth_k|axial|gate|readout|state|ytok|cap|damp)$|variant$)"
ARCH_PLAIN_VARIANTS = ("looped", "v2")
# Theme of a changed config key (first match wins); a regex over the flattened key.
NAME_THEMES = (
    (r"^refiner_v1_(k1|untied|nofb|cap16k4|capb|avgpool)$", "v1 controls (A/B/C, 2c, E1, E3)"),
    (r"^v2s_w9_tversky_lr5e4_hole2_k1_v3l$", "one-step control on the frozen recipe (D060)"),
)
THEMES = (
    ("H0 / encoder", r"^(encoder|baseline_sha256|fold_heads)"),
    ("core dropout", r"^core_dropout"),
    ("regulariser (SAM/distill)", r"^(sam|self_distill|distill)"),
    ("empty tiles / negatives", r"^(neg_topk|wipe|blank|empty)"),
    ("hole loss", r"^interior_w"),
    ("loop stabiliser", r"^(stay_w|random_k|p_k6|grad_accum|progress|late_fixed_point|state_noise|v2\.damp)"),
    (
        "loss variant",
        r"(lovasz|cldice|skel|edge|conn|loss_weights|step_weights|aux|label_smooth|ceil|resid|tversky)",
    ),
    (
        "optimisation basics",
        r"^(lr|weight_decay|ema_decay|warmup_steps|cooldown_epochs|grad_clip|batch_size)$",
    ),
    ("schedule", r"^(epochs|stop_epoch)$"),
    ("architecture / readout", r"^v2\.rgb_detail"),
    (
        "augmentation / input",
        r"(copies|feat_mask|enrich|grid_flip|rotate|mirror|flip|y0_noise|stress|subset|cache|rgb)",
    ),
    ("architecture / readout", r"^(v2|model|variant|detail)"),
)
STAGES = (
    (r"^refiner_v1", "v1 controls (Oct)"),
    (r"^v2s_k_", "wave 2 kitchen ablation"),
    (r"^v2s_w3_", "wave 3"),
    (r"^v2s_w4s_", "wave 4 short (10 ep)"),
    (r"^v2s_x\d", "wave 4 enrichment x2"),
    (r"^v2s_w4_", "wave 4"),
    (r"^v2s_w5[beklrs]_", "wave 5 screen"),
    (r"^v2s_w5f_", "wave 5 (30 ep)"),
    (r"^v2s_w5g_", "wave 5 final schedule"),
    (r"^v2s_w6b_", "wave 6b"),
    (r"^v2s_w6_", "wave 6"),
    (r"^v2s_w7_", "wave 7"),
    (r"^v2s_w9_", "wave 9 (freeze)"),
    (r"^v2s_w10_", "wave 10 (final model)"),
    (r"^v2s_w11_", "wave 11 (controls on final recipe)"),
    (r"^tblst800_", "core dropout (Tony)"),
    (r"^v2s_", "wave 2"),
)


@dataclass
class Run:
    name: str
    seed: int
    config: dict
    gpu_hours: float | None
    peak_gib: float | None = None
    t_start: float | None = None  # earliest run.json segments[].t_start
    steps: int | None = None  # last step in loss_log.json
    report: dict | None = None
    report_src: str | None = None
    longk: dict = field(default_factory=dict)  # K -> A (fraction)



def _tick_label(stage, arm, width=14):
    """Stage name over the arm name, the arm wrapped at underscores so neighbouring ticks do not overlap."""
    lines, cur = [], ""
    for part in arm.removeprefix("v2s_").split("_"):
        piece = part if not cur else cur + "_" + part
        if cur and len(piece) > width:
            lines.append(cur + "_")
            cur = part
        else:
            cur = piece
    lines.append(cur)
    return "\n".join([stage, *lines])

def parse_name(name):
    """(arm, seed) of a run directory name, or None for smoke/probe/analysis/eval folders."""
    m = RUN_RE.match(name)
    return (m["arm"], int(m["seed"])) if m else None


def _longk(report_dir):
    """K -> A from the longest eval_dev_longk*/report.json next to a dev report ({} if none)."""
    best = {}
    for sub in ("eval_dev_longk32", "eval_dev_longk"):
        state, rep = read(report_dir / sub / "report.json")
        if state == "ok" and isinstance(rep.get("K"), dict) and len(rep["K"]) > len(best):
            best = {int(k): v["A"] for k, v in rep["K"].items() if isinstance(v, dict) and "A" in v}
    return best


def load_runs(runs_dir):
    """({arm: {seed: Run}}, skipped [(path, reason)]). Missing/unreadable run.json and unreadable
    report.json are listed in skipped, not fatal."""
    runs_dir = Path(runs_dir)
    skipped, by_name = [], {}
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        parsed = parse_name(d.name)
        if parsed is None:
            continue
        state, rj = read(d / "run.json")
        if state != "ok" or not isinstance(dig(rj, "config"), dict):
            skipped.append((str(d / "run.json"), state if state != "ok" else "no config"))
            continue
        starts = [
            g["t_start"] for g in rj.get("segments") or [] if isinstance(g.get("t_start"), (int, float))
        ]
        run = Run(
            d.name,
            parsed[1],
            rj["config"],
            rj.get("gpu_hours"),
            rj.get("peak_cuda_gib"),
            min(starts) if starts else None,
        )
        state, ll = read(d / "loss_log.json")
        if state == "ok" and isinstance(ll, list) and ll and isinstance(ll[-1], dict):
            run.steps = ll[-1].get("step")
        state, rep = read(d / "eval_dev" / "report.json")
        if state == "ok" and isinstance(rep.get("score"), (int, float)):
            run.report, run.report_src, run.longk = rep, str(d / "eval_dev" / "report.json"), _longk(d)
        elif state == "error":
            skipped.append((str(d / "eval_dev" / "report.json"), state))
        by_name[d.name] = (parsed[0], run)
    for ev in sorted(runs_dir.glob("eval_*/report.json")):
        state, rep = read(ev)
        if state != "ok" or not isinstance(rep.get("score"), (int, float)) or not rep.get("train_run"):
            continue
        owner = by_name.get(Path(rep["train_run"]).parent.name)
        if owner and owner[1].report is None:
            owner[1].report, owner[1].report_src, owner[1].longk = rep, str(ev), _longk(ev.parent)
    arms = {}
    for arm, run in by_name.values():
        arms.setdefault(arm, {})[run.seed] = run
    return arms, skipped


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def recipe(config):
    return {k: v for k, v in flatten(config).items() if k.split(".")[0] not in NON_RECIPE}


def config_diff(ctrl_cfg, arm_cfg):
    """{key: (control value, arm value)} over flattened recipe keys that differ (absent = None)."""
    a, b = recipe(ctrl_cfg), recipe(arm_cfg)
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def _short(v):
    return v[:8] if isinstance(v, str) and len(v) == 64 else v


def diff_text(diff):
    return "; ".join(f"{k}: {_short(c)}→{_short(a)}" for k, (c, a) in diff.items()) or "(same config)"


def _mean(vals):
    return statistics.fmean(vals) if vals else None


def _sd(vals):
    return statistics.stdev(vals) if len(vals) > 1 else None


@dataclass
class Arm:
    name: str
    runs: dict  # seed -> Run
    config: dict = field(init=False)

    def __post_init__(self):
        self.config = self.runs[min(self.runs)].config

    def scores(self):
        return {s: r.report["score"] for s, r in sorted(self.runs.items()) if r.report}

    def a(self, k):
        """{seed: A_K x 100} for seeds whose report has ordinary K."""
        out = {}
        for s, r in sorted(self.runs.items()):
            v = dig(r.report, "ordinary", str(k), "overall", "quality") if r.report else None
            if v is not None:
                out[s] = 100 * v
        return out

    def a_diff(self, k_hi, k_lo):
        hi, lo = self.a(k_hi), self.a(k_lo)
        return {s: hi[s] - lo[s] for s in hi if s in lo}

    def schedule(self):
        return self.config.get("epochs"), self.config.get("stop_epoch")

    def gpu_hours(self):
        return _mean([r.gpu_hours for r in self.runs.values() if isinstance(r.gpu_hours, (int, float))])

    def started(self):
        """(first, last) training start time over seeds, None where unknown."""
        ts = [r.t_start for r in self.runs.values() if r.t_start is not None]
        return (min(ts), max(ts)) if ts else (None, None)

    def steps(self):
        """Optimizer steps: seed mean of the last loss_log step, else (stop_epoch or epochs) x copies.n."""
        logged = [r.steps for r in self.runs.values() if isinstance(r.steps, (int, float))]
        if len(logged) == len(self.runs):
            return _mean(logged)
        ep, stop = self.schedule()
        copies = self.config.get("copies")
        n = copies.get("n", 1) if isinstance(copies, dict) else 1
        return (stop or ep or 0) * n or None

    def peak_gib(self):
        return _mean([r.peak_gib for r in self.runs.values() if isinstance(r.peak_gib, (int, float))])


def choose_control(arm, arms, candidates, same_schedule=True, chronological=True):
    """Candidate (not arm itself, with dev scores; if chronological, first started no later than
    CHRONO_SLACK_S after the arm's last seed) with the fewest differing recipe keys, ties -> the later
    candidate. Candidates must share (epochs, stop_epoch) unless same_schedule is False. None if none."""
    best, best_key = None, None
    arm_last = arm.started()[1]
    for i, c in enumerate(candidates):
        if c == arm.name or c not in arms or not arms[c].scores():
            continue
        if same_schedule and arms[c].schedule() != arm.schedule():
            continue
        c_first = arms[c].started()[0]
        if (
            chronological
            and arm_last is not None
            and c_first is not None
            and c_first > arm_last + CHRONO_SLACK_S
        ):
            continue
        diff = config_diff(arms[c].config, arm.config)
        key = (len(diff), -i)
        if best_key is None or key < best_key:
            best, best_key = c, key
    return best


def adopted_then(arm, arms, ms):
    """(reference milestone, same_schedule) for `arm`: among scored milestones other than arm that started
    no later than the arm's first start (all of them if either time is unknown, the earliest if none),
    the latest with the arm's schedule, else the latest. (None, False) if no scored milestone."""
    cands = [m for m in ms if m != arm.name and arms[m].scores()]
    t0 = arm.started()[0]
    stamped = [m for m in cands if arms[m].started()[0] is not None]
    if not cands:
        return None, False
    if t0 is None or len(stamped) < len(cands):
        before = cands
    else:
        stamped.sort(key=lambda m: arms[m].started()[0])
        before = [m for m in stamped if arms[m].started()[0] <= t0] or stamped[:1]
    same = [m for m in before if arms[m].schedule() == arm.schedule()]
    return (same or before)[-1], bool(same)


def is_off(v):
    return v is None or v is False or v == 0


def scored_removal(diff, arm, arms, ms):
    """True if diff is non-empty, every key goes from set to off (None/False/0/absent) and the latest scored
    milestone that started after the arm's last seed has every key off or absent."""
    if not diff or any(is_off(c) or not is_off(a) for c, a in diff.values()):
        return False
    last = arm.started()[1]
    later = [
        m
        for m in ms
        if arms[m].scores() and None not in (arms[m].started()[0], last) and arms[m].started()[0] > last
    ]
    if not later:
        return False
    final = recipe(arms[max(later, key=lambda m: arms[m].started()[0])].config)
    return all(is_off(final.get(k)) for k in diff)


PAIRED, UNPAIRED, NONE = "paired", "unpaired", "none"


@dataclass(frozen=True)
class Delta:
    """value: mean difference; paired: {seed: difference} over shared seeds; basis: PAIRED (value = mean of
    paired), UNPAIRED (no shared seed: difference of means over different seeds), NONE (a side is empty)."""

    value: float | None
    paired: dict
    basis: str


def delta(arm_scores, ctrl_scores):
    if not arm_scores or not ctrl_scores:
        return Delta(None, {}, NONE)
    paired = {s: arm_scores[s] - ctrl_scores[s] for s in arm_scores if s in ctrl_scores}
    if paired:
        return Delta(_mean(list(paired.values())), paired, PAIRED)
    return Delta(_mean(list(arm_scores.values())) - _mean(list(ctrl_scores.values())), {}, UNPAIRED)


def basis_text(d, n_arm):
    """Cell text of a Delta: shared/arm seeds, or UNPAIRED."""
    if d.basis == PAIRED:
        return f"{len(d.paired)}/{n_arm} seeds shared"
    return "UNPAIRED (no shared seed)" if d.basis == UNPAIRED else ""


def theme_of(diff, name=""):
    for pat, theme in NAME_THEMES:
        if re.search(pat, name):
            return theme
    for theme, pat in THEMES:
        if any(re.search(pat, k) for k in diff):
            return theme
    return "other"


def stage_of(name):
    return next((label for pat, label in STAGES if re.search(pat, name)), "other")


def decision_sections(text):
    """[(D-number, title line, body)] from DECISIONS.md text."""
    parts = re.split(r"^(## D\d+ .*)$", text, flags=re.M)
    return [
        (re.match(r"## (D\d+)", parts[i])[1], parts[i][3:].strip(), parts[i + 1])
        for i in range(1, len(parts) - 1, 2)
    ]


def decision_ref(arm_name, sections):
    stem = arm_name[4:] if arm_name.startswith("v2s_") else arm_name
    pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(stem)}(?![A-Za-z0-9_])")
    hits = [(d, title) for d, title, body in sections if pat.search(title + body)]
    if not hits:
        return ""
    more = ", ".join(d for d, _ in hits[1:])
    return hits[0][1] + (f" (also {more})" if more else "")


def chapter_of(name):
    return next((c["key"] for c in CHAPTERS if re.search(c["tests"], name)), "")


def planned_row(name, note, sections):
    """Pending row of a PLANNED_ARMS cell that has no run folder yet (nothing measured, so no numbers)."""
    none_cols = ("mean", "sd", "delta", "delta_ref", "steps", "A1", "A4", "A8", "G", "K8-K4")
    none_cols += ("gpu_h", "peak_gib")
    return {
        **dict.fromkeys(none_cols),
        "group": "D. pending (no dev report)",
        "stage": stage_of(name),
        "theme": "planned",
        "chapter": chapter_of(name),
        "arm": name,
        "control": "",
        "change": note,
        "encoder": "",
        "epochs": "",
        "stop": None,
        "n": 0,
        "seeds": [],
        "per_seed": {},
        "paired": {},
        "paired_ref": {},
        "delta_basis": "",
        "delta_ref_basis": "",
        "ref": "",
        "ref_same_schedule": False,
        "confound": "",
        "G_seed": {},
        "K8-K4_seed": {},
        "verdict": "pending",
        "decision": decision_ref(name, sections),
        "milestone_index": None,
        "diff": {},
        "sources": [],
    }


def build_rows(runs_dir, decisions_text):
    """(rows, arms, skipped): one row dict per arm; group A = milestones in order, then B, C, D."""
    raw, skipped = load_runs(runs_dir)
    arms = {n: Arm(n, r) for n, r in raw.items()}
    sections = decision_sections(decisions_text)
    ms = [m for m, _ in MILESTONES if m in arms]
    candidates = ms + [r for r in REF_ARMS + EXTRA_CANDIDATES if r in arms]
    live = {}  # key -> repr(value) introduced by a scored milestone and not overwritten by a later one
    ctrl = {}
    for i, m in enumerate(ms):
        ctrl[m] = None
        if i:  # schedule changes along the path: fall back to any schedule
            ctrl[m] = choose_control(arms[m], arms, ms[:i], chronological=False) or choose_control(
                arms[m], arms, ms[:i], same_schedule=False, chronological=False
            )
        if ctrl[m] and arms[m].scores():  # a pending milestone introduces nothing yet
            live.update(
                {k: repr(v) for k, (_, v) in config_diff(arms[ctrl[m]].config, arms[m].config).items()}
            )
    rows = []
    for name, arm in arms.items():
        is_ms = name in ms
        ref, ref_same = adopted_then(arm, arms, ms)
        c = (
            ctrl.get(name)
            if is_ms
            else (
                choose_control(arm, arms, candidates)
                or choose_control(arm, arms, candidates, same_schedule=False)
            )
        )
        diff = config_diff(arms[c].config, arm.config) if c else {}
        scores = arm.scores()
        d = delta(scores, arms[c].scores() if c else {})
        dref = delta(scores, arms[ref].scores() if ref else {})
        confound = [
            f"{lab} {arm.steps() / arms[x].steps():.1f}x steps"
            for lab, x in (("vs control", c), ("vs adopted then", ref))
            if x and arm.steps() and arms[x].steps() and arm.steps() > STEP_TOL * arms[x].steps()
        ]
        g, k84 = arm.a_diff(4, 1), arm.a_diff(8, 4)
        placebo = "placebo" in name
        if is_ms:
            verdict, group = ("adopted" if scores else "pending"), "A. adopted path"
        elif not scores:
            verdict, group = "pending", "D. pending (no dev report)"
        elif name in REF_ARMS or placebo:
            verdict, group = "control", "C. references and placebos"
        elif scored_removal(diff, arm, arms, ms):
            verdict, group = "removal adopted", "B. tried, change later adopted"
        elif diff and all(live.get(k) == repr(v) for k, (_, v) in diff.items()):
            verdict, group = "change adopted", "B. tried, change later adopted"
        else:
            verdict, group = "not adopted", "B. tried, not adopted"
        rows.append(
            {
                "group": group,
                "stage": stage_of(name),
                "theme": "control" if verdict == "control" else theme_of(diff, name),
                "chapter": chapter_of(name),
                "arm": name,
                "control": c or "",
                "change": diff_text(diff) if c else "",
                "encoder": arm.config.get("encoder", ""),
                "epochs": arm.schedule()[0],
                "stop": arm.schedule()[1],
                "n": len(scores),
                "seeds": list(scores),
                "per_seed": scores,
                "mean": _mean(list(scores.values())),
                "sd": _sd(list(scores.values())),
                "delta": d.value,
                "paired": d.paired,
                "delta_basis": basis_text(d, len(scores)),
                "ref": ref or "",
                "ref_same_schedule": ref_same,
                "delta_ref": dref.value,
                "paired_ref": dref.paired,
                "delta_ref_basis": basis_text(dref, len(scores)),
                "steps": arm.steps(),
                "confound": "; ".join(confound),
                "A1": _mean(list(arm.a(1).values())),
                "A4": _mean(list(arm.a(4).values())),
                "A8": _mean(list(arm.a(8).values())),
                "G": _mean(list(g.values())),
                "G_seed": g,
                "K8-K4": _mean(list(k84.values())),
                "K8-K4_seed": k84,
                "gpu_h": arm.gpu_hours(),
                "peak_gib": arm.peak_gib(),
                "verdict": verdict,
                "decision": decision_ref(name, sections),
                "milestone_index": ms.index(name) if is_ms else None,
                "diff": diff,
                "sources": sorted(r.report_src for r in arm.runs.values() if r.report_src),
            }
        )
    rows += [planned_row(n, note, sections) for n, note in PLANNED_ARMS if n not in arms]
    rows.sort(
        key=lambda r: (
            r["group"],
            r["milestone_index"] if r["milestone_index"] is not None else 0,
            r["theme"],
            r["stage"],
            r["arm"],
        )
    )
    return rows, arms, skipped


def is_arch(r, chapter="ch1"):
    """Row of the architecture search: in `chapter`, not a control, a changed key matching ARCH_KEYS."""
    if r["chapter"] != chapter or r["verdict"] == "control":
        return False
    return any(
        re.search(ARCH_KEYS, k) and not (k == "variant" and a in ARCH_PLAIN_VARIANTS)
        for k, (_, a) in r["diff"].items()
    )


def final_recipe(rows):
    """Arm with the highest mean score among FINAL_CANDIDATES with >= 2 seeds reported (None if none). A
    ranking, not a decision: it does not test the gap against seed noise."""
    ok = [r for r in rows if r["arm"] in FINAL_CANDIDATES and r["n"] >= 2]
    return max(ok, key=lambda r: r["mean"])["arm"] if ok else None


def recipe_arms(rows):
    out = dict(RECIPES)
    fin = final_recipe(rows)
    if fin:
        out[HIGHEST] = fin
    return out


# ---- rendering ---------------------------------------------------------------------------------------
def f(v, nd=3, sign=False):
    if v is None:
        return ""
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


COLUMNS = (
    ("group", "group"),
    ("stage", "stage"),
    ("theme", "theme"),
    ("arm", "arm / recipe"),
    ("change", "change vs control"),
    ("control", "control"),
    ("encoder", "encoder"),
    ("sched", "epochs/stop"),
    ("n", "n"),
    ("score", "score mean (sd)"),
    ("per_seed", "per seed"),
    ("delta", "Δ vs control"),
    ("delta_basis", "Δ basis (control)"),
    ("ref", "reference recipe (adopted then)"),
    ("delta_ref", "Δ vs adopted recipe then"),
    ("delta_ref_basis", "Δ basis (adopted then)"),
    ("steps", "steps"),
    ("confound", "copies/steps confound"),
    ("A1", "A1"),
    ("A4", "A4"),
    ("G", "G=A4−A1"),
    ("K8-K4", "A8−A4"),
    ("gpu_h", "GPU-h/run"),
    ("peak", "peak GiB"),
    ("verdict", "verdict"),
    ("decision", "decision ref (first mention)"),
)


def cells(r):
    return {
        "group": r["group"],
        "stage": r["stage"],
        "theme": r["theme"],
        "arm": r["arm"],
        "change": r["change"],
        "control": r["control"],
        "encoder": r["encoder"],
        "sched": f"{r['epochs']}/{r['stop'] or '-'}",
        "n": str(r["n"]),
        "score": (f(r["mean"]) + (f" ({f(r['sd'])})" if r["sd"] is not None else ""))
        if r["n"]
        else "pending",
        "per_seed": " ".join(f"s{s}:{f(v)}" for s, v in r["per_seed"].items()),
        "delta": f(r["delta"], sign=True),
        "delta_basis": r["delta_basis"],
        "ref": r["ref"] + ("" if r["ref_same_schedule"] or not r["ref"] else " (other schedule)"),
        "delta_ref": f(r["delta_ref"], sign=True),
        "delta_ref_basis": r["delta_ref_basis"],
        "steps": f(r["steps"], 0),
        "confound": r["confound"],
        "A1": f(r["A1"], 2),
        "A4": f(r["A4"], 2),
        "G": f(r["G"], 2, True),
        "K8-K4": f(r["K8-K4"], 2, True),
        "gpu_h": f(r["gpu_h"], 2),
        "peak": f(r["peak_gib"], 1),
        "verdict": r["verdict"],
        "decision": r["decision"],
    }


def _md_cell(s):
    return str(s).replace("|", "\\|")


def md_table(rows, cols=COLUMNS):
    out = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        c = cells(r)
        out.append("| " + " | ".join(_md_cell(c[k]) for k, _ in cols) + " |")
    return out


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([h for _, h in COLUMNS] + ["sources"])
        for r in rows:
            c = cells(r)
            w.writerow([c[k] for k, _ in COLUMNS] + [" ".join(r["sources"])])


# ---- figures -----------------------------------------------------------------------------------------
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
PALETTE = (
    OI["black"],
    OI["blue"],
    OI["orange"],
    OI["green"],
    OI["verm"],
    OI["purple"],
    OI["sky"],
    OI["grey"],
)
VERDICT_ORDER = ("adopted", "change adopted", "removal adopted", "not adopted", "control", "pending")
VERDICT_COLOUR = {
    "adopted": OI["green"],
    "change adopted": OI["green"],
    "removal adopted": OI["blue"],
    "not adopted": OI["grey"],
    "control": OI["black"],
    "pending": OI["sky"],
}


def verdict_face(verdict):
    """Marker face colour: "change adopted" is hollow green, every other verdict is filled."""
    return "none" if verdict == "change adopted" else VERDICT_COLOUR[verdict]


def verdict_handles(verdicts):
    """Legend handles for every verdict in `verdicts`, in VERDICT_ORDER."""
    present = set(verdicts)
    return [
        plt.Line2D(
            [], [], marker="D", ls="", mfc=verdict_face(v), mec=VERDICT_COLOUR[v], mew=1.4, label=v
        )
        for v in VERDICT_ORDER
        if v in present
    ]


def split_k1_only(rows):
    """(kept, dropped): rows of arms outside / inside K1_ONLY_ARM."""
    return (
        [r for r in rows if not K1_ONLY_ARM.search(r["arm"])],
        [r for r in rows if K1_ONLY_ARM.search(r["arm"])],
    )


def stage_label(lab, arm):
    """HIGHEST names no recipe; where it resolves to the frozen final recipe, say so."""
    return FROZEN_LABEL if lab == HIGHEST and arm == FROZEN_ARM else lab


def save(fig, fig_dir, stem, written, footer=None):
    if footer:
        fig.text(0.99, 0.005, footer, ha="right", va="bottom", fontsize=9, color=OI["grey"])
        fig.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        fig.tight_layout()
    for ext in ("png", "pdf"):
        p = fig_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=150)
        written.append(p)
    plt.close(fig)


def by_arm(rows):
    return {r["arm"]: r for r in rows}


def plot_tests(chapter, rows, fig_dir, written):
    """Panel (a): per tested arm, Δscore vs reference (per-seed paired dots + mean) and a second metric."""
    idx = by_arm(rows)
    sel = [r for r in rows if r["chapter"] == chapter["key"] and r["n"]]
    ref = chapter["delta_vs"]
    if ref:
        sel = [r for r in sel if r["arm"] != ref]
    sel, k1_only = split_k1_only(sel)
    if not sel:
        return None
    sel.sort(key=lambda r: (r["theme"], r["arm"]), reverse=True)

    def dvals(r):
        if ref and ref in idx:
            d = delta(r["per_seed"], idx[ref]["per_seed"])
            return d.value, d.paired
        return r["delta"], r["paired"]

    second = chapter["second"]
    h = max(4.0, 0.28 * len(sel) + 1.5)
    fig, axes = plt.subplots(1, 2, figsize=(14, h), sharey=True)
    ys = range(len(sel))
    for y, r in zip(ys, sel, strict=True):
        col, face = VERDICT_COLOUR[r["verdict"]], verdict_face(r["verdict"])
        d, paired = dvals(r)
        axes[0].scatter(list(paired.values()), [y] * len(paired), s=14, color=col, alpha=0.6)
        if d is not None:
            axes[0].scatter(
                [d], [y], marker="D", s=36, facecolor=face, edgecolor=col if face == "none" else "black",
                linewidth=1.2 if face == "none" else 0.5,
            )
        if r["delta_ref"] is not None:
            axes[0].scatter(
                [r["delta_ref"]], [y], marker="s", s=44, facecolor="none", edgecolor=OI["verm"], linewidth=1.6
            )
        sv = r["G_seed"] if second == "G" else r["K8-K4_seed"]
        axes[1].scatter(list(sv.values()), [y] * len(sv), s=14, color=col, alpha=0.6)
        if sv:
            axes[1].scatter(
                [_mean(list(sv.values()))], [y], marker="D", s=36, facecolor=face,
                edgecolor=col if face == "none" else "black", linewidth=1.2 if face == "none" else 0.5,
            )
    axes[0].set_yticks(
        list(ys),
        [f"{r['arm'].removeprefix('v2s_')}{' *' if r['confound'] else ''}  [{r['theme']}]" for r in sel],
        fontsize=9,
    )
    for ax in axes:
        ax.axvline(0, color=OI["black"], linewidth=0.8)
    axes[0].set_xlabel(f"Δ score vs {ref.removeprefix('v2s_') if ref else 'matched control'} (dev)")
    axes[1].set_xlabel("G = A4 − A1 (×100)" if second == "G" else "A8 − A4 (×100)")
    handles = verdict_handles(r["verdict"] for r in sel)
    handles.append(
        plt.Line2D(
            [], [], marker="s", ls="", mfc="none", mec=OI["verm"], mew=1.6, label="Δ vs adopted recipe then"
        )
    )
    handles.append(plt.Line2D([], [], ls="", label="* more steps than a reference"))
    axes[1].legend(
        handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9, frameon=False
    )
    if k1_only:
        axes[0].text(
            0.01, 0.995, K1_ONLY_NOTE, transform=axes[0].transAxes, ha="left", va="top", fontsize=9,
            color=OI["grey"],
        )
    stem = f"{chapter['key']}_a_tests"
    save(fig, fig_dir, stem, written)
    return stem, sel


def plot_arch(rows, fig_dir, written):
    """Ch1 panel c: Δ dev score vs matched control per architecture variant, peak GiB annotated."""
    sel = sorted([r for r in rows if is_arch(r) and r["n"]], key=lambda r: r["delta"] or 0)
    if not sel:
        return None
    fig, ax = plt.subplots(figsize=(11, max(4.0, 0.3 * len(sel) + 1.5)))
    for y, r in enumerate(sel):
        col, face = VERDICT_COLOUR[r["verdict"]], verdict_face(r["verdict"])
        ax.scatter(list(r["paired"].values()), [y] * len(r["paired"]), s=14, color=col, alpha=0.6)
        if r["delta"] is not None:
            ax.scatter(
                [r["delta"]], [y], marker="D", s=40, facecolor=face,
                edgecolor=col if face == "none" else "black", linewidth=1.2 if face == "none" else 0.5,
            )
        if r["peak_gib"] is not None:
            ax.annotate(
                f"{r['peak_gib']:.1f} GiB",
                (1.01, y),
                xycoords=("axes fraction", "data"),
                va="center",
                fontsize=8,
                color=OI["grey"],
            )
    ax.set_yticks(
        range(len(sel)),
        [f"{r['arm'].removeprefix('v2s_')} (vs {r['control'].removeprefix('v2s_')})" for r in sel],
        fontsize=9,
    )
    ax.axvline(0, color=OI["black"], linewidth=0.8)
    ax.set_xlabel("Δ dev score vs matched control (per-seed paired dots, diamond = mean difference)")
    handles = verdict_handles(r["verdict"] for r in sel)
    ax.legend(handles=handles, loc="lower right", fontsize=9, frameon=False)
    save(fig, fig_dir, "ch1_c_architecture", written)
    return "ch1_c_architecture", sel


def _a_curve(arm, ks, longk):
    """(ks, mean A x100, n seeds per K) over the seeds that have each K."""
    xs, ms, ns = [], [], []
    for k in ks:
        vals = (
            [100 * r.longk[k] for r in arm.runs.values() if k in r.longk]
            if longk
            else list(arm.a(k).values())
        )
        if vals:
            xs.append(k)
            ms.append(_mean(vals))
            ns.append(len(vals))
    return xs, ms, ns


def plot_compare(names, rows, arms, fig_dir, stem, written, longk=False):
    """Panel (b): score per seed for each recipe, and quality vs K (seed mean)."""
    idx = by_arm(rows)
    present = [(lab, a) for lab, a in names if a in idx]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.4]})
    present = [(stage_label(lab, a), a) for lab, a in present]
    kmax = 0
    for i, (lab, a) in enumerate(present):
        r, col = idx[a], PALETTE[i % len(PALETTE)]
        ax0.scatter([i] * r["n"], list(r["per_seed"].values()), color=col, s=30, alpha=0.7)
        if r["mean"] is not None:
            ax0.hlines(r["mean"], i - 0.25, i + 0.25, color=col, linewidth=2.5)
            ax0.annotate(f"{r['mean']:.2f}", (i + 0.28, r["mean"]), va="center", fontsize=10)
        else:
            ax0.annotate("pending", (i, ax0.get_ylim()[0]), ha="center", fontsize=10)
        if a == RECIPES["midway"] and MIDWAY_SEED in r["per_seed"]:
            ax0.scatter([i], [r["per_seed"][MIDWAY_SEED]], marker="*", s=140, color=col, edgecolor="black")
        ks = range(0, 33) if longk else KS
        xs, ms, ns = _a_curve(arms[a], ks, longk) if a in arms else ([], [], [])
        if xs:
            kmax = max(kmax, xs[-1])
            ax1.plot(
                xs, ms, marker="o", ms=3 if longk else 5, color=col,
                label=f"{lab} (n={min(ns)}–{max(ns)})" if min(ns) != max(ns) else f"{lab} (n={ns[0]})",
            )
    ax0.set_xticks(
        range(len(present)), [_tick_label(lab, a) for lab, a in present], fontsize=9
    )
    ax0.set_xlim(-0.5, len(present) - 0.3)
    ax0.set_ylabel("dev score")
    ax1.set_xlabel("K (refinement steps)")
    ax1.set_ylabel("dev quality A_K (×100)")
    ax1.set_xlim(-0.3, kmax + 0.3)
    if ax1.get_legend_handles_labels()[0]:
        ax1.legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    save(fig, fig_dir, stem, written, footer=FOOTER)


def plot_thin_roads(runs_dir, fig_dir, written):
    """Ch1: narrow/wide skeleton recall at K1 and K4, looped main vs avgpool (E1 width recall result)."""
    state, res = read(Path(runs_dir) / WIDTH_RESULT)
    if state != "ok":
        return None
    seeds, ks = res.get("seeds", []), res.get("ks", [])
    fig, ax = plt.subplots(figsize=(8, 5))
    for arm, col in (("main", OI["blue"]), ("avgpool", OI["orange"])):
        for b, ls in (("narrow_recall", "-"), ("wide_recall", "--")):
            pts = [[dig(res, "metrics", f"normal/{arm}/s{s}/K{k}/all", b) for k in ks] for s in seeds]
            pts = [p for p in pts if None not in p]
            if not pts:
                continue
            m = [100 * _mean([p[i] for p in pts]) for i in range(len(ks))]
            ax.plot(ks, m, ls=ls, marker="o", color=col)
            ax.annotate(
                f"{arm} {b.split('_')[0]} (n={len(pts)})",
                (ks[-1], m[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=10,
                color=col,
            )
    ax.set_xticks(ks)
    ax.set_xlabel("K")
    ax.set_ylabel("skeleton recall (×100)")
    ax.margins(x=0.5)
    save(fig, fig_dir, "ch1_a_thin_roads", written)
    return "ch1_a_thin_roads"


def epoch_loss(arm, runs_dir):
    """(epochs, seed-mean, min, max, n) of per-epoch mean logged train loss
    (plot_curve.per_epoch_train_loss)."""
    per = []
    for r in arm.runs.values():
        state, log = read(Path(runs_dir) / r.name / "loss_log.json")
        if state != "ok" or not log:
            continue
        try:
            spe = plot_curve.steps_per_epoch(Path(runs_dir) / r.name)
        except (ValueError, KeyError, OSError):
            continue
        per.append(dict(plot_curve.per_epoch_train_loss(log, spe)))
    if not per:
        return None
    eps = sorted(set.intersection(*(set(p) for p in per)))
    vals = [[p[e] for p in per] for e in eps]
    return eps, [_mean(v) for v in vals], [min(v) for v in vals], [max(v) for v in vals], len(per)


def plot_summary(rows, arms, rec, runs_dir, fig_dir, written):
    idx = by_arm(rows)
    present = [
        (stage_label(lab, rec[lab]), rec[lab]) for lab in SUMMARY_RECIPES if lab in rec and rec[lab] in idx
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, key, ylab in (
        (axes[0], "per_seed", "dev score"),
        (axes[1], "G_seed", "G = A4 − A1 (×100)"),
        (axes[2], "K8-K4_seed", "A8 − A4 (×100)"),
    ):
        for i, (_, a) in enumerate(present):
            vals = list(idx[a][key].values())
            ax.scatter([i] * len(vals), vals, color=PALETTE[i], s=30, alpha=0.7)
            if vals:
                ax.hlines(_mean(vals), i - 0.25, i + 0.25, color=PALETTE[i], linewidth=2.5)
                ax.annotate(f"{_mean(vals):.2f}", (i + 0.28, _mean(vals)), va="center", fontsize=10)
        ax.set_xticks(
            range(len(present)), [_tick_label(lab, a) for lab, a in present], fontsize=8
        )
        ax.set_xlim(-0.5, len(present) - 0.2)
        ax.set_ylabel(ylab)
        if key != "per_seed":
            ax.axhline(0, color=OI["black"], linewidth=0.8)
    save(fig, fig_dir, "ch5_a_recipes", written, footer=FOOTER)

    fig, axes = plt.subplots(1, len(present), figsize=(4.2 * len(present), 4.5))
    loss_n = {}
    for i, (lab, a) in enumerate(present):
        ax = axes[i]
        el = epoch_loss(arms[a], runs_dir)
        if el:
            eps, m, lo, hi, n = el
            ax.plot(eps, m, color=PALETTE[i])
            ax.fill_between(eps, lo, hi, color=PALETTE[i], alpha=0.25, linewidth=0)
            loss_n[lab] = n
        ax.set_title(f"{lab}\n{a.removeprefix('v2s_')}", fontsize=9)
        ax.set_xlabel("epoch")
        ax.set_ylabel("train loss (own loss definition)")
    save(fig, fig_dir, "ch5_b_curves", written)
    return present, loss_n


# ---- document ----------------------------------------------------------------------------------------
def git_sha():
    try:
        return subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def render(rows, skipped, runs_dir, figs, sha):
    out = [
        "# Report overview (dev)",
        "",
        f"Generated by `scripts/report_overview.py` at {sha}; do not edit by hand. Source: `{runs_dir}` "
        "(run.json, eval_dev/report.json or eval_*/report.json via train_run). CSV: "
        "`docs/figures/report/overview.csv`.",
        "",
        "Columns: score = staff dev score (report `score`); A_K = ordinary[K] quality ×100; G = A4 − A1; "
        "Δ vs control = mean over the seeds arm and control share of (arm − control); the Δ basis column "
        "gives shared/arm seeds and says UNPAIRED where there is no shared seed (then the difference of "
        "means "
        "over different seeds; seed sd is ~0.25–0.3, so do not compare it to a paired Δ); "
        "Δ vs adopted recipe then = the same rule against the adopted milestone current at the arm's first "
        "start "
        "(same schedule if one exists; column reference recipe); steps = last logged optimizer step (seed "
        "mean), copies/steps confound = more steps than the control or that reference; change vs control = "
        "differing "
        "run.json config keys (control → arm). Control, theme and verdict rules: module docstring.",
        "",
    ]
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    counts = ", ".join(f"{g}: {len(v)}" for g, v in sorted(groups.items()))
    out += [f"Rows: {len(rows)} arms ({counts}). Skipped unreadable files: {len(skipped)}.", ""]
    for g in sorted(groups):
        out += [f"## {g}", ""] + md_table(groups[g]) + [""]
    arch = [r for r in rows if is_arch(r)]
    out += (
        [
            "## Architecture search (chapter 1)",
            "",
            f"{len(arch)} rows: chapter-1 arms whose changed keys match `{ARCH_KEYS}` (variant only to a "
            "value "
            f"other than {', '.join(ARCH_PLAIN_VARIANTS)}). Same columns as above.",
            "",
        ]
        + md_table(arch)
        + [""]
    )
    if skipped:
        out += ["## Skipped files", ""] + [f"- `{p}`: {why}" for p, why in skipped] + [""]
    out += ["## Figures (by chapter)", ""]
    for title, items in figs:
        out += [f"### {title}", ""]
        for stem, caption in items:
            out += [
                f"![{stem}](figures/report/{stem}.png)",
                "",
                f"`docs/figures/report/{stem}.png` / `.pdf`: {caption}",
                "",
            ]
    return "\n".join(out) + "\n"


def make_figures(rows, arms, runs_dir, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    written, figs = [], []
    rec = recipe_arms(rows)
    idx = by_arm(rows)

    def nlist(names):
        return ", ".join(f"{a} n={idx[a]['n']}" for _, a in names if a in idx)

    for ch in CHAPTERS:
        items = []
        res = plot_tests(ch, rows, fig_dir, written)
        if res:
            stem, sel = res
            ref = ch["delta_vs"] or "each row's matched control (table column `control`)"
            items.append(
                (
                    stem,
                    f"left: Δ dev score vs {ref}, small dots = per-seed paired differences, diamond "
                    f"= mean difference (Δ vs control), open red square = mean difference vs the adopted "
                    f"recipe current at the arm's run date (table columns `reference recipe`, `Δ vs adopted "
                    f"recipe then`; both are shown, neither replaces the other), * on the label = the arm "
                    f"trains more steps than a reference (table column `copies/steps confound`); right: "
                    f"{'G = A4 − A1' if ch['second'] == 'G' else 'A8 − A4'} per "
                    f"seed (×100) with mean; colour = verdict column. {len(sel)} arms (chapter regex "
                    f"`{ch['tests']}`), seeds per arm in the table.",
                )
            )
        if ch["key"] == "ch1":
            stem = plot_thin_roads(runs_dir, fig_dir, written)
            items.append(
                (
                    stem,
                    f"narrow (solid) and wide (dashed) skeleton recall at K1 and K4, seed mean, "
                    f"refiner_v1 (main) vs avgpool tokeniser; source `{runs_dir}/{WIDTH_RESULT}` "
                    "(scripts/width_recall.py).",
                )
                if stem
                else ("(none)", f"thin-road panel skipped: `{WIDTH_RESULT}` not readable.")
            )
        if ch["key"] == "ch1":
            res = plot_arch(rows, fig_dir, written)
            if res:
                items.append(
                    (
                        res[0],
                        f"Δ dev score vs each row's matched control for {len(res[1])} architecture "
                        "variants (rows of the md section 'Architecture search'); filled green = adopted, "
                        "hollow green = change adopted; right margin = mean peak_cuda_gib of the arm's "
                        "runs (run.json). Parameter "
                        "counts are not recorded in run.json and are not shown.",
                    )
                )
        names = [(lab, rec[lab]) for lab in ch["compare"] if lab in rec]
        stem = f"{ch['key']}_b_recipes"
        plot_compare(names, rows, arms, fig_dir, stem, written, longk=ch["longk"])
        kdesc = (
            "K 0..32 from eval_dev_longk32 / eval_dev_longk (seeds that have it)"
            if ch["longk"]
            else "K in 0,1,2,4,8 from eval_dev ordinary"
        )
        star = f", star = midway seed s{MIDWAY_SEED}" if any(a == RECIPES["midway"] for _, a in names) else ""
        items.append(
            (
                stem,
                f"left: dev score per seed (dots), mean (bar){star}; "
                f"right: quality A_K (×100) seed mean, {kdesc}. Recipes: {nlist(names)}.",
            )
        )
        figs.append((f"{ch['key']}: {ch['title']}", items))
    present, loss_n = plot_summary(rows, arms, rec, runs_dir, fig_dir, written)
    figs.append(
        (
            "ch5: Summary",
            [
                (
                    "ch5_a_recipes",
                    f"dev score, G = A4 − A1 and A8 − A4 per seed (dots) and mean (bar) for "
                    f"{nlist(present)}.",
                ),
                (
                    "ch5_b_curves",
                    "per recipe: train loss per epoch = mean of the logged steps (loss_log.json, every 50 "
                    "steps) in each epoch, seed mean with min–max band (n per recipe: "
                    + ", ".join(f"{k} {v}" for k, v in loss_n.items())
                    + "); each recipe's loss has its own "
                    "terms and weights, so panels are not on a common scale. The CV fold-validation "
                    "panel was dropped (CV and dev A are not comparable); the frozen recipe's CV curve is "
                    "docs/figures/final/cv_epoch.",
                ),
            ],
        )
    )
    return written, figs, rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--decisions", type=Path, default=REPO / "DECISIONS.md")
    p.add_argument("--out-md", type=Path, default=REPO / "docs" / "REPORT_OVERVIEW.md")
    p.add_argument("--fig-dir", type=Path, default=REPO / "docs" / "figures" / "report")
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)
    rows, arms, skipped = build_rows(a.runs, a.decisions.read_text())
    write_csv(rows, a.fig_dir / "overview.csv")
    figs, rec = [], recipe_arms(rows)
    if not a.no_figures:
        written, figs, rec = make_figures(rows, arms, a.runs, a.fig_dir)
        print("FIGURES", len(written), a.fig_dir)
    a.out_md.write_text(render(rows, skipped, a.runs, figs, git_sha()))
    for lab, arm in rec.items():
        r = by_arm(rows).get(arm)
        if r:
            print(
                f"RESULT recipe={lab} arm={arm} n={r['n']} mean={f(r['mean'])} sd={f(r['sd'])} "
                f"G={f(r['G'], 2)} K8-K4={f(r['K8-K4'], 2)}"
            )
    print("ROWS", len(rows), "SKIPPED", len(skipped), "MD", a.out_md)


if __name__ == "__main__":
    main()
