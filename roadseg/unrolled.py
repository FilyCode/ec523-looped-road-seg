"""Control C: the non-recurrent unrolled refiner (4 untied cores, one per step). NEVER submitted.

Same model as cli/submission/refiner.py (LoopRefiner) except the core: step t runs its own
`Core` (cores[t]), so the weights are not shared across steps. fproj, ytok, readout and the
global tokens stay shared (owner decision, 2026-10-18). This breaks the contract's "one shared
core" and "no step index" rules by design, which is why it lives outside cli/submission/.

How the staff runner can still run it (offline evaluation, scripts/run_eval.py --variant untied):
`model.core` is a `StepCores` module that holds the four cores and a step counter. The refiner's
unchanged `step` calls `self.core(...)` once per step, so the staff hook still counts one core call
per step; `StepCores` runs cores[t] and advances t. `initialize` resets t to 0, so prefix
consistency holds (steps 0-2 of K=4 equal a K=2 run) and consecutive predictions are identical.

Limitations (docs/KNOWN_LIMITATIONS.md): the counter is a plain Python attribute, not in the state
dict, so the model is not reentrant or thread-safe (two interleaved unrolls on one instance corrupt
each other); K > 4 is undefined and raises; the staff --ablation reset-state calls `initialize` every
step, which would run cores[0] at every step, so run_eval refuses it for this variant.
"""
from submission.model import build_refiner
from submission.refiner import Core, LoopRefiner
from torch import nn

from roadseg.v2 import V2Core, V2Options, V2Refiner, build_v2
from roadseg.variants import AvgPoolRefiner

N_CORES = 4
# looped = refiner v1 (LoopRefiner); submission = the staff loader cli/submission/model.py build_refiner
# (the hand-in model: screen arm strip since 2026-10-28)
VARIANTS = ("looped", "submission", "untied", "avgpool", "v2", "untied_v2")


class StepCores(nn.Module):
    """One Core per step; each call runs cores[t] and advances t. Reset t with `reset()`."""

    def __init__(self, cores):
        super().__init__()
        self.cores = nn.ModuleList(cores)
        self.t = 0

    def reset(self):
        self.t = 0

    def forward(self, x, n, hw):
        if self.t >= len(self.cores):
            raise ValueError(f"Untied refiner has {len(self.cores)} cores: step {self.t + 1} is undefined "
                             f"(K > {len(self.cores)}); call initialize() before each unroll")
        out = self.cores[self.t](x, n, hw)
        self.t += 1
        return out


class UntiedRefiner(LoopRefiner):
    def __init__(self, feature_channels, d=192, depth=3, heads=6, window=8, n_global=4, stride=16,
                 n_cores=N_CORES):
        super().__init__(feature_channels, d, depth, heads, window, n_global, stride)
        # replaces the shared core entirely
        self.core = StepCores(Core(d, depth, heads, window) for _ in range(n_cores))

    def initialize(self, features, initial_logits):
        self.core.reset()
        return super().initialize(features, initial_logits)


class UntiedV2Refiner(V2Refiner):
    """Untied control for the v2 refiner: step t runs its own core (V2Core, or Core with block_default);
    every other module stays shared, as in UntiedRefiner. Evaluated by run_eval --variant untied_v2."""

    def __init__(self, feature_channels, d=192, depth=3, heads=6, window=8, n_global=4, stride=16,
                 opts=V2Options(), n_cores=N_CORES):  # noqa: B008  (frozen dataclass)
        super().__init__(feature_channels, d, depth, heads, window, n_global, stride, opts)
        if opts.block_default:
            cores = [Core(d, depth, heads, window) for _ in range(n_cores)]
        else:
            cores = [V2Core(d, depth, heads, window, opts.ffn, opts.local, self.axial_block)
                     for _ in range(n_cores)]
        self.core = StepCores(cores)  # replaces the shared core entirely

    def initialize(self, features, initial_logits):
        self.core.reset()
        return super().initialize(features, initial_logits)


def build_untied_v2(feature_channels, model: dict, opts: dict) -> UntiedV2Refiner:
    """As roadseg.v2.build_v2, but the untied control."""
    return UntiedV2Refiner(feature_channels, **model, opts=V2Options.from_dict(opts))


def _refuse_overlong(variant, config):
    """ValueError if config can draw more than N_CORES steps (step weights, the k6 schedule, progress)."""
    lengths = [len(config["step_weights"])] + ([len(config["step_weights_k6"])] if config["p_k6"] > 0 else [])
    if max(lengths) > N_CORES:
        raise ValueError(f"{variant} variant has {N_CORES} cores but the config can draw a "
                         f"{max(lengths)}-step schedule (set p_k6 to 0 and use at most 4 step weights)")
    if variant == "untied_v2" and config.get("progress"):
        raise ValueError(f"untied_v2 variant has {N_CORES} cores but the progress loss draws up to "
                         f"{config['progress'].get('m')} steps (set progress to None)")


def builder(config, feature_channels):
    """Zero-argument model builder for train.fit, chosen by config["variant"] (default "looped").

    For "untied" and "untied_v2", refuses a config that could draw a schedule longer than N_CORES steps,
    so the run fails at start instead of at a random training step.
    """
    variant = config.get("variant", "looped")
    if variant not in VARIANTS:
        raise ValueError(f"config variant must be one of {VARIANTS}, got {variant!r}")
    if variant == "looped":
        return lambda: LoopRefiner(feature_channels)
    if variant == "submission":
        return lambda: build_refiner(feature_channels)
    if variant == "avgpool":
        return lambda: AvgPoolRefiner(feature_channels)
    if variant == "v2":
        return lambda: build_v2(feature_channels, config["model"], config.get("v2", {}))
    _refuse_overlong(variant, config)
    if variant == "untied_v2":
        return lambda: build_untied_v2(feature_channels, config["model"], config.get("v2", {}))
    return lambda: UntiedRefiner(feature_channels)
