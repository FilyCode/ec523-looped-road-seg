#!/usr/bin/env python3
"""D060 (Philipp's 26 Nov request): the matched one-step control (D006 Control A) on the frozen final
recipe (D053 + Tversky, `w9_tversky_lr5e4_hole2`) -- `step_weights: [1.0]` (train on step 1 only) and
`p_k6: 0.0` (never draw the occasional 6-step batch), same transformation D006 itself used
(`configs/refiner_v1.json` -> `configs/refiner_v1_k1.json`).

One deliberate departure from "change only step_weights/p_k6, keep everything else identical": `progress`
(prog16) is ALSO removed here, not just left in place. `progress_loss` (roadseg/train.py) draws its own
n ~ U{0..15} steps without gradient then k ~ U{1..4} more steps WITH gradient, independent of
`step_weights` -- so even with step_weights=[1.0], leaving `progress` active would still forward-unroll
the model to random depths up to 16 during training (just gradient-truncated past the last k steps). That
is not a model "trained with only one refinement step" in any meaningful sense -- it would still practice
recovering from/continuing after deep unrolling, exactly the thing this control exists to rule out as an
explanation for a K=1-vs-K=4 gain. Flagged explicitly (not silently decided) since this is a judgement
call: if the team intended `progress` to stay active, say so and this entry gets rebuilt without the
removal -- but as specified ("allowed only one refinement step"), removing it is the only reading
consistent with the stated goal.

Usage: make_v3l_frozen_k1_config.py [--out configs/w9_tversky_lr5e4_hole2_k1.json]
"""
import argparse
import json
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from scripts.screen import make_config

ARM = "w9_tversky_lr5e4_hole2"


def build():
    cfg = make_config(ARM)  # validated: check_signals, V2Options.from_dict, known-key check
    cfg["step_weights"] = [1.0]
    cfg["p_k6"] = 0.0
    del cfg["progress"]  # see module docstring: prog16 forward-unrolls to depth 16 regardless of step_weights
    cfg["name"] = f"v2s_{ARM}_k1"
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=_bootstrap.REPO / "configs" / f"{ARM}_k1.json")
    a = p.parse_args(argv)
    cfg = build()
    a.out.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    print(f"CONFIG_WRITTEN {a.out} name={cfg['name']} step_weights={cfg['step_weights']} "
          f"p_k6={cfg['p_k6']} progress={cfg.get('progress')} epochs={cfg['epochs']} "
          f"stop_epoch={cfg['stop_epoch']}")


if __name__ == "__main__":
    main()
