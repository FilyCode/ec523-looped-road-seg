import inspect
import json
from pathlib import Path

from submission.refiner import LoopRefiner

CFG = Path(__file__).resolve().parents[1] / "configs" / "refiner_v1.json"


def test_config_model_equals_loop_refiner_defaults():
    params = inspect.signature(LoopRefiner.__init__).parameters
    cfg = json.loads(CFG.read_text())["model"]
    assert cfg and set(cfg) == {"d", "depth", "heads", "window", "n_global"}
    assert cfg == {k: params[k].default for k in cfg}


def test_config_has_no_unused_backprop_key():
    assert "backprop" not in json.loads(CFG.read_text())
