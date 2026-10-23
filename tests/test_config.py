import inspect
import json
from pathlib import Path

from submission.refiner import LoopRefiner

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CFG = CONFIGS / "refiner_v1.json"
CONTROL_A = CONFIGS / "refiner_v1_k1.json"


def test_config_model_equals_loop_refiner_defaults():
    params = inspect.signature(LoopRefiner.__init__).parameters
    files = sorted(CONFIGS.glob("*.json"))
    assert CFG in files and CONTROL_A in files
    for f in files:
        cfg = json.loads(f.read_text())["model"]
        assert cfg and set(cfg) == {"d", "depth", "heads", "window", "n_global"}, f.name
        assert cfg == {k: params[k].default for k in cfg}, f.name


def test_control_a_differs_only_in_name_step_weights_p_k6():
    main, ctrl = json.loads(CFG.read_text()), json.loads(CONTROL_A.read_text())
    assert set(main) == set(ctrl)
    assert {k for k in main if main[k] != ctrl[k]} == {"name", "step_weights", "p_k6"}
    assert ctrl["name"] == "refiner_v1_k1" and ctrl["step_weights"] == [1.0] and ctrl["p_k6"] == 0.0


NOFB = CONFIGS / "refiner_v1_nofb.json"


def test_nofb_differs_only_in_name_and_feedback():
    main, ctrl = json.loads(CFG.read_text()), json.loads(NOFB.read_text())
    assert set(ctrl) == set(main) | {"feedback"} and "feedback" not in main
    assert {k for k in main if main[k] != ctrl[k]} == {"name"}
    assert ctrl["name"] == "refiner_v1_nofb" and ctrl["feedback"] == "initial"


CAPB = CONFIGS / "refiner_v1_capb.json"
CAP16K4 = CONFIGS / "refiner_v1_cap16k4.json"


def test_cap16k4_differs_from_main_only_in_name_and_cap():
    """The 2x2 cap x K design is only valid if this cell matches the main run except for the cap:
    main = cap 4 x K=4, control A = cap 4 x K=1, control B = cap 16 x K=1, this = cap 16 x K=4."""
    main, cell = json.loads(CFG.read_text()), json.loads(CAP16K4.read_text())
    assert set(cell) == set(main) | {"cap"} and "cap" not in main
    assert {k for k in main if main[k] != cell[k]} == {"name"}
    assert cell["name"] == "refiner_v1_cap16k4" and cell["cap"] == 16.0
    assert cell["step_weights"] == main["step_weights"] and cell["p_k6"] == main["p_k6"]


def test_cap16k4_differs_from_control_b_only_in_the_step_schedule():
    """Same cap as control B, main's K=4 schedule: the two differ in iteration, not in reach."""
    capb, cell = json.loads(CAPB.read_text()), json.loads(CAP16K4.read_text())
    assert capb["cap"] == cell["cap"] == 16.0
    assert {k for k in capb if capb[k] != cell[k]} == {"name", "step_weights", "p_k6"}


UNTIED = CONFIGS / "refiner_v1_untied.json"


def test_untied_differs_only_in_name_p_k6_and_variant():
    """Control C: same recipe; p_k6 = 0 because 4 untied cores cannot run a 6-step schedule."""
    main, ctrl = json.loads(CFG.read_text()), json.loads(UNTIED.read_text())
    assert set(ctrl) == set(main) | {"variant"} and "variant" not in main
    assert {k for k in main if main[k] != ctrl[k]} == {"name", "p_k6"}
    assert ctrl["name"] == "refiner_v1_untied" and ctrl["p_k6"] == 0.0 and ctrl["variant"] == "untied"
    assert len(ctrl["step_weights"]) == 4
