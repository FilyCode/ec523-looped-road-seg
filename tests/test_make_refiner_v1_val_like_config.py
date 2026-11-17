import json

from scripts import make_refiner_v1_val_like_config as mvc  # noqa: E402


def test_build_sets_fold_heads_and_name_only():
    v1 = json.loads((mvc._bootstrap.REPO / "configs" / "refiner_v1.json").read_text())
    cfg = mvc.build()
    assert cfg["fold_heads"] == "val_like_fold"
    assert cfg["name"] == "refiner_v1_val_like"
    rest = {k: v for k, v in cfg.items() if k not in ("fold_heads", "name")}
    v1_rest = {k: v for k, v in v1.items() if k != "name"}
    assert rest == v1_rest


def test_main_writes_the_config(tmp_path):
    out = tmp_path / "cfg.json"
    mvc.main(["--out", str(out)])
    cfg = json.loads(out.read_text())
    assert cfg["fold_heads"] == "val_like_fold" and cfg["name"] == "refiner_v1_val_like"
