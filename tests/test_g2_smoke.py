import json

import pytest
from baseline import DemoBaseline  # staff
from make_demo import generate  # staff
from safetensors.torch import load_file
from submission.model import build_refiner

from scripts import g2_smoke


def demo_loader(checkpoint, device):
    return DemoBaseline()


def test_checkpoint_is_untrained_deterministic_and_loadable(tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    g2_smoke.make_checkpoint(a, channels=5, seed=0)
    g2_smoke.make_checkpoint(b, channels=5, seed=0)
    assert a.read_bytes() == b.read_bytes()
    build_refiner(5).load_state_dict(load_file(str(a)), strict=True)
    g2_smoke.make_checkpoint(b, channels=5, seed=1)
    assert a.read_bytes() != b.read_bytes()


def test_manifest_takes_first_n_rows_with_absolute_paths(tmp_path):
    demo = generate(tmp_path / "demo")
    out = g2_smoke.make_manifest(demo / "manifest.json", tmp_path / "m.json", n=1)
    rows = json.loads(out.read_text())
    src = json.loads((demo / "manifest.json").read_text())
    assert [r["id"] for r in rows] == [src[0]["id"]]
    assert set(rows[0]) == set(src[0]) and rows[0]["image"].startswith("/")


def test_manifest_with_too_few_tiles_is_refused(tmp_path):
    demo = generate(tmp_path / "demo")
    with pytest.raises(ValueError, match="tiles"):
        g2_smoke.make_manifest(demo / "manifest.json", tmp_path / "m.json", n=3)


def test_smoke_runs_end_to_end_on_demo_data(tmp_path):
    demo = generate(tmp_path / "demo")
    rep = g2_smoke.smoke(tmp_path / "g2", demo / "manifest.json", demo / "model.safetensors", channels=5,
                         device="cpu", n_tiles=2, loader=demo_loader)
    assert 0 <= rep["score"] <= 100 and set(rep["ordinary"]) == {"0", "1", "2", "4"}
    assert (tmp_path / "g2" / "setup" / "refiner_untrained.safetensors").is_file()
    assert (tmp_path / "g2" / "eval" / "report.json").is_file()


def test_main_prints_g2_ok_line_and_fails_nonzero(tmp_path, capsys):
    demo = generate(tmp_path / "demo")
    args = ["--out", str(tmp_path / "ok"), "--manifest", str(demo / "manifest.json"),
            "--baseline", str(demo / "model.safetensors"), "--channels", "5", "--device", "cpu",
            "--n-tiles", "2"]
    assert g2_smoke.main(args, loader=demo_loader) == 0
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.startswith("G2_OK user=") and "untrained: numbers are not results" in line
    assert g2_smoke.main(args + ["--baseline", str(tmp_path / "nope")], loader=demo_loader) != 0
    assert "G2_FAIL" in capsys.readouterr().out
