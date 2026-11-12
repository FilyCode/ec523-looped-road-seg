import json

import numpy as np
import pytest
import torch
from baseline import DemoBaseline  # staff
from metrics import Counts, image_counts, summarize  # staff
from PIL import Image
from predict import predict_tensor  # staff
from safetensors.torch import save_file
from submission.refiner import LoopRefiner
from submission.v2 import RGBFeatures, V2Refiner

from scripts import step_diagnostics as sd  # noqa: E402  (tests/conftest.py puts REPO on sys.path)

_SMALL_V2 = {"d": 48, "depth": 1, "heads": 6, "window": 8, "n_global": 4}

N = 32


def _save(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def _label_tile1():
    lab = np.ones((N, N), np.uint8)
    lab[10:14, :] = 3          # road band, 128 px
    lab[0:2, :] = 0            # ignore, 64 px
    return lab


def _label_tile2():
    lab = np.ones((N, N), np.uint8)
    lab[4:12, 4:12] = 3
    return lab


def _masks_tile1():
    m0 = np.zeros((N, N), bool)
    m0[10:14, 0:16] = True     # half the band (64 px right)
    m0[20:22, 0:10] = True     # 20 px false positive
    m1 = np.zeros((N, N), bool)
    m1[10:14, 2:] = True       # band minus cols 0-1 (8 px lost), cols 16-31 gained (64 px)
    m1[25, 0:5] = True         # 5 px new false positive
    m1[0:2, 0:4] = True        # inside the ignore region: must not count
    return m0, m1


def _masks_tile2():
    m0 = np.zeros((N, N), bool)
    m0[4:12, 4:12] = True      # exact
    m1 = np.zeros((N, N), bool)
    m1[5:13, 4:12] = True      # shifted down one row: 8 px lost, 8 px false positive
    return m0, m1


@pytest.fixture
def world(tmp_path):
    """Manifest of two 32 px tiles and run 'r' with masks for K0 and K1 only (K2, K4, K8 absent)."""
    tiles = {"rural/1": ("rural", _label_tile1(), _masks_tile1()),
             "urban/2": ("urban", _label_tile2(), _masks_tile2())}
    rows = []
    for tid, (dom, lab, _) in tiles.items():
        _save(tmp_path / "labels" / f"{tid}.png", lab)
        _save(tmp_path / "images" / f"{tid}.png", np.zeros((N, N, 3), np.uint8))
        rows.append({"id": tid, "domain": dom, "condition": "ordinary", "image": f"images/{tid}.png",
                     "label": f"labels/{tid}.png"})
    (tmp_path / "dev.json").write_text(json.dumps(rows))
    runs = tmp_path / "runs"
    for i, k in enumerate((0, 1)):
        for tid, (_, _, ms) in tiles.items():
            dest = runs / "r" / "eval_dev" / f"pred_k{k}" / "masks" / f"{tid}.png"
            _save(dest, ms[i].astype(np.uint8) * 255)
    ordinary = {}
    for k in (0, 1):
        total = Counts()
        for _, lab, ms in tiles.values():
            total = total + image_counts(ms[k].astype(np.float32), lab)  # staff code, independent of ours
        ordinary[str(k)] = {"overall": summarize(total)}
    (runs / "r" / "eval_dev" / "report.json").write_text(json.dumps({"ordinary": ordinary}))
    return tmp_path, runs


def test_transition_counts_on_two_hand_built_tiles(world):
    tmp, runs = world
    res, bad = sd.run_transitions(runs, ["r"], tmp / "dev.json", workers=1)
    assert bad == []
    pair = res["runs"]["r"]["transitions"]["0->1"]
    o = pair["overall"]
    # tile1: lost 8 (band cols 0-1) + 5 new FP = 13, gained 64 band + 20 removed FP = 84
    # tile2: lost 16, gained 0
    assert (o["correct_to_wrong"], o["wrong_to_correct"]) == (13 + 16, 84)
    assert o["valid"] == (N * N - 64) + N * N
    assert o["p_correct_to_wrong"] == pytest.approx(29 / o["valid"])
    assert pair["rural"]["correct_to_wrong"] == 13 and pair["urban"]["wrong_to_correct"] == 0
    assert pair["urban"]["correct_to_wrong"] == 16
    # tile1 improves, tile2 degrades: exactly one of two tiles has lower A at K1
    assert (o["n_tiles_scored"], o["tiles_A_lower"]) == (2, 1)
    assert pair["rural"]["tiles_A_lower"] == 0 and pair["urban"]["tiles_A_lower"] == 1
    # skeleton: K1 covers the whole band, so every skeleton pixel missed at K0 is recovered; the cols 16-31
    # skeleton pixels are missed at K0, so the share is a real 1.0 and not 0/0
    assert o["skeleton_missed_earlier"] > 0
    assert o["skeleton_recovery_share"] == 1.0
    # hit + missed partition the true skeleton that the staff counts report for K0
    k0 = res["runs"]["r"]["K"]["0"]["overall"]["counts"]
    assert o["skeleton_hit_earlier"] + o["skeleton_missed_earlier"] == k0["true_skeleton"]
    checks = res["runs"]["r"]["report_check"]
    assert {k: c["status"] for k, c in checks.items()} == {"0": "ok", "1": "ok"}
    assert checks["1"]["counts_equal"] is True


def test_missing_ks_are_recorded_not_a_crash(world):
    tmp, runs = world
    part = runs / "r2" / "eval_dev" / "pred_k4" / "masks" / "rural" / "1.png"
    _save(part, np.zeros((N, N), np.uint8))  # 1 of the 2 tiles
    res, _ = sd.run_transitions(runs, ["r", "r2"], tmp / "dev.json", workers=1, limit=None)
    r, r2 = res["runs"]["r"], res["runs"]["r2"]
    assert r["ks_used"] == [0, 1] and set(r["missing_ks"]) == {"2", "4", "8"}
    assert r["missing_ks"]["2"] == "absent"
    assert r2["ks_used"] == [] and r2["missing_ks"]["4"].startswith("incomplete")
    assert r2["errors"] == ["no K has a complete mask directory"]


def test_report_mismatch_is_recorded_and_exits_nonzero(world, tmp_path):
    tmp, runs = world
    rep = runs / "r" / "eval_dev" / "report.json"
    d = json.loads(rep.read_text())
    d["ordinary"]["1"]["overall"]["quality"] += 1e-3
    rep.write_text(json.dumps(d))
    res, bad = sd.run_transitions(runs, ["r"], tmp / "dev.json", workers=1)
    assert bad == ["r K=1 MISMATCH"]
    assert res["runs"]["r"]["report_check"]["0"]["status"] == "ok"
    assert res["runs"]["r"]["report_check"]["1"]["status"] == "MISMATCH"
    assert any("K=1" in e for e in res["runs"]["r"]["errors"])
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit) as e:
        sd.main(["transitions", "--runs-dir", str(runs), "--runs", "r", "--manifest", str(tmp / "dev.json"),
                 "--out", str(out), "--workers", "1"])
    assert e.value.code == 1
    assert json.loads(out.read_text())["runs"]["r"]["report_check"]["1"]["status"] == "MISMATCH"


def test_report_with_wrong_counts_but_equal_quality_is_a_mismatch(world):
    tmp, runs = world
    rep = runs / "r" / "eval_dev" / "report.json"
    d = json.loads(rep.read_text())
    d["ordinary"]["0"]["overall"]["counts"]["union"] += 1
    rep.write_text(json.dumps(d))
    res, bad = sd.run_transitions(runs, ["r"], tmp / "dev.json", workers=1)
    assert bad == ["r K=0 MISMATCH"] and res["runs"]["r"]["report_check"]["0"]["counts_equal"] is False


def test_holdout_manifest_refused(tmp_path):
    with pytest.raises(ValueError, match="holdout"):
        sd.run_transitions(tmp_path, ["r"], tmp_path / "holdout.json", workers=1)
    with pytest.raises(ValueError, match="holdout"):
        sd.run_perturb(tmp_path, tmp_path / "manifest_holdout.json", [0.5], 1, [1], None, "cpu")


# ---- perturb -----------------------------------------------------------------------------------

@pytest.fixture
def tiny():
    torch.manual_seed(0)
    model = LoopRefiner(5).eval()  # the looped builder (v1) that run_perturb loads it into
    torch.nn.init.normal_(model.readout.weight, std=0.5)  # default init is ~identity: steps would not move y
    return DemoBaseline().eval(), model, torch.rand(1, 3, 128, 128)


def test_sigma_zero_equals_staff_predict_tensor(tiny):
    base, model, x = tiny
    trace, _ = predict_tensor(base, model, x, 4)  # staff reference path
    f, y0 = base(x)
    got = sd.step_masks(model, f, y0, [1, 2, 4], sigma=0.0)
    for k in (1, 2, 4):
        np.testing.assert_array_equal(got[k][0, 0].numpy(), trace[k][0, 0] >= 0.5)
    assert not np.array_equal(trace[0][0, 0] >= 0.5, trace[4][0, 0] >= 0.5), "steps must move the mask"


def test_sigma_positive_is_seeded_and_moves_masks(tiny):
    base, model, x = tiny
    f, y0 = base(x)
    zero = sd.step_masks(model, f, y0, [4], sigma=0.0)[4]
    a = sd.step_masks(model, f, y0, [4], sigma=1.0, generator=torch.Generator().manual_seed(10_000))[4]
    b = sd.step_masks(model, f, y0, [4], sigma=1.0, generator=torch.Generator().manual_seed(10_000))[4]
    c = sd.step_masks(model, f, y0, [4], sigma=1.0, generator=torch.Generator().manual_seed(10_001))[4]
    assert torch.equal(a, b)
    assert not torch.equal(a, zero) and not torch.equal(a, c)
    with pytest.raises(ValueError, match="Generator"):
        sd.step_masks(model, f, y0, [1], sigma=0.5)


def test_run_perturb_sigma0_reproduces_report(tiny, tmp_path):
    base, model, _ = tiny
    g = np.random.default_rng(0)
    rows, ordinary = [], {}
    tiles = []
    for i, dom in enumerate(("rural", "urban")):
        img = g.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        lab = np.ones((128, 128), np.uint8)
        lab[40:60, :] = 3
        lab[:8] = 0
        _save(tmp_path / f"img{i}.png", img)
        _save(tmp_path / f"lab{i}.png", lab)
        rows.append({"id": f"{dom}/{i}", "domain": dom, "condition": "ordinary", "image": f"img{i}.png",
                     "label": f"lab{i}.png"})
        tiles.append((img, lab))
    (tmp_path / "dev.json").write_text(json.dumps(rows))
    run = tmp_path / "run"
    (run / "eval_dev").mkdir(parents=True)
    weights = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(weights, str(run / "refiner_ema.safetensors"))
    (run / "run.json").write_text(json.dumps({"config": {}}))  # config without "variant" -> looped builder
    for k in (1, 2):
        total = Counts()
        for img, lab in tiles:
            x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
            trace, _ = predict_tensor(base, model, x, k)
            total = total + image_counts((trace[k][0, 0] >= 0.5).astype(np.float32), lab)
        ordinary[str(k)] = {"overall": summarize(total)}
    (run / "eval_dev" / "report.json").write_text(json.dumps({"ordinary": ordinary}))
    res = sd.run_perturb(run, tmp_path / "dev.json", [0.5, 1.0], 2, [1, 2], None, "cpu",
                         baseline_file=tmp_path / "unused", loader=lambda p, d: DemoBaseline().eval())
    assert {k: c["status"] for k, c in res["sigma0_check"].items()} == {"1": "ok", "2": "ok"}
    assert set(res["A"]) == {"0.0", "0.5", "1.0"} and len(res["A"]["0.5"]["2"]["A_draws"]) == 2
    assert res["draw_seeds"] == [10_000, 10_001]
    assert res["A"]["1.0"]["2"]["A_mean"] != res["A"]["0.0"]["2"]["A_mean"]


# ---- trainfit (P1) and gt_injection (P3) ---------------------------------------------------------

class _Identity(torch.nn.Module):
    """step returns its input y, so an injected y survives every later step."""

    def initialize(self, f, y0):
        return torch.zeros(f.shape[0], 1, 1, 1)

    def step(self, f, state, y):
        return state, y


def _band_label(n=N):
    lab = np.ones((n, n), np.uint8)
    lab[10:14, :] = 3
    lab[0:2, :] = 0
    return lab


def _staff_quality(mask, lab):
    return summarize(image_counts(mask.astype(np.float32), lab))["quality"]


def test_step_masks_inject_none_unchanged(tiny):
    base, model, x = tiny
    f, y0 = base(x)
    plain = sd.step_masks(model, f, y0, [1, 2, 4])
    same = sd.step_masks(model, f, y0, [1, 2, 4], inject=None)
    assert all(torch.equal(plain[k], same[k]) for k in (1, 2, 4))
    forced = sd.step_masks(model, f, y0, [1, 2, 4], inject={2: torch.full_like(y0, 4.0)})
    assert torch.equal(plain[1], forced[1]) and not torch.equal(plain[2], forced[2])
    with pytest.raises(ValueError, match="inject"):
        sd.step_masks(model, f, y0, [1, 2], inject={3: torch.zeros_like(y0)})


def test_gt_injection_identity_model_keeps_gt():
    lab = _band_label()
    f, y0 = torch.zeros(1, 5, 2, 2), torch.full((1, 1, N, N), -1.0)
    res = sd.gt_injection_tile(_Identity(), f, y0, lab, inject_ats=[1, 2], lambdas=[1.0], ks=[1, 2, 4])
    for j in (1, 2):
        counts = res[(j, "lam1.0")]
        assert sd._quality(counts["inj"]) == 1.0
        assert set(counts) == {"inj", *[k for k in (1, 2, 4) if k >= j]}
        for k in (k for k in (1, 2, 4) if k >= j):
            assert sd._quality(counts[k]) == 1.0
    assert sd._quality(res["uninjected"][4]) < 1.0, "without injection the all-background y0 scores below 1"


def test_gt_injection_no_road_tile():
    lab = np.ones((N, N), np.uint8)          # valid everywhere, no road pixel
    road = torch.from_numpy(lab == 3)[None, None]
    y = torch.randn(1, 1, N, N)
    assert torch.equal(sd.inject_target(y, road, 1.0, 4.0), torch.full((1, 1, N, N), -4.0))
    f, y0 = torch.zeros(1, 5, 2, 2), torch.full((1, 1, N, N), 1.0)
    res = sd.gt_injection_tile(_Identity(), f, y0, lab, inject_ats=[1], lambdas=[1.0], ks=[1])
    union = sd.FIELDS.index("union")
    assert res["uninjected"][1][union] > 0, "y0 = +1 predicts road everywhere without injection"
    assert res[(1, "lam1.0")]["inj"][union] == 0, "injected y is all background"


def test_gt_injection_ignore_pixels_not_scored():
    lab = _band_label()                       # rows 0-1 are label 0 (ignore)
    ignore = lab == 0
    pred_a = np.zeros((N, N), bool)
    pred_a[10:14, :] = True
    pred_b = pred_a.copy()
    pred_b[ignore] = True                     # road predicted only inside the ignore region
    np.testing.assert_array_equal(sd._staff_counts(pred_a, lab), sd._staff_counts(pred_b, lab))
    f = torch.zeros(1, 5, 2, 2)
    y0 = torch.from_numpy(np.where(pred_b, 1.0, -1.0).astype(np.float32))[None, None]
    res = sd.gt_injection_tile(_Identity(), f, y0, lab, inject_ats=[1], lambdas=[0.0, 1.0], ks=[1])
    # lambda 0 leaves y = y0 (road in the ignore region): counts equal those of pred_a
    np.testing.assert_array_equal(res[(1, "lam0.0")]["inj"], sd._staff_counts(pred_a, lab))
    # lambda 1 injects the GT with the ignore region as background: nothing there is predicted road
    inj = sd.inject_target(y0, torch.from_numpy(lab == 3)[None, None], 1.0, 4.0)
    assert not (inj[0, 0, :2] >= 0).any()


def _fake_heads():
    class Const(torch.nn.Module):
        def __init__(self, v):
            super().__init__()
            self.v = v

        def forward(self, f):
            return torch.full((f.shape[0], 1, *f.shape[-2:]), self.v)
    return [Const(1.0), Const(-1.0)]    # [head trained on fold 0, head trained on fold 1]


@pytest.fixture
def train_world(tmp_path, tiny, monkeypatch):
    """A saved tiny refiner run and a recorder standing in for train.TileSet (two Train tiles)."""
    from roadseg import data, train
    _, model, _ = tiny
    run = tmp_path / "run"
    (run / "eval_dev").mkdir(parents=True)
    weights = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(weights, str(run / "refiner_ema.safetensors"))
    (run / "run.json").write_text(json.dumps({"config": {}}))
    lab = _band_label()
    img = tmp_path / "unused.png"
    tiles = [data.Tile("train", "rural", "0.png", img, img, "", ""),      # fold 0
             data.Tile("train", "urban", "64.png", img, img, "", "")]     # fold 1
    made = {}

    class FakeTileSet:
        def __init__(self, *args, **kwargs):
            made["args"], made["kwargs"] = args, kwargs

        def __getitem__(self, i):
            return torch.zeros(5, 2, 2), torch.from_numpy(lab), data.fold_of(tiles[i])

        def __len__(self):
            return len(tiles)
    monkeypatch.setattr(train, "TileSet", FakeTileSet)
    return run, tiles, lab, made


def test_trainfit_uses_oof_y0(train_world):
    run, tiles, lab, _ = train_world
    res = sd.run_trainfit(run, "train", None, [1], "cpu", tiles=tiles, key="k", fold_heads=_fake_heads())
    # fold-0 tile (rural) gets the fold-1 head (-1: no road); fold-1 tile (urban) the fold-0 head (+1)
    want_rural = _staff_quality(np.zeros((N, N), bool), lab)
    want_urban = _staff_quality(np.ones((N, N), bool), lab)
    assert want_rural != want_urban
    assert res["A"]["rural"]["0"] == pytest.approx(want_rural)
    assert res["A"]["urban"]["0"] == pytest.approx(want_urban)
    assert res["control"]["status"] == "not_applicable"
    assert "oof_y0" in res["y0_source"]


def test_trainfit_refuses_stress(train_world):
    run, tiles, _, made = train_world
    sd.run_trainfit(run, "train", None, [1], "cpu", tiles=tiles, key="k", fold_heads=_fake_heads())
    kw = made["kwargs"]
    assert kw.get("stress_root") is None and kw.get("stress_fraction") == 0.0
    ts_args = made["args"]
    assert len(ts_args) == 3, "tiles, key, feature_root positional; nothing else may enable augmentation"
    assert not {"flip_p", "rot_p"} & set(kw)
    holdout = [type(tiles[0])("holdout", "rural", "1.png", tiles[0].image, tiles[0].mask, "", "")]
    with pytest.raises(ValueError, match="Train"):
        sd.run_trainfit(run, "train", None, [1], "cpu", tiles=holdout, key="k", fold_heads=_fake_heads())


@pytest.fixture
def dev_world(tmp_path, tiny, monkeypatch):
    from roadseg import active_encoder
    base, model, _ = tiny
    g = np.random.default_rng(1)
    rows, tiles = [], []
    for i, dom in enumerate(("rural", "urban")):
        img = g.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        lab = np.ones((128, 128), np.uint8)
        lab[40:60, :] = 3
        lab[:8] = 0
        _save(tmp_path / f"img{i}.png", img)
        _save(tmp_path / f"lab{i}.png", lab)
        rows.append({"id": f"{dom}/{i}", "domain": dom, "condition": "ordinary", "image": f"img{i}.png",
                     "label": f"lab{i}.png"})
        tiles.append((img, lab))
    (tmp_path / "dev.json").write_text(json.dumps(rows))
    run = tmp_path / "run"
    (run / "eval_dev").mkdir(parents=True)
    weights = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(weights, str(run / "refiner_ema.safetensors"))
    (run / "run.json").write_text(json.dumps({"config": {}}))
    ordinary = {}
    for k in (1, 2):
        total = Counts()
        for img, lab in tiles:
            x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
            trace, _ = predict_tensor(base, model, x, k)
            total = total + image_counts((trace[k][0, 0] >= 0.5).astype(np.float32), lab)
        ordinary[str(k)] = {"overall": summarize(total)}
    total = Counts()
    for img, lab in tiles:
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        trace, _ = predict_tensor(base, model, x, 1)
        total = total + image_counts((trace[0][0, 0] >= 0.5).astype(np.float32), lab)
    ordinary["0"] = {"overall": summarize(total)}
    rep = run / "eval_dev" / "report.json"
    rep.write_text(json.dumps({"ordinary": ordinary}))
    monkeypatch.setattr(active_encoder, "load_baseline", lambda p, d: DemoBaseline().eval())
    return run, tmp_path / "dev.json", rep


def test_trainfit_dev_positive_control(dev_world, tmp_path):
    run, manifest, rep = dev_world
    res = sd.run_trainfit(run, "dev", None, [1, 2], "cpu", manifest=manifest)
    assert res["control"]["status"] == "ok" and res["control"]["failures"] == []
    assert set(res["control"]["checks"]) == {"0", "1", "2"}
    out = tmp_path / "ok.json"
    sd.main(["trainfit", "--run", str(run), "--split", "dev", "--ks", "1,2", "--device", "cpu",
             "--manifest", str(manifest), "--out", str(out)])
    assert json.loads(out.read_text())["control"]["status"] == "ok"
    d = json.loads(rep.read_text())
    reported = d["ordinary"]["2"]["overall"]["quality"]
    d["ordinary"]["2"]["overall"]["quality"] = reported + 0.01     # > 0.002 tolerance
    rep.write_text(json.dumps(d))
    res = sd.run_trainfit(run, "dev", None, [1, 2], "cpu", manifest=manifest)
    assert res["control"]["status"] == "MISMATCH"
    (msg,) = res["control"]["failures"]
    assert "K=2" in msg and f"{reported + 0.01:.4f}" in msg and f"{res['A']['overall']['2']:.4f}" in msg
    out = tmp_path / "bad.json"
    with pytest.raises(SystemExit) as e:
        sd.main(["trainfit", "--run", str(run), "--split", "dev", "--ks", "1,2", "--device", "cpu",
                 "--manifest", str(manifest), "--out", str(out)])
    assert e.value.code == 1 and out.exists()
    d["ordinary"]["2"]["overall"]["quality"] = reported + 0.001    # inside tolerance
    rep.write_text(json.dumps(d))
    assert sd.run_trainfit(run, "dev", None, [1, 2], "cpu", manifest=manifest)["control"]["status"] == "ok"


def test_gt_injection_run_plumbing(dev_world):
    run, manifest, _ = dev_world
    res = sd.run_gt_injection(run, manifest, [1, 2], [0.5, 1.0], [1, 2, 4], None, "cpu")
    cell = res["A"]["1"]["lam1.0"]
    assert cell["injected"] == 1.0 and set(cell["k"]) == {"1", "2", "4"}
    assert set(res["A"]["2"]) == {"lam0.5", "lam1.0", "y0scale"}
    assert set(res["A_uninjected"]) == {"1", "2", "4"}
    with pytest.raises(ValueError, match="holdout"):
        sd.run_gt_injection(run, manifest.with_name("holdout.json"), [1], [1.0], [1], None, "cpu")


# ---- KL-127: rgb_readout wasn't wired into perturb/trainfit/gt_injection's feature loaders -------

def test_rgb_wrap_loader_is_identity_when_rgb_readout_is_off(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"config": {"variant": "looped"}}))
    sentinel = lambda p, d: "sentinel"  # noqa: E731
    assert sd._rgb_wrap_loader(run, sentinel) is sentinel


def test_rgb_wrap_loader_wraps_in_rgbfeatures_when_rgb_readout_is_on(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"config": {"variant": "v2", "v2": {"rgb_readout": True}}}))
    wrapped = sd._rgb_wrap_loader(run, lambda p, d: DemoBaseline().eval())
    out = wrapped(tmp_path / "unused", "cpu")
    assert isinstance(out, RGBFeatures)
    assert out.feature_channels == DemoBaseline().eval().feature_channels


def test_gt_injection_succeeds_on_an_rgb_readout_run(tmp_path):
    """Regression: gt_injection used to crash on any v2.rgb_readout run with a channel-count mismatch
    (model.initialize expects RGBFeatures-wrapped features), because its loader -- like run_perturb's and
    run_trainfit's dev-split loader -- never applied the same wrap scripts/run_eval.py does."""
    lab = _band_label()
    _save(tmp_path / "img.png", np.zeros((N, N, 3), np.uint8))
    _save(tmp_path / "lab.png", lab)
    rows = [{"id": "rural/1", "domain": "rural", "condition": "ordinary", "image": "img.png",
             "label": "lab.png"}]
    (tmp_path / "dev.json").write_text(json.dumps(rows))
    run = tmp_path / "run"
    run.mkdir()
    torch.manual_seed(0)
    model = V2Refiner(DemoBaseline().eval().feature_channels, **_SMALL_V2, rgb_readout=True).eval()
    save_file({k: v.contiguous() for k, v in model.state_dict().items()},
              str(run / "refiner_ema.safetensors"))
    (run / "run.json").write_text(json.dumps(
        {"config": {"variant": "v2", "model": _SMALL_V2, "v2": {"rgb_readout": True}}}))
    res = sd.run_gt_injection(run, tmp_path / "dev.json", [1], [1.0], [1, 4], None, "cpu",
                              baseline_file=tmp_path / "unused", loader=lambda p, d: DemoBaseline().eval())
    assert set(res["A_uninjected"]) == {"1", "4"}


def test_trainfit_train_split_concatenates_rgb_for_an_rgb_readout_run(tmp_path):
    """Regression (KL-127, train-split half): oof_y0 (H0's fold heads) must see the plain 768-ish encoder
    features -- rgb_readout is a refiner-only option (roadseg/v2.py) -- but the refiner's own step must see
    the RGB-concatenated tensor, same contract as the dev-split fix, different code path: cached Train
    features have no raw-image re-encoding step for _rgb_wrap_loader to wrap, so TileSet.rgb supplies the
    raw tile instead and run_trainfit concatenates it itself before (and only before) the refiner call."""
    from roadseg import data, train

    lab = _band_label()

    class FakeRGBTileSet:
        def __init__(self, tiles, *a, **k):
            self._tiles = tiles
            self.rgb = False

        def __getitem__(self, i):
            f = torch.zeros(5, 2, 2)
            fold = data.fold_of(self._tiles[i])
            if self.rgb:
                return f, torch.from_numpy(lab), fold, torch.rand(3, 32, 32)
            return f, torch.from_numpy(lab), fold

    torch.manual_seed(0)
    model = V2Refiner(5, **_SMALL_V2, rgb_readout=True).eval()
    run = tmp_path / "run"
    run.mkdir()
    save_file({k: v.contiguous() for k, v in model.state_dict().items()},
              str(run / "refiner_ema.safetensors"))
    (run / "run.json").write_text(json.dumps(
        {"config": {"variant": "v2", "model": _SMALL_V2, "v2": {"rgb_readout": True}}}))
    img = tmp_path / "unused.png"
    tiles = [data.Tile("train", "rural", "0.png", img, img, "", ""),
             data.Tile("train", "urban", "64.png", img, img, "", "")]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train, "TileSet", FakeRGBTileSet)
        res = sd.run_trainfit(run, "train", None, [1], "cpu", tiles=tiles, key="k",
                              fold_heads=_fake_heads())
    assert set(res["A"]["overall"]) == {"0", "1"}
