"""Wave-5 empty-tile options (owner 2026-11-11): neg_topk, y0_noise p_wipe_road, stay_w, cldice_per_image,
and the w5e_* screen arms (scripts/screen.py build_wave5e). Each option absent must leave training bit for bit
as before."""
import json
import math

import pytest
import torch
from submission.model import K_FINAL, build_refiner

from roadseg import losses, signals, train
from roadseg.encoders.dinov2 import H0Head
from scripts import screen

V1 = json.loads((screen.REPO / "configs" / "refiner_v1.json").read_text())


def _labels():
    """Image 0 has no road (label 1 everywhere, an ignore corner), image 1 has a horizontal road."""
    lab = torch.ones(2, 32, 32, dtype=torch.uint8)
    lab[:, 28:, :4] = 0
    lab[1, 10:14, :] = 3
    return losses.targets(lab)


# --- neg_topk_loss ------------------------------------------------------------------------------------------

def test_neg_topk_gradient_only_on_the_top_k_valid_pixels_of_the_empty_image():
    gt, valid = _labels()
    logits = torch.randn(2, 1, 32, 32, generator=torch.Generator().manual_seed(0))
    logits[0, 0, 30, 1] = 50.0  # an ignore pixel with the largest logit: must not be picked
    logits.requires_grad_(True)
    frac = 0.01
    losses.neg_topk_loss(logits, gt, valid, frac).backward()
    g = logits.grad
    n_valid = int(valid[0].sum())
    k = math.ceil(frac * n_valid)
    top = torch.topk(logits.detach()[0][valid[0]], k).values.min()
    want = torch.zeros_like(valid[0])
    want[valid[0]] = logits.detach()[0][valid[0]] >= top
    assert int(want.sum()) == k, "fixture has tied logits at the top-k boundary"
    assert torch.equal(g[0] != 0, want), "neg_topk gradient is not exactly on the top-k valid pixels"
    assert g[0, 0, 30, 1] == 0, "an ignore pixel got neg_topk gradient"
    assert g[1].abs().sum() == 0, "an image with GT road got neg_topk gradient"


def test_neg_topk_is_zero_on_a_batch_where_every_image_has_road():
    gt, valid = _labels()
    logits = torch.randn(1, 1, 32, 32, requires_grad=True)
    loss = losses.neg_topk_loss(logits, gt[1:], valid[1:])
    loss.backward()
    assert loss.item() == 0 and logits.grad.abs().sum() == 0


def test_neg_topk_gradient_of_an_empty_image_does_not_depend_on_the_other_images():
    gt, valid = _labels()
    base = torch.randn(2, 1, 32, 32, generator=torch.Generator().manual_seed(1))
    grads = []
    for other in (base[1], base[1] + 9.0):
        x = torch.stack([base[0], other]).requires_grad_(True)
        losses.neg_topk_loss(x, gt, valid).backward()
        grads.append(x.grad[0])
    assert grads[0].abs().sum() > 0 and torch.equal(grads[0], grads[1])


# --- stay_put_loss ------------------------------------------------------------------------------------------

def test_stay_put_zero_when_y_does_not_rise_above_y0_or_the_floor():
    gt, valid = _labels()
    y0 = torch.full((2, 1, 32, 32), -10.0)
    y0[0, 0, :8] = 1.0  # a false positive already in the first guess may stay
    y = (y0.clone() - 0.5).clamp(max=-4.0)  # below y0 where y0 > -4, below the floor -4 elsewhere
    y[0, 0, :8] = 1.0
    y.requires_grad_(True)
    loss = losses.stay_put_loss(y, y0, gt, valid)
    loss.backward()
    assert loss.item() == 0 and y.grad.abs().sum() == 0


def test_stay_put_penalises_a_rise_on_the_empty_image_only():
    gt, valid = _labels()
    y0 = torch.full((2, 1, 32, 32), -10.0)
    y = y0.clone()
    y[:, 0, 0, 10] = -3.0  # 1 above the floor -4 on both images (pixel 0,10 is valid in both)
    y.requires_grad_(True)
    loss = losses.stay_put_loss(y, y0, gt, valid)
    loss.backward()
    assert loss.item() == pytest.approx(1.0 / int(valid[0].sum()) / 2)
    assert y.grad[0, 0, 0, 10] > 0 and y.grad[1].abs().sum() == 0
    assert (y.grad[0] != 0).sum() == 1


# --- per-image clDice ---------------------------------------------------------------------------------------

def test_cldice_per_image_equals_pooled_for_one_image():
    gt, valid = _labels()
    x = torch.randn(1, 1, 32, 32, generator=torch.Generator().manual_seed(2))
    a = losses.soft_cldice(x, gt[1:], valid[1:], 3)
    b = losses.soft_cldice(x, gt[1:], valid[1:], 3, per_image=True)
    assert torch.allclose(a, b, rtol=1e-6, atol=0)


def test_cldice_per_image_keeps_the_empty_image_gradient_in_a_mixed_batch():
    gt, valid = _labels()
    x = torch.randn(2, 1, 32, 32, generator=torch.Generator().manual_seed(3)) + 1.0  # false road everywhere
    pooled, per = (losses.soft_cldice(x, gt, valid, 3, per_image=pi) for pi in (False, True))
    assert abs(pooled.item() - per.item()) > 1e-3, "per-image clDice equals pooled on a mixed batch"
    alone, mixed = x[:1].clone().requires_grad_(True), x.clone().requires_grad_(True)
    losses.soft_cldice(alone, gt[:1], valid[:1], 3, per_image=True).backward()
    losses.soft_cldice(mixed, gt, valid, 3, per_image=True).backward()
    assert alone.grad.abs().sum() > 0
    torch.testing.assert_close(mixed.grad[0], alone.grad[0] / 2)  # the batch mean over B = 2 images


# --- y0_noise p_wipe_road -----------------------------------------------------------------------------------

def _y0_pair():
    gt, valid = _labels()
    y0 = torch.full((2, 1, 32, 32), -8.0)
    y0[:, 0, 10:14, :] = 3.0  # both first guesses draw a road
    return y0, gt


@pytest.mark.parametrize("p_wipe,p_wipe_road,wiped", [(0.0, 1.0, [False, True]), (1.0, 0.0, [True, False])])
def test_wipe_probability_is_split_by_gt_road(p_wipe, p_wipe_road, wiped):
    y0, gt = _y0_pair()
    out = signals.corrupt_y0(y0, gt, torch.Generator().manual_seed(0), p=1.0, erase=(0, 0), blobs=(0, 0),
                             p_wipe=p_wipe, p_wipe_road=p_wipe_road)
    got = [not bool((out[b] > 0).any()) for b in range(2)]
    assert got == wiped, f"wiped {got}, expected {wiped} (image 0 has no GT road, image 1 has)"
    for b in range(2):
        if not wiped[b]:
            assert torch.equal(out[b], y0[b]), "an unwiped tile changed with no erasure or blob"


def test_wipe_road_rate_over_many_tiles_is_seeded_and_near_its_probability():
    gt = torch.zeros(400, 1, 8, 8)
    gt[::2, 0, 2, :] = 1  # even tiles have road
    y0 = torch.full((400, 1, 8, 8), 2.0)
    kw = {"p": 1.0, "erase": (0, 0), "blobs": (0, 0), "p_wipe": 0.1, "p_wipe_road": 0.6}
    a = signals.corrupt_y0(y0, gt, torch.Generator().manual_seed(5), **kw)
    assert torch.equal(a, signals.corrupt_y0(y0, gt, torch.Generator().manual_seed(5), **kw))
    wiped = ~(a > 0).flatten(1).any(1)
    road_rate, empty_rate = wiped[::2].float().mean().item(), wiped[1::2].float().mean().item()
    assert 0.5 < road_rate < 0.7 and 0.04 < empty_rate < 0.17, (road_rate, empty_rate)


def test_p_wipe_road_equal_to_p_wipe_makes_the_same_draws_as_absent():
    y0, gt = _y0_pair()
    y0 = y0 + torch.randn(y0.shape, generator=torch.Generator().manual_seed(4))
    a = signals.corrupt_y0(y0, gt, torch.Generator().manual_seed(9), p=1.0, p_wipe=0.5)
    b = signals.corrupt_y0(y0, gt, torch.Generator().manual_seed(9), p=1.0, p_wipe=0.5, p_wipe_road=0.5)
    assert torch.equal(a, b)


# --- training integration -----------------------------------------------------------------------------------

def _forward_backward(extra, empty_tiles=2, y0_stats=None, parts=None):
    """forward_backward on 4 tiles (the first 4 - empty_tiles with road), fixed model, heads, generators."""
    torch.manual_seed(0)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    model = build_refiner(8, K_FINAL).train()  # PINS measured on K_FINAL (RECIPE before 2026-11-17)
    model.readout.weight.data.normal_(0, 0.05)
    g = torch.Generator().manual_seed(7)
    lab = torch.ones(4, 64, 64, dtype=torch.uint8)
    lab[:4 - empty_tiles, 8:20, :] = 3
    lab[:4 - empty_tiles, :, 40:52] = 3
    lab[:, 56:, :8] = 0
    f = torch.rand(4, 8, 4, 4, generator=g)
    loss, k = train.forward_backward(model, f, lab, torch.tensor([0, 1, 0, 1]), heads, {**V1, **extra},
                                     torch.Generator().manual_seed(0), torch.Generator().manual_seed(1),
                                     parts=parts, y0_stats=y0_stats)
    gs = sum(float(p.grad.double().abs().sum()) for p in model.parameters() if p.grad is not None)
    return loss.item(), k, gs


# Pinned at d213bd3 (before these options) with the same inputs: the y0_noise, progress, fixed-point and
# grad_accum paths each option touches.
PINS = {
    "y0p1_prog_fp": ({"y0_noise": {"p": 1.0, "p_wipe": 0.5}, "progress": {"m": 3, "alpha": 0.5},
                      "fixed_point_w": 0.2}, (5.82039737701416, 4, 3997.270888306587)),
    "ga2": ({"y0_noise": {"p": 1.0, "p_wipe": 0.5}, "progress": {"m": 3, "alpha": 0.5}, "grad_accum": 2,
             "p_k6": 1.0}, (5.956755638122559, 6, 5409.054809964413)),
}
OFF = {"cldice_per_image": False, "stay_w": 0.0, "lovasz_last": False, "label_smoothing": 0.0,
       "logit_ceiling": None, "sam": None, "self_distill": None}


@pytest.mark.parametrize("name", PINS)
@pytest.mark.parametrize("explicit_off", [False, True])
def test_options_off_reproduce_the_pinned_loss_and_gradient(name, explicit_off):
    extra, want = PINS[name]
    if explicit_off:
        extra = {**extra, **OFF, "y0_noise": {**extra["y0_noise"], "p_wipe_road": None}}
    loss, k, grad_sum = _forward_backward(extra)
    # KL-137: the pins are float sums from CPU kernels; exact equality broke between nodes (observed relative
    # difference ~3e-8). rel 1e-5 is far above that and below the effect of an option left on (fail proof in
    # the KL-137 row); the step count k is an integer and stays exact.
    assert k == want[1]
    assert loss == pytest.approx(want[0], rel=1e-5)
    assert grad_sum == pytest.approx(want[2], rel=1e-5)


@pytest.mark.parametrize("extra", [{"neg_topk": {"lam": 1.0}}, {"stay_w": 1.0}, {"cldice_per_image": True},
                                   {"y0_noise": {"p": 1.0, "p_wipe_road": 1.0}}])
def test_each_option_changes_training_on_a_batch_with_empty_tiles(extra):
    base_extra = {"y0_noise": {"p": 1.0}} if "y0_noise" in extra else {}
    assert _forward_backward(extra)[0] != _forward_backward(base_extra)[0]


@pytest.mark.parametrize("extra,part", [({"neg_topk": {"lam": 1.0, "frac": 0.01}}, "neg_topk"),
                                        ({"stay_w": 1.0}, "stay")])
def test_empty_tile_terms_vanish_when_every_tile_has_road(extra, part):
    parts = {}
    assert _forward_backward(extra, empty_tiles=0, parts=parts) == _forward_backward({}, empty_tiles=0)
    assert parts[part] == 0.0


def test_neg_topk_part_is_positive_on_a_batch_with_empty_tiles():
    parts = {}
    _forward_backward({"neg_topk": {"lam": 1.0}}, empty_tiles=2, parts=parts)
    assert parts["neg_topk"] > 0


def test_y0_stats_count_empty_first_guesses_and_their_gt_road():
    stats = {}
    _forward_backward({"y0_noise": {"p": 1.0, "p_wipe": 1.0, "p_wipe_road": 1.0}}, empty_tiles=1,
                      y0_stats=stats)
    assert {k: int(v) for k, v in stats.items()} == {"tiles": 4, "y0_empty": 4, "y0_empty_road": 3}
    stats = {}
    _forward_backward({"y0_noise": {"p": 1.0, "p_wipe": 1.0, "p_wipe_road": 0.0, "blobs": [0, 0],
                                    "erase": [0, 0]}}, empty_tiles=1, y0_stats=stats)
    n_empty, n_road = int(stats["y0_empty"]), int(stats["y0_empty_road"])
    assert n_empty >= 1 and n_road == n_empty - 1, "the wiped GT-empty tile is miscounted"


@pytest.mark.parametrize("extra,msg", [
    ({"neg_topk": {"frac": 0.01}}, "missing"), ({"neg_topk": {"lam": 1.0, "k": 3}}, "unknown"),
    ({"neg_topk": {"lam": 1.0, "frac": 0.0}}, "0 < frac"), ({"neg_topk": {"lam": -1.0}}, "lam >= 0"),
    ({"stay_w": -0.5}, "stay_w"), ({"cldice_per_image": 1}, "bool"),
    ({"y0_noise": {"p_wipe_road": 1.5}}, "p_wipe_road")])
def test_check_signals_refuses_bad_option_values(extra, msg):
    with pytest.raises(ValueError, match=msg):
        train.check_signals({**V1, **extra})


# --- screen arms --------------------------------------------------------------------------------------------

def _differing(a, b):
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


ARMS = {
    "w5e_ref": ("short_control", set()),
    "w5e_placebo_draw": ("short_control", {"placebo_draw"}),
    "w5e_placebo_param": ("short_control", {"v2"}),
    "w5e_negtopk": ("short_addition", {"neg_topk"}),
    "w5e_negtopk03": ("short_addition", {"neg_topk"}),
    "w5e_wipe30": ("short_addition", {"y0_noise"}),
    "w5e_wipe30_negtopk": ("short_addition", {"y0_noise", "neg_topk"}),
    "w5e_stay_k8": ("short_addition", {"stay_w", "random_k", "p_k6", "grad_accum"}),
    "w5e_k8": ("short_addition", {"random_k", "p_k6", "grad_accum"}),
    "w5e_cldice_img": ("short_addition", {"cldice_per_image"}),
    "w5b_empty40": ("short_addition", {"empty_sampler"}),  # road blanking (tests/test_w5b_blank.py)
    "w5b_mosaic": ("short_addition", {"blank"}),
    # loss mix (tests/test_w5l_lossmix.py)
    "w5l_lovasz03": ("short_addition", {"loss_weights"}),
    "w5l_lovasz_last": ("short_addition", {"lovasz_last"}),
    "w5l_ls02": ("short_addition", {"label_smoothing"}),
    "w5l_ceil6": ("short_addition", {"logit_ceiling"}),
    # SAM and self-distillation (tests/test_w5s_sam_distill.py)
    "w5s_sam": ("short_addition", {"sam"}),
    "w5s_asam": ("short_addition", {"sam"}),
    "w5s_distill": ("short_addition", {"self_distill"}),
    # RGB detail readout (tests/test_rgb_detail.py)
    "w5r_detail": ("short_addition", {"v2"}),
    "w5r_detail_small": ("short_addition", {"v2"}),
    # loop shaping (tests/test_w5k_loop.py)
    "w5k_prog16": ("short_addition", {"progress"}),
    "w5k_latefp": ("short_addition", {"late_fixed_point"}),
    "w5k_prog16_latefp": ("short_addition", {"progress", "late_fixed_point"}),
    "w5k_damp": ("short_addition", {"v2"}),
    "w5k_convex": ("short_addition", {"v2"}),
    "w5f_cldice_img": ("addition", {"cldice_per_image", "epochs"}),
    "w5f_lovasz_last": ("addition", {"lovasz_last", "epochs"}),
    "w5f_cldice_lovasz": ("addition", {"cldice_per_image", "lovasz_last", "epochs"}),
    "w5f_negtopk03": ("addition", {"neg_topk", "epochs"}),
    "w5f_stay_k8": ("addition", {"stay_w", "random_k", "p_k6", "grad_accum", "epochs"}),
    "w5f_asam": ("addition", {"sam", "epochs"}),
    "w5f_prog16": ("addition", {"progress", "epochs"}),
    "w5g_prog16": ("addition", {"progress", "epochs", "stop_epoch"}),
    "w5g_prog16_stay": ("addition", {"progress", "epochs", "stop_epoch", "stay_w", "random_k", "p_k6",
                                     "grad_accum"}),
    # optimisation settings (tests/test_w6_train_options.py)
    "w6_wd02x": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "weight_decay", "wd_exclude"}),
    "w6_wd05x": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "weight_decay", "wd_exclude"}),
    "w6_lr2e4": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "lr"}),
    "w6_lr5e4": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "lr"}),
    "w6_ema9995": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "ema_decay"}),
    "w6_cool5": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "cooldown_epochs"}),
    # interior-hole loss (tests/test_w6_hole_loss.py)
    "w6_hole05": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "interior_w"}),
    "w6_hole2": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "interior_w"}),
    # 5-fold CV of the stop epoch (owner 2026-11-24, D040): no stop_epoch, val_every. The differing set is
    # against w5e_ref, which has neither, so only val_every is new.
    "w8_cv_prog16_hole2": ("diagnostic", {"progress", "epochs", "log_gnorm", "interior_w", "val_every"}),
    "w8_cv_prog16": ("diagnostic", {"progress", "epochs", "log_gnorm", "val_every"}),
    "w6_lr5e4_hole2": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "lr", "interior_w"}),
    # architecture re-test and grad clip on the current recipe (owner 2026-11-22)
    "w7_arch_win4": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "model"}),
    "w7_arch_win16": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "model", "grad_accum"}),
    "w7_arch_gate": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "v2"}),
    "w7_clip3": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "grad_clip"}),
    "w7_clip10": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "grad_clip"}),
    "w7_stress50": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "stress_fraction"}),
    # recall-leaning Tversky loss (owner 2026-11-24; tests/test_tversky.py)
    "w9_tversky": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "tversky"}),
    # the best DINOv3-L recipe (D053) + Tversky, and its CV arms (owner 2026-11-25)
    "w9_tversky_lr5e4_hole2": ("addition", {"progress", "epochs", "stop_epoch", "log_gnorm", "lr",
                                            "interior_w", "tversky"}),
    "w8_cv_prog16_lr5e4_hole2": ("diagnostic", {"progress", "epochs", "log_gnorm", "lr", "interior_w",
                                                "val_every"}),
    "w9_cv_prog16_lr5e4_hole2_tversky": ("diagnostic", {"progress", "epochs", "log_gnorm", "lr", "interior_w",
                                                        "tversky", "val_every"}),
    # the final all-data model: the Tversky CV recipe stopped at epoch 33 (owner 2026-11-27)
    "w10_final_tversky_e60s33": ("diagnostic", {"progress", "epochs", "stop_epoch", "log_gnorm", "lr",
                                                "interior_w", "tversky"}),
    "w11_nofb_tversky_lr5e4_hole2": ("diagnostic", {"progress", "epochs", "stop_epoch", "log_gnorm", "lr",
                                                    "interior_w", "tversky", "feedback"}),
    "w11_untied_tversky_lr5e4_hole2": ("diagnostic", {"progress", "epochs", "stop_epoch", "log_gnorm", "lr",
                                                      "interior_w", "tversky", "variant", "p_k6"}),
}


def test_w5e_arm_table():
    assert list(screen.WAVE5E) == list(ARMS) and screen.KINDS5E == {a: k for a, (k, _) in ARMS.items()}
    assert not set(screen.WAVE5E) & (set(screen.ARMS) | set(screen.WAVE2) | set(screen.WAVE3)
                                     | set(screen.WAVE4))


def test_w5e_ref_is_the_current_recipe_at_ten_epochs():
    ref, recipe = screen.make_config("w5e_ref"), screen.make_config(screen.W5E_REF)
    assert _differing(ref, recipe) == {"name", "epochs"} and ref["epochs"] == screen.W4_SHORT_EPOCHS == 10
    assert ref["v2"]["rgb_readout"] is True and ref["enrich"]["d4"] is False
    assert ref["grid_flip"]["group"] == "d4"


@pytest.mark.parametrize("arm", ARMS)
def test_w5e_arm_differs_from_its_control_only_in_the_intended_keys(arm):
    cfg, ref = screen.make_config(arm), screen.make_config("w5e_ref")
    assert _differing(cfg, ref) - {"name"} == ARMS[arm][1]
    train.check_signals(cfg)
    assert train.needs_rgb(cfg) and cfg["enrich"]["d4"] is False


def test_w5e_option_values():
    c = screen.make_config
    assert c("w5e_negtopk")["neg_topk"] == {"lam": 1.0, "frac": 0.001}
    assert c("w5e_negtopk03")["neg_topk"]["lam"] == 0.3
    assert c("w5e_wipe30")["y0_noise"] == {**c("w5e_ref")["y0_noise"], "p_wipe_road": 0.3}
    assert c("w5e_wipe30_negtopk")["neg_topk"]["lam"] == 1.0
    assert c("w5e_placebo_param")["v2"] == {**c("w5e_ref")["v2"], "placebo_param": True}
    k8 = c("w5e_stay_k8")
    assert (k8["random_k"], k8["p_k6"], k8["grad_accum"], k8["stay_w"]) == ({"kmax": 8}, 0.0, 2, 1.0)
    assert k8["batch_size"] % k8["grad_accum"] == 0


def test_make_configs_cli_takes_arms_and_manifest_has_one_row_per_arm_and_seed(tmp_path):
    arms = ",".join(ARMS)
    assert screen.main(["make-configs", "--out", str(tmp_path), "--arms", arms]) == 0
    assert sorted(p.name for p in tmp_path.glob("*.json")) == sorted(f"{a}.json" for a in ARMS)
    rows = screen.manifest_rows(tmp_path, [11, 12, 13], arms=list(ARMS))
    assert len(rows) == 3 * len(ARMS) and rows[0]["run"] == "v2s_w5e_ref_s11"
    assert {r["arm"]: r["variant"] for r in rows} == {a: "untied_v2" if "untied" in a else "v2" for a in ARMS}


def test_fit_prints_the_empty_first_guess_share_once_per_epoch(tmp_path, capsys, monkeypatch):
    from tests.test_train import _Toy, v1_config
    monkeypatch.setattr(train, "loader_workers", lambda: 0)
    cfg = {**v1_config(), "epochs": 2, "y0_noise": {"p": 1.0, "p_wipe": 1.0, "p_wipe_road": 1.0}}
    train.fit(cfg, _Toy(), [H0Head(8).eval() for _ in range(2)], "cpu", tmp_path, lambda: build_refiner(8))
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("Y0_EMPTY")]
    assert lines == [f"Y0_EMPTY epoch={e} tiles=4 y0_empty=4 y0_empty_gt_road=4 p_road_given_empty=1.0000"
                     for e in (1, 2)]


def test_w8_cv_arms():
    """The CV arms run all 60 epochs with per-epoch validation (no stop_epoch); not in any dev wave list."""
    hole, plain = screen.make_cv_config("w8_cv_prog16_hole2", 0), screen.make_cv_config("w8_cv_prog16", 0)
    assert (hole["epochs"], hole["val_every"]) == (60, 1) and "stop_epoch" not in hole
    assert hole["interior_w"]["lam"] == 2.0 and hole["progress"]["m"] == 16
    assert (hole["fold_scheme"], hole["cv_round"]) == ("cv5_v1", 0)
    assert "interior_w" not in plain and "stop_epoch" not in plain
    assert _differing(hole, plain) == {"name", "interior_w"}
    for arm in ("w8_cv_prog16_hole2", "w8_cv_prog16"):
        assert screen.KINDS5E[arm] == "diagnostic"
        assert not any(arm in w for w in (screen.WAVE2, screen.WAVE3, screen.WAVE4, screen.WAVE5))
        assert arm not in screen._wave_arms(5)


def test_w8_w9_cv_arms_on_the_best_dinov3_recipe():
    """The CV arm of the best DINOv3-L cell is w6_lr5e4_hole2 without stop_epoch, with val_every 1; the
    Tversky CV arm and screen arm add only the tversky key; none is in a dev wave list."""
    best = screen.make_cv_config("w8_cv_prog16_lr5e4_hole2", 0)
    screen_cell = screen.make_config("w6_lr5e4_hole2")
    assert (best["epochs"], best["val_every"], best["lr"]) == (60, 1, 5e-4) and "stop_epoch" not in best
    assert _differing(best, screen_cell) - {"fold_scheme", "cv_round"} == {"name", "stop_epoch", "val_every"}
    tv = screen.make_cv_config("w9_cv_prog16_lr5e4_hole2_tversky", 0)
    assert _differing(tv, best) == {"name", "tversky"}
    assert _differing(screen.make_config("w9_tversky_lr5e4_hole2"), screen_cell) == {"name", "tversky"}
    for arm in ("w8_cv_prog16_lr5e4_hole2", "w9_cv_prog16_lr5e4_hole2_tversky", "w9_tversky_lr5e4_hole2"):
        assert not any(arm in w for w in (screen.WAVE2, screen.WAVE3, screen.WAVE4, screen.WAVE5))
        assert arm not in screen._wave_arms(5)
