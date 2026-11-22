"""Wave-6 optimisation options (roadseg/train.py): wd_exclude, cooldown_epochs, log_gnorm; and the w6_* arms.
Each option absent must leave training as before."""
import json
import math

import pytest
import torch
from submission.refiner import LoopRefiner

from roadseg import train
from roadseg.encoders.dinov2 import H0Head
from scripts import screen
from tests.test_train import _Toy, v1_config

W, TOTAL, END = 5, 100, 60


def _lam(s, cool=0):
    return train.lr_factor(s, W, TOTAL, END, cool)


def test_decay_split_partitions_trainable_params_and_puts_tokens_and_vectors_in_no_decay():
    m = LoopRefiner(8)
    dec, nodec = train.decay_split(m.named_parameters())
    ids = lambda ps: {id(p) for p in ps}  # noqa: E731
    assert ids(dec) | ids(nodec) == {id(p) for p in m.parameters()}
    assert not ids(dec) & ids(nodec) and dec and nodec
    assert all(p.ndim >= 2 for p in dec) and id(m.global_tokens) in ids(nodec)
    assert any(p.ndim >= 2 for p in nodec) and all(p.ndim < 2 for p in nodec if p is not m.global_tokens)


def test_decay_split_drops_frozen_params():
    m = LoopRefiner(8)
    m.global_tokens.requires_grad_(False)
    dec, nodec = train.decay_split(m.named_parameters())
    assert id(m.global_tokens) not in {id(p) for p in dec + nodec}


def _spy_groups(monkeypatch, cfg, tmp_path, max_steps=2, ds=None):
    tmp_path.mkdir(exist_ok=True)
    seen = []
    real = torch.optim.AdamW

    class Spy(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.append(self)

    monkeypatch.setattr(train, "loader_workers", lambda: 0)
    monkeypatch.setattr(torch.optim, "AdamW", Spy)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    train.fit(cfg, ds or _Toy(), heads, "cpu", tmp_path, lambda: LoopRefiner(8), max_steps=max_steps)
    return seen[0]


def test_fit_wd_exclude_off_is_one_group_on_is_two_with_zero_decay_on_the_second(monkeypatch, tmp_path):
    base = {**v1_config(), "weight_decay": 0.05}
    off = _spy_groups(monkeypatch, base, tmp_path / "off")
    assert len(off.param_groups) == 1 and off.param_groups[0]["weight_decay"] == 0.05
    on = _spy_groups(monkeypatch, {**base, "wd_exclude": True}, tmp_path / "on")
    assert [g["weight_decay"] for g in on.param_groups] == [0.05, 0.0]
    assert sum(len(g["params"]) for g in on.param_groups) == len(off.param_groups[0]["params"])


def test_fit_wd_exclude_splits_the_aux_heads_group_too(monkeypatch, tmp_path):
    cfg = {**v1_config(), "weight_decay": 0.05, "wd_exclude": True, "aux": {"orient_w": 0.1, "conn_w": 0.1}}
    from tests.test_aux import _AuxToy
    opt = _spy_groups(monkeypatch, cfg, tmp_path, ds=_AuxToy())
    assert [g["weight_decay"] for g in opt.param_groups] == [0.05, 0.0, 0.05, 0.0]


# --- cooldown ---------------------------------------------------------------------------------------------

def test_lr_factor_without_cooldown_is_the_plain_warmup_cosine_for_every_step():
    for s in range(0, 130):
        want = min(1.0, (s + 1) / W) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / TOTAL)))
        assert _lam(s) == want == _lam(s, 0)


def test_lr_factor_cooldown_start_mid_and_last_step():
    cool = 20
    start = END - cool
    peak = _lam(start)
    assert peak > 0.3  # the ramp starts from the cosine value, not from zero
    assert _lam(start - 1, cool) == _lam(start - 1)  # before the ramp: unchanged
    assert _lam(start, cool) == pytest.approx(peak)
    assert _lam(start + 10, cool) == pytest.approx(peak * 0.5)
    assert _lam(END - 1, cool) == pytest.approx(peak / cool)
    assert _lam(END - 1, cool) < _lam(END - 1)  # it fails the "no ramp" value: the ramp is live


def test_cooldown_epochs_must_be_a_positive_int(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "loader_workers", lambda: 0)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError, match="cooldown_epochs"):
            train.fit({**v1_config(), "cooldown_epochs": bad}, _Toy(), heads, "cpu", tmp_path,
                      lambda: LoopRefiner(8), max_steps=2)


def test_fit_cooldown_drives_the_scheduler_lr_to_zero_at_end_step(monkeypatch, tmp_path):
    cfg = {**v1_config(), "epochs": 4, "stop_epoch": 4, "cooldown_epochs": 2, "warmup_steps": 1}
    opt = _spy_groups(monkeypatch, cfg, tmp_path, max_steps=None)
    # 2 steps per epoch, 8 steps; after the last scheduler.step() the lr is lambda(8) = 0
    assert opt.param_groups[0]["lr"] == 0.0


# --- gnorm ------------------------------------------------------------------------------------------------

def test_log_gnorm_adds_a_positive_gnorm_and_changes_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "loader_workers", lambda: 0)
    logs = {}
    for name, extra in (("off", {}), ("on", {"log_gnorm": True})):
        torch.manual_seed(0)
        heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
        (tmp_path / name).mkdir()
        train.fit({**v1_config(), **extra}, _Toy(), heads, "cpu", tmp_path / name, lambda: LoopRefiner(8),
                  max_steps=6)
        logs[name] = json.loads((tmp_path / name / "loss_log.json").read_text())
    assert "gnorm" not in logs["off"][0] and logs["on"][0]["gnorm"] > 0
    assert [{k: v for k, v in e.items() if k != "gnorm"} for e in logs["on"]] == logs["off"]


# --- arms -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("arm, change", [
    ("w6_wd02x", {"weight_decay": 0.2, "wd_exclude": True}),
    ("w6_wd05x", {"weight_decay": 0.5, "wd_exclude": True}),
    ("w6_lr2e4", {"lr": 2e-4}),
    ("w6_lr5e4", {"lr": 5e-4}),
    ("w6_ema9995", {"ema_decay": 0.9995}),
    ("w6_cool5", {"cooldown_epochs": 5}),
])
def test_w6_arm_is_w5g_prog16_plus_exactly_its_option_and_log_gnorm(arm, change):
    cfg, base = screen.make_config(arm), screen.make_config("w5g_prog16")
    diff = {k: cfg.get(k) for k in set(cfg) | set(base) if cfg.get(k) != base.get(k)}
    assert diff == {**change, "log_gnorm": True, "name": cfg["name"]} and cfg["name"] != base["name"]
    assert base.get("lr") != cfg.get("lr") or "lr" not in change
    train.check_signals(cfg)
    assert screen.KINDS5E[arm] == "addition" and set(cfg) - {"name"} <= train.CONFIG_KEYS | set(base)
