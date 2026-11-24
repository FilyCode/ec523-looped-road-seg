"""Wave-5b road blanking (owner 2026-11-11; roadseg/blank.py): config empty_sampler (GT-empty tiles drawn at a
target share) and config blank mode "mosaic" (2 x 2 composites of same-fold windows before encoding), the
EMPTY_SHARE epoch log, and the w5b_* screen arms. Each option absent must leave training bit for bit as
before. CPU, 64-px tiles (cell 32)."""
import hashlib
import random

import numpy as np
import pytest
import torch
from PIL import Image
from submission.model import K_FINAL, build_refiner

from roadseg import blank, cache, data, train
from roadseg.aux import targets_from_labels
from roadseg.encoders.dinov2 import H0Head
from scripts import screen
from tests.test_enrich import CFG, FULL, ZERO, _MockEncoder

SIDE, CELL = 64, 32
# Synthetic tiles: names 000-002 are fold 0, 064-066 fold 1 (data.fold_of id64). "band": road rows 0..7 (each
# 32-px window at y 0 holds 256 road px, a faint window; windows at y 16 and 32 are road-free); "empty": no
# road; "full": road everywhere (no road-free window).
KINDS = {"000": "band", "001": "empty", "002": "full", "064": "band", "065": "empty", "066": "full"}


def _mask(kind):
    lab = np.ones((SIDE, SIDE), np.uint8)
    lab[60:, :4] = 0  # an ignore corner
    if kind == "band":
        lab[0:8, :] = 3
    elif kind == "full":
        lab[:60, :] = 3
    return lab


def _write_tiles(tmp_path, names=tuple(KINDS)):
    """Tiles whose red channel is 1 exactly on road pixels and whose green channel names the tile (10 * index
    + 5), so a pasted cell shows its donor."""
    tiles = []
    for i, n in enumerate(names):
        lab = _mask(KINDS[n])
        img = np.zeros((SIDE, SIDE, 3), np.uint8)
        img[..., 0] = np.where(lab == 3, 255, 0)
        img[..., 1] = 10 * i + 5
        img[..., 2] = np.arange(SIDE, dtype=np.uint8)[None, :] * 3  # x position, to check the window offset
        ip, mp = tmp_path / "img" / f"{n}.png", tmp_path / "mask" / f"{n}.png"
        for d in (ip.parent, mp.parent):
            d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(ip)
        Image.fromarray(lab).save(mp)
        tiles.append(data.Tile("train", "urban", f"{n}.png", ip, mp, "img-sha", "mask-sha"))
    return tiles


def _tileset(tmp_path, ranges=ZERO, names=tuple(KINDS), **kw):
    ts = train.TileSet(_write_tiles(tmp_path, names), cache.CacheKey("toy", "0" * 64, "none"),
                       tmp_path / "no_features", seed=11, **kw)
    ts.enrich = ranges
    return ts


def _mosaic(tiles, types=(1.0, 0.0, 0.0), p=1.0):
    blocks = blank.road_blocks(tiles)
    return blank.Mosaic({"mode": "mosaic", "p": p, "types": list(types), "cell": CELL}, blocks,
                        [data.fold_of(t) for t in tiles])


# --- per-tile road counts -----------------------------------------------------------------------------------

def test_road_blocks_and_gt_empty_follow_label_three_only(tmp_path):
    tiles = _write_tiles(tmp_path)
    blocks = blank.road_blocks(tiles)
    assert blocks.shape == (6, 4, 4)
    want = [int((_mask(KINDS[n]) == 3).sum()) for n in KINDS]
    assert blocks.reshape(6, -1).sum(1).tolist() == want and want[0] > 0
    assert blank.gt_empty(blocks).tolist() == [False, True, False, False, True, False]
    win = blank.window_road(blocks, CELL)
    assert win.shape == (6, 3, 3)
    assert win[0, :, 0].tolist() == [256, 0, 0], "band tile: window y=0 holds rows 0..7 x 32 px of road"


# --- empty_sampler ------------------------------------------------------------------------------------------

class _Items(torch.utils.data.Dataset):
    epoch = 0

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


EMPTY = np.arange(100) < 20  # 20 of 100 items GT-empty: natural share 0.20


def test_empty_sampler_reaches_the_target_share_and_keeps_steps_per_epoch():
    ds = _Items(100)
    s = blank.EmptySampler(ds, EMPTY, 0.4, seed=11, gen=torch.Generator().manual_seed(11))
    shares = []
    for ep in range(50):
        ds.epoch = ep
        idx = list(s)
        assert len(idx) == len(s) == 100
        shares.append(EMPTY[idx].mean())
    # 5000 draws, sd of the share sqrt(0.24 / 5000) = 0.007
    assert abs(np.mean(shares) - 0.4) < 0.03, np.mean(shares)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, sampler=s, drop_last=True)
    shuffled = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True, drop_last=True)
    assert len(loader) == len(shuffled) == 12


def test_empty_sampler_is_seeded_by_seed_and_epoch_and_redraws_each_epoch():
    ds = _Items(100)
    a = blank.EmptySampler(ds, EMPTY, 0.4, seed=11, gen=torch.Generator().manual_seed(0))
    b = blank.EmptySampler(ds, EMPTY, 0.4, seed=11, gen=torch.Generator().manual_seed(99))
    first = list(a)
    assert first == list(b), "the order depends on the loader generator, not only (seed, epoch)"
    ds.epoch = 1
    assert list(a) != first


def test_empty_sampler_leaves_the_loader_generator_stream_as_shuffle_does():
    ds = _Items(100)
    g_on, g_off = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    on = torch.utils.data.DataLoader(ds, batch_size=8, drop_last=True, generator=g_on,
                                     sampler=blank.EmptySampler(ds, EMPTY, 0.4, seed=11, gen=g_on))
    off = torch.utils.data.DataLoader(ds, batch_size=8, drop_last=True, generator=g_off, shuffle=True)
    for _ in range(2):
        n_on, n_off = sum(1 for _ in on), sum(1 for _ in off)
        assert n_on == n_off == 12
        assert torch.equal(g_on.get_state(), g_off.get_state()), "gen made other draws than with shuffle=True"
    assert not torch.equal(g_on.get_state(), torch.Generator().manual_seed(5).get_state())  # gen was used


def test_empty_sampler_refuses_a_set_without_both_groups():
    with pytest.raises(ValueError, match="both GT-empty and road"):
        blank.EmptySampler(_Items(4), np.zeros(4, bool), 0.4, 11, torch.Generator())


# --- mosaic -------------------------------------------------------------------------------------------------

def test_mosaic_cells_are_the_donor_windows_token_aligned(tmp_path):
    tiles = _write_tiles(tmp_path)
    m = _mosaic(tiles, types=(0.4, 0.3, 0.3))
    for s in range(60):
        kind = m.kind(random.Random(s))
        assert kind in (1, 2, 3)
        wins = m.windows(kind, random.Random(f"w{s}"), fold=s % 2)
        rgb, lab = m.compose(kind, random.Random(f"w{s}"), s % 2, lambda j: data.load_tile(tiles[j]))
        assert rgb.shape == (3, SIDE, SIDE) and lab.shape == (SIDE, SIDE)
        for q, (j, y, x) in enumerate(wins):
            assert y % blank.BLOCK == 0 and x % blank.BLOCK == 0, "window offset not token-aligned"
            assert 0 <= y <= SIDE - CELL and 0 <= x <= SIDE - CELL, "window outside the donor tile"
            assert data.fold_of(tiles[j]) == s % 2, "a donor from another fold than the item"
            r, lb = data.load_tile(tiles[j])
            oy, ox = q // 2 * CELL, q % 2 * CELL
            np.testing.assert_array_equal(lab[oy:oy + CELL, ox:ox + CELL], lb[y:y + CELL, x:x + CELL])
            np.testing.assert_array_equal(rgb[:, oy:oy + CELL, ox:ox + CELL], r[:, y:y + CELL, x:x + CELL])


@pytest.mark.parametrize("fold", [0, 1])
def test_mosaic_kind_e_has_no_road_and_kind_f_one_faint_cell(tmp_path, fold):
    tiles = _write_tiles(tmp_path)
    m = _mosaic(tiles)
    load = lambda j: data.load_tile(tiles[j])  # noqa: E731
    for s in range(40):
        _, lab = m.compose(1, random.Random(s), fold, load)
        assert not (lab == 3).any(), "kind E composite has a road pixel"
        _, lab = m.compose(2, random.Random(s), fold, load)
        road = sorted(int((lab[q // 2 * CELL:, q % 2 * CELL:][:CELL, :CELL] == 3).sum()) for q in range(4))
        assert road[:3] == [0, 0, 0] and road[3] > 0, f"kind F cells hold {road} road px"
        assert blank.FAINT[0] <= road[3] <= blank.FAINT[1]


def test_mosaic_kind_draw_follows_p_and_types(tmp_path):
    m = _mosaic(_write_tiles(tmp_path), types=(0.6, 0.2, 0.2), p=0.3)
    kinds = np.bincount([m.kind(random.Random(f"k{s}")) for s in range(4000)], minlength=4) / 4000
    np.testing.assert_allclose(kinds, [0.7, 0.18, 0.06, 0.06], atol=0.025)


def test_mosaic_refuses_a_cell_that_does_not_halve_the_tile_and_a_fold_without_donors(tmp_path):
    tiles = _write_tiles(tmp_path)
    with pytest.raises(ValueError, match="2 \\* cell = the tile side"):
        blank.Mosaic({"mode": "mosaic", "p": 1.0, "types": [1, 0, 0], "cell": 16}, blank.road_blocks(tiles),
                     [0] * 6)
    full = _write_tiles(tmp_path / "full", names=("002", "066"))
    with pytest.raises(ValueError, match="no training tile with a road-free"):
        _mosaic(full)
    _mosaic(full, types=(0.0, 0.0, 1.0))  # kind M only: any tile is a donor


def test_tileset_mosaic_item_keeps_rgb_labels_and_aux_targets_consistent(tmp_path):
    ts = _tileset(tmp_path, aux=True)
    ts.blank = _mosaic(ts.tiles, types=(0.0, 0.0, 1.0))
    seen = set()
    for ep in range(3):
        ts.epoch = ep
        for i in range(len(ts)):
            rgb, lab, fold, tg, kind = ts[i]
            assert kind == 3 and fold == data.fold_of(ts.tiles[i])
            assert torch.equal(rgb[0] == 1, lab == 3), "composite RGB road and label road disagree"
            for k, v in targets_from_labels(lab.numpy()).items():
                assert torch.equal(tg[k], v), f"aux target {k} not recomputed from the composite labels"
            donors = {int(round(float(g) * 255 - 5)) // 10 for g in rgb[1, ::CELL, ::CELL].flatten()}
            assert {data.fold_of(ts.tiles[j]) for j in donors} == {fold}
            seen |= donors
    assert len(seen) == 6


def test_tileset_mosaic_with_p_zero_yields_the_plain_items_plus_kind_zero(tmp_path):
    plain, mixed = _tileset(tmp_path / "a", FULL), _tileset(tmp_path / "b", FULL)
    mixed.blank = _mosaic(mixed.tiles, p=0.0)
    for i in range(len(plain)):
        a, b = plain[i], mixed[i]
        assert len(b) == len(a) + 1 and b[-1] == 0
        for x, y in zip(a, b[:-1], strict=True):
            assert torch.equal(x, y) if torch.is_tensor(x) else x == y, f"item {i} changed with mosaic p 0"


# --- fit ----------------------------------------------------------------------------------------------------

def _fit(tmp_path, extra, monkeypatch, epochs=2):
    """fit on the 6 synthetic tiles (enrich FULL, mocked encoder, y0_noise): the encoder's input batches and
    the run's state."""
    monkeypatch.setattr(train, "loader_workers", lambda: 0)
    torch.manual_seed(0)  # the mock fold heads' init
    ts = _tileset(tmp_path, None)
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    enc, seen = _MockEncoder(), []
    run = tmp_path / "run"
    run.mkdir()
    cfg = {**CFG, "epochs": epochs, "y0_noise": {"p": 0.5}, **extra}
    train.fit(cfg, ts, heads, "cpu", run, lambda: build_refiner(8, K_FINAL),  # PIN_OFF measured on K_FINAL
              encode=lambda rgb: seen.append(rgb.clone()) or enc(rgb))
    return ts, seen, torch.load(run / "resume.pt", weights_only=False)


def _signature(seen, st):
    """Split by what is host-independent. exact: generator states, step count and batch shapes (integers, the
    same on every CPU). floats: per-batch double sums of the encoder inputs and the EMA weight sum; they go
    through einsum / linalg.inv / conv kernels that differ in the last bits between AVX2 and AVX-512 hosts
    (KL-148), so they are compared at a tolerance."""
    h = hashlib.sha256()
    for x in seen:
        h.update(str(tuple(x.shape)).encode())
    h.update(st["gen"].numpy().tobytes())
    h.update(st["sig_gen"].numpy().tobytes())
    ema = sum(float(v.double().sum()) for v in st["ema"].values() if v.is_floating_point())
    return h.hexdigest()[:16], st["step"], [float(x.double().sum()) for x in seen], ema


# Pinned on broadwell (job 8899485) with this test's _fit and _signature, options off; cascadelake (job
# 8899487) gives the same digest and step, and sums within 1e-9 relative. The EMA sum equals the old pin
# (2113.988229, set at 324ffdb), so the run itself did not change. Ivybridge cannot run the model on CPU
# (FBGEMM unsupported, job 8899486). empty_sampler 0.9 moves digest and sums (fail proof, same jobs).
PIN_OFF = ("cf2fbf85bf61ff5d", 6,
           [4798.656644, 9265.163052, 8204.386717, 4903.035355, 6297.894387, 7068.983254], 2113.988229)


def test_fit_without_the_options_reproduces_the_pinned_run(tmp_path, monkeypatch):
    # KL-148: only integers are compared exactly; the float tensors are compared at rel 1e-5 (CPU kernels
    # differ by ~1e-9 between host types; an option left on moves the batch sums by far more).
    digest, step, sums, ema = _signature(*_fit(tmp_path, {}, monkeypatch)[1:])
    assert (digest, step) == (PIN_OFF[0], PIN_OFF[1])
    assert sums == pytest.approx(PIN_OFF[2], rel=1e-5)
    assert ema == pytest.approx(PIN_OFF[3], rel=1e-5)


def test_fit_empty_sampler_changes_the_order_not_the_steps_or_signal_draws(tmp_path, monkeypatch):
    _, seen_off, st_off = _fit(tmp_path / "off", {}, monkeypatch)
    _, seen_on, st_on = _fit(tmp_path / "on", {"empty_sampler": {"share": 0.9}}, monkeypatch)
    assert st_on["step"] == st_off["step"] == 6 and len(seen_on) == len(seen_off)
    assert torch.equal(st_on["gen"], st_off["gen"]), "empty_sampler moved the main generator"
    assert any(not torch.equal(a, b) for a, b in zip(seen_on, seen_off, strict=True)), \
        "empty_sampler left the order as is"


def test_fit_prints_the_realised_empty_share_and_mosaic_kinds(tmp_path, monkeypatch, capsys):
    _fit(tmp_path / "off", {}, monkeypatch)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("EMPTY_SHARE")]
    assert lines == [f"EMPTY_SHARE epoch={e} items=6 gt_empty=2 share=0.3333" for e in (1, 2)]
    _fit(tmp_path / "e", {"blank": {"mode": "mosaic", "p": 1.0, "types": [1.0, 0.0, 0.0], "cell": CELL}},
         monkeypatch)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("EMPTY_SHARE")]
    assert lines == [f"EMPTY_SHARE epoch={e} items=6 gt_empty=6 share=1.0000 plain=0 E=6 F=0 M=0"
                     for e in (1, 2)]


def test_fit_mosaic_encodes_the_composite_so_y0_is_computed_on_it(tmp_path, monkeypatch):
    seen_y0_input = []
    real = train.oof_y0
    monkeypatch.setattr(train, "oof_y0",
                        lambda h, f, fold, hw: seen_y0_input.append(f) or real(h, f, fold, hw))
    ts, seen, _ = _fit(tmp_path, {"enrich": {**ZERO, "d4": False}, "blank": {
        "mode": "mosaic", "p": 1.0, "types": [1.0, 0.0, 0.0], "cell": CELL}}, monkeypatch, epochs=1)
    assert isinstance(ts.blank, blank.Mosaic)
    assert len(seen) == len(seen_y0_input) == 3
    assert all(float(rgb[:, 0].max()) == 0 for rgb in seen), "encoder got a road pixel, not a kind E mosaic"
    for rgb, f in zip(seen, seen_y0_input, strict=True):
        assert torch.equal(f, _MockEncoder()(rgb).float()), "y0 was not computed from the encoded composite"


def test_fit_refuses_the_options_on_a_dataset_without_tiles(tmp_path, monkeypatch):
    from tests.test_train import _Toy, v1_config
    monkeypatch.setattr(train, "loader_workers", lambda: 0)
    with pytest.raises(ValueError, match="need a dataset with `tiles`"):
        train.fit({**v1_config(), "empty_sampler": {"share": 0.4}}, _Toy(), [H0Head(8).eval()] * 2, "cpu",
                  tmp_path, lambda: build_refiner(8))


# --- config registry ----------------------------------------------------------------------------------------

MOSAIC = {"mode": "mosaic", "p": 0.3, "types": [0.6, 0.2, 0.2], "cell": 512}
ENRICHED = {**CFG, "enrich": FULL}


@pytest.mark.parametrize("extra,msg", [
    ({"empty_sampler": {}}, "missing"), ({"empty_sampler": {"share": 0.4, "w": 1}}, "unknown"),
    ({"empty_sampler": {"share": 1.0}}, "0 < share < 1"),
    ({"empty_sampler": {"share": True}}, "0 < share < 1"),
    ({"blank": {"mode": "mosaic", "p": 0.3, "types": [1, 0, 0]}}, "missing"),
    ({"blank": {**MOSAIC, "mode": "paste"}}, "mode must be one of"), ({"blank": {**MOSAIC, "p": 1.5}}, "p "),
    ({"blank": {**MOSAIC, "types": [0.5, 0.2, 0.2]}}, "summing to 1"),
    ({"blank": {**MOSAIC, "types": [1.2, -0.2, 0.0]}}, "summing to 1"),
    ({"blank": {**MOSAIC, "cell": 500}}, "multiple of 16"),
    ({"blank": MOSAIC, "copies": {"n": 2, "geometry": "none", "colour": True},
      "enrich": {**FULL, "d4": False}},
     "cannot be combined with copies"),
    ({"empty_sampler": {"share": 0.4}, "copies": {"n": 2, "geometry": "none", "colour": True},
      "enrich": {**FULL, "d4": False}}, "cannot be combined with copies")])
def test_check_signals_refuses_bad_blanking_configs(extra, msg):
    with pytest.raises(ValueError, match=msg):
        train.check_signals({**ENRICHED, **extra})


def test_check_signals_refuses_blank_without_enrich():
    with pytest.raises(ValueError, match="blank needs config enrich"):
        train.check_signals({k: v for k, v in {**CFG, "blank": MOSAIC}.items() if k != "enrich"})


def test_blanking_keys_are_registered_config_keys():
    assert {"empty_sampler", "blank"} <= train.CONFIG_KEYS
    train.check_signals({**ENRICHED, "empty_sampler": {"share": 0.4}, "blank": MOSAIC})


def test_w5b_arm_values_and_kinds():
    assert screen.make_config("w5b_empty40")["empty_sampler"] == {"share": 0.4}
    assert screen.make_config("w5b_mosaic")["blank"] == MOSAIC
    assert screen.KINDS5E["w5b_empty40"] == screen.KINDS5E["w5b_mosaic"] == "short_addition"
    assert "w5b_empty40_wipe30" not in screen.ALL_ARMS

