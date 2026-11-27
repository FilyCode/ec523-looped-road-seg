"""cv5_v1 fold scheme, the head-per-fold y0 mapping, cv head loading and the 15-head H0 mode."""
import itertools
import json
import sys

import numpy as np
import pytest
import torch
from safetensors import safe_open

from roadseg import active_encoder as ae
from roadseg import data, paths, runlog, train
from roadseg import train_h0 as th
from roadseg.encoders import dinov2
from roadseg.encoders.dinov2 import H0Head, H0HeadStd, h0_logits


def _tile(split, domain, stem):
    return data.Tile(split, domain, f"{stem}.png", None, None, "", "")


@pytest.fixture
def cv_file(tmp_path, monkeypatch):
    """A 5-fold file over tiles of all three splits, with the input hashes of two stand-in input files."""
    split, pairs = tmp_path / "split.csv", tmp_path / "pairs.json"
    split.write_text("s\n")
    pairs.write_text("{}\n")
    path = tmp_path / "cv5.json"
    folds = {"rural/0": 0, "rural/2522": 1, "urban/2600": 2, "urban/1400": 3, "rural/2525": 4}
    path.write_text(json.dumps({"scheme": "cv5_v1", "k": 5, "split_sha256": data.sha256(split),
                                "pairs_sha256": data.sha256(pairs), "folds": folds}))
    monkeypatch.setitem(data.FOLD_FILES, "cv5_v1", path)
    monkeypatch.setitem(data.FOLD_INPUTS, "cv5_v1", {"split_sha256": split, "pairs_sha256": pairs})
    data.region_fold_table.cache_clear()
    yield path, split
    data.region_fold_table.cache_clear()


def test_cv5_folds_cover_every_split(cv_file):
    got = [data.fold_of(t, "cv5_v1") for t in (_tile("train", "rural", 0), _tile("dev", "rural", 2522),
                                                _tile("dev", "urban", 2600), _tile("train", "urban", 1400),
                                                _tile("holdout", "rural", 2525))]
    assert got == [0, 1, 2, 3, 4]


def test_cv5_refuses_a_fold_file_built_from_another_split_file(cv_file):
    _, split = cv_file
    split.write_text("changed\n")
    with pytest.raises(ValueError, match="split_sha256"):
        data.fold_of(_tile("train", "rural", 0), "cv5_v1")


def test_cv5_refuses_a_fold_outside_0_to_k(cv_file):
    path, _ = cv_file
    rec = json.loads(path.read_text())
    rec["folds"]["rural/0"] = 5
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="outside 0..4"):
        data.fold_of(_tile("train", "rural", 0), "cv5_v1")


def test_committed_cv5_file_assigns_every_labelled_tile():
    """Positive control on the real artifact: the committed hashes match the committed inputs."""
    data.region_fold_table.cache_clear()
    tiles = data.read_split(data.REPO / "splits" / "roadseg_v1.csv")
    folds = [data.fold_of(t, "cv5_v1") for t in tiles]
    assert len(tiles) == 4191
    assert sorted(set(folds)) == [0, 1, 2, 3, 4]
    assert {t.split for t in tiles} == {"train", "dev", "holdout"}


def test_round_k_maps_each_training_fold_to_the_pair_head():
    assert data.y0_head_folds("cv5_v1", 2) == {0: (0, 2), 1: (1, 2), 3: (2, 3), 4: (2, 4)}
    assert data.y0_head_folds("cv5_v1", "final") == {j: (j,) for j in range(5)}


@pytest.mark.parametrize("cv_round", [*range(5), "final"])
def test_no_tile_gets_y0_from_a_head_that_saw_its_fold_or_the_scored_fold(cv_round):
    mapping = data.y0_head_folds("cv5_v1", cv_round)
    scored = set() if cv_round == "final" else {cv_round}
    assert set(mapping) == set(range(5)) - scored  # the scored fold has no training head
    for fold, excluded in mapping.items():
        assert {fold} | scored <= set(excluded)
        assert excluded in data.cv_head_sets("cv5_v1")


def test_cv_head_sets_are_the_5_single_and_10_pair_heads():
    sets = data.cv_head_sets("cv5_v1")
    assert sets == [(k,) for k in range(5)] + list(itertools.combinations(range(5), 2))
    assert data.cv_head_tag("cv5_v1", (0, 3)) == "cv5_v1_x03"


def test_unknown_cv_round_refused():
    with pytest.raises(ValueError, match="cv_round 5"):
        data.y0_head_folds("cv5_v1", 5)


def _heads(n, c=8):
    out = []
    for k in range(n):
        torch.manual_seed(k)
        out.append(H0Head(c).eval())
    return out


def test_two_fold_list_and_explicit_mapping_equal_the_old_pick_bit_for_bit():
    h = _heads(2)
    f = torch.rand(6, 8, 4, 4)
    fold = torch.tensor([0, 1, 1, 0, 0, 1])
    # the pick of roadseg/train.py:oof_y0 at 24cf95b, verbatim
    y_from = [h0_logits(x, f, (32, 32)) for x in h]
    old = torch.where((fold == 0).view(-1, 1, 1, 1), y_from[1], y_from[0])
    assert torch.equal(train.oof_y0(h, f, fold, (32, 32)), old)
    assert torch.equal(train.oof_y0({0: h[1], 1: h[0]}, f, fold, (32, 32)), old)
    idx = torch.tensor([0, 1, 3, 0, 0, 2])  # callers that pass a tile index as the fold: nonzero = fold 1
    assert torch.equal(train.oof_y0(h, f, idx, (32, 32)), old)


def test_mapping_gives_each_tile_its_folds_head():
    h = _heads(3)
    f = torch.rand(3, 8, 4, 4)
    y = train.oof_y0({0: h[2], 3: h[0], 4: h[1]}, f, torch.tensor([3, 0, 4]), (16, 16))
    want = [h0_logits(h[i], f, (16, 16))[b] for b, i in enumerate((0, 2, 1))]
    assert all(torch.equal(y[b], want[b]) for b in range(3))


def test_tile_of_an_unmapped_fold_refused():
    h = _heads(2)
    with pytest.raises(ValueError, match=r"fold\(s\) \[2\] have no out-of-fold head"):
        train.oof_y0({0: h[0], 1: h[1]}, torch.rand(2, 8, 4, 4), torch.tensor([0, 2]), (16, 16))


@pytest.fixture
def tr(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(data.REPO / "scripts"))
    monkeypatch.delitem(sys.modules, "train_refiner", raising=False)
    import train_refiner
    monkeypatch.setattr(ae, "h0_file", lambda tag: tmp_path / f"h0_{tag}.safetensors")
    monkeypatch.setattr(ae, "CHANNELS", 8)
    monkeypatch.setattr(dinov2.H0Head, "cuda", lambda self: self)
    monkeypatch.setattr(dinov2.H0HeadStd, "cuda", lambda self: self)
    return train_refiner


def _cv_meta(ex):
    return {"fold_scheme": "cv5_v1", "excluded_folds": ",".join(map(str, ex))}


def _save_cv_heads(tmp_path, meta_of=_cv_meta):
    from safetensors.torch import save_file
    saved = {}
    for i, ex in enumerate(data.cv_head_sets("cv5_v1")):
        torch.manual_seed(100 + i)
        h = H0Head(8)
        save_file({f"head.{n}": v.contiguous() for n, v in h.state_dict().items()},
                  str(tmp_path / f"h0_{data.cv_head_tag('cv5_v1', ex)}.safetensors"), metadata=meta_of(ex))
        saved[ex] = h
    return saved


def _same(a, b):
    pairs = zip(a.state_dict().values(), b.state_dict().values(), strict=True)
    return all(torch.equal(x, y) for x, y in pairs)


@pytest.mark.parametrize("cv_round", [1, "final"])
def test_load_cv_heads_maps_folds_to_the_round_heads(tr, tmp_path, cv_round):
    saved = _save_cv_heads(tmp_path)
    got = tr.load_fold_heads({"fold_scheme": "cv5_v1", "cv_round": cv_round})
    want = data.y0_head_folds("cv5_v1", cv_round)
    assert sorted(got) == sorted(want)
    assert all(_same(got[j], saved[want[j]]) for j in want)


def test_cv_head_whose_metadata_saw_the_scored_fold_refused(tr, tmp_path):
    # x03 claims it was trained without fold 0 only: in round 3 it would have seen the scored fold
    _save_cv_heads(tmp_path, lambda ex: {"fold_scheme": "cv5_v1",
                                         "excluded_folds": "0" if ex == (0, 3) else ",".join(map(str, ex))})
    with pytest.raises(ValueError, match="excluded folds \\[0\\].*must exclude \\[0, 3\\]"):
        tr.load_fold_heads({"fold_scheme": "cv5_v1", "cv_round": 3})
    assert len(tr.load_fold_heads({"fold_scheme": "cv5_v1", "cv_round": 1})) == 4  # x03 is not used there


@pytest.mark.parametrize("meta", [{"fold_scheme": "region_v1", "excluded_folds": "0"},
                                  {"fold_scheme": "cv5_v1"}, None])
def test_cv_head_without_cv_metadata_refused(tr, tmp_path, meta):
    _save_cv_heads(tmp_path, lambda ex: meta)
    with pytest.raises(ValueError, match="fold head .* (fold scheme|excluded_folds)"):
        tr.load_fold_heads({"fold_scheme": "cv5_v1", "cv_round": "final"})


def test_cv_scheme_without_round_refused(tr):
    with pytest.raises(ValueError, match="cv_round"):
        tr.load_fold_heads({"fold_scheme": "cv5_v1"})


def test_frozen_head_respects_head_class_metadata(tr, tmp_path):
    """D058: a fold-head file's tensors alone can't say whether it was trained with H0Head or
    H0HeadStd (byte-identical state_dict by design) -- only the head_class metadata can. Loading the
    wrong class would silently run the wrong forward computation with no error at all."""
    from safetensors.torch import save_file
    torch.manual_seed(0)
    h = H0HeadStd(8)
    path = tmp_path / "h0_fold0.safetensors"
    save_file({f"head.{n}": v.contiguous() for n, v in h.state_dict().items()}, str(path),
              metadata={"fold_scheme": "id64", "head_class": "std"})
    loaded = tr._frozen_head(path)
    assert type(loaded) is H0HeadStd
    assert _same(loaded, h)


def test_frozen_head_defaults_to_h0head_missing_head_class(tr, tmp_path):
    """Every fold-head file saved before D058 has no head_class metadata at all."""
    from safetensors.torch import save_file
    h = H0Head(8)
    path = tmp_path / "h0_fold0.safetensors"
    save_file({f"head.{n}": v.contiguous() for n, v in h.state_dict().items()}, str(path),
              metadata={"fold_scheme": "id64"})
    loaded = tr._frozen_head(path)
    assert type(loaded) is H0Head


def test_fit_on_rows_equals_fit_on_the_copy():
    feats = torch.rand(6, 8, 4, 4).half()
    labels = torch.randint(0, 4, (6, 16, 16), dtype=torch.uint8)
    rows = torch.tensor([0, 2, 3, 5])
    a = th.fit(feats[rows], labels[rows], seed=7, epochs=2, bs=2, device="cpu")
    b = th.fit(feats, labels, seed=7, epochs=2, bs=2, device="cpu", rows=rows)
    assert _same(a, b)


@pytest.fixture
def h0(monkeypatch):
    monkeypatch.syspath_prepend(str(data.REPO / "scripts"))
    monkeypatch.delitem(sys.modules, "train_h0", raising=False)
    import train_h0
    return train_h0


def test_cv_mode_trains_15_heads_each_without_its_folds(h0, cv_file, monkeypatch, tmp_path):
    tiles = [_tile("train", "rural", 0), _tile("dev", "rural", 2522), _tile("dev", "urban", 2600),
             _tile("train", "urban", 1400), _tile("holdout", "rural", 2525)]   # folds 0..4 in this order
    monkeypatch.setattr(data, "read_split", lambda p: tiles)
    monkeypatch.setattr(ae, "cache_key", lambda: type("K", (), {"__dict__": {}})())
    ids = torch.arange(5.0)
    monkeypatch.setattr(h0, "load", lambda ts, key: (ids.view(5, 1, 1, 1), ids.view(5, 1, 1),
                                                      [t.domain for t in ts]))
    fits, saved, scored = [], {}, []
    monkeypatch.setattr(th, "fit", lambda f, lab, seed, tag, rows, **kw:
                        fits.append((tag, seed, f[rows].flatten().tolist())) or tag)
    monkeypatch.setattr(th, "score", lambda head, f, lab, doms, rows:
                        scored.append((head, f[rows].flatten().tolist())) or {"overall": {"quality": 0.5}})
    monkeypatch.setattr(h0, "save_head", lambda tag, h, metadata=None: saved.setdefault(tag, metadata))
    monkeypatch.setattr(ae, "save_baseline", lambda h: pytest.fail("cv scheme overwrote the baseline"))
    record = {}
    monkeypatch.setattr(runlog, "start", lambda d, cfg: record.setdefault("cfg", cfg) and {})
    monkeypatch.setattr(runlog, "finish", lambda d, rec, out: record.setdefault("out", out))
    monkeypatch.setattr(runlog, "git_state", lambda: {"git_head": "abc", "git_dirty": False})
    monkeypatch.setattr(paths, "TEAM", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_h0.py", "--fold-scheme", "cv5_v1"])
    h0.main()
    assert len(fits) == 15
    for tag, seed, rows in fits:
        ex = tuple(int(c) for c in tag.split("_x")[1])
        assert rows == [float(j) for j in range(5) if j not in ex]          # never a tile of an excluded fold
        assert saved[tag] == {"fold_scheme": "cv5_v1", "excluded_folds": ",".join(map(str, ex)),
                              "seed": str(seed), "git_head": "abc", "git_dirty": "False",
                              "fold_file_sha256": data.sha256(cv_file[0])}
    assert sorted(s for _, s, _ in fits) == list(range(20, 35))
    assert ("cv5_v1_x24", [2.0]) in scored and ("cv5_v1_x24", [4.0]) in scored  # each excluded fold, alone
    assert len(scored) == 5 + 2 * 10
    assert record["out"]["heads"]["cv5_v1_x24"]["oof"] == {"2": {"overall": {"quality": 0.5}},
                                                           "4": {"overall": {"quality": 0.5}}}


def _main(tr, monkeypatch, tmp_path, cfg_extra):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"seed": 11, "fold_scheme": "cv5_v1", **cfg_extra}))
    tiles = [_tile("train", "rural", 0), _tile("dev", "rural", 2522), _tile("dev", "urban", 2600),
             _tile("train", "urban", 1400), _tile("holdout", "rural", 2525)]   # folds 0..4 in this order
    seen = {}
    monkeypatch.setattr(data, "read_split", lambda p: tiles)
    (tmp_path / "baseline").write_bytes(b"")
    monkeypatch.setattr(ae, "BASELINE_FILE", tmp_path / "baseline")
    monkeypatch.setattr(ae, "cache_key", lambda: cache_key)
    monkeypatch.setattr(tr, "load_fold_heads", lambda c: seen.setdefault("heads", c["cv_round"]))
    monkeypatch.setattr(tr.unrolled, "builder", lambda c, ch: None)
    monkeypatch.setattr(train, "TileSet",
                        lambda ts, *a, **kw: seen.setdefault("tiles", [data.tile_id(t) for t in ts]))

    def fake_fit(c, ts, heads, device, run_dir, **kw):
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "loss_log.json").write_text(json.dumps([{"loss": 1.0}]))

    monkeypatch.setattr(train, "fit", fake_fit)
    monkeypatch.setattr(runlog, "start", lambda d, c: {})
    monkeypatch.setattr(runlog, "finish", lambda *a: None)
    monkeypatch.setattr(paths, "TEAM", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_refiner.py", "--config", str(cfg), "--name", "r"])
    tr.main()
    return seen


cache_key = __import__("roadseg.cache", fromlist=["CacheKey"]).CacheKey("enc", "0" * 64, "p")


def test_cv_round_trains_on_every_split_outside_the_scored_fold(tr, cv_file, monkeypatch, tmp_path):
    seen = _main(tr, monkeypatch, tmp_path, {"cv_round": 1, "stress_fraction": 0.0})
    assert seen == {"heads": 1, "tiles": ["rural/0", "urban/2600", "urban/1400", "rural/2525"]}


def test_cv_round_refuses_training_tiles_without_stress_data(tr, cv_file, monkeypatch, tmp_path):
    from roadseg import cache
    for t in (_tile("train", "rural", 0), _tile("train", "urban", 1400)):  # Train tiles have both today
        img = tmp_path / "stress" / "cv_train_seed1001" / "images" / f"{data.tile_id(t)}.png"
        img.parent.mkdir(parents=True, exist_ok=True)
        img.write_bytes(b"")
        feat = cache.path_for(tmp_path / "features", cache_key, t, "stress1001")
        feat.parent.mkdir(parents=True, exist_ok=True)
        feat.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="2 of 4 training tiles lack a training-stress image"):
        _main(tr, monkeypatch, tmp_path, {"cv_round": 2, "stress_fraction": 0.5})
    # no stress draw, no check
    assert _main(tr, monkeypatch, tmp_path, {"cv_round": 2, "stress_fraction": 0.0})["tiles"]


# --- KL-135: the all-data head (scripts/train_h0.py --fold-scheme cv5_v1 --all-data) -------------------

def test_all_data_requires_a_cv_fold_scheme(h0, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_h0.py", "--fold-scheme", "id64", "--all-data"])
    with pytest.raises(ValueError, match="--all-data needs a CV --fold-scheme"):
        h0.main()


def test_all_data_mode_trains_one_head_on_every_tile_no_exclusion(h0, cv_file, monkeypatch, tmp_path):
    tiles = [_tile("train", "rural", 0), _tile("dev", "rural", 2522), _tile("dev", "urban", 2600),
             _tile("train", "urban", 1400), _tile("holdout", "rural", 2525)]   # folds 0..4 in this order
    monkeypatch.setattr(data, "read_split", lambda p: tiles)
    monkeypatch.setattr(ae, "cache_key", lambda: type("K", (), {"__dict__": {}})())

    def fake_load(ts, key):
        idx = torch.tensor([tiles.index(t) for t in ts], dtype=torch.float32)
        return idx.view(-1, 1, 1, 1), idx.view(-1, 1, 1), [t.domain for t in ts]
    monkeypatch.setattr(h0, "load", fake_load)

    class _FakeHead:
        """all_data_head calls .cpu() on the fitted head before bundling it; a bare tag string (the
        existing cv_heads test's fit stand-in) has no such method."""
        def cpu(self):
            return self

        def state_dict(self):
            return {}

    fits = []
    monkeypatch.setattr(th, "fit", lambda f, lab, seed, tag, rows=None, **kw:
                        fits.append((tag, seed, rows, f.flatten().tolist())) or _FakeHead())
    monkeypatch.setattr(th, "score", lambda head, f, lab, doms, rows=None: {"overall": {"quality": 0.5}})
    saved = {}
    monkeypatch.setattr(h0, "save_head", lambda tag, h, metadata=None: saved.setdefault(tag, metadata))
    monkeypatch.setattr(ae, "save_baseline",
                        lambda h: pytest.fail("all-data mode must not overwrite the production baseline"))

    class _StandInVit:
        def state_dict(self):
            return {}
    monkeypatch.setattr(ae, "load_encoder", lambda device: _StandInVit())
    monkeypatch.setattr(ae, "WEIGHTS_DIR", tmp_path)
    (tmp_path / "enc.bin").write_bytes(b"x")
    monkeypatch.setattr(ae, "ENCODER_FILE", tmp_path / "enc.bin")
    monkeypatch.setattr(h0, "missed_and_empty_tiles", lambda fdev, ldev: ([], []))
    monkeypatch.setattr(h0, "recall_on_missed",
                        lambda head, fdev, ldev, idx: {"n": 0, "recall": None, "mean_road_iou": None})
    monkeypatch.setattr(h0, "false_road_cost", lambda head, fdev, ldev, idx: {"n": 0, "n_now_nonempty": 0})
    record = {}
    monkeypatch.setattr(runlog, "start", lambda d, cfg: record.setdefault("cfg", cfg) and {})
    monkeypatch.setattr(runlog, "finish", lambda d, rec, out: record.setdefault("out", out))
    monkeypatch.setattr(runlog, "git_state", lambda: {"git_head": "abc", "git_dirty": False})
    monkeypatch.setattr(paths, "TEAM", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_h0.py", "--fold-scheme", "cv5_v1", "--all-data"])

    h0.main()

    assert len(fits) == 1
    tag, seed, rows, flat = fits[0]
    assert tag == "cv5_v1_all"
    assert seed == 35  # CV_SEED0 (20) + the 15 existing CV heads: the next free slot, never reused
    assert rows is None  # no fold excluded: every tile enters training
    assert sorted(flat) == [0.0, 1.0, 2.0, 3.0, 4.0]  # all 5 tiles, not a subset
    assert "cv5_v1_all" in saved  # save_head was called for the new tag
    baseline_path = tmp_path / "baseline_h0_cv5_v1_all.safetensors"
    assert baseline_path != ae.BASELINE_FILE
    with safe_open(str(baseline_path), "pt") as f:
        meta = f.metadata()
    assert meta["note"] == "all-data head (KL-135), not held-out"
    assert meta["preprocess"] == ae.PREPROCESS  # not dinov2.save_baseline's unconditional own string
    assert record["out"]["tag"] == "cv5_v1_all" and record["out"]["seed"] == 35
    assert "training set" in record["out"]["not_held_out"]  # the descriptive-only caveat is recorded


# --- the diagnostic helpers duplicated from scripts/train_h0_val_like.py into scripts/train_h0.py ------

def _h0_label(road_rows):
    lab = np.ones((4, 4), np.uint8)
    if road_rows is not None:
        lab[road_rows, 1:3] = 3  # h0.ROAD
    return lab


def test_missed_and_empty_tiles_separates_by_gt_road(h0, monkeypatch):
    ldev = torch.from_numpy(np.stack([_h0_label(slice(1, 3)), _h0_label(None), _h0_label(slice(1, 3))]))
    fdev = torch.zeros(3, 1, 1, 1)  # predict() is monkeypatched, contents unused
    preds = iter([np.zeros((4, 4), bool), np.zeros((4, 4), bool), np.ones((4, 4), bool)])
    monkeypatch.setattr(h0, "predict", lambda head, feats_i, shape, device: next(preds))
    monkeypatch.setattr(h0, "production_head", lambda device="cuda": None)
    missed, empty_correct = h0.missed_and_empty_tiles(fdev, ldev, device="cpu")
    assert missed == [0] and empty_correct == [1]


def test_recall_on_missed_counts_non_empty_and_mean_iou(h0, monkeypatch):
    ldev = torch.from_numpy(np.stack([_h0_label(slice(1, 3)), _h0_label(slice(1, 3))]))
    fdev = torch.zeros(2, 1, 1, 1)
    full_road = np.zeros((4, 4), bool)
    full_road[1:3, 1:3] = True  # exact GT road -> IoU 1.0
    empty = np.zeros((4, 4), bool)
    preds = iter([full_road, empty])
    monkeypatch.setattr(h0, "predict", lambda head, feats_i, shape, device: next(preds))
    stats = h0.recall_on_missed(head=None, fdev=fdev, ldev=ldev, indices=[0, 1], device="cpu")
    assert stats["n"] == 2 and stats["recall"] == 0.5
    assert stats["mean_road_iou"] == 0.5  # (1.0 + 0.0) / 2


def test_recall_on_missed_empty_indices(h0):
    assert h0.recall_on_missed(None, None, None, []) == {"n": 0, "recall": None, "mean_road_iou": None}


def test_false_road_cost_counts_newly_nonempty(h0, monkeypatch):
    ldev = torch.from_numpy(np.stack([_h0_label(None), _h0_label(None)]))
    fdev = torch.zeros(2, 1, 1, 1)
    some_road = np.zeros((4, 4), bool)
    some_road[0, 0] = True
    preds = iter([some_road, np.zeros((4, 4), bool)])
    monkeypatch.setattr(h0, "predict", lambda head, feats_i, shape, device: next(preds))
    stats = h0.false_road_cost(head=None, fdev=fdev, ldev=ldev, indices=[0, 1], device="cpu")
    assert stats == {"n": 2, "n_now_nonempty": 1}


def test_false_road_cost_empty_indices(h0):
    assert h0.false_road_cost(None, None, None, []) == {"n": 0, "n_now_nonempty": 0}
