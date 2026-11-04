import numpy as np

from roadseg import abutment

ROWS, COLS, T = 3, 4, 128  # long border lines, like the real 1024 px ones, keep the MAD stable


def _smooth(rng, h, w):
    """A random scene: a sum of low-frequency waves plus pixel noise, RGB uint8. Neighbouring columns differ
    a little (noise and gradient); unrelated edges differ a lot."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    out = np.zeros((h, w, 3))
    for ch in range(3):
        for _ in range(6):
            fy, fx = rng.uniform(-0.08, 0.08, 2)
            phase = rng.uniform(0, 6.3)
            out[..., ch] += rng.uniform(10, 25) * np.sin(2 * np.pi * (fy * yy + fx * xx) + phase)
    out += 128 + rng.normal(0, 2, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _mosaic():
    """ROWS x COLS tiles cut from one scene (row-major ids 0..11) plus 4 tiles from other scenes (12..15)."""
    rng = np.random.default_rng(0)
    scene = _smooth(rng, ROWS * T, COLS * T)
    tiles = [scene[r * T:(r + 1) * T, c * T:(c + 1) * T] for r in range(ROWS) for c in range(COLS)]
    tiles += [_smooth(rng, T, T) for _ in range(4)]
    truth = {(r * COLS + c, r * COLS + c + 1, "h") for r in range(ROWS) for c in range(COLS - 1)}
    truth |= {(r * COLS + c, (r + 1) * COLS + c, "v") for r in range(ROWS - 1) for c in range(COLS)}
    return tiles, truth


def test_match_recovers_the_mosaic_and_null_finds_nothing():
    tiles, truth = _mosaic()
    e = [abutment.edges(t) for t in tiles]
    found = abutment.match(e)
    assert {(a, b, d) for a, b, d, _ in found} == truth
    assert abutment.match(e, null=True) == []


def test_ratio_test_rejects_an_ambiguous_match():
    tiles, _ = _mosaic()
    tiles.append(tiles[1].copy())  # tile 16 = copy of tile 1: tile 0's right edge has two equal candidates
    found = {(a, b, d) for a, b, d, _ in abutment.match([abutment.edges(t) for t in tiles])}
    assert (0, 1, "h") not in found and (0, 16, "h") not in found
    assert (1, 2, "h") in found


def test_uniform_borders_never_match():
    flat = [np.full((T, T, 3), 7, np.uint8) for _ in range(3)]
    assert abutment.match([abutment.edges(t) for t in flat]) == []


def test_pair_counts_by_split_pair():
    pairs = [(0, 1, "h", 1.0), (1, 2, "h", 1.0), (2, 0, "v", 1.0)]
    assert abutment.pair_counts(pairs, ["train", "dev", "holdout"]) == {
        "h": {"dev-train": 1, "dev-holdout": 1}, "v": {"holdout-train": 1}}


def test_components_union_find():
    comps = abutment.components(list("abcdef"), [("a", "b"), ("c", "b"), ("e", "f")])
    assert comps == [["a", "b", "c"], ["e", "f"], ["d"]]


def test_region_folds_keep_components_whole_and_balance_domains():
    domain_of = {f"r{i}": "rural" for i in range(8)} | {f"u{i}": "urban" for i in range(6)}
    pairs = [("r0", "r1"), ("r1", "r2"), ("r3", "r4"), ("u0", "u1"), ("u2", "u3"), ("u3", "u4")]
    fold = abutment.region_folds(domain_of, pairs)
    assert set(fold) == set(domain_of)
    assert abutment.straddling(fold, pairs) == []
    for dom in ("rural", "urban"):
        n = [sum(fold[t] == k for t, d in domain_of.items() if d == dom) for k in (0, 1)]
        assert abs(n[0] - n[1]) <= 1, (dom, n)
    assert fold == abutment.region_folds(dict(reversed(list(domain_of.items()))), list(reversed(pairs)))


def test_straddling_finds_a_broken_assignment():
    pairs = [("a", "b"), ("b", "c")]
    assert abutment.straddling({"a": 0, "b": 0, "c": 1}, pairs) == [("b", "c")]

