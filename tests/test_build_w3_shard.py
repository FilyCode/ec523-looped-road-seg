from scripts import build_w3_shard as bws


def _ring(n, prefix):
    """n tiles in one connected ring (each abuts the next): a single component."""
    ids = [f"{prefix}/{i}" for i in range(n)]
    pairs = [(f"{prefix}/{i}", f"{prefix}/{(i + 1) % n}") for i in range(n)]
    return ids, pairs


def test_pick_components_never_splits_a_component():
    ids_a, pairs_a = _ring(10, "a")
    ids_b, pairs_b = _ring(6, "b")
    domain_of = {i: "urban" for i in ids_a} | {i: "rural" for i in ids_b}
    comps = [sorted(ids_a), sorted(ids_b)]
    picked, counts = bws.pick_components(domain_of, comps, target=5, seed=1)
    # target 5 is inside the first component picked: pick_components must still take it whole, not partial.
    picked_ids = {i for c in picked for i in c}
    assert picked_ids in ({*ids_a}, {*ids_b}, {*ids_a, *ids_b})
    assert sum(counts.values()) == len(picked_ids)


def test_pick_components_prefers_balance():
    # One big urban-only component and several small rural-only ones: picking toward a mid-size target
    # should reach for rural components to balance, not take the single urban block alone.
    urban_ids = [f"u/{i}" for i in range(20)]
    rural_comps = [[f"r{k}/{i}" for i in range(4)] for k in range(5)]
    domain_of = {i: "urban" for i in urban_ids}
    for c in rural_comps:
        domain_of |= {i: "rural" for i in c}
    comps = [urban_ids, *rural_comps]
    picked, counts = bws.pick_components(domain_of, comps, target=24, seed=0)
    assert counts.get("rural", 0) > 0  # not urban-only despite the urban block alone covering the target


def test_pick_components_deterministic():
    ids_a, pairs_a = _ring(8, "a")
    ids_b, pairs_b = _ring(8, "b")
    ids_c, pairs_c = _ring(8, "c")
    domain_of = {i: "urban" for i in [*ids_a, *ids_b]} | {i: "rural" for i in ids_c}
    comps = [sorted(ids_a), sorted(ids_b), sorted(ids_c)]
    r1 = bws.pick_components(domain_of, comps, target=10, seed=42)
    r2 = bws.pick_components(domain_of, comps, target=10, seed=42)
    assert r1 == r2


def test_cross_pairs_is_order_agnostic():
    pairs = [{"a": "train/1", "b": "dev/1", "dir": "h", "mad": 0.1},
             {"a": "dev/2", "b": "train/2", "dir": "v", "mad": 0.2},
             {"a": "train/3", "b": "train/4", "dir": "h", "mad": 0.3},
             {"a": "dev/3", "b": "dev/4", "dir": "h", "mad": 0.4}]
    train_ids = {"train/1", "train/2", "train/3", "train/4"}
    dev_ids = {"dev/1", "dev/2", "dev/3", "dev/4"}
    got = bws.cross_pairs(pairs, train_ids, dev_ids)
    assert sorted(got) == [("dev/2", "train/2"), ("train/1", "dev/1")]


def test_build_drops_dev_tiles_that_abut_a_shard_train_tile():
    Tile = type("Tile", (), {})

    def tile(split, domain, stem):
        t = Tile()
        t.split, t.domain, t.name = split, domain, f"{stem}.png"
        return t

    tiles = [tile("train", "rural", "100"), tile("train", "rural", "101"), tile("dev", "rural", "200"),
             tile("dev", "rural", "201")]
    pairs = [{"a": "rural/100", "b": "rural/200", "dir": "h", "mad": 0.0}]  # a cross-split pair
    rec = bws.build(tiles, pairs, target_train=2, target_dev=2, seed=0)
    assert "rural/100" in rec["shard_train"]
    assert "rural/200" not in rec["shard_dev"]
    assert rec["dev_tiles_dropped_for_train_adjacency"] == ["rural/200"]
