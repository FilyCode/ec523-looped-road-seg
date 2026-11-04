"""Abutting tiles by pixel edge matching, and region folds of Train built from them.

Tiles are non-overlapping 1024 px crops of larger scenes, so two neighbours do not share a border line: the
last column of the left tile and the first column of the right tile are adjacent pixel columns. A match is
therefore near-equality, judged against the tile's own adjacent-column difference (the KL-004 method,
config-repo findings 2026-10-15 domain.md D1): tile i's right edge matches tile j's left edge when
  MAD(i.right, j.left) < thr * MAD(i.right, i.right_inner)   and   < ratio * (second-best MAD over all j),
grey levels, best j over every other tile. Vertical: i.bottom against j.top. Null control: the same search
against candidate edges reversed along their length (same statistics, wrong geometry); it must find ~0.
"""
import random
from collections import Counter

import numpy as np
import torch

THR = 1.5     # KL-004 D1: horizontal thr 1.5 gave 1077 real Val matches, 0 null
RATIO = 0.5   # best must beat the second-best candidate by this factor
SIDES = ("left", "right", "top", "bottom")
# direction -> (side of tile a, side of tile b): a is left of b ("h") or above b ("v")
DIRECTIONS = {"h": ("right", "left"), "v": ("bottom", "top")}


def edges(rgb):
    """Grey border lines of an [H, W, 3] uint8 tile: {side: outer line, side + "_inner": the next line in}."""
    g = np.asarray(rgb, dtype=np.float32).mean(axis=2)
    return {"left": g[:, 0], "left_inner": g[:, 1], "right": g[:, -1], "right_inner": g[:, -2],
            "top": g[0], "top_inner": g[1], "bottom": g[-1], "bottom_inner": g[-2]}


def _best_two(a, b, chunk=256):
    """For each row of a, the index and MAD of the closest row of b (itself excluded) and the second MAD."""
    n = a.shape[0]
    best_j, best, second = np.empty(n, np.int64), np.empty(n, np.float32), np.empty(n, np.float32)
    bt = torch.from_numpy(b)
    for s in range(0, n, chunk):
        d = torch.cdist(torch.from_numpy(a[s:s + chunk]), bt, p=1) / a.shape[1]
        rows = torch.arange(d.shape[0])
        d[rows, rows + s] = float("inf")  # a tile never abuts itself
        v, j = torch.topk(d, 2, dim=1, largest=False)
        best_j[s:s + chunk], best[s:s + chunk], second[s:s + chunk] = j[:, 0], v[:, 0], v[:, 1]
    return best_j, best, second


def match(edge_list, thr=THR, ratio=RATIO, null=False):
    """Abutting pairs [(a, b, direction, mad)] by index into edge_list (a left of / above b).
    null=True reverses every candidate edge: the negative control."""
    out = []
    for direction, (side_a, side_b) in DIRECTIONS.items():
        a = np.stack([e[side_a] for e in edge_list])
        b = np.stack([e[side_b] for e in edge_list])
        if null:
            b = np.ascontiguousarray(b[:, ::-1])
        scale = np.abs(a - np.stack([e[side_a + "_inner"] for e in edge_list])).mean(axis=1)
        best_j, best, second = _best_two(a, b)
        ok = (best < thr * scale) & (best < ratio * second)
        out += [(int(i), int(best_j[i]), direction, float(best[i])) for i in np.flatnonzero(ok)]
    return out


def split_pair(split_a, split_b):
    return "-".join(sorted((split_a, split_b)))


def pair_counts(pairs, splits):
    """{direction: {"dev-train": n, ...}} for pairs of indices into `splits`."""
    out = {d: Counter() for d in DIRECTIONS}
    for a, b, d, _ in pairs:
        out[d][split_pair(splits[a], splits[b])] += 1
    return {d: dict(sorted(c.items())) for d, c in out.items()}


def components(ids, pairs):
    """Connected components (union-find) of the graph on `ids` with edges `pairs` [(id, id)]; each component
    sorted, the list sorted by (-size, first id)."""
    parent = {i: i for i in ids}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups = {}
    for i in ids:
        groups.setdefault(root(i), []).append(i)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: (-len(g), g[0]))


def region_folds(domain_of, pairs):
    """Two folds: whole components of the abutment graph, largest first, each into the fold that leaves the
    smaller summed per-domain imbalance (ties: fold 0). Deterministic.
    domain_of: {tile id: domain} (the tiles to fold); pairs: [(id, id)] among them."""
    domains = sorted(set(domain_of.values()))
    count = [dict.fromkeys(domains, 0), dict.fromkeys(domains, 0)]
    fold = {}
    for comp in components(sorted(domain_of), pairs):
        add = Counter(domain_of[i] for i in comp)
        # summed per-domain |fold0 - fold1| after putting the component into fold 0, resp. fold 1
        cost = [sum(abs(count[0][d] - count[1][d] + (add[d] if k == 0 else -add[d])) for d in domains)
                for k in (0, 1)]
        k = 0 if cost[0] <= cost[1] else 1
        for d in domains:
            count[k][d] += add[d]
        fold.update(dict.fromkeys(comp, k))
    return fold


CV_OBJECTIVE = ("sum over folds of (n_f - N/k)^2 + sum over domains of (n_fd - N_d/k)^2; "
                "components in a seeded random order, then stably sorted largest first; each into the fold "
                "with the lowest objective after adding it (ties: lowest fold)")


def cv_cost(count, totals, k):
    """CV_OBJECTIVE of per-fold domain counts `count` [{domain: n}] against the totals {domain: N_d}."""
    n = sum(totals.values())
    return sum((sum(c.values()) - n / k) ** 2 + sum((c[d] - totals[d] / k) ** 2 for d in totals)
               for c in count)


def cv_folds(domain_of, pairs, k, seed):
    """k folds of whole components of the abutment graph (CV_OBJECTIVE); deterministic for a given seed and
    independent of the order of domain_of and pairs. domain_of: {tile id: domain}; pairs: [(id, id)]."""
    if k < 2:
        raise ValueError(f"k must be at least 2 for cross-validation, got {k}")
    unknown = sorted({i for pair in pairs for i in pair} - set(domain_of))
    if unknown:
        raise ValueError(f"{len(unknown)} pair ids not in domain_of (first: {unknown[:3]})")
    comps = components(sorted(domain_of), pairs)
    if len(comps) < k:
        raise ValueError(f"{len(comps)} components cannot fill k={k} folds")
    random.Random(seed).shuffle(comps)
    comps.sort(key=len, reverse=True)  # stable: equal sizes keep their seeded order
    totals = Counter(domain_of.values())
    count = [dict.fromkeys(totals, 0) for _ in range(k)]
    fold = {}
    for comp in comps:
        add = Counter(domain_of[i] for i in comp)
        cost = []
        for f in range(k):
            trial = [{d: c[d] + (add[d] if g == f else 0) for d in totals} for g, c in enumerate(count)]
            cost.append(cv_cost(trial, totals, k))
        best = cost.index(min(cost))
        for d in add:
            count[best][d] += add[d]
        fold.update(dict.fromkeys(comp, best))
    return fold


def straddling(fold, pairs):
    """Pairs [(id, id)] whose two tiles sit in different folds (0 for region folds by construction)."""
    return [(a, b) for a, b in pairs if fold[a] != fold[b]]
