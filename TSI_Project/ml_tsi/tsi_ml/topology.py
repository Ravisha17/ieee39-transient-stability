"""Hard-coded IEEE 39-bus (New England) topology and contingency geometry.

Everything here is a pure function of the ContingencyLocation string plus public
benchmark data of the IEEE-39 system (branch list, branch reactances in p.u. on
100 MVA base, nominal bus loads and generator outputs).  No simulation output is
used, so these features are leakage-free.

The 46 branches below are exactly the 46 LINE_TRIP locations found in the CSV.
"""
from __future__ import annotations

import re
from collections import deque
from functools import lru_cache
from itertools import combinations

import numpy as np

N_BUS = 39
GEN_BUSES = list(range(30, 40))      # generator g sits on bus g
REF_GEN = 39                         # reference machine (TSI always 100)
MODEL_GENS = list(range(30, 39))     # generators that get a classifier

# (from_bus, to_bus, x_pu) -- IEEE 39-bus benchmark branch data (34 lines + 12 transformers)
BRANCHES = [
    (1, 2, 0.0411), (1, 39, 0.0250), (2, 3, 0.0151), (2, 25, 0.0086), (2, 30, 0.0181),
    (3, 4, 0.0213), (3, 18, 0.0133), (4, 5, 0.0128), (4, 14, 0.0129), (5, 6, 0.0026),
    (5, 8, 0.0112), (6, 7, 0.0092), (6, 11, 0.0082), (6, 31, 0.0250), (7, 8, 0.0046),
    (8, 9, 0.0363), (9, 39, 0.0250), (10, 11, 0.0043), (10, 13, 0.0043), (10, 32, 0.0200),
    (11, 12, 0.0435), (12, 13, 0.0435), (13, 14, 0.0101), (14, 15, 0.0217), (15, 16, 0.0094),
    (16, 17, 0.0089), (16, 19, 0.0195), (16, 21, 0.0135), (16, 24, 0.0059), (17, 18, 0.0082),
    (17, 27, 0.0173), (19, 20, 0.0138), (19, 33, 0.0142), (20, 34, 0.0180), (21, 22, 0.0140),
    (22, 23, 0.0096), (22, 35, 0.0143), (23, 24, 0.0350), (23, 36, 0.0272), (25, 26, 0.0323),
    (25, 37, 0.0232), (26, 27, 0.0147), (26, 28, 0.0474), (26, 29, 0.0625), (28, 29, 0.0151),
    (29, 38, 0.0156),
]
BRANCH_X = {(a, b): x for a, b, x in BRANCHES}

# Nominal (100 %) active load of the 12 load buses used in the dataset (sum = 3850.4 MW,
# which matches TotalLoadMW / LoadLevel * 100 in the CSV).
LOAD_MW = {3: 322.0, 4: 500.0, 7: 233.8, 8: 522.0, 12: 7.5, 15: 320.0, 16: 329.0,
           18: 158.0, 20: 628.0, 21: 274.0, 23: 247.5, 24: 308.6}
LOAD_BUSES = sorted(LOAD_MW)
BASE_TOTAL_LOAD_MW = sum(LOAD_MW.values())

# Nominal IEEE-39 generator outputs (MW) - only used as a size proxy for "MW lost".
GEN_MW = {30: 250.0, 31: 677.9, 32: 650.0, 33: 632.0, 34: 508.0, 35: 650.0,
          36: 560.0, 37: 540.0, 38: 830.0, 39: 1000.0}

ISLAND_X = 1.0  # effective reactance assigned to an islanded generator (>> any real value ~0.1 pu)

# ----------------------------------------------------------------------------------------
# Valid contingency catalogue (generated from the topology; equals the 169 CSV locations)
# ----------------------------------------------------------------------------------------
def _catalogue() -> dict[str, str]:
    cat = {}
    for b in LOAD_BUSES:
        cat[f"BUS_{b}"] = "LOAD_BUS_TRIP"
    for a, b in combinations(LOAD_BUSES, 2):
        cat[f"BUS_{a}_{b}"] = "DOUBLE_LOAD_BUS_TRIP"
    for a, b, _ in BRANCHES:
        cat[f"LINE_{a}_{b}_1"] = "LINE_TRIP"
    for g in MODEL_GENS:
        cat[f"GEN_{g}"] = "GEN_TRIP"
    for a, b in combinations(MODEL_GENS, 2):
        cat[f"GEN_{a}_{b}"] = "DOUBLE_GEN_TRIP"
    return cat


LOCATION_TO_TYPE = _catalogue()
VALID_LOCATIONS = sorted(LOCATION_TO_TYPE)
VALID_CTYPES = ["LOAD_BUS_TRIP", "DOUBLE_LOAD_BUS_TRIP", "LINE_TRIP", "GEN_TRIP", "DOUBLE_GEN_TRIP"]
VALID_DISPATCH = ["D1", "D2", "D3", "D4", "D5"]
LOAD_RANGE = (80.0, 120.0)


def parse_location(loc: str) -> dict:
    """Split a ContingencyLocation string into its electrical elements."""
    m = re.fullmatch(r"(BUS|LINE|GEN)_(\d+(?:_\d+)*)", str(loc))
    if not m:
        raise ValueError(f"Cannot parse ContingencyLocation '{loc}'")
    kind, nums = m.group(1), [int(x) for x in m.group(2).split("_")]
    out = {"kind": kind, "removed_buses": set(), "removed_branches": set(),
           "tripped_gens": set(), "line": None}
    if kind == "BUS":
        out["removed_buses"] = set(nums)
        out["n_elem"] = len(nums)
    elif kind == "LINE":
        a, b = nums[0], nums[1]
        out["line"] = (a, b)
        out["removed_branches"] = {(a, b)}
        out["n_elem"] = 1
    else:
        out["tripped_gens"] = set(nums)
        out["n_elem"] = len(nums)
    out["touch_buses"] = sorted(out["removed_buses"] | out["tripped_gens"]
                                | (set(out["line"]) if out["line"] else set()))
    return out


# ----------------------------------------------------------------------------------------
# Graph helpers
# ----------------------------------------------------------------------------------------
def _adjacency(removed_buses=(), removed_branches=()):
    adj = {b: set() for b in range(1, N_BUS + 1) if b not in removed_buses}
    for a, b, _ in BRANCHES:
        if (a, b) in removed_branches or a in removed_buses or b in removed_buses:
            continue
        adj[a].add(b)
        adj[b].add(a)
    return adj


def _bfs(adj, sources):
    dist = {s: 0 for s in sources if s in adj}
    q = deque(dist)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def _zbus(removed_buses=(), removed_branches=()):
    """Reactance 'Zbus' of the component containing the reference bus, grounded at bus 39.

    Returns (Z, index) where Z[i, j] is defined for buses in the reference island; the
    effective (Thevenin) reactance between buses i and j is Z_ii + Z_jj - 2 Z_ij.
    """
    adj = _adjacency(removed_buses, removed_branches)
    island = sorted(_bfs(adj, [REF_GEN]))
    nodes = [b for b in island if b != REF_GEN]
    idx = {b: i for i, b in enumerate(nodes)}
    B = np.zeros((len(nodes), len(nodes)))
    for a, b, x in BRANCHES:
        if (a, b) in removed_branches or a not in adj or b not in adj:
            continue
        if a not in island or b not in island:
            continue
        y = 1.0 / x
        for u, v in ((a, b), (b, a)):
            if u in idx:
                B[idx[u], idx[u]] += y
                if v in idx:
                    B[idx[u], idx[v]] -= y
    Z = np.linalg.inv(B)
    return Z, idx, set(island), adj


def _xeff(Z, idx, i, j):
    zi = Z[idx[i], idx[i]] if i in idx else 0.0  # reference bus has zero self-impedance
    zj = Z[idx[j], idx[j]] if j in idx else 0.0
    zij = Z[idx[i], idx[j]] if (i in idx and j in idx) else 0.0
    return float(zi + zj - 2 * zij)


_Z0, _IDX0, _, _ADJ0 = _zbus()


@lru_cache(maxsize=None)
def location_features(loc: str) -> dict:
    """Static (load-independent) features of one contingency location."""
    p = parse_location(loc)
    f: dict[str, float] = {}
    touch = p["touch_buses"]
    f["n_elem"] = p["n_elem"]
    f["is_double"] = int(p["n_elem"] > 1)
    f["lost_load_base_mw"] = sum(LOAD_MW.get(b, 0.0) for b in p["removed_buses"])
    f["lost_gen_base_mw"] = sum(GEN_MW[g] for g in p["tripped_gens"])
    if p["line"]:
        a, b = p["line"]
        f["line_x"] = BRANCH_X[(a, b)]
        f["line_is_gen_tf"] = int(a in GEN_BUSES or b in GEN_BUSES)
    else:
        f["line_x"] = 0.0
        f["line_is_gen_tf"] = 0
    # bus numbers of the contingency elements (sorted, 0 if absent)
    f["elem_bus_1"] = touch[0]
    f["elem_bus_2"] = touch[1] if len(touch) > 1 else 0
    f["contingency_degree"] = sum(len(_ADJ0[b]) for b in touch)

    # post-contingency network
    Zp, idxp, island_ref, adjp = _zbus(p["removed_buses"], p["removed_branches"])
    comps = _components(adjp)
    n_isl_bus = sum(1 for b in adjp if b not in island_ref)
    f["n_islanded_buses"] = n_isl_bus
    f["islanded_load_base_mw"] = sum(LOAD_MW.get(b, 0.0) for b in adjp if b not in island_ref)
    f["islanded_gen_base_mw"] = sum(GEN_MW[g] for g in MODEL_GENS
                                    if g not in island_ref and g not in p["tripped_gens"])
    f["n_islanded_gens"] = sum(1 for g in MODEL_GENS if g not in island_ref and g not in p["tripped_gens"])
    hop0 = _bfs(_ADJ0, touch)
    min_x_any = np.inf
    for g in GEN_BUSES:
        hop = hop0.get(g, 99)
        xd = min(_xeff(_Z0, _IDX0, t, g) for t in touch)
        min_x_any = min(min_x_any, xd) if g != REF_GEN else min_x_any
        f[f"hop_G{g}"] = hop
        f[f"xdist_G{g}"] = xd
        f[f"touch_G{g}"] = int(hop == 0)
        f[f"near_G{g}"] = int(hop <= 2)
        if g == REF_GEN:
            continue
        f[f"trip_G{g}"] = int(g in p["tripped_gens"])
        x_pre = _xeff(_Z0, _IDX0, g, REF_GEN)
        if g in island_ref:
            x_post = _xeff(Zp, idxp, g, REF_GEN)
            f[f"island_G{g}"] = 0
            f[f"island_balance_G{g}"] = 0.0
        else:
            x_post = ISLAND_X
            f[f"island_G{g}"] = 1
            comp = next(c for c in comps if g in c)
            gen_mw = sum(GEN_MW[h] for h in MODEL_GENS if h in comp and h not in p["tripped_gens"])
            load_mw = sum(LOAD_MW.get(b, 0.0) for b in comp)
            f[f"island_balance_G{g}"] = (gen_mw - load_mw) / 1000.0
        f[f"xref_post_G{g}"] = x_post
        f[f"dxref_G{g}"] = x_post - x_pre
        f[f"xref_ratio_G{g}"] = x_post / x_pre
    f["min_xdist_gen"] = float(min_x_any)
    return f


def _components(adj):
    seen, comps = set(), []
    for b in adj:
        if b in seen:
            continue
        c = set(_bfs(adj, [b]))
        seen |= c
        comps.append(c)
    return comps


def xref_pre(g: int) -> float:
    return _xeff(_Z0, _IDX0, g, REF_GEN)
