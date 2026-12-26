"""Ensembling (soft vote, stacking, OR-of-generators for ANY) and per-target model selection."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import data as D
from .evaluation import best_threshold, binary_metrics

EPS = 1e-4


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def combine(spec, cols, gen_scores=None, gen_thresholds=None):
    """Combine member score columns according to a target spec (used for OOF and deployment)."""
    kind = spec["kind"]
    if kind == "single":
        return cols[0]
    if kind == "vote":
        return np.mean(np.column_stack(cols), axis=1)
    if kind == "stack":
        z = np.column_stack([_logit(c) for c in cols]) @ np.asarray(spec["coef"]) + spec["intercept"]
        return 1.0 / (1.0 + np.exp(-z))
    if kind == "or_gens":
        # score >= 0.5  <=>  at least one generator flag is raised
        r = np.column_stack([gen_scores[:, j] / max(gen_thresholds[j], EPS) for j in range(gen_scores.shape[1])])
        return np.clip(r.max(axis=1) / 2.0, 0, 1)
    raise ValueError(kind)


def _top_distinct(singles, k):
    """Best run per family, then top-k families (diversity for ensembles)."""
    seen, out = set(), []
    for c in singles:
        if c["family"] in seen:
            continue
        seen.add(c["family"])
        out.append(c)
        if len(out) == k:
            break
    return out


def build_candidates(runs: dict, Y, splits, cfg) -> dict:
    """For every target: list of candidate dicts with OOF score, threshold and CV metrics."""
    out = {}
    for j, t in enumerate(D.TARGETS):
        y = Y[:, j]
        singles = []
        for name, r in runs.items():
            p = r["P"][:, j]
            thr = best_threshold(y, p)
            m = binary_metrics(y, p, thr)
            singles.append({"name": name, "family": r["family"], "kind": "single", "members": [name],
                            "P": p, "threshold": thr, "metrics": m})
        singles.sort(key=lambda c: -c["metrics"]["f1"])
        cands = list(singles)
        vk = _top_distinct(singles, cfg["ensemble"]["vote_top_k"])
        if len(vk) >= 2:
            spec = {"kind": "vote", "members": [c["name"] for c in vk]}
            p = combine(spec, [c["P"] for c in vk])
            thr = best_threshold(y, p)
            cands.append({**spec, "name": "vote(" + "+".join(spec["members"]) + ")", "family": "ensemble",
                          "P": p, "threshold": thr, "metrics": binary_metrics(y, p, thr)})
        sk = _top_distinct(singles, cfg["ensemble"]["stack_top_k"])
        if len(sk) >= 2:
            Z = np.column_stack([_logit(c["P"]) for c in sk])
            p = np.zeros(len(y))
            for tr, va in splits:   # meta-learner evaluated out-of-fold on the OOF scores
                lr = LogisticRegression(C=1.0, max_iter=2000).fit(Z[tr], y[tr])
                p[va] = lr.predict_proba(Z[va])[:, 1]
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(Z, y)
            thr = best_threshold(y, p)
            spec = {"kind": "stack", "members": [c["name"] for c in sk], "coef": lr.coef_[0].tolist(),
                    "intercept": float(lr.intercept_[0])}
            cands.append({**spec, "name": "stack(" + "+".join(spec["members"]) + ")", "family": "ensemble",
                          "P": p, "threshold": thr, "metrics": binary_metrics(y, p, thr)})
        out[t] = cands
    return out


def choose(cands, tol, recall_pref):
    """Max CV F1; among candidates within `tol` of the best prefer recall >= recall_pref;
    then simpler (single) models on exact ties."""
    best = max(c["metrics"]["f1"] for c in cands)
    tied = [c for c in cands if c["metrics"]["f1"] >= best - tol]
    pref = [c for c in tied if c["metrics"]["recall"] >= recall_pref] or tied
    pref.sort(key=lambda c: (-round(c["metrics"]["f1"], 6), c["kind"] != "single", -c["metrics"]["recall"]))
    return pref[0]


def select(runs, Y, splits, cfg):
    excluded = set(cfg["selection"].get("exclude_families") or [])
    runs = {n: r for n, r in runs.items() if r["family"] not in excluded}
    cands = build_candidates(runs, Y, splits, cfg)
    tol, rp = cfg["selection"]["f1_tie_tolerance"], cfg["selection"]["recall_preference"]
    chosen = {t: choose(cands[t], tol, rp) for t in D.GEN_TARGETS}
    # ANY: direct models/ensembles vs OR of the chosen generator flags
    G = np.column_stack([chosen[t]["P"] for t in D.GEN_TARGETS])
    gthr = [chosen[t]["threshold"] for t in D.GEN_TARGETS]
    spec = {"kind": "or_gens", "members": []}
    p = combine(spec, [], G, gthr)
    y = Y[:, -1]
    # every direct ANY candidate is OR-ed with the generator flags (keeps outputs consistent)
    for c in cands["Unstable_ANY"]:
        c["raw_threshold"] = c["threshold"]
        c["P"] = any_effective(c["P"], c["threshold"], p)
        c["threshold"] = 0.5
        c["metrics"] = binary_metrics(y, c["P"], 0.5)
    cands["Unstable_ANY"].append({**spec, "name": "OR(selected generator models)", "family": "derived",
                                  "P": p, "threshold": 0.5, "raw_threshold": 0.5,
                                  "metrics": binary_metrics(y, p, 0.5)})
    chosen["Unstable_ANY"] = choose(cands["Unstable_ANY"], tol, rp)
    return chosen, cands


def any_effective(direct_score, direct_thr, or_score):
    """max(rescaled direct ANY score, OR-of-generators score); flag <=> score >= 0.5."""
    s = np.clip(np.asarray(direct_score) / (2 * max(direct_thr, EPS)), 0, 1)
    return np.maximum(s, or_score)
