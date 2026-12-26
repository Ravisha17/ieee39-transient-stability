"""The deployable object: raw 4-column DataFrame -> per-generator flags/probabilities + any_unstable."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D
from .features import INPUT_COLS, validate_inputs
from .selection import any_effective, combine


class TSIStabilityModel:
    """Predicts Unstable_G30..G39 and any_unstable from LoadLevel, DispatchCategory,
    ContingencyType and ContingencyLocation ONLY.

    * components : fitted `Component` objects (featurizer + model) shared between targets
    * specs      : per target -> {"kind": single|vote|stack|or_gens, "members": [...], ...}
    * thresholds : per target decision threshold tuned on 5-fold CV out-of-fold scores
    * G39 is the reference machine (TSI identically 100 in all simulations) -> constant 0.
    """

    input_columns = INPUT_COLS
    leakage_free = True

    def __init__(self, components: dict, specs: dict, thresholds: dict, meta: dict | None = None):
        self.components = components
        self.specs = specs
        self.thresholds = thresholds
        self.meta = meta or {}

    def used_input_columns(self):
        return list(INPUT_COLS)

    def predict_scores(self, X: pd.DataFrame) -> pd.DataFrame:
        X = validate_inputs(X).reset_index(drop=True)
        cache = {n: c.predict_proba(X) for n, c in self.components.items()}
        cols = {}
        for j, t in enumerate(D.GEN_TARGETS):
            s = self.specs[t]
            cols[t] = combine(s, [cache[m][:, j] for m in s["members"]])
        G = np.column_stack([cols[t] for t in D.GEN_TARGETS])
        gthr = [self.thresholds[t] for t in D.GEN_TARGETS]
        or_score = combine({"kind": "or_gens"}, [], G, gthr)
        s = self.specs["Unstable_ANY"]
        if s["kind"] == "or_gens":
            cols["Unstable_ANY"] = or_score
        else:
            direct = combine(s, [cache[m][:, -1] for m in s["members"]])
            cols["Unstable_ANY"] = any_effective(direct, s["raw_threshold"], or_score)
        return pd.DataFrame(cols)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        S = self.predict_scores(X)
        out = pd.DataFrame(index=range(len(S)))
        for g in range(30, 40):
            t = f"Unstable_G{g}"
            if g == 39:
                out[t] = 0
                out[f"P_{t}"] = 0.0
            else:
                out[t] = (S[t].to_numpy() >= self.thresholds[t]).astype(int)
                out[f"P_{t}"] = S[t].to_numpy().round(6)
        flags = out[[f"Unstable_G{g}" for g in range(30, 40)]].to_numpy()
        any_flag = (S["Unstable_ANY"].to_numpy() >= self.thresholds["Unstable_ANY"]).astype(int)
        out["any_unstable"] = np.maximum(any_flag, flags.max(axis=1))   # always consistent
        out["P_any_unstable"] = S["Unstable_ANY"].to_numpy().round(6)
        out["n_unstable_generators"] = flags.sum(axis=1)
        return out

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        p = self.predict(X)
        return p[[c for c in p.columns if c.startswith("P_")]]

    def __repr__(self):
        lines = [f"TSIStabilityModel(inputs={INPUT_COLS})"]
        for t, s in self.specs.items():
            lines.append(f"  {t}: {s['kind']}[{', '.join(s['members'])}] thr={self.thresholds[t]:.3f}")
        lines.append("  Unstable_G39: constant 0 (reference machine)")
        return "\n".join(lines)
