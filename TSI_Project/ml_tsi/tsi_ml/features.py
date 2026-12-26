"""Input validation + feature engineering from the 4 allowed raw inputs only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import topology as T

INPUT_COLS = ["LoadLevel", "DispatchCategory", "ContingencyType", "ContingencyLocation"]
CAT_VALUES = {
    "DispatchCategory": T.VALID_DISPATCH,
    "ContingencyType": T.VALID_CTYPES,
    "ContingencyLocation": T.VALID_LOCATIONS,
    "LocKind": ["BUS", "LINE", "GEN"],
}
FEATURE_SETS = ("raw", "topo", "full")


class InputValidationError(ValueError):
    """Raised when prediction inputs are missing, malformed or out of the valid domain."""


def _fmt(vals, limit=None):
    vals = list(vals)
    if limit and len(vals) > limit:
        return ", ".join(vals[:limit]) + f", ... ({len(vals)} values in total)"
    return ", ".join(vals)


def validate_inputs(X: pd.DataFrame, allow_extrapolation: bool = False) -> pd.DataFrame:
    """Check columns, types and categories; return a clean copy with only the 4 inputs."""
    if not isinstance(X, pd.DataFrame):
        raise InputValidationError("Input must be a pandas DataFrame with columns " + _fmt(INPUT_COLS))
    missing = [c for c in INPUT_COLS if c not in X.columns]
    if missing:
        raise InputValidationError(f"Missing required column(s): {_fmt(missing)}. Required: {_fmt(INPUT_COLS)}")
    X = X[INPUT_COLS].copy()
    load = pd.to_numeric(X["LoadLevel"], errors="coerce")
    bad = X["LoadLevel"][load.isna()]
    if len(bad):
        raise InputValidationError(f"LoadLevel must be numeric; got {list(bad.astype(str).unique())[:5]}")
    lo, hi = T.LOAD_RANGE
    if not allow_extrapolation and ((load < lo) | (load > hi)).any():
        out = sorted(load[(load < lo) | (load > hi)].unique().tolist())
        raise InputValidationError(
            f"LoadLevel must be within [{lo:g}, {hi:g}] % (training range); got {out[:5]}")
    X["LoadLevel"] = load.astype(float)
    for col in ["DispatchCategory", "ContingencyType", "ContingencyLocation"]:
        X[col] = X[col].astype(str).str.strip().str.upper()
        valid = CAT_VALUES[col]
        unknown = sorted(set(X[col]) - set(valid))
        if unknown:
            raise InputValidationError(
                f"Unknown {col} value(s): {_fmt(unknown, 10)}. Valid values are: "
                f"{_fmt(valid, None if col != 'ContingencyLocation' else 400)}")
    expected = X["ContingencyLocation"].map(T.LOCATION_TO_TYPE)
    mismatch = X[expected != X["ContingencyType"]]
    if len(mismatch):
        r = mismatch.iloc[0]
        raise InputValidationError(
            f"ContingencyType '{r.ContingencyType}' is inconsistent with ContingencyLocation "
            f"'{r.ContingencyLocation}' (expected '{T.LOCATION_TO_TYPE[r.ContingencyLocation]}'). "
            f"{mismatch.shape[0]} inconsistent row(s).")
    return X


class TSIFeaturizer(BaseEstimator, TransformerMixin):
    """Raw 4 inputs -> engineered feature frame (numeric columns + string categorical columns).

    feature_set:
      raw  : LoadLevel + the 3 categorical inputs (no engineering)           - baseline
      topo : topology/electrical-distance/islanding + interactions, NO location id
             (designed to generalise to unseen contingency locations)
      full : topo + the ContingencyLocation id as a categorical
    """

    def __init__(self, feature_set: str = "full", validate: bool = True):
        self.feature_set = feature_set
        self.validate = validate

    def fit(self, X, y=None):
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"feature_set must be one of {FEATURE_SETS}")
        self.feature_names_out_ = list(self.transform(X.iloc[:1]).columns)
        return self

    @property
    def cat_cols(self):
        if self.feature_set == "raw":
            return ["DispatchCategory", "ContingencyType", "ContingencyLocation"]
        cols = ["DispatchCategory", "ContingencyType", "LocKind"]
        return cols + (["ContingencyLocation"] if self.feature_set == "full" else [])

    def transform(self, X):
        X = validate_inputs(X) if self.validate else X[INPUT_COLS].copy()
        X = X.reset_index(drop=True)
        L = X["LoadLevel"].astype(float).to_numpy()
        lf = L / 100.0
        out = {"LoadLevel": L}
        if self.feature_set == "raw":
            df = pd.DataFrame(out)
            for c in self.cat_cols:
                df[c] = X[c].astype(str).to_numpy()
            return df
        # ---- rebuilt deterministic auxiliary columns (functions of the 4 inputs) ----
        ct = X["ContingencyType"].to_numpy()
        is_line = (ct == "LINE_TRIP").astype(float)
        out["DispatchNum"] = X["DispatchCategory"].str[1].astype(int).to_numpy()   # == GeneratorDispatch
        out["TotalLoadMW"] = T.BASE_TOTAL_LOAD_MW * lf                             # == TotalLoadMW
        out["has_fault"] = is_line                       # FaultType 3PH only for LINE_TRIP
        out["FaultDuration"] = 0.3 * is_line             # 0.3 s for line trips else 0
        out["TripTime"] = 1.0 + 0.3 * is_line            # 1.3 s for line trips else 1.0
        # ---- topology features (cached per location) ----
        locf = pd.DataFrame([T.location_features(l) for l in X["ContingencyLocation"]])
        for c in locf.columns:
            out[c] = locf[c].to_numpy(dtype=float)
        # load-scaled magnitudes
        out["lost_load_mw"] = out["lost_load_base_mw"] * lf
        out["lost_gen_mw"] = out["lost_gen_base_mw"] * lf
        out["lost_load_frac"] = out["lost_load_base_mw"] / T.BASE_TOTAL_LOAD_MW
        out["islanded_load_mw"] = out["islanded_load_base_mw"] * lf
        for g in T.MODEL_GENS:
            out[f"island_balance_scaled_G{g}"] = out[f"island_balance_G{g}"] * lf
            out[f"load_x_xref_post_G{g}"] = lf * out[f"xref_post_G{g}"]
        # ---- interactions (one-hot x LoadLevel) ----
        for d in T.VALID_DISPATCH:
            out[f"L_x_{d}"] = L * (X["DispatchCategory"].to_numpy() == d)
        for c in T.VALID_CTYPES:
            out[f"L_x_{c}"] = L * (ct == c)
        df = pd.DataFrame(out)
        df["DispatchCategory"] = X["DispatchCategory"].to_numpy()
        df["ContingencyType"] = ct
        df["LocKind"] = X["ContingencyLocation"].str.split("_").str[0].to_numpy()
        if self.feature_set == "full":
            df["ContingencyLocation"] = X["ContingencyLocation"].to_numpy()
        return df

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)
