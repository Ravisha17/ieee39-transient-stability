"""Data loading, label construction/validation, leakage bookkeeping and splitting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import topology as T
from .features import INPUT_COLS, TSIFeaturizer

GENS = list(range(30, 40))
MODEL_GENS = T.MODEL_GENS
TARGETS = [f"Unstable_G{g}" for g in MODEL_GENS] + ["Unstable_ANY"]     # 10 modelled targets
GEN_TARGETS = TARGETS[:-1]
AUX_INPUT_COLS = ["GeneratorDispatch", "TotalLoadMW", "FaultType", "PostFaultAction",
                  "TripTime", "FaultDuration"]
LEAKAGE_PREFIXES = ("V", "Pg", "Qg", "RotorAng", "SpdDev", "MaxAngle", "TSI", "Stable")


def load_data(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.duplicated(INPUT_COLS).any():
        raise ValueError("Duplicate 4-input combinations found - expected unique scenarios")
    return df


def leakage_columns(df: pd.DataFrame) -> list[str]:
    import re
    pat = re.compile(r"^(V\d+|Pg\d+|Qg\d+|RotorAng\d+_rel|SpdDev\d+|MaxAngle_G\d+|TSI_G\d+|Stable_G\d+)$")
    return [c for c in df.columns if pat.match(c)]


def build_targets(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Unstable_Gg = 1[TSI_Gg < 0]; verify it equals 1 - Stable_Gg; G39 must be constant 0."""
    checks = {}
    Y = pd.DataFrame(index=df.index)
    for g in GENS:
        u = (df[f"TSI_G{g}"] < 0).astype(int)
        identical = bool((u == 1 - df[f"Stable_G{g}"]).all())
        checks[f"G{g}_equals_1_minus_Stable"] = identical
        if not identical:
            raise AssertionError(f"Unstable_G{g} != 1 - Stable_G{g}")
        Y[f"Unstable_G{g}"] = u
    checks["G39_unstable_count"] = int(Y["Unstable_G39"].sum())
    checks["G39_TSI_unique"] = sorted(df["TSI_G39"].unique().tolist())[:5]
    if Y["Unstable_G39"].sum() != 0:
        raise AssertionError("G39 has unstable cases - constant-0 assumption violated")
    Y["Unstable_ANY"] = Y[[f"Unstable_G{g}" for g in GENS]].max(axis=1)
    checks["unstable_rates"] = {c: round(float(Y[c].mean()), 4) for c in Y.columns}
    return Y, checks


def aux_tsi(df: pd.DataFrame) -> np.ndarray:
    """Teacher/auxiliary signal (training only): TSI of G30..G38 and the system minimum."""
    A = df[[f"TSI_G{g}" for g in MODEL_GENS]].to_numpy(float)
    return np.column_stack([A, A.min(axis=1)])


def check_aux_determinism(df: pd.DataFrame) -> dict:
    """Is each non-input metadata column a deterministic function of the 4 inputs?

    Also checks that the featurizer's rebuilt versions reproduce them exactly.
    """
    res = {}
    candidates = [["DispatchCategory"], ["LoadLevel"], ["ContingencyType"], INPUT_COLS]
    for c in AUX_INPUT_COLS:
        det = None
        for keys in candidates:
            if df.groupby(keys)[c].nunique().max() == 1:
                det = keys
                break
        res[c] = {"determined_by": det}
    F = TSIFeaturizer("topo").fit(df[INPUT_COLS]).transform(df[INPUT_COLS])
    res["GeneratorDispatch"]["rebuilt_exact"] = bool((F["DispatchNum"].values == df["GeneratorDispatch"].values).all())
    res["TotalLoadMW"]["rebuilt_max_abs_err"] = float(np.abs(F["TotalLoadMW"].values - df["TotalLoadMW"].values).max())
    res["FaultType"]["rebuilt_exact"] = bool(((df["FaultType"] == "3PH").astype(float).values == F["has_fault"].values).all())
    res["FaultDuration"]["rebuilt_exact"] = bool(np.allclose(F["FaultDuration"].values, df["FaultDuration"].values))
    res["TripTime"]["rebuilt_exact"] = bool(np.allclose(F["TripTime"].values, df["TripTime"].values))
    pfa = df["ContingencyType"].map({"LOAD_BUS_TRIP": "BUS_TRIP", "DOUBLE_LOAD_BUS_TRIP": "BUS_TRIP",
                                     "LINE_TRIP": "LINE_TRIP", "GEN_TRIP": "MACHINE_TRIP",
                                     "DOUBLE_GEN_TRIP": "MACHINE_TRIP"})
    res["PostFaultAction"]["rebuilt_exact"] = bool((pfa == df["PostFaultAction"]).all())
    res["catalogue_matches_csv"] = sorted(df["ContingencyLocation"].unique()) == T.VALID_LOCATIONS
    res["ctype_matches_catalogue"] = bool((df["ContingencyLocation"].map(T.LOCATION_TO_TYPE) == df["ContingencyType"]).all())
    return res


def split_train_test(df, Y, test_size=0.2, seed=42):
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=Y["Unstable_ANY"].values)
    return np.sort(tr), np.sort(te)


def cv_splits(y_any, n_splits=5, seed=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y_any)), y_any))
