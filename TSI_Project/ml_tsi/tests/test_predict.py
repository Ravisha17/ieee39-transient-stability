"""pytest checks for the deployed model and predict.py (run from ml_tsi/: python -m pytest tests -q)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predict import load_model, predict, predict_one  # noqa: E402
from tsi_ml.features import INPUT_COLS, InputValidationError  # noqa: E402

DATA = ROOT.parent / "IEEE (1).csv"
GENS = list(range(30, 40))

# ScenarioIDs from the CSV whose full label vector (G30..G39 + any) is checked exactly.
# Chosen to cover every contingency type, stable and unstable outcomes.
KNOWN_IDS = []  # filled in after the final model is trained (see bottom of report / run log)


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(DATA)


@pytest.fixture(scope="module")
def model():
    return load_model()


def labels(rows):
    return pd.DataFrame({f"Unstable_G{g}": (rows[f"TSI_G{g}"] < 0).astype(int).to_numpy() for g in GENS})


def test_model_uses_only_four_inputs(model):
    assert model.used_input_columns() == INPUT_COLS
    leak_prefixes = ("TSI", "Stable", "MaxAngle", "SpdDev", "RotorAng", "Pg", "Qg")
    for comp in model.components.values():
        names = comp.featurizer_.feature_names_out_
        assert not [n for n in names if n.startswith(leak_prefixes) or (n.startswith("V") and n[1:].isdigit())]


@pytest.mark.parametrize("sid", KNOWN_IDS)
def test_known_rows_predicted_correctly(df, sid):
    row = df[df["ScenarioID"] == sid]
    pred = predict(row)
    truth = labels(row)
    for g in GENS:
        assert pred[f"Unstable_G{g}"].iloc[0] == truth[f"Unstable_G{g}"].iloc[0], f"ScenarioID {sid} G{g}"
    assert pred["any_unstable"].iloc[0] == int(truth.to_numpy().max())


def test_whole_dataset_accuracy(df):
    """Sanity bound on all 7,605 rows (80 % of them were training rows)."""
    pred = predict(df)
    truth = labels(df)
    f1s = []
    for g in range(30, 39):
        y, p = truth[f"Unstable_G{g}"].to_numpy(), pred[f"Unstable_G{g}"].to_numpy()
        tp = int(((y == 1) & (p == 1)).sum())
        f1s.append(2 * tp / max(1, int(y.sum() + p.sum())))
    assert np.mean(f1s) > 0.9


def test_extra_columns_ignored(df):
    rows = df.sample(20, random_state=1)
    a = predict(rows)
    shuffled = rows.copy()
    for c in [c for c in rows.columns if c.startswith(("TSI", "Stable", "MaxAngle", "V"))]:
        shuffled[c] = np.random.RandomState(0).permutation(shuffled[c].to_numpy())
    pd.testing.assert_frame_equal(a, predict(shuffled))


def test_output_contract():
    r = predict_one(110, "D3", "LINE_TRIP", "LINE_3_4_1")
    for g in GENS:
        assert r[f"Unstable_G{g}"] in (0, 1)
        assert 0.0 <= r[f"P_Unstable_G{g}"] <= 1.0
    assert r["Unstable_G39"] == 0 and r["P_Unstable_G39"] == 0.0
    assert r["any_unstable"] >= max(r[f"Unstable_G{g}"] for g in GENS)   # consistent with the flags


def test_case_and_whitespace_normalised():
    a = predict_one(100, "d2", " line_trip ", "line_16_17_1")
    b = predict_one(100, "D2", "LINE_TRIP", "LINE_16_17_1")
    assert a == b


@pytest.mark.parametrize("kwargs, msg", [
    (dict(load=100, dispatch="D9", ctype="LINE_TRIP", loc="LINE_3_4_1"), "Unknown DispatchCategory"),
    (dict(load=100, dispatch="D1", ctype="FAULT", loc="LINE_3_4_1"), "Unknown ContingencyType"),
    (dict(load=100, dispatch="D1", ctype="LINE_TRIP", loc="LINE_3_99_1"), "Unknown ContingencyLocation"),
    (dict(load=100, dispatch="D1", ctype="GEN_TRIP", loc="LINE_3_4_1"), "inconsistent"),
    (dict(load=150, dispatch="D1", ctype="LINE_TRIP", loc="LINE_3_4_1"), "LoadLevel must be within"),
    (dict(load="high", dispatch="D1", ctype="LINE_TRIP", loc="LINE_3_4_1"), "LoadLevel must be numeric"),
])
def test_bad_inputs_raise(kwargs, msg):
    with pytest.raises(InputValidationError, match=msg):
        predict_one(kwargs["load"], kwargs["dispatch"], kwargs["ctype"], kwargs["loc"])


def test_unknown_category_lists_valid_values():
    with pytest.raises(InputValidationError) as e:
        predict_one(100, "D7", "LINE_TRIP", "LINE_3_4_1")
    assert "D1, D2, D3, D4, D5" in str(e.value)


def test_missing_column_raises():
    with pytest.raises(InputValidationError, match="Missing required column"):
        predict(pd.DataFrame([{"LoadLevel": 100, "DispatchCategory": "D1", "ContingencyType": "LINE_TRIP"}]))


def test_cli_single_and_bad_input():
    ok = subprocess.run([sys.executable, str(ROOT / "predict.py"), "--load", "110", "--dispatch", "D3",
                         "--ctype", "LINE_TRIP", "--loc", "LINE_3_4_1"], capture_output=True, text=True)
    assert ok.returncode == 0 and "any_unstable" in ok.stdout
    bad = subprocess.run([sys.executable, str(ROOT / "predict.py"), "--load", "110", "--dispatch", "D3",
                          "--ctype", "LINE_TRIP", "--loc", "BUS_99"], capture_output=True, text=True)
    assert bad.returncode == 2 and "Unknown ContingencyLocation" in bad.stderr


def test_cli_csv(tmp_path, df):
    inp = tmp_path / "cases.csv"
    df[INPUT_COLS].head(7).to_csv(inp, index=False)
    out = tmp_path / "preds.csv"
    r = subprocess.run([sys.executable, str(ROOT / "predict.py"), "--csv", str(inp), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    res = pd.read_csv(out)
    assert len(res) == 7 and {"Unstable_G30", "P_Unstable_G38", "any_unstable"} <= set(res.columns)
