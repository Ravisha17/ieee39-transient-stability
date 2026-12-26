"""Predict generator transient stability from the 4 scenario inputs.

CLI:
    python predict.py --load 110 --dispatch D3 --ctype LINE_TRIP --loc LINE_3_4_1
    python predict.py --csv new_cases.csv --out preds.csv
    python predict.py --list-locations

Module:
    from predict import predict, predict_one
    predict_one(110, "D3", "LINE_TRIP", "LINE_3_4_1")
    predict(pd.DataFrame(...))          # needs columns LoadLevel, DispatchCategory, ContingencyType, ContingencyLocation
"""
from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from tsi_ml.features import CAT_VALUES, INPUT_COLS, InputValidationError, validate_inputs  # noqa: E402

DEFAULT_MODEL = HERE / "models" / "final_model.joblib"


@lru_cache(maxsize=4)
def load_model(path: str | Path = DEFAULT_MODEL):
    import joblib
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}. Run `python run_pipeline.py` first.")
    return joblib.load(path)


def predict(X: pd.DataFrame, model_path: str | Path = DEFAULT_MODEL) -> pd.DataFrame:
    """Validate inputs and return flags/probabilities for G30-G39 plus any_unstable."""
    X = validate_inputs(X)                       # raises InputValidationError with valid values listed
    return load_model(str(model_path)).predict(X)


def predict_one(load, dispatch, ctype, loc, model_path: str | Path = DEFAULT_MODEL) -> dict:
    X = pd.DataFrame([{"LoadLevel": load, "DispatchCategory": dispatch, "ContingencyType": ctype,
                       "ContingencyLocation": loc}])
    return predict(X, model_path).iloc[0].to_dict()


def _print_single(inp, res):
    print("Scenario:", ", ".join(f"{k}={v}" for k, v in inp.items()))
    print(f"{'gen':<6}{'unstable':>9}{'probability':>13}")
    for g in range(30, 40):
        note = "  (reference machine, always 0)" if g == 39 else ""
        print(f"G{g:<5}{int(res[f'Unstable_G{g}']):>9}{res[f'P_Unstable_G{g}']:>13.4f}{note}")
    print(f"any_unstable = {int(res['any_unstable'])}  (P={res['P_any_unstable']:.4f}, "
          f"{int(res['n_unstable_generators'])} generator(s) flagged)")


def main(argv=None):
    ap = argparse.ArgumentParser(description="IEEE-39 transient-stability predictor")
    ap.add_argument("--load", type=float, help="LoadLevel in %% (80-120)")
    ap.add_argument("--dispatch", help=f"one of {CAT_VALUES['DispatchCategory']}")
    ap.add_argument("--ctype", help=f"one of {CAT_VALUES['ContingencyType']}")
    ap.add_argument("--loc", help="ContingencyLocation, e.g. BUS_3, BUS_3_4, LINE_3_4_1, GEN_32, GEN_30_31")
    ap.add_argument("--csv", help="CSV with columns " + ", ".join(INPUT_COLS))
    ap.add_argument("--out", help="output CSV (for --csv); default prints to stdout")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--list-locations", action="store_true")
    a = ap.parse_args(argv)
    if a.list_locations:
        print("\n".join(CAT_VALUES["ContingencyLocation"]))
        return 0
    try:
        if a.csv:
            X = pd.read_csv(a.csv)
            res = predict(X, a.model)
            out = pd.concat([validate_inputs(X).reset_index(drop=True), res], axis=1)
            if a.out:
                out.to_csv(a.out, index=False)
                print(f"Wrote {len(out)} predictions to {a.out} "
                      f"({int(out['any_unstable'].sum())} scenario(s) with an unstable generator)")
            else:
                print(out.to_string(index=False))
        else:
            missing = [n for n in ("load", "dispatch", "ctype", "loc") if getattr(a, n) is None]
            if missing:
                ap.error("either --csv or all of --load --dispatch --ctype --loc are required "
                         f"(missing: {', '.join('--' + m for m in missing)})")
            inp = {"LoadLevel": a.load, "DispatchCategory": a.dispatch, "ContingencyType": a.ctype,
                   "ContingencyLocation": a.loc}
            _print_single(inp, predict_one(a.load, a.dispatch, a.ctype, a.loc, a.model))
    except InputValidationError as e:
        print(f"Input error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
