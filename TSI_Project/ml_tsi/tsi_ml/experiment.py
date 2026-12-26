"""CLI: train/tune ONE model-family variant and log its CV results.

    python -m tsi_ml.experiment --family lgbm --encoding native --feature-set full --trials 100

Writes results/runs/<name>.json, results/oof/<name>.joblib, results/trials/<name>.csv and
refreshes results/experiments.csv.  Uses only the training split (test set untouched).
"""
from __future__ import annotations

import argparse
import json

from .tuning import build_context, load_config, run_experiment


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--family", required=True)
    ap.add_argument("--encoding", default="onehot", choices=["onehot", "ordinal", "target", "native"])
    ap.add_argument("--feature-set", default="full", choices=["raw", "topo", "full"])
    ap.add_argument("--smote", action="store_true")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--timeout-min", type=float, default=None)
    ap.add_argument("--stage", default="screen")
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--warm-start", default=None, help="JSON dict of params to enqueue first")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    ctx = build_context(cfg)
    exp = {"family": a.family, "encoding": a.encoding, "feature_set": a.feature_set,
           "smote": a.smote, "trials": a.trials, "timeout_min": a.timeout_min, "stage": a.stage,
           "warm_start": [json.loads(a.warm_start)] if a.warm_start else []}
    r = run_experiment(ctx, exp, n_jobs=a.n_jobs or cfg["n_jobs"])
    summary = {"name": r["name"], "cv_macro_f1": round(r["cv_macro_f1"], 4),
               "cv_macro_recall": round(r["metrics"]["macro_gen"]["recall"], 4),
               "cv_macro_pr_auc": round(r["metrics"]["macro_gen"]["pr_auc"], 4),
               "f1_per_target": {k: round(v["f1"], 4) for k, v in r["metrics"].items() if k != "macro_gen"},
               "trials": r["trials_complete"], "pruned": r["trials_pruned"], "minutes": round(r["seconds"] / 60, 1),
               "best_params": r["params"]}
    print("RESULT_JSON " + json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
