"""Experiment context, Optuna tuning with 5-fold StratifiedKFold, OOF storage and logging."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
import yaml

from . import data as D
from .evaluation import best_threshold, evaluate_matrix, f1_at_best
from .features import INPUT_COLS, TSIFeaturizer
from .models import DEFAULTS, MULTI, NATIVE_OK, REGRESSION, make_core, search_space

optuna.logging.set_verbosity(optuna.logging.WARNING)
ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None) -> dict:
    path = Path(path or ROOT / "config.yaml")
    cfg = yaml.safe_load(path.read_text())
    cfg["_config_dir"] = str(path.resolve().parent)
    return cfg


def resolve(cfg, p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else Path(cfg["_config_dir"]) / p


@dataclass
class Context:
    cfg: dict
    df: pd.DataFrame
    Y_all: pd.DataFrame
    tr_idx: np.ndarray
    te_idx: np.ndarray
    splits: list
    _fcache: dict = field(default_factory=dict)

    @property
    def X_train(self):
        return self.df.iloc[self.tr_idx][INPUT_COLS].reset_index(drop=True)

    @property
    def X_test(self):
        return self.df.iloc[self.te_idx][INPUT_COLS].reset_index(drop=True)

    @property
    def Y_train(self):
        return self.Y_all.iloc[self.tr_idx][D.TARGETS].to_numpy()

    @property
    def Y_test(self):
        return self.Y_all.iloc[self.te_idx][D.TARGETS].to_numpy()

    @property
    def A_train(self):
        return D.aux_tsi(self.df.iloc[self.tr_idx])

    @property
    def train_frame(self):
        return self.df.iloc[self.tr_idx].reset_index(drop=True)

    def features(self, feature_set):
        if feature_set not in self._fcache:
            fz = TSIFeaturizer(feature_set).fit(self.X_train)
            F = fz.transform(self.X_train)
            self._fcache[feature_set] = (F, fz.cat_cols, [c for c in F.columns if c not in fz.cat_cols])
        return self._fcache[feature_set]

    @property
    def results_dir(self):
        return resolve(self.cfg, self.cfg["paths"]["results"])


def build_context(cfg) -> Context:
    df = D.load_data(resolve(cfg, cfg["data_path"]))
    Y, _ = D.build_targets(df)
    tr, te = D.split_train_test(df, Y, cfg["split"]["test_size"], cfg["seed"])
    y_any_tr = Y["Unstable_ANY"].values[tr]
    splits = D.cv_splits(y_any_tr, cfg["cv"]["n_splits"], cfg["seed"])
    return Context(cfg, df, Y, tr, te, splits)


def run_name(exp) -> str:
    n = f"{exp['family']}-{exp.get('encoding', 'onehot')}-{exp.get('feature_set', 'full')}"
    if exp.get("smote"):
        n += "-smote"
    return n


def validate_exp(exp):
    fam, enc = exp["family"], exp.get("encoding", "onehot")
    if enc == "native" and fam not in NATIVE_OK:
        raise ValueError(f"{fam} does not support native categorical handling")
    if fam in MULTI and enc == "target":
        raise ValueError("target encoding needs a single binary target; not valid for multi-label models")
    if exp.get("smote") and (enc == "native" or fam in MULTI | REGRESSION):
        raise ValueError("SMOTE is only supported for per-target classifiers with numeric encodings")


def oof_scores(ctx, exp, params, trial=None, n_jobs=4, targets=None):
    """5-fold out-of-fold score matrix (n_train x 10). Reports running mean F1 for pruning.

    n_jobs = total thread budget: that many single-threaded fits run concurrently
    (threading backend; the libraries release the GIL). Results are deterministic.
    OpenMP/BLAS pools are capped at 1 thread to avoid oversubscription."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _oof_scores(ctx, exp, params, trial, n_jobs, targets)


def _oof_scores(ctx, exp, params, trial=None, n_jobs=4, targets=None):
    from joblib import Parallel, delayed
    fam, enc, fs = exp["family"], exp.get("encoding", "onehot"), exp.get("feature_set", "full")
    F, cat, num = ctx.features(fs)
    Y, A = ctx.Y_train, ctx.A_train
    seed = ctx.cfg["seed"]
    P = np.zeros(Y.shape, float)
    par = max(1, int(n_jobs))
    if fam in MULTI:
        def fit_fold(tr, va):
            core = make_core(fam, params, enc, cat, num, seed=seed, n_jobs=1)
            core.fit(F.iloc[tr], Y[tr], A[tr])
            return va, core.predict_proba(F.iloc[va])
        for va, p in Parallel(n_jobs=min(par, len(ctx.splits)), backend="threading")(
                delayed(fit_fold)(tr, va) for tr, va in ctx.splits):
            P[va] = p
        return P
    core = make_core(fam, params, enc, cat, num, exp.get("smote", False), seed, n_jobs=1)

    def fit_pred(j, tr, va):
        m = core.fit_one(F.iloc[tr], Y[tr, j], A[tr, j])
        return j, va, core.score_one(m, F.iloc[va])

    chunks = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]   # report running mean F1 after each chunk
    if targets is not None:
        chunks = [[j for j in ch if j in targets] for ch in chunks]
        chunks = [ch for ch in chunks if ch]
    f1s = []
    with Parallel(n_jobs=par, backend="threading") as pool:
        for step, ch in enumerate(chunks):
            for j, va, p in pool(delayed(fit_pred)(j, tr, va) for j in ch for tr, va in ctx.splits):
                P[va, j] = p
            f1s += [f1_at_best(Y[:, j], P[:, j]) for j in ch if j < len(D.GEN_TARGETS)]
            if trial is not None and step < 3:
                trial.report(float(np.mean(f1s)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
    return P


def objective_value(Y, P):
    return float(np.mean([f1_at_best(Y[:, j], P[:, j]) for j in range(len(D.GEN_TARGETS))]))


def run_experiment(ctx: Context, exp: dict, n_jobs=4, verbose=True) -> dict:
    validate_exp(exp)
    name = exp.get("name") or run_name(exp)
    fam = exp["family"]
    n_trials = int(exp.get("trials", 0))
    timeout = exp.get("timeout_min")
    Y = ctx.Y_train
    t0 = time.time()
    best = {"value": -1, "P": None, "params": dict(DEFAULTS[fam])}

    gen_only = list(range(len(D.GEN_TARGETS))) if n_trials > 0 else None   # ANY fitted once at the end

    def evaluate(params, trial=None):
        P = oof_scores(ctx, exp, params, trial, n_jobs, targets=gen_only)
        v = objective_value(Y, P)
        if v > best["value"]:
            best.update(value=v, P=P, params=dict(params))
        return v

    trials_df = None
    if n_trials > 0:
        sampler = optuna.samplers.TPESampler(seed=ctx.cfg["seed"], n_startup_trials=min(10, n_trials))
        pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=0)
        study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner,
                                    study_name=name)
        study.enqueue_trial({k: v for k, v in DEFAULTS[fam].items()}, skip_if_exists=True)
        for wp in exp.get("warm_start", []) or []:
            study.enqueue_trial(wp, skip_if_exists=True)

        def obj(trial):
            params = search_space(fam, trial, exp.get("encoding", "onehot"))
            return evaluate(params, trial)

        study.optimize(obj, n_trials=n_trials, timeout=None if not timeout else timeout * 60,
                       # MemoryError/OSError(WinError 1450): a trial that exhausts memory on this
                       # low-RAM machine is recorded as failed instead of killing the whole run
                       catch=(ValueError, np.linalg.LinAlgError, MemoryError, OSError))
        trials_df = study.trials_dataframe()
        n_done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
        n_pruned = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])
    else:
        evaluate(dict(DEFAULTS[fam]))
        n_done, n_pruned = 1, 0
    P = best["P"]
    if gen_only is not None and fam not in MULTI:
        P[:, -1] = oof_scores(ctx, exp, best["params"], None, n_jobs, targets=[len(D.TARGETS) - 1])[:, -1]
    thr = [best_threshold(Y[:, j], P[:, j]) for j in range(Y.shape[1])]
    metrics = evaluate_matrix(Y, P, thr, D.TARGETS)
    elapsed = time.time() - t0
    result = {"name": name, "family": fam, "encoding": exp.get("encoding", "onehot"),
              "feature_set": exp.get("feature_set", "full"), "smote": bool(exp.get("smote", False)),
              "stage": exp.get("stage", "screen"), "params": best["params"], "cv_macro_f1": best["value"],
              "trials_complete": n_done, "trials_pruned": n_pruned, "seconds": round(elapsed, 1),
              "thresholds": thr, "metrics": metrics}
    save_run(ctx, result, P, trials_df)
    if verbose:
        print(f"[{name}] stage={result['stage']} cv_macro_f1={best['value']:.4f} "
              f"recall={metrics['macro_gen']['recall']:.4f} trials={n_done}(+{n_pruned} pruned) "
              f"time={elapsed/60:.1f} min", flush=True)
    return result


# ----------------------------------------------------------------------------- persistence
def save_run(ctx, result, P, trials_df=None):
    rd = ctx.results_dir
    for sub in ("runs", "oof", "trials"):
        (rd / sub).mkdir(parents=True, exist_ok=True)
    name = result["name"]
    (rd / "runs" / f"{name}.json").write_text(json.dumps(result, indent=1, default=_json_default))
    joblib.dump({"P": P, "tr_idx": ctx.tr_idx}, rd / "oof" / f"{name}.joblib")
    if trials_df is not None:
        trials_df.to_csv(rd / "trials" / f"{name}.csv", index=False)
    rebuild_experiments_csv(rd)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_runs(results_dir) -> dict:
    out = {}
    for f in sorted((Path(results_dir) / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        oof = Path(results_dir) / "oof" / f"{r['name']}.joblib"
        if oof.exists():
            r["P"] = joblib.load(oof)["P"]
            out[r["name"]] = r
    return out


def rebuild_experiments_csv(results_dir):
    rows = []
    for f in sorted((Path(results_dir) / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        m = r["metrics"]
        row = {"model": r["name"], "family": r["family"], "encoding": r["encoding"],
               "feature_set": r["feature_set"], "smote": r["smote"], "stage": r["stage"],
               "cv_macro_f1": round(r["cv_macro_f1"], 5)}
        for k in ("recall", "precision", "roc_auc", "pr_auc", "mcc", "bal_acc"):
            row[f"cv_macro_{k}"] = round(m["macro_gen"][k], 5)
        for t in D.TARGETS:
            row[f"f1_{t.replace('Unstable_', '')}"] = round(m[t]["f1"], 4)
        row.update(trials=r["trials_complete"], pruned=r["trials_pruned"], seconds=r["seconds"],
                   params=json.dumps(r["params"], default=_json_default))
        rows.append(row)
    if rows:
        df = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
        tmp = Path(results_dir) / f"experiments.{os.getpid()}.tmp"
        df.to_csv(tmp, index=False)
        for _ in range(20):
            try:
                os.replace(tmp, Path(results_dir) / "experiments.csv")
                break
            except PermissionError:
                time.sleep(0.5)
