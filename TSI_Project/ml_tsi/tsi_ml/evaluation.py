"""Metrics and decision-threshold tuning."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)


def best_threshold(y, p, min_recall: float | None = None) -> float:
    """Threshold maximising F1 of the unstable class (ties -> higher recall).

    If min_recall is given, the best-F1 threshold among those reaching that recall is used
    (falls back to plain best-F1 when no threshold reaches it).
    """
    y = np.asarray(y)
    p = np.asarray(p, float)
    if y.sum() == 0:
        return 0.5
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    ok = np.ones_like(f1, bool) if min_recall is None else rec >= min_recall
    if not ok.any():
        ok[:] = True
    f1m = np.where(ok, np.round(f1, 6), -1)
    i = np.lexsort((rec, f1m))[-1]
    return float(thr[i])


def f1_at_best(y, p) -> float:
    t = best_threshold(y, p)
    return float(f1_score(y, (np.asarray(p) >= t).astype(int), zero_division=0))


def binary_metrics(y, p, thr) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if both else np.nan,
        "pr_auc": float(average_precision_score(y, p)) if both else np.nan,
        "mcc": float(matthews_corrcoef(y, yhat)) if both else 0.0,
        "bal_acc": float(balanced_accuracy_score(y, yhat)) if both else np.nan,
        "threshold": float(thr), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def evaluate_matrix(Y, P, thresholds, names) -> dict:
    """Per-target metrics + macro average over the generator targets (names starting Unstable_G)."""
    res = {n: binary_metrics(Y[:, j], P[:, j], thresholds[j]) for j, n in enumerate(names)}
    gens = [n for n in names if n.startswith("Unstable_G")]
    keys = ["f1", "recall", "precision", "roc_auc", "pr_auc", "mcc", "bal_acc"]
    res["macro_gen"] = {k: float(np.nanmean([res[n][k] for n in gens])) for k in keys}
    return res
