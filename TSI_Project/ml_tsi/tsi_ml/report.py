"""Plots, SHAP importance and the markdown report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import precision_recall_curve, roc_curve

from . import data as D

# ---- reference palette (light mode, static PNG) ----
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False, "lines.linewidth": 2,
})

SHORT = {t: t.replace("Unstable_", "") for t in D.TARGETS}


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- EDA
def eda_plots(df, Y, plots: Path):
    out = []
    gens = [f"Unstable_G{g}" for g in range(30, 40)]
    rates = Y[gens].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bars = ax.bar([g.replace("Unstable_", "") for g in gens], rates.values, color=SERIES[0], width=0.6)
    for b, v in zip(bars, rates.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.0f}%", ha="center", color=INK2, fontsize=8)
    ax.set_ylabel("unstable scenarios (%)")
    ax.set_title("Instability rate per generator (G39 = reference machine, never unstable)")
    ax.grid(axis="x", visible=False)
    out.append(_save(fig, plots / "eda_unstable_rate.png"))

    tab = pd.concat([Y[gens[:-1] + ["Unstable_ANY"]], df["ContingencyType"]], axis=1) \
        .groupby("ContingencyType").mean() * 100
    fig, ax = plt.subplots(figsize=(8, 3.2))
    im = ax.imshow(tab.values, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(tab.shape[1]), [c.replace("Unstable_", "") for c in tab.columns])
    ax.set_yticks(range(tab.shape[0]), tab.index)
    ax.grid(False)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="#ffffff" if v > 55 else INK)
    fig.colorbar(im, ax=ax, label="% unstable", shrink=0.9)
    ax.set_title("Instability rate (%) by contingency type")
    out.append(_save(fig, plots / "eda_rate_by_contingency_type.png"))

    tab = pd.concat([Y["Unstable_ANY"], df[["LoadLevel", "ContingencyType"]]], axis=1) \
        .groupby(["LoadLevel", "ContingencyType"])["Unstable_ANY"].mean().unstack() * 100
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for k, c in enumerate(tab.columns):
        ax.plot(tab.index, tab[c].values, color=SERIES[k], marker="o", markersize=4, label=c)
    ax.set_xlabel("LoadLevel (%)")
    ax.set_ylabel("any generator unstable (%)")
    ax.set_title("System-level instability vs load level")
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1, 0.5))
    out.append(_save(fig, plots / "eda_any_vs_load.png"))
    return out


# ----------------------------------------------------------------------------- results plots
def leaderboard_plot(lb: pd.DataFrame, plots: Path):
    lb = lb.sort_values("cv_macro_f1")
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(lb) + 1.2))
    y = np.arange(len(lb))
    ax.barh(y, lb["cv_macro_f1"], height=0.55, color=SERIES[0], label="5-fold CV")
    ax.scatter(lb["test_macro_f1"], y, color=SERIES[1], s=22, zorder=3, label="hold-out test",
               edgecolor=SURFACE, linewidth=1.5)
    ax.set_yticks(y, lb["model"], fontsize=7.5)
    lo = max(0.0, min(lb["cv_macro_f1"].min(), lb["test_macro_f1"].min()) - 0.05)
    ax.set_xlim(lo, 1.0)
    ax.set_xlabel("macro F1 (unstable class, G30-G38)")
    ax.set_title("Model leaderboard")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    return _save(fig, plots / "leaderboard.png")


def confusion_plot(Y, P, thr, plots: Path, title, fname):
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for j, (t, ax) in enumerate(zip(D.TARGETS, axes.ravel())):
        yhat = (P[:, j] >= thr[j]).astype(int)
        cm = np.array([[((Y[:, j] == a) & (yhat == b)).sum() for b in (0, 1)] for a in (0, 1)])
        ax.imshow(cm, cmap=SEQ, vmin=0, vmax=cm.sum())
        for a in (0, 1):
            for b in (0, 1):
                ax.text(b, a, str(cm[a, b]), ha="center", va="center", fontsize=10,
                        color="#ffffff" if cm[a, b] > cm.sum() * 0.5 else INK)
        ax.set_xticks([0, 1], ["stable", "unstable"])
        ax.set_yticks([0, 1], ["stable", "unstable"])
        ax.grid(False)
        ax.set_title(SHORT[t])
        if j % 5 == 0:
            ax.set_ylabel("actual")
        if j >= 5:
            ax.set_xlabel("predicted")
    fig.suptitle(title, fontweight="bold")
    return _save(fig, plots / fname)


def curves_plot(Y, P, plots: Path, kind):
    fig, axes = plt.subplots(2, 5, figsize=(12, 5), sharex=True, sharey=True)
    for j, (t, ax) in enumerate(zip(D.TARGETS, axes.ravel())):
        if kind == "roc":
            x, y, _ = roc_curve(Y[:, j], P[:, j])
            ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, linestyle="--")
            ax.plot(x, y, color=SERIES[0])
            from sklearn.metrics import roc_auc_score
            ax.set_title(f"{SHORT[t]}  AUC {roc_auc_score(Y[:, j], P[:, j]):.3f}")
        else:
            pr, rc, _ = precision_recall_curve(Y[:, j], P[:, j])
            ax.axhline(Y[:, j].mean(), color=AXIS, linewidth=1, linestyle="--")
            ax.plot(rc, pr, color=SERIES[0])
            from sklearn.metrics import average_precision_score
            ax.set_title(f"{SHORT[t]}  AP {average_precision_score(Y[:, j], P[:, j]):.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    lab = ("false positive rate", "true positive rate") if kind == "roc" else ("recall", "precision")
    for ax in axes[1]:
        ax.set_xlabel(lab[0])
    for ax in axes[:, 0]:
        ax.set_ylabel(lab[1])
    fig.suptitle(("ROC" if kind == "roc" else "Precision-recall") + " curves - final model on hold-out test set",
                 fontweight="bold")
    return _save(fig, plots / f"{kind}_curves_test.png")


def robustness_plot(rob: dict, test_f1: dict, plots: Path):
    schemes = list(rob.keys()) + ["hold-out test"]
    gens = D.TARGETS
    fig, ax = plt.subplots(figsize=(10, 3.6))
    w = 0.8 / len(schemes)
    x = np.arange(len(gens))
    for k, s in enumerate(schemes):
        vals = [test_f1[t] if s == "hold-out test" else rob[s][t]["f1"] for t in gens]
        ax.bar(x + (k - (len(schemes) - 1) / 2) * w, vals, width=w * 0.92, color=SERIES[k], label=s)
    ax.set_xticks(x, [SHORT[t] for t in gens])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (unstable)")
    ax.set_title("Final model: random CV vs unseen-location / unseen-load generalisation")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(schemes), loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
    return _save(fig, plots / "robustness_f1.png")


# ----------------------------------------------------------------------------- SHAP
def tree_shap(pipe, F):
    """Exact TreeSHAP contributions for one fitted per-target pipeline -> (values, feature names)."""
    steps = dict(pipe.steps)
    clf = steps["clf"]
    Xt = steps["prep"].transform(F) if "prep" in steps else F
    if "prep" in steps and hasattr(steps["prep"], "get_feature_names_out") and not isinstance(Xt, pd.DataFrame):
        names = list(steps["prep"].get_feature_names_out())
    else:
        names = list(Xt.columns)
    name = type(clf).__name__
    if name.startswith("LGBM"):
        v = clf.predict(Xt, pred_contrib=True)[:, :-1]
    elif name.startswith("XGB"):
        import xgboost as xgb
        dm = xgb.DMatrix(Xt, enable_categorical=True)
        v = clf.get_booster().predict(dm, pred_contribs=True)[:, :-1]
    elif name.startswith("CatBoost"):
        from catboost import Pool
        cats = list(clf.get_cat_feature_indices()) or None   # what the model was trained with
        if cats and isinstance(Xt, pd.DataFrame):
            Xt = Xt.copy()
            for c in Xt.columns[cats]:                        # CatBoost needs str/int category values
                Xt[c] = Xt[c].astype(str)
        v = clf.get_feature_importance(Pool(Xt, cat_features=cats), type="ShapValues")[:, :-1]
    else:
        import shap
        ex = shap.TreeExplainer(clf)
        sv = ex.shap_values(np.asarray(Xt, float), check_additivity=False)
        sv = np.asarray(sv)
        v = sv[..., 1] if sv.ndim == 3 else (sv[1] if isinstance(sv, list) else sv)
    return np.asarray(v, float), names


def group_feature(n):
    for p in ("ContingencyLocation", "DispatchCategory", "ContingencyType", "LocKind"):
        if n.startswith(p):
            return p
    return n


def shap_importance(component, X, plots: Path, max_samples=800, seed=42):
    """Mean |SHAP| per (grouped) feature for every generator target of a tree component."""
    rng = np.random.RandomState(seed)
    Xs = X.iloc[rng.choice(len(X), min(max_samples, len(X)), replace=False)]
    F = component.featurizer_.transform(Xs)
    imp, raw_first = {}, None
    for j, t in enumerate(D.GEN_TARGETS):
        v, names = tree_shap(component.core_.models_[j], F)
        s = pd.Series(np.abs(v).mean(0), index=names).groupby(group_feature).sum()
        imp[SHORT[t]] = s
        if j == 3:
            raw_first = (v, names, t)
    imp = pd.DataFrame(imp).fillna(0)
    imp["mean"] = imp.mean(axis=1)
    imp = imp.sort_values("mean", ascending=False)
    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(top.index, top["mean"], color=SERIES[0], height=0.6)
    ax.set_xlabel("mean |SHAP| (log-odds), averaged over G30-G38")
    ax.set_title(f"Top-20 features - {component.name}")
    ax.grid(axis="y", visible=False)
    _save(fig, plots / "shap_top20.png")
    h = imp.head(15).drop(columns="mean")
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(h.values, cmap=SEQ, aspect="auto")
    ax.set_yticks(range(len(h)), h.index, fontsize=8)
    ax.set_xticks(range(h.shape[1]), h.columns)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="mean |SHAP|")
    ax.set_title("Feature importance per generator (mean |SHAP|)")
    _save(fig, plots / "shap_heatmap.png")
    try:
        import shap
        v, names, t = raw_first
        Xt = dict(component.core_.models_[3].steps).get("prep")
        Xt = Xt.transform(F) if Xt is not None else F
        Xt = pd.DataFrame(np.asarray(Xt), columns=names) if not isinstance(Xt, pd.DataFrame) else Xt
        Xt = Xt.apply(lambda c: c if pd.api.types.is_numeric_dtype(c) else c.astype("category").cat.codes
                      ).astype(float)
        plt.figure()
        shap.summary_plot(v, Xt, max_display=15, show=False, plot_size=(8, 5.5))
        plt.title(f"SHAP beeswarm - {SHORT[t]} ({component.name})")
        plt.gcf().savefig(plots / "shap_beeswarm_G33.png", dpi=130, bbox_inches="tight")
        plt.close("all")
    except Exception as e:  # beeswarm is cosmetic; never fail the pipeline on it
        print("beeswarm skipped:", e)
    return imp


# ----------------------------------------------------------------------------- markdown
def _md_table(df: pd.DataFrame, floatfmt=".3f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(format(v, floatfmt) if isinstance(v, (float, np.floating)) and not pd.isna(v) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def metrics_table(m: dict, targets=None) -> pd.DataFrame:
    rows = []
    for t in targets or D.TARGETS:
        r = m[t]
        rows.append({"target": SHORT[t], "F1": r["f1"], "recall": r["recall"], "precision": r["precision"],
                     "ROC-AUC": r["roc_auc"], "PR-AUC": r["pr_auc"], "MCC": r["mcc"], "bal.acc": r["bal_acc"],
                     "thr": r["threshold"], "TN": r["tn"], "FP": r["fp"], "FN": r["fn"], "TP": r["tp"]})
    mg = m["macro_gen"]
    rows.append({"target": "**macro G30-38**", "F1": mg["f1"], "recall": mg["recall"], "precision": mg["precision"],
                 "ROC-AUC": mg["roc_auc"], "PR-AUC": mg["pr_auc"], "MCC": mg["mcc"], "bal.acc": mg["bal_acc"],
                 "thr": "", "TN": "", "FP": "", "FN": "", "TP": ""})
    return pd.DataFrame(rows)


def write_report(R: dict, path: Path):
    s = R["data"]
    L = []
    a = L.append
    a("# IEEE 39-bus generator transient-stability prediction\n")
    a(f"_Generated by `run_pipeline.py` on {R['timestamp']} (seed {R['seed']}, total runtime "
      f"{R['runtime_min']:.1f} min)._\n")
    a("## 1. Summary\n")
    tm = R["test_metrics"]["macro_gen"]
    a(f"* **Final model**: `models/final_model.joblib` – takes only the 4 inputs (`LoadLevel`, `DispatchCategory`, "
      f"`ContingencyType`, `ContingencyLocation`) and returns per-generator unstable flags + probabilities and `any_unstable`.")
    a(f"* **Hold-out test (20 %, n={R['n_test']})**: macro F1 (G30–G38) **{tm['f1']:.3f}**, macro recall "
      f"**{tm['recall']:.3f}**, macro precision {tm['precision']:.3f}, macro ROC-AUC {tm['roc_auc']:.3f}; "
      f"`any_unstable` F1 {R['test_metrics']['Unstable_ANY']['f1']:.3f} / recall {R['test_metrics']['Unstable_ANY']['recall']:.3f}.")
    rob = R["robustness"]["final"]
    for k, v in rob.items():
        if k.startswith("_"):
            continue
        a(f"* **{k}** (train split): macro F1 {v['macro_gen']['f1']:.3f}, macro recall {v['macro_gen']['recall']:.3f}.")
    a(f"* {R['n_runs']} model variants evaluated with 5-fold StratifiedKFold; "
      f"{R['n_trials_total']} Optuna trials in total.\n")

    a("## 2. Data\n")
    a(f"* `{s['file']}`: {s['rows']} rows × {s['cols']} columns, one row per simulated scenario. "
      f"The 4 inputs form a full factorial: 9 load levels (80–120 %) × 5 dispatches (D1–D5) × 169 contingency "
      f"locations (45 rows per location); every 4-input combination is unique.")
    a("* Contingency catalogue: 12 single load-bus trips, 66 double load-bus trips, 46 line trips (3-phase fault, "
      "cleared after 0.3 s by tripping the line), 9 single and 36 double generator trips.")
    a(f"* Train / test: stratified (on `Unstable_ANY`) 80/20 split, random_state={R['seed']} → "
      f"{R['n_train']} / {R['n_test']} rows. The test set was used only for the final report.\n")
    a("### Targets\n")
    a("`Unstable_Gg = 1[TSI_Gg < 0]`. Verified in code: identical to `1 − Stable_Gg` for every generator "
      f"({all(v for k, v in s['label_checks'].items() if k.endswith('Stable'))}).\n")
    rates = s["label_checks"]["unstable_rates"]
    a(_md_table(pd.DataFrame([{"": "unstable rate",
                               **{k.replace("Unstable_", ""): f"{v*100:.1f} %" for k, v in rates.items()}}])))
    a("\n**G39 is the reference machine**: its TSI is 100 in every scenario (rotor angles are measured relative "
      "to it) so it is never unstable. No classifier is trained for it; the model returns a constant 0 "
      "(probability 0.0) for G39.\n")
    a("![](plots/eda_unstable_rate.png)\n![](plots/eda_rate_by_contingency_type.png)\n![](plots/eda_any_vs_load.png)\n")

    a("## 3. Leakage control\n")
    a(f"* {len(s['leakage_cols'])} simulation-output columns (V1–V39, Pg*, Qg*, RotorAng*, SpdDev*, MaxAngle*, TSI*, "
      "Stable*) are **never** model inputs. `validate_inputs()` keeps only the 4 allowed columns before anything "
      "else runs, so extra columns in a prediction file are ignored.")
    a("* TSI values were used only as (a) the source of the labels, (b) an auxiliary regression target "
      "(training-time teacher signal) for the multi-task MLP and (c) the target of the TSI-regression model.")
    a("* The 6 metadata columns were checked for being deterministic functions of the inputs and are rebuilt "
      "inside the featurizer, not read from the file:\n")
    det = s["determinism"]
    rows = [{"column": c, "determined by": " + ".join(det[c]["determined_by"] or ["-"]),
             "rebuilt exactly": det[c]["rebuilt_exact"] if "rebuilt_exact" in det[c]
             else bool(det[c]["rebuilt_max_abs_err"] < 1e-6)}
            for c in D.AUX_INPUT_COLS]
    a(_md_table(pd.DataFrame(rows)))
    la = R["leakage_audit"]
    a(f"\n* **Audit of the final model**: input columns used = `{la['used_input_columns']}`; engineered features "
      f"that match a leakage column name: {la['feature_name_overlap'] or 'none'}; predictions on the test rows "
      f"after randomly permuting all {len(s['leakage_cols'])} leakage columns are identical: **{la['permutation_invariant']}**.\n")

    a("## 4. Feature engineering (from the 4 inputs only)\n")
    a("All features are produced by `TSIFeaturizer` inside the model object (raw 4 columns → prediction):\n")
    a("* **Location parsing**: element kind (BUS/LINE/GEN), single/double, element bus numbers, bus degree.")
    a("* **Hard-coded IEEE-39 topology** (46 branches with benchmark reactances, generator g on bus g, "
      "12 load buses with nominal MW). For each generator 30–39: hop distance and effective (Thevenin) reactance "
      "from the contingency to the generator bus, `touch`/`near` (≤2 hops) flags, tripped flag.")
    a("* **Post-contingency network**: whether each generator is islanded from the reference G39, the post-contingency "
      "effective reactance to G39 and its increase, island generation–load balance.")
    a("* **Magnitudes**: MW of load / nominal generation lost (scaled by LoadLevel), islanded load.")
    a("* **Rebuilt metadata**: dispatch number, total load MW, fault flag, fault duration, trip time.")
    a("* **Interactions**: LoadLevel × DispatchCategory, LoadLevel × ContingencyType, LoadLevel × post-fault reactance.")
    a("* **Feature sets compared**: `raw` (4 inputs only), `topo` (engineered, *no* location id – meant for unseen "
      "locations) and `full` (engineered + location id).")
    a("* **Encodings compared** (all inside the CV pipeline): one-hot, ordinal, target encoding (sklearn "
      "`TargetEncoder`, cross-fitted, so fold-safe) and native categorical handling (LightGBM / HistGB / CatBoost).\n")

    a("## 5. Models and tuning\n")
    a("Families: logistic regression, random forest, extra trees, HistGradientBoosting, XGBoost, LightGBM, CatBoost, "
      "RBF-SVM, KNN, a multi-task PyTorch MLP (shared trunk + 10 sigmoid heads + auxiliary TSI-regression head), "
      "ClassifierChain(LightGBM) and LightGBM TSI regression (predicted TSI → score; TSI<0 ⇒ unstable). "
      "Per-target models use class weights / `scale_pos_weight`; SMOTE was compared inside the CV folds. "
      "Every candidate's decision threshold is tuned per target on 5-fold out-of-fold predictions "
      "(max F1, ties → higher recall).\n")
    a(f"Stage 1 screened all variants with small Optuna budgets; stage 2 re-tuned the best variant of the top "
      f"{R['top_k']} families ({', '.join(R['tuned_families'])}) with {R['tune_trials']} trials each "
      "(TPE sampler, median pruning on the running mean F1, 5-fold StratifiedKFold).\n")
    a("### Leaderboard (all variants)\n")
    a("CV = 5-fold out-of-fold on the training split; test = refit on the whole training split and scored on the "
      "hold-out set with the CV thresholds. Macro over G30–G38.\n")
    lb = R["leaderboard"][["model", "stage", "cv_macro_f1", "cv_macro_recall", "cv_macro_pr_auc", "test_macro_f1",
                           "test_macro_recall", "test_macro_pr_auc", "trials", "minutes"]]
    a(_md_table(lb, ".4f"))
    a("\n![](plots/leaderboard.png)\n")
    a("### Per-target CV F1 of every variant\n")
    a(_md_table(R["per_target_cv"], ".3f"))
    a("\n### Comparisons\n")
    for line in R["comparisons"]:
        a(f"* {line}")
    a("")

    a("## 6. Final choice per generator\n")
    a(f"Selection rule: highest CV F1 (unstable class); candidates within {R['tie_tol']} F1 of the best are "
      f"treated as tied and the one with recall ≥ {R['recall_pref']} is preferred. Ensembles (soft vote of the "
      "top-3 families, logistic stacking of the top-5) are kept only where they win. "
      "For `Unstable_ANY` the direct models are OR-ed with the generator flags, so `any_unstable` is always "
      "consistent with the per-generator output; the plain OR of the generator flags is a candidate too.\n")
    a(_md_table(R["chosen_table"], ".4f"))
    a("\n## 7. Hold-out test results (final model)\n")
    a(_md_table(metrics_table(R["test_metrics"]), ".3f"))
    a("\n`Unstable_G39`: constant 0 → all test cases correct (no positives exist).\n")
    a("![](plots/confusion_test.png)\n![](plots/roc_curves_test.png)\n![](plots/pr_curves_test.png)\n")

    a("## 8. Generalisation checks (harder than a random split)\n")
    a("Run on the training split with the final configuration (thresholds fixed from the main CV):\n")
    a("* **GroupKFold by ContingencyLocation** (5 folds): every validation location is unseen during training.")
    a("* **Leave-one-LoadLevel-out** (9 folds): each load level is held out in turn.\n")
    for name, block in R["robustness"].items():
        a(f"**{block['_label']}**\n" if "_label" in block else f"**{name}**\n")
        rows = []
        for sch, m in block.items():
            if sch.startswith("_"):
                continue
            mg = m["macro_gen"]
            rows.append({"scheme": sch, "macro F1": mg["f1"], "macro recall": mg["recall"],
                         "macro precision": mg["precision"], "macro ROC-AUC": mg["roc_auc"],
                         "ANY F1": m["Unstable_ANY"]["f1"], "ANY recall": m["Unstable_ANY"]["recall"]})
        a(_md_table(pd.DataFrame(rows)))
        a("")
    a("Per-target F1 of the final model under each scheme:\n")
    a(_md_table(R["robustness_per_target"], ".3f"))
    a("\n![](plots/robustness_f1.png)\n")
    for line in R["robustness_notes"]:
        a(f"* {line}")
    a("")

    a("## 9. Feature importance (SHAP)\n")
    a(f"Exact TreeSHAP on `{R['shap_component']}` ({R['shap_note']}); one-hot / categorical columns are summed "
      "back to their source feature.\n")
    a(_md_table(R["shap_table"], ".3f"))
    a("\n![](plots/shap_top20.png)\n![](plots/shap_heatmap.png)\n![](plots/shap_beeswarm_G33.png)\n")

    a("## 10. Limitations\n")
    for line in R["limitations"]:
        a(f"* {line}")
    a("")
    a("## 11. How to use / retrain\n")
    a("```powershell\n# one-time setup (from the project root)\npython -m venv .venv\n.venv\\Scripts\\activate\n"
      "pip install -r requirements.txt\n\n# full pipeline (load -> labels -> features -> tune -> select -> test -> artifacts -> report)\n"
      "cd ml_tsi\npython run_pipeline.py                 # uses config.yaml\npython run_pipeline.py --quick         # fast smoke run (tiny budgets)\n\n"
      "# one model family on its own\n"
      "python -m tsi_ml.experiment --family lgbm --encoding native --feature-set full --trials 100\n\n"
      "# predictions\npython predict.py --load 110 --dispatch D3 --ctype LINE_TRIP --loc LINE_3_4_1\n"
      "python predict.py --csv new_cases.csv --out preds.csv\npython -m pytest tests -q\n```\n")
    a("```python\nimport joblib, pandas as pd, sys; sys.path.insert(0, 'ml_tsi')\n"
      "m = joblib.load('ml_tsi/models/final_model.joblib')\n"
      "m.predict(pd.DataFrame([{'LoadLevel': 110, 'DispatchCategory': 'D3', 'ContingencyType': 'LINE_TRIP', "
      "'ContingencyLocation': 'LINE_3_4_1'}]))\n```\n")
    a("Change budgets, model variants, the tie tolerance, the recall preference or the paths in `config.yaml`. "
      "Every experiment is appended to `results/experiments.csv` (Optuna trial logs in `results/trials/`, "
      "out-of-fold scores in `results/oof/`).\n")
    path.write_text("\n".join(L), encoding="utf-8")
