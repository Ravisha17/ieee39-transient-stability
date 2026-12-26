"""End-to-end pipeline:  python run_pipeline.py [--config config.yaml] [--quick] [--reuse]

load -> validate labels -> features -> screen & tune all model families (5-fold CV) ->
ensembles + per-generator selection -> refit -> hold-out test -> robustness checks ->
SHAP -> artifacts (models/final_model.joblib) -> report.md
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import shutil
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sklearn.model_selection import GroupKFold, LeaveOneGroupOut  # noqa: E402

from tsi_ml import data as D  # noqa: E402
from tsi_ml import report as REP  # noqa: E402
from tsi_ml.evaluation import binary_metrics, evaluate_matrix  # noqa: E402
from tsi_ml.features import CAT_VALUES, INPUT_COLS  # noqa: E402
from tsi_ml.final_model import TSIStabilityModel  # noqa: E402
from tsi_ml.models import Component  # noqa: E402
from tsi_ml.selection import any_effective, combine, select  # noqa: E402
from tsi_ml.tuning import (build_context, load_config, load_runs, oof_scores, rebuild_experiments_csv,  # noqa: E402
                           resolve, run_experiment, run_name)

TREE_FAMILIES = ("lgbm", "xgb", "catboost", "rf", "et", "hgb")


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def exp_of(run):
    return {k: run[k] for k in ("family", "encoding", "feature_set", "smote")}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------------- stages
def stage_experiments(ctx, cfg, args):
    rd = ctx.results_dir
    existing = load_runs(rd) if args.reuse else {}
    scale = (lambda n: max(1, n // 10)) if args.quick else (lambda n: n)
    for exp in cfg["screen"]:
        exp = dict(exp, stage="screen", trials=scale(exp.get("trials", 0)))
        name = run_name(exp)
        if name in existing and existing[name]["trials_complete"] >= 1:
            log(f"reuse {name} (cv_macro_f1={existing[name]['cv_macro_f1']:.4f})")
            continue
        log(f"screen {name} trials={exp['trials']}")
        run_experiment(ctx, exp, n_jobs=args.n_jobs or cfg["n_jobs"])
    runs = load_runs(rd)
    # best variant per family among screened runs (excluded families are never tuned)
    excluded = set(cfg["selection"].get("exclude_families") or [])
    best = {}
    for r in runs.values():
        if r["stage"] != "screen" or r["family"] in excluded:
            continue
        if r["family"] not in best or r["cv_macro_f1"] > best[r["family"]]["cv_macro_f1"]:
            best[r["family"]] = r
    top = sorted(best.values(), key=lambda r: -r["cv_macro_f1"])[: cfg["tune"]["top_k"]]
    tuned = []
    for r in top:
        exp = dict(exp_of(r), stage="tuned", trials=3 if args.quick else cfg["tune"]["trials"],
                   timeout_min=cfg["tune"].get("timeout_min"), warm_start=[r["params"]])
        exp["name"] = run_name(exp) + "-tuned"
        tuned.append(r["family"])
        if exp["name"] in existing:
            log(f"reuse {exp['name']}")
            continue
        log(f"tune {exp['name']} trials={exp['trials']}")
        run_experiment(ctx, exp, n_jobs=args.n_jobs or cfg["n_jobs"])
    return load_runs(rd), tuned


def fit_component(ctx, run, n_jobs):
    c = Component(run["name"], run["family"], run["params"], run["encoding"], run["feature_set"],
                  run["smote"], ctx.cfg["seed"], n_jobs)
    return c.fit(ctx.X_train, ctx.Y_train, ctx.A_train)


def stage_test_all(ctx, runs, keep, n_jobs):
    """Refit every variant on the full training split, score the hold-out set with CV thresholds."""
    test_res, kept = {}, {}
    Yt = ctx.Y_test
    for name, r in runs.items():
        t0 = time.time()
        comp = fit_component(ctx, r, n_jobs)
        P = comp.predict_proba(ctx.X_test)
        test_res[name] = {"P": P, "metrics": evaluate_matrix(Yt, P, r["thresholds"], D.TARGETS)}
        if name in keep:
            kept[name] = comp
        log(f"test {name}: macro F1 {test_res[name]['metrics']['macro_gen']['f1']:.4f} ({time.time()-t0:.0f}s)")
    return test_res, kept


def specs_from_choice(chosen):
    specs, thr = {}, {}
    for t, c in chosen.items():
        specs[t] = {k: c[k] for k in ("kind", "members", "coef", "intercept", "raw_threshold") if k in c}
        thr[t] = float(c["threshold"])
    return specs, thr


def assemble_scores(specs, thr, member_P: dict):
    """member_P: run name -> n x 10 score matrix. Returns n x 10 final scores (ANY OR-merged)."""
    n = next(iter(member_P.values())).shape[0] if member_P else 0
    S = np.zeros((n, len(D.TARGETS)))
    for j, t in enumerate(D.GEN_TARGETS):
        S[:, j] = combine(specs[t], [member_P[m][:, j] for m in specs[t]["members"]])
    or_s = combine({"kind": "or_gens"}, [], S[:, :-1], [thr[t] for t in D.GEN_TARGETS])
    s = specs["Unstable_ANY"]
    if s["kind"] == "or_gens":
        S[:, -1] = or_s
    else:
        S[:, -1] = any_effective(combine(s, [member_P[m][:, -1] for m in s["members"]]), s["raw_threshold"], or_s)
    return S


def stage_robustness(ctx, runs, specs, thr, extra, n_jobs):
    tr = ctx.train_frame
    schemes = {
        "GroupKFold(location)": list(GroupKFold(n_splits=ctx.cfg["robustness"]["group_kfold_splits"])
                                     .split(tr, groups=tr["ContingencyLocation"])),
        "Leave-one-LoadLevel-out": list(LeaveOneGroupOut().split(tr, groups=tr["LoadLevel"])),
    }
    members = sorted({m for s in specs.values() for m in s["members"]} | set(extra))
    out = {"final": {"_label": "Final selected model"}}
    for e in extra:
        out[e] = {"_label": f"Single variant `{e}` (for comparison)"}
    Y = ctx.Y_train
    for sch, splits in schemes.items():
        c2 = replace(ctx, splits=splits)
        mP = {}
        for m in members:
            t0 = time.time()
            mP[m] = oof_scores(c2, exp_of(runs[m]), runs[m]["params"], None, n_jobs)
            log(f"{sch}: {m} ({time.time()-t0:.0f}s)")
        S = assemble_scores(specs, thr, mP)
        out["final"][sch] = evaluate_matrix(Y, S, [thr[t] for t in D.TARGETS], D.TARGETS)
        for e in extra:
            out[e][sch] = evaluate_matrix(Y, mP[e], runs[e]["thresholds"], D.TARGETS)
    return out


def leakage_audit(model, ctx):
    Xfull = ctx.df.iloc[ctx.te_idx].reset_index(drop=True)
    leak = D.leakage_columns(ctx.df)
    rng = np.random.RandomState(0)
    Xperm = Xfull.copy()
    for c in leak + D.AUX_INPUT_COLS:
        Xperm[c] = rng.permutation(Xperm[c].values)
    p1 = model.predict(Xfull)
    p2 = model.predict(Xperm)
    names = set()
    for comp in model.components.values():
        names |= set(comp.featurizer_.feature_names_out_)
    overlap = sorted(names & set(leak))
    return {"used_input_columns": model.used_input_columns(), "feature_name_overlap": overlap,
            "permutation_invariant": bool(p1.equals(p2)), "n_engineered_features": len(names)}


# --------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--quick", action="store_true", help="tiny budgets (smoke test)")
    ap.add_argument("--reuse", action="store_true", help="reuse finished experiment runs in results/")
    ap.add_argument("--n-jobs", type=int, default=None)
    args = ap.parse_args(argv)
    T0 = time.time()
    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    n_jobs = args.n_jobs or cfg["n_jobs"]
    rd = resolve(cfg, cfg["paths"]["results"])
    md = resolve(cfg, cfg["paths"]["models"])
    pdir = resolve(cfg, cfg["paths"]["plots"])
    if not args.reuse:
        for sub in ("runs", "oof", "trials"):
            shutil.rmtree(rd / sub, ignore_errors=True)
        if (rd / "experiments.csv").exists():
            (rd / "experiments.csv").unlink()
    for d in (rd, md, pdir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. load + labels + leakage bookkeeping ------------------------------------------------
    log("1/9 load data and validate labels")
    ctx = build_context(cfg)
    df = ctx.df
    Y, label_checks = D.build_targets(df)
    det = D.check_aux_determinism(df)
    leak = D.leakage_columns(df)
    data_summary = {"file": Path(cfg["data_path"]).name, "rows": len(df), "cols": df.shape[1],
                    "label_checks": label_checks, "determinism": det, "leakage_cols": leak}
    (rd / "data_checks.json").write_text(json.dumps(data_summary, indent=1, default=str))
    assert det["catalogue_matches_csv"] and det["ctype_matches_catalogue"]
    log(f"   {len(df)} rows; train {len(ctx.tr_idx)} / test {len(ctx.te_idx)}; {len(leak)} leakage columns excluded")

    # 2. EDA + feature check -----------------------------------------------------------------
    log("2/9 EDA plots and feature sets")
    REP.eda_plots(df, Y, pdir)
    for fs in ("raw", "topo", "full"):
        F, cat, num = ctx.features(fs)
        assert not set(F.columns) & set(leak), "leakage column in feature set"
        log(f"   feature set {fs}: {len(num)} numeric + {len(cat)} categorical")

    # 3+4. screen + tune ---------------------------------------------------------------------
    log("3/9 screen + 4/9 tune model families (5-fold StratifiedKFold on train)")
    runs, tuned = stage_experiments(ctx, cfg, args)
    rebuild_experiments_csv(rd)

    # 5. ensembles + selection ---------------------------------------------------------------
    log("5/9 ensembles and per-target selection")
    chosen, cands = select(runs, ctx.Y_train, ctx.splits, cfg)
    specs, thr = specs_from_choice(chosen)
    for t in D.TARGETS:
        c = chosen[t]
        log(f"   {t}: {c['name']}  CV F1={c['metrics']['f1']:.4f} recall={c['metrics']['recall']:.4f}")
    members = sorted({m for s in specs.values() for m in s["members"]})

    # 6. test-set leaderboard + final refit -------------------------------------------------
    log("6/9 refit every variant on train, score hold-out test")
    tree_runs = sorted([r for r in runs.values() if r["family"] in TREE_FAMILIES and not r["smote"]],
                       key=lambda r: -r["cv_macro_f1"])
    shap_run = next((m for m in members if runs[m]["family"] in TREE_FAMILIES and not runs[m]["smote"]),
                    tree_runs[0]["name"])
    test_res, comps = stage_test_all(ctx, runs, set(members) | {shap_run}, n_jobs)
    model = TSIStabilityModel({m: comps[m] for m in members}, specs, thr,
                              meta={"created": datetime.now().isoformat(timespec="seconds"),
                                    "seed": cfg["seed"], "targets": D.TARGETS,
                                    "cv_metrics": {t: chosen[t]["metrics"] for t in D.TARGETS},
                                    "valid_values": {k: v for k, v in CAT_VALUES.items() if k != "LocKind"}})
    joblib.dump(model, md / "final_model.joblib", compress=3)
    log(f"   saved {md / 'final_model.joblib'}")

    # 7. final test evaluation ----------------------------------------------------------------
    log("7/9 final model on hold-out test")
    model = joblib.load(md / "final_model.joblib")       # evaluate the artefact itself
    pred = model.predict(ctx.X_test)
    Yt = ctx.Y_test
    S = np.column_stack([pred[f"P_{t}"].to_numpy() for t in D.GEN_TARGETS] + [pred["P_any_unstable"].to_numpy()])
    test_thr = [thr[t] for t in D.TARGETS]
    test_metrics = evaluate_matrix(Yt, S, test_thr, D.TARGETS)
    flags = np.column_stack([pred[t].to_numpy() for t in D.GEN_TARGETS] + [pred["any_unstable"].to_numpy()])
    for j, t in enumerate(D.TARGETS):    # make sure the metrics use the model's own flags
        hard = binary_metrics(Yt[:, j], flags[:, j].astype(float), 0.5)
        for k in ("f1", "recall", "precision", "mcc", "bal_acc", "tn", "fp", "fn", "tp"):
            test_metrics[t][k] = hard[k]
    gens = D.GEN_TARGETS
    for k in ("f1", "recall", "precision", "mcc", "bal_acc"):
        test_metrics["macro_gen"][k] = float(np.mean([test_metrics[t][k] for t in gens]))
    g39_ok = bool((pred["Unstable_G39"] == 0).all() and (ctx.Y_all.iloc[ctx.te_idx]["Unstable_G39"] == 0).all())
    audit = leakage_audit(model, ctx)
    log(f"   test macro F1 {test_metrics['macro_gen']['f1']:.4f}; leakage audit {audit}")
    REP.confusion_plot(Yt, flags.astype(float), [0.5] * 10, pdir,
                       "Confusion matrices - final model, hold-out test", "confusion_test.png")
    REP.curves_plot(Yt, S, pdir, "roc")
    REP.curves_plot(Yt, S, pdir, "pr")
    pd.concat([ctx.df.iloc[ctx.te_idx][["ScenarioID"] + INPUT_COLS].reset_index(drop=True), pred], axis=1) \
        .to_csv(rd / "test_predictions.csv", index=False)

    # 8. robustness ----------------------------------------------------------------------------
    # free the refitted models (only the SHAP component is still needed): this machine has little
    # commit headroom and the robustness stage refits every member many times.
    shap_comp = comps[shap_run]
    del model, comps
    for v in test_res.values():
        v.pop("P", None)
    gc.collect()
    log("8/9 GroupKFold(location) and leave-one-LoadLevel-out checks")
    excluded = set(cfg["selection"].get("exclude_families") or [])
    eligible = [r for r in runs.values() if r["family"] not in excluded]
    best_full = max((r for r in eligible if r["feature_set"] == "full"), key=lambda r: r["cv_macro_f1"])["name"]
    topo = [r for r in eligible if r["feature_set"] == "topo"]
    raw = [r for r in eligible if r["feature_set"] == "raw" and r["family"] in TREE_FAMILIES]
    extra = [best_full] + ([max(topo, key=lambda r: r["cv_macro_f1"])["name"]] if topo else []) \
        + ([max(raw, key=lambda r: r["cv_macro_f1"])["name"]] if raw else [])
    extra = list(dict.fromkeys(extra))
    rob = stage_robustness(ctx, runs, specs, thr, extra, n_jobs)
    (rd / "robustness.json").write_text(json.dumps(rob, indent=1, default=float))

    # 9. SHAP + report ----------------------------------------------------------------------------
    log("9/9 SHAP and report")
    imp = REP.shap_importance(shap_comp, ctx.X_test, pdir, cfg["shap"]["max_samples"], cfg["seed"])
    imp.to_csv(rd / "shap_importance.csv")

    # leaderboard
    rows, pt = [], []
    for name, r in runs.items():
        m, tm = r["metrics"]["macro_gen"], test_res[name]["metrics"]["macro_gen"]
        rows.append({"model": name, "family": r["family"], "stage": r["stage"], "cv_macro_f1": r["cv_macro_f1"],
                     "cv_macro_recall": m["recall"], "cv_macro_pr_auc": m["pr_auc"],
                     "test_macro_f1": tm["f1"], "test_macro_recall": tm["recall"], "test_macro_pr_auc": tm["pr_auc"],
                     "trials": r["trials_complete"], "minutes": r["seconds"] / 60})
        pt.append({"model": name, **{REP.SHORT[t]: r["metrics"][t]["f1"] for t in D.TARGETS}})
    lb = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False).reset_index(drop=True)
    lb.to_csv(rd / "leaderboard.csv", index=False)
    per_target_cv = pd.DataFrame(pt).set_index("model").loc[lb["model"]].reset_index()
    REP.leaderboard_plot(lb, pdir)

    # comparisons for the report
    def cvf(n):
        return runs[n]["cv_macro_f1"] if n in runs else np.nan

    comp_lines = []
    enc = {r["encoding"]: r["cv_macro_f1"] for r in runs.values()
           if r["family"] == "lgbm" and r["feature_set"] == "full" and not r["smote"] and r["stage"] == "screen"}
    if enc:
        comp_lines.append("Encodings (LightGBM, full features, screening budget): "
                          + ", ".join(f"{k} {v:.4f}" for k, v in sorted(enc.items(), key=lambda x: -x[1])))
    fs = {r["feature_set"]: r["cv_macro_f1"] for r in runs.values()
          if r["family"] == "lgbm" and r["encoding"] == "onehot" and not r["smote"] and r["stage"] == "screen"}
    if fs:
        comp_lines.append("Feature sets (LightGBM one-hot): " + ", ".join(f"{k} {v:.4f}" for k, v in fs.items())
                          + " — `raw` = the 4 inputs without engineering.")
    for fam in ("lgbm", "logreg"):
        a_, b_ = f"{fam}-onehot-full", f"{fam}-onehot-full-smote"
        if a_ in runs and b_ in runs:
            comp_lines.append(f"SMOTE inside CV folds ({fam}): without {cvf(a_):.4f} vs with {cvf(b_):.4f} macro F1.")
    lr = {k: v for k, v in [("raw", cvf("logreg-onehot-raw")), ("engineered", cvf("logreg-onehot-full"))] if not np.isnan(v)}
    if lr:
        comp_lines.append("Logistic regression baseline: " + ", ".join(f"{k} {v:.4f}" for k, v in lr.items()))
    if "tsireg_lgbm-onehot-full" in runs:
        r = runs["tsireg_lgbm-onehot-full"]
        y = ctx.Y_train
        f0 = np.mean([binary_metrics(y[:, j], r["P"][:, j], 0.5)["f1"] for j in range(9)])
        comp_lines.append(f"TSI regression (LightGBM): thresholding predicted TSI at 0 gives macro F1 {f0:.4f}; "
                          f"with a tuned threshold {r['cv_macro_f1']:.4f}; direct classification "
                          f"(lgbm-onehot-full) {cvf('lgbm-onehot-full'):.4f}.")
    multi = {n: cvf(n) for n in ("chain_lgbm-onehot-full", "mlp-onehot-full") if n in runs}
    if multi:
        comp_lines.append("Multi-label approaches: " + ", ".join(f"`{k}` {v:.4f}" for k, v in multi.items())
                          + f" vs independent per-generator LightGBM {cvf('lgbm-onehot-full'):.4f}.")
    ens_wins = [t for t in D.TARGETS if chosen[t]["kind"] in ("vote", "stack")]
    comp_lines.append("Ensembles selected for: " + (", ".join(ens_wins) if ens_wins else
                                                     "none (no ensemble beat the best single model)") + ".")

    chosen_rows = []
    for t in D.TARGETS:
        c = chosen[t]
        best_single = max((x for x in cands[t] if x["kind"] == "single"), key=lambda x: x["metrics"]["f1"])
        chosen_rows.append({"target": REP.SHORT[t], "chosen": c["name"], "kind": c["kind"],
                            "CV F1": c["metrics"]["f1"], "CV recall": c["metrics"]["recall"],
                            "CV precision": c["metrics"]["precision"], "threshold": c["threshold"],
                            "best single (CV F1)": f"{best_single['name']} ({best_single['metrics']['f1']:.4f})",
                            "test F1": test_metrics[t]["f1"], "test recall": test_metrics[t]["recall"]})
    chosen_rows.append({"target": "G39", "chosen": "constant 0 (reference machine)", "kind": "constant",
                        "CV F1": np.nan, "CV recall": np.nan, "CV precision": np.nan, "threshold": np.nan,
                        "best single (CV F1)": "-", "test F1": np.nan,
                        "test recall": np.nan})
    chosen_table = pd.DataFrame(chosen_rows)
    chosen_table.to_csv(rd / "final_selection.csv", index=False)

    rob_pt = pd.DataFrame([{"scheme": "5-fold StratifiedKFold (CV)",
                            **{REP.SHORT[t]: chosen[t]["metrics"]["f1"] for t in D.TARGETS}}]
                          + [{"scheme": s, **{REP.SHORT[t]: rob["final"][s][t]["f1"] for t in D.TARGETS}}
                             for s in rob["final"] if not s.startswith("_")]
                          + [{"scheme": "hold-out test", **{REP.SHORT[t]: test_metrics[t]["f1"] for t in D.TARGETS}}])
    rob_cv = {"5-fold CV": {t: chosen[t]["metrics"] for t in D.TARGETS}}
    rob_cv.update({s: rob["final"][s] for s in rob["final"] if not s.startswith("_")})
    REP.robustness_plot(rob_cv, {t: test_metrics[t]["f1"] for t in D.TARGETS}, pdir)
    gk = rob["final"]["GroupKFold(location)"]["macro_gen"]["f1"]
    lolo = rob["final"]["Leave-one-LoadLevel-out"]["macro_gen"]["f1"]
    rob_notes = [f"Random-split CV macro F1 {np.mean([chosen[t]['metrics']['f1'] for t in D.GEN_TARGETS]):.3f} vs "
                 f"unseen-location {gk:.3f} vs unseen-load-level {lolo:.3f}."]
    for e in extra:
        rob_notes.append(f"`{e}`: unseen-location macro F1 {rob[e]['GroupKFold(location)']['macro_gen']['f1']:.3f}, "
                         f"unseen-load {rob[e]['Leave-one-LoadLevel-out']['macro_gen']['f1']:.3f}.")
    rob_notes.append("Interpolating between load levels is easy (neighbouring levels behave alike); predicting a "
                     "contingency location never simulated is much harder because each location has its own "
                     "pattern. The topology features (islanding, post-fault reactance, distance) are what "
                     "carry information to unseen locations; the location id cannot.")

    shap_tab = imp.head(15).reset_index().rename(columns={"index": "feature"})
    limitations = [
        "**Unseen contingency locations**: the deployed model only accepts the 169 simulated locations "
        "(`predict.py` rejects anything else). The GroupKFold check shows how much accuracy drops for a "
        "location the model never saw; a new location type needs new simulations.",
        "**G39 is a constant 0**: it is the angle reference, so its TSI is 100 by construction. Instability of the "
        "*whole system against G39* shows up as all other machines being unstable at once.",
        "**Operating space**: LoadLevel is restricted to 80–120 % and dispatch to the 5 simulated patterns D1–D5; "
        "values outside the training grid are rejected rather than extrapolated (fractional load levels inside "
        "the range are accepted and interpolated).",
        "**Simulation fidelity**: labels come from one simulator setup (one fault type, fixed clearing time, "
        "fixed load distribution). The model inherits any modelling assumption of that setup.",
        "**Topology constants** (branch reactances, nominal loads/generation) are public IEEE-39 benchmark values; "
        "if the simulated case differs slightly, the engineered distances are approximations (the tree models "
        "only need their ordering).",
        "Thresholds were tuned on out-of-fold CV predictions; probabilities are not calibrated.",
    ]
    R = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"), "seed": cfg["seed"],
         "runtime_min": (time.time() - T0) / 60, "data": data_summary, "n_train": len(ctx.tr_idx),
         "n_test": len(ctx.te_idx), "test_metrics": test_metrics, "robustness": rob,
         "n_runs": len(runs), "n_trials_total": int(sum(r["trials_complete"] + r["trials_pruned"] for r in runs.values())),
         "top_k": cfg["tune"]["top_k"], "tuned_families": tuned,
         "tune_trials": 3 if args.quick else cfg["tune"]["trials"], "leaderboard": lb, "per_target_cv": per_target_cv,
         "comparisons": comp_lines, "tie_tol": cfg["selection"]["f1_tie_tolerance"],
         "recall_pref": cfg["selection"]["recall_preference"], "chosen_table": chosen_table,
         "robustness_per_target": rob_pt, "robustness_notes": rob_notes, "shap_component": shap_run,
         "shap_note": "a member of the final model" if shap_run in members else "best tree model; the final "
                      "selection's members are not tree-based",
         "shap_table": shap_tab, "limitations": limitations, "leakage_audit": audit}
    joblib.dump(R, rd / "report_inputs.joblib")   # lets the report be re-rendered without retraining
    REP.write_report(R, resolve(cfg, cfg["paths"]["report"]))
    (rd / "test_metrics.json").write_text(json.dumps(test_metrics, indent=1, default=float))

    # console summary ---------------------------------------------------------------------------
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n================ LEADERBOARD (macro over G30-G38) ================")
    print(lb[["model", "stage", "cv_macro_f1", "cv_macro_recall", "test_macro_f1", "test_macro_recall", "trials"]]
          .round(4).to_string(index=False))
    print("\n================ FINAL MODEL - HOLD-OUT TEST ================")
    print(REP.metrics_table(test_metrics).round(4).to_string(index=False))
    print(f"Unstable_G39: constant 0 -> correct on all test rows: {g39_ok}")
    print(f"Leakage audit: {audit}")
    print(f"Runtime: {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    main()
