"""Model zoo: estimator factories, Optuna search spaces and multi-target 'cores'.

A *core* consumes the featurized frame (output of TSIFeaturizer) and a target matrix
Y (n x 10: G30..G38 + ANY) and returns an n x 10 probability-like score matrix.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import ClassifierChain
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder
from sklearn.svm import SVC

from .features import CAT_VALUES

warnings.filterwarnings("ignore", message=".*X does not have valid feature names.*")
warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")


# ----------------------------------------------------------------------------- helpers
class ToCategory(BaseEstimator, TransformerMixin):
    """Cast string columns to pandas Categorical with a fixed category list (native handling)."""

    def __init__(self, cat_cols=None):
        self.cat_cols = cat_cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cat_cols:
            X[c] = pd.Categorical(X[c], categories=CAT_VALUES[c])
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [], dtype=object)


class SVCScore(SVC):
    """RBF-SVM whose predict_proba is a sigmoid of the decision function (avoids the costly
    internal Platt CV; only ranking matters because thresholds are tuned afterwards)."""

    def predict_proba(self, X):
        s = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - s, s])


SCALED = {"logreg", "svm", "knn", "mlp"}
NATIVE_OK = {"lgbm", "hgb", "xgb", "catboost"}
MULTI = {"chain_lgbm", "mlp"}
REGRESSION = {"tsireg_lgbm"}
FAMILIES = ["logreg", "rf", "et", "hgb", "xgb", "lgbm", "catboost", "svm", "knn",
            "chain_lgbm", "mlp", "tsireg_lgbm"]


def make_preprocessor(encoding, cat_cols, num_cols, scale, seed):
    if encoding == "native":
        return ToCategory(cat_cols)
    cats = [CAT_VALUES[c] for c in cat_cols]
    if encoding == "onehot":
        enc = OneHotEncoder(categories=cats, handle_unknown="ignore", sparse_output=False)
    elif encoding == "ordinal":
        enc = OrdinalEncoder(categories=cats, handle_unknown="use_encoded_value", unknown_value=-1)
    elif encoding == "target":  # cross-fitted inside fit_transform -> fold-safe within CV
        enc = TargetEncoder(categories=cats, target_type="binary", random_state=seed)
    else:
        raise ValueError(encoding)
    return ColumnTransformer([("cat", enc, cat_cols),
                              ("num", StandardScaler() if scale else "passthrough", num_cols)],
                             verbose_feature_names_out=False)


# ----------------------------------------------------------------------------- search spaces
def search_space(family, trial, encoding="onehot") -> dict:
    s = trial
    if family == "logreg":
        return {"C": s.suggest_float("C", 1e-3, 100, log=True),
                "balance": s.suggest_categorical("balance", [True, False])}
    if family in ("rf", "et"):
        return {"n_estimators": s.suggest_int("n_estimators", 200, 700, step=100),
                "max_depth": s.suggest_categorical("max_depth", [None, 12, 20, 30]),
                "min_samples_leaf": s.suggest_int("min_samples_leaf", 1, 8),
                "max_features": s.suggest_categorical("max_features", ["sqrt", 0.2, 0.4, 0.7]),
                "balance": s.suggest_categorical("balance", [True, False])}
    if family == "hgb":
        return {"max_iter": s.suggest_int("max_iter", 100, 600, step=50),
                "learning_rate": s.suggest_float("learning_rate", 0.02, 0.3, log=True),
                "max_leaf_nodes": s.suggest_int("max_leaf_nodes", 8, 96),
                "min_samples_leaf": s.suggest_int("min_samples_leaf", 3, 60),
                "l2_regularization": s.suggest_float("l2_regularization", 1e-4, 10, log=True),
                "balance": s.suggest_categorical("balance", [True, False])}
    if family == "xgb":
        return {"n_estimators": s.suggest_int("n_estimators", 100, 600, step=50),
                "learning_rate": s.suggest_float("learning_rate", 0.02, 0.3, log=True),
                "max_depth": s.suggest_int("max_depth", 3, 10),
                "min_child_weight": s.suggest_float("min_child_weight", 0.5, 10, log=True),
                "subsample": s.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": s.suggest_float("colsample_bytree", 0.3, 1.0),
                "gamma": s.suggest_float("gamma", 1e-4, 2.0, log=True),
                "reg_lambda": s.suggest_float("reg_lambda", 1e-3, 10, log=True),
                "balance": s.suggest_categorical("balance", [True, False])}
    if family in ("lgbm", "chain_lgbm", "tsireg_lgbm"):
        p = {"n_estimators": s.suggest_int("n_estimators", 100, 600, step=50),
             "learning_rate": s.suggest_float("learning_rate", 0.02, 0.3, log=True),
             "num_leaves": s.suggest_int("num_leaves", 8, 128, log=True),
             "min_child_samples": s.suggest_int("min_child_samples", 3, 60),
             "subsample": s.suggest_float("subsample", 0.5, 1.0),
             "colsample_bytree": s.suggest_float("colsample_bytree", 0.3, 1.0),
             "reg_lambda": s.suggest_float("reg_lambda", 1e-3, 10, log=True),
             "reg_alpha": s.suggest_float("reg_alpha", 1e-3, 5, log=True)}
        if family == "lgbm":
            p["balance"] = s.suggest_categorical("balance", [True, False])
            if encoding == "native":
                p["cat_smooth"] = s.suggest_float("cat_smooth", 1, 50, log=True)
                p["min_data_per_group"] = s.suggest_int("min_data_per_group", 5, 100, log=True)
        return p
    if family == "catboost":
        return {"iterations": s.suggest_int("iterations", 200, 600, step=100),
                "learning_rate": s.suggest_float("learning_rate", 0.03, 0.3, log=True),
                "depth": s.suggest_int("depth", 4, 8),
                "l2_leaf_reg": s.suggest_float("l2_leaf_reg", 0.5, 20, log=True),
                "balance": s.suggest_categorical("balance", [True, False])}
    if family == "svm":
        return {"C": s.suggest_float("C", 0.1, 300, log=True),
                "gamma": s.suggest_float("gamma", 1e-4, 0.3, log=True),
                "balance": s.suggest_categorical("balance", [True, False])}
    if family == "knn":
        return {"n_neighbors": s.suggest_int("n_neighbors", 1, 40),
                "weights": s.suggest_categorical("weights", ["uniform", "distance"]),
                "p": s.suggest_categorical("p", [1, 2])}
    if family == "mlp":
        return {"hidden": s.suggest_categorical("hidden", [128, 256, 512]),
                "n_layers": s.suggest_int("n_layers", 1, 3),
                "dropout": s.suggest_float("dropout", 0.0, 0.4),
                "lr": s.suggest_float("lr", 3e-4, 1e-2, log=True),
                "weight_decay": s.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                "epochs": s.suggest_int("epochs", 40, 160, step=20),
                "aux_weight": s.suggest_categorical("aux_weight", [0.0, 0.1, 0.3, 1.0]),
                "pos_weight": s.suggest_categorical("pos_weight", [True, False])}
    raise ValueError(family)


DEFAULTS = {
    "logreg": {"C": 1.0, "balance": True},
    "rf": {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "balance": True},
    "et": {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "balance": True},
    "hgb": {"max_iter": 300, "learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 20,
            "l2_regularization": 1e-3, "balance": True},
    "xgb": {"n_estimators": 400, "learning_rate": 0.1, "max_depth": 6, "min_child_weight": 1.0,
            "subsample": 0.9, "colsample_bytree": 0.8, "gamma": 1e-3, "reg_lambda": 1.0, "balance": True},
    "lgbm": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 10,
             "subsample": 0.9, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 1e-3, "balance": True},
    "chain_lgbm": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 10,
                   "subsample": 0.9, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 1e-3},
    "tsireg_lgbm": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 10,
                    "subsample": 0.9, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 1e-3},
    "catboost": {"iterations": 500, "learning_rate": 0.1, "depth": 6, "l2_leaf_reg": 3.0, "balance": True},
    "svm": {"C": 10.0, "gamma": 0.01, "balance": True},
    "knn": {"n_neighbors": 5, "weights": "distance", "p": 1},
    "mlp": {"hidden": 256, "n_layers": 2, "dropout": 0.1, "lr": 3e-3, "weight_decay": 1e-4,
            "epochs": 120, "aux_weight": 0.3, "pos_weight": True},
}


# ----------------------------------------------------------------------------- estimators
def _lgbm_kwargs(p, seed, n_jobs):
    q = {k: v for k, v in p.items() if k != "balance"}
    q.update(subsample_freq=1, random_state=seed, n_jobs=n_jobs, verbose=-1)
    return q


def make_estimator(family, params, pos_weight, seed, n_jobs, cat_cols=None, encoding="onehot"):
    p = dict(params)
    bal = p.pop("balance", False)
    cw = "balanced" if bal else None
    if family == "logreg":
        return LogisticRegression(C=p["C"], class_weight=cw, max_iter=3000, random_state=seed)
    if family == "rf":
        return RandomForestClassifier(**p, class_weight="balanced_subsample" if bal else None,
                                      n_jobs=n_jobs, random_state=seed)
    if family == "et":
        return ExtraTreesClassifier(**p, class_weight="balanced" if bal else None,
                                    n_jobs=n_jobs, random_state=seed)
    if family == "hgb":
        return HistGradientBoostingClassifier(**p, class_weight=cw, random_state=seed,
                                              categorical_features="from_dtype")
    if family == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(**p, scale_pos_weight=pos_weight if bal else 1.0, tree_method="hist",
                             enable_categorical=(encoding == "native"), max_cat_to_onehot=8,
                             n_jobs=n_jobs, random_state=seed, eval_metric="logloss", verbosity=0)
    if family == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**_lgbm_kwargs(p, seed, n_jobs), scale_pos_weight=pos_weight if bal else 1.0)
    if family == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(**p, auto_class_weights="Balanced" if bal else None,
                                  cat_features=cat_cols if encoding == "native" else None,
                                  # one-hot inside CatBoost for <=255 levels; CTR statistics on the
                                  # 169-level location were ~40x slower on this CPU for no CV gain
                                  one_hot_max_size=255 if encoding == "native" else None,
                                  random_seed=seed, thread_count=n_jobs, verbose=0,
                                  allow_writing_files=False)
    if family == "svm":
        return SVCScore(C=p["C"], gamma=p["gamma"], class_weight=cw, cache_size=500, random_state=seed)
    if family == "knn":
        return KNeighborsClassifier(**p, n_jobs=n_jobs)
    if family == "tsireg_lgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**_lgbm_kwargs(p, seed, n_jobs))
    raise ValueError(family)


def make_pipeline(family, params, encoding, cat_cols, num_cols, pos_weight, smote, seed, n_jobs):
    if encoding == "native" and family == "catboost":
        steps = []
    else:
        steps = [("prep", make_preprocessor(encoding, cat_cols, num_cols, family in SCALED, seed))]
    if smote:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        steps.append(("smote", SMOTE(random_state=seed, k_neighbors=5)))
        steps.append(("clf", make_estimator(family, params, pos_weight, seed, n_jobs, cat_cols, encoding)))
        return ImbPipeline(steps)
    steps.append(("clf", make_estimator(family, params, pos_weight, seed, n_jobs, cat_cols, encoding)))
    return Pipeline(steps)


TSI_SCALE = 10.0  # predicted TSI -> instability score via sigmoid(-TSI / scale)


class PerTargetCore:
    """One independent model per target (also used for TSI regression)."""

    def __init__(self, family, params, encoding, cat_cols, num_cols, smote=False, seed=42, n_jobs=4):
        self.family, self.params, self.encoding = family, params, encoding
        self.cat_cols, self.num_cols = cat_cols, num_cols
        self.smote, self.seed, self.n_jobs = smote, seed, n_jobs

    def fit_one(self, F, y, a=None, n_jobs=None):
        pos = max(int(np.sum(y)), 1)
        pw = (len(y) - pos) / pos
        pipe = make_pipeline(self.family, self.params, self.encoding, self.cat_cols, self.num_cols,
                             pw, self.smote, self.seed, self.n_jobs if n_jobs is None else n_jobs)
        pipe.fit(F, a if self.family in REGRESSION else y)
        return pipe

    def score_one(self, model, F):
        if self.family in REGRESSION:
            return 1.0 / (1.0 + np.exp(np.clip(model.predict(F) / TSI_SCALE, -50, 50)))
        return model.predict_proba(F)[:, 1]

    def fit(self, F, Y, A=None):
        from joblib import Parallel, delayed   # targets in parallel, single-threaded models
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            self.models_ = Parallel(n_jobs=max(1, self.n_jobs), backend="threading")(
                delayed(self.fit_one)(F, Y[:, j], None if A is None else A[:, j], 1) for j in range(Y.shape[1]))
        return self

    def predict_proba(self, F):
        return np.column_stack([self.score_one(m, F) for m in self.models_])

    def predict_tsi(self, F):
        return np.column_stack([m.predict(F) for m in self.models_])


class MultiCore:
    """Joint multi-label models: ClassifierChain(LightGBM) or the multi-head torch MLP."""

    def __init__(self, family, params, encoding, cat_cols, num_cols, seed=42, n_jobs=4):
        self.family, self.params, self.encoding = family, params, encoding
        self.cat_cols, self.num_cols, self.seed, self.n_jobs = cat_cols, num_cols, seed, n_jobs

    def fit(self, F, Y, A=None):
        self.prep_ = make_preprocessor(self.encoding, self.cat_cols, self.num_cols,
                                       self.family in SCALED, self.seed)
        Xt = self.prep_.fit_transform(F, Y[:, 0])
        if self.family == "chain_lgbm":
            from lightgbm import LGBMClassifier
            base = LGBMClassifier(**_lgbm_kwargs(self.params, self.seed, self.n_jobs))
            # chain order: generators from rarest to most frequent instability, ANY last
            rates = Y[:, :-1].mean(0)
            order = list(np.argsort(rates)) + [Y.shape[1] - 1]
            self.model_ = ClassifierChain(base, order=order, random_state=self.seed).fit(Xt, Y)
        else:
            from .nn import MultiHeadMLP
            self.model_ = MultiHeadMLP(**self.params, seed=self.seed, n_threads=self.n_jobs).fit(Xt, Y, A)
        return self

    def predict_proba(self, F):
        Xt = self.prep_.transform(F)
        return np.asarray(self.model_.predict_proba(Xt))


def make_core(family, params, encoding, cat_cols, num_cols, smote=False, seed=42, n_jobs=4):
    if family in MULTI:
        return MultiCore(family, params, encoding, cat_cols, num_cols, seed, n_jobs)
    return PerTargetCore(family, params, encoding, cat_cols, num_cols, smote, seed, n_jobs)


class Component:
    """Featurizer + core: raw 4-column DataFrame in, n x 10 scores out."""

    def __init__(self, name, family, params, encoding, feature_set, smote=False, seed=42, n_jobs=4):
        self.name, self.family, self.params = name, family, params
        self.encoding, self.feature_set, self.smote = encoding, feature_set, smote
        self.seed, self.n_jobs = seed, n_jobs

    def fit(self, X_raw, Y, A=None):
        from .features import TSIFeaturizer
        self.featurizer_ = TSIFeaturizer(self.feature_set).fit(X_raw)
        F = self.featurizer_.transform(X_raw)
        cat = self.featurizer_.cat_cols
        num = [c for c in F.columns if c not in cat]
        self.core_ = make_core(self.family, self.params, self.encoding, cat, num,
                               self.smote, self.seed, self.n_jobs).fit(F, Y, A)
        return self

    def predict_proba(self, X_raw):
        return self.core_.predict_proba(self.featurizer_.transform(X_raw))
