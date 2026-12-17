"""ML models: runtime/memory prediction, failure root-cause classification, anomaly detection."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error, precision_score,
                             r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RTL_COLS = ["n_files", "code_lines", "code_kb", "n_modules", "n_always", "n_assign", "n_case",
            "n_reg_decl", "n_for", "n_mult", "n_param", "bit_mass"]
KNOB_NUM = ["abc_delay", "opt_full"]
KNOB_CAT = ["recipe", "mapping"]


# ---------------------------------------------------------------- runtime / resource prediction
def _prep(df: pd.DataFrame) -> pd.DataFrame:
    X = df[RTL_COLS + KNOB_NUM + KNOB_CAT].copy()
    X["abc_delay"] = X["abc_delay"].fillna(0)
    return X


def _regressors() -> dict:
    num = RTL_COLS + KNOB_NUM
    pre = ColumnTransformer([
        ("num", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), KNOB_CAT),
    ])
    return {
        "ridge": Pipeline([("pre", pre), ("m", Ridge(alpha=1.0))]),
        "random_forest": Pipeline([("pre", pre), ("m", RandomForestRegressor(300, min_samples_leaf=2, random_state=0))]),
        "gradient_boosting": Pipeline([("pre", pre), ("m", GradientBoostingRegressor(random_state=0))]),
    }


def _baseline_predict(train: pd.DataFrame, ytr: np.ndarray, test: pd.DataFrame) -> np.ndarray:
    """Naive baseline: median of the target for the same recipe+mapping in the training data."""
    key_tr = train["recipe"] + "|" + train["mapping"]
    med = pd.Series(ytr, index=train.index).groupby(key_tr).median()
    key_te = test["recipe"] + "|" + test["mapping"]
    return key_te.map(med).fillna(np.median(ytr)).to_numpy()


def _scores(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> dict:
    yt, yp = np.expm1(y_true_log), np.expm1(y_pred_log)
    return {
        "mae": float(mean_absolute_error(yt, yp)),
        "median_ape_pct": float(np.median(np.abs(yp - yt) / yt) * 100),
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
    }


def evaluate_regression(df: pd.DataFrame, target: str) -> tuple[dict, pd.DataFrame]:
    """Cross-validate baseline vs models on log(target).

    Two splits: 'seen_designs' (shuffled 5-fold) and 'unseen_design' (leave-one-design-out),
    the second being the honest test of predicting a brand-new design.
    """
    X, y, groups = _prep(df), np.log1p(df[target].to_numpy()), df["design"].to_numpy()
    splits = {
        "seen_designs": KFold(5, shuffle=True, random_state=0).split(X),
        "unseen_design": GroupKFold(n_splits=df["design"].nunique()).split(X, y, groups),
    }
    results, oof_rows = {}, []
    for split_name, split in splits.items():
        preds = {k: np.zeros(len(y)) for k in ["baseline", *_regressors()]}
        for tr, te in split:
            preds["baseline"][te] = _baseline_predict(X.iloc[tr], y[tr], X.iloc[te])
            for name, model in _regressors().items():
                model.fit(X.iloc[tr], y[tr])
                preds[name][te] = model.predict(X.iloc[te])
        results[split_name] = {k: _scores(y, p) for k, p in preds.items()}
        for k, p in preds.items():
            oof_rows.append(pd.DataFrame({"run_id": df["run_id"].values, "design": groups, "split": split_name,
                                          "model": k, "actual": np.expm1(y), "predicted": np.expm1(p)}))
    return results, pd.concat(oof_rows, ignore_index=True)


def fit_regressor(df: pd.DataFrame, target: str, name: str = "gradient_boosting") -> Pipeline:
    model = _regressors()[name]
    model.fit(_prep(df), np.log1p(df[target].to_numpy()))
    return model


def feature_importance(model: Pipeline) -> pd.Series:
    names = model.named_steps["pre"].get_feature_names_out()
    imp = model.named_steps["m"].feature_importances_
    return pd.Series(imp, index=[n.split("__", 1)[1] for n in names]).sort_values(ascending=False)


# ---------------------------------------------------------------- failure root-cause classification
RULES = [
    ("timeout", r"^$"),  # killed runs often leave an empty or truncated log; handled below
    ("bad_option", r"Command syntax error"),
    ("bad_liberty", r"Can't open liberty file|liberty"),
    ("missing_source", r"Can't open input file|is not part of the design|not found or is a directory"),
    ("wrong_top", r"Module `\\?\w+' not found"),
    ("syntax_error", r"syntax error"),
    ("tool_crash", r"Assert"),
]


def rule_classify(tail: str, status: str) -> str:
    """Hand-written regex baseline an engineer would start with."""
    if status == "ok":
        return "none"
    if status == "timeout":
        return "timeout"
    for label, pat in RULES[1:]:
        if re.search(pat, tail or "", re.M):
            return label
    return "unknown"


def _clean_text(s: str) -> str:
    s = re.sub(r"\d+", " ", s or "")
    return re.sub(r"[`'\\/._=:-]", " ", s)


def make_classifier() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=_clean_text, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("lr", LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced")),
    ])


def _clf_text(df: pd.DataFrame) -> pd.Series:
    # status is known to the scheduler (exit code / kill), so it is a fair input alongside the log text
    return "STATUS_" + df["status"] + " " + df["log_tail"].fillna("")


def evaluate_classifier(df: pd.DataFrame) -> dict:
    X, y, groups = _clf_text(df), df["label"].to_numpy(), df["design"].to_numpy()
    out = {"labels": sorted(set(y))}
    rule_pred = np.array([rule_classify(t, s) for t, s in zip(df["log_tail"], df["status"])])
    out["rules"] = {"macro_f1": float(f1_score(y, rule_pred, average="macro")),
                    "accuracy": float((rule_pred == y).mean())}
    for split_name, cv in {"stratified_5fold": StratifiedKFold(5, shuffle=True, random_state=0),
                           "unseen_design": GroupKFold(df["design"].nunique())}.items():
        pred = np.empty(len(y), dtype=object)
        split = cv.split(X, y) if split_name.startswith("strat") else cv.split(X, y, groups)
        for tr, te in split:
            m = make_classifier().fit(X.iloc[tr], y[tr])
            pred[te] = m.predict(X.iloc[te])
        out[split_name] = {"macro_f1": float(f1_score(y, pred, average="macro")),
                           "accuracy": float((pred == y).mean()),
                           "confusion": confusion_matrix(y, pred, labels=out["labels"]).tolist()}
    return out


def fit_classifier(df: pd.DataFrame) -> Pipeline:
    return make_classifier().fit(_clf_text(df), df["label"].to_numpy())


def top_terms(model: Pipeline, k: int = 5) -> dict[str, list[str]]:
    vocab = np.array(model.named_steps["tfidf"].get_feature_names_out())
    lr = model.named_steps["lr"]
    return {c: vocab[np.argsort(lr.coef_[i])[::-1][:k]].tolist() for i, c in enumerate(lr.classes_)}


# ---------------------------------------------------------------- anomaly detection
def predict_runtime(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    return np.expm1(model.predict(_prep(df)))


def anomaly_features(df: pd.DataFrame, predicted_wall: np.ndarray) -> pd.DataFrame:
    """Health features per run. predicted_wall must be out-of-sample for every run."""
    pred = np.asarray(predicted_wall)
    out = pd.DataFrame(index=df.index)
    out["runtime_residual"] = np.log(df["wall_s"] / pred)
    out["cpu_efficiency"] = df["cpu_s"] / df["wall_s"]
    out["warning_rate"] = df["n_warnings"] / (df["log_lines"] + 1) * 1000
    return out


def detect_anomalies(feats: pd.DataFrame, reference: np.ndarray | None = None,
                     contamination: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Isolation Forest on run-health features. Returns (is_anomaly, anomaly_score).

    `reference` marks a known-good window of past runs to fit on (novelty detection, as a
    flow-monitoring service would); every run is then scored against it.
    """
    ref = np.ones(len(feats), bool) if reference is None else np.asarray(reference)
    scaler = StandardScaler().fit(feats[ref])
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=0).fit(scaler.transform(feats[ref]))
    Z = scaler.transform(feats)
    return iso.predict(Z) == -1, -iso.score_samples(Z)


def evaluate_anomalies(truth: np.ndarray, flagged: np.ndarray, score: np.ndarray, residual: np.ndarray) -> dict:
    thr = residual > residual.mean() + 2 * residual.std()  # simple z-score baseline
    return {
        "isolation_forest": {"precision": float(precision_score(truth, flagged)), "recall": float(recall_score(truth, flagged)),
                             "roc_auc": float(roc_auc_score(truth, score))},
        "zscore_baseline": {"precision": float(precision_score(truth, thr, zero_division=0)),
                            "recall": float(recall_score(truth, thr))},
        "n_runs": int(len(truth)), "n_true_anomalies": int(truth.sum()),
    }
