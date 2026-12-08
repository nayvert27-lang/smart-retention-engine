"""Модель оттока: CatBoost со стратифицированной K-fold кросс-валидацией (ROC-AUC, PR-AUC, F1)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import SEED

DEFAULT_PARAMS = dict(iterations=400, depth=6, learning_rate=0.05, l2_leaf_reg=5, eval_metric="AUC",
                      random_seed=SEED, verbose=0, thread_count=-1)


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


def cross_validate_churn(
    x: pd.DataFrame, y: np.ndarray, cat_cols: List[str], n_splits: int = 5, params: Dict = None
) -> Dict:
    params = {**DEFAULT_PARAMS, **(params or {})}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y))
    folds = []
    for k, (tr, va) in enumerate(skf.split(x, y)):
        m = CatBoostClassifier(**params, cat_features=cat_cols)
        m.fit(x.iloc[tr], y[tr], eval_set=(x.iloc[va], y[va]), early_stopping_rounds=50)
        p = m.predict_proba(x.iloc[va])[:, 1]
        oof[va] = p
        folds.append({"fold": k, "roc_auc": roc_auc_score(y[va], p), "pr_auc": average_precision_score(y[va], p)})
    thr, f1 = best_f1_threshold(y, oof)
    return {
        "folds": folds,
        "roc_auc_mean": float(np.mean([f["roc_auc"] for f in folds])),
        "roc_auc_std": float(np.std([f["roc_auc"] for f in folds])),
        "pr_auc_mean": float(np.mean([f["pr_auc"] for f in folds])),
        "pr_auc_std": float(np.std([f["pr_auc"] for f in folds])),
        "oof_f1": f1, "f1_threshold": thr,
    }


def fit_churn(x: pd.DataFrame, y: np.ndarray, cat_cols: List[str], params: Dict = None) -> CatBoostClassifier:
    params = {**DEFAULT_PARAMS, **(params or {})}
    m = CatBoostClassifier(**params, cat_features=cat_cols)
    m.fit(x, y)
    return m


def evaluate_churn(model: CatBoostClassifier, x: pd.DataFrame, y: np.ndarray, threshold: float) -> Dict[str, float]:
    p = model.predict_proba(x)[:, 1]
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "f1": float(f1_score(y, (p >= threshold).astype(int))),
        "base_rate": float(np.mean(y)),
    }
