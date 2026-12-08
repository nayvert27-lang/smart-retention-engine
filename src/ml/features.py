"""Собирает матрицу для моделей: транзакционные признаки из SQL + NLP-сигналы."""
from __future__ import annotations

from typing import List

import pandas as pd

from src.config import COMPLAINT_CATEGORIES, NLP_EMBEDDING_COMPONENTS

SQL_NUMERIC = [
    "age", "tenure_days", "recency_days", "frequency", "monetary", "avg_order_value", "order_value_std",
    "first_order_days_ago", "n_categories", "orders_7d", "orders_30d", "orders_90d", "orders_prev_90d",
    "spend_30d", "spend_90d", "spend_prev_90d", "velocity_7_30", "velocity_30_90", "order_trend_90",
    "spend_trend_90", "avg_gap_days", "recency_gap_ratio", "discount_order_share", "discount_spend_share",
    "avg_discount_depth", "discount_aov_ratio", "campaigns_received", "campaigns_responded",
    "promo_response_rate", "has_review", "review_days_ago",
]
SQL_CATEGORICAL = ["region", "channel"]
NLP_NUMERIC_BASE = ["nlp_sentiment"] + [f"nlp_p_{c}" for c in COMPLAINT_CATEGORIES]
NLP_CATEGORICAL = ["nlp_category"]


def nlp_numeric_cols(n_emb: int = NLP_EMBEDDING_COMPONENTS) -> List[str]:
    return NLP_NUMERIC_BASE + [f"nlp_emb_{i}" for i in range(n_emb)]


def feature_columns(n_emb: int = NLP_EMBEDDING_COMPONENTS, use_nlp: bool = True) -> List[str]:
    cols = SQL_NUMERIC + SQL_CATEGORICAL
    if use_nlp:
        cols = cols + nlp_numeric_cols(n_emb) + NLP_CATEGORICAL
    return cols


def categorical_columns(use_nlp: bool = True) -> List[str]:
    return SQL_CATEGORICAL + (NLP_CATEGORICAL if use_nlp else [])


def assemble(features: pd.DataFrame, nlp: pd.DataFrame, reducer, n_emb: int = NLP_EMBEDDING_COMPONENTS) -> pd.DataFrame:
    """Объединяет SQL-признаки с выходами NLP (построчно согласованными) и возвращает матрицу для CatBoost."""
    nlp = nlp.reset_index(drop=True)
    x = features.reset_index(drop=True).copy()
    for c in SQL_NUMERIC:
        if c not in x.columns:
            x[c] = float("nan")
    for c in SQL_CATEGORICAL:
        if c not in x.columns:
            x[c] = "unknown"
    red = reducer.transform(nlp).reset_index(drop=True)
    parts = [x[SQL_NUMERIC + SQL_CATEGORICAL], nlp[NLP_NUMERIC_BASE], red, nlp[NLP_CATEGORICAL]]
    out = pd.concat(parts, axis=1)
    out = out[feature_columns(n_emb)]
    for c in categorical_columns():
        out[c] = out[c].fillna("unknown").astype(str)
    return out
