"""Конвейер инференса для API: NLP -> отток -> uplift -> сегмент -> уровень скидки -> сообщение."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.config import MODELS_DIR
from src.llm.generator import OfferContext, generate_message
from src.ml.features import assemble
from src.ml.policy import assign_segments, choose_discount_tier, resolve_action
from src.ml.uplift import LEARNERS
from src.nlp.model import NLPAnalyzer
from src.nlp.reducer import EmbeddingReducer


class CustomerNotFound(KeyError):
    pass


class RetentionPipeline:
    def __init__(self, models_dir: Path = MODELS_DIR):
        d = Path(models_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        self.nlp = NLPAnalyzer.load(d / "nlp")
        self.reducer = EmbeddingReducer.load(d / "reducer.joblib")
        self.churn = CatBoostClassifier()
        self.churn.load_model(str(d / "churn.cbm"))
        name = self.meta["uplift_learner"]
        self.uplift_name = name
        self.uplift = LEARNERS[name].load(d / "uplift" / name, self.meta["categorical_columns"])
        store = pd.read_parquet(d / "feature_store.parquet")
        self.store = store.set_index("customer_id", drop=False)
        self.model_version = f"{name}+catboost-churn+bert-tiny"

    def _build_row(self, customer_id: Optional[int], features: Optional[Dict[str, Any]], review_text: Optional[str]) -> Dict[str, Any]:
        row: Dict[str, Any] = {}
        if customer_id is not None:
            if customer_id not in self.store.index:
                if not features:
                    raise CustomerNotFound(customer_id)
            else:
                row.update(self.store.loc[customer_id].to_dict())
        if features:
            row.update(features)
        if not row:
            raise ValueError("provide a known customer_id or a features dict")
        if review_text is not None and review_text.strip():
            row["review_text"] = review_text
            row.setdefault("has_review", 1)
            row["has_review"] = 1
            if not features or "review_days_ago" not in features:
                row["review_days_ago"] = 0
        return row

    def predict(self, customer_id: Optional[int] = None, features: Optional[Dict[str, Any]] = None,
                review_text: Optional[str] = None, use_llm: Optional[bool] = None) -> Dict[str, Any]:
        row = self._build_row(customer_id, features, review_text)
        df = pd.DataFrame([row])
        text = row.get("review_text")
        nlp = self.nlp.analyze([text if isinstance(text, str) else None])
        x = assemble(df, nlp, self.reducer, self.meta["n_emb"])
        churn_p = float(self.churn.predict_proba(x)[0, 1])
        u = self.uplift.predict(x)
        uplift = float(u["uplift"].iloc[0])
        seg = str(assign_segments(np.array([uplift]), np.array([churn_p]))[0])
        aov = float(df.get("avg_order_value", pd.Series([np.nan])).iloc[0])
        aov = 50.0 if np.isnan(aov) else aov
        tier = choose_discount_tier(np.array([uplift]), np.array([1 - churn_p]), np.array([aov]), np.array([seg]))
        discount = float(tier.discount_tier.iloc[0])

        msg_segment, action = resolve_action(seg, discount)
        topic = str(nlp["nlp_category"].iloc[0])
        first = row.get("first_name") if isinstance(row.get("first_name"), str) else "there"
        cid = int(customer_id) if customer_id is not None else 0
        msg = generate_message(OfferContext(cid, msg_segment, discount, topic, first), use_llm=use_llm)
        sent = nlp["nlp_sentiment"].iloc[0]
        return {
            "customer_id": customer_id,
            "churn_probability": round(churn_p, 4),
            "churn_risk": "high" if churn_p >= self.meta["f1_threshold"] else "low",
            "uplift_score": round(uplift, 4),
            "segment": seg,
            "recommended_action": action,
            "discount_pct": int(round(discount * 100)),
            "expected_incremental_profit": round(float(tier.expected_profit.iloc[0]), 2),
            "nlp": {"complaint_topic": topic, "sentiment_score": None if pd.isna(sent) else round(float(sent), 3)},
            "message": msg.text,
            "message_source": msg.source,
            "model_version": self.model_version,
        }
