from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    customer_id: Optional[int] = Field(None, description="Known customer id; features are looked up in the SQL feature store.")
    features: Optional[Dict[str, Any]] = Field(None, description="Feature overrides, or the full feature set for a new customer "
                                                                "(e.g. recency_days, frequency, monetary, avg_order_value, ...).")
    review_text: Optional[str] = Field(None, description="Latest review / support ticket text.")

    model_config = {"json_schema_extra": {"example": {"customer_id": 42, "review_text": "my order arrived two weeks late and the price is too high"}}}


class NLPSignals(BaseModel):
    complaint_topic: str
    sentiment_score: Optional[float]


class PredictResponse(BaseModel):
    customer_id: Optional[int]
    churn_probability: float
    churn_risk: str
    uplift_score: float
    segment: str
    recommended_action: str
    discount_pct: int
    expected_incremental_profit: float
    nlp: NLPSignals
    message: Optional[str]
    message_source: str
    model_version: str
