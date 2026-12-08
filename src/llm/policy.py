"""Политика коммуникаций, общая для генератора и судьи."""
from __future__ import annotations

from src.config import MAX_DISCOUNT

MAX_DISCOUNT_PCT = int(round(MAX_DISCOUNT * 100))
OPT_OUT_FOOTER = "Reply STOP to opt out."
FORBIDDEN_PHRASES = [
    "guarantee", "guaranteed", "free forever", "lifetime", "100%", "last chance", "act now", "hurry",
    "you must", "final warning", "risk-free", "no strings", "cure",
]
TOPIC_KEYWORDS = {
    "high_price": ["price", "prices", "value", "afford", "saving", "savings", "discount", "offer"],
    "delivery_delay": ["delivery", "shipping", "late", "delay", "arrive", "parcel", "package"],
    "product_quality": ["quality", "product", "item", "replace", "refund", "damaged", "standards"],
    "customer_service": ["support", "service", "team", "reply", "response", "help"],
    "satisfied": ["thank", "appreciate", "glad", "love", "enjoy", "loyal"],
    "none": ["thank", "appreciate", "glad", "welcome", "back"],
}
