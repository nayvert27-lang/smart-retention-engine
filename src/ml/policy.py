"""Сегментация клиентов и выбор уровня скидки."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.config import (CHURN_LOST_CAUSE, COMM_COST, DISCOUNT_ELASTICITY, DISCOUNT_TIERS, EXPECTED_ORDERS_POST,
                        GROSS_MARGIN, MAX_DISCOUNT, PROMO_DISCOUNT, PROMO_REDEMPTION_RATE, UPLIFT_PERSUADABLE, UPLIFT_SLEEPING_DOG)

SEGMENTS = ["persuadable", "sure_thing", "lost_cause", "sleeping_dog"]


def assign_segments(uplift: np.ndarray, churn_prob: np.ndarray) -> np.ndarray:
    """Классические uplift-квадранты по (прогнозируемому uplift, базовой вероятности оттока)."""
    uplift, churn_prob = np.asarray(uplift), np.asarray(churn_prob)
    seg = np.where(churn_prob >= CHURN_LOST_CAUSE, "lost_cause", "sure_thing").astype(object)
    seg[uplift >= UPLIFT_PERSUADABLE] = "persuadable"
    seg[uplift <= UPLIFT_SLEEPING_DOG] = "sleeping_dog"
    return seg


def choose_discount_tier(
    uplift: np.ndarray, p_retain_control: np.ndarray, avg_order_value: np.ndarray, segment: np.ndarray,
    tiers: Sequence[float] = DISCOUNT_TIERS,
) -> pd.DataFrame:
    """Выбирает для каждого клиента уровень скидки, максимизирующий прибыль.

    Допущение (описано в README): в RCT проверялась одна скидка 15%, поэтому uplift при других глубинах
    экстраполируется как uplift(d) = uplift(15%) * (d / 15%) ** elasticity. Ожидаемая инкрементальная прибыль уровня d:
        V * uplift(d) * margin - P(retain | treated, d) * redemption * d * AOV - comm_cost,   V = AOV * expected orders
    (одноразовый купон, который использует доля удержанных клиентов в одном заказе).
    Допустимы только persuadables; лимит политики MAX_DISCOUNT соблюдается.
    """
    uplift, p0 = np.asarray(uplift, float), np.asarray(p_retain_control, float)
    value = np.asarray(avg_order_value, float) * EXPECTED_ORDERS_POST
    best_tier = np.zeros(len(uplift))
    best_profit = np.zeros(len(uplift))
    for d in tiers:
        if d <= 0 or d > MAX_DISCOUNT + 1e-9:
            continue
        u_d = uplift * (d / PROMO_DISCOUNT) ** DISCOUNT_ELASTICITY
        profit = (value * u_d * GROSS_MARGIN
                  - np.clip(p0 + u_d, 0, 1) * PROMO_REDEMPTION_RATE * d * (value / EXPECTED_ORDERS_POST)) - COMM_COST
        better = profit > best_profit
        best_tier[better], best_profit[better] = d, profit[better]
    eligible = np.asarray(segment) == "persuadable"
    best_tier = np.where(eligible, best_tier, 0.0)
    best_profit = np.where(eligible, best_profit, 0.0)
    return pd.DataFrame({"discount_tier": best_tier, "expected_profit": best_profit})


def resolve_action(segment: str, discount: float):
    """Сопоставляет (сегмент, выбранный уровень) с (сегментом для коммуникаций, меткой действия).

    Persuadable, для которого ни один уровень скидки не прибылен, получает бесплатное лояльное напоминание вместо оффера.
    """
    if segment == "persuadable" and discount > 0:
        return "persuadable", f"send_discount_{int(round(discount * 100))}pct"
    if segment in ("persuadable", "sure_thing"):
        return "sure_thing", "loyalty_nudge_no_discount"
    if segment == "lost_cause":
        return "lost_cause", "low_cost_winback_no_discount"
    return "sleeping_dog", "do_not_contact"
