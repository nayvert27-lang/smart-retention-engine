"""Симуляция чистой инкрементальной прибыли на RCT-холдауте.

Для целевого множества S прибыль от отправки предложения PROMO_DISCOUNT оценивается *без каких-либо модельных
допущений* по рандомизированному эксперименту: сравниваются клиенты с воздействием и контрольные внутри S.

  Купон одноразовый: его использует доля `PROMO_REDEMPTION_RATE` удержанных клиентов из группы воздействия, в одном заказе
  (выручка / EXPECTED_ORDERS_POST).
  contribution(treated)  = revenue * margin - discount * redemption * revenue / orders - comm_cost
  contribution(control)  = revenue * margin
  incremental profit(S)  = |S| * (mean contribution_treated - mean contribution_control)
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.config import COMM_COST, EXPECTED_ORDERS_POST, GROSS_MARGIN, PROMO_DISCOUNT, PROMO_REDEMPTION_RATE


def incremental_profit(revenue: np.ndarray, treat: np.ndarray, mask: np.ndarray,
                       margin: float = GROSS_MARGIN, discount: float = PROMO_DISCOUNT, comm_cost: float = COMM_COST) -> Dict[str, float]:
    revenue, treat, mask = np.asarray(revenue, float), np.asarray(treat), np.asarray(mask, bool)
    rt, rc = revenue[mask & (treat == 1)], revenue[mask & (treat == 0)]
    if len(rt) == 0 or len(rc) == 0:
        return {"n": int(mask.sum()), "profit": 0.0, "incremental_revenue": 0.0, "discount_cost": 0.0, "comm_cost": 0.0}
    n = int(mask.sum())
    inc_rev = n * (rt.mean() - rc.mean())
    disc_cost = n * discount * PROMO_REDEMPTION_RATE * rt.mean() / EXPECTED_ORDERS_POST
    comm = n * comm_cost
    profit = inc_rev * margin - disc_cost - comm
    return {"n": n, "profit": float(profit), "incremental_revenue": float(inc_rev),
            "discount_cost": float(disc_cost), "comm_cost": float(comm)}


def profit_curve(revenue, treat, score, fractions: Optional[np.ndarray] = None) -> pd.DataFrame:
    fractions = np.linspace(0.05, 1.0, 20) if fractions is None else fractions
    order = np.argsort(-np.asarray(score), kind="mergesort")
    rows = []
    for f in fractions:
        mask = np.zeros(len(order), bool)
        mask[order[: int(round(f * len(order)))]] = True
        rows.append({"fraction": float(f), **incremental_profit(revenue, treat, mask)})
    return pd.DataFrame(rows)


def compare_strategies(revenue, treat, scores: Dict[str, np.ndarray], seed: int = 0, n_random: int = 50) -> Dict[str, pd.DataFrame]:
    """Кривые прибыли по стратегиям. Случайный таргетинг усредняется по множеству случайных порядков."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, s in scores.items():
        out[name] = profit_curve(revenue, treat, s)
    rand = [profit_curve(revenue, treat, rng.random(len(revenue))) for _ in range(n_random)]
    out["random"] = pd.concat(rand).groupby("fraction", as_index=False).mean(numeric_only=True)
    return out
