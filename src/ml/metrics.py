"""Метрики оценки uplift: кривая Qini / AUC, uplift@k."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def qini_curve(y: np.ndarray, t: np.ndarray, score: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Накопленные инкрементальные положительные исходы при воздействии на топ-k по `score`.

    Q(k) = Y_T(k) - Y_C(k) * N_T(k) / N_C(k)   (Radcliffe), x = доля охваченной популяции.
    Возвращает (x, q), где q выражено в инкрементальных удержанных клиентах на одного клиента популяции.
    """
    order = np.argsort(-score, kind="mergesort")
    y, t = np.asarray(y)[order], np.asarray(t)[order]
    n = len(y)
    yt, yc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    q = yt - yc * np.divide(nt, nc, out=np.zeros(n), where=nc > 0)
    x = np.arange(1, n + 1) / n
    return np.r_[0.0, x], np.r_[0.0, q / n]


def qini_auc(y: np.ndarray, t: np.ndarray, score: np.ndarray) -> float:
    """Площадь между кривой Qini и диагональю случайного таргетинга (больше — лучше)."""
    x, q = qini_curve(y, t, score)
    random_line = x * q[-1]
    return float(np.trapz(q - random_line, x))


def uplift_at_k(y: np.ndarray, t: np.ndarray, score: np.ndarray, k: float = 0.3) -> float:
    """Наблюдаемая разность исходов «воздействие минус контроль» внутри топ-k по оценке."""
    n_top = max(2, int(len(y) * k))
    idx = np.argsort(-score, kind="mergesort")[:n_top]
    y, t = np.asarray(y)[idx], np.asarray(t)[idx]
    if t.sum() == 0 or (1 - t).sum() == 0:
        return float("nan")
    return float(y[t == 1].mean() - y[t == 0].mean())
