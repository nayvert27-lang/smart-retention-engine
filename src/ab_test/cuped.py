"""Снижение дисперсии CUPED (Deng et al., 2013) и вспомогательные функции вывода."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy import stats


def cuped_adjust(y: np.ndarray, x: np.ndarray, theta: Optional[float] = None) -> tuple:
    """Y_cuped = Y - theta * (X - mean(X)),  theta = Cov(Y, X) / Var(X) (по обеим группам вместе)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    if theta is None:
        theta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    return y - theta * (x - x.mean()), float(theta)


def welch_test(y_t: np.ndarray, y_c: np.ndarray) -> Dict[str, float]:
    t, p = stats.ttest_ind(y_t, y_c, equal_var=False)
    diff = float(np.mean(y_t) - np.mean(y_c))
    vt, vc = np.var(y_t, ddof=1) / len(y_t), np.var(y_c, ddof=1) / len(y_c)
    se = float(np.sqrt(vt + vc))
    df = (vt + vc) ** 2 / (vt ** 2 / (len(y_t) - 1) + vc ** 2 / (len(y_c) - 1))
    crit = stats.t.ppf(0.975, df)
    return {"diff": diff, "se": se, "t": float(t), "p_value": float(p), "ci_low": diff - crit * se, "ci_high": diff + crit * se}


def bootstrap_ci(y_t: np.ndarray, y_c: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """Перцентильный bootstrap-доверительный интервал для разности средних."""
    rng = np.random.default_rng(seed)
    mt = rng.choice(y_t, (n_boot, len(y_t)), replace=True).mean(axis=1)
    mc = rng.choice(y_c, (n_boot, len(y_c)), replace=True).mean(axis=1)
    d = mt - mc
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(np.mean(y_t) - np.mean(y_c)), "ci_low": float(lo), "ci_high": float(hi)}


@dataclass
class ExperimentResult:
    naive: Dict[str, float]
    cuped: Dict[str, float]
    theta: float
    corr: float
    variance_reduction: float
    bootstrap_naive: Dict[str, float]
    bootstrap_cuped: Dict[str, float]

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def analyze_experiment(y: np.ndarray, x_pre: np.ndarray, treat: np.ndarray, n_boot: int = 1000, seed: int = 0) -> ExperimentResult:
    """Полный анализ рандомизированного эксперимента: наивный Welch и Welch с поправкой CUPED + bootstrap-интервалы."""
    y, x_pre, treat = np.asarray(y, float), np.asarray(x_pre, float), np.asarray(treat)
    y_adj, theta = cuped_adjust(y, x_pre)
    naive = welch_test(y[treat == 1], y[treat == 0])
    adj = welch_test(y_adj[treat == 1], y_adj[treat == 0])
    return ExperimentResult(
        naive=naive, cuped=adj, theta=theta, corr=float(np.corrcoef(y, x_pre)[0, 1]),
        variance_reduction=float(1 - np.var(y_adj, ddof=1) / np.var(y, ddof=1)),
        bootstrap_naive=bootstrap_ci(y[treat == 1], y[treat == 0], n_boot, seed=seed),
        bootstrap_cuped=bootstrap_ci(y_adj[treat == 1], y_adj[treat == 0], n_boot, seed=seed),
    )
