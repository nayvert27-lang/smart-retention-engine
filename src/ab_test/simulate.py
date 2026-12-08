"""Эксперименты Монте-Карло на холдауте: ошибка I рода (A/A) и мощность с CUPED и без него."""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd

from src.ab_test.cuped import cuped_adjust
from src.ab_test.power import mde_means, sample_size_means


def _fast_welch_p(a: np.ndarray, b: np.ndarray) -> float:
    from scipy import stats
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


def power_simulation(
    y: np.ndarray, x_pre: np.ndarray, treat: np.ndarray, sample_sizes: Sequence[int] = (500, 1000, 2000, 3500),
    n_sims: int = 300, alpha: float = 0.05, seed: int = 0,
) -> pd.DataFrame:
    """Многократно берёт подвыборки по n клиентов на группу из реального RCT-холдаута и проверяет наличие эффекта.

    * `power_*`: доля подвыборок с p < alpha (реальный эффект промо присутствует)
    * `fpr_*`  : то же, но метки воздействия перемешаны внутри контроля -> A/A-тест (должно быть ~alpha)
    """
    rng = np.random.default_rng(seed)
    y, x_pre, treat = np.asarray(y, float), np.asarray(x_pre, float), np.asarray(treat)
    it, ic = np.where(treat == 1)[0], np.where(treat == 0)[0]
    rows = []
    for n in sample_sizes:
        n = min(n, len(it), len(ic) // 2)
        rej = {"naive": 0, "cuped": 0, "aa_naive": 0, "aa_cuped": 0}
        var_red = []
        for _ in range(n_sims):
            st, sc = rng.choice(it, n, replace=False), rng.choice(ic, n, replace=False)
            idx = np.r_[st, sc]
            yy, xx, tt = y[idx], x_pre[idx], np.r_[np.ones(n), np.zeros(n)]
            ya, _ = cuped_adjust(yy, xx)
            rej["naive"] += _fast_welch_p(yy[tt == 1], yy[tt == 0]) < alpha
            rej["cuped"] += _fast_welch_p(ya[tt == 1], ya[tt == 0]) < alpha
            var_red.append(1 - ya.var(ddof=1) / yy.var(ddof=1))
            # A/A: берём 2n различных контрольных клиентов и случайно делим их
            aa = rng.choice(ic, 2 * n, replace=False)
            yy, xx = y[aa], x_pre[aa]
            ya, _ = cuped_adjust(yy, xx)
            rej["aa_naive"] += _fast_welch_p(yy[:n], yy[n:]) < alpha
            rej["aa_cuped"] += _fast_welch_p(ya[:n], ya[n:]) < alpha
        rows.append({
            "n_per_arm": n, "power_naive": rej["naive"] / n_sims, "power_cuped": rej["cuped"] / n_sims,
            "fpr_naive": rej["aa_naive"] / n_sims, "fpr_cuped": rej["aa_cuped"] / n_sims,
            "variance_reduction": float(np.mean(var_red)),
        })
    return pd.DataFrame(rows)


def design_summary(y: np.ndarray, x_pre: np.ndarray, treat: np.ndarray, vr: float) -> Dict[str, float]:
    """Числа для анализа мощности по метрике выручки: наивная и сниженная с помощью CUPED дисперсия."""
    y, treat = np.asarray(y, float), np.asarray(treat)
    sigma = float(np.std(y[treat == 0], ddof=1))
    effect = float(y[treat == 1].mean() - y[treat == 0].mean())
    mde_target = 0.03 * float(y[treat == 0].mean())  # относительный прирост 3%
    return {
        "sigma": sigma, "observed_effect": effect, "target_mde_abs": mde_target,
        "n_per_arm_naive": sample_size_means(sigma, mde_target),
        "n_per_arm_cuped": sample_size_means(sigma * np.sqrt(1 - vr), mde_target),
        "mde_naive_at_5000": mde_means(sigma, 5000), "mde_cuped_at_5000": mde_means(sigma * np.sqrt(1 - vr), 5000),
    }
