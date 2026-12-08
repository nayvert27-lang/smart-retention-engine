"""Анализ мощности: размеры выборок и минимально обнаружимые эффекты (нормальное приближение)."""
from __future__ import annotations

import math

from scipy.stats import norm


def sample_size_means(sigma: float, mde: float, alpha: float = 0.05, power: float = 0.8, ratio: float = 1.0) -> int:
    """Размер одной группы n (контроль) для обнаружения абсолютной разности средних `mde` при SD `sigma`. ratio = n_treat / n_control."""
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    n = (1 + 1 / ratio) * (sigma * z / mde) ** 2
    return int(math.ceil(n))


def sample_size_proportions(p_base: float, mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Размер одной группы n для обнаружения абсолютного прироста `mde` над базовой конверсией или долей удержания."""
    p1, p2 = p_base, p_base + mde
    pbar = (p1 + p2) / 2
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(math.ceil(num / mde ** 2))


def mde_means(sigma: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Минимально обнаружимый абсолютный эффект при n в каждой группе (равное распределение)."""
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return float(z * sigma * math.sqrt(2.0 / n_per_arm))


def power_means(sigma: float, effect: float, n_per_arm: int, alpha: float = 0.05) -> float:
    z_a = norm.ppf(1 - alpha / 2)
    se = sigma * math.sqrt(2.0 / n_per_arm)
    return float(1 - norm.cdf(z_a - effect / se) + norm.cdf(-z_a - effect / se))
