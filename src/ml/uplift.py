"""Мета-обучающиеся для оценки uplift (гетерогенного эффекта воздействия) на CatBoost.

Соглашение об исходе: y = 1 означает, что клиент УДЕРЖАН. Uplift = P(retain | treated) - P(retain | control),
то есть снижение вероятности оттока, вызванное промо.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor

from src.config import SEED

CLF = dict(iterations=300, depth=5, learning_rate=0.05, l2_leaf_reg=8, random_seed=SEED, verbose=0, thread_count=-1)
REG = dict(iterations=250, depth=5, learning_rate=0.05, l2_leaf_reg=8, random_seed=SEED, verbose=0, thread_count=-1)


def _clf(cat_cols):
    return CatBoostClassifier(**CLF, cat_features=cat_cols)


def _reg(cat_cols):
    return CatBoostRegressor(**REG, cat_features=cat_cols)


class TLearner:
    """Две отдельные модели исхода; uplift = mu1(x) - mu0(x)."""
    name = "t_learner"

    def __init__(self, cat_cols: List[str]):
        self.cat_cols = cat_cols
        self.m0, self.m1 = _clf(cat_cols), _clf(cat_cols)

    def fit(self, x: pd.DataFrame, y: np.ndarray, t: np.ndarray) -> "TLearner":
        self.m0.fit(x[t == 0], y[t == 0])
        self.m1.fit(x[t == 1], y[t == 1])
        return self

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        mu0, mu1 = self.m0.predict_proba(x)[:, 1], self.m1.predict_proba(x)[:, 1]
        return pd.DataFrame({"mu0": mu0, "mu1": mu1, "uplift": mu1 - mu0}, index=x.index)

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        self.m0.save_model(str(d / "m0.cbm"))
        self.m1.save_model(str(d / "m1.cbm"))

    @classmethod
    def load(cls, d: Path, cat_cols: List[str]) -> "TLearner":
        o = cls(cat_cols)
        o.m0.load_model(str(d / "m0.cbm"))
        o.m1.load_model(str(d / "m1.cbm"))
        return o


class XLearner:
    """X-learner по Kunzel et al. с известной (постоянной) склонностью из рандомизированного эксперимента.

    Этап 1: модели исхода mu0, mu1.  Этап 2: регрессия вменённых индивидуальных эффектов
    D1 = y - mu0(x) на группе воздействия, D0 = mu1(x) - y на контроле.  Итог tau = g*tau0 + (1-g)*tau1, g = склонность.
    """
    name = "x_learner"

    def __init__(self, cat_cols: List[str], propensity: float = 0.5):
        self.cat_cols, self.g = cat_cols, propensity
        self.m0, self.m1 = _clf(cat_cols), _clf(cat_cols)
        self.tau0, self.tau1 = _reg(cat_cols), _reg(cat_cols)

    def fit(self, x: pd.DataFrame, y: np.ndarray, t: np.ndarray) -> "XLearner":
        self.g = float(np.mean(t))
        x0, x1, y0, y1 = x[t == 0], x[t == 1], y[t == 0], y[t == 1]
        self.m0.fit(x0, y0)
        self.m1.fit(x1, y1)
        d1 = y1 - self.m0.predict_proba(x1)[:, 1]
        d0 = self.m1.predict_proba(x0)[:, 1] - y0
        self.tau1.fit(x1, d1)
        self.tau0.fit(x0, d0)
        return self

    def predict(self, x: pd.DataFrame) -> pd.DataFrame:
        mu0, mu1 = self.m0.predict_proba(x)[:, 1], self.m1.predict_proba(x)[:, 1]
        tau = self.g * self.tau0.predict(x) + (1 - self.g) * self.tau1.predict(x)
        return pd.DataFrame({"mu0": mu0, "mu1": mu1, "uplift": tau}, index=x.index)

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        for n in ("m0", "m1", "tau0", "tau1"):
            getattr(self, n).save_model(str(d / f"{n}.cbm"))
        (d / "propensity.txt").write_text(str(self.g))

    @classmethod
    def load(cls, d: Path, cat_cols: List[str]) -> "XLearner":
        o = cls(cat_cols, float((d / "propensity.txt").read_text()))
        for n in ("m0", "m1", "tau0", "tau1"):
            getattr(o, n).load_model(str(d / f"{n}.cbm"))
        return o


LEARNERS: Dict[str, type] = {"t_learner": TLearner, "x_learner": XLearner}
