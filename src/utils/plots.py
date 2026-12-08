"""Графики Matplotlib для README и ноутбуков."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {"uplift": "#2563eb", "churn": "#f59e0b", "random": "#6b7280", "oracle": "#16a34a", "x_learner": "#2563eb",
           "t_learner": "#7c3aed", "persuadables": "#dc2626"}


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def plot_qini(curves: Dict[str, tuple], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, (x, q) in curves.items():
        ax.plot(x, q, label=name, color=PALETTE.get(name), lw=2 if name != "oracle" else 1.2, ls="--" if name == "oracle" else "-")
    x, q = next(iter(curves.values()))
    ax.plot([0, 1], [0, q[-1]], color=PALETTE["random"], ls=":", label="random")
    _style(ax, "Qini curves on holdout", "Fraction of customers targeted", "Incremental retained customers (per customer)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_profit(curves: Dict[str, pd.DataFrame], path: Path, n_total: int) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, df in curves.items():
        ax.plot(df.fraction, df.profit, label=name, color=PALETTE.get(name), lw=2)
    ax.axhline(0, color="black", lw=0.8)
    _style(ax, "Net incremental profit vs. targeting depth", "Fraction of customers targeted", "Net incremental profit (USD)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_segments(seg_table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    colors = {"persuadable": "#16a34a", "sure_thing": "#2563eb", "lost_cause": "#6b7280", "sleeping_dog": "#dc2626"}
    ax.bar(seg_table.index, seg_table["observed_uplift"] * 100, color=[colors.get(s, "gray") for s in seg_table.index])
    ax.axhline(0, color="black", lw=0.8)
    _style(ax, "Observed treatment effect by predicted segment (holdout RCT)", "", "Retention uplift (pp)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cuped(sim: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(sim.n_per_arm, sim.power_naive, "o-", label="Naive Welch t-test", color="#6b7280", lw=2)
    ax.plot(sim.n_per_arm, sim.power_cuped, "o-", label="CUPED + Welch t-test", color="#2563eb", lw=2)
    ax.axhline(0.8, color="black", ls=":", lw=1)
    ax.set_ylim(0, 1.02)
    _style(ax, "Empirical power: CUPED vs. naive", "Customers per arm", "Power (share of significant simulated tests)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
