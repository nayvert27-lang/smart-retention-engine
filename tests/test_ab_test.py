import numpy as np

from src.ab_test.cuped import analyze_experiment, bootstrap_ci, cuped_adjust, welch_test
from src.ab_test.power import mde_means, power_means, sample_size_means, sample_size_proportions


def test_sample_size_matches_textbook():
    # классика: конверсия 10% -> 12%, alpha .05, мощность .8  => ~3 800 на группу
    assert 3700 <= sample_size_proportions(0.10, 0.02) <= 3900
    # sigma=10, обнаружить 1 единицу => 2*(1.96+0.84)^2*100 ~ 1570
    assert 1560 <= sample_size_means(10, 1.0) <= 1580


def test_mde_and_power_are_consistent():
    n = sample_size_means(10, 1.0)
    assert abs(mde_means(10, n) - 1.0) < 0.01
    assert abs(power_means(10, 1.0, n) - 0.8) < 0.01


def _rct(n=20000, effect=0.5, rho=0.7, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(10, 3, n)
    t = rng.integers(0, 2, n)
    y = 2 + rho * (x - 10) + rng.normal(0, 3 * np.sqrt(1 - rho ** 2), n) + effect * t
    return y, x, t


def test_cuped_reduces_variance_without_bias():
    y, x, t = _rct()
    y_adj, theta = cuped_adjust(y, x)
    assert y_adj.var() < 0.6 * y.var()
    res = analyze_experiment(y, x, t, n_boot=200)
    assert res.variance_reduction > 0.4
    assert abs(res.cuped["diff"] - 0.5) < 0.15 and abs(res.naive["diff"] - 0.5) < 0.25
    assert (res.cuped["ci_high"] - res.cuped["ci_low"]) < (res.naive["ci_high"] - res.naive["ci_low"])
    assert res.cuped["p_value"] < 0.05


def test_cuped_is_neutral_when_covariate_is_noise():
    rng = np.random.default_rng(1)
    y, x, t = rng.normal(size=5000), rng.normal(size=5000), rng.integers(0, 2, 5000)
    res = analyze_experiment(y, x, t, n_boot=100)
    assert res.variance_reduction < 0.01


def test_null_effect_has_nominal_false_positive_rate():
    rng = np.random.default_rng(3)
    rejections = sum(welch_test(rng.normal(size=300), rng.normal(size=300))["p_value"] < 0.05 for _ in range(400))
    assert 0.02 < rejections / 400 < 0.09


def test_bootstrap_ci_covers_true_effect():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.0, 1, 2000), rng.normal(0.0, 1, 2000)
    ci = bootstrap_ci(a, b, n_boot=500)
    assert ci["ci_low"] < 1.0 < ci["ci_high"]
