import numpy as np

from src.config import MAX_DISCOUNT
from src.ml.metrics import qini_auc, qini_curve, uplift_at_k
from src.ml.policy import assign_segments, choose_discount_tier
from src.ml.simulate import compare_strategies, incremental_profit


def _synthetic_rct(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    tau = rng.uniform(-0.1, 0.4, n)          # истинный гетерогенный эффект
    t = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.3 + t * tau).astype(int)
    return y, t, tau


def test_qini_prefers_informative_scores():
    y, t, tau = _synthetic_rct()
    rng = np.random.default_rng(1)
    good, rand = qini_auc(y, t, tau), qini_auc(y, t, rng.random(len(y)))
    assert good > 0.02 and abs(rand) < 0.01
    assert qini_auc(y, t, -tau) < 0
    x, q = qini_curve(y, t, tau)
    assert x[0] == 0 and q[0] == 0 and x[-1] == 1
    assert uplift_at_k(y, t, tau, 0.2) > uplift_at_k(y, t, -tau, 0.2)


def test_segments_cover_four_quadrants():
    seg = assign_segments(np.array([0.1, 0.0, 0.0, -0.05]), np.array([0.4, 0.2, 0.8, 0.3]))
    assert list(seg) == ["persuadable", "sure_thing", "lost_cause", "sleeping_dog"]


def test_discount_tier_respects_cap_and_eligibility():
    uplift = np.array([0.30, 0.10, 0.0, -0.1, 0.5])
    seg = np.array(["persuadable", "persuadable", "sure_thing", "sleeping_dog", "persuadable"])
    out = choose_discount_tier(uplift, np.full(5, 0.5), np.full(5, 80.0), seg)
    assert (out.discount_tier <= MAX_DISCOUNT + 1e-9).all()
    assert out.discount_tier[2] == 0 and out.discount_tier[3] == 0   # нет предложений для не-persuadables
    assert out.discount_tier[0] >= out.discount_tier[1]              # больший uplift => скидка не меньше по глубине
    assert (out.expected_profit >= 0).all()


def test_profit_estimator_and_strategy_ranking():
    rng = np.random.default_rng(0)
    n = 30000
    tau = rng.uniform(-0.1, 0.5, n)
    t = rng.integers(0, 2, n)
    retained = rng.random(n) < 0.3 + t * tau
    revenue = retained * 80.0
    out = compare_strategies(revenue, t, {"uplift": tau, "churn": rng.random(n)})
    best = lambda k: out[k].profit.max()
    assert best("uplift") > best("random") and best("uplift") > best("churn")
    assert incremental_profit(revenue, t, np.zeros(n, bool))["profit"] == 0.0
