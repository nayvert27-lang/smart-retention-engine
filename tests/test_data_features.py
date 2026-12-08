import pandas as pd
import pytest

from src.data.features import build_features, render_sql
from src.data.generate import generate_dataset


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    generate_dataset(600, seed=1, out_dir=d)
    return d


def test_generated_tables_are_consistent(raw):
    cust = pd.read_parquet(raw / "customers.parquet")
    tx = pd.read_parquet(raw / "transactions.parquet")
    exp = pd.read_parquet(raw / "experiment.parquet")
    assert len(cust) == 600 and cust.customer_id.is_unique
    assert set(tx.customer_id) <= set(cust.customer_id)
    assert (tx.discount_amt <= tx.amount).all() and (tx.amount > 0).all()
    assert exp.treatment.isin([0, 1]).all()
    assert 0.35 < exp.treatment.mean() < 0.65  # рандомизировано ~50/50
    # исходы существуют только для удержанных клиентов
    assert (exp.loc[exp.churned_60d == 1, "post_revenue_60d"] == 0).all()


def test_generator_is_reproducible(tmp_path):
    generate_dataset(200, seed=7, out_dir=tmp_path / "a")
    generate_dataset(200, seed=7, out_dir=tmp_path / "b")
    a = pd.read_parquet(tmp_path / "a" / "transactions.parquet")
    b = pd.read_parquet(tmp_path / "b" / "transactions.parquet")
    pd.testing.assert_frame_equal(a, b)


def test_sql_feature_store(raw):
    f = build_features(raw, out_path=None)
    assert len(f) == 600 and f.customer_id.is_unique
    for c in ["recency_days", "frequency", "monetary", "avg_order_value", "orders_7d", "orders_30d", "orders_90d",
              "velocity_7_30", "discount_order_share", "promo_response_rate", "review_text"]:
        assert c in f.columns
    assert (f.recency_days >= 1).all()
    assert (f.frequency >= 1).all()
    assert (f.orders_7d <= f.orders_30d).all() and (f.orders_30d <= f.orders_90d).all()
    assert f.discount_order_share.between(0, 1).all()
    assert f.promo_response_rate.between(0, 1).all()
    assert set(f.has_review.unique()) <= {0, 1}


def test_sql_is_point_in_time(raw):
    """Ни один признак не должен использовать события в день снимка или позже."""
    sql = render_sql(raw)
    assert "< DATE '2024-07-01'" in sql
    f = build_features(raw, snapshot="2024-03-01", out_path=None)
    tx = pd.read_parquet(raw / "transactions.parquet")
    tx = tx[tx.order_date < "2024-03-01"]
    assert len(f) == tx.customer_id.nunique()
    assert f.frequency.sum() == len(tx)
