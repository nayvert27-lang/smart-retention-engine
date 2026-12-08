"""Интеграционные тесты: один раз обучаем крошечный конвейер, затем проверяем инференс и сервис FastAPI."""
import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.pipeline.train import run_training


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    res = run_training(n_customers=3000, regenerate=True, data_dir=root / "data", models_dir=root / "models",
                       reports_dir=root / "reports", nlp_epochs=8, cv_folds=2, churn_iters=60, n_llm_eval=40, n_sims=10,
                       use_mlflow=True, tracking_uri=str(root / "mlruns"))
    return root, res


def test_training_outputs(trained):
    root, res = trained
    assert 0.5 < res["churn"]["test"]["roc_auc"] <= 1.0
    assert res["nlp"]["category_accuracy"] > 0.5
    assert set(res["segments"]) == {"persuadable", "sure_thing", "lost_cause", "sleeping_dog"}
    assert res["llm_eval"]["policy_violation_rate"] == 0.0
    for f in ["churn.cbm", "meta.json", "reducer.joblib", "feature_store.parquet", "scored_holdout.parquet"]:
        assert (root / "models" / f).exists(), f
    assert (root / "reports" / "figures" / "qini_curves.png").exists()


def test_mlflow_runs_are_tracked(trained):
    import mlflow
    root, _ = trained
    mlflow.set_tracking_uri(str(root / "mlruns"))
    runs = mlflow.search_runs(experiment_names=["smart-retention-engine"])
    names = set(runs["tags.mlflow.runName"])
    assert {"full_pipeline", "nlp_review_analyzer", "churn_catboost", "uplift_models", "ab_test_cuped"} <= names
    assert "metrics.test_roc_auc" in runs.columns and runs["metrics.test_roc_auc"].notna().any()


@pytest.fixture(scope="module")
def client(trained, monkeypatch_module):
    root, _ = trained
    monkeypatch_module.setenv("SRE_MODELS_DIR", str(root / "models"))
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    from _pytest.monkeypatch import MonkeyPatch
    mp = MonkeyPatch()
    mp.delenv("LLM_API_KEY", raising=False)
    mp.delenv("OPENAI_API_KEY", raising=False)
    yield mp
    mp.undo()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_known_customer(client):
    r = client.post("/predict_retention", json={"customer_id": 5, "review_text": "my order arrived two weeks late"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert 0 <= j["churn_probability"] <= 1
    assert j["segment"] in {"persuadable", "sure_thing", "lost_cause", "sleeping_dog"}
    assert 0 <= j["discount_pct"] <= 20
    assert j["nlp"]["complaint_topic"] in {"satisfied", "high_price", "delivery_delay", "product_quality", "customer_service"}
    if j["segment"] == "sleeping_dog":
        assert j["message"] is None
    else:
        assert "Reply STOP" in j["message"]
        if j["discount_pct"] == 0:
            assert "%" not in j["message"]


def test_review_text_changes_the_topic(client):
    a = client.post("/predict_retention", json={"customer_id": 9, "review_text": "the item broke after two days, poor quality"}).json()
    b = client.post("/predict_retention", json={"customer_id": 9, "review_text": "way too expensive compared to other shops"}).json()
    assert a["nlp"]["complaint_topic"] == "product_quality" and b["nlp"]["complaint_topic"] == "high_price"


def test_new_customer_from_raw_features(client):
    feats = {"recency_days": 120, "frequency": 3, "monetary": 150.0, "avg_order_value": 50.0, "orders_90d": 0,
             "discount_order_share": 0.8, "promo_response_rate": 0.5, "region": "north", "channel": "email"}
    r = client.post("/predict_retention", json={"features": feats, "review_text": "prices are ridiculous"})
    assert r.status_code == 200 and r.json()["nlp"]["complaint_topic"] == "high_price"


def test_error_handling(client):
    assert client.post("/predict_retention", json={"customer_id": 10_000_000}).status_code == 404
    assert client.post("/predict_retention", json={}).status_code == 422
    assert client.post("/predict_retention", json={"customer_id": "abc"}).status_code == 422


def test_discount_never_exceeds_cap_across_customers(client):
    for cid in range(1, 40):
        j = client.post("/predict_retention", json={"customer_id": cid}).json()
        assert j["discount_pct"] <= 20
