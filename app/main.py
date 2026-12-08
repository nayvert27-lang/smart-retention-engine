"""Сервис FastAPI, предоставляющий весь конвейер удержания клиентов."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from app.schemas import PredictRequest, PredictResponse
from src.config import MODELS_DIR
from src.pipeline.serve import CustomerNotFound, RetentionPipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    models_dir = Path(os.getenv("SRE_MODELS_DIR", MODELS_DIR))
    try:
        app.state.pipeline = RetentionPipeline(models_dir)
    except FileNotFoundError:
        app.state.pipeline = None  # /health сообщает «не готов»; выполните `make train`
    yield


app = FastAPI(title="Smart Retention Engine", version="1.0.0",
              description="Churn + uplift + NLP + personalized offer generation for customer retention.",
              lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    p = request.app.state.pipeline
    return {"status": "ok" if p else "models_not_loaded", "model_version": p.model_version if p else None}


@app.post("/predict_retention", response_model=PredictResponse)
def predict_retention(req: PredictRequest, request: Request):
    p = request.app.state.pipeline
    if p is None:
        raise HTTPException(503, "Models not loaded. Run `make train` first.")
    try:
        return p.predict(customer_id=req.customer_id, features=req.features, review_text=req.review_text)
    except CustomerNotFound:
        raise HTTPException(404, f"customer_id {req.customer_id} not found; pass `features` to score a new customer")
    except ValueError as e:
        raise HTTPException(422, str(e))
