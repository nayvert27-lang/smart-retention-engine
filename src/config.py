"""Центральная конфигурация: пути, бизнес-допущения и константы."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("SRE_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = Path(os.getenv("SRE_MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.getenv("SRE_REPORTS_DIR", ROOT / "reports"))
SQL_DIR = ROOT / "sql"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", str(ROOT / "mlruns"))
MLFLOW_EXPERIMENT = "smart-retention-engine"

SEED = 42
SNAPSHOT_DATE = "2024-07-01"  # «сегодня» для расчёта признаков; здесь начинается промо-RCT
OUTCOME_WINDOW_DAYS = 60       # клиент считается «удержанным», если купил в течение этого окна

# NLP
NLP_BACKBONE = os.getenv("NLP_BACKBONE", "prajjwal1/bert-tiny")
COMPLAINT_CATEGORIES = ["satisfied", "high_price", "delivery_delay", "product_quality", "customer_service"]
SENTIMENTS = ["negative", "neutral", "positive"]
NLP_EMBEDDING_COMPONENTS = 8

# Бизнес-допущения (используются в симуляции прибыли и политике предложений)
GROSS_MARGIN = 0.50          # маржа вклада от валовой выручки
PROMO_DISCOUNT = 0.15        # глубина скидки, фактически проверенная в RCT
PROMO_REDEMPTION_RATE = 0.40  # доля удержанных клиентов из группы воздействия, реально использующих одноразовый купон
COMM_COST = 0.05             # стоимость одной отправки сообщения (USD)
MAX_DISCOUNT = 0.20          # жёсткий лимит политики на любое предложение
DISCOUNT_TIERS = (0.0, 0.05, 0.10, 0.15, 0.20)
EXPECTED_ORDERS_POST = 1.5   # предполагаемое число заказов удержанного клиента в окне результата
DISCOUNT_ELASTICITY = 0.5    # предполагаемая убывающая отдача: uplift(d) = uplift(15%) * (d/15%)^0.5

# Пороги сегментации
UPLIFT_PERSUADABLE = 0.07    # прогнозируемый прирост удержания >= 7 п.п.
UPLIFT_SLEEPING_DOG = -0.01  # прогнозируемое изменение удержания <= -1 п.п.
CHURN_LOST_CAUSE = 0.50      # базовая вероятность оттока, выше которой не реагирующий клиент считается потерянным

# LLM (OpenAI-совместимый) -- всё необязательно; без ключа используются детерминированные шаблоны
LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
