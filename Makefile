PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
export MLFLOW_ALLOW_FILE_STORE ?= true

.PHONY: help install data features train quick-train eval-llm api test notebooks docker-build docker-up mlflow-ui clean all

help:            ## список целей
	@grep -E '^[a-zA-Z_-]+:.*?## ' Makefile | awk 'BEGIN{FS=":.*?## "}{printf "  %-14s %s\n",$$1,$$2}'

install:         ## создать venv и установить зависимости
	python3 -m venv .venv && $(PIP) install -U pip && $(PIP) install -r requirements.txt

data:            ## сгенерировать синтетический датасет (Parquet)
	$(PY) -m src.data.generate --n-customers 50000

features:        ## построить витрину признаков DuckDB SQL
	$(PY) -m src.data.features

train:           ## полный конвейер: NLP, отток, uplift, A/B, оценка LLM (с трекингом MLflow)
	$(PY) -m src.pipeline.train

quick-train:     ## небольшой пробный запуск (3 тыс. клиентов, ~1 мин)
	$(PY) -m src.pipeline.train --quick --no-mlflow

eval-llm:        ## повторно запустить LLM-as-a-judge на оценённом холдауте
	$(PY) -m src.llm.evaluate --n 500

api:             ## запустить приложение FastAPI на :8000
	$(PY) -m uvicorn app.main:app --host 0.0.0.0 --port 8000

test:            ## запустить тесты
	$(PY) -m pytest -q

notebooks:       ## (пере)собрать и выполнить ноутбуки
	$(PY) notebooks/build_notebooks.py

mlflow-ui:       ## просмотр отслеживаемых запусков на :5000
	$(PY) -m mlflow ui --backend-store-uri mlruns --port 5000

docker-build:    ## собрать образ API (сначала `make train`, чтобы появилась папка models/)
	docker build -t smart-retention-engine .

docker-up:       ## запустить API + интерфейс MLflow
	docker compose up --build

clean:
	rm -rf data/processed models/* reports/*.json reports/train.log .pytest_cache

all: data features train test
