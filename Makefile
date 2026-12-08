PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: help install data features train quick-train eval-llm api test notebooks docker-build docker-up mlflow-ui clean all

help:            ## list targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' Makefile | awk 'BEGIN{FS=":.*?## "}{printf "  %-14s %s\n",$$1,$$2}'

install:         ## create venv and install dependencies
	python3 -m venv .venv && $(PIP) install -U pip && $(PIP) install -r requirements.txt

data:            ## generate the synthetic dataset (Parquet)
	$(PY) -m src.data.generate --n-customers 50000

features:        ## build the DuckDB SQL feature store
	$(PY) -m src.data.features

train:           ## full pipeline: NLP, churn, uplift, A/B, LLM eval (MLflow tracked)
	$(PY) -m src.pipeline.train

quick-train:     ## small smoke run (3k customers, ~1 min)
	$(PY) -m src.pipeline.train --quick --no-mlflow

eval-llm:        ## re-run LLM-as-a-judge on the scored holdout
	$(PY) -m src.llm.evaluate --n 500

api:             ## serve the FastAPI app on :8000
	$(PY) -m uvicorn app.main:app --host 0.0.0.0 --port 8000

test:            ## run the test-suite
	$(PY) -m pytest -q

notebooks:       ## (re)build and execute the notebooks
	$(PY) notebooks/build_notebooks.py

mlflow-ui:       ## browse tracked runs on :5000
	$(PY) -m mlflow ui --backend-store-uri mlruns --port 5000

docker-build:    ## build the API image (run `make train` first so models/ exists)
	docker build -t smart-retention-engine .

docker-up:       ## start API + MLflow UI
	docker compose up --build

clean:
	rm -rf data/processed models/* reports/*.json reports/train.log .pytest_cache

all: data features train test
