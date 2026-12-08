FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 SRE_MODELS_DIR=/app/models
WORKDIR /app

# torch только для CPU уменьшает образ
RUN pip install --default-timeout=120 --retries 10 torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --default-timeout=120 --retries 10 -r requirements.txt

COPY src ./src
COPY app ./app
COPY sql ./sql
# Обученные артефакты (создаются `make train`): веса NLP, модели CatBoost, витрина признаков
COPY models ./models

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
