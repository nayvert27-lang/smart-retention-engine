<a id="ru"></a>

**Язык / Language:** 🇷🇺 [Русская версия](#ru) · 🇬🇧 [English](#en)

**Содержание:** [Бизнес-задача](#бизнес-задача) · [Архитектура](#архитектура) · [Результаты](#результаты-рандомизированный-холдаут-на-15-000-клиентов) · [Структура репозитория](#структура-репозитория) · [Быстрый старт](#быстрый-старт) · [Методология и ограничения](#методология-и-ограничения) · 🇬🇧 [English ↓](#en)

# Smart Retention Engine (русская версия)

**ИИ-система удержания клиентов, uplift-промо и персонализированных коммуникаций** — прогноз оттока, uplift-моделирование, NLP по текстам клиентов,
A/B-тесты с CUPED, генерация сообщений через LLM с оценкой «LLM-as-a-judge». Всё доступно через FastAPI, отслеживается в MLflow и упаковано в Docker.

> **О данных:** проект работает на *синтетическом, но статистически согласованном* датасете интернет-магазина (50 000 клиентов, ~180 тыс. заказов,
> рандомизированный промо-эксперимент, текстовые отзывы), который создаёт [`src/data/generate.py`](src/data/generate.py). Скрытые признаки
> (вовлечённость, динамика активности, чувствительность к цене) определяют покупки, использование скидок, темы отзывов, отток и
> *гетерогенный* эффект промо. Поскольку симулятор знает истинные индивидуальные эффекты, uplift-модели можно проверить по «эталону».
> Все цифры ниже получены на синтетических данных и демонстрируют методологию; это не утверждения о качестве на реальных данных.

## Бизнес-задача

Ритейлер может отправить скидку, чтобы вернуть клиентов, которые вот-вот уйдут. Наивный подход («пишем всем, кто склонен к оттоку») тратит деньги впустую по трём причинам:
**Sure Things** («и так останутся») остались бы и без скидки, **Lost Causes** («потерянные») всё равно не вернутся, а **Sleeping Dogs** («спящие собаки») после скидки
остаются *реже*. Инкрементальную прибыль приносят только **Persuadables** («убеждаемые»).

Цель: для каждого клиента решить, **писать ли ему, с какой скидкой (не выше 20%) и с каким сообщением**, — и доказать статистически корректным экспериментом, что такая политика лучше альтернатив.

## Архитектура

```mermaid
flowchart LR
    subgraph Данные
      A[(Parquet: клиенты, заказы,<br/>кампании, отзывы, RCT)] --> B[DuckDB SQL<br/>витрина признаков]
    end
    R[Текст отзыва / обращения] --> N[bert-tiny multi-task NLP<br/>тональность + тема жалобы + эмбеддинг]
    B --> F[Матрица признаков]
    N --> F
    F --> C[CatBoost: модель оттока]
    F --> U[Uplift X/T-learner<br/>CatBoost]
    C --> S[Сегментация<br/>Persuadable / Sure Thing /<br/>Lost Cause / Sleeping Dog]
    U --> S
    S --> P[Выбор уровня скидки<br/>макс. прибыль, лимит 20%]
    P --> L[Генератор сообщений<br/>LLM или шаблон]
    N --> L
    L --> J[LLM-as-a-judge<br/>релевантность · тон · политика]
    S --> API
    L --> API[FastAPI /predict_retention]
    U -. холдаут RCT .-> AB[A/B + CUPED<br/>мощность, Welch, bootstrap]
    M[(MLflow)] -. трекинг .- C & U & N & AB & J
```

## Результаты (рандомизированный холдаут на 15 000 клиентов)

| Модуль | Метрика | Результат |
|---|---|---|
| NLP (bert-tiny, 4,4 млн параметров, 3 эпохи, ~35 с на CPU) | точность / macro-F1 по теме жалобы | **95,9% / 0,958** |
| | точность / macro-F1 по тональности | 92,8% / 0,901 |
| Отток (CatBoost, 5-fold CV) | ROC-AUC (CV) | 0,717 ± 0,006 |
| | ROC-AUC / PR-AUC / F1 (холдаут) | **0,722 / 0,568 / 0,590** (доля оттока 35%) |
| | абляция: только SQL-признаки | ROC-AUC 0,661 → NLP-сигналы дают **+6,1 пункта** |
| Uplift (X-learner, выбран на внутренней валидации) | Qini AUC | **0,0105** против T-learner 0,0096, ранжирования по риску оттока 0,0063, оракула 0,0156 |
| | наблюдаемый uplift в топ-30% | **+14,0 п.п.** (ранжирование по оттоку: +11,0 п.п.) |
| | Spearman с истинным индивидуальным эффектом | 0,56 |
| A/B + CUPED | корреляция до/после → снижение дисперсии | 0,50 → **25,3%** |
| | p-value реального эффекта на холдауте | 0,0118 (наивно) → **0,0023** (CUPED) |

### Сегменты — проверка по рандомизированной контрольной группе

| Сегмент | Доля | Базовый отток | Прогноз uplift | **Наблюдаемый uplift (RCT)** | Истинный uplift (оракул) |
|---|---|---|---|---|---|
| Persuadable | 30,4% | 45,7% | +13,7 п.п. | **+13,9 п.п.** | +13,6 п.п. |
| Sure Thing | 43,4% | 28,0% | +2,8 п.п. | +1,3 п.п. | +2,6 п.п. |
| Lost Cause | 7,9% | 59,8% | +3,4 п.п. | +9,9 п.п. (шумно, n=1 183) | +4,0 п.п. |
| Sleeping Dog | 18,4% | 22,3% | −3,1 п.п. | **−3,4 п.п.** | −1,8 п.п. |

![segments](reports/figures/segment_uplift.png)

### Чистая инкрементальная прибыль (охват топ-30% холдаута)

Оценивается напрямую по рандомизированному эксперименту (обработанные − контроль внутри выбранного множества) — без модельных допущений в самом оценщике:

| Стратегия | Чистая инкрементальная прибыль | Лучшее значение по любому бюджету |
|---|---|---|
| Случайный таргетинг | **−$4 267** | −$1 242 (бюджет 5%) |
| Таргетинг только по оттоку | $11 649 | $13 966 (бюджет 35%) |
| **Uplift-таргетинг** | **$13 329** | **$23 347 (бюджет 45%)** |
| Uplift «только persuadables» (30,4% клиентов) | $14 555 | — |

Прибыль = инкрементальная выручка × маржа 50% − стоимость скидки − $0,05 за отправку. Купон одноразовый, его используют 40% удержанных клиентов.
Таргетинг только по оттоку работает неплохо, потому что в симуляторе риск оттока коррелирует с откликом на промо; тем не менее uplift выигрывает
примерно на 14% при бюджете 30% и примерно на 67% при оптимальном бюджете каждой стратегии, а также обходит Sleeping Dogs.

![profit](reports/figures/profit_curves.png) ![qini](reports/figures/qini_curves.png)

### Дизайн A/B-теста и CUPED

* Выручка на клиента: σ ≈ $116; для обнаружения относительного прироста 3% нужно **33,6 тыс. клиентов на группу без CUPED и 25,1 тыс. с CUPED** (−25%).
* На холдауте оценка прироста — $4,74 (95% ДИ наивно [1,05; 8,43]) против $4,95 с CUPED (ДИ [1,76; 8,14]); bootstrap-интервалы согласуются с Welch.
* Монте-Карло (300 подвыборок на размер): CUPED повышает мощность с 14% до 20% (1 тыс. на группу) и с 34% до **51%** (3,5 тыс. на группу), а доля ложных срабатываний в A/A-тестах остаётся ≈ 5%.

![cuped](reports/figures/cuped_power.png)

### Генератор сообщений и судья
Из 500 сгенерированных сообщений 100% проходят rule-based судью (релевантность 5,0, тон 5,0, политика 5,0; 0 нарушений; 87 Sleeping Dogs корректно не беспокоим).
Юнит-тесты подтверждают, что судья *ловит* нарушения (скидка 40%, запрещённые обещания, отсутствие отписки, оффер неподходящему сегменту).

## Структура репозитория

```
sql/features.sql          витрина признаков на DuckDB: RFM, динамика 7/30/90 дней, чувствительность к скидкам, отклик на промо
src/data/                 генератор синтетических данных и сборка витрины признаков
src/nlp/                  multi-task модель bert-tiny (PyTorch + HF Transformers), обучение, редуктор эмбеддингов
src/ml/                   отток (CatBoost CV), uplift (T/X-learner), метрики Qini, сегментация, политика скидок, симуляция прибыли
src/ab_test/              мощность/MDE, CUPED, Welch, bootstrap, симуляция мощности методом Монте-Карло
src/llm/                  генератор сообщений (OpenAI-совместимый API + шаблоны), политика, LLM-as-a-judge
src/pipeline/             train.py (сквозное обучение, MLflow) и serve.py (инференс)
app/                      сервис FastAPI
notebooks/                01 EDA и SQL · 02 отток/uplift/прибыль · 03 A/B и CUPED (выполнены, результаты сохранены)
tests/                    30 тестов pytest (данные, SQL, A/B, метрики, политика, LLM, обучение + MLflow, API)
```

## Быстрый старт

```bash
make install          # venv + зависимости
make train            # ~1 мин на CPU ноутбука: данные -> признаки -> NLP -> отток -> uplift -> A/B -> оценка LLM (MLflow)
make test             # 30 тестов
make api              # http://localhost:8000/docs
make mlflow-ui        # http://localhost:5000
make notebooks        # заново выполнить ноутбуки
```

Нужен Python ≥ 3.9. При первом запуске скачивается `prajjwal1/bert-tiny` (17 МБ) с HuggingFace Hub.

### API

```bash
curl -X POST localhost:8000/predict_retention -H 'content-type: application/json' \
  -d '{"customer_id": 42, "review_text": "prices keep going up and it is not worth the money"}'
```

```json
{
  "customer_id": 42, "churn_probability": 0.1938, "churn_risk": "low", "uplift_score": 0.1646,
  "segment": "persuadable", "recommended_action": "send_discount_15pct", "discount_pct": 15,
  "expected_incremental_profit": 2.3,
  "nlp": {"complaint_topic": "high_price", "sentiment_score": -0.998},
  "message": "Hello Zoe, We hear you on pricing, ... here's 15% off your next order. Use code BACK15 ... Reply STOP to opt out.",
  "message_source": "template", "model_version": "x_learner+catboost-churn+bert-tiny"
}
```

Передайте `customer_id` (признаки берутся из SQL-витрины) и/или словарь `features` (переопределения либо полный набор признаков нового клиента), а также необязательный `review_text`.
Неизвестный id → 404; нет пригодных данных → 422. `GET /health` показывает готовность моделей.

### Режим LLM
Без ключа используются детерминированные шаблоны. Для OpenAI-совместимого эндпоинта задайте `LLM_API_KEY` (или `OPENAI_API_KEY`), при необходимости `LLM_BASE_URL` и `LLM_MODEL`.
Каждый черновик LLM проверяется по политике (точная скидка, лимит ≤ 20%, без запрещённых обещаний, строка отписки) и при нарушении или ошибке вызова тихо заменяется шаблоном.
При наличии ключа судья тоже использует LLM, но жёсткие правила политики всегда приоритетнее.

### Docker

```bash
make train && docker compose up --build     # API :8000, MLflow UI :5000
```
Образ копирует обученную папку `models/`, поэтому сначала выполните `make train`.
На macOS порт 5000 занимает AirPlay Receiver: запустите `MLFLOW_PORT=5001 docker compose up --build`.

## Методология и ограничения

* **Модель оттока** обучается только на *контрольной* группе, чтобы оценивать естественный (без воздействия) риск оттока; оценка — на контрольных клиентах холдаута.
* **Целевая переменная uplift** — удержание за 60 дней; uplift = P(остался | промо) − P(остался | контроль). Тип learner (T или X) выбирается на внутренней валидации, а не на холдауте.
* **Сегменты** используют пороги из [`src/config.py`](src/config.py) (uplift ≥ +7 п.п. — persuadable, ≤ −1 п.п. — sleeping dog, базовый отток ≥ 50% — lost cause). Оценки для Lost Cause шумные из-за малого размера сегмента.
* **Уровни скидок**: в RCT проверялась одна скидка 15%. Для других глубин используется *предполагаемая* кривая отклика uplift(d) = uplift(15%)·(d/15%)^0,5, и для каждого persuadable выбирается уровень с максимальной ожидаемой прибылью (лимит 20%). Перед использованием проверьте это многоруким тестом.
* **NLP-признаки** для обучающих клиентов считаются «внутри выборки» (NLP-голова обучена на метках отзывов, а не на оттоке, так что утечки целевой переменной нет, но уверенность на обучении немного выше, чем при инференсе).
* NLP-задача намеренно простая (шаблонные тексты); на реальных отзывах точность будет ниже.
* `oracle.parquet` (истинные контрфакты) используется **только** для валидации и диагностики, но не как признак.
* Бизнес-допущения (маржа, доля использования купона, стоимость отправки, ожидаемое число заказов) лежат в `src/config.py` и легко меняются.

---

<a id="en"></a>

**Language / Язык:** 🇷🇺 [Русская версия](#ru) · 🇬🇧 [English](#en)

**Contents:** [Business problem](#business-problem) · [Architecture](#architecture) · [Results](#results) · [Repository layout](#repository-layout) · [Quick start](#quick-start) · [Caveats](#methodology-notes--honest-caveats) · 🇷🇺 [Русская версия ↑](#ru)

# Smart Retention Engine

**AI customer-retention, uplift-promo and personalized-communication system** — churn prediction, uplift modeling, NLP on
customer text, A/B testing with CUPED, LLM message generation with an LLM-as-a-judge, all served through FastAPI with MLflow tracking and Docker.

> **Data note:** the project runs on a *synthetic but statistically coherent* e-commerce dataset (50,000 customers, ~180k orders,
> a randomized promo experiment, free-text reviews), generated by [`src/data/generate.py`](src/data/generate.py). Latent traits
> (engagement, momentum, price sensitivity) drive purchasing, discount use, review topics, churn and a *heterogeneous* promo
> effect. Because the simulator knows the true individual effects, the uplift models can be validated against ground truth.
> All numbers below come from this synthetic data and demonstrate the methodology; they are not claims about real-world performance.

## The business problem

A retailer can send a discount to win back customers at risk of lapsing. Naïve targeting ("email everyone likely to churn") wastes
money in three ways: **Sure Things** would have stayed anyway, **Lost Causes** won't come back, and **Sleeping Dogs** are
*less* likely to stay after a discount. Only **Persuadables** create incremental profit.

The goal: for every customer decide **whether to contact, with which discount (≤ 20% cap), and with what message** — and prove the
policy is better than the alternatives with a statistically sound experiment.

## Architecture

```mermaid
flowchart LR
    subgraph Data
      A[(Parquet: customers, orders,<br/>campaigns, reviews, RCT)] --> B[DuckDB SQL<br/>feature store]
    end
    R[Review / ticket text] --> N[bert-tiny multi-task NLP<br/>sentiment + complaint topic + embedding]
    B --> F[Feature matrix]
    N --> F
    F --> C[CatBoost churn model]
    F --> U[Uplift X/T-learner<br/>CatBoost]
    C --> S[Segmentation<br/>Persuadable / Sure Thing /<br/>Lost Cause / Sleeping Dog]
    U --> S
    S --> P[Discount-tier policy<br/>profit-max, 20% cap]
    P --> L[Message generator<br/>LLM or template fallback]
    N --> L
    L --> J[LLM-as-a-judge<br/>relevance · tone · policy]
    S --> API
    L --> API[FastAPI /predict_retention]
    U -. RCT holdout .-> AB[A/B + CUPED<br/>power, Welch, bootstrap]
    M[(MLflow)] -. tracks .- C & U & N & AB & J
```

## Results (15,000-customer randomized holdout)

| Module | Metric | Result |
|---|---|---|
| NLP (bert-tiny, 4.4M params, 3 epochs, ~35s on CPU) | complaint-topic accuracy / macro-F1 | **95.9% / 0.958** |
| | sentiment accuracy / macro-F1 | 92.8% / 0.901 |
| Churn (CatBoost, 5-fold CV) | ROC-AUC (CV) | 0.717 ± 0.006 |
| | ROC-AUC / PR-AUC / F1 (holdout) | **0.722 / 0.568 / 0.590** (base rate 35%) |
| | ablation: SQL features only | ROC-AUC 0.661 → NLP signals add **+6.1 pts** |
| Uplift (X-learner, selected on inner validation) | Qini AUC | **0.0105** vs T-learner 0.0096, churn-score ranking 0.0063, oracle 0.0156 |
| | observed uplift in top 30% | **+14.0 pp** (churn-score ranking: +11.0 pp) |
| | Spearman vs. true individual effect | 0.56 |
| A/B + CUPED | pre/post correlation → variance reduction | 0.50 → **25.3%** |
| | p-value on the real holdout effect | 0.0118 (naive) → **0.0023** (CUPED) |

### Segments — validated against the randomized control group

| Segment | Share | Baseline churn | Predicted uplift | **Observed uplift (RCT)** | True uplift (oracle) |
|---|---|---|---|---|---|
| Persuadable | 30.4% | 45.7% | +13.7 pp | **+13.9 pp** | +13.6 pp |
| Sure Thing | 43.4% | 28.0% | +2.8 pp | +1.3 pp | +2.6 pp |
| Lost Cause | 7.9% | 59.8% | +3.4 pp | +9.9 pp (noisy, n=1,183) | +4.0 pp |
| Sleeping Dog | 18.4% | 22.3% | −3.1 pp | **−3.4 pp** | −1.8 pp |

![segments](reports/figures/segment_uplift.png)

### Net incremental profit (targeting the top 30% of the holdout)

Estimated directly from the randomized experiment (treated − control inside the targeted set — no modeling assumptions in the estimator):

| Strategy | Net incremental profit | Best over any budget |
|---|---|---|
| Random targeting | **−$4,267** | −$1,242 (5% budget) |
| Churn-only targeting | $11,649 | $13,966 (35% budget) |
| **Uplift targeting** | **$13,329** | **$23,347 (45% budget)** |
| Uplift "persuadables only" (30.4% of customers) | $14,555 | — |

Profit = incremental revenue × 50% margin − discount cost − $0.05 per send. The coupon is single-use and redeemed by 40% of retained customers.
Churn-only targeting does reasonably well here because churn risk and promo response are correlated in the simulator; uplift targeting still
wins by ~14% at a 30% budget and by ~67% at each strategy's optimal budget, and avoids the Sleeping Dogs.

![profit](reports/figures/profit_curves.png) ![qini](reports/figures/qini_curves.png)

### A/B design & CUPED

* Revenue per customer has σ ≈ $116; detecting a 3% relative lift needs **33.6k customers/arm naively vs 25.1k with CUPED** (−25%).
* On the holdout RCT the estimated lift is $4.74 (95% CI naive [1.05, 8.43]) vs $4.95 with CUPED (CI [1.76, 8.14]); bootstrap CIs agree with Welch.
* Monte-Carlo (300 sub-samples per size): CUPED lifts power from 14% → 20% (1k/arm) and 34% → **51%** (3.5k/arm), while A/A false-positive rates stay ≈ 5%.

![cuped](reports/figures/cuped_power.png)

### LLM generator & judge
500 generated messages: 100% pass the rule-based judge (relevance 5.0, tone 5.0, policy 5.0; 0 policy violations; 87 Sleeping Dogs correctly not contacted).
The unit tests prove the judge *does* catch violations (40% discounts, forbidden claims, missing opt-out, offers to ineligible segments).

## Repository layout

```
sql/features.sql          DuckDB feature store: RFM, 7/30/90d velocity, discount sensitivity, promo response
src/data/                 synthetic data generator + feature-store builder
src/nlp/                  bert-tiny multi-task model (PyTorch + HF Transformers), training, embedding reducer
src/ml/                   churn (CatBoost CV), uplift (T/X-learner), Qini metrics, segmentation, tier policy, profit simulation
src/ab_test/              power/MDE, CUPED, Welch, bootstrap, Monte-Carlo power simulation
src/llm/                  message generator (OpenAI-compatible + template fallback), policy, LLM-as-a-judge
src/pipeline/             train.py (end-to-end, MLflow) and serve.py (inference pipeline)
app/                      FastAPI service
notebooks/                01 EDA & SQL · 02 churn/uplift/profit · 03 A/B & CUPED (executed, outputs saved)
tests/                    30 pytest tests (data, SQL, A/B, metrics, policy, LLM, training+MLflow, API)
```

## Quick start

```bash
make install          # venv + dependencies
make train            # ~1 min on a laptop CPU: data -> features -> NLP -> churn -> uplift -> A/B -> LLM eval (MLflow tracked)
make test             # 30 tests
make api              # http://localhost:8000/docs
make mlflow-ui        # http://localhost:5000
make notebooks        # re-execute the notebooks
```

Requires Python ≥ 3.9. The first run downloads `prajjwal1/bert-tiny` (17 MB) from the HuggingFace Hub.

### API

```bash
curl -X POST localhost:8000/predict_retention -H 'content-type: application/json' \
  -d '{"customer_id": 42, "review_text": "prices keep going up and it is not worth the money"}'
```

```json
{
  "customer_id": 42, "churn_probability": 0.1938, "churn_risk": "low", "uplift_score": 0.1646,
  "segment": "persuadable", "recommended_action": "send_discount_15pct", "discount_pct": 15,
  "expected_incremental_profit": 2.3,
  "nlp": {"complaint_topic": "high_price", "sentiment_score": -0.998},
  "message": "Hello Zoe, We hear you on pricing, ... here's 15% off your next order. Use code BACK15 ... Reply STOP to opt out.",
  "message_source": "template", "model_version": "x_learner+catboost-churn+bert-tiny"
}
```

Pass `customer_id` (features come from the SQL feature store), and/or a `features` dict (overrides, or a full feature set for a new customer), plus optional `review_text`.
Unknown id → 404; nothing usable → 422. `GET /health` reports model readiness.

### LLM mode
Without a key, deterministic templates are used. For an OpenAI-compatible endpoint set `LLM_API_KEY` (or `OPENAI_API_KEY`), optionally `LLM_BASE_URL` and `LLM_MODEL`.
Every LLM draft is validated against policy (exact discount, ≤ 20% cap, no forbidden claims, opt-out footer) and silently replaced by the template if it fails or the call errors.
The judge uses the LLM too when a key is present, but hard policy rules always take precedence.

### Docker

```bash
make train && docker compose up --build     # API :8000, MLflow UI :5000
```
The image copies the trained `models/` directory, so run `make train` first.
On macOS port 5000 is taken by AirPlay Receiver: run `MLFLOW_PORT=5001 docker compose up --build`.

## Methodology notes & honest caveats

* **Churn model** is trained on *control* customers only so it estimates natural (untreated) churn risk; evaluated on holdout controls.
* **Uplift outcome** is 60-day retention; uplift = P(retain|promo) − P(retain|control). The learner (T vs X) is chosen on an inner validation split, never on the holdout.
* **Segments** use thresholds in [`src/config.py`](src/config.py) (uplift ≥ +7 pp persuadable, ≤ −1 pp sleeping dog, baseline churn ≥ 50% lost cause). Lost Cause estimates are noisy because the segment is small.
* **Discount tiers**: the RCT tested a single 15% discount. Other depths use an *assumed* response curve, uplift(d) = uplift(15%)·(d/15%)^0.5, and the tier maximizing expected profit is picked per persuadable (cap 20%). Validate with a multi-arm test before trusting tier choices.
* **NLP features** are computed in-sample for training customers (the NLP head is trained on review labels, not on churn, so there is no outcome leakage; but train-side confidence is slightly higher than at serving time).
* The NLP task is easy by construction (templated text); expect lower accuracy on real reviews.
* `oracle.parquet` (true counterfactuals) is used **only** for validation/diagnostics, never as a training feature.
* Business assumptions (margin, redemption rate, comm cost, expected orders) live in `src/config.py` and are easy to change.

[↑ К русской версии](#ru)
