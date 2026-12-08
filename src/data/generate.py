"""Генератор синтетического датасета интернет-магазина.

Создаёт статистически согласованные таблицы (сохраняются в Parquet):

* customers         - демография и канал привлечения
* transactions      - 12 месяцев заказов с сезонностью и использованием скидок
* campaign_history  - прошлые промо-рассылки и отклик клиента
* reviews           - текстовые отзывы и обращения в поддержку (шаблонные + с шумом)
* experiment        - рандомизированный промо-тест (флаг воздействия) + 60-дневные исходы
* oracle            - истинные контрфакты (ТОЛЬКО для проверки uplift-моделей)

Всё определяют скрытые переменные, поэтому последующие модели решают реалистичную задачу:
вовлечённость (z_e) и динамика (z_t) определяют покупательское поведение и отток;
чувствительность к цене (P) определяет использование скидок, отклик на промо и
*гетерогенный эффект воздействия*; текст отзывов раскрывает темы жалоб, которые меняют
и риск оттока, и восприимчивость к скидкам.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.config import COMPLAINT_CATEGORIES, PROMO_DISCOUNT, RAW_DIR, SEED, SNAPSHOT_DATE

FIRST_NAMES = [
    "Alex", "Sam", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie", "Avery", "Quinn",
    "Maria", "Liam", "Olivia", "Noah", "Emma", "Lucas", "Sofia", "Ethan", "Mia", "Leo",
    "Anna", "Daniel", "Nina", "Omar", "Priya", "Chen", "Yuki", "Fatima", "Ivan", "Elena",
    "Carlos", "Hannah", "Marcus", "Zoe", "Victor", "Aisha", "Tom", "Lena", "Ravi", "Clara",
]
REGIONS = ["north", "south", "east", "west", "central"]
CHANNELS = ["organic", "paid_search", "social", "email", "referral"]
PRODUCT_CATEGORIES = ["apparel", "home", "beauty", "electronics", "sports"]

# --- банки текстов отзывов ----------------------------------------------------------
STRONG = {
    "satisfied": [
        "love the quality and the fast shipping", "great value, will definitely order again",
        "everything arrived perfectly and support was lovely", "really happy with my purchase",
        "excellent experience, highly recommend", "this is my favourite store now",
    ],
    "high_price": [
        "way too expensive compared to other shops", "prices keep going up and it is not worth the money",
        "i cannot justify paying this much for the same item",
        "found it cheaper elsewhere, very disappointed with the price", "shipping fees and prices are ridiculous",
    ],
    "delivery_delay": [
        "my order arrived two weeks late", "package still has not arrived and tracking is stuck",
        "delivery took forever and nobody told me why", "shipping was painfully slow and the parcel was delayed again",
        "late delivery ruined my plans",
    ],
    "product_quality": [
        "the item broke after two days", "poor quality, stitching came apart immediately",
        "product arrived damaged and looks cheap", "completely different from the photos and falls apart",
        "defective product, stopped working quickly",
    ],
    "customer_service": [
        "support never replied to my emails", "rude agent and no resolution to my refund request",
        "waited on hold for an hour and nobody helped", "nobody answered my ticket for days",
    ],
}
MILD = {
    "satisfied": ["it was fine, no complaints", "does the job, nothing special", "order was okay and arrived as expected"],
    "high_price": ["a bit pricey for what it is", "would buy more if there were discounts", "price is slightly higher than competitors"],
    "delivery_delay": ["delivery was a little slower than promised", "parcel came a few days late", "tracking updates were slow"],
    "product_quality": ["quality is so-so for the price", "material feels a bit flimsy", "small scratch on the item"],
    "customer_service": ["support was slow to respond", "had to contact support twice", "agent was not very helpful"],
}
GENERIC = ["ok", "arrived.", "meh", "not great, not terrible", "see subject", "item received", "nothing to add"]
OPENERS = ["", "", "Honestly, ", "Update: ", "Ordered last month. ", "Hi, ", "Review: ", "Ticket: "]
CLOSERS_NEG = ["", "", " Please fix this.", " Not sure I will order again.", " Would not recommend.", " ..."]
CLOSERS_POS = ["", "", " Thanks!", " Five stars.", " Will be back.", " Just my opinion."]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _typo(text: str, rng: np.random.Generator) -> str:
    words = text.split()
    if not words:
        return text
    i = int(rng.integers(len(words)))
    w = words[i]
    if len(w) > 3:
        j = int(rng.integers(1, len(w) - 1))
        w = w[:j] + w[j + 1:]  # убираем один символ
    words[i] = w
    return " ".join(words)


def _make_review(cat: str, sentiment: str, generic: bool, rng: np.random.Generator) -> str:
    if generic:
        return str(rng.choice(GENERIC))
    bank = MILD if sentiment == "neutral" else STRONG
    core = str(rng.choice(bank[cat]))
    closers = CLOSERS_POS if cat == "satisfied" else CLOSERS_NEG
    text = f"{rng.choice(OPENERS)}{core}{rng.choice(closers)}".strip()
    if rng.random() < 0.15:
        text = _typo(text, rng)
    return text


def _sample_categories(logits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    gumbel = -np.log(-np.log(rng.random(logits.shape)))
    return np.argmax(logits + gumbel, axis=1)


def generate_dataset(
    n_customers: int = 50_000, seed: int = SEED, out_dir: Path = RAW_DIR, snapshot: str = SNAPSHOT_DATE
) -> Dict[str, Path]:
    rng = np.random.default_rng(seed)
    snap = pd.Timestamp(snapshot)
    n = n_customers
    cid = np.arange(1, n + 1)

    # ---- скрытые характеристики клиентов ----------------------------------------
    z_e = rng.normal(size=n)                    # вовлечённость
    z_t = rng.normal(size=n)                    # динамика (недавняя активность относительно прошлой)
    price_sens = rng.beta(2, 3, size=n)         # чувствительность к цене P в (0,1)
    tenure = np.clip(rng.gamma(2.2, 260, size=n), 30, 1800).astype(int)
    base_value = np.exp(rng.normal(3.9, 0.45, size=n) + 0.15 * z_e)

    customers = pd.DataFrame({
        "customer_id": cid,
        "first_name": rng.choice(FIRST_NAMES, size=n),
        "signup_date": snap - pd.to_timedelta(tenure, unit="D"),
        "region": rng.choice(REGIONS, size=n, p=[0.25, 0.2, 0.2, 0.2, 0.15]),
        "acquisition_channel": rng.choice(CHANNELS, size=n, p=[0.3, 0.25, 0.2, 0.15, 0.1]),
        "age": np.clip(rng.normal(38, 12, size=n) - 2 * price_sens, 18, 80).astype(int),
    })

    # ---- транзакции (12 месяцев, сезонность, динамика) --------------------------
    active_days = np.minimum(tenure, 365)
    lam = np.exp(0.9 + 0.5 * z_e)
    n_orders = np.minimum(1 + rng.poisson(lam * np.minimum(1.0, active_days / 365 + 0.25)), 60)
    idx = np.repeat(np.arange(n), n_orders)
    g = np.exp(0.6 * z_t)[idx]
    act = active_days[idx]

    def season(days_ago: np.ndarray) -> np.ndarray:
        doy = (snap - pd.to_timedelta(days_ago, unit="D")).dayofyear.to_numpy()
        return (1 + 0.9 * np.exp(-0.5 * ((doy - 329) / 6) ** 2)      # Чёрная пятница
                + 0.5 * np.exp(-0.5 * ((doy - 350) / 12) ** 2)       # предпраздничный период
                + 0.12 * np.sin(2 * np.pi * doy / 365))

    wmax = 1.9
    days_ago = 1 + np.floor(act * rng.random(len(idx)) ** g).astype(int)
    for _ in range(6):  # отбор отбрасыванием для наложения сезонности
        reject = rng.random(len(idx)) > season(days_ago) / wmax
        if not reject.any():
            break
        days_ago[reject] = 1 + np.floor(act[reject] * rng.random(reject.sum()) ** g[reject]).astype(int)

    order_date = snap - pd.to_timedelta(days_ago, unit="D")
    amount = base_value[idx] * np.exp(rng.normal(0, 0.35, size=len(idx)))
    holiday = ((order_date.month == 11) & (order_date.day >= 20)) | (order_date.month == 12)
    p_disc = _sigmoid(-1.1 + 3.2 * (price_sens[idx] - 0.4) + 0.9 * np.asarray(holiday))
    has_disc = rng.random(len(idx)) < p_disc
    pct = rng.choice([0.05, 0.10, 0.15, 0.20, 0.25], size=len(idx), p=[0.15, 0.30, 0.30, 0.20, 0.05])
    transactions = pd.DataFrame({
        "order_id": np.arange(1, len(idx) + 1),
        "customer_id": cid[idx],
        "order_date": order_date,
        "amount": amount.round(2),
        "discount_amt": (amount * pct * has_disc).round(2),
        "category": rng.choice(PRODUCT_CATEGORIES, size=len(idx)),
    })

    # ---- прошлые кампании --------------------------------------------------------
    n_sent = np.minimum(rng.poisson(2.2, size=n), 6)
    cidx = np.repeat(np.arange(n), n_sent)
    p_resp = _sigmoid(-2.0 + 3.5 * (price_sens[cidx] - 0.4) + 0.3 * z_e[cidx])
    campaign_history = pd.DataFrame({
        "customer_id": cid[cidx],
        "sent_date": snap - pd.to_timedelta(rng.integers(20, 360, size=len(cidx)), unit="D"),
        "responded": (rng.random(len(cidx)) < p_resp).astype(int),
    })

    # ---- отзывы и обращения в поддержку ------------------------------------------
    has_review = rng.random(n) < _sigmoid(0.2 + 0.2 * z_e)
    logits = np.zeros((n, len(COMPLAINT_CATEGORIES)))
    logits[:, 0] = 0.4 + 1.0 * z_e + 0.8 * z_t - 1.5 * (price_sens - 0.4)       # доволен
    logits[:, 1] = -0.9 + 3.0 * (price_sens - 0.4)                              # высокая цена
    logits[:, 2] = -0.6                                                         # задержка доставки
    logits[:, 3] = -0.8                                                         # качество товара
    logits[:, 4] = -1.4                                                         # обслуживание клиентов
    cat_idx = _sample_categories(logits, rng)
    cat_names = np.array(COMPLAINT_CATEGORIES)[cat_idx]

    def build_reviews(mask: np.ndarray, cats: np.ndarray, max_days: int, min_days: int) -> pd.DataFrame:
        ids = np.where(mask)[0]
        rows = []
        for i in ids:
            c = cats[i]
            u = rng.random()
            if c == "satisfied":
                sent = "positive" if u < 0.88 else "neutral"
            else:
                sent = "negative" if u < 0.85 else "neutral"
            text = _make_review(c, sent, generic=rng.random() < 0.08, rng=rng)
            rows.append((cid[i], snap - pd.Timedelta(days=int(rng.integers(min_days, max_days))), text, c, sent))
        return pd.DataFrame(rows, columns=["customer_id", "review_date", "review_text", "category", "sentiment"])

    latest = build_reviews(has_review, cat_names, 60, 1)
    older_mask = has_review & (rng.random(n) < 0.15)
    older_cats = np.array(COMPLAINT_CATEGORIES)[_sample_categories(logits, rng)]
    older = build_reviews(older_mask, older_cats, 200, 61)
    reviews = pd.concat([latest, older], ignore_index=True)
    reviews.insert(0, "review_id", np.arange(1, len(reviews) + 1))

    # ---- механизм оттока + гетерогенный эффект воздействия -----------------------
    cat_flag = {c: (has_review & (cat_names == c)).astype(float) for c in COMPLAINT_CATEGORIES}
    logit0 = (-0.90 - 0.85 * z_e - 0.65 * z_t
              + 0.95 * cat_flag["delivery_delay"] + 0.75 * cat_flag["product_quality"]
              + 0.35 * cat_flag["high_price"] + 0.55 * cat_flag["customer_service"]
              - 0.55 * cat_flag["satisfied"] + rng.normal(0, 0.6, size=n))
    sleeping_dog = (z_e > 0.5) & (price_sens < 0.30)
    delta = (-2.2 * (price_sens - 0.22)                      # отзываются чувствительные к цене клиенты
             - 0.75 * cat_flag["high_price"] - 0.15 * cat_flag["delivery_delay"]
             + 0.45 * cat_flag["product_quality"] + 0.15 * cat_flag["satisfied"]
             + 0.60 * sleeping_dog)                          # лояльных покупателей по полной цене «приучают» к скидкам
    p_churn_c = _sigmoid(logit0)
    p_churn_t = _sigmoid(logit0 + delta)

    treatment = (rng.random(n) < 0.5).astype(int)
    churned = (rng.random(n) < np.where(treatment == 1, p_churn_t, p_churn_c)).astype(int)
    retained = 1 - churned
    n_post = 1 + rng.poisson(0.35 * lam)
    revenue = (retained * n_post * base_value * np.exp(rng.normal(0, 0.3, size=n))).round(2)

    experiment = pd.DataFrame({
        "customer_id": cid,
        "assignment_date": snap,
        "treatment": treatment,
        "discount_pct": treatment * PROMO_DISCOUNT,
        "churned_60d": churned,
        "post_revenue_60d": revenue,
    })
    ite = p_churn_c - p_churn_t  # истинный uplift удержания
    oracle = pd.DataFrame({
        "customer_id": cid, "p_churn_control": p_churn_c, "p_churn_treated": p_churn_t,
        "true_uplift": ite, "price_sensitivity": price_sens, "engagement": z_e,
    })

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {"customers": customers, "transactions": transactions, "campaign_history": campaign_history,
              "reviews": reviews, "experiment": experiment, "oracle": oracle}
    paths = {}
    for name, df in tables.items():
        p = out_dir / f"{name}.parquet"
        df.to_parquet(p, index=False)
        paths[name] = p
    return paths


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-customers", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    for k, v in generate_dataset(a.n_customers, a.seed).items():
        print(f"{k:18s} -> {v}")
