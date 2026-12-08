"""Собирает и выполняет три аналитических ноутбука (чтобы результаты были сохранены для просмотра на GitHub).

    python notebooks/build_notebooks.py          # сначала нужен `make train`
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent

SETUP = '''import sys, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, duckdb
import matplotlib.pyplot as plt
%matplotlib inline
plt.rcParams.update({"figure.figsize": (7, 4), "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
RAW = ROOT / "data" / "raw"
'''


def md(t):
    return nbf.v4.new_markdown_cell(t)


def code(t):
    return nbf.v4.new_code_cell(t)


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = cells
    n.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return n


# ----------------------------------------------------------------------------------------------------------
eda = nb([
    md("# 01 · EDA и SQL feature store\n\nИсследуем синтетический e-commerce датасет (50 тыс. клиентов) и показываем, как feature store строится на **DuckDB SQL прямо поверх Parquet-файлов**."),
    code(SETUP),
    md("## 1. Исходные таблицы"),
    code('''tables = {t: pd.read_parquet(RAW / f"{t}.parquet") for t in ["customers", "transactions", "campaign_history", "reviews", "experiment"]}
pd.DataFrame({k: {"rows": len(v), "columns": v.shape[1]} for k, v in tables.items()}).T'''),
    code('tables["transactions"].head()'),
    md("## 2. Сезонность в потоке заказов\nПики Black Friday и праздников заложены в генератор; проверяем дневной и месячный профиль."),
    code('''tx = tables["transactions"]
monthly = tx.groupby(tx.order_date.dt.to_period("M")).agg(orders=("order_id", "count"), revenue=("amount", "sum"))
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
monthly.orders.plot(kind="bar", ax=ax[0], color="#2563eb", title="Orders per month"); ax[0].set_xlabel("")
daily = tx.groupby(tx.order_date.dt.date).size()
daily.tail(90).plot(ax=ax[1], color="#dc2626", title="Daily orders (last 90 days)"); plt.tight_layout()'''),
    md("## 3. Поведение по скидкам — сырьё для «чувствительности к скидкам»"),
    code('''tx["disc_pct"] = tx.discount_amt / tx.amount
print("share of orders with a discount:", round((tx.discount_amt > 0).mean(), 3))
tx.loc[tx.disc_pct > 0, "disc_pct"].plot(kind="hist", bins=20, color="#7c3aed", title="Discount depth when a discount is used");'''),
    md("## 4. SQL feature store\nВесь feature engineering находится в [`sql/features.sql`](../sql/features.sql): RFM, скорость покупок за 7/30/90 дней, чувствительность к скидкам, исторический отклик на кампании (с Beta-сглаживанием) и последний отзыв."),
    code('print((ROOT / "sql" / "features.sql").read_text()[:2400], "\\n...")'),
    code('''from src.data.features import build_features
feats = build_features(RAW, out_path=None)
print(feats.shape)
feats.drop(columns=["review_text"]).describe().T[["mean", "std", "min", "max"]].round(2).head(25)'''),
    md("## 5. Ad-hoc SQL по Parquet\nDuckDB позволяет опрашивать файлы напрямую — например, предсказывает ли recency отток в контрольной группе?"),
    code('''con = duckdb.connect()
con.execute(f"CREATE VIEW exp AS SELECT * FROM read_parquet('{RAW}/experiment.parquet')")
con.register("feats", feats)
con.execute("""
SELECT CASE WHEN recency_days <= 30 THEN '1) <=30d' WHEN recency_days <= 90 THEN '2) 31-90d'
            WHEN recency_days <= 180 THEN '3) 91-180d' ELSE '4) >180d' END AS recency_bucket,
       COUNT(*) AS customers, ROUND(AVG(churned_60d), 3) AS churn_rate
FROM feats JOIN exp USING (customer_id)
WHERE treatment = 0
GROUP BY 1 ORDER BY 1
""").df()'''),
    md("## 6. Рандомизировано ли промо? (баланс ковариат)"),
    code('''m = feats.merge(tables["experiment"], on="customer_id")
cols = ["recency_days", "frequency", "monetary", "avg_order_value", "discount_order_share", "promo_response_rate", "tenure_days"]
smd = {c: (m[m.treatment == 1][c].mean() - m[m.treatment == 0][c].mean()) / np.sqrt((m[m.treatment == 1][c].var() + m[m.treatment == 0][c].var()) / 2) for c in cols}
pd.Series(smd, name="standardized mean difference").round(3).to_frame().T'''),
    md("Стандартизованные разности средних ≈ 0 по всем ковариатам, как и ожидается в рандомизированном эксперименте.\n\n## 7. Отзывы и обращения (вход для NLP)"),
    code('''rev = tables["reviews"]
print(rev.category.value_counts(normalize=True).round(3).to_dict())
rev.sample(10, random_state=3)[["review_text", "category", "sentiment"]]'''),
    code('''# темы жалоб связаны с оттоком и восприимчивостью к промо
x = feats.merge(rev.sort_values("review_date").groupby("customer_id").tail(1)[["customer_id", "category"]], on="customer_id", how="left").merge(tables["experiment"], on="customer_id")
x["category"] = x.category.fillna("no_review")
g = x.groupby("category").apply(lambda d: pd.Series({"n": len(d), "churn_control": d[d.treatment == 0].churned_60d.mean(),
        "promo_effect_pp": 100 * (d[d.treatment == 0].churned_60d.mean() - d[d.treatment == 1].churned_60d.mean())}))
g.round(3)'''),
])

# ----------------------------------------------------------------------------------------------------------
ml = nb([
    md("# 02 · Отток, uplift, сегменты и прибыль\n\nЗагружаем артефакты `make train`: модели NLP, оттока и uplift, а также проскоренный 30% холдаут (15 000 клиентов из рандомизированного промо-теста)."),
    code(SETUP + '''from src.ml.metrics import qini_curve, qini_auc, uplift_at_k
res = json.loads((ROOT / "reports" / "results.json").read_text())
scored = pd.read_parquet(ROOT / "models" / "scored_holdout.parquet")
print("holdout customers:", len(scored))'''),
    md("## 1. NLP-анализатор отзывов (bert-tiny, multi-task)"),
    code('pd.Series(res["nlp"]).round(4).to_frame("validation")'),
    md("## 2. Модель оттока (CatBoost, стратифицированная 5-fold CV, обучение на контрольной группе)"),
    code('''cv = pd.DataFrame(res["churn"]["cv_folds"])
display(cv.round(4))
pd.DataFrame({"CatBoost (SQL + NLP)": res["churn"]["test"], "CatBoost (SQL only)": res["churn"]["test_sql_only"]}).round(4)'''),
    code('pd.Series(res["churn"]["top_features"]).sort_values().plot(kind="barh", color="#2563eb", title="Top churn features (CatBoost importance)");'),
    md("## 3. Uplift: T-learner, X-learner и ранжирование по churn score\nЧем выше Qini AUC, тем лучше модель ранжирует клиентов по *инкрементальному* эффекту."),
    code('''up = pd.DataFrame(res["uplift"]).T.drop(index=["selected_learner", "val_qini_auc"], errors="ignore")
display(up.round(4)); print("selected:", res["uplift"]["selected_learner"])'''),
    code('''y = 1 - scored.churned_60d.values; t = scored.treatment.values
fig, ax = plt.subplots()
for name, s, c in [("uplift (selected)", scored.uplift.values, "#2563eb"), ("churn probability", scored.churn_prob.values, "#f59e0b"), ("oracle (true ITE)", scored.true_uplift.values, "#16a34a")]:
    x_, q_ = qini_curve(y, t, s); ax.plot(x_, q_, label=f"{name}  AUC={qini_auc(y, t, s):.4f}", color=c)
ax.plot([0, 1], [0, q_[-1]], ":", color="gray", label="random"); ax.legend(frameon=False)
ax.set_xlabel("fraction targeted"); ax.set_ylabel("incremental retained / customer"); ax.set_title("Qini curves (holdout)");'''),
    md("## 4. Сегменты — проверка по рандомизированной контрольной группе\n`observed_uplift` измерен по RCT внутри каждого предсказанного сегмента; `true_uplift_oracle` — истинные значения симулятора. У persuadables большой положительный эффект; **у sleeping dogs — отрицательный**."),
    code('pd.DataFrame(res["segments"]).T.round(3)'),
    code('''seg = pd.DataFrame(res["segments"]).T
seg.observed_uplift.mul(100).plot(kind="bar", color=["#16a34a", "#2563eb", "#6b7280", "#dc2626"], title="Observed promo effect on retention (pp)", rot=0); plt.axhline(0, color="k", lw=.8);'''),
    md("## 5. Политика уровней скидки\nУровни {0, 5, 10, 15, 20}% с жёстким лимитом 20%; для каждого persuadable выбирается уровень с максимальной ожидаемой инкрементальной прибылью (допущения — в README)."),
    code('''p = scored[scored.segment == "persuadable"]
print(p.discount_tier.value_counts(normalize=True).sort_index().round(3).to_dict())
p.groupby("discount_tier").agg(n=("customer_id", "count"), mean_uplift=("uplift", "mean"), mean_churn=("churn_prob", "mean")).round(3)'''),
    md("## 6. Чистая инкрементальная прибыль: случайный отбор, только отток и uplift-таргетинг\nОценивается по RCT (оценка не опирается на модельные допущения): *инкрементальная выручка × маржа − стоимость скидки − стоимость коммуникации*."),
    code('''curves = {k: pd.DataFrame(v) for k, v in json.loads((ROOT / "reports" / "profit_curves.json").read_text()).items()}
fig, ax = plt.subplots()
for k, c in [("uplift", "#2563eb"), ("churn", "#f59e0b"), ("random", "#6b7280")]:
    ax.plot(curves[k].fraction, curves[k].profit, label=k, color=c, lw=2)
ax.axhline(0, color="k", lw=.8); ax.legend(frameon=False); ax.set_xlabel("fraction targeted"); ax.set_ylabel("net incremental profit ($)")
ax.set_title("Profit vs targeting depth (15k holdout customers)")
pd.DataFrame({k: v for k, v in res["profit"].items() if isinstance(v, dict) and "profit_at_30pct" in v}).T.round(0)'''),
])

# ----------------------------------------------------------------------------------------------------------
ab = nb([
    md("# 03 · Дизайн A/B-теста, анализ и CUPED\n\nАнализ мощности → разбор промо-RCT на холдауте → снижение дисперсии через CUPED → Monte-Carlo симуляция мощности."),
    code(SETUP + '''from src.ab_test.power import sample_size_means, sample_size_proportions, mde_means, power_means
from src.ab_test.cuped import analyze_experiment, cuped_adjust
from src.ab_test.simulate import power_simulation, design_summary
scored = pd.read_parquet(ROOT / "models" / "scored_holdout.parquet")
feats = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
d = scored[["customer_id", "treatment", "post_revenue_60d"]].merge(feats[["customer_id", "monetary", "spend_90d"]], on="customer_id")
print(len(d), "holdout customers;", d.treatment.mean().round(3), "treated share")'''),
    md("## 1. Дизайн: размер выборки и MDE\nДо запуска теста отвечаем на вопрос: сколько клиентов нужно в каждой группе?"),
    code('''ctrl = d[d.treatment == 0].post_revenue_60d
sigma, mean = ctrl.std(), ctrl.mean()
print(f"control mean revenue ${mean:.1f}, sd ${sigma:.1f}")
rows = [{"relative MDE": f"{r:.0%}", "abs MDE ($)": round(r * mean, 2), "n per arm (naive)": sample_size_means(sigma, r * mean)} for r in (0.02, 0.03, 0.05, 0.10)]
display(pd.DataFrame(rows))
print("retention (proportion) metric, 65% baseline, +3pp lift -> n per arm:", sample_size_proportions(0.65, 0.03))
print("MDE with 5,000 per arm: $", round(mde_means(sigma, 5000), 2))'''),
    md("## 2. Анализ проведённого эксперимента: t-тест Уэлча, bootstrap CI, CUPED\nCUPED использует в качестве ковариаты траты за 12 месяцев до эксперимента (`monetary`): `Y_cuped = Y − θ (X − mean(X))`, `θ = Cov(Y, X)/Var(X)`."),
    code('''r = analyze_experiment(d.post_revenue_60d.values, d.monetary.values, d.treatment.values, n_boot=2000)
table = pd.DataFrame({"naive": r.naive, "CUPED": r.cuped}).T
table["bootstrap CI"] = [f"[{r.bootstrap_naive['ci_low']:.2f}, {r.bootstrap_naive['ci_high']:.2f}]", f"[{r.bootstrap_cuped['ci_low']:.2f}, {r.bootstrap_cuped['ci_high']:.2f}]"]
display(table.round(4))
print(f"corr(pre, post) = {r.corr:.3f}  ->  variance reduction = {r.variance_reduction:.1%}  (theta = {r.theta:.3f})")'''),
    code('''fig, ax = plt.subplots(figsize=(7, 2.6))
for i, (name, x, c) in enumerate([("naive", r.naive, "#6b7280"), ("CUPED", r.cuped, "#2563eb")]):
    ax.errorbar(x["diff"], i, xerr=[[x["diff"] - x["ci_low"]], [x["ci_high"] - x["diff"]]], fmt="o", color=c, capsize=5, label=name)
ax.axvline(0, color="k", lw=.8); ax.set_yticks([0, 1]); ax.set_yticklabels(["naive", "CUPED"]); ax.set_xlabel("estimated lift in 60-day revenue per customer ($), 95% CI")
ax.set_title("Same data, tighter interval with CUPED");'''),
    md("## 3. Monte-Carlo: мощность и доля ложноположительных\nМногократно берём подвыборки из холдаута RCT. `fpr_*` получены из A/A-тестов (контроль против контроля) и должны быть около 5% для обеих оценок."),
    code('''sim = power_simulation(d.post_revenue_60d.values, d.monetary.values, d.treatment.values, sample_sizes=(500, 1000, 2000, 3500), n_sims=300)
display(sim.round(3))
fig, ax = plt.subplots()
ax.plot(sim.n_per_arm, sim.power_naive, "o-", label="naive Welch", color="#6b7280"); ax.plot(sim.n_per_arm, sim.power_cuped, "o-", label="CUPED + Welch", color="#2563eb")
ax.set_xlabel("customers per arm"); ax.set_ylabel("empirical power"); ax.legend(frameon=False); ax.set_title("CUPED buys extra power at no extra cost");'''),
    md("## 4. Перевод на язык бизнеса\nСнижение дисперсии на 25% означает, что тому же тесту нужно примерно на 25% меньше клиентов — или при том же трафике он ловит эффект примерно на 13% меньше."),
    code('''vr = r.variance_reduction
print("n per arm to detect a 3% relative lift:  naive =", sample_size_means(sigma, 0.03 * mean), " CUPED =", sample_size_means(sigma * np.sqrt(1 - vr), 0.03 * mean))
print("MDE at 5k/arm:  naive $%.2f   CUPED $%.2f" % (mde_means(sigma, 5000), mde_means(sigma * np.sqrt(1 - vr), 5000)))'''),
])


def build():
    ep = ExecutePreprocessor(timeout=900, kernel_name="python3")
    for name, n in [("01_eda_sql_features", eda), ("02_churn_uplift_profit", ml), ("03_ab_testing_cuped", ab)]:
        ep.preprocess(n, {"metadata": {"path": str(HERE)}})
        nbf.write(n, HERE / f"{name}.ipynb")
        print("built", name)


if __name__ == "__main__":
    build()
