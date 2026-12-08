"""Сквозной конвейер обучения.

    python -m src.pipeline.train                # полный запуск: 50 тыс. клиентов
    python -m src.pipeline.train --quick        # небольшой пробный запуск

Этапы: данные -> SQL-витрина признаков -> NLP -> отток -> uplift + сегменты + симуляция прибыли -> A/B + CUPED
        -> генерация сообщений LLM + судья.  Всё отслеживается в MLflow, артефакты попадают в models/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from src.ab_test.cuped import analyze_experiment
from src.ab_test.simulate import design_summary, power_simulation
from src.config import (DISCOUNT_TIERS, GROSS_MARGIN, MAX_DISCOUNT, MLFLOW_TRACKING_URI, MODELS_DIR, NLP_EMBEDDING_COMPONENTS,
                        PROMO_DISCOUNT, RAW_DIR, REPORTS_DIR, SEED, SNAPSHOT_DATE)
from src.data.features import build_features
from src.data.generate import generate_dataset
from src.llm.evaluate import run_llm_eval
from src.ml.churn import cross_validate_churn, evaluate_churn, fit_churn
from src.ml.features import assemble, categorical_columns, feature_columns
from src.ml.metrics import qini_auc, qini_curve, uplift_at_k
from src.ml.policy import SEGMENTS, assign_segments, choose_discount_tier
from src.ml.simulate import compare_strategies, incremental_profit
from src.ml.uplift import LEARNERS
from src.nlp.model import NLPAnalyzer
from src.nlp.reducer import EmbeddingReducer
from src.nlp.train import train_nlp
from src.utils import plots
from src.utils.tracking import Tracker

CUPED_COVARIATE = "monetary"   # расходы за 12 месяцев до эксперимента


def _log(msg: str) -> None:
    print(f"[pipeline] {msg}", flush=True)


def run_training(
    n_customers: int = 50_000, regenerate: bool = False, data_dir: Optional[Path] = None, models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR, nlp_epochs: int = 3, cv_folds: int = 5, churn_iters: int = 400,
    n_llm_eval: int = 500, n_sims: int = 300, use_mlflow: bool = True, tracking_uri: str = MLFLOW_TRACKING_URI,
) -> Dict:
    t_start = time.time()
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(data_dir) / "raw" if data_dir else RAW_DIR
    proc_dir = (Path(data_dir) / "processed") if data_dir else RAW_DIR.parent / "processed"
    tracker = Tracker(use_mlflow, tracking_uri)
    results: Dict = {}

    with tracker.run("full_pipeline"):
        tracker.params({"n_customers": n_customers, "seed": SEED, "snapshot": SNAPSHOT_DATE, "nlp_epochs": nlp_epochs,
                        "cv_folds": cv_folds, "gross_margin": GROSS_MARGIN, "promo_discount": PROMO_DISCOUNT})

        # ------------------------------------------------------------------ данные + SQL-признаки
        exp_path = raw_dir / "experiment.parquet"
        if regenerate or not exp_path.exists() or len(pd.read_parquet(exp_path, columns=["customer_id"])) != n_customers:
            _log(f"generating synthetic dataset ({n_customers:,} customers)")
            generate_dataset(n_customers, SEED, raw_dir, SNAPSHOT_DATE)
        _log("building SQL feature store with DuckDB")
        feats = build_features(raw_dir, SNAPSHOT_DATE, proc_dir / "features.parquet")
        exp = pd.read_parquet(exp_path)
        oracle = pd.read_parquet(raw_dir / "oracle.parquet")
        df = feats.merge(exp[["customer_id", "treatment", "churned_60d", "post_revenue_60d"]], on="customer_id")
        df = df.merge(oracle[["customer_id", "true_uplift"]], on="customer_id")  # oracle используется ТОЛЬКО для валидации
        strat = df.treatment * 2 + df.churned_60d
        tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=0.3, stratify=strat, random_state=SEED)
        train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
        results["data"] = {"n_customers": len(df), "n_train": len(train), "n_test": len(test),
                           "churn_rate_control": float(df[df.treatment == 0].churned_60d.mean()),
                           "churn_rate_treated": float(df[df.treatment == 1].churned_60d.mean()),
                           "ate_retention_pp": float(100 * (df[df.treatment == 0].churned_60d.mean() - df[df.treatment == 1].churned_60d.mean()))}
        _log(f"data: {results['data']}")

        # ------------------------------------------------------------------ NLP
        with tracker.run("nlp_review_analyzer", nested=True):
            reviews = pd.read_parquet(raw_dir / "reviews.parquet")
            tr_ids, te_ids = set(train.customer_id), set(test.customer_id)
            r_tr, r_te = reviews[reviews.customer_id.isin(tr_ids)], reviews[reviews.customer_id.isin(te_ids)]
            tracker.params({"nlp_backbone": "prajjwal1/bert-tiny", "epochs": nlp_epochs, "n_train_reviews": len(r_tr)})
            _log(f"training NLP model on {len(r_tr):,} reviews")
            nlp_metrics = train_nlp(r_tr, r_te, models_dir / "nlp", epochs=nlp_epochs)
            tracker.metrics(nlp_metrics)
            results["nlp"] = nlp_metrics
            _log(f"nlp: {nlp_metrics}")
        analyzer = NLPAnalyzer.load(models_dir / "nlp")
        nlp_train = analyzer.analyze(train.review_text.tolist())
        nlp_test = analyzer.analyze(test.review_text.tolist())
        reducer = EmbeddingReducer(NLP_EMBEDDING_COMPONENTS).fit(nlp_train)
        reducer.save(models_dir / "reducer.joblib")
        x_train = assemble(train, nlp_train, reducer, reducer.pca.n_components_)
        x_test = assemble(test, nlp_test, reducer, reducer.pca.n_components_)
        cat_cols = categorical_columns()

        # ------------------------------------------------------------------ отток
        with tracker.run("churn_catboost", nested=True):
            ctrl_tr, ctrl_te = (train.treatment == 0).to_numpy(), (test.treatment == 0).to_numpy()
            xc, yc = x_train[ctrl_tr].reset_index(drop=True), train.churned_60d.to_numpy()[ctrl_tr]
            params = {"iterations": churn_iters}
            tracker.params({"model": "CatBoostClassifier", "cv_folds": cv_folds, "trained_on": "control customers only",
                            **params})
            _log(f"churn CV ({cv_folds}-fold) on {len(yc):,} control customers")
            cv = cross_validate_churn(xc, yc, cat_cols, cv_folds, params)
            model = fit_churn(xc, yc, cat_cols, params)
            test_m = evaluate_churn(model, x_test[ctrl_te], test.churned_60d.to_numpy()[ctrl_te], cv["f1_threshold"])
            # абляция: та же модель без NLP-признаков
            sql_cols = feature_columns(use_nlp=False)
            m_sql = fit_churn(xc[sql_cols], yc, categorical_columns(False), params)
            test_sql = evaluate_churn(m_sql, x_test[ctrl_te][sql_cols], test.churned_60d.to_numpy()[ctrl_te], cv["f1_threshold"])
            tracker.metrics({"cv_roc_auc_mean": cv["roc_auc_mean"], "cv_roc_auc_std": cv["roc_auc_std"],
                             "cv_pr_auc_mean": cv["pr_auc_mean"], "cv_f1_oof": cv["oof_f1"],
                             "test_roc_auc": test_m["roc_auc"], "test_pr_auc": test_m["pr_auc"], "test_f1": test_m["f1"],
                             "test_roc_auc_sql_only": test_sql["roc_auc"]})
            model.save_model(str(models_dir / "churn.cbm"))
            fi = pd.Series(model.get_feature_importance(), index=xc.columns).sort_values(ascending=False)
            results["churn"] = {"cv": {k: v for k, v in cv.items() if k != "folds"}, "cv_folds": cv["folds"],
                                "test": test_m, "test_sql_only": test_sql, "top_features": fi.head(10).round(2).to_dict()}
            _log(f"churn test: {test_m} | sql-only AUC {test_sql['roc_auc']:.4f}")
        churn_prob_test = model.predict_proba(x_test)[:, 1]

        # ------------------------------------------------------------------ uplift
        with tracker.run("uplift_models", nested=True):
            y_ret_tr, t_tr = 1 - train.churned_60d.to_numpy(), train.treatment.to_numpy()
            y_ret_te, t_te = 1 - test.churned_60d.to_numpy(), test.treatment.to_numpy()
            # внутреннее разбиение для выбора обучающегося (без подглядывания в тест)
            i_fit, i_val = train_test_split(np.arange(len(train)), test_size=0.2, stratify=t_tr * 2 + y_ret_tr, random_state=SEED)
            sel = {}
            for name, cls in LEARNERS.items():
                m = cls(cat_cols).fit(x_train.iloc[i_fit], y_ret_tr[i_fit], t_tr[i_fit])
                sel[name] = qini_auc(y_ret_tr[i_val], t_tr[i_val], m.predict(x_train.iloc[i_val])["uplift"].to_numpy())
            best = max(sel, key=sel.get)
            _log(f"uplift learner selection (val Qini AUC): {sel} -> {best}")
            fitted, preds, up_metrics = {}, {}, {}
            for name, cls in LEARNERS.items():
                m = cls(cat_cols).fit(x_train, y_ret_tr, t_tr)
                fitted[name], preds[name] = m, m.predict(x_test)
                u = preds[name]["uplift"].to_numpy()
                up_metrics[name] = {"qini_auc": qini_auc(y_ret_te, t_te, u), "uplift_at_30": uplift_at_k(y_ret_te, t_te, u, 0.3),
                                    "spearman_vs_true_ite": float(spearmanr(u, test.true_uplift)[0])}
            up_metrics["churn_score_baseline"] = {"qini_auc": qini_auc(y_ret_te, t_te, churn_prob_test),
                                                  "uplift_at_30": uplift_at_k(y_ret_te, t_te, churn_prob_test, 0.3)}
            up_metrics["oracle_reference"] = {"qini_auc": qini_auc(y_ret_te, t_te, test.true_uplift.to_numpy()),
                                              "uplift_at_30": uplift_at_k(y_ret_te, t_te, test.true_uplift.to_numpy(), 0.3)}
            up_metrics["selected_learner"] = best
            up_metrics["val_qini_auc"] = sel
            tracker.params({"selected_learner": best, "base_learner": "CatBoost"})
            tracker.metrics({k: v for k, v in up_metrics.items() if isinstance(v, dict)})
            results["uplift"] = up_metrics
            for n, m in fitted.items():
                m.save(models_dir / "uplift" / n)
            _log(f"uplift test metrics: {json.dumps({k: v for k, v in up_metrics.items() if k != 'val_qini_auc'}, default=float)}")

            # кривые
            curves = {n: qini_curve(y_ret_te, t_te, preds[n]["uplift"].to_numpy()) for n in LEARNERS}
            curves["churn"] = qini_curve(y_ret_te, t_te, churn_prob_test)
            curves["oracle"] = qini_curve(y_ret_te, t_te, test.true_uplift.to_numpy())
            plots.plot_qini(curves, fig_dir / "qini_curves.png")

            # ---- сегменты + уровни скидок на холдауте
            pu = preds[best]
            seg = assign_segments(pu["uplift"].to_numpy(), churn_prob_test)
            tiers = choose_discount_tier(pu["uplift"].to_numpy(), 1 - churn_prob_test, test.avg_order_value.to_numpy(), seg)
            scored = test[["customer_id", "first_name", "treatment", "churned_60d", "post_revenue_60d", "true_uplift"]].copy()
            scored["churn_prob"] = churn_prob_test
            scored["uplift"] = pu["uplift"].to_numpy()
            scored["segment"] = seg
            scored["discount_tier"] = tiers.discount_tier.to_numpy()
            scored["expected_profit"] = tiers.expected_profit.to_numpy()
            scored["nlp_category"] = x_test["nlp_category"].to_numpy()
            seg_rows = {}
            for s in SEGMENTS:
                g = scored[scored.segment == s]
                tt, cc = g[g.treatment == 1], g[g.treatment == 0]
                seg_rows[s] = {"n": len(g), "share": len(g) / len(scored), "mean_pred_uplift": float(g.uplift.mean()) if len(g) else np.nan,
                               "observed_uplift": float((1 - tt.churned_60d).mean() - (1 - cc.churned_60d).mean()) if len(tt) and len(cc) else np.nan,
                               "true_uplift_oracle": float(g.true_uplift.mean()) if len(g) else np.nan,
                               "baseline_churn": float(g.churn_prob.mean()) if len(g) else np.nan}
            seg_table = pd.DataFrame(seg_rows).T
            plots.plot_segments(seg_table, fig_dir / "segment_uplift.png")
            results["segments"] = seg_rows
            results["tier_distribution"] = scored[scored.segment == "persuadable"].discount_tier.value_counts(normalize=True).sort_index().to_dict()
            _log("segments:\n" + seg_table.round(3).to_string())

            # ---- симуляция прибыли (оценщик на основе RCT)
            rev, tt_ = test.post_revenue_60d.to_numpy(), t_te
            strategies = compare_strategies(rev, tt_, {"churn": churn_prob_test, "uplift": pu["uplift"].to_numpy()})
            pers_mask = (seg == "persuadable")
            pers = incremental_profit(rev, tt_, pers_mask)
            budget = 0.30
            headline = {}
            for name, c in strategies.items():
                row = c.iloc[(c.fraction - budget).abs().argmin()]
                headline[name] = {"profit_at_30pct": float(row.profit), "incremental_revenue": float(row.incremental_revenue),
                                  "discount_cost": float(row.discount_cost), "comm_cost": float(row.comm_cost),
                                  "best_profit": float(c.profit.max()), "best_fraction": float(c.loc[c.profit.idxmax(), "fraction"])}
            headline["persuadables_only"] = {"profit": pers["profit"], "n_targeted": pers["n"], "share": pers["n"] / len(test)}
            headline["n_holdout"] = len(test)
            results["profit"] = headline
            plots.plot_profit({k: v for k, v in strategies.items()}, fig_dir / "profit_curves.png", len(test))
            strategies_out = {k: v.round(2).to_dict("records") for k, v in strategies.items()}
            (reports_dir / "profit_curves.json").write_text(json.dumps(strategies_out))
            tracker.metrics({"profit": headline})
            _log("profit @30% budget: " + ", ".join(f"{k}=${v['profit_at_30pct']:,.0f}" for k, v in headline.items() if isinstance(v, dict) and "profit_at_30pct" in v))
            tracker.artifact(fig_dir, "figures")

        # ------------------------------------------------------------------ A/B + CUPED
        with tracker.run("ab_test_cuped", nested=True):
            y, xpre, tr = test.post_revenue_60d.to_numpy(), test[CUPED_COVARIATE].to_numpy(), test.treatment.to_numpy()
            exp_res = analyze_experiment(y, xpre, tr)
            sims = power_simulation(y, xpre, tr, sample_sizes=(500, 1000, 2000, 3500), n_sims=n_sims)
            design = design_summary(y, xpre, tr, exp_res.variance_reduction)
            plots.plot_cuped(sims, fig_dir / "cuped_power.png")
            results["ab_test"] = {"covariate": CUPED_COVARIATE, "analysis": exp_res.to_dict(), "design": design,
                                  "power_simulation": sims.round(3).to_dict("records")}
            tracker.metrics({"variance_reduction": exp_res.variance_reduction, "corr_pre_post": exp_res.corr,
                             "p_value_naive": exp_res.naive["p_value"], "p_value_cuped": exp_res.cuped["p_value"],
                             "ci_width_naive": exp_res.naive["ci_high"] - exp_res.naive["ci_low"],
                             "ci_width_cuped": exp_res.cuped["ci_high"] - exp_res.cuped["ci_low"]})
            _log(f"A/B: corr={exp_res.corr:.3f} variance reduction={exp_res.variance_reduction:.1%} "
                 f"p naive={exp_res.naive['p_value']:.4f} cuped={exp_res.cuped['p_value']:.4f}")

        # ------------------------------------------------------------------ генерация LLM + судья
        with tracker.run("llm_offer_generation_and_judge", nested=True):
            llm = run_llm_eval(scored, n=n_llm_eval, out_path=reports_dir / "llm_eval.json")
            results["llm_eval"] = llm["summary"]
            tracker.metrics({k: v for k, v in llm["summary"].items() if isinstance(v, (int, float))})
            _log(f"LLM judge: {llm['summary']}")

        # ------------------------------------------------------------------ сохранение артефактов
        scored.to_parquet(models_dir / "scored_holdout.parquet", index=False)
        store_cols = [c for c in feats.columns]
        feats[store_cols].to_parquet(models_dir / "feature_store.parquet", index=False)
        meta = {
            "feature_columns": list(x_train.columns), "categorical_columns": cat_cols,
            "n_emb": int(reducer.pca.n_components_), "f1_threshold": results["churn"]["cv"]["f1_threshold"],
            "uplift_learner": best, "snapshot": SNAPSHOT_DATE, "discount_tiers": list(DISCOUNT_TIERS),
            "max_discount": MAX_DISCOUNT, "metrics": {k: results[k] for k in ("churn", "uplift", "nlp")},
        }
        (models_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=float))
        results["runtime_seconds"] = time.time() - t_start
        (reports_dir / "results.json").write_text(json.dumps(results, indent=2, default=float))
        tracker.artifact(models_dir / "meta.json", "model_meta")
        tracker.artifact(models_dir / "nlp", "nlp_model")
        tracker.artifact(models_dir / "churn.cbm", "churn_model")
        tracker.artifact(models_dir / "uplift", "uplift_models")
        tracker.artifact(reports_dir / "results.json", "reports")
        _log(f"done in {results['runtime_seconds']:.0f}s")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-customers", type=int, default=50_000)
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--nlp-epochs", type=int, default=3)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--quick", action="store_true", help="small, fast smoke run")
    a = ap.parse_args()
    if a.quick:
        run_training(n_customers=3000, regenerate=True, nlp_epochs=1, cv_folds=3, churn_iters=100, n_llm_eval=100, n_sims=40,
                     use_mlflow=not a.no_mlflow)
    else:
        run_training(n_customers=a.n_customers, regenerate=a.regenerate, nlp_epochs=a.nlp_epochs, use_mlflow=not a.no_mlflow)
