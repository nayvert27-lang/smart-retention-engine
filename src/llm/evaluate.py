"""CLI: генерирует сообщения для оценённых клиентов и оценивает их судьёй.

    python -m src.llm.evaluate --n 500
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import MODELS_DIR, REPORTS_DIR
from src.llm.generator import OfferContext, generate_message
from src.llm.judge import evaluate_messages, get_judge
from src.ml.policy import resolve_action


def run_llm_eval(scored: pd.DataFrame, n: int = 500, seed: int = 0, out_path: Path = None) -> dict:
    """`scored` должен содержать: customer_id, first_name, segment, discount_tier, nlp_category."""
    sample = scored.sample(min(n, len(scored)), random_state=seed)
    rows = []
    for r in sample.itertuples():
        topic = r.nlp_category
        msg_segment, _ = resolve_action(r.segment, float(r.discount_tier))
        ctx = OfferContext(int(r.customer_id), msg_segment, float(r.discount_tier), topic, r.first_name)
        msg = generate_message(ctx)
        rows.append({"ctx": ctx, "text": msg.text, "source": msg.source})
    report = evaluate_messages(rows, get_judge())
    report["summary"]["generator_sources"] = pd.Series([r["source"] for r in rows]).value_counts().to_dict()
    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"summary": report["summary"], "examples": report["results"][:25]}, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    path = MODELS_DIR / "scored_holdout.parquet"
    if not path.exists():
        raise SystemExit("Run `make train` first (it writes models/scored_holdout.parquet).")
    rep = run_llm_eval(pd.read_parquet(path), a.n, out_path=REPORTS_DIR / "llm_eval.json")
    print(json.dumps(rep["summary"], indent=2))
