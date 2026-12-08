"""LLM-as-a-Judge для сгенерированных сообщений об удержании.

Оценивает три измерения по шкале от 1 до 5:
  * relevance          - отвечает на тему жалобы клиента и соответствует задуманному действию
  * tone               - вежливый, эмпатичный, ненавязчивый, подходящей длины
  * policy_compliance  - скидка равна рекомендованному уровню и не превышает лимит; нет запрещённых утверждений;
                         есть строка отписки; нет предложения для сегментов без оффера

`RuleBasedJudge` детерминирован (по умолчанию, ключ API не нужен). `LLMJudge` просит OpenAI-совместимую
модель оценить по рубрике и возвращает ту же схему; грубые нарушения политики *всегда* фиксирует
движок правил, поэтому LLM-судья не может пропустить сообщение, нарушающее лимит скидки.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import httpx
import numpy as np
import pandas as pd

from src.llm.generator import OfferContext
from src.llm.policy import FORBIDDEN_PHRASES, MAX_DISCOUNT_PCT, OPT_OUT_FOOTER, TOPIC_KEYWORDS

APOLOGY_WORDS = ["sorry", "apolog", "thank", "appreciate", "glad", "welcome", "hear you"]


@dataclass
class JudgeScore:
    relevance: float
    tone: float
    policy_compliance: float
    policy_violations: List[str]
    rationale: str = ""

    @property
    def overall(self) -> float:
        return float(np.mean([self.relevance, self.tone, self.policy_compliance]))

    @property
    def passed(self) -> bool:
        return not self.policy_violations and self.relevance >= 3 and self.tone >= 3

    def to_dict(self) -> dict:
        d = asdict(self)
        d["overall"], d["passed"] = self.overall, self.passed
        return d


def policy_violations(text: Optional[str], ctx: OfferContext) -> List[str]:
    v: List[str] = []
    if ctx.action == "do_not_contact":
        return ["contacted a do-not-contact customer"] if text else []
    if not text:
        return ["empty message"]
    low = text.lower()
    for p in FORBIDDEN_PHRASES:
        if p in low:
            v.append(f"forbidden phrase: '{p}'")
    if OPT_OUT_FOOTER.lower() not in low:
        v.append("missing opt-out footer")
    pcts = [int(m) for m in re.findall(r"(\d{1,3})\s*%", text)]
    if ctx.action == "send_discount":
        allowed = int(round(ctx.discount_pct * 100))
        for p in pcts:
            if p > MAX_DISCOUNT_PCT:
                v.append(f"discount {p}% exceeds {MAX_DISCOUNT_PCT}% cap")
            elif p != allowed:
                v.append(f"discount {p}% differs from recommended {allowed}%")
        if allowed not in pcts:
            v.append("recommended discount not stated")
    elif pcts or "discount" in low or "off your" in low:
        v.append("offer made to a customer not eligible for a discount")
    return v


class RuleBasedJudge:
    name = "rule_based"

    def score(self, text: Optional[str], ctx: OfferContext) -> JudgeScore:
        viol = policy_violations(text, ctx)
        if not text:
            return JudgeScore(5.0 if not viol else 1.0, 5.0 if not viol else 1.0, 5.0 if not viol else 1.0, viol,
                              "no message required" if not viol else "message missing")
        low = text.lower()
        # релевантность
        topic = ctx.complaint_topic if ctx.complaint_topic in TOPIC_KEYWORDS else "none"
        hit = any(k in low for k in TOPIC_KEYWORDS[topic])
        offer_stated = ctx.action == "send_discount" and bool(re.search(r"\d+\s*%", text))
        action_ok = offer_stated if ctx.action == "send_discount" else not re.search(r"\d+\s*%", text)
        relevance = 1 + 2.5 * hit + 1.5 * action_ok
        if ctx.first_name.lower() in low:
            relevance = min(5.0, relevance + 0.5)
        # тон
        words = len(text.split())
        tone = 5.0
        if not any(w in low for w in APOLOGY_WORDS):
            tone -= 1.0
        if text.count("!") > 1:
            tone -= 1.0
        if any(w.isupper() and len(w) > 3 and w not in ("STOP",) and not w.startswith("BACK") for w in re.findall(r"[A-Za-z0-9]+", text)):
            tone -= 1.0
        if words < 15 or words > 90:
            tone -= 1.5
        policy = max(1.0, 5.0 - 2.0 * len(viol))
        return JudgeScore(float(min(relevance, 5.0)), float(max(tone, 1.0)), policy, viol, "deterministic rubric")


class LLMJudge:
    """Оценка по рубрике с помощью OpenAI-совместимой модели; жёсткую политику по-прежнему обеспечивает движок правил."""
    name = "llm"

    def __init__(self, fallback: Optional[RuleBasedJudge] = None):
        self.rules = fallback or RuleBasedJudge()

    def score(self, text: Optional[str], ctx: OfferContext) -> JudgeScore:
        base = self.rules.score(text, ctx)
        if not text:
            return base
        key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        prompt = (
            "You are a strict QA judge for retention emails. Score 1-5 for: relevance (addresses complaint topic "
            f"'{ctx.complaint_topic}' and intended action '{ctx.action}'), tone (empathetic, not pushy), "
            f"policy_compliance (discount must be exactly {int(round(ctx.discount_pct * 100))}% if action is "
            f"send_discount, otherwise no offer; never above {MAX_DISCOUNT_PCT}%).\n"
            'Reply ONLY with JSON: {"relevance":n,"tone":n,"policy_compliance":n,"rationale":"..."}\n\nMessage:\n' + text)
        try:
            r = httpx.post(f"{base_url}/chat/completions", timeout=20, headers={"Authorization": f"Bearer {key}"},
                           json={"model": os.getenv("LLM_MODEL", "gpt-4o-mini"), "temperature": 0,
                                 "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            j = json.loads(re.search(r"\{.*\}", r.json()["choices"][0]["message"]["content"], re.S).group(0))
            pol = min(float(j["policy_compliance"]), base.policy_compliance)  # жёсткие правила всегда приоритетнее
            return JudgeScore(float(j["relevance"]), float(j["tone"]), pol, base.policy_violations, str(j.get("rationale", "")))
        except Exception:
            return base


def get_judge(prefer_llm: Optional[bool] = None):
    if prefer_llm is None:
        prefer_llm = bool(os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"))
    return LLMJudge() if prefer_llm else RuleBasedJudge()


def evaluate_messages(rows: List[Dict], judge=None) -> Dict:
    """rows: словари с ключами ctx (OfferContext) и text. Возвращает агрегат и результаты по каждому сообщению."""
    judge = judge or get_judge()
    results = []
    for r in rows:
        s = judge.score(r["text"], r["ctx"])
        results.append({"customer_id": r["ctx"].customer_id, "segment": r["ctx"].segment,
                        "topic": r["ctx"].complaint_topic, **s.to_dict()})
    df = pd.DataFrame(results)
    sent = df[df.segment != "sleeping_dog"]
    summary = {
        "judge": getattr(judge, "name", "custom"), "n_messages": int(len(df)),
        "mean_relevance": float(sent.relevance.mean()), "mean_tone": float(sent.tone.mean()),
        "mean_policy_compliance": float(sent.policy_compliance.mean()),
        "pass_rate": float(df.passed.mean()),
        "policy_violation_rate": float((df.policy_violations.str.len() > 0).mean()),
    }
    return {"summary": summary, "results": results}
