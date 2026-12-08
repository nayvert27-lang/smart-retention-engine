"""Генератор персонализированных сообщений об удержании.

Работает «из коробки» на детерминированных шаблонах. Если через переменные окружения настроен
OpenAI-совместимый эндпоинт (LLM_API_KEY / OPENAI_API_KEY, LLM_BASE_URL, LLM_MODEL), то сообщение
составляет LLM, проверяет его по политике коммуникаций и возвращается к шаблону, если черновик
нарушает политику или вызов завершился ошибкой.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from typing import Optional

import httpx

from src.config import MAX_DISCOUNT
from src.llm.policy import FORBIDDEN_PHRASES, MAX_DISCOUNT_PCT, OPT_OUT_FOOTER

ACTIONS = {"persuadable": "send_discount", "sure_thing": "loyalty_nudge", "lost_cause": "low_cost_winback",
           "sleeping_dog": "do_not_contact"}

TOPIC_LINES = {
    "high_price": "We hear you on pricing, and we want to make sure you feel you get real value from us.",
    "delivery_delay": "We're sorry your recent delivery didn't arrive as quickly as it should have.",
    "product_quality": "We're sorry the quality of your recent item fell short of our standards.",
    "customer_service": "We're sorry our support team was slower to help than you deserve.",
    "satisfied": "We're so glad you've enjoyed your orders with us.",
    "none": "It's been a little while, and we'd love to welcome you back.",
}
OFFER_LINES = {
    "high_price": "To help, here's {pct}% off your next order.",
    "delivery_delay": "To make it right, enjoy {pct}% off your next order, and we're prioritizing your shipping.",
    "product_quality": "To make it right, here's {pct}% off your next order, and our team will replace any faulty item.",
    "customer_service": "As an apology, here's {pct}% off your next order with priority support.",
    "satisfied": "As a thank-you, here's {pct}% off your next order.",
    "none": "To welcome you back, here's {pct}% off your next order.",
}
NO_OFFER_LINES = {
    "sure_thing": "Thanks for being a loyal customer; new arrivals picked for you are waiting on our site.",
    "lost_cause": "If there's anything we could do better, just reply and tell us. Your feedback genuinely helps.",
}
GREETINGS = ["Hi {name},", "Hello {name},", "Dear {name},"]


@dataclass
class OfferContext:
    customer_id: int
    segment: str
    discount_pct: float          # доля, например 0.10 -> 10%
    complaint_topic: str = "none"
    first_name: str = "there"

    @property
    def action(self) -> str:
        return ACTIONS.get(self.segment, "do_not_contact")


@dataclass
class GeneratedMessage:
    text: Optional[str]
    source: str                  # "template" | "llm" | "none" | "template_fallback"
    action: str
    discount_pct: float


def _variant(ctx: OfferContext, n: int) -> int:
    return int(hashlib.md5(str(ctx.customer_id).encode()).hexdigest(), 16) % n


def template_message(ctx: OfferContext) -> Optional[str]:
    """Детерминированное сообщение: один и тот же контекст всегда даёт один и тот же текст."""
    if ctx.action == "do_not_contact":
        return None
    greet = GREETINGS[_variant(ctx, len(GREETINGS))].format(name=ctx.first_name)
    topic = ctx.complaint_topic if ctx.complaint_topic in TOPIC_LINES else "none"
    pct = min(int(round(ctx.discount_pct * 100)), MAX_DISCOUNT_PCT)
    if ctx.action == "send_discount" and pct > 0:
        body = f"{TOPIC_LINES[topic]} {OFFER_LINES[topic].format(pct=pct)} Use code BACK{pct} at checkout within 14 days."
    else:
        body = f"{TOPIC_LINES[topic]} {NO_OFFER_LINES.get(ctx.segment, NO_OFFER_LINES['sure_thing'])}"
    return f"{greet} {body} {OPT_OUT_FOOTER}"


def _llm_configured() -> bool:
    return bool(os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"))


def violates_policy(text: str, ctx: OfferContext) -> bool:
    low = text.lower()
    if any(p in low for p in FORBIDDEN_PHRASES) or OPT_OUT_FOOTER.lower() not in low:
        return True
    pcts = [int(m) for m in re.findall(r"(\d{1,3})\s*%", text)]
    allowed = int(round(ctx.discount_pct * 100)) if ctx.action == "send_discount" else None
    if allowed is None:
        return len(pcts) > 0
    return any(p != allowed or p > MAX_DISCOUNT_PCT for p in pcts) or allowed not in pcts


def _call_llm(ctx: OfferContext, timeout: float = 20.0) -> str:
    key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    pct = int(round(ctx.discount_pct * 100))
    offer = f"Offer exactly {pct}% off the next order (code BACK{pct}, valid 14 days)." if ctx.action == "send_discount" \
        else "Do NOT mention any discount, percentage, or price reduction."
    system = ("You write short, warm, honest retention emails for an online retailer. Max 70 words. "
              "Never use pressure tactics, guarantees, or superlatives. Acknowledge the customer's complaint topic. "
              f"End with the exact sentence: {OPT_OUT_FOOTER}")
    user = f"Customer first name: {ctx.first_name}\nComplaint topic: {ctx.complaint_topic}\nSegment: {ctx.segment}\n{offer}"
    r = httpx.post(f"{base}/chat/completions", timeout=timeout,
                   headers={"Authorization": f"Bearer {key}"},
                   json={"model": model, "temperature": 0.4,
                         "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def generate_message(ctx: OfferContext, use_llm: Optional[bool] = None) -> GeneratedMessage:
    """Составляет сообщение. `use_llm=None` -> использовать LLM, только если настроен ключ API."""
    discount = min(ctx.discount_pct, MAX_DISCOUNT)
    ctx = OfferContext(ctx.customer_id, ctx.segment, discount, ctx.complaint_topic, ctx.first_name)
    if ctx.action == "do_not_contact":
        return GeneratedMessage(None, "none", ctx.action, 0.0)
    if use_llm is None:
        use_llm = _llm_configured()
    if use_llm:
        try:
            text = _call_llm(ctx)
            if not violates_policy(text, ctx):
                return GeneratedMessage(text, "llm", ctx.action, discount)
            source = "template_fallback"
        except Exception:
            source = "template_fallback"
    else:
        source = "template"
    return GeneratedMessage(template_message(ctx), source, ctx.action, discount)
