import pytest

from src.config import MAX_DISCOUNT
from src.llm import generator
from src.llm.generator import OfferContext, generate_message, template_message
from src.llm.judge import RuleBasedJudge, evaluate_messages


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    for k in ("LLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)


def ctx(seg="persuadable", d=0.10, topic="high_price"):
    return OfferContext(11, seg, d, topic, "Ana")


def test_template_is_deterministic_and_personalized():
    a, b = generate_message(ctx()), generate_message(ctx())
    assert a.text == b.text and a.source == "template"
    assert "Ana" in a.text and "10%" in a.text and "Reply STOP" in a.text


def test_discount_cap_is_enforced_by_generator():
    m = generate_message(ctx(d=0.40))
    assert "20%" in m.text and "40%" not in m.text and m.discount_pct <= MAX_DISCOUNT


def test_no_message_for_sleeping_dogs_and_no_offer_for_others():
    assert generate_message(ctx("sleeping_dog", 0.1)).text is None
    for seg in ("sure_thing", "lost_cause"):
        text = generate_message(ctx(seg, 0.1)).text
        assert "%" not in text and "discount" not in text.lower()


def test_topic_specific_content():
    assert "deliver" in generate_message(ctx(topic="delivery_delay")).text.lower()
    assert "quality" in generate_message(ctx(topic="product_quality")).text.lower()


def test_judge_scores_good_messages_high_and_flags_violations():
    j, c = RuleBasedJudge(), ctx()
    good = j.score(generate_message(c).text, c)
    assert good.passed and good.overall >= 4.5 and not good.policy_violations
    bad = j.score("HURRY!! Get 40% off, guaranteed!!", c)
    assert not bad.passed and bad.policy_compliance <= 1.5
    assert any("cap" in v for v in bad.policy_violations)
    assert j.score("Hi Ana, 15% off for you. Reply STOP to opt out.", c).policy_violations  # неверный уровень
    assert j.score("We have a 10% discount for you", ctx("sure_thing", 0)).policy_violations
    assert j.score("hello", ctx("sleeping_dog", 0)).policy_violations


def test_llm_output_violating_policy_falls_back_to_template(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "dummy")
    monkeypatch.setattr(generator, "_call_llm", lambda c: "Amazing 50% off, guaranteed! Reply STOP to opt out.")
    m = generate_message(ctx())
    assert m.source == "template_fallback" and "50%" not in m.text


def test_llm_errors_fall_back_and_valid_llm_output_is_used(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "dummy")
    def boom(c): raise RuntimeError("network down")
    monkeypatch.setattr(generator, "_call_llm", boom)
    assert generate_message(ctx()).source == "template_fallback"
    monkeypatch.setattr(generator, "_call_llm", lambda c: "Hi Ana, sorry about the prices. Enjoy 10% off. Reply STOP to opt out.")
    assert generate_message(ctx()).source == "llm"


def test_batch_evaluation_summary():
    rows = [{"ctx": ctx(), "text": template_message(ctx())}, {"ctx": ctx("sleeping_dog", 0), "text": None}]
    rep = evaluate_messages(rows, RuleBasedJudge())
    assert rep["summary"]["pass_rate"] == 1.0 and rep["summary"]["policy_violation_rate"] == 0.0
