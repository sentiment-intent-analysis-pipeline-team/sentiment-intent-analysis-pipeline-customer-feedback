"""The result contract that the website, API and Streamlit app depend on."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from pipeline import analyze_feedback  # noqa: E402

# Keys returned by the original pipeline (commit d1aef61). All must remain.
ORIGINAL_KEYS = {
    "original_text", "normalized_text", "cleaned_text", "sentiment", "sarcasm_detected",
    "resolution_detected", "negated_positive_detected", "wrong_item_detected", "malfunction_detected",
    "negative_event_detected", "damage_detected", "structural_neutral_correction", "hypothetical_query",
    "type_correction", "sentiment_confidence", "intent", "intent_confidence", "feedback_type",
    "feedback_type_confidence",
}
SENTIMENTS = {"positive", "negative", "neutral"}
TYPES = {"complaint", "praise", "suggestion", "query", "mixed"}


@pytest.mark.parametrize("text", [
    "Great product", "The checkout is not working.", "ok", "😍", "asdfgh qwerty", "x" * 1000,
    "这个产品很好", "!!!", "The delivery was late. The box was damaged. Please fix this. Why?" * 5,
])
def test_contract_holds_for_awkward_input(text):
    r = analyze_feedback(text)
    assert ORIGINAL_KEYS <= set(r)
    assert r["original_text"] == text
    assert r["sentiment"] in SENTIMENTS
    assert r["feedback_type"] in TYPES
    for key in ("sentiment_confidence", "intent_confidence", "feedback_type_confidence"):
        assert 0.0 <= r[key] <= 1.0
    assert isinstance(r["needs_review"], bool)
    assert isinstance(r["aspects"], list) and len(r["aspects"]) <= 12


def test_three_part_example_keeps_every_observation():
    r = analyze_feedback(
        "The delivery was terrible, but the product itself is fantastic. Could you improve the packaging?")
    assert (r["sentiment"], r["feedback_type"]) == ("neutral", "mixed")
    found = {(a["aspect"], a["sentiment"], a["feedback_type"]) for a in r["aspects"]}
    assert found == {("delivery", "negative", "complaint"), ("product", "positive", "praise"),
                     ("packaging", "neutral", "suggestion")}


@pytest.mark.parametrize("text,sentiment,ftype", [
    ("The product is excellent, but the delivery was terrible.", "neutral", "mixed"),
    ("The checkout is not working.", "negative", "complaint"),
    ("My issue is still not resolved.", "negative", "complaint"),
    ("The bug has not been fixed.", "negative", "complaint"),
    ("How do I change my delivery address?", "neutral", "query"),
    ("Could you add a wishlist feature?", "neutral", "suggestion"),
    ("Thank you, the support team was very helpful.", "positive", "praise"),
])
def test_core_behaviour(text, sentiment, ftype):
    r = analyze_feedback(text)
    assert (r["sentiment"], r["feedback_type"]) == (sentiment, ftype)


def test_confidences_are_independent():
    r = analyze_feedback("How do I change my delivery address?")
    assert r["sentiment_confidence"] != r["feedback_type_confidence"]


def test_unreadable_input_is_flagged_with_zero_confidence():
    r = analyze_feedback("asdfgh qwerty zxcvb")
    assert r["needs_review"] and r["sentiment_confidence"] == 0 and r["review_reasons"] == ["gibberish"]


def test_rule_decisions_are_labelled():
    r = analyze_feedback("The product is excellent, but the delivery was terrible.")
    assert r["sentiment_confidence_source"] == "clause_analysis"
