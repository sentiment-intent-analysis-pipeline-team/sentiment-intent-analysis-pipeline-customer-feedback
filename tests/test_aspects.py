"""Clause splitting, aspect detection and combination rules (no models needed)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import aspects  # noqa: E402
from heuristics import detect_resolution_cue, detect_sarcasm_cue, lexicon_polarity  # noqa: E402
from textprep import clean_for_sentiment, duplicate_key, input_quality  # noqa: E402


def obs(text, sentiment, ftype, conf=0.8):
    return {"text": text, "sentiment": sentiment, "feedback_type": ftype, "sentiment_confidence": conf}


def test_splits_sentences_and_contrasts():
    parts = aspects.split_clauses(
        "The delivery was terrible, but the product itself is fantastic. Could you improve the packaging?")
    assert len(parts) == 3


def test_trailing_yet_is_not_a_contrast():
    assert aspects.split_clauses("It has not arrived yet.") == ["It has not arrived yet."]


def test_leading_concession_is_split():
    assert len(aspects.split_clauses("Although the wait was long, the food was great.")) == 2


def test_aspect_detection():
    assert aspects.detect_aspect("the delivery was terrible") == "delivery"
    assert aspects.detect_aspect("the product itself is fantastic") == "product"
    assert aspects.detect_aspect("Could you improve the packaging?") == "packaging"
    assert aspects.detect_aspect("hello there") == "general"


def test_requests_and_questions():
    assert aspects.is_request("Could you improve the packaging?")
    assert aspects.is_request("It would be great if you opened on Sundays.")
    assert not aspects.is_request("Do you have this in green?")
    assert aspects.is_problem_question("Why has my refund not arrived?")
    assert not aspects.is_problem_question("How do I update my number?")


def test_balanced_opinions_are_neutral_and_mixed():
    result = aspects.combine("x", [obs("delivery was bad", "negative", "complaint"),
                                   obs("product is good", "positive", "praise")])
    assert (result["sentiment"], result["feedback_type"]) == ("neutral", "mixed")


def test_minor_complaint_does_not_make_praise_mixed():
    result = aspects.combine("x", [obs("absolutely the best thing ever", "positive", "praise"),
                                   obs("the box was slightly dented", "negative", "complaint")])
    assert result["sentiment"] == "positive"


def test_reversal_takes_the_later_opinion():
    text = "I expected it to be awful but it is wonderful"
    result = aspects.combine(text, [obs("I expected it to be awful", "negative", "complaint"),
                                    obs("it is wonderful", "positive", "praise")])
    assert (result["sentiment"], result["reason"]) == ("positive", "reversal")


def test_single_polarity_is_not_overridden():
    assert aspects.combine("x", [obs("bad", "negative", "complaint"),
                                 obs("add a button", "neutral", "suggestion")]) is None


def test_unfixed_problems_are_not_resolutions():
    for text in ["My problem has still not been resolved.", "The bug has not been fixed",
                 "This needs to be fixed", "nobody has solved this"]:
        assert not detect_resolution_cue(text), text
    assert detect_resolution_cue("My issue was fixed quickly, thanks")


def test_lexicon_respects_negation():
    assert lexicon_polarity("the staff were not helpful") == "negative"
    assert lexicon_polarity("not bad") is None
    assert lexicon_polarity("the ear pads are uncomfortable") == "negative"


def test_sarcastic_opener():
    assert detect_sarcasm_cue("Oh lovely, another charge I never agreed to.")


def test_cleaning_keeps_negation():
    assert "not good" in clean_for_sentiment("This isn't good!")


def test_duplicate_key_ignores_punctuation_and_case():
    assert duplicate_key("Where is my CARD?!") == duplicate_key("where is my card")


def test_input_quality():
    assert input_quality("asdfgh qwerty zxcvb") == "gibberish"
    assert input_quality("这个产品很好") == "unsupported_language"
    assert input_quality("12345 !!!") == "empty"
    assert input_quality("The strengths of this product") is None
    assert input_quality("Ce produit est très mauvais et je suis déçu") == "unsupported_language"
    assert input_quality("El producto es muy malo pero gracias") == "unsupported_language"
    assert input_quality("ok") == input_quality("hmm ok") == "too_little_text"
    for usable in ["ok but the app crashes", "no refund yet", "very good", "ok 👍", "The café was great"]:
        assert input_quality(usable) is None, usable
