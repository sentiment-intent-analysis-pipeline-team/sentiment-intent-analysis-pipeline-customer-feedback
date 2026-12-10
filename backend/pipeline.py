import os
import nltk
nltk.download('stopwords', quiet=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # this file's own folder (backend/)
MODELS_DIR = os.path.join(BASE_DIR, '..', 'models')     # go up one level, into models/

import json
import re
import spacy
import joblib
from nltk.corpus import stopwords

# All rule-based logic lives in heuristics.py (plain Python, unit tested in
# test_heuristics.py). The detect_* functions are re-exported here so any
# existing code that does `from pipeline import detect_sarcasm_cue` still works.
try:
    from heuristics import (
        detect_sarcasm_cue, detect_resolution_cue, detect_negated_positive,
        detect_wrong_item_cue, detect_malfunction_cue, detect_negative_event_cue,
        detect_damage_cue, has_unnegated_negative_context, resolve_labels, has_polar_words, lexicon_polarity,
    )
    from textprep import clean_for_sentiment, light_clean, input_quality
    from aspects import analyse_clauses, combine, is_request, is_question, is_problem_question
    import sarcasm
except ImportError:  # imported as a package, e.g. backend.pipeline
    from .heuristics import (
        detect_sarcasm_cue, detect_resolution_cue, detect_negated_positive,
        detect_wrong_item_cue, detect_malfunction_cue, detect_negative_event_cue,
        detect_damage_cue, has_unnegated_negative_context, resolve_labels, has_polar_words, lexicon_polarity,
    )
    from .textprep import clean_for_sentiment, light_clean, input_quality
    from .aspects import analyse_clauses, combine, is_request, is_question, is_problem_question
    from . import sarcasm
# Informal-language normalizer (emojis, slang, typos, ok/k/kk, stretched words).
# Optional: if normalize.py is missing the pipeline behaves exactly as before.
try:
    from normalize import normalize_text
except ImportError:
    try:
        from .normalize import normalize_text
    except ImportError:
        normalize_text = None
# Load models once when this file is imported (not every time a function is called)
nlp = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
stop_words = set(stopwords.words('english'))

with open(os.path.join(MODELS_DIR, 'model_card.json'), 'r', encoding='utf-8') as f:
    MODEL_CARD = json.load(f)
MODEL_VERSION = MODEL_CARD.get('model_version', 'unknown')

sentiment_model = joblib.load(os.path.join(MODELS_DIR, 'sentiment_model.pkl'))
sentiment_vectorizer = joblib.load(os.path.join(MODELS_DIR, 'sentiment_vectorizer.pkl'))

SENTIMENT_LABELS = ['negative', 'neutral', 'positive']

intent_model = joblib.load(os.path.join(MODELS_DIR, 'intent_model.pkl'))
intent_vectorizer = joblib.load(os.path.join(MODELS_DIR, 'intent_vectorizer.pkl'))
TOPIC_PREPROCESSING = MODEL_CARD['topic']['preprocessing']

# Feedback-type model (complaint / praise / suggestion / query): this is the
# user-facing "intent". The 106+ class model above is the detailed topic.
type_model = joblib.load(os.path.join(MODELS_DIR, 'type_model.pkl'))
type_vectorizer = joblib.load(os.path.join(MODELS_DIR, 'type_vectorizer.pkl'))

SENTIMENT_THRESHOLD = MODEL_CARD['sentiment']['review_threshold']
TYPE_THRESHOLD = MODEL_CARD['type']['review_threshold']
MAX_ASPECTS = 12
# A sarcastic reading below this probability is still reported, but flagged.
SARCASM_REVIEW_BELOW = 0.8

_ACKNOWLEDGEMENT = re.compile(r"(?:k+|ok(?:k|ie|ay)?|noted|alright)[\s.!?,]*")


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()

    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if token.text not in stop_words and len(token.text) > 1]
    return ' '.join(tokens)


def _probabilities(model, vectorizer, prepared):
    proba = model.predict_proba(vectorizer.transform([prepared]))[0]
    return {str(c): float(p) for c, p in zip(model.classes_, proba)}


def _apply_lexicon(text, final):
    """Where the opinion words point clearly one way and no stronger rule has
    spoken, let them settle the polarity; questions and requests are left alone."""
    flags = final['flags']
    if (flags['resolution'] or flags['sarcasm'] or final['mixed_feedback']
            or final['hypothetical_query'] or is_request(text)
            or (is_question(text) and not is_problem_question(text))):
        return
    polarity = lexicon_polarity(text)
    if not polarity or polarity == final['sentiment']:
        return
    final['sentiment'] = polarity
    final['feedback_type'] = 'complaint' if polarity == 'negative' else 'praise'


def _score(text):
    """Both user-facing models plus the single-message rule layer, for one piece
    of (already normalized) text. Used for whole messages and for clauses."""
    sentiment_p = _probabilities(sentiment_model, sentiment_vectorizer, clean_for_sentiment(text))
    type_p = _probabilities(type_model, type_vectorizer, light_clean(text))
    model_sentiment = max(sentiment_p, key=sentiment_p.get)
    model_type = max(type_p, key=type_p.get)
    final = resolve_labels(text, model_sentiment, sentiment_p[model_sentiment],
                           model_type, type_p[model_type])
    _apply_lexicon(text, final)
    return {
        "sentiment": final['sentiment'],
        "feedback_type": final['feedback_type'],
        # Confidence is always the calibrated probability the model gives to the
        # label actually reported, never a fixed number set by a rule.
        "sentiment_confidence": sentiment_p.get(final['sentiment'], 0.0),
        "feedback_type_confidence": type_p.get(final['feedback_type'], 0.0),
        "model_sentiment": model_sentiment,
        "model_type": model_type,
        "sentiment_probabilities": sentiment_p,
        "type_probabilities": type_p,
        "rules": final,
    }


def _apply_structure(text, whole, observations):
    """Rules based on the shape of the message. Returns (sentiment, type, reason)
    or None when the whole-message result should stand."""
    sentiment, ftype = whole["sentiment"], whole["feedback_type"]
    flags = whole["rules"]["flags"]
    if _ACKNOWLEDGEMENT.fullmatch(text.strip().lower()):
        return "neutral", ftype, "acknowledgement"
    if flags["resolution"] or flags["sarcasm"]:
        return None
    # A message made only of requests ("it would be great if...") is a
    # suggestion, even though it may contain a positive word.
    if all(is_request(o["text"]) for o in observations) and lexicon_polarity(text) != "negative":
        return "neutral", "suggestion", "request"
    if len(observations) == 1 and is_problem_question(text) and not is_request(text):
        return "negative", "complaint", "problem_question"
    negative_facts = any(flags[k] for k in (
        "negated_positive", "wrong_item", "malfunction", "negative_event", "damage"))
    opinions = [o for o in observations if o["feedback_type"] in ("praise", "complaint")
                and o["sentiment"] != "neutral"]
    requests = [o for o in observations if o["feedback_type"] == "suggestion"]
    polarity = {o["sentiment"] for o in opinions}

    # One clear opinion plus a request: the opinion is the main message and the
    # request is preserved among the observations.
    if len(observations) > 1 and requests and len(polarity) == 1:
        only = polarity.pop()
        return only, "praise" if only == "positive" else "complaint", "opinion_with_request"
    if opinions or negative_facts or has_polar_words(text):
        return None
    if all(is_question(o["text"]) and not is_problem_question(o["text"]) and not is_request(o["text"])
           for o in observations):
        return "neutral", "query", "question"
    return None


def _reinterpret(observations, direction):
    """A sarcastic message means the opposite of what its words say, so the
    parts that read the wrong way are turned round and marked as such."""
    wrong, right, ftype = (("positive", "negative", "complaint") if direction == "criticism"
                           else ("negative", "positive", "praise"))
    out = []
    for o in observations:
        reads_wrong = o["sentiment"] == wrong or o["feedback_type"] == ("praise" if wrong == "positive" else "complaint")
        if reads_wrong:
            o = {**o, "sentiment": right, "sarcastic": True,
                 "feedback_type": o["feedback_type"] if o["feedback_type"] == "suggestion" else ftype}
        out.append(o)
    return out


def analyze_feedback(text, normalize=True):
    """
    Takes raw feedback text, returns sentiment + intent + feedback_type +
    confidence scores, plus clause-level observations.

    "feedback_type" is the user-facing intent (complaint, praise, suggestion,
    query, mixed). "intent" is the detailed topic label.

    Flow: calibrated sentiment and feedback-type models -> single-message rules
    (heuristics.py) -> clause analysis and combination rules (aspects.py).
    """
    # Normalize informal language first. The ORIGINAL text is what we return/store as
    # original_text; models and rules see the normalized version.
    original_text = text
    if normalize and normalize_text is not None:
        normalized = normalize_text(original_text)
        text = normalized if normalized.strip() else original_text
    cleaned = clean_text(text)
    quality = input_quality(text)

    whole = _score(text)
    flags = whole["rules"]["flags"]
    observations = analyse_clauses(text, _score)[:MAX_ASPECTS]

    sentiment, ftype = whole["sentiment"], whole["feedback_type"]
    reason = None
    combined = None
    if not (flags["resolution"] or flags["sarcasm"]):
        combined = combine(text, observations)
    if combined:
        sentiment, ftype, reason = combined["sentiment"], combined["feedback_type"], combined["reason"]
    else:
        structured = _apply_structure(text, whole, observations)
        if structured:
            sentiment, ftype, reason = structured

    # Sarcasm is judged from the whole original message (emojis and punctuation
    # included). A confident judgement replaces the literal reading.
    literal_sentiment = whole["model_sentiment"]
    signal = None if quality else sarcasm.predict(original_text, rule_cue=flags["sarcasm"])
    if signal is None:  # model not installed, or nothing readable
        sarcasm_label = "yes" if flags["sarcasm"] and not quality else "no"
    else:
        sarcasm_label = signal["label"]
    # "It has not crashed since the update" is relief, not irony.
    if flags["resolution"] and sarcasm_label == "yes":
        sarcasm_label = "uncertain"
    by_sarcasm = signal is not None and sarcasm_label == "yes"
    if by_sarcasm:
        if signal["direction"] == "compliment":
            sentiment, ftype = "positive", "praise"
        else:
            sentiment = "negative"
            ftype = "suggestion" if whole["model_type"] == "suggestion" or is_request(text) else "complaint"
        reason, combined = "sarcasm", None
        observations = _reinterpret(observations, signal["direction"])

    sentiment_p, type_p = whole["sentiment_probabilities"], whole["type_probabilities"]
    if by_sarcasm:
        sentiment_conf = type_conf = signal["probability"]
        sentiment_source = type_source = "sarcasm_model"
    elif combined:
        # Derived from the clause-level model probabilities, not a model output
        # for the whole message, and labelled as such.
        sentiment_conf = combined["sentiment_confidence"]
        type_conf = combined["feedback_type_confidence"]
        sentiment_source = type_source = "clause_analysis"
    else:
        sentiment_conf = sentiment_p.get(sentiment, 0.0)
        type_conf = type_p.get(ftype, 0.0)
        sentiment_source = "model" if sentiment == whole["model_sentiment"] else "rule"
        type_source = "model" if ftype == whole["model_type"] else "rule"

    if quality:
        sentiment, sentiment_conf, type_conf = "neutral", 0.0, 0.0
        sentiment_source = type_source = "insufficient_input"
        observations = []
        sarcasm_label = "no"

    # Topic prediction
    topic_text = cleaned if TOPIC_PREPROCESSING == "spacy_lemma" else light_clean(text)
    topic_p = _probabilities(intent_model, intent_vectorizer, topic_text)
    topic = max(topic_p, key=topic_p.get)
    topic_conf = topic_p[topic] if not quality else 0.0

    review_reasons = []
    if quality:
        review_reasons.append(quality)
    elif by_sarcasm:
        if signal["probability"] < SARCASM_REVIEW_BELOW:
            review_reasons.append("low_sarcasm_confidence")
    else:
        if sentiment_source == "rule":
            review_reasons.append("sentiment_set_by_rule")
        elif sentiment_conf < SENTIMENT_THRESHOLD:
            review_reasons.append("low_sentiment_confidence")
        if type_source == "rule":
            review_reasons.append("feedback_type_set_by_rule")
        elif type_conf < TYPE_THRESHOLD:
            review_reasons.append("low_feedback_type_confidence")
        if sarcasm_label == "uncertain":
            review_reasons.append("possible_sarcasm")

    return {
        "original_text": original_text,
        "normalized_text": text,
        "cleaned_text": cleaned,
        "sentiment": sentiment,
        "sarcasm_detected": sarcasm_label == "yes",
        # "yes", "no" or "uncertain"; the probability is the model's calibrated
        # estimate, and null when the model did not run.
        "sarcasm": sarcasm_label,
        "sarcasm_probability": None if signal is None else round(signal["probability"], 3),
        # What the words say on their face, before sarcasm is taken into account.
        "literal_sentiment": literal_sentiment,
        "resolution_detected": flags['resolution'],
        "negated_positive_detected": flags['negated_positive'],
        "wrong_item_detected": flags['wrong_item'],
        "malfunction_detected": flags['malfunction'],
        "negative_event_detected": flags['negative_event'],
        "damage_detected": flags['damage'],
        "structural_neutral_correction": whole["rules"]['structural_neutral'],
        "hypothetical_query": whole["rules"]['hypothetical_query'],
        "type_correction": whole["rules"]['type_fix'],
        "sentiment_confidence": round(sentiment_conf, 3),
        "intent": topic,
        "intent_confidence": round(topic_conf, 3),
        "feedback_type": ftype,
        "feedback_type_confidence": round(type_conf, 3),
        # --- additions in model version 2 (all optional for existing consumers)
        "aspects": observations,
        "sentiment_confidence_source": sentiment_source,
        "feedback_type_confidence_source": type_source,
        "analysis_rule": reason,
        "sentiment_probabilities": {k: round(v, 3) for k, v in sentiment_p.items()},
        "feedback_type_probabilities": {k: round(v, 3) for k, v in type_p.items()},
        # Review is decided by the two user-facing tasks; the detailed topic
        # model no longer drives it.
        "needs_review": bool(review_reasons),
        "review_reasons": review_reasons,
        "model_version": MODEL_VERSION,
    }
