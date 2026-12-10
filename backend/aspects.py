"""Clause-level (aspect-level) analysis and the rules that combine clauses into
one overall sentiment and feedback type.

Plain Python: the caller passes in a `score` function that classifies a single
clause, so every rule here is unit-testable without loading a model.

Decision rules (documented in docs/MACHINE_LEARNING_REPORT.md):
  1. A message is split at sentence ends and at contrast words.
  2. Each clause gets its own sentiment and feedback type.
  3. Requests ("could you add...") and questions are kept as observations but
     do not count as positive or negative opinions.
  4. Both a positive and a negative opinion present:
       a. a reversal ("expected the worst, but it is great") -> the later
          opinion wins;
       b. one side clearly outweighs the other (weight ratio >= DOMINANCE)
          -> that side wins;
       c. otherwise -> sentiment neutral, feedback type mixed.
  5. Only one polarity present: the whole-message model result stands.
"""
import re

DOMINANCE = 2.0

_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+|\n+|;\s*")
_CONTRAST = re.compile(
    r"\s*,?\s*\b(?:but|however|although|though|yet|whereas|except that|"
    r"on the other hand|otherwise|only that|sadly|unfortunately)\b\s*,?\s*",
    re.IGNORECASE)
# 'yet' / 'though' at the very end of a clause is not a contrast ("not here yet").
_TRAILING = re.compile(r"\b(yet|though)\b(?=\s*[.!?]*$)", re.IGNORECASE)
_LEADING_CONCESSION = re.compile(r"^\s*(?:although|though|even though|while|whilst)\b\s*([^,]{8,}),\s*(.{8,})$",
                                 re.IGNORECASE)


def split_clauses(text):
    clauses = []
    for sentence in _SENTENCE_END.split(str(text).strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        lead = _LEADING_CONCESSION.match(sentence)
        if lead:
            parts = [lead.group(1), lead.group(2)]
        else:
            protected = _TRAILING.sub(lambda m: "~" + m.group(1), sentence)
            protected = protected.replace("~yet", "~y~et").replace("~though", "~t~hough")
            parts = _CONTRAST.split(protected)
            parts = [p.replace("~y~et", "yet").replace("~t~hough", "though") for p in parts]
        for part in parts:
            part = part.strip(" ,")
            if sum(ch.isalpha() for ch in part) >= 2:
                clauses.append(part)
    return clauses or [str(text).strip()]


# Order matters: more specific aspects come first.
ASPECTS = [
    ("packaging", r"packag(?:ing|ed)|packing|\bbox(?:es)?\b|wrapp\w+"),
    ("refund", r"refund\w*|money back|reimburs\w+"),
    ("payment", r"payment|\bpay(?:ing)?\b|charg(?:ed|es?) (?:me|my|twice)|billed|billing|invoice|checkout|coupon|voucher|discount"),
    ("delivery", r"deliver\w*|courier|shipping|shipped|dispatch\w*|parcel|\bpackage\b|tracking|driver|arriv\w+"),
    ("support", r"support|customer (?:service|care)|\bagent\b|\bstaff\b|\bteam\b|helpline|chat ?bot|\bservice\b"),
    ("app / website", r"\bapp\b|website|\bsite\b|log ?in|logged|account|update|interface|search|\bcart\b|wishlist|dark mode|notification"),
    ("price", r"\bpric\w+|expensive|\bcheap\b|\bcost\w*|\bfees?\b|value for money"),
    ("battery / charging", r"battery|charger|charging"),
    ("sound", r"sound|speaker|audio|headphones?|volume"),
    ("camera / display", r"camera|photos?|picture|screen|display"),
    ("size / fit", r"\bsize\w*|\bfits?\b"),
    ("food", r"\bfood\b|meal|pizza|coffee|taste|smoothie"),
    ("room / premises", r"\broom\b|\bstore\b|\bshop\b|wifi|sheets"),
    ("product", r"product|item|quality|fabric|material|design|colou?r|build|shirt|shoes?|chair|phone|bag"),
]
_ASPECTS = [(name, re.compile(rx, re.IGNORECASE)) for name, rx in ASPECTS]


def detect_aspect(clause):
    """The aspect mentioned first in the clause; ties go to list order."""
    best = None
    for order, (name, rx) in enumerate(_ASPECTS):
        m = rx.search(clause)
        if m and (best is None or (m.start(), order) < best[:2]):
            best = (m.start(), order, name)
    return best[2] if best else "general"


_REQUEST = re.compile(
    r"\b(?:could|can|would|will) (?:you|u|y'?all)\b(?: please| pls| consider)?\s+"
    r"(?:add|improve|make|include|offer|bring|consider|introduce|allow|let|fix|update|provide|put|send|drop|restock)\b"
    r"|^\s*(?:please|pls|plz|kindly)\b.*\b(?:add|improve|make|include|offer|bring|consider|introduce|allow|let|fix|optimi[sz]e|provide|put|drop)"
    r"|\byou (?:should|could|might want to|need to|really need to)\b"
    r"|\bit(?:'d| would| will| might| could) (?:be|help)\b.*\bif\b"
    r"|\bwould be (?:even )?(?:better|great|nice|useful|helpful|good|handy)\b"
    r"|\b(?:i(?:'d)? (?:suggest|recommend)|my suggestion|consider (?:adding|offering|using))\b"
    r"|^\s*(?:maybe |please )?(?:add|include|offer|bring back|consider|introduce)\b"
    r"|^\s*(?:maybe|why not|how about)\b",
    re.IGNORECASE)
_QUESTION_START = re.compile(
    r"^\s*(?:how|what|when|where|which|who|why|is|are|am|do|does|did|can|could|will|would|"
    r"should|has|have|may|any|yall|y'all)\b", re.IGNORECASE)
_PROBLEM_QUESTION = re.compile(
    r"^\s*(?:(?:bruh|so|and|um)\s+)?(?:why|how (?:is it|can you|could you|come|dare))\b"
    r"|\bstill (?:nothing|not|no)\b|\bwhere is my\b.*(?:\?\s*\?|!|\bstill\b)",
    re.IGNORECASE)


def is_request(clause):
    return bool(_REQUEST.search(clause))


def is_question(clause):
    c = clause.strip()
    return c.endswith("?") or bool(_QUESTION_START.match(c) and "?" in c)


def is_problem_question(clause):
    """A question that is really a complaint: 'why have I been charged twice?'"""
    return bool(_PROBLEM_QUESTION.search(clause))


_MINIMISER = re.compile(
    r"\b(?:slightly|a (?:little|bit|tad)|tiny|small|minor|one (?:small|tiny|little)|"
    r"i suppose|i guess|kind of|sort of|a day (?:longer|late)|who cares|no big deal|not a (?:big )?deal)\b",
    re.IGNORECASE)
_INTENSIFIER = re.compile(
    r"\b(?:absolutely|completely|totally|extremely|furious|worst|best|hands down|"
    r"could not be happier|couldn't be happier|never again|money back|amazing|awful|disgusting|"
    r"everything)\b|!{1,}",
    re.IGNORECASE)
_REVERSAL = re.compile(
    r"\b(?:expected|thought|assumed|was (?:ready|about|going|prepared) to|was worried|"
    r"used to|at first|initially)\b",
    re.IGNORECASE)
_OVERALL = re.compile(r"\b(?:overall|in the end|all in all|otherwise)\b", re.IGNORECASE)


def opinion_weight(clause):
    weight = 1.0
    if _MINIMISER.search(clause):
        weight *= 0.35
    weight *= 1.0 + 0.5 * min(len(_INTENSIFIER.findall(clause)), 2)
    return weight


def analyse_clauses(text, score):
    """score(clause) -> dict with sentiment, sentiment_confidence,
    feedback_type, feedback_type_confidence."""
    observations = []
    for clause in split_clauses(text):
        s = dict(score(clause))
        request = is_request(clause)
        question = not request and is_question(clause)
        if request:
            s["feedback_type"] = "suggestion"
            s["sentiment"] = "neutral"
        elif question and not is_problem_question(clause) and s["sentiment"] != "negative":
            s["feedback_type"] = "query"
            s["sentiment"] = "neutral"
        elif s["sentiment"] == "negative":
            s["feedback_type"] = "complaint"
        elif s["sentiment"] == "positive":
            s["feedback_type"] = "praise"
        observations.append({
            "text": clause,
            "aspect": detect_aspect(clause),
            "sentiment": s["sentiment"],
            "feedback_type": s["feedback_type"],
            "sentiment_confidence": round(float(s["sentiment_confidence"]), 3),
            "feedback_type_confidence": round(float(s["feedback_type_confidence"]), 3),
        })
    return observations


def combine(text, observations):
    """Returns an override for the overall labels, or None to keep the
    whole-message result."""
    opinions = [o for o in observations
                if o["feedback_type"] in ("praise", "complaint") and o["sentiment"] != "neutral"]
    pos = [o for o in opinions if o["sentiment"] == "positive"]
    neg = [o for o in opinions if o["sentiment"] == "negative"]
    if not pos or not neg:
        return None

    last = opinions[-1]
    first_text = opinions[0]["text"]
    if _REVERSAL.search(first_text) and opinions[0]["sentiment"] != last["sentiment"]:
        return _decided(last["sentiment"], [last], "reversal")
    if _REVERSAL.search(text.split(last["text"])[0]) and opinions[0]["sentiment"] != last["sentiment"]:
        return _decided(last["sentiment"], [last], "reversal")

    def total(group):
        return sum(opinion_weight(o["text"]) * (1.25 if _OVERALL.search(o["text"]) else 1.0)
                   for o in group)

    p, n = total(pos), total(neg)
    if p >= DOMINANCE * n:
        return _decided("positive", pos, "dominant_positive")
    if n >= DOMINANCE * p:
        return _decided("negative", neg, "dominant_negative")

    best_pos = max(o["sentiment_confidence"] for o in pos)
    best_neg = max(o["sentiment_confidence"] for o in neg)
    support = (best_pos * best_neg) ** 0.5
    return {"sentiment": "neutral", "feedback_type": "mixed", "reason": "balanced_opinions",
            "sentiment_confidence": support, "feedback_type_confidence": support}


def _decided(sentiment, group, reason):
    support = max(o["sentiment_confidence"] for o in group)
    return {"sentiment": sentiment,
            "feedback_type": "praise" if sentiment == "positive" else "complaint",
            "reason": reason,
            "sentiment_confidence": support, "feedback_type_confidence": support}
