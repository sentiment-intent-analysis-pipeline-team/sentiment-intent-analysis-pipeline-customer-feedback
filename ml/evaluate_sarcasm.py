"""Scores the whole pipeline on the sarcasm test sets and the frozen challenge
set. Run it before and after a change and compare the two JSON files.

    python ml/evaluate_sarcasm.py ml/reports/sarcasm_after.json
"""
import csv
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import sarcasm_data  # noqa: E402
from pipeline import analyze_feedback  # noqa: E402


def said(result):
    """'yes', 'no' or 'uncertain'. The old pipeline only had a true/false flag."""
    return result.get("sarcasm") or ("yes" if result["sarcasm_detected"] else "no")


def prf(pairs):
    """pairs of (truth, predicted) booleans."""
    tp = sum(t and p for t, p in pairs)
    fp = sum((not t) and p for t, p in pairs)
    fn = sum(t and (not p) for t, p in pairs)
    tn = sum((not t) and (not p) for t, p in pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": len(pairs), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
            "accuracy": round((tp + tn) / len(pairs), 3) if pairs else 0.0}


def authored(name):
    rows = sarcasm_data.eval_file(name)
    results = [analyze_feedback(r["text"]) for r in rows]
    judged = [(r, p) for r, p in zip(rows, results) if r["sarcasm"] != "unclear"]
    unclear = [(r, p) for r, p in zip(rows, results) if r["sarcasm"] == "unclear"]
    share = lambda items, ok: round(sum(ok(r, p) for r, p in items) / len(items), 3) if items else None
    sarcastic = [(r, p) for r, p in judged if r["sarcasm"] == "yes"]
    literal = [(r, p) for r, p in judged if r["sarcasm"] == "no"]
    sent_ok = lambda r, p: p["sentiment"] == r["sentiment"]
    type_ok = lambda r, p: p["feedback_type"] == r["intent"]
    categories = {}
    for r, p in judged:
        c = categories.setdefault(r["category"], [0, 0, 0, 0])
        c[0] += 1
        c[1] += (said(p) == "yes") == (r["sarcasm"] == "yes")
        c[2] += sent_ok(r, p)
        c[3] += type_ok(r, p)
    return {
        "sarcasm": prf([(r["sarcasm"] == "yes", said(p) == "yes") for r, p in judged]),
        "marked_uncertain": sum(said(p) == "uncertain" for _, p in judged),
        "ambiguous_items": len(unclear),
        "ambiguous_not_asserted": sum(said(p) != "yes" for _, p in unclear),
        "sentiment_accuracy": {"all": share(judged, sent_ok), "sarcastic": share(sarcastic, sent_ok), "literal": share(literal, sent_ok)},
        "intent_accuracy": {"all": share(judged, type_ok), "sarcastic": share(sarcastic, type_ok), "literal": share(literal, type_ok)},
        "categories": {k: {"n": v[0], "sarcasm_correct": v[1], "sentiment_correct": v[2], "intent_correct": v[3]}
                       for k, v in sorted(categories.items())},
        "errors": [{"text": r["text"], "truth": [r["sarcasm"], r["sentiment"], r["intent"]],
                    "predicted": [said(p), p["sentiment"], p["feedback_type"]]}
                   for r, p in judged
                   if ((said(p) == "yes") != (r["sarcasm"] == "yes")) or not sent_ok(r, p) or not type_ok(r, p)],
    }


def tweets():
    pairs = [(bool(label), said(analyze_feedback(text)) == "yes") for text, label in sarcasm_data.isarcasm_test()]
    return {"sarcasm": prf(pairs)}


def challenge():
    with open(os.path.join(ROOT, "ml", "eval", "challenge_test.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    results = [analyze_feedback(r["text"]) for r in rows]
    by = {}
    for r, p in zip(rows, results):
        c = by.setdefault(r["category"], [0, 0, 0])
        c[0] += 1
        c[1] += p["sentiment"] == r["sentiment"]
        c[2] += p["feedback_type"] == r["feedback_type"]
    graded_s = [(r, p) for r, p in zip(rows, results) if r["sentiment"]]
    graded_t = [(r, p) for r, p in zip(rows, results) if r["feedback_type"]]
    return {
        "sentiment_accuracy": round(sum(p["sentiment"] == r["sentiment"] for r, p in graded_s) / len(graded_s), 3),
        "sentiment_n": len(graded_s),
        "intent_accuracy": round(sum(p["feedback_type"] == r["feedback_type"] for r, p in graded_t) / len(graded_t), 3),
        "intent_n": len(graded_t),
        "categories": {k: {"n": v[0], "sentiment_correct": v[1], "intent_correct": v[2]} for k, v in sorted(by.items())},
    }


def main(out_path):
    start = time.time()
    path = os.path.join(ROOT, "ml", "eval", "sarcasm_test.txt")
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(ROOT, "ml", "eval", "sarcasm_test.sha256"), encoding="utf-8") as f:
        assert f.read().split()[0] == digest, "The frozen sarcasm test set has changed"
    report = {"sarcasm_test_sha256": digest, "authored_test": authored("sarcasm_test.txt"),
              "isarcasm_test": tweets(), "challenge_set": challenge()}
    report["seconds"] = round(time.time() - start, 1)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    a = report["authored_test"]
    print("authored test   sarcasm", a["sarcasm"])
    print("                sentiment", a["sentiment_accuracy"], "intent", a["intent_accuracy"])
    print("iSarcasm tweets sarcasm", report["isarcasm_test"]["sarcasm"])
    c = report["challenge_set"]
    print("challenge set   sentiment", c["sentiment_accuracy"], "intent", c["intent_accuracy"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "ml", "reports", "sarcasm_after.json"))
