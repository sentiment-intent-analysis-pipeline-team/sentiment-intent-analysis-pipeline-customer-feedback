"""Data loading and leak-free splits shared by training and evaluation."""
import csv
import hashlib
import os
import sys

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from textprep import duplicate_key  # noqa: E402

DATA = os.path.join(ROOT, "data")
ML = os.path.join(ROOT, "ml")
# Reviewed e-commerce labels live only on the researcher's machine (not in Git).
RESEARCH_DATA = os.environ.get(
    "FP_RESEARCH_DATA", os.path.join(ROOT, "..", "sentiment-intent-pipeline", "data"))
SEED = 42
SENTIMENTS = ["negative", "neutral", "positive"]
TYPES = ["complaint", "praise", "query", "suggestion"]
ECOMMERCE_MIN_EXAMPLES = 14


def read_csv(path):
    csv.field_size_limit(10**7)
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _old_split(rows, labels):
    """Rebuilds the 80/20 split used by the original notebook (random_state 42,
    stratified), so the 20% is data the original model was not trained on."""
    idx = np.arange(len(rows))
    train, test = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=labels)
    return train, test


def _clean_split(rows, train_idx, test_idx):
    """Removes leakage: drops test rows whose text also occurs in training,
    and repeated texts inside the test set."""
    keys = [duplicate_key(r["text"]) for r in rows]
    train_keys = {keys[i] for i in train_idx}
    seen, test = set(), []
    for i in test_idx:
        if keys[i] and keys[i] not in train_keys and keys[i] not in seen:
            seen.add(keys[i])
            test.append(i)
    return keys, test


def _train_cal_val(keys, train_idx):
    """Group-aware 80/10/10: identical texts always land in the same part."""
    train_idx = np.array(train_idx)
    groups = np.array([keys[i] for i in train_idx])
    a = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    fit, rest = next(a.split(train_idx, groups=groups))
    b = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
    cal, val = next(b.split(rest, groups=groups[rest]))
    return train_idx[fit], train_idx[rest][cal], train_idx[rest][val]


def sentiment_data():
    rows = read_csv(os.path.join(DATA, "sentiment_cleaned.csv"))
    y = [int(r["label"]) for r in rows]
    train, old_test = _old_split(rows, y)
    keys, test = _clean_split(rows, train, old_test)
    fit, cal, val = _train_cal_val(keys, train)
    pick = lambda ids: ([rows[i]["text"] for i in ids], [SENTIMENTS[y[i]] for i in ids])
    return {"train": pick(fit), "calibration": pick(cal), "validation": pick(val), "test": pick(test),
            "rows": len(rows), "test_removed_as_leaked": len(old_test) - len(test)}


def ecommerce_rows():
    """Reviewed (rjac e-commerce QA, MIT tag) plus the project's synthetic rows,
    keeping only labels with enough examples to be learned and tested."""
    path = os.path.join(RESEARCH_DATA, "ecommerce_intent_expansion_candidate_v14.csv")
    accepted = os.path.join(RESEARCH_DATA, "ecommerce_intents_accepted_v15.csv")
    if not (os.path.exists(path) and os.path.exists(accepted)):
        return [], {}
    merged = {}
    for r in read_csv(path):
        if r["source_group"] == "synthetic_ecommerce":
            merged[duplicate_key(r["text"])] = (r["text"], r["intent_label"], "synthetic")
    for r in read_csv(accepted):  # human-audited labels win
        merged[duplicate_key(r["text"])] = (r["text"], r["intent_label"], "reviewed")
    counts = {}
    for _, label, _ in merged.values():
        counts[label] = counts.get(label, 0) + 1
    kept = [{"text": t, "intent_label": label, "source": s} for t, label, s in merged.values()
            if counts[label] >= ECOMMERCE_MIN_EXAMPLES]
    return kept, counts


def topic_data():
    rows = read_csv(os.path.join(DATA, "combined_intent_cleaned_v3.csv"))
    labels = LabelEncoder().fit_transform([r["intent_label"] for r in rows])
    train, test = _old_split(rows, labels)
    keys, test = _clean_split(rows, train, test)
    fit, cal, val = _train_cal_val(keys, train)
    pick = lambda ids: ([rows[i]["text"] for i in ids], [rows[i]["intent_label"] for i in ids])
    out = {"train": pick(fit), "calibration": pick(cal), "validation": pick(val), "test": pick(test),
           "rows": len(rows)}

    ecom, counts = ecommerce_rows()
    out["ecommerce_counts"] = counts
    if ecom:
        y = [r["intent_label"] for r in ecom]
        e_train, e_test = train_test_split(np.arange(len(ecom)), test_size=0.25, random_state=SEED, stratify=y)
        out["ecommerce_train"] = ([ecom[i]["text"] for i in e_train], [y[i] for i in e_train])
        out["ecommerce_test"] = ([ecom[i]["text"] for i in e_test], [y[i] for i in e_test])
        out["ecommerce_test_sources"] = [ecom[i]["source"] for i in e_test]
    return out


def challenge_set():
    return read_csv(os.path.join(ML, "eval", "challenge_test.csv"))


def _similar(a, b):
    a, b = set(a.split()), set(b.split())
    return bool(a and b) and len(a & b) / len(a | b) >= 0.8


def feedback_training_examples():
    """(text, sentiment, feedback_type or None). Anything matching or nearly
    matching a challenge-set sentence is removed so the test stays unseen."""
    held_out = [duplicate_key(r["text"]) for r in challenge_set()]
    examples = []
    for r in read_csv(os.path.join(DATA, "feedback_type_dataset.csv")):
        t = r["feedback_type"]
        sentiment = {"complaint": "negative", "praise": "positive"}.get(t)
        examples.append((r["text"], sentiment, t))
    for name, sentiment, ftype in [("complaint", "negative", "complaint"), ("praise", "positive", "praise"),
                                   ("suggestion", "neutral", "suggestion"), ("query", "neutral", "query"),
                                   ("neutral", "neutral", None)]:
        with open(os.path.join(ML, "data", f"authored_{name}.txt"), encoding="utf-8") as fh:
            examples += [(line.strip(), sentiment, ftype) for line in fh if line.strip()]

    out, seen, removed = [], set(), []
    for text, sentiment, ftype in examples:
        k = duplicate_key(text)
        if k in seen:
            continue
        if any(k == h or _similar(k, h) for h in held_out):
            removed.append(text)
            continue
        seen.add(k)
        out.append((text, sentiment, ftype))
    return out, removed
