"""Reproducible training for the three FeedbackPulse classifiers.

    python ml/train.py                 # all three
    python ml/train.py sentiment type  # a subset

Model choice and calibration use the validation / calibration parts only.
The test parts are never read here; see ml/evaluate.py.
"""
import json
import os
import sys
import time
from datetime import date

import joblib
import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

import common
from calibration import TemperatureScaled
from normalize import normalize_text
from textprep import clean_for_sentiment, light_clean

MODELS = os.path.join(common.ROOT, "models")
REPORTS = os.path.join(common.ML, "reports")
CARD = os.path.join(MODELS, "model_card.json")
AUTHORED_WEIGHT = 6.0


def prep_sentiment(texts):
    return [clean_for_sentiment(normalize_text(t) or t) for t in texts]


def prep_light(texts):
    return [light_clean(normalize_text(t) or t) for t in texts]


def word_features(max_features, ngrams=(1, 2), min_df=2):
    return TfidfVectorizer(ngram_range=ngrams, min_df=min_df, max_features=max_features, sublinear_tf=True,
                           token_pattern=r"(?u)\b[\w']+\b|[!?]", dtype=np.float32)


def word_char_features(word_max, char_max, min_df=2):
    return FeatureUnion([
        ("word", word_features(word_max, min_df=min_df)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df,
                                 max_features=char_max, sublinear_tf=True, dtype=np.float32)),
    ])


def scores(y, pred):
    return {"accuracy": round(accuracy_score(y, pred), 4),
            "macro_f1": round(f1_score(y, pred, average="macro", zero_division=0), 4)}


def threshold_for(conf, correct, target):
    """Lowest confidence at which accepted predictions reach the target accuracy."""
    for t in np.arange(0.20, 0.96, 0.01):
        keep = conf >= t
        if keep.sum() and correct[keep].mean() >= target:
            return round(float(t), 2), round(float(keep.mean()), 3)
    return 0.95, round(float((conf >= 0.95).mean()), 3)


def calibrate(model, X_cal, y_cal, X_val, y_val, methods):
    """Fits each calibration method on the calibration part and keeps the one
    with the lowest log-loss on the validation part."""
    results = {"none": None}
    if hasattr(model, "predict_proba"):
        results["none"] = round(log_loss(y_val, model.predict_proba(X_val), labels=model.classes_), 4)
    best, best_loss, name = model, results["none"] if results["none"] is not None else np.inf, "none"
    for method in methods:
        c = CalibratedClassifierCV(FrozenEstimator(model), method=method)
        c.fit(X_cal, y_cal)
        loss = log_loss(y_val, c.predict_proba(X_val), labels=c.classes_)
        results[method] = round(loss, 4)
        if loss < best_loss:
            best, best_loss, name = c, loss, method
    return best, name, results


def train_sentiment(card):
    data = common.sentiment_data()
    authored, _ = common.feedback_training_examples()
    authored = [(t, s) for t, s, _ in authored if s]

    Xtr_text, ytr = prep_sentiment(data["train"][0]), list(data["train"][1])
    weights = [1.0] * len(Xtr_text) + [AUTHORED_WEIGHT] * len(authored)
    Xtr_text += prep_sentiment([t for t, _ in authored])
    ytr += [s for _, s in authored]
    Xcal_text, ycal = prep_sentiment(data["calibration"][0]), data["calibration"][1]
    Xval_text, yval = prep_sentiment(data["validation"][0]), data["validation"][1]

    candidates = {
        "word_logreg": (word_features(30000), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)),
        "wordchar_logreg": (word_char_features(30000, 30000), LogisticRegression(C=0.7, class_weight="balanced", max_iter=2000)),
        "wordchar_linearsvc": (word_char_features(30000, 30000), LinearSVC(C=0.08, class_weight="balanced")),
        "wordchar_complementnb": (word_char_features(30000, 30000), ComplementNB(alpha=0.6)),
    }
    table, fitted = {}, {}
    for name, (vec, model) in candidates.items():
        t0 = time.time()
        Xtr = vec.fit_transform(Xtr_text)
        model.fit(Xtr, ytr, sample_weight=weights)
        pred = model.predict(vec.transform(Xval_text))
        table[name] = {**scores(yval, pred), "train_seconds": round(time.time() - t0, 1)}
        fitted[name] = (vec, model)
        print("  sentiment", name, table[name], flush=True)
    chosen = max(table, key=lambda n: table[n]["macro_f1"])
    vec, model = fitted[chosen]

    Xval = vec.transform(Xval_text)
    final, method, cal = calibrate(model, vec.transform(Xcal_text), ycal, Xval, yval,
                                   ["sigmoid", "isotonic", "temperature"])
    proba = final.predict_proba(Xval)
    pred = final.classes_[proba.argmax(1)]
    threshold, coverage = threshold_for(proba.max(1), pred == np.array(yval), 0.75)

    joblib.dump(vec, os.path.join(MODELS, "sentiment_vectorizer.pkl"), compress=3)
    joblib.dump(final, os.path.join(MODELS, "sentiment_model.pkl"), compress=3)
    card["sentiment"] = {
        "algorithm": chosen, "calibration": method, "classes": list(map(str, final.classes_)),
        "preprocessing": "normalize+clean_for_sentiment", "candidates_validation": table,
        "calibration_validation_logloss": cal, "review_threshold": threshold,
        "review_threshold_coverage": coverage,
        "examples": {"tweet_train": len(data["train"][0]), "authored_feedback": len(authored),
                     "calibration": len(ycal), "validation": len(yval), "test": len(data["test"][0]),
                     "test_rows_removed_as_leaked": data["test_removed_as_leaked"]},
    }


def train_type(card):
    examples, removed = common.feedback_training_examples()
    examples = [(t, f) for t, _, f in examples if f]
    X_text = prep_light([t for t, _ in examples])
    y = np.array([f for _, f in examples])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=common.SEED)

    def original_recipe():
        return make_pipeline(
            TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"(?u)\b[\w']+\b|\?", sublinear_tf=True),
            LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced"))

    def wordchar(model):
        return make_pipeline(word_char_features(8000, 15000, min_df=1), model)

    candidates = {
        "word_logreg_original_recipe": original_recipe(),
        "wordchar_logreg": wordchar(LogisticRegression(max_iter=3000, C=5.0, class_weight="balanced")),
        "wordchar_linearsvc": wordchar(LinearSVC(C=0.7, class_weight="balanced")),
        "wordchar_complementnb": wordchar(ComplementNB(alpha=0.4)),
    }
    table = {}
    for name, pipe in candidates.items():
        pred = cross_val_predict(pipe, X_text, y, cv=folds)
        table[name] = scores(y, pred)
        print("  type", name, table[name], flush=True)
    chosen = max(table, key=lambda n: table[n]["macro_f1"])

    base = candidates[chosen].steps[-1][1]
    cal_table, cal_preds = {}, {}
    for method in ["sigmoid", "temperature"]:
        pipe = make_pipeline(candidates[chosen].steps[0][1],
                             CalibratedClassifierCV(base, method=method, cv=5))
        proba = cross_val_predict(pipe, X_text, y, cv=folds, method="predict_proba")
        cal_table[method] = round(log_loss(y, proba, labels=sorted(set(y))), 4)
        cal_preds[method] = proba
    method = min(cal_table, key=cal_table.get)
    proba = cal_preds[method]
    pred = np.array(sorted(set(y)))[proba.argmax(1)]
    threshold, coverage = threshold_for(proba.max(1), pred == y, 0.85)

    vec = candidates[chosen].steps[0][1]
    X = vec.fit_transform(X_text)
    final = CalibratedClassifierCV(base, method=method, cv=5).fit(X, y)
    joblib.dump(vec, os.path.join(MODELS, "type_vectorizer.pkl"), compress=3)
    joblib.dump(final, os.path.join(MODELS, "type_model.pkl"), compress=3)
    card["type"] = {
        "algorithm": chosen, "calibration": method, "classes": list(map(str, final.classes_)),
        "preprocessing": "normalize+light_clean", "candidates_cv": table,
        "calibration_cv_logloss": cal_table, "calibrated_cv": scores(y, pred),
        "review_threshold": threshold, "review_threshold_coverage": coverage,
        "examples": {"train": len(y), "removed_too_close_to_challenge_set": len(removed),
                     "per_class": {c: int((y == c).sum()) for c in sorted(set(y))}},
    }


def train_topic(card):
    import spacy
    from nltk.corpus import stopwords
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    stop = set(stopwords.words("english"))

    def lemma(texts):
        """Identical to pipeline.clean_text."""
        import re
        cleaned = []
        for t in texts:
            t = str(t).lower()
            t = re.sub(r"http\S+|www\S+", "", t)
            t = re.sub(r"@\w+", "", t)
            t = re.sub(r"[^a-z\s]", "", t)
            cleaned.append(re.sub(r"\s+", " ", t).strip())
        return [" ".join(tok.lemma_ for tok in doc if tok.text not in stop and len(tok.text) > 1)
                for doc in nlp.pipe(cleaned, batch_size=256)]

    data = common.topic_data()
    train_text, ytr = list(data["train"][0]), list(data["train"][1])
    if "ecommerce_train" in data:
        train_text += data["ecommerce_train"][0]
        ytr += data["ecommerce_train"][1]
    candidates = {
        "lemma_word_logreg": ("spacy_lemma", lambda: word_features(15000, min_df=1),
                              LogisticRegression(C=5.0, class_weight="balanced", max_iter=300)),
        "light_wordchar_logreg": ("light_clean", lambda: word_char_features(15000, 20000),
                                  LogisticRegression(C=5.0, class_weight="balanced", max_iter=200)),
    }
    prepared = {}

    def prepare(kind, texts, key):
        if (kind, key) not in prepared:
            prepared[(kind, key)] = lemma(texts) if kind == "spacy_lemma" else [light_clean(t) for t in texts]
        return prepared[(kind, key)]

    table, fitted = {}, {}
    for name, (kind, vec_factory, model) in candidates.items():
        t0 = time.time()
        vec = vec_factory()
        model.fit(vec.fit_transform(prepare(kind, train_text, "train")), ytr)
        pred = model.predict(vec.transform(prepare(kind, data["validation"][0], "val")))
        table[name] = {**scores(data["validation"][1], pred), "train_seconds": round(time.time() - t0, 1)}
        fitted[name] = (kind, vec, model)
        print("  topic", name, table[name], flush=True)
    chosen = max(table, key=lambda n: table[n]["macro_f1"])
    kind, vec, model = fitted[chosen]

    Xval = vec.transform(prepare(kind, data["validation"][0], "val"))
    Xcal = vec.transform(prepare(kind, data["calibration"][0], "cal"))
    # The calibration part lacks the few e-commerce labels, so a single-parameter
    # temperature is fitted (backend/calibration.py).
    scaled = TemperatureScaled(model).fit(Xcal, data["calibration"][1])
    cal = {name: round(log_loss(data["validation"][1], m.predict_proba(Xval), labels=model.classes_), 4)
           for name, m in (("none", model), ("temperature", scaled))}
    method = min(cal, key=cal.get)
    final = scaled if method == "temperature" else model
    cal["fitted_temperature"] = round(scaled.temperature, 4)
    proba = final.predict_proba(Xval)
    pred = final.classes_[proba.argmax(1)]
    threshold, coverage = threshold_for(proba.max(1), pred == np.array(data["validation"][1]), 0.95)

    joblib.dump(vec, os.path.join(MODELS, "intent_vectorizer.pkl"), compress=3)
    joblib.dump(final, os.path.join(MODELS, "intent_model.pkl"), compress=3)
    classes = list(map(str, final.classes_))
    with open(os.path.join(MODELS, "intent_label_map.json"), "w", encoding="utf-8") as fh:
        json.dump({str(i): c for i, c in enumerate(classes)}, fh, indent=1)
    card["topic"] = {
        "algorithm": chosen, "calibration": method, "classes": len(classes), "preprocessing": kind,
        "candidates_validation": table, "calibration_validation_logloss": cal,
        "review_threshold": threshold, "review_threshold_coverage": coverage,
        "ecommerce_label_counts": data.get("ecommerce_counts", {}),
        "ecommerce_labels_added": sorted(set(data.get("ecommerce_train", ([], []))[1])),
        "examples": {"train": len(ytr), "calibration": len(data["calibration"][1]),
                     "validation": len(data["validation"][1]), "test": len(data["test"][0])},
    }


if __name__ == "__main__":
    os.makedirs(REPORTS, exist_ok=True)
    card = {}
    if os.path.exists(CARD):
        with open(CARD, encoding="utf-8") as fh:
            card = json.load(fh)
    for task in sys.argv[1:] or ["sentiment", "type", "topic"]:
        print("Training", task, flush=True)
        {"sentiment": train_sentiment, "type": train_type, "topic": train_topic}[task](card)
        card.update({"model_version": "2.0", "trained_on": str(date.today()),
                     "scikit_learn": sklearn.__version__, "seed": common.SEED})
        with open(CARD, "w", encoding="utf-8") as fh:
            json.dump(card, fh, indent=2)
    print("Done.")
