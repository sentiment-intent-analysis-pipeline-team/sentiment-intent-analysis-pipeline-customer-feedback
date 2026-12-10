"""Compares the original system (commit d1aef61) with the current one on data
neither was trained on, and writes ml/reports/evaluation.{json,md} plus figures.

    python ml/evaluate.py
"""
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             f1_score)

import common  # noqa: E402
import train  # noqa: E402
from textprep import light_clean  # noqa: E402

BASELINE_COMMIT = "d1aef61"
REPORTS = os.path.join(common.ML, "reports")
FIGURES = os.path.join(REPORTS, "figures")
BINS = 10


def extract_baseline(target):
    blob = subprocess.run(["git", "-C", common.ROOT, "archive", BASELINE_COMMIT, "backend", "models"],
                          capture_output=True, check=True).stdout
    tarfile.open(fileobj=io.BytesIO(blob)).extractall(target, filter="data")


def calibration_metrics(y, proba, classes):
    classes = list(classes)
    conf = proba.max(1)
    pred = np.array(classes)[proba.argmax(1)]
    correct = (pred == np.array(y)).astype(float)
    bins, ece = [], 0.0
    edges = np.linspace(0, 1, BINS + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (conf > lo) & (conf <= hi)
        if inside.sum():
            c, a = conf[inside].mean(), correct[inside].mean()
            ece += inside.mean() * abs(a - c)
            bins.append({"confidence": round(float(c), 4), "accuracy": round(float(a), 4), "n": int(inside.sum())})
    onehot = np.zeros_like(proba)
    index = {c: i for i, c in enumerate(classes)}
    for row, label in enumerate(y):
        if label in index:
            onehot[row, index[label]] = 1
    return {"ece": round(float(ece), 4), "brier": round(float(((proba - onehot) ** 2).sum(1).mean()), 4),
            "mean_confidence": round(float(conf.mean()), 4), "bins": bins}


def classification(y, pred, labels=None):
    labels = labels or sorted(set(y))
    report = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
    return {
        "n": len(y),
        "accuracy": round(accuracy_score(y, pred), 4),
        "macro_f1": round(f1_score(y, pred, labels=labels, average="macro", zero_division=0), 4),
        "weighted_f1": round(f1_score(y, pred, labels=labels, average="weighted", zero_division=0), 4),
        "per_class": {l: {k: round(report[l][k], 4) for k in ("precision", "recall", "f1-score", "support")}
                      for l in labels},
    }


def mcnemar(y, a, b):
    """Exact two-sided McNemar test on the disagreements between two systems."""
    from math import comb
    only_a = sum(x == t and z != t for t, x, z in zip(y, a, b))
    only_b = sum(x != t and z == t for t, x, z in zip(y, a, b))
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"only_old_correct": only_a, "only_new_correct": only_b, "p_value": float(f"{p:.3g}")}


def confusion_figure(y, pred, labels, title, path):
    m = confusion_matrix(y, pred, labels=labels)
    fig, ax = plt.subplots(figsize=(1.1 * len(labels) + 1.5, 1.0 * len(labels) + 1.2))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, m[i, j], ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return m.tolist()


def reliability_figure(series, title, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect calibration")
    for name, cal in series.items():
        ax.plot([b["confidence"] for b in cal["bins"]], [b["accuracy"] for b in cal["bins"]],
                marker="o", label=f"{name} (ECE {cal['ece']:.3f})")
    ax.set_xlabel("Stated confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def evaluate_sentiment(old_dir, out):
    data = common.sentiment_data()
    texts, y = data["test"]
    rows = common.read_csv(os.path.join(common.DATA, "sentiment_cleaned.csv"))
    cleaned = {r["text"]: r["clean_text"] for r in rows}

    old_vec = joblib.load(os.path.join(old_dir, "models", "sentiment_vectorizer.pkl"))
    old = joblib.load(os.path.join(old_dir, "models", "sentiment_model.pkl"))
    old_p = old.predict_proba(old_vec.transform([cleaned[t] for t in texts]))
    old_classes = [common.SENTIMENTS[int(c)] for c in old.classes_]
    old_pred = [old_classes[i] for i in old_p.argmax(1)]

    vec = joblib.load(os.path.join(common.ROOT, "models", "sentiment_vectorizer.pkl"))
    new = joblib.load(os.path.join(common.ROOT, "models", "sentiment_model.pkl"))
    new_p = new.predict_proba(vec.transform(train.prep_sentiment(texts)))
    new_pred = [str(new.classes_[i]) for i in new_p.argmax(1)]

    cal_old = calibration_metrics(y, old_p, old_classes)
    cal_new = calibration_metrics(y, new_p, new.classes_)
    out["sentiment_model_heldout"] = {
        "old": {**classification(y, old_pred, common.SENTIMENTS), "calibration": cal_old},
        "new": {**classification(y, new_pred, common.SENTIMENTS), "calibration": cal_new},
        "mcnemar": mcnemar(y, old_pred, new_pred),
    }
    for name, pred in (("old", old_pred), ("new", new_pred)):
        out["sentiment_model_heldout"][name]["confusion"] = confusion_figure(
            y, pred, common.SENTIMENTS, f"Sentiment, held-out tweets ({name})",
            os.path.join(FIGURES, f"confusion_sentiment_{name}.png"))
    reliability_figure({"original": cal_old, "new": cal_new}, "Sentiment calibration (held-out)",
                       os.path.join(FIGURES, "reliability_sentiment.png"))


def evaluate_topic(old_dir, out):
    import pipeline
    data = common.topic_data()
    texts, y = data["test"]
    lemmas = [pipeline.clean_text(t) for t in texts]

    old_vec = joblib.load(os.path.join(old_dir, "models", "intent_vectorizer.pkl"))
    old = joblib.load(os.path.join(old_dir, "models", "intent_model.pkl"))
    with open(os.path.join(old_dir, "models", "intent_label_map.json"), encoding="utf-8") as fh:
        names = {int(k): v for k, v in json.load(fh).items()}
    old_p = old.predict_proba(old_vec.transform(lemmas))
    old_classes = [names[int(c)] for c in old.classes_]
    old_pred = [old_classes[i] for i in old_p.argmax(1)]

    new = pipeline.intent_model
    prepared = lemmas if pipeline.TOPIC_PREPROCESSING == "spacy_lemma" else [light_clean(t) for t in texts]
    new_p = new.predict_proba(pipeline.intent_vectorizer.transform(prepared))
    new_pred = [str(new.classes_[i]) for i in new_p.argmax(1)]

    labels = sorted(set(y))
    strip = lambda d: {k: v for k, v in d.items() if k != "per_class"}
    out["topic_model_heldout"] = {
        "old": {**strip(classification(y, old_pred, labels)),
                "calibration": calibration_metrics(y, old_p, old_classes)},
        "new": {**strip(classification(y, new_pred, labels)),
                "calibration": calibration_metrics(y, new_p, new.classes_)},
        "mcnemar": mcnemar(y, old_pred, new_pred),
        "note": "The original model was trained with a random split that did not group duplicates, "
                "so it may have seen near-copies of some of these rows.",
    }
    reliability_figure({"original": out["topic_model_heldout"]["old"]["calibration"],
                        "new": out["topic_model_heldout"]["new"]["calibration"]},
                       "Topic calibration (held-out)", os.path.join(FIGURES, "reliability_topic.png"))
    if "ecommerce_test" in data:
        e_texts, e_y = data["ecommerce_test"]
        added = set(pipeline.MODEL_CARD["topic"]["ecommerce_labels_added"])
        e_prep = [pipeline.clean_text(t) if pipeline.TOPIC_PREPROCESSING == "spacy_lemma" else light_clean(t)
                  for t in e_texts]
        pred = [str(p) for p in new.predict(pipeline.intent_vectorizer.transform(e_prep))]
        out["topic_ecommerce_heldout"] = {
            **classification(e_y, pred, sorted(added)),
            "synthetic_share": round(data["ecommerce_test_sources"].count("synthetic") / len(e_y), 3),
        }


def run_pipeline(backend, source, workdir, tag):
    target = os.path.join(workdir, f"{tag}.json")
    subprocess.run([sys.executable, os.path.join(common.ML, "run_pipeline.py"), backend, source, target],
                   check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    with open(target, encoding="utf-8") as fh:
        return json.load(fh)


def evaluate_end_to_end(old_dir, workdir, out, name, source, sentiment_col, type_col, figures=False):
    rows = common.read_csv(source)
    runs = {"old": run_pipeline(os.path.join(old_dir, "backend"), source, workdir, name + "_old"),
            "new": run_pipeline(os.path.join(common.ROOT, "backend"), source, workdir, name + "_new")}
    entry = {}
    for task, column, key in (("sentiment", sentiment_col, "sentiment"), ("intent", type_col, "feedback_type")):
        keep = [i for i, r in enumerate(rows) if r.get(column, "").strip()]
        y = [rows[i][column].strip().lower() for i in keep]
        preds = {v: [runs[v]["results"][i][key] for i in keep] for v in runs}
        labels = sorted(set(y))
        entry[task] = {v: classification(y, preds[v], labels) for v in runs}
        entry[task]["mcnemar"] = mcnemar(y, preds["old"], preds["new"])
        if "category" in rows[0]:
            per = {}
            for i, truth, a, b in zip(keep, y, preds["old"], preds["new"]):
                c = per.setdefault(rows[i]["category"], {"n": 0, "old": 0, "new": 0})
                c["n"] += 1
                c["old"] += a == truth
                c["new"] += b == truth
            entry[task]["by_category"] = per
        if figures:
            for v in runs:
                all_labels = sorted(set(y) | set(preds[v]))
                entry[task][v]["confusion"] = confusion_figure(
                    y, preds[v], all_labels, f"{task.title()}, challenge set ({v})",
                    os.path.join(FIGURES, f"confusion_{name}_{task}_{v}.png"))
    entry["speed_ms"] = {v: runs[v]["ms_per_text"] for v in runs}
    entry["memory_mb"] = {v: runs[v]["memory_mb"] for v in runs}
    if figures:
        new = runs["new"]["results"]
        for task, column, key in (("sentiment", sentiment_col, "sentiment"), ("intent", type_col, "feedback_type")):
            keep = [i for i, r in enumerate(rows) if r.get(column, "").strip()]
            ok = [new[i][key] == rows[i][column] for i in keep]
            flagged = [new[i]["needs_review"] for i in keep]
            entry[task]["review_flag"] = {
                "flagged": int(sum(flagged)),
                "accuracy_flagged": round(float(np.mean([o for o, f in zip(ok, flagged) if f] or [0])), 3),
                "accuracy_not_flagged": round(float(np.mean([o for o, f in zip(ok, flagged) if not f] or [0])), 3),
            }
        entry["errors"] = [
            {"id": r["id"], "category": r["category"], "text": r["text"],
             "expected": f'{r[sentiment_col]}/{r[type_col] or "-"}',
             "predicted": f'{p["sentiment"]}/{p["feedback_type"]}'}
            for r, p in zip(rows, new)
            if p["sentiment"] != r[sentiment_col] or (r[type_col] and p["feedback_type"] != r[type_col])
        ]
    out[name] = entry


def markdown(out):
    lines = ["# Evaluation results", "", "Generated by `python ml/evaluate.py`. Do not edit by hand.", ""]

    def row(*cells):
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")

    def table(*head):
        row(*head)
        row(*["---"] * len(head))

    pct = lambda v: f"{100 * v:.1f}%"
    for key, title in (("sentiment_model_heldout", "Sentiment model, held-out tweets"),
                       ("topic_model_heldout", "Topic model, held-out support queries")):
        e = out[key]
        lines += [f"## {title} (n = {e['old']['n']})", ""]
        table("Metric", "Original", "New")
        for m, label in (("accuracy", "Accuracy"), ("macro_f1", "Macro F1"), ("weighted_f1", "Weighted F1")):
            row(label, pct(e["old"][m]), pct(e["new"][m]))
        for m, label in (("ece", "Expected calibration error (lower is better)"), ("brier", "Brier score (lower is better)")):
            row(label, e["old"]["calibration"][m], e["new"]["calibration"][m])
        lines += ["", f"McNemar test: {e['mcnemar']}", ""]
    for key, title in (("challenge", "End to end: frozen challenge set"), ("genz", "End to end: Gen Z set (development data)"),
                       ("blind30", "End to end: 30-item set (development data)")):
        if key not in out:
            continue
        e = out[key]
        lines += [f"## {title}", ""]
        table("Task", "n", "Original accuracy", "New accuracy", "Original macro F1", "New macro F1", "McNemar p")
        for task in ("sentiment", "intent"):
            t = e[task]
            row(task.title(), t["old"]["n"], pct(t["old"]["accuracy"]), pct(t["new"]["accuracy"]),
                pct(t["old"]["macro_f1"]), pct(t["new"]["macro_f1"]), t["mcnemar"]["p_value"])
        lines.append("")
        if key == "challenge":
            table("Category", "n", "Sentiment original", "Sentiment new", "Intent original", "Intent new")
            for c, s in e["sentiment"]["by_category"].items():
                i = e["intent"]["by_category"].get(c)
                row(c, s["n"], s["old"], s["new"], i["old"] if i else "-", i["new"] if i else "-")
            lines.append("")
            for task in ("sentiment", "intent"):
                lines += [f"### Per class: {task}", ""]
                table("Class", "Support", "Original P", "Original R", "Original F1", "New P", "New R", "New F1")
                for c, v in e[task]["new"]["per_class"].items():
                    o = e[task]["old"]["per_class"][c]
                    row(c, int(v["support"]), o["precision"], o["recall"], o["f1-score"],
                        v["precision"], v["recall"], v["f1-score"])
                lines.append("")
            lines += ["### Remaining errors of the new system", ""]
            table("ID", "Text", "Expected", "Predicted")
            for err in e["errors"]:
                row(err["id"], err["text"].replace("|", "/"), err["expected"], err["predicted"])
            lines.append("")
    if "topic_ecommerce_heldout" in out:
        e = out["topic_ecommerce_heldout"]
        lines += ["## New e-commerce topic labels (held-out)", "",
                  f"n = {e['n']}, accuracy {pct(e['accuracy'])}, macro F1 {pct(e['macro_f1'])}, "
                  f"synthetic share of this test {pct(e['synthetic_share'])}. The original model cannot predict these labels.", ""]
    return "\n".join(lines) + "\n"


def main():
    os.makedirs(FIGURES, exist_ok=True)
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        extract_baseline(tmp)
        evaluate_end_to_end(tmp, tmp, out, "challenge", os.path.join(common.ML, "eval", "challenge_test.csv"),
                            "sentiment", "feedback_type", figures=True)
        for name, filename in (("genz", "genz_testset.csv"), ("blind30", "blind_set.csv")):
            path = os.path.join(common.RESEARCH_DATA, filename)
            if os.path.exists(path):
                evaluate_end_to_end(tmp, tmp, out, name, path, "expected_sentiment", "expected_type")
        evaluate_sentiment(tmp, out)
        evaluate_topic(tmp, out)
    out["challenge_set_sha256"] = common.sha256(os.path.join(common.ML, "eval", "challenge_test.csv"))
    with open(os.path.join(REPORTS, "evaluation.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    with open(os.path.join(REPORTS, "evaluation.md"), "w", encoding="utf-8") as fh:
        fh.write(markdown(out))
    print(markdown(out)[:4000])


if __name__ == "__main__":
    main()
