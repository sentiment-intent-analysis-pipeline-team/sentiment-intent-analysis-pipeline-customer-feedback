"""Trains and compares sarcasm models on CPU. Run with the training
environment (torch and transformers are not needed in production):

    python ml/train_sarcasm.py baseline
    python ml/train_sarcasm.py google/electra-small-discriminator OUT_DIR

Selection uses the validation data only; the test sets are never read here
(sarcasm_data.splits removes their sentences from training).
"""
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sarcasm_data  # noqa: E402
from sarcasm_data import LITERAL  # noqa: E402

SEED = 7
MAX_TOKENS = 64


def scores(truth, prob, threshold=0.5):
    pred = prob >= threshold
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def validation_sets():
    _, val = sarcasm_data.splits(SEED)
    dev = [r for r in sarcasm_data.eval_file("sarcasm_dev.txt") if r["sarcasm"] != "unclear"]
    return {
        "handwritten": ([r["text"] for r in dev], np.array([r["sarcasm"] == "yes" for r in dev])),
        "feedback": ([t for t, _, s in val if s == "feedback"], np.array([l != LITERAL for _, l, s in val if s == "feedback"])),
        "tweets": ([t for t, _, s in val if s == "tweets"], np.array([l != LITERAL for _, l, s in val if s == "tweets"])),
    }


def baseline():
    """Word and character n-grams with logistic regression."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union

    train, _ = sarcasm_data.splits(SEED)
    model = make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
        LogisticRegression(max_iter=2000, class_weight="balanced", C=4))
    model.fit([t for t, _, _ in train], [l for _, l, _ in train])
    literal = list(model.classes_).index(LITERAL)
    out = {name: scores(truth, 1 - model.predict_proba(texts)[:, literal])
           for name, (texts, truth) in validation_sets().items()}
    print("baseline", json.dumps(out))


def transformer(name, out_dir, epochs=3, batch=32, lr=5e-5):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(4)
    train, _ = sarcasm_data.splits(SEED)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3)
    counts = np.bincount([l for _, l, _ in train], minlength=3)
    # Softened inverse-frequency weights: the mock-compliment class is rare.
    weights = torch.tensor(np.sqrt(counts.sum() / (3 * counts)), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    steps = epochs * ((len(train) + batch - 1) // batch)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = steps // 10
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: (s + 1) / warmup if s < warmup else max(0.0, (steps - s) / (steps - warmup)))
    sets = validation_sets()

    def probabilities(texts):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                enc = tokenizer(texts[i:i + 64], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
                out.append(torch.softmax(model(**enc).logits, -1).numpy())
        return np.vstack(out)

    best, history = -1.0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train)))
        random.shuffle(order)
        start, total = time.time(), 0.0
        for i in range(0, len(order), batch):
            rows = [train[j] for j in order[i:i + batch]]
            enc = tokenizer([t for t, _, _ in rows], padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
            loss = loss_fn(model(**enc).logits, torch.tensor([l for _, l, _ in rows]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step(); schedule.step(); optimiser.zero_grad()
            total += loss.item()
        result = {n: scores(truth, 1 - probabilities(texts)[:, LITERAL]) for n, (texts, truth) in sets.items()}
        # Customer feedback matters most here; tweets check it generalises.
        selection = 0.7 * result["handwritten"]["f1"] + 0.3 * result["tweets"]["f1"]
        history.append({"epoch": epoch, "loss": round(total / (len(order) / batch), 4), "selection": round(selection, 3), **result})
        print(json.dumps(history[-1]), f"{time.time() - start:.0f}s", flush=True)
        if selection > best:
            best = selection
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "training.json"), "w") as f:
        json.dump({"base_model": name, "seed": SEED, "max_tokens": MAX_TOKENS, "batch": batch, "lr": lr,
                   "train_examples": len(train), "history": history, "best_selection": round(best, 3)}, f, indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "baseline":
        baseline()
    else:
        transformer(sys.argv[1], sys.argv[2], epochs=int(sys.argv[3]) if len(sys.argv) > 3 else 3)
