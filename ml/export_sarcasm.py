"""Turns a trained run into the files the server loads: calibrates it, exports
it to ONNX, shrinks it to 8-bit weights and chooses the decision thresholds,
all on validation data.

    python ml/export_sarcasm.py RUN_DIR [models/sarcasm]
"""
import csv
import glob
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))
sys.path.insert(0, os.path.join(ROOT, "backend"))

import torch  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

import sarcasm  # noqa: E402
import sarcasm_data  # noqa: E402
from sarcasm_data import LITERAL  # noqa: E402
from train_sarcasm import MAX_TOKENS, scores, validation_sets  # noqa: E402


# Most feedback is not sarcastic, so a false alarm does more harm than a miss: at
# most 3 in 100 genuine messages may be re-read as sarcasm.
MAX_FALSE_ALARMS_ON_GENUINE = 0.03


def genuine_feedback():
    """Sincere customer messages written for the sentiment and intent models.
    The sarcasm model was never trained or tested on them."""
    train, _ = sarcasm_data.splits()
    seen = {sarcasm_data.key(t) for t, _, _ in train}
    texts = []
    for path in sorted(glob.glob(os.path.join(ROOT, "ml", "data", "authored_*.txt"))):
        with open(path, encoding="utf-8") as f:
            texts += [line.strip() for line in f if line.strip() and not line.startswith("#")]
    with open(os.path.join(ROOT, "ml", "eval", "dev_set.csv"), encoding="utf-8") as f:
        texts += [row["text"] for row in csv.DictReader(f)]
    return [t for t in dict.fromkeys(texts) if sarcasm_data.key(t) not in seen]


class LogitsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


def main(run_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(run_dir)
    model = AutoModelForSequenceClassification.from_pretrained(run_dir, attn_implementation="eager").eval()
    sample = tokenizer(["Great, it broke again."], return_tensors="pt")
    full = os.path.join(out_dir, "full.onnx")
    names = ["input_ids", "attention_mask", "token_type_ids"]
    torch.onnx.export(
        LogitsOnly(model), tuple(sample[n] for n in names), full, input_names=names, output_names=["logits"],
        dynamic_axes={**{n: {0: "batch", 1: "tokens"} for n in names}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False)
    quantize_dynamic(full, os.path.join(out_dir, "model.onnx"), weight_type=QuantType.QInt8)
    os.remove(full)
    tokenizer.backend_tokenizer.save(os.path.join(out_dir, "tokenizer.json"))

    config = {"max_tokens": MAX_TOKENS, "temperature": 1.0, "yes_threshold": 0.5,
              "uncertain_threshold": 0.3, "min_words": 3}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f)
    sarcasm.MODEL_DIR, sarcasm._loaded = out_dir, None

    # Temperature scaling on all validation data, using the shrunken model.
    _, val = sarcasm_data.splits()
    dev = [r for r in sarcasm_data.eval_file("sarcasm_dev.txt") if r["sarcasm"] != "unclear"]
    texts = [t for t, _, _ in val] + [r["text"] for r in dev]
    truth = np.array([l != LITERAL for _, l, _ in val] + [r["sarcasm"] == "yes" for r in dev])
    session, tok = sarcasm._load()[0], sarcasm._load()[1]
    logits = []
    for t in texts:
        enc = tok.encode(t)
        feed = {"input_ids": [enc.ids], "attention_mask": [enc.attention_mask], "token_type_ids": [enc.type_ids]}
        wanted = {i.name for i in session.get_inputs()}
        logits.append(session.run(None, {k: np.array(v, dtype=np.int64) for k, v in feed.items() if k in wanted})[0][0])
    logits = np.array(logits)

    def p_sarcastic(temperature):
        z = logits / temperature
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return 1 - z[:, LITERAL] / z.sum(axis=1)

    def loss(temperature):
        p = np.clip(p_sarcastic(temperature), 1e-6, 1 - 1e-6)
        return -np.mean(np.where(truth, np.log(p), np.log(1 - p)))

    temperature = float(min(np.arange(0.5, 5.01, 0.05), key=loss))
    config["temperature"] = round(temperature, 2)

    # "yes" threshold: the best F1 on the hand-written feedback (weighted) and
    # tweets, among thresholds that wrongly flag at most 1 in 20 sincere
    # hand-written messages.
    p = p_sarcastic(temperature)
    n_val = len(val)
    hand_p, hand_t = p[n_val:], truth[n_val:]
    tweet = np.array([s == "tweets" for _, _, s in val] + [False] * len(dev))
    best = None
    for threshold in np.arange(0.30, 0.96, 0.01):
        false_alarm = float(((hand_p >= threshold) & ~hand_t).sum() / (~hand_t).sum())
        if false_alarm > 0.05:
            continue
        value = 0.7 * scores(hand_t, hand_p, threshold)["f1"] + 0.3 * scores(truth[tweet], p[tweet], threshold)["f1"]
        if best is None or value > best[0] + 1e-9:
            best = (value, float(threshold))
    chosen = best[1] if best else 0.9
    config["uncertain_threshold"] = round(max(0.15, chosen - 0.25), 2)
    # Raise the bar for "yes" until false alarms on genuine feedback are rare
    # enough. Messages between the two thresholds are reported as uncertain.
    sarcasm._loaded = None
    genuine = np.array([1 - sarcasm.probabilities(t)[LITERAL] for t in genuine_feedback()])
    chosen = round(float(chosen), 2)
    while chosen < 0.95 and (genuine >= chosen).mean() > MAX_FALSE_ALARMS_ON_GENUINE:
        chosen = round(chosen + 0.01, 2)
    config["yes_threshold"] = chosen
    print(f"genuine messages: {len(genuine)}, false alarms: {(genuine >= chosen).mean():.1%}", file=sys.stderr)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    shutil.copy(os.path.join(run_dir, "training.json"), os.path.join(out_dir, "training.json"))

    report = {}
    sarcasm._loaded = None
    for name, (xs, t) in validation_sets().items():
        q = np.array([1 - sarcasm.probabilities(x)[LITERAL] for x in xs])
        report[name] = scores(t, q, config["yes_threshold"])
    size = os.path.getsize(os.path.join(out_dir, "model.onnx")) / 1e6
    print(json.dumps({"config": config, "model_mb": round(size, 1), "validation": report}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "models", "sarcasm"))
