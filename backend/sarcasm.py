"""Contextual sarcasm detection with a small fine-tuned transformer.

The model reads the whole message and returns three probabilities: literal,
sarcastic criticism ("Great, it broke again") and sarcastic compliment ("Ugh,
it's so good I'll have to come back"). It runs with ONNX Runtime on the CPU;
PyTorch is only needed to train it (ml/train_sarcasm.py).

If the model files or the runtime are missing, `predict` returns None and the
pipeline behaves as it did before.
"""
import json
import os
import re

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "sarcasm")
_loaded = None


def _load():
    global _loaded
    if _loaded is None:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            with open(os.path.join(MODEL_DIR, "config.json"), encoding="utf-8") as f:
                config = json.load(f)
            tokenizer = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
            tokenizer.enable_truncation(max_length=config["max_tokens"])
            options = ort.SessionOptions()
            # The free server has a fraction of one CPU and 512 MB: one thread,
            # and no memory arena that grows and is never given back.
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.enable_cpu_mem_arena = False
            session = ort.InferenceSession(os.path.join(MODEL_DIR, "model.onnx"), options,
                                           providers=["CPUExecutionProvider"])
            inputs = {i.name for i in session.get_inputs()}
            _loaded = (session, tokenizer, config, inputs)
        except Exception as error:  # missing package or files
            print(f"Sarcasm model not available: {error}")
            _loaded = False
    return _loaded or None


def available():
    return _load() is not None


def probabilities(text):
    session, tokenizer, config, inputs = _load()
    enc = tokenizer.encode(text)
    feed = {"input_ids": enc.ids, "attention_mask": enc.attention_mask, "token_type_ids": enc.type_ids}
    feed = {k: np.array([v], dtype=np.int64) for k, v in feed.items() if k in inputs}
    logits = session.run(None, feed)[0][0] / config["temperature"]
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def judge(p_sarcastic, rule_cue, words, config):
    """Turns the model probability and the old keyword rule into yes / no / uncertain."""
    if p_sarcastic >= config["yes_threshold"]:
        # Two or three words carry too little context to be sure.
        return "uncertain" if words <= config["min_words"] else "yes"
    if p_sarcastic >= config["uncertain_threshold"]:
        # The rule and the model agreeing is enough to say yes.
        return "yes" if rule_cue else "uncertain"
    return "uncertain" if rule_cue else "no"


def predict(text, rule_cue=False):
    """{"label": "yes"|"no"|"uncertain", "probability": float, "direction": "criticism"|"compliment"}
    or None when the model is not available."""
    if _load() is None:
        return None
    config = _loaded[2]
    literal, criticism, compliment = (float(x) for x in probabilities(text))
    p = criticism + compliment
    words = len(re.findall(r"[A-Za-z0-9']+", text))
    return {
        "label": judge(p, rule_cue, words, config),
        "probability": p,
        "direction": "compliment" if compliment > criticism else "criticism",
    }
