"""Runs analyze_feedback from a chosen backend folder over a CSV of texts and
writes the predictions as JSON. Used to compare the original and new pipelines
on identical input, each in its own process.

    python ml/run_pipeline.py <backend_dir> <input.csv> <output.json>
"""
import csv
import json
import sys
import time

backend, source, target = sys.argv[1:4]
sys.path.insert(0, backend)

import psutil  # noqa: E402
from pipeline import analyze_feedback  # noqa: E402

with open(source, encoding="utf-8-sig", newline="") as fh:
    rows = list(csv.DictReader(fh))
analyze_feedback("warm up")
start = time.perf_counter()
results = [analyze_feedback(r["text"]) for r in rows]
elapsed = time.perf_counter() - start

with open(target, "w", encoding="utf-8") as fh:
    json.dump({"results": results, "ms_per_text": round(1000 * elapsed / max(len(rows), 1), 2),
               "memory_mb": round(psutil.Process().memory_info().rss / 1048576, 1)}, fh)
print(f"{len(rows)} texts, {1000 * elapsed / max(len(rows), 1):.1f} ms each")
