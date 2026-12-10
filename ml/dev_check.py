"""Quick error listing on DEVELOPMENT data (never the challenge set).

    python ml/dev_check.py
"""
import os

import common
from pipeline import analyze_feedback

SETS = [
    ("dev", os.path.join(common.ML, "eval", "dev_set.csv"), "sentiment", "feedback_type"),
    ("genz", os.path.join(common.RESEARCH_DATA, "genz_testset.csv"), "expected_sentiment", "expected_type"),
    ("blind30", os.path.join(common.RESEARCH_DATA, "blind_set.csv"), "expected_sentiment", "expected_type"),
]

for name, path, s_col, t_col in SETS:
    if not os.path.exists(path):
        continue
    rows = common.read_csv(path)
    s_ok = s_n = t_ok = t_n = 0
    errors = []
    for r in rows:
        p = analyze_feedback(r["text"])
        es, et = r[s_col].strip().lower(), r[t_col].strip().lower()
        s_n += bool(es)
        t_n += bool(et)
        s_ok += es == p["sentiment"]
        t_ok += bool(et) and et == p["feedback_type"]
        if (es and es != p["sentiment"]) or (et and et != p["feedback_type"]):
            errors.append(f"  {r['text'][:80]!r} want {es}/{et} got {p['sentiment']}/{p['feedback_type']} "
                          f"[{p['analysis_rule'] or p['sentiment_confidence_source']}]")
    print(f"{name}: sentiment {s_ok}/{s_n}, intent {t_ok}/{t_n}")
    print("\n".join(errors[:25]))
