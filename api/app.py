
"""Thin HTTP wrapper around the pipeline. No ML logic lives here."""
import hmac
import os
import sys

import psutil
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from pipeline import analyze_feedback  # noqa: E402

API_KEY = os.environ.get("API_KEY", "")
RENDER_MEMORY_LIMIT_MB = 512
MAX_TEXT_LENGTH = 1000
MAX_BATCH = 50

app = FastAPI(title="Feedback analysis API")


class AnalyzeIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)


def verify_api_key(x_api_key: str | None):
    if not API_KEY or not x_api_key or not hmac.compare_digest(
        x_api_key, API_KEY
    ):
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/memory")
def memory(x_api_key: str | None = Header(default=None)):
    verify_api_key(x_api_key)

    process = psutil.Process(os.getpid())
    rss_bytes = process.memory_info().rss
    rss_mb = round(rss_bytes / (1024 * 1024), 2)
    usage_percent = round(
        (rss_mb / RENDER_MEMORY_LIMIT_MB) * 100, 2
    )

    return {
        "process_id": process.pid,
        "memory_usage_mb": rss_mb,
        "render_memory_limit_mb": RENDER_MEMORY_LIMIT_MB,
        "usage_percent": usage_percent,
        "headroom_mb": round(RENDER_MEMORY_LIMIT_MB - rss_mb, 2),
        "target_below_450_mb": rss_mb < 450,
    }


@app.post("/analyze")
def analyze(body: AnalyzeIn, x_api_key: str | None = Header(default=None)):
    verify_api_key(x_api_key)

    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text is empty")

    return analyze_feedback(text)


class AnalyzeBatchIn(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_BATCH)


@app.post("/analyze/batch")
def analyze_batch(body: AnalyzeBatchIn, x_api_key: str | None = Header(default=None)):
    """Several texts in one request (used for YouTube comment imports). Each
    item is analysed exactly like /analyze; an empty item yields null."""
    verify_api_key(x_api_key)

    if any(len(t) > MAX_TEXT_LENGTH for t in body.texts):
        raise HTTPException(status_code=422, detail="A text is longer than 1000 characters")
    return {"results": [analyze_feedback(t.strip()) if t.strip() else None for t in body.texts]}
