"""
GeoPredict Agent — central configuration (API keys + paths).
सभी environment variables यहाँ load होते हैं।
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root (folder containing main.py)
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHROMA_DIR = DATA_DIR / "chroma"
SQLITE_PATH = DATA_DIR / "geopredict.sqlite"
NN_WEIGHTS_PATH = ROOT / "nn_model" / "risk_mlp.pt"

load_dotenv(ROOT / ".env")


def _get(name: str, default: str | None = None) -> str | None:
    v = os.getenv(name, default)
    if v is None or str(v).strip() == "":
        return None
    return str(v).strip()


# --- LLM (Groq) ---
GROQ_API_KEY: str | None = _get("GROQ_API_KEY")
# Default matches current Groq production IDs (3.1 70B was decommissioned — use 3.3 or see console.groq.com/docs/models).
GROQ_MODEL: str = _get("GROQ_MODEL") or "llama-3.3-70b-versatile"

# --- News & media ---
NEWSDATA_API_KEY: str | None = _get("NEWSDATA_API_KEY")
YOUTUBE_API_KEY: str | None = _get("YOUTUBE_API_KEY")

# --- Reddit (app-only OAuth — read posts; https://www.reddit.com/prefs/apps ) ---
REDDIT_CLIENT_ID: str | None = _get("REDDIT_CLIENT_ID")
REDDIT_CLIENT_SECRET: str | None = _get("REDDIT_CLIENT_SECRET")
REDDIT_USER_AGENT: str | None = _get("REDDIT_USER_AGENT")
REDDIT_SUBREDDITS: str = _get("REDDIT_SUBREDDITS") or "worldnews+geopolitics+internationalrelations"

# Comma-separated RSS URLs (optional; defaults applied in tools if empty)
RSS_FEED_URLS: str | None = _get("RSS_FEED_URLS")

# --- fal.ai (Grok Imagine) ---
FAL_KEY: str | None = _get("FAL_KEY")

# --- X (Twitter) ---
X_API_KEY: str | None = _get("X_API_KEY")
X_API_SECRET: str | None = _get("X_API_SECRET")
X_ACCESS_TOKEN: str | None = _get("X_ACCESS_TOKEN")
X_ACCESS_TOKEN_SECRET: str | None = _get("X_ACCESS_TOKEN_SECRET")
X_BEARER_TOKEN: str | None = _get("X_BEARER_TOKEN")

# --- Runtime ---
CONTINUOUS_INTERVAL_HOURS: int = int(_get("CONTINUOUS_INTERVAL_HOURS") or "2")
NN_INPUT_DIM: int = int(_get("NN_INPUT_DIM") or "10")

# Forward outlook window (days from today; used in analyst + forecaster + UI copy)
_FORECAST_H_DAYS = int(_get("FORECAST_HORIZON_DAYS") or "90")
FORECAST_HORIZON_DAYS: int = max(14, min(180, _FORECAST_H_DAYS))

# LLM sampling (lower = steadier analyst, slightly higher = more diverse futures)
def _float_env(name: str, default: str) -> float:
    try:
        return float(_get(name) or default)
    except (TypeError, ValueError):
        return float(default)


GROQ_TEMP_ANALYST: float = max(0.0, min(1.0, _float_env("GROQ_TEMP_ANALYST", "0.22")))
GROQ_TEMP_FORECAST: float = max(0.0, min(1.0, _float_env("GROQ_TEMP_FORECAST", "0.30")))

# Ensure data dirs exist at import (safe for desktop + Replit)
DATA_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
