"""
Small helpers: JSON repair, probability parsing, X posting.
छोटे utility functions — shared across agent + UI.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import config

logger = logging.getLogger(__name__)


def clamp_prob(p: float) -> float:
    return max(0.0, min(100.0, float(p)))


def coerce_forecast_date(raw: str | None, fallback_day_offset: int, horizon_days: int) -> str:
    """ISO date within [today, today+horizon]; repair bad LLM dates."""
    today = datetime.now(timezone.utc).date()
    h = max(7, min(int(horizon_days), 365))
    if raw:
        s = str(raw).strip()[:10]
        for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
            try:
                d = datetime.strptime(s, fmt).date()
                delta = (d - today).days
                if 0 <= delta <= h:
                    return d.isoformat()
            except ValueError:
                continue
    off = max(1, min(int(fallback_day_offset), h))
    return (today + timedelta(days=off)).isoformat()


def renormalize_prediction_probs(predictions: list[dict[str, Any]]) -> None:
    """Scale scenario % so they sum ~100 when the model drifts."""
    if not predictions:
        return
    total = sum(float(p.get("probability_percent") or 0) for p in predictions)
    if total <= 0:
        eq = 100.0 / len(predictions)
        for p in predictions:
            p["probability_percent"] = round(eq, 1)
        return
    if 95 <= total <= 105:
        for p in predictions:
            p["probability_percent"] = clamp_prob(float(p.get("probability_percent") or 0))
        return
    factor = 100.0 / total
    for p in predictions:
        p["probability_percent"] = clamp_prob(float(p.get("probability_percent") or 0) * factor)


def extract_json_blob(text: str) -> dict[str, Any] | None:
    """Best-effort JSON object extraction from LLM output."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def post_to_x(text: str, image_url: str | None = None) -> tuple[bool, str]:
    """
    Post tweet (optional image via media upload from URL).
    Requires tweepy + OAuth1 user context for v2 media + tweet.
    """
    if not all(
        [
            config.X_API_KEY,
            config.X_API_SECRET,
            config.X_ACCESS_TOKEN,
            config.X_ACCESS_TOKEN_SECRET,
        ]
    ):
        return False, "X API credentials not configured in .env"

    try:
        import io

        import requests
        import tweepy

        client = tweepy.Client(
            consumer_key=config.X_API_KEY,
            consumer_secret=config.X_API_SECRET,
            access_token=config.X_ACCESS_TOKEN,
            access_token_secret=config.X_ACCESS_TOKEN_SECRET,
        )
        auth = tweepy.OAuth1UserHandler(
            config.X_API_KEY,
            config.X_API_SECRET,
            config.X_ACCESS_TOKEN,
            config.X_ACCESS_TOKEN_SECRET,
        )
        api_v1 = tweepy.API(auth)

        media_id = None
        if image_url:
            try:
                r = requests.get(image_url, timeout=60)
                r.raise_for_status()
                buf = io.BytesIO(r.content)
                buf.name = "geo.jpg"
                media = api_v1.media_upload(filename="geo.jpg", file=buf)
                media_id = media.media_id
            except Exception as e:
                logger.warning("Image upload failed, posting text only: %s", e)

        if media_id:
            client.create_tweet(text=text[:280], media_ids=[str(media_id)])
        else:
            client.create_tweet(text=text[:280])
        return True, "Posted to X."
    except Exception as e:
        logger.exception("X post failed: %s", e)
        return False, str(e)
