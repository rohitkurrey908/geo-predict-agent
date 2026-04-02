"""
LangGraph node implementations — सभी 4 workers + supervisor + reflect.
Collector → Analyst → Forecaster → Visualizer+Alert → Reflect
"""
from __future__ import annotations

import json
import logging
import operator
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, TypedDict

import torch
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

import config
from agent.memory import get_memory
from agent.tools import fetch_newsdata_headlines, fetch_reddit_hot, fetch_rss_headlines, fetch_youtube_snippets
from nn_model.model import RiskMLP, load_weights, news_text_to_feature_vector
from utils.helpers import (
    clamp_prob,
    coerce_forecast_date,
    extract_json_blob,
    renormalize_prediction_probs,
)
from visualizer.grok_imagine import generate_photo_and_video

logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    """Shared graph state — Hindi/English comments for clarity."""

    user_query: str
    pipeline_mode: str  # "continuous" | "manual" | "chat"
    news_summary: str
    analyst_notes: str
    risk_score: float  # 0–1 from MLP
    predictions: list[dict[str, Any]]  # event_name, probability, date, rationale (why this future)
    preparation_steps: list[str]
    alerts: list[str]
    image_url: str | None
    video_url: str | None
    reflection: str
    errors: Annotated[list[str], operator.add]
    primary_event: str
    outlook_headline: str  # one-line “what to watch” from forecaster


def _llm(*, temp: float | None = None) -> ChatGroq:
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY missing")
    t = config.GROQ_TEMP_ANALYST if temp is None else temp
    return ChatGroq(
        groq_api_key=config.GROQ_API_KEY,
        model_name=config.GROQ_MODEL,
        temperature=t,
        max_tokens=4096,
    )


def supervisor_node(state: AgentState) -> dict[str, Any]:
    """
    Supervisor — keys validate करता है और routing hints set करता है।
    """
    errs: list[str] = []
    if not config.GROQ_API_KEY:
        errs.append("GROQ_API_KEY missing — LLM disabled")
    if not config.FAL_KEY:
        errs.append("FAL_KEY missing — visuals will be skipped")
    if not config.NEWSDATA_API_KEY:
        logger.info("NEWSDATA_API_KEY missing — stub headlines until configured")
    return {"errors": errs}


def collector_node(state: AgentState) -> dict[str, Any]:
    """Collector — NewsData + YouTube + RSS + Reddit से raw feed."""
    try:
        uq = (state.get("user_query") or "").strip()
        news = fetch_newsdata_headlines()
        yt = fetch_youtube_snippets()
        rss = fetch_rss_headlines()
        reddit = fetch_reddit_hot()
        lines: list[str] = []
        for n in news:
            lines.append(f"- {n.get('title','')}: {n.get('description','')[:240]}")
        if rss:
            lines.append("RSS headlines:")
            for n in rss:
                lines.append(f"- {n.get('title','')}: {n.get('description','')[:240]}")
        if reddit:
            lines.append("Reddit (hot):")
            for n in reddit:
                lines.append(f"- {n.get('title','')}: {n.get('description','')[:240]}")
        if yt:
            lines.append("YouTube highlights:")
            for y in yt:
                lines.append(f"  • {y.get('title','')}")
        blob = "\n".join(lines)
        if uq:
            blob = f"User focus:\n{uq}\n\nLatest headlines:\n{blob}"
        return {"news_summary": blob[:12000]}
    except Exception as e:
        logger.exception("collector: %s", e)
        return {"errors": [f"collector: {e}"], "news_summary": ""}


def analyst_node(state: AgentState) -> dict[str, Any]:
    """Analyst — past forecasts + vector memory + current news → trajectory toward the future."""
    try:
        mem = get_memory()
        ctx = mem.search_context(state.get("news_summary") or state.get("user_query") or "geopolitics", k=4)
        prior = mem.prior_forecasts_text(15)
        llm = _llm()
        h = config.FORECAST_HORIZON_DAYS
        sys = SystemMessage(
            content=(
                "You are a global analyst covering geopolitics, science, education, health, environment, agriculture, food, economy, and technology focused on forward-looking implications. "
                "Use (1) our prior forecast records below as a baseline trajectory, "
                "(2) semantic memory snippets, and (3) the latest news bundle. "
                "Explicitly note: what themes are accelerating vs fading, what new risks appeared, "
                "and which prior scenario lines still look valid vs need revision. "
                "Do not invent URLs. Be concise, structured (short sections), and end with "
                f"2–3 bullet lines: “Most likely near-term direction” for roughly the next "
                f"14–{h} days (not beyond that window)."
            )
        )
        human = HumanMessage(
            content=(
                f"Prior forecasts from this system (newest first):\n{prior}\n\n"
                f"Semantic memory (retrieved):\n{ctx}\n\n"
                f"Current news bundle:\n{state.get('news_summary','')}\n\n"
                f"User query (optional): {state.get('user_query','')}"
            )
        )
        out = llm.invoke([sys, human])
        text = getattr(out, "content", str(out))
        return {"analyst_notes": text[:8000]}
    except Exception as e:
        logger.exception("analyst: %s", e)
        return {"errors": [f"analyst: {e}"], "analyst_notes": ""}


def forecaster_node(state: AgentState) -> dict[str, Any]:
    """
    Forecaster — MLP risk + JSON futures: explicit next outcomes from past + current signals.
    """
    try:
        mem = get_memory()
        prior = mem.prior_forecasts_text(15)
        text = (state.get("analyst_notes") or "") + "\n" + (state.get("news_summary") or "")
        x = news_text_to_feature_vector(text, config.NN_INPUT_DIM)
        model = RiskMLP(config.NN_INPUT_DIM)
        if not load_weights(model):
            # untrained — still forward random init (user should Train NN)
            logger.warning("MLP weights not found — run Train NN from UI.")
        model.eval()
        with torch.no_grad():
            risk = float(model(x).item())

        h = config.FORECAST_HORIZON_DAYS
        llm = _llm(temp=config.GROQ_TEMP_FORECAST)
        schema_hint = {
            "outlook_headline": "One short sentence: the single most important thing to watch in the outlook window",
            "predictions": [
                {
                    "event_name": "str",
                    "probability_percent": 0.0,
                    "forecast_date": "ISO date YYYY-MM-DD",
                    "rationale": "1–2 sentences: why this future outcome given prior forecasts + analyst notes + news",
                }
            ],
            "preparation_steps": ["str"],
            "alerts": ["str"],
        }
        sys = SystemMessage(
            content=(
                "You output ONLY valid JSON. Your job is predictive simulation: what happens NEXT "
                f"(not a recap of the past). Each scenario must be a plausible future branch within "
                f"the next {h} days (inclusive from today). "
                "Ground every branch in (a) prior system forecasts below, (b) analyst synthesis, "
                "(c) current headlines. "
                "Return exactly 4 or 5 competing futures; probability_percent must sum to roughly 100. "
                f"Each forecast_date must be an ISO date between today and today+{h} days. "
                "Every scenario MUST include a non-empty rationale. "
                "Include outlook_headline: one crisp sentence for policymakers (not a scenario list). "
                f"Incorporate neural risk score={risk:.4f} (0–1) as a soft prior—higher implies more "
                "volatility or escalation risk in the scenarios you emphasize.\n"
                f"Schema example: {json.dumps(schema_hint)}"
            )
        )
        human = HumanMessage(
            content=(
                f"Prior forecasts (this system's history — use for continuity):\n{prior}\n\n"
                f"Analyst notes:\n{state.get('analyst_notes','')}\n\n"
                f"News:\n{state.get('news_summary','')[:6000]}"
            )
        )
        raw = llm.invoke([sys, human])
        blob = extract_json_blob(getattr(raw, "content", str(raw))) or {}
        preds = blob.get("predictions") or []
        steps = blob.get("preparation_steps") or []
        alerts = blob.get("alerts") or []
        outlook_headline = str(blob.get("outlook_headline") or "").strip()[:500]

        norm: list[dict[str, Any]] = []
        for p in preds:
            try:
                prob = clamp_prob(float(p.get("probability_percent", 0)))
                norm.append(
                    {
                        "event_name": str(p.get("event_name", "Scenario"))[:500],
                        "probability_percent": prob,
                        "forecast_date": str(p.get("forecast_date", ""))[:64],
                        "rationale": str(p.get("rationale", ""))[:900],
                    }
                )
            except Exception:
                continue

        # Keep at most 5 scenarios; repair dates and probability mass
        norm = norm[:5]
        for i, p in enumerate(norm):
            step = 8 + i * max(3, h // 8)
            p["forecast_date"] = coerce_forecast_date(
                p.get("forecast_date"),
                step,
                h,
            )
        renormalize_prediction_probs(norm)
        norm.sort(key=lambda x: x.get("forecast_date") or "")

        primary = norm[0]["event_name"] if norm else "Geopolitical scenario"
        return {
            "risk_score": risk,
            "predictions": norm,
            "preparation_steps": [str(s) for s in steps][:12],
            "alerts": [str(a) for a in alerts][:12],
            "primary_event": primary,
            "outlook_headline": outlook_headline,
        }
    except Exception as e:
        logger.exception("forecaster: %s", e)
        return {
            "errors": [f"forecaster: {e}"],
            "risk_score": 0.5,
            "predictions": [],
            "preparation_steps": [],
            "alerts": [f"Forecaster error: {e}"],
            "primary_event": "Error",
            "outlook_headline": "",
        }


def visualizer_alert_node(state: AgentState) -> dict[str, Any]:
    """
    Visualizer + Alerts — हर important run पर photo + video (Grok Imagine).
    """
    try:
        primary = state.get("primary_event") or "Geopolitical forecast"
        risk = float(state.get("risk_score") or 0.0)
        preds = state.get("predictions") or []
        top = preds[0] if preds else {}
        prob = top.get("probability_percent", 0)
        img_prompt = (
            f"Cinematic editorial illustration: {primary}. "
            f"Geopolitical tension, maps, diplomacy, modern newsroom lighting, ultra detailed, 8k."
        )
        vid_prompt = (
            f"Short news-style motion: {primary}, probability {prob}%, risk index {risk:.2f}. "
            f"Dramatic but factual tone, broadcast graphics, 6 seconds."
        )
        img, vid = generate_photo_and_video(img_prompt, vid_prompt)

        alerts = list(state.get("alerts") or [])
        if risk >= 0.65:
            alerts = [f"HIGH RISK (NN): {risk*100:.1f}% — review preparation steps."] + alerts
        return {"image_url": img, "video_url": vid, "alerts": alerts}
    except Exception as e:
        logger.exception("visualizer: %s", e)
        return {"errors": [f"visualizer: {e}"], "image_url": None, "video_url": None}


def reflect_node(state: AgentState) -> dict[str, Any]:
    """Self-reflection — errors और coherence check (LLM critique)."""
    try:
        llm = _llm(temp=config.GROQ_TEMP_ANALYST)
        sys = SystemMessage(
            content=(
                "You are a self-critique module for forward forecasts. Check whether scenarios are "
                "grounded in the evidence chain (past forecasts → analyst view → news), whether "
                "probabilities are internally consistent, and what major unknowns could flip outcomes. "
                "Answer in 5–8 bullet points, English + one Hindi line at end."
            )
        )
        payload = {
            "risk": state.get("risk_score"),
            "predictions": state.get("predictions"),
            "alerts": state.get("alerts"),
            "errors": state.get("errors"),
            "analyst_excerpt": (state.get("analyst_notes") or "")[:2000],
        }
        human = HumanMessage(content=json.dumps(payload, ensure_ascii=False)[:12000])
        out = llm.invoke([sys, human])
        return {"reflection": getattr(out, "content", str(out))[:6000]}
    except Exception as e:
        logger.exception("reflect: %s", e)
        return {"reflection": f"Reflection failed: {e}"}


def persist_node(state: AgentState) -> dict[str, Any]:
    """SQLite + Chroma में primary prediction save करें।"""
    try:
        mem = get_memory()
        preds = state.get("predictions") or []
        if not preds:
            return {}
        top = preds[0]
        fd = top.get("forecast_date") or ""
        if not fd:
            fd = (datetime.now(timezone.utc) + timedelta(days=14)).date().isoformat()
        mem.add_prediction_record(
            event_name=str(top.get("event_name", "Event")),
            probability=float(top.get("probability_percent", 0)),
            forecast_date=str(fd),
            summary=(state.get("analyst_notes") or "")[:4000],
            image_url=state.get("image_url"),
            video_url=state.get("video_url"),
            extra={
                "risk": state.get("risk_score"),
                "reflection": state.get("reflection"),
                "outlook_headline": state.get("outlook_headline"),
                "top_rationale": top.get("rationale"),
            },
        )
    except Exception as e:
        logger.exception("persist: %s", e)
        return {"errors": [f"persist: {e}"]}
    return {}
