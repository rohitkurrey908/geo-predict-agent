"""
Chroma vector memory + SQLite persistence for predictions/chat.
दोनों layers — semantic recall (Chroma) + structured rows (SQLite).
"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

import config

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class GeoMemory:
    """Chroma collection + SQLite tables."""

    def __init__(self) -> None:
        self._client = None
        self._coll = None
        try:
            self._client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
            self._ef = embedding_functions.DefaultEmbeddingFunction()
            self._coll = self._client.get_or_create_collection(
                name="geopredict_docs",
                embedding_function=self._ef,
            )
        except Exception as e:
            logger.warning("Chroma vector store unavailable — SQLite-only mode: %s", e)
        self._ensure_sqlite()

    def _ensure_sqlite(self) -> None:
        config.SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(config.SQLITE_PATH) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    event_name TEXT,
                    probability REAL,
                    forecast_date TEXT,
                    summary TEXT,
                    image_url TEXT,
                    video_url TEXT,
                    raw_json TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_prediction_record(
        self,
        event_name: str,
        probability: float,
        forecast_date: str,
        summary: str,
        image_url: str | None,
        video_url: str | None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        pid = str(uuid.uuid4())
        raw = json.dumps(extra or {}, ensure_ascii=False)
        doc_text = f"{event_name}\n{summary}\n{forecast_date}"
        if self._coll is not None:
            try:
                self._coll.add(
                    ids=[pid],
                    documents=[doc_text],
                    metadatas=[
                        {
                            "event_name": event_name[:512],
                            "probability": float(probability),
                            "forecast_date": forecast_date[:128],
                        }
                    ],
                )
            except Exception as e:
                logger.warning("Chroma add skipped: %s", e)
        with sqlite3.connect(config.SQLITE_PATH) as conn:
            conn.execute(
                """
                INSERT INTO predictions
                (id, created_at, event_name, probability, forecast_date, summary, image_url, video_url, raw_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    _utc_now(),
                    event_name,
                    float(probability),
                    forecast_date,
                    summary,
                    image_url or "",
                    video_url or "",
                    raw,
                ),
            )
            conn.commit()
        return pid

    def recent_predictions(self, limit: int = 50) -> list[dict[str, Any]]:
        with sqlite3.connect(config.SQLITE_PATH) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                """
                SELECT id, created_at, event_name, probability, forecast_date, summary, image_url, video_url
                FROM predictions
                ORDER BY datetime(created_at) DESC
                LIMIT ?
                """,
                (limit,),
            )
            return [dict(r) for r in cur.fetchall()]

    def prior_forecasts_text(self, limit: int = 15) -> str:
        """Compact text block of past runs for LLM — future forecasts grounded in history."""
        rows = self.recent_predictions(limit)
        if not rows:
            return (
                "(No prior forecasts in memory yet — base reasoning only on current news "
                "and general historical patterns.)"
            )
        lines: list[str] = []
        for r in rows:
            ev = (r.get("event_name") or "").replace("\n", " ")[:200]
            sm = (r.get("summary") or "").replace("\n", " ")[:180]
            lines.append(
                f"- Recorded {r.get('created_at', '')[:19]}: “{ev}” "
                f"(modelled ~{float(r.get('probability') or 0):.0f}% by {r.get('forecast_date', '')})"
                f" — context: {sm}"
            )
        return "\n".join(lines)

    def add_chat(self, role: str, content: str) -> None:
        mid = str(uuid.uuid4())
        with sqlite3.connect(config.SQLITE_PATH) as conn:
            conn.execute(
                "INSERT INTO chat_messages (id, created_at, role, content) VALUES (?, ?, ?, ?)",
                (mid, _utc_now(), role, content),
            )
            conn.commit()

    def search_context(self, query: str, k: int = 4) -> str:
        if self._coll is None:
            return ""
        try:
            res = self._coll.query(query_texts=[query], n_results=k)
            docs = (res.get("documents") or [[]])[0]
            return "\n".join(docs) if docs else ""
        except Exception:
            return ""


_memory_singleton: GeoMemory | None = None


def get_memory() -> GeoMemory:
    global _memory_singleton
    if _memory_singleton is None:
        _memory_singleton = GeoMemory()
    return _memory_singleton
