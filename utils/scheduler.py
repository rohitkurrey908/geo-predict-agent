"""
Background scheduler — continuous mode हर N घंटे में pipeline चलाता है।
Uses `schedule` library; runs in a daemon thread from main.py.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import schedule

import config

logger = logging.getLogger(__name__)


class ContinuousScheduler:
    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._job: schedule.Job | None = None

    def start(self, callback: Callable[[], Any], hours: int | None = None) -> None:
        """Start repeating job every `hours` (default from config)."""
        self.stop()
        h = hours if hours is not None else config.CONTINUOUS_INTERVAL_HOURS
        self._stop.clear()
        schedule.clear()
        self._job = schedule.every(h).hours.do(self._wrap, callback)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("Continuous scheduler started: every %s hours", h)

    def _wrap(self, callback: Callable[[], Any]) -> None:
        try:
            callback()
        except Exception:
            logger.exception("Scheduled job failed")

    def _loop(self) -> None:
        while not self._stop.is_set():
            schedule.run_pending()
            time.sleep(1.0)

    def stop(self) -> None:
        self._stop.set()
        schedule.clear()
        self._job = None
