"""Cached data and model access, shared by every screen.

Moved out of ``mstr_app.py`` unchanged, so a screen module can use it without
importing the entry point.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from importlib import import_module
from typing import Any

import pandas as pd
import streamlit as st

import data_layer
import envcheck  # noqa: F401  (must precede heavy imports)
from assembly import assemble
from data_layer import DataConfig, build_panel
from model_spec import DEFAULT_SEQ_FEATURES, default_model_path
from targets import TargetConfig
from ui import components as ui


@st.cache_resource(show_spinner="טוען נתוני שוק…")
def get_panel(cache_bust: int = 0):
    return build_panel(DataConfig())


@st.cache_resource(show_spinner="מכין את הנתונים למודל…")
def load_data(cache_bust: int = 0):
    return assemble(
        seq_feature_names=DEFAULT_SEQ_FEATURES,
        target_cfg=TargetConfig(),
        require_targets=False,  # keep the latest target-less bars for prediction
        panel=get_panel(),
    )


def refresh_market_data():
    build_panel(DataConfig(), force_refresh=True)
    get_panel.clear()
    load_data.clear()
    load_model_cached.clear()


class QuoteFeed:
    """The last live quotes of MSTR and Bitcoin, shared by every reader.

    A page should not wait for Yahoo each time it is drawn. So a page takes the
    last answer, if it is recent, while a new one is on its way; the price strip,
    which refreshes on its own, waits for the new one. The strip always says how
    old its price is.
    """

    FRESH = 12.0  # seconds a quote is used as it is
    RECENT = 120.0  # seconds a page may show it while the next one is fetched

    def __init__(self, fetch: Callable[[], dict]):
        self._fetch, self._lock = fetch, threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="quotes")
        self.clear()

    def clear(self) -> None:
        with self._lock:
            self._last, self._at, self._next = None, 0.0, None

    def _run(self) -> dict:
        quotes = self._fetch()
        with self._lock:
            self._last, self._at = quotes, time.time()
        return quotes

    def start(self) -> Future | None:
        """Ask for new quotes, unless the last ones are fresh or on their way."""
        with self._lock:
            if self._next is not None and not self._next.done():
                return self._next
            if self._last is not None and time.time() - self._at < self.FRESH:
                return None
            self._next = self._pool.submit(self._run)
            return self._next

    def get(self, *, wait: bool = True) -> dict:
        coming = self.start()
        with self._lock:
            last, age = self._last, time.time() - self._at
        if last is not None and (coming is None or (not wait and age < self.RECENT)):
            return last
        return coming.result()


@st.cache_resource(show_spinner=False)
def quote_feed() -> QuoteFeed:
    return QuoteFeed(lambda: data_layer.live_quotes(("MSTR", "BTC-USD")))


@st.cache_resource(show_spinner=False)
def load_model_cached(_data, model_mtime: float):
    """Loads the on-disk production model. model_mtime keys the cache so a
    freshly-trained model is picked up."""
    from inference import load_production_model

    return load_production_model(_data, default_model_path())


@st.cache_resource(show_spinner=False)
def warm_up() -> threading.Thread:
    """Load what the other screens need (torch, mostly) once the first is out."""

    def _load() -> None:
        for name in ("inference", "scipy.stats"):
            import_module(name)

    thread = threading.Thread(target=_load, name="warm-up", daemon=True)
    thread.start()
    return thread


def model_exists() -> bool:
    return os.path.exists(default_model_path())


def model_mtime() -> float:
    return os.path.getmtime(default_model_path()) if model_exists() else 0.0


@dataclass
class AppState:
    """What every screen reads. Built once per run in ``mstr_app.py``."""

    data: Any
    panel: pd.DataFrame
    close: pd.Series
    rets: pd.Series
    as_of: pd.Timestamp
    last_price: float
    prev_close: float
    fresh: dict

    @property
    def live(self) -> data_layer.LiveQuote:
        """MSTR right now, for the two screens that mention it."""
        return quote_feed().get(wait=False)["MSTR"]

    @property
    def as_of_date(self) -> date:
        return self.as_of.date()

    def model_or_stop(self):
        """Returns the loaded model, or renders a clear message + st.stop()."""
        if not model_exists():
            ui.callout("אין מודל מאומן. אפשר לאמן אחד במסך **הגדרות**.", "bad")
            st.stop()
        from inference import ModelStale

        try:
            return load_model_cached(self.data, model_mtime())
        except ModelStale as e:
            ui.callout(
                "המודל השמור לא תואם לנתונים הנוכחיים וצריך אימון מחדש במסך **הגדרות**.", "warn"
            )
            ui.note(f"`{e}`")
            st.stop()
        except Exception as e:  # noqa: BLE001
            ui.callout(f"טעינת המודל נכשלה: `{type(e).__name__}: {e}`", "bad")
            st.stop()


def day(d) -> str:
    """A date the way it is written in Hebrew: 22.9.2026."""
    t = pd.Timestamp(d)
    return f"{t.day}.{t.month}.{t.year}"
