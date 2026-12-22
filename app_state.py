"""Cached data and model access, shared by every screen.

Moved out of ``mstr_app.py`` unchanged, so a screen module can use it without
importing the entry point.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd
import streamlit as st

import envcheck  # noqa: F401  (must precede heavy imports)
from data_layer import DataConfig, build_panel, live_quote
from dataset import assemble
from forecast_net import DEFAULT_SEQ_FEATURES
from inference import ModelStale, default_model_path, load_production_model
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
    )


def refresh_market_data():
    build_panel(DataConfig(), force_refresh=True)
    get_panel.clear()
    load_data.clear()
    load_model_cached.clear()


@st.cache_data(ttl=120, show_spinner=False)
def get_live_quote():
    return live_quote("MSTR")


@st.cache_data(ttl=15, show_spinner=False)
def get_live_quotes(_bucket: int):
    """MSTR + BTC live quotes. `_bucket` = int(time()//12) forces a refresh every
    ~12 s so the live-sync fragment always shows a fresh tick."""
    from data_layer import live_quotes

    return live_quotes(("MSTR", "BTC-USD"))


@st.cache_resource(show_spinner=False)
def load_model_cached(_data, model_mtime: float):
    """Loads the on-disk production model. model_mtime keys the cache so a
    freshly-trained model is picked up."""
    return load_production_model(_data, default_model_path())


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
    live: Any  # LiveQuote for MSTR
    fresh: dict

    @property
    def as_of_date(self) -> date:
        return self.as_of.date()

    def model_or_stop(self):
        """Returns the loaded model, or renders a clear message + st.stop()."""
        if not model_exists():
            ui.callout("אין מודל מאומן. אפשר לאמן אחד במסך **הגדרות**.", "bad")
            st.stop()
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
