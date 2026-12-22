"""
CARN-X  --  MSTR Analysis Console
================================
Entry point: loads the data once, draws the frame, and hands over to one screen.

    streamlit run mstr_app.py

Each screen is a module in ``screens/`` with a single ``render(state)``.
The interface (tokens, stylesheet, components, menu) is in ``ui/``.
"""

# ruff: noqa: I001  -- import order is load-bearing: `import envcheck` (the
#                    interpreter guard) must run before torch / pandas are imported.
from __future__ import annotations

import envcheck  # noqa: F401  (must precede heavy imports)
import ltr_boot  # noqa: F401  (patches static/index.html -> LTR sliders on RTL browsers)
import brand_boot  # favicon / iOS home-screen icon
import scroll_boot  # drawer, scroll position, tooltip dismissal

import os

import numpy as np
import streamlit as st

_ICON = os.path.join(os.path.dirname(__file__), "assets", "icon_180.png")
st.set_page_config(
    page_title="CARN-X",
    layout="wide",
    page_icon=_ICON if os.path.isfile(_ICON) else "📈",
    initial_sidebar_state="auto",  # open on a wide screen, a drawer on a phone
)

from theme import inject_theme

inject_theme()
brand_boot.render()
scroll_boot.render()

from ui import shell

# the frame first: background, menu and logo do not have to wait for the data
section = shell.menu()

from app_state import (
    AppState,
    day,
    get_panel,
    load_data,
    model_mtime,
    quote_feed,
    warm_up,
)
from data_layer import panel_freshness, primary_close
from screens import ROUTES

quote_feed().start()  # on its way while the daily data loads
_data = load_data()
_panel = get_panel()
_close = primary_close(_panel)

state = AppState(
    data=_data,
    panel=_panel,
    close=_close,
    rets=np.log(_close).diff(),
    as_of=_data.index.max(),
    last_price=float(_close.iloc[-1]),
    prev_close=float(_close.iloc[-2]),
    fresh=panel_freshness(_panel),
)

shell.data_status(state, rows=len(_data.index), model_time=model_mtime())
shell.price_strip(quote_feed().get, day(state.as_of))

ROUTES[section](state)
shell.finale()
warm_up()
