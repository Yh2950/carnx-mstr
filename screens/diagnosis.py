"""Statistical diagnosis of the current regime."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import charts as C
from app_state import AppState
from ui import components as ui
from ui.components import Kpi
from ui.translate import he


def render(app: AppState) -> None:
    from diagnosis_layer import DiagnosisLayer

    close = app.close
    ui.page_header("אבחון סטטיסטי", "איך השוק מתנהג עכשיו: תנודתיות, זנבות, מחזורים וימי קיצון.")
    with ui.card("window"):
        lookback = st.slider("כמה ימי מסחר לבדוק", 60, 500, 250)
    diag = DiagnosisLayer().diagnose(close.tail(lookback).values)

    vol = float(diag.volatility.historical_vol)
    mdd = float(diag.extremes.max_drawdown)
    with ui.card("risk", "רמת הסיכון"):
        ui.meter(
            "תנודתיות שנתית",
            vol,
            f"{vol:.0%}",
            hi=1.5,
            zones=((0.0, 0.4, "good"), (0.4, 0.8, "warn"), (0.8, 1.5, "bad")),
            ends=("0%", "150%"),
        )
        ui.meter(
            "הירידה המרבית מהשיא",
            abs(mdd),
            f"{mdd:.1%}",
            zones=((0.0, 0.3, "good"), (0.3, 0.6, "warn"), (0.6, 1.0, "bad")),
            ends=("0%", "100%"),
        )
        nout = int(diag.extremes.n_outliers_iqr)
        ui.split(
            "ימי קיצון (לפי IQR)",
            [("ימים רגילים", max(lookback - nout, 0), "accent"), ("ימי קיצון", nout, "down")],
            fmt="{:.0f}",
        )

    with ui.card("shape", "צורת ההתפלגות"):
        ui.kpis(
            Kpi("ההתאמה הטובה ביותר", he(diag.distribution.best_fit_name)),
            Kpi("נורמלית? (מבחן JB)", "כן" if diag.distribution.is_normal_jb else "לא"),
            Kpi("הטיה (skewness)", f"{diag.basic.skewness:+.2f}"),
            Kpi("זנבות (kurtosis)", f"{diag.basic.kurtosis:+.2f}"),
            Kpi(
                "מחזור בולט",
                f"{diag.cyclicity.dominant_period:.0f} ימים"
                if diag.cyclicity.dominant_period
                else "—",
            ),
        )

    if diag.volatility.garch_volatility is not None:
        with ui.card("garch", "תנודתיות לאורך זמן, GARCH(1,1)"):
            _gv = np.asarray(diag.volatility.garch_volatility, float).ravel()
            _n = min(len(_gv), len(close))
            ui.chart(
                C.area_gradient(
                    pd.Series(_gv[-_n:], index=close.index[-_n:]),
                    height=240,
                    color=C.CYAN,
                    y_title="σ",
                )
            )

    with ui.card("advice", "המלצות המנוע"):
        ui.bullets(str(r).replace(" – ", ". ") for r in diag.recommendations)
