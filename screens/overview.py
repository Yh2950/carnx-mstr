"""Overview: price, volatility, drawdown, and MSTR next to Bitcoin."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import charts as C
from app_state import AppState, day
from ui import components as ui
from ui.components import Kpi
from ui.translate import he


def render(app: AppState) -> None:
    close, rets, panel = app.close, app.rets, app.panel
    win = rets.dropna()
    ann_vol = win.tail(20).std() * np.sqrt(252)
    dd = float(close.iloc[-1] / close.cummax().iloc[-1] - 1)
    r20 = np.expm1(rets.tail(20).sum())
    r60 = np.expm1(rets.tail(60).sum())

    ui.hero(
        "סקירה",
        f"MSTR מול ביטקוין, לפי סגירת {day(app.as_of)}.",
        Kpi(
            "מחיר MSTR",
            f"${app.last_price:,.2f}",
            f"{(app.last_price / app.prev_close - 1) * 100:+.2f}% מהסגירה הקודמת",
        ),
        close.resample("ME").last().tail(12).tolist(),
        "השנה האחרונה של MSTR בתווים: כל תו הוא סגירה חודשית, כחול בעלייה וורוד בירידה.",
        day(app.as_of),
    )

    with ui.card("summary"):
        ui.kpis(
            Kpi("20 ימים", f"{r20:+.1%}"),
            Kpi("60 ימים", f"{r60:+.1%}"),
            Kpi("תנודתיות שנתית", f"{ann_vol:.0%}"),
            Kpi("מרחק מהשיא", f"{dd:.1%}"),
        )

    with ui.card("terminal", "גרף המחיר"):
        from tv_chart import price_chart_html

        _oc = ["mstr_open", "mstr_high", "mstr_low", "mstr_close", "mstr_volume"]
        ohlc = panel[_oc].reindex(close.index).dropna().reset_index()
        ohlc.columns = ["date", "open", "high", "low", "close", "volume"]
        st.iframe(
            price_chart_html(
                ohlc,
                title="MSTR",
                overlays=["SMA50", "SMA200"],
                panes=["rsi"],
                events=[
                    {
                        "time": "2024-08-07",
                        "position": "aboveBar",
                        "color": C.AMBER,
                        "shape": "arrowDown",
                        "text": "10:1 split",
                    }
                ],
                price_lines=[
                    {"price": float(close.tail(252).max()), "title": "שיא שנתי", "color": C.MUTED},
                    {"price": float(close.tail(252).min()), "title": "שפל שנתי", "color": C.MUTED},
                ],
            ),
            height=560,
        )

    with ui.card("versus", "MSTR מול ביטקוין, שנה אחרונה"):
        btc = panel["btc_close"].reindex(close.index).ffill()
        _w = 252 if len(close) > 252 else len(close)
        _mstr_w, _btc_w = close.tail(_w), btc.tail(_w)
        norm = pd.DataFrame(
            {
                "date": pd.to_datetime(_mstr_w.index),
                "MSTR": (_mstr_w / _mstr_w.iloc[0]).to_numpy(),
                "Bitcoin": (_btc_w / _btc_w.iloc[0]).to_numpy(),
            }
        ).melt("date", var_name="asset", value_name="mult")
        ui.chart(
            C.lines(
                norm,
                x="date",
                y="mult",
                series="asset",
                colors={"MSTR": C.CYAN, "Bitcoin": C.AMBER},
                height=260,
                y_title="מכפיל",
            ),
            note="שני הנכסים מתחילים מ-1. ערך של 0.5 פירושו שהמחיר ירד לחצי.",
        )

    left, right = st.columns(2)
    with left, ui.card("returns", "תשואות יומיות, שנה אחרונה"):
        ui.chart(
            C.diverging_bars(
                pd.Series(np.expm1(rets.tail(252).values), index=close.index[-252:]), height=220
            )
        )
    with right, ui.card("drawdown", "ירידה מהשיא, שנתיים"):
        ui.chart(
            C.area_gradient(
                (close / close.cummax() - 1).tail(504),
                height=220,
                color=C.RED,
                signed=True,
                percent=True,
                y_title="",
            )
        )

    with ui.card("position", "איפה המחיר עומד"):
        ui.meter(
            "המחיר ביחס לשיא כל הזמנים",
            1.0 + dd,
            f"{(1.0 + dd):.0%} מהשיא",
            zones=((0.0, 0.4, "bad"), (0.4, 0.75, "warn"), (0.75, 1.0, "good")),
            ends=("0", "השיא"),
        )
        last60 = np.sign(rets.tail(60).dropna())
        up, down = int((last60 > 0).sum()), int((last60 < 0).sum())
        ui.split(
            "60 ימי המסחר האחרונים",
            [("ימי עלייה", up, "up"), ("ימי ירידה", down, "down")],
            fmt="{:.0f}",
        )

    nav_df = st.session_state.get("nav_df")
    if nav_df is not None:
        from nav_premium import NAVPremiumCalculator

        calc = NAVPremiumCalculator()
        snap = calc.latest_snapshot(calc.compute(nav_df))
        with ui.card("nav", "פרמיה ל-NAV"):
            ui.kpis(
                Kpi("פרמיה", f"{snap.premium:+.1%}"),
                Kpi("מכפיל mNAV", f"{snap.mnav_ratio:.2f}"),
                Kpi("z-score", f"{snap.premium_zscore:+.2f}"),
                Kpi("מצב", he(snap.regime_label)),
            )
