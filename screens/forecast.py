"""Probabilistic forecast: the model's full predictive distribution."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import charts as C
from app_state import AppState, day
from inference import predict_distribution, tail_probability
from ui import components as ui
from ui.components import Kpi


def render(app: AppState) -> None:
    ui.page_header("תחזית הסתברותית", "טווח התשואות שהמודל נותן ל-MSTR ל-1, 5 ו-20 ימי מסחר.")
    ui.callout(
        "המודל נותן **טווח, לא נקודה**. בבדיקות על נתונים שלא ראה, דיוק הכיוון היה בערך 50% "
        "ולא מובהק. מה שאמין הוא רוחב הטווח, הסיכוי לירידה חדה והכיול."
    )

    last_price = app.last_price
    pm = app.model_or_stop()
    dist = predict_distribution(pm, app.data)
    if str(pm.data_date_max) < str(app.as_of_date):
        ui.callout(
            f"המודל אומן על נתונים עד {day(pm.data_date_max)}, והנתונים כבר מגיעים ל-"
            f"{day(app.as_of)}. אימון מחדש במסך **הגדרות** יעדכן את התחזית.",
            "warn",
        )

    from scipy.stats import t as _tdist

    frames = []
    for _, _r in dist.iterrows():
        _lo, _hi = _r.mu_raw - 4 * _r.sigma_raw, _r.mu_raw + 4 * _r.sigma_raw
        _xs = np.linspace(_lo, _hi, 220)
        _ys = _tdist.pdf((_xs - _r.mu_raw) / _r.sigma_raw, df=_r.nu) / _r.sigma_raw
        frames.append(
            pd.DataFrame({"ret": np.expm1(_xs), "density": _ys, "h": _days(int(_r.horizon))})
        )
    dens = pd.concat(frames, ignore_index=True)

    with ui.card("shape", "איך נראה הטווח"):
        names = [_days(int(h)) for h in dist.horizon]
        ui.chart(
            C.lines(
                dens,
                x="ret",
                y="density",
                series="h",
                colors=dict(zip(names, [C.MAGENTA, C.AMBER, C.CYAN])),
                height=260,
                x_title="תשואה",
                y_title="צפיפות",
                percent_x=True,
            ),
            note="ככל שהאופק ארוך יותר, העקומה רחבה ונמוכה יותר: יש פחות ודאות.",
        )
        live = f" המחיר החי כרגע הוא ${app.live.price:,.2f}." if app.live.price else ""
        ui.note(
            f"החישוב יוצא מסגירת {day(app.as_of)}, ${last_price:,.2f}.{live} "
            f"המודל אומן ב-{day(pm.trained_at)} על {pm.train_rows:,} שורות."
        )

    for _, row in dist.iterrows():
        h = int(row.horizon)
        with ui.card(f"h{h}", _days(h)):
            ui.kpis(
                Kpi("תשואה צפויה", f"{row.expected_move_pct:+.2f}%"),
                Kpi(
                    "טווח 90%",
                    f"{row.ret_q05_pct:+.1f}% עד {row.ret_q95_pct:+.1f}%",
                ),
                Kpi("עובי הזנבות (ν)", f"{row.nu:.1f}"),
            )
            ui.meter(
                "סיכוי לעלייה",
                float(row.p_up),
                f"{row.p_up:.0%}",
                zones=((0.0, 0.45, "bad"), (0.45, 0.55, "flat"), (0.55, 1.0, "good")),
                marks=((0.5, "50% הוא הטלת מטבע"),),
            )
            pts = [
                ("5%", row.ret_q05_pct),
                ("25%", row.ret_q25_pct),
                ("חציון", row.expected_move_pct),
                ("75%", row.ret_q75_pct),
                ("95%", row.ret_q95_pct),
            ]
            ui.table(
                [(n, f"{x:+.2f}%", f"${last_price * (1 + x / 100):,.2f}") for n, x in pts],
                ["אחוזון", "תשואה", "מחיר"],
            )
            thr = st.select_slider(
                "ירידה של לפחות (%)",
                options=[-30, -25, -20, -15, -10, -7, -5, -3],
                value=-10,
                key=f"thr{h}",
            )
            p = tail_probability(row, float(thr))
            ui.prob(f"סיכוי לתשואה של {thr}% או פחות", p)


def _days(h: int) -> str:
    return "יום מסחר אחד" if h == 1 else f"{h} ימי מסחר"
