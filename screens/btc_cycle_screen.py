"""Bitcoin's four-year cycle, and what it implies for MSTR."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import charts as C
from app_state import AppState, day
from ui import components as ui
from ui.bidi import rtl
from ui.components import Kpi
from ui.translate import he


def render(app: AppState) -> None:
    from btc_cycle import (
        HALVINGS,
        fit_cycle_template,
        load_btc_history,
        macro_state,
        mstr_path_from_btc,
        project_btc,
        simulate_btc_paths,
    )

    panel = app.panel
    ui.page_header(
        "מחזור הביטקוין ו-MSTR",
        "תרחיש ארוך טווח: מחזור ה-halving בן ארבע השנים, ומה הוא אומר על MSTR.",
    )
    ui.callout(
        "זה **תרחיש מבני** ולא תחזית של הרשת. יש רק 2 עד 3 מחזורים קודמים והנוכחי חלש מהם, "
        "אז **רוחב הטווח חשוב יותר מהחציון**."
    )

    @st.cache_resource(show_spinner="טוען היסטוריית ביטקוין…")
    def _btc_hist(bust: int = 0):
        try:
            s = load_btc_history()
        except Exception:  # noqa: BLE001
            s = pd.Series(dtype=float)
        if s is None or len(s) < 400:  # yfinance throttled -> fall back to the cached panel
            s = panel["btc_close"].dropna()
            s = s[s > 0]
        return s, fit_cycle_template(s)

    btc_hist, tmpl = _btc_hist()
    if len(btc_hist) < 400:
        ui.callout(
            "היסטוריית הביטקוין לא זמינה כרגע. אפשר לנסות שוב מאוחר יותר, או לרענן את נתוני "
            "השוק במסך **הגדרות**.",
            "bad",
        )
        st.stop()
    ms = macro_state(panel)

    h_now = max(h for h in HALVINGS if h <= btc_hist.index[-1])
    age_now = (btc_hist.index[-1] - h_now).days
    mood = (
        "בורחים מסיכון"
        if ms.risk_score < -0.2
        else "לוקחים סיכון"
        if ms.risk_score > 0.2
        else "ניטרלי"
    )
    with ui.card("now", "איפה אנחנו במחזור"):
        ui.kpis(
            Kpi("ביטקוין", f"${btc_hist.iloc[-1]:,.0f}"),
            Kpi(
                "ימים מאז ה-halving",
                f"{age_now:,}",
                f"הבא בסביבות {HALVINGS[-1].year + 4}",
            ),
            Kpi("מדד מאקרו", f"{ms.risk_score:+.2f}", mood),
        )
        ui.meter(
            "שלב במחזור",
            min(age_now / 1400.0, 1.0),
            f"{age_now / 1400:.0%}",
            zones=((0.0, 0.4, "good"), (0.4, 0.75, "warn"), (0.75, 1.0, "bad")),
            ends=("halving", "1,400 ימים"),
        )

    with ui.card("terminal", "ביטקוין, סקאלה לוגריתמית"):
        from tv_chart import price_chart_html as _tv

        _bc = ["btc_open", "btc_high", "btc_low", "btc_close", "btc_volume"]
        _bohlc = panel[_bc].dropna().tail(2600).reset_index()
        _bohlc.columns = ["date", "open", "high", "low", "close", "volume"]
        _hmarks = [
            {
                "time": h.strftime("%Y-%m-%d"),
                "position": "belowBar",
                "color": C.AMBER,
                "shape": "arrowUp",
                "text": "halving",
            }
            for h in HALVINGS
            if _bohlc["date"].min() <= pd.Timestamp(h) <= _bohlc["date"].max()
        ]
        st.iframe(
            _tv(
                _bohlc,
                title="BTC",
                scale="log",
                overlays=["SMA50", "SMA200"],
                panes=["rsi"],
                events=_hmarks,
            ),
            height=540,
        )

    # --- the projection -------------------------------------------------------
    with ui.card("projection", "תחזית לתאריך יעד"):
        cc = st.columns(2)
        tgt = (
            cc[0]
            .date_input("תאריך יעד", value=pd.Timestamp("2027-04-30"), format="DD/MM/YYYY")
            .isoformat()
        )
        w_cur = cc[1].slider(
            "משקל המחזור הנוכחי",
            0.0,
            1.0,
            0.6,
            0.05,
            help="0 נשען רק על המחזורים הקודמים, 1 רק על הנוכחי",
        )
        use_macro = st.checkbox("לשקלל את מצב המאקרו", value=True)

        try:
            proj = project_btc(
                btc_hist, tgt, tmpl, current_cycle_weight=w_cur, macro=ms if use_macro else None
            )
        except ValueError as e:
            ui.callout(f"אי אפשר לחשב לתאריך הזה: `{e}`", "bad")
            st.stop()
        mproj = mstr_path_from_btc(
            panel["mstr_close"].dropna(), panel["btc_close"].dropna(), proj, beta_window=252
        )

        ui.kpis(
            Kpi(
                "ביטקוין, חציון",
                f"${proj.median_price:,.0f}",
                f"{np.expm1(proj.median_logret) * 100:+.0f}% מהיום",
                hint=f"טווח 80%: ${proj.low_price:,.0f} – ${proj.high_price:,.0f}",
            ),
            Kpi(
                "MSTR, חציון",
                f"${mproj.median_price:,.0f}",
                f"{(mproj.median_price / mproj.last_mstr - 1) * 100:+.0f}% מהיום",
                hint=f"טווח 80%: ${mproj.low_price:,.0f} – ${mproj.high_price:,.0f}",
            ),
        )

        p = mproj.daily_path.copy()
        hist_m = panel["mstr_close"].dropna().tail(240).reset_index()
        hist_m.columns = ["date", "price"]
        base = alt.Chart(p).encode(x=alt.X("date:T", title=None, axis=C.date_axis()))
        band = base.mark_area(opacity=0.18, color=C.CYAN).encode(
            y=alt.Y("p_low:Q", title="MSTR ($)", scale=alt.Scale(zero=False)), y2="p_high:Q"
        )
        med = base.mark_line(color=C.CYAN, strokeDash=[5, 3], strokeWidth=2).encode(
            y="p_median:Q",
            tooltip=[
                alt.Tooltip("date:T", title="תאריך"),
                alt.Tooltip("p_high:Q", title="גבוה", format="$,.0f"),
                alt.Tooltip("p_median:Q", title="חציון", format="$,.0f"),
                alt.Tooltip("p_low:Q", title="נמוך", format="$,.0f"),
            ],
        )
        histline = (
            alt.Chart(hist_m)
            .mark_line(color=C.TEXT, strokeWidth=1.8)
            .encode(x="date:T", y=alt.Y("price:Q", scale=alt.Scale(zero=False)))
        )
        ui.chart(
            (histline + band + med).resolve_scale(y="shared").properties(height=300),
            title=f"MSTR עד {day(tgt)}",
            note="הקו הרציף הוא המחיר בפועל, המקווקו הוא החציון, והאזור הכחול הוא טווח 80%.",
        )
        with st.expander("על מה התחזית נשענת"):
            ui.bullets(
                [
                    he(proj.template_used),
                    f"הרגישות (beta) של MSTR לביטקוין היא {mproj.beta:.2f}.",
                    *([he(n) for n in ms.notes] if use_macro else []),
                ]
            )

    # --- the aligned historical cycles ---------------------------------------
    with ui.card("cycles", "המחזורים הקודמים"):
        rows = []
        for k, path in tmpl.per_cycle.items():
            for age, lr in zip(tmpl.ages, path):
                if np.isfinite(lr):
                    rows.append({"cycle": str(k)[:4], "day": age, "mult": float(np.exp(lr))})
        cyc_df = pd.DataFrame(rows)
        names = sorted(cyc_df["cycle"].unique())
        palette = [C.AMBER, C.VIOLET, C.CYAN, C.MAGENTA]
        chart = C.lines(
            cyc_df,
            x="day",
            y="mult",
            series="cycle",
            colors=dict(zip(names, palette)),
            height=280,
            x_title="ימים מה-halving",
            y_title="מכפיל",
            log_y=True,
        )
        rule = (
            alt.Chart(pd.DataFrame({"day": [age_now], "t": [rtl("היום")]}))
            .mark_rule(color=C.TEXT, strokeDash=[4, 4])
            .encode(x="day:Q")
        )
        ui.chart(
            chart + rule,
            note="הקו המקווקו מסמן את היום במחזור הנוכחי. התנופה נחלשת ממחזור למחזור.",
        )

    # --- "if BTC reaches X" ---------------------------------------------------
    with ui.card(
        "whatif",
        "מה אם הביטקוין יגיע ל…",
        "המחיר של ביטקוין והפרמיה הם הנחות שלך. רק ההסתברות מגיעה מהמודל.",
    ):
        sc = st.columns(2)
        btc_now = float(btc_hist.iloc[-1])
        btc_target = sc[0].slider(
            "יעד ביטקוין ($)",
            int(btc_now * 0.4),
            400_000,
            int(round(btc_now * 1.5 / 1000) * 1000),
            5_000,
        )
        mnav_prem = sc[1].slider(
            "פרמיית mNAV (מכפיל)",
            0.7,
            2.5,
            1.3,
            0.05,
            help="1.0 הוא בדיוק שווי הנכסים. 1.5 עד 2.0 הוא הטווח ההיסטורי בשוק עולה.",
        )
        _bpaths = simulate_btc_paths(
            btc_hist,
            proj.horizon_days,
            tmpl,
            n_paths=20000,
            current_cycle_weight=w_cur,
            macro=ms if use_macro else None,
        )
        p_btc_reach = float((_bpaths.max(axis=1) >= btc_target).mean())
        implied_mstr = mproj.last_mstr * (btc_target / btc_now) ** mproj.beta * (mnav_prem / 1.0)
        ui.kpis(
            Kpi(
                "אז MSTR יהיה בערך",
                f"${implied_mstr:,.0f}",
                f"פי {implied_mstr / mproj.last_mstr:.1f} מהיום",
            ),
            Kpi(
                "ביטקוין ביעד",
                f"${btc_target:,.0f}",
                f"פי {btc_target / btc_now:.1f} מהיום",
            ),
        )
        ui.prob(f"סיכוי שביטקוין יגע ביעד עד {day(tgt)}", p_btc_reach, f"{p_btc_reach:.0%}")

    ui.callout(
        "חשוב לזכור: מדובר ב-2 עד 3 מחזורים בלבד, המחזור הנוכחי רץ בכ-30% מהעוצמה ההיסטורית, "
        "וכניסת ה-ETFs עשויה להחליש את התבנית. **החציון אינו יעד.**",
        "warn",
    )
