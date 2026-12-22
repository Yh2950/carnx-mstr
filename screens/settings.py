"""Settings: market data, model training and integrity checks."""

from __future__ import annotations

import os
from datetime import datetime

import streamlit as st

from app_state import (
    AppState,
    get_panel,
    load_data,
    load_model_cached,
    model_exists,
    model_mtime,
    refresh_market_data,
)
from data_layer import panel_freshness
from inference import InferenceConfig, fit_production_model, save_production_model
from ui import components as ui

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def render(app: AppState) -> None:
    ui.page_header("הגדרות", "נתוני השוק, אימון המודל ובדיקות תקינות.")

    with ui.card("data", "נתוני שוק", "המקור הוא Yahoo. אם הוא חסום, האפליקציה עוברת לבד ל-Stooq."):
        if st.button("רענן נתוני שוק"):
            try:
                with st.spinner("מושך נתונים…"):
                    refresh_market_data()
                fresh = panel_freshness(get_panel())
                lag = fresh["sessions_behind"]
                state = "הנתונים עדכניים" if fresh["is_current"] else f"חסרים {lag} ימי מסחר"
                st.session_state["cx_refresh_note"] = (
                    f"הרענון הסתיים. הסגירה האחרונה: {fresh['panel_last_date']}. {state}."
                )
                st.rerun()
            except Exception as e:  # noqa: BLE001
                ui.callout(
                    "לא הצלחתי למשוך נתונים, גם לא מ-Stooq. האפליקציה ממשיכה עם הנתונים "
                    f"השמורים. `{type(e).__name__}: {e}`",
                    "bad",
                )

        if done := st.session_state.pop("cx_refresh_note", None):
            ui.callout(done, "good")

        nav_file = st.file_uploader("קובץ NAV Premium (CSV)", type="csv")
        if nav_file is not None:
            from nav_premium import load_nav_csv

            tmp = "./data_cache/_nav_upload.csv"
            with open(tmp, "wb") as f:
                f.write(nav_file.getvalue())
            st.session_state.nav_df = load_nav_csv(tmp)
            ui.callout(
                f"נטענו {len(st.session_state.nav_df)} שורות. הפרמיה מופיעה במסך **סקירה**.", "good"
            )

    with ui.card("train", "אימון המודל", "האימון רץ על כל ההיסטוריה ולוקח בערך 1 עד 4 דקות."):
        if model_exists():
            ui.note(f"המודל הנוכחי אומן ב-{datetime.fromtimestamp(model_mtime()):%d.%m.%Y %H:%M}.")
        c = st.columns(2)
        ens = c[0].slider("מספר רשתות (Ensemble)", 1, 7, 3)
        ep = c[1].slider("סבבי אימון (Epochs)", 15, 90, 40)
        experts_on = st.checkbox(
            "מודולים נוספים", value=True, help="Fourier, Recurrent ו-Extreme דרך שכבת ה-Gate"
        )
        if st.button("אמן מודל עכשיו", type="primary"):
            icfg = InferenceConfig(
                ensemble=ens,
                seeds=tuple(range(ens)),
                epochs=ep,
                use_experts=experts_on,
                num_threads=4,
            )
            bar = st.progress(0.0, text="מתחיל…")

            def _p(i, n):
                bar.progress(min(i / n, 1.0), text=f"מאמן רשת {i} מתוך {n}")

            train_data = load_data()
            try:
                pm = fit_production_model(train_data, icfg, progress=_p)
                path = save_production_model(pm, n_tab_features=train_data.X.shape[1])
            except Exception as exc:  # surface the real error instead of a raw traceback card
                ui.callout(f"האימון נכשל: `{type(exc).__name__}: {exc}`", "bad")
                st.stop()
            load_model_cached.clear()
            bar.progress(1.0, text="הסתיים")
            st.success(f"המודל נשמר: {path}, עם נתונים עד {pm.data_date_max}")
            st.rerun()

    with ui.card("checks", "בדיקות תקינות"):
        if st.button("הרץ test_integrity"):
            import subprocess
            import sys as _sys

            with st.spinner("מריץ בדיקות…"):
                out = subprocess.run(
                    [_sys.executable, "test_integrity.py"],  # same interpreter as the app
                    capture_output=True,
                    text=True,
                    cwd=_ROOT,
                )
            ok = out.returncode == 0
            # download warnings go to stderr; they matter only when a check failed
            body = (out.stdout or "") + ("" if ok else "\n" + (out.stderr or ""))
            ui.callout("כל הבדיקות עברו." if ok else "חלק מהבדיקות נכשלו.", "good" if ok else "bad")
            st.code(body[-4000:])
