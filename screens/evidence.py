"""Out-of-sample evidence: calibration, direction, and skill against a baseline."""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
import streamlit as st

import charts as C
from app_state import AppState, day
from ui import components as ui
from ui.components import Kpi


def render(app: AppState) -> None:
    ui.page_header("ראיות ובדיקות", "איך המודל הצליח על נתונים שהוא לא ראה באימון.")
    runs = sorted(glob.glob("runs/*/oos_predictions.parquet"), key=os.path.getmtime, reverse=True)
    if not runs:
        ui.callout("אין עדיין ריצות בדיקה. מריצים אותן כך:", "warn")
        st.code(".venv/bin/python run_evaluation.py", language="bash")
        st.stop()

    with ui.card("run"):
        choice = st.selectbox("ריצה", runs, format_func=lambda p: p.split("/")[1])
        oos = pd.read_parquet(choice)
        from evaluation import evaluate

        res = evaluate(oos)
        ui.note(
            f"{res['n_oos_rows']:,} תחזיות, מ-{day(res['date_range'][0])} "
            f"עד {day(res['date_range'][1])}."
        )

    for h, block in res["horizons"].items():
        s = block["statistical"]
        with ui.card(f"h{h}", "יום מסחר אחד" if int(h) == 1 else f"{h} ימי מסחר"):
            sig = s["dir_binom_p"] < 0.05
            ui.meter(
                "דיוק הכיוון",
                float(s["dir_acc_mean"]),
                f"{s['dir_acc_mean']:.1%}",
                lo=0.4,
                hi=0.6,
                zones=((0.4, 0.5, "bad"), (0.5, 0.6, "good")),
                marks=((0.5, "50% הוא הטלת מטבע"),),
                ends=("40%", "60%"),
            )
            ui.note(
                f"p = {s['dir_binom_p']:.2f}. "
                + ("התוצאה מובהקת סטטיסטית." if sig else "**התוצאה לא מובהקת סטטיסטית.**")
            )
            ui.kpis(
                Kpi("כיסוי טווח 90%", f"{s['coverage_90']:.1%}", hint="היעד הוא 90%"),
                Kpi(
                    "שיפור מול הילוך מקרי",
                    f"{s['rmse_skill']:+.1%}",
                    hint="לפי RMSE",
                ),
                Kpi("כיול, PIT KS", f"{s['pit_ks']:.3f}", hint="קרוב ל-0 הוא טוב"),
                Kpi("Student-t NLL", f"{s['nll']:.3f}"),
            )
            if "economic" in block:
                e = block["economic"]["strategy"]
                ui.note(
                    f"אסטרטגיה כולל עלויות: Sharpe {e.get('sharpe', float('nan')):.2f}, "
                    f"ירידה מרבית {e.get('max_drawdown', float('nan')):.1%}, "
                    f"תנודתיות {e.get('ann_vol', float('nan')):.0%}."
                )

    with ui.card("pit", "כיול, אופק של יום אחד"):
        d1 = oos[oos.horizon == oos.horizon.min()].dropna(
            subset=["y_raw", "mu_raw", "sigma_raw", "nu"]
        )
        from scipy.stats import t as _t

        pit = _t.cdf(
            (d1.y_raw.to_numpy() - d1.mu_raw.to_numpy()) / d1.sigma_raw.to_numpy(),
            df=d1.nu.to_numpy(),
        )
        pit = pit[np.isfinite(pit)]
        counts = np.histogram(pit, bins=10, range=(0, 1))[0]
        ui.chart(
            C.reliability_bars(counts, title="", height=260),
            note="במודל מכויל לגמרי כל העמודות בגובה הקו הכתום (10%).",
        )
