"""Risk and leverage: advisory sizing, never an order."""

from __future__ import annotations

import numpy as np
import streamlit as st

from app_state import AppState
from inference import predict_distribution
from ui import components as ui
from ui.components import Kpi
from ui.translate import he


def render(app: AppState) -> None:
    from diagnosis_layer import DiagnosisLayer
    from leverage_factorization import LeverageFactorization

    ui.page_header("סיכון ומינוף", "כמה חשיפה סבירה לפי הביטחון של המודל וסיכון הקיצון.")
    ui.callout("המסך הזה הוא תרגיל בגודל פוזיציה. **הוא לא ייעוץ ולא הוראת מסחר.**", "warn")

    pm = app.model_or_stop()
    dist = predict_distribution(pm, app.data)
    diag = DiagnosisLayer().diagnose(app.close.tail(250).values)
    row1 = dist[dist.horizon == dist.horizon.min()].iloc[0]

    with ui.card("inputs", "ההנחות שלך"):
        equity = st.number_input("הון בחשבון ($)", value=50_000, step=5_000)
        c = st.columns(2)
        conf = c[0].slider(
            "ביטחון בכיוון",
            0.0,
            1.0,
            float(row1.p_up if row1.p_up > 0.5 else 1 - row1.p_up),
            help="ברירת המחדל היא ההסתברות שהמודל נותן",
        )
        sev = c[1].slider("חומרת אירוע קיצון", 0.0, 1.0, 0.2, help="0 הוא רגוע, 1 הוא משבר")

    lf = LeverageFactorization()
    rec = lf.recommend(
        position_scale=1.0,
        confidence=conf,
        volatility_profile=diag.volatility,
        extreme_severity=sev,
        nav_premium_regime_code=0.0,
        position_notional_usd=float(equity),
    )

    p_up = float(row1.p_up)
    # payoff ratio b from the predictive distribution's own asymmetry (q75 gain vs q25 loss)
    win = abs(float(row1.ret_q75_pct))
    loss = max(abs(float(row1.ret_q25_pct)), 1e-6)
    b = win / loss
    kelly_full = p_up - (1.0 - p_up) / b  # f* = p - q/b
    kelly = float(np.clip(0.5 * kelly_full, -0.35, 0.35))  # half-Kelly, capped
    notional = equity * abs(kelly) * rec.recommended_leverage_ratio

    with ui.card("size", "גודל הפוזיציה"):
        ui.kpis(
            Kpi(
                "חשיפה מוצעת",
                f"${notional:,.0f}",
                f"{'לונג' if kelly > 0 else 'שורט או הימנעות'}, {abs(kelly):.0%} מההון "
                f"כפול מינוף {rec.recommended_leverage_ratio:.2f}x",
                tone="flat",
            ),
            lead=True,
        )
        ui.note(
            "**הכיוון לא מובהק סטטיסטית**, כמו שמראה מסך ראיות ובדיקות. "
            "כדאי לקרוא את המספר כתרגיל, לא כאיתות."
        )
        with st.expander("איך זה מחושב"):
            ui.note(
                f"חצי-Kelly, חסום ל-±35%. הסיכוי לעלייה הוא {p_up:.0%}, ויחס התמורה הוא "
                f"b = {b:.2f}: רווח של {win:.1f}% באחוזון 75 מול הפסד של {loss:.1f}% באחוזון 25."
            )

    _ceil = max(float(rec.max_leverage_ceiling), 0.1)
    with ui.card("leverage", "מינוף"):
        ui.meter(
            "המינוף המומלץ מול התקרה",
            float(rec.recommended_leverage_ratio),
            f"{rec.recommended_leverage_ratio:.2f}x",
            lo=0.0,
            hi=_ceil * 1.1,
            zones=(
                (0.0, _ceil * 0.5, "good"),
                (_ceil * 0.5, _ceil * 0.8, "warn"),
                (_ceil * 0.8, _ceil * 1.1, "bad"),
            ),
            marks=((_ceil, f"תקרה {rec.max_leverage_ceiling:.2f}x"),),
        )
        ui.kpis(
            Kpi("תקרת מינוף", f"{rec.max_leverage_ceiling:.2f}x"),
            Kpi("מרחק ל-margin call", f"{rec.margin_call_distance_pct:.1%}"),
            Kpi("עלות מימון שנתית", f"{rec.financing_cost_annual_pct_of_equity:.2%}"),
        )
        ui.bullets(he(n) for n in rec.notes)
