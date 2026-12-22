"""Probability calculator: one target, one horizon, many distributions."""

from __future__ import annotations

import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

import charts as C
from app_state import AppState, day
from ui import components as ui
from ui.bidi import rtl
from ui.components import Kpi

_KINDS = [
    "בינומי",
    "גיאומטרי",
    "פואסון",
    "נורמלי",
    "אחידה בדידה",
    "אחידה רציפה",
    "יום המסחר הקרוב",
    "מתקדם",
]


def render(app: AppState) -> None:
    from prob_models import (
        _geo_rate_from_touch,
        add_trading_days,
        gbm_paths,
        market_inputs,
    )

    close, last_price = app.close, app.last_price
    ui.page_header("מחשבון הסתברויות", "מה הסיכוי ש-MSTR תגיע למחיר מסוים, ותוך כמה זמן.")

    with ui.card("inputs"):
        ic = st.columns(2)
        target = ic[0].number_input(
            "מחיר יעד ($)", min_value=1.0, value=float(round(last_price * 1.10, 2)), step=1.0
        )
        horizon = ic[1].slider("תוך כמה ימי מסחר", 5, 504, 63)
        _tgt_date = add_trading_days(pd.Timestamp.now(), int(horizon)).date()
        up = target >= last_price
        move_pct = (target / last_price - 1) * 100
        ui.note(
            f"המחיר עכשיו ${last_price:,.2f}, היעד רחוק ממנו {move_pct:+.1f}%. "
            f"התאריך האחרון הוא {day(_tgt_date)}."
        )

    days = np.arange(1, int(horizon) + 1)

    @st.cache_data(ttl=300, show_spinner="מריץ סימולציה…")
    def _pcalc_engine(tgt: float, h: int, s0_key: float):
        mi = market_inputs(close)
        paths = gbm_paths(mi, int(h), n_paths=40000)
        cross = (paths[:, 1:] >= tgt) if tgt >= paths[0, 0] else (paths[:, 1:] <= tgt)
        ever_by = np.maximum.accumulate(cross, axis=1)
        p_touch_t = ever_by.mean(axis=0)
        first = np.argmax(cross, axis=1) + 1
        hit = cross.any(axis=1)
        w = close.astype(float).dropna().tail(mi.window_days + 1).to_numpy()
        n_cross = int(np.sum(np.sign(w[1:] - tgt) != np.sign(w[:-1] - tgt)))
        return dict(
            mu=float(mi.mu_daily),
            sig=float(mi.sigma_daily),
            s0=float(mi.last_price),
            lo=float(mi.hist_low),
            hi=float(mi.hist_high),
            window=int(mi.window_days),
            p_touch_t=p_touch_t.tolist(),
            p_touch_h=float(p_touch_t[-1]),
            exp_first=float(first[hit].mean()) if hit.any() else float("nan"),
            cross_rate=n_cross / max(len(w) - 1, 1),
            n_cross=n_cross,
            med_end=float(np.median(paths[:, -1])),
            p_close_end=float(
                (paths[:, -1] >= tgt).mean()
                if tgt >= mi.last_price
                else (paths[:, -1] <= tgt).mean()
            ),
        )

    E = _pcalc_engine(float(target), int(horizon), float(last_price))
    p_day = _geo_rate_from_touch(E["p_touch_h"], int(horizon))

    # ------------------------------------------------------------------ the answer
    verb = "תעלה" if up else "תרד"
    with ui.card("answer", f"האם MSTR {verb} ל-${target:,.0f} תוך {horizon} ימי מסחר?"):
        ui.kpis(
            Kpi("סיכוי שתיגע ביעד", f"{E['p_touch_h']:.0%}"),
            Kpi("סיכוי שתסיים מעבר ליעד", f"{E['p_close_end']:.0%}"),
            Kpi("מחיר חציוני בסוף", f"${E['med_end']:,.0f}"),
            Kpi(
                "נגיעה ראשונה בממוצע",
                "—" if not np.isfinite(E["exp_first"]) else f"יום {E['exp_first']:.0f}",
            ),
            lead=True,
        )
        ui.note(
            "התשובה מגיעה מ-40,000 מסלולי Monte Carlo עם זנבות Student-t. "
            "למטה אפשר לראות מה אומרת כל התפלגות קלאסית על אותה שאלה."
        )

    # ------------------------------------------------------------------ helpers
    def _moments(mean, var):
        finite = isinstance(var, (int, float)) and math.isfinite(var)
        sd = math.sqrt(var) if finite and var >= 0 else float("nan")
        return (
            Kpi("תוחלת", f"{mean:,.4g}" if math.isfinite(mean) else "—"),
            Kpi("שונות", f"{var:,.4g}" if finite else "—"),
            Kpi("סטיית תקן", f"{sd:,.4g}" if math.isfinite(sd) else "—"),
        )

    def _curve(y, title):
        d = pd.DataFrame({"day": days, "p": np.asarray(y, float)[: len(days)]})
        area = (
            alt.Chart(d)
            .mark_area(
                line={"strokeWidth": 2, "color": C.CYAN},
                color=C.CYAN,
                fillOpacity=0.12,
                interpolate="monotone",
            )
            .encode(
                x=alt.X("day:Q", title=rtl("ימי מסחר קדימה")),
                y=alt.Y("p:Q", title=None, axis=alt.Axis(format="%")),
                tooltip=[
                    alt.Tooltip("day:Q", title="יום"),
                    alt.Tooltip("p:Q", title="סיכוי", format=".1%"),
                ],
            )
        )
        ui.chart(area.properties(height=230), title=title)

    def _bars(d, x, x_title, title, fmt=".2%"):
        ui.chart(
            alt.Chart(d)
            .mark_bar(color=C.CYAN, cornerRadiusEnd=3)
            .encode(
                x=alt.X(f"{x}:Q", title=rtl(x_title)),
                y=alt.Y("p:Q", title=None, axis=alt.Axis(format="%")),
                tooltip=[
                    alt.Tooltip(f"{x}:Q", title=x_title),
                    alt.Tooltip("p:Q", title="סיכוי", format=fmt),
                ],
            )
            .properties(height=200),
            title=title,
        )

    with ui.card("dist", "לפי כל התפלגות"):
        kind = (
            st.segmented_control("התפלגות", _KINDS, default="בינומי", label_visibility="collapsed")
            or "בינומי"
        )

        # ============================== בינומי
        if kind == "בינומי":
            ui.note(
                "כל יום מסחר הוא ניסוי: האם המחיר נגע ביעד היום. ההסתברות היומית היא "
                f"p = {p_day:.2%}, מכוילת כך שהמצטבר שווה לתוצאת הסימולציה."
            )
            n = int(horizon)
            exp_hits = n * p_day
            ui.kpis(
                Kpi("לפחות נגיעה אחת", f"{1 - (1 - p_day) ** n:.1%}"),
                Kpi("לפחות שתי נגיעות", f"{float(stats.binom.sf(1, n, p_day)):.1%}"),
                Kpi("מספר נגיעות צפוי", f"{exp_hits:.1f}"),
                *_moments(exp_hits, n * p_day * (1 - p_day)),
            )
            _curve([1 - (1 - p_day) ** int(t) for t in days], "סיכוי לנגיעה אחת לפחות עד יום t")
            ui.note(
                "המודל מניח שהימים בלתי תלויים, וההנחה הזו לא מתקיימת בשוק. "
                "לכן p מגיע מהסימולציה ולא מספירה פשוטה."
            )

        # ============================== גיאומטרי
        elif kind == "גיאומטרי":
            ui.note(f"כמה ימי מסחר יעברו עד **הנגיעה הראשונה**. ההסתברות היומית p = {p_day:.2%}.")
            exp_day = 1.0 / p_day
            ui.kpis(
                Kpi(f"נגיעה תוך {horizon} ימים", f"{E['p_touch_h']:.1%}"),
                Kpi("נגיעה כבר בשבוע הראשון", f"{1 - (1 - p_day) ** 5:.1%}"),
                Kpi("יום צפוי לנגיעה", f"{min(exp_day, 99999):.0f}"),
                *_moments(exp_day, (1 - p_day) / p_day**2),
            )
            _curve([1 - (1 - p_day) ** int(t) for t in days], "סיכוי לנגיעה ראשונה עד יום t")
            _bars(
                pd.DataFrame(
                    {"day": days, "p": [p_day * (1 - p_day) ** (int(t) - 1) for t in days]}
                ),
                "day",
                "ימי מסחר",
                "סיכוי שהנגיעה הראשונה תהיה בדיוק ביום t",
            )

        # ============================== פואסון
        elif kind == "פואסון":
            lam = max(E["cross_rate"] * int(horizon), 1e-9)
            ui.note(
                f"כמה פעמים המחיר יחצה את ${target:,.0f}, מלמעלה או מלמטה. "
                f"בעבר היו {E['n_cross']} חציות ב-{E['window']} ימים, ומכאן λ = {lam:.2f}."
            )
            ui.kpis(
                Kpi("לפחות חצייה אחת", f"{1 - math.exp(-lam):.1%}"),
                Kpi("לפחות 3 חציות", f"{float(stats.poisson.sf(2, lam)):.1%}"),
                Kpi("מספר חציות צפוי (λ)", f"{lam:.2f}"),
                *_moments(lam, lam),
            )
            _curve(
                [1 - math.exp(-E["cross_rate"] * int(t)) for t in days],
                "סיכוי לחצייה אחת לפחות עד יום t",
            )
            kk = np.arange(0, max(int(lam * 3) + 4, 8))
            _bars(
                pd.DataFrame({"k": kk, "p": stats.poisson.pmf(kk, lam)}),
                "k",
                "מספר חציות",
                f"סיכוי לכל מספר חציות ב-{horizon} ימים",
            )

        # ============================== נורמלי
        elif kind == "נורמלי":
            ui.note(
                "תשואת הלוג מתפלגת נורמלית עם תוחלת μ·h ושונות σ²·h. "
                "התשובה היא על **המחיר בסוף התקופה**, לא על נגיעה בדרך."
            )
            mu, sig = E["mu"], E["sig"]
            m = last_price * math.exp(mu * horizon + 0.5 * (sig**2) * horizon)
            v = m**2 * (math.exp((sig**2) * horizon) - 1)

            def _pab(t):
                zt = (math.log(target / last_price) - mu * t) / (sig * math.sqrt(t) + 1e-12)
                return float(1 - stats.norm.cdf(zt))

            ui.kpis(
                Kpi(f"מעל ${target:,.0f} בסוף", f"{_pab(int(horizon)):.1%}"),
                Kpi(f"מתחת ל-${target:,.0f} בסוף", f"{1 - _pab(int(horizon)):.1%}"),
                Kpi("מחיר חציוני", f"${last_price * math.exp(mu * horizon):,.0f}"),
                *_moments(m, v),
            )
            _curve([_pab(int(t)) for t in days], "סיכוי שהמחיר מעל היעד בסוף יום t")
            ui.note("המודל מתעלם מהזנבות העבים של MSTR. המספר המדויק יותר הוא זה שבראש המסך.")

        # ============================== אחידה בדידה
        elif kind == "אחידה בדידה":
            ui.note(
                "אם הנגיעה תקרה, לכל יום יש אותו סיכוי. אין כאן מידע מהשוק, "
                "וזה בסיס להשוואה מול שאר המודלים."
            )
            n = int(horizon)
            ui.kpis(
                Kpi("סיכוי לכל יום", f"{1 / n:.2%}"),
                Kpi(f"עד אמצע התקופה (יום {n // 2})", f"{(n // 2) / n:.0%}"),
                Kpi("יום צפוי", f"{(n + 1) / 2:.0f}"),
                *_moments((n + 1) / 2, (n**2 - 1) / 12),
            )
            _curve([int(t) / n for t in days], "סיכוי שזה יקרה עד יום t")

        # ============================== אחידה רציפה
        elif kind == "אחידה רציפה":
            lo, hi = E["lo"], E["hi"]
            ui.note(
                f"המחיר יכול להיות בכל מקום בטווח ההיסטורי, ${lo:,.0f} עד ${hi:,.0f}, "
                "באותו סיכוי. בסיס להשוואה בלבד."
            )
            span = max(hi - lo, 1e-9)
            p_reach = (
                max(0.0, min(1.0, (hi - target) / span))
                if up
                else max(0.0, min(1.0, (target - lo) / span))
            )
            ui.kpis(
                Kpi(f"מעל ${target:,.0f}" if up else f"מתחת ל-${target:,.0f}", f"{p_reach:.0%}"),
                Kpi("אמצע הטווח", f"${(lo + hi) / 2:,.0f}"),
                *_moments((lo + hi) / 2, span**2 / 12),
            )
            xs = np.linspace(lo, hi, 140)
            pv = np.clip((hi - xs) / span, 0, 1)
            ui.chart(
                (
                    alt.Chart(pd.DataFrame({"price": xs, "p": pv}))
                    .mark_line(color=C.CYAN, strokeWidth=2)
                    .encode(
                        x=alt.X("price:Q", title=rtl("מחיר ($)"), scale=alt.Scale(zero=False)),
                        y=alt.Y("p:Q", title=None, axis=alt.Axis(format="%")),
                        tooltip=[
                            alt.Tooltip("price:Q", title="מחיר", format="$,.0f"),
                            alt.Tooltip("p:Q", title="סיכוי", format=".1%"),
                        ],
                    )
                    + alt.Chart(pd.DataFrame({"price": [target]}))
                    .mark_rule(strokeDash=[4, 4], color=C.AMBER, strokeWidth=2)
                    .encode(x="price:Q")
                ).properties(height=230),
                title="סיכוי שהמחיר גבוה מ-X",
                note="הקו המקווקו הוא היעד.",
            )

        # ============================== יום המסחר הקרוב
        elif kind == "יום המסחר הקרוב":
            from prob_models import next_day_expected_price

            nd = next_day_expected_price(market_inputs(close))
            ui.kpis(
                Kpi(
                    "מחיר צפוי מחר",
                    f"${nd['expected_price']:,.2f}",
                    f"{nd['expected_change_pct']:+.2f}%",
                    hint=f"טווח 80%: ${nd['band80_low']:,.2f} – ${nd['band80_high']:,.2f}",
                ),
                Kpi("סחיפה יומית", f"{nd['drift_daily_pct']:+.3f}%"),
                Kpi("תנודתיות יומית", f"{nd['vol_daily_pct']:.2f}%"),
                Kpi("הטיה (skew)", f"{nd['skew']:+.2f}"),
                Kpi("עודף kurtosis", f"{nd['excess_kurtosis']:+.2f}"),
                lead=True,
            )
            ui.note(
                f"מבוסס על {nd['based_on_days']} ימי מסחר. "
                f"התנודתיות השנתית היא {nd['vol_annual_pct']:.0f}%."
            )

        # ============================== מתקדם
        else:
            _advanced(app, float(target), int(horizon))


def _fmt(v) -> str:
    return f"{v:.4g}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def _result(res) -> None:
    ui.kpis(
        Kpi("תוחלת", _fmt(res.mean)),
        Kpi("שונות", _fmt(res.variance)),
        Kpi("סטיית תקן", _fmt(res.std)),
    )
    rows = []
    for label, val in res.answers.items():
        if isinstance(val, (int, float)) and 0.0 <= val <= 1.0:
            ui.prob(label, float(val))
        else:
            ok = isinstance(val, (int, float)) and math.isfinite(val)
            rows.append((label, f"{val:,.4g}" if ok else "—"))
    if rows:
        ui.table(rows, ["שאלה", "תשובה"])
    params = ", ".join(f"{k} = {_fmt(v)}" for k, v in res.params.items())
    ui.note(". ".join(x for x in (res.note, params) if x))


def _advanced(app: AppState, target: float, horizon: int) -> None:
    from hybrid_engine import continuous_support
    from prob_models import (
        CUSTOM_MODELS,
        compute_custom,
        custom_model_keys,
        custom_sensors,
        full_report,
    )

    close = app.close
    ui.note(
        "כל המודלים הקלאסיים, לפי היעד והתקופה שבחרת. "
        "בלשונית האחרונה אפשר לבנות שאלה משלך לכל מודל."
    )
    rep = full_report(
        close,
        target_price=target,
        horizon_days=horizon,
        k_count=1,
        day_n=max(1, horizon // 2),
        r_successes=2,
        move_threshold=0.05,
        sample_days=min(20, horizon),
        loss_pct=0.10,
        extreme_thr=0.10,
        pattern="UUD",
        price_band=continuous_support(app.last_price, target),
        active=None,
    )
    tabs = st.tabs(
        [
            "בדידות",
            "רציפות",
            "ערכי קיצון",
            "קומבינטוריקה",
            "תלות בזמן",
            "היסק",
            "כל הטבלה",
            "שאלה משלך",
        ]
    )
    families = ["discrete", "continuous", "extreme", "combinatorics", "timedep", "inference"]
    for tab, fam in zip(tabs[:6], families):
        with tab:
            for i, res in enumerate(rep.by_family(fam)):
                with st.expander(res.hebrew, expanded=i == 0):
                    _result(res)
    with tabs[6]:
        st.dataframe(
            pd.DataFrame([r.row() for r in rep.results]).round(4), hide_index=True, width="stretch"
        )
    with tabs[7]:
        for mkey in custom_model_keys():
            meta = CUSTOM_MODELS[mkey]
            with st.expander(meta["hebrew"], expanded=bool(meta.get("flagship"))):
                sensors = custom_sensors(mkey, close)
                spec = {}
                cols = st.columns(min(len(sensors), 3) or 1)
                for i, sen in enumerate(sensors):
                    cc2 = cols[i % len(cols)]
                    wkey = f"cs_{mkey}_{sen.name}"
                    if sen.kind == "text":
                        spec[sen.name] = cc2.text_input(
                            sen.label, str(sen.default or "UUD"), max_chars=16, key=wkey
                        )
                    elif sen.kind in ("price", "pct"):
                        spec[sen.name] = cc2.slider(
                            sen.label,
                            float(sen.lo),
                            float(sen.hi),
                            float(sen.default),
                            float(sen.step),
                            help=sen.help or None,
                            key=wkey,
                        )
                    else:
                        spec[sen.name] = cc2.slider(
                            sen.label,
                            int(sen.lo),
                            int(sen.hi),
                            int(sen.default),
                            int(max(sen.step, 1)),
                            help=sen.help or None,
                            key=wkey,
                        )
                try:
                    _result(compute_custom(close, mkey, spec))
                except Exception as e:  # noqa: BLE001
                    ui.callout(f"החישוב נכשל: `{type(e).__name__}: {e}`", "bad")
