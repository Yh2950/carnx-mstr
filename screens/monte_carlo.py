"""Monte Carlo: price paths from the hybrid or the purely statistical engine."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import charts as C
from app_state import AppState, day
from inference import monte_carlo_paths
from ui import components as ui
from ui.bidi import rtl
from ui.components import Kpi
from ui.translate import he

_HYBRID = "מבני, לפי הביטקוין"
_STAT = "סטטיסטי"
_PRESETS = {"חודש": 21, "3 חודשים": 63, "חצי שנה": 126, "שנה": 252, "שנתיים": 504}
_DRIFT = {
    "ניטרלי-סיכון": "risk_neutral",
    "תרחיש משלי": "custom",
    "היסטורי": "historical",
    "לפי המודל": "model",
}
HMIN, HMAX, HDEF = 5, 504, 155


def render(app: AppState) -> None:
    ui.page_header("סימולציית Monte Carlo", "אלפי מסלולי מחיר אפשריים ל-MSTR, עד התאריך שתבחר.")
    pm = app.model_or_stop()
    last_price = app.last_price

    with ui.card("setup", "מה לבדוק"):
        engine = (
            st.segmented_control(
                "מנוע הסימולציה",
                [_HYBRID, _STAT],
                default=_HYBRID,
                help="המבני מדמה את MSTR כהחזקה ממונפת בביטקוין. "
                "הסטטיסטי נשען על תנודתיות העבר ועל תחזית הרשת.",
            )
            or _HYBRID
        )
        horizon = _horizon()
        c = st.columns(2)
        target = c[0].number_input(
            "מחיר יעד ($)", value=float(round(last_price * 1.1, 2)), step=1.0
        )
        n_paths = c[1].select_slider(
            "מספר מסלולים", [5000, 10000, 20000, 50000, 100000], value=50000
        )

    if engine == _HYBRID:
        mc = _hybrid(app, int(horizon), int(n_paths), float(target))
    else:
        mc = _statistical(app, pm, int(horizon), int(n_paths), float(target))

    _target_card(mc, last_price, float(target))
    _cone_card(mc, last_price, float(target), int(horizon))
    _summary_card(mc, last_price)
    _terminal_card(mc, last_price, float(target))


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def _horizon() -> int:
    """Horizon as a preset, a slider or a date; the three stay in step."""
    from prob_models import add_trading_days, trading_days_between

    ss = st.session_state
    today = pd.Timestamp.now()
    if "mc_h" not in ss:
        ss.mc_h = HDEF
        ss.mc_date = add_trading_days(today, HDEF).date()

    def from_date():
        ss.mc_h = int(np.clip(trading_days_between(today, ss.mc_date), HMIN, HMAX))

    def from_slider():
        ss.mc_date = add_trading_days(today, ss.mc_h).date()

    def from_preset():
        if ss.mc_preset:
            ss.mc_h = _PRESETS[ss.mc_preset]
            ss.mc_date = add_trading_days(today, ss.mc_h).date()

    st.pills("תקופה", list(_PRESETS), key="mc_preset", on_change=from_preset)
    c = st.columns(2)
    horizon = c[0].slider(
        "ימי מסחר", HMIN, HMAX, key="mc_h", on_change=from_slider, help="חגי NYSE לא נספרים"
    )
    c[1].date_input(
        "תאריך יעד",
        key="mc_date",
        min_value=(today + pd.Timedelta(days=1)).date(),
        on_change=from_date,
        format="DD/MM/YYYY",
    )
    return horizon


def _bounded_state(k: str, default: float, lo: int, hi: int) -> None:
    """Seed the slider's session-state value once, and on every rerun re-clamp
    it into freshly-computed bounds -- so moving one slider can never shove a
    sibling out of range and crash the screen. The value lives only in
    session_state (no ``value=`` arg on the widget)."""
    cur = st.session_state.get(k, default)
    st.session_state[k] = int(min(max(cur, lo), hi))


# --------------------------------------------------------------------------- #
# engines
# --------------------------------------------------------------------------- #
def _hybrid(app: AppState, horizon: int, n_paths: int, target: float):
    import hybrid_engine as HYB

    last_price = app.last_price
    btc_series = app.panel["btc_close"].reindex(app.close.index).ffill().dropna()
    btc_now = float(btc_series.iloc[-1])

    with ui.card(
        "assumptions",
        "הנחות התרחיש",
        "אלה הנחות שלך, לא תחזית. המחיר נבנה בכל צעד מהביטקוין למניה, פחות החוב, כפול mNAV.",
    ):
        _exp_lo, _exp_hi = int(btc_now * 0.5), 400_000
        _bounded_state("hyb_btc_exp", round(btc_now * 1.3 / 5000) * 5000, _exp_lo, _exp_hi)
        btc_exp = st.slider("ביטקוין צפוי ($)", _exp_lo, _exp_hi, step=5_000, key="hyb_btc_exp")
        b = st.columns(2)
        _lo_lo, _lo_hi = int(btc_now * 0.35), int(btc_exp)
        _bounded_state("hyb_btc_lo", round(btc_exp * 0.65 / 5000) * 5000, _lo_lo, _lo_hi)
        btc_lo = b[0].slider(
            "ביטקוין בתרחיש נמוך ($)",
            _lo_lo,
            _lo_hi,
            step=5_000,
            key="hyb_btc_lo",
            help="בערך אחוזון 10",
        )
        _hi_lo, _hi_hi = int(btc_exp), 600_000
        _bounded_state("hyb_btc_hi", round(btc_exp * 1.7 / 5000) * 5000, _hi_lo, _hi_hi)
        btc_hi = b[1].slider(
            "ביטקוין בתרחיש גבוה ($)",
            _hi_lo,
            _hi_hi,
            step=5_000,
            key="hyb_btc_hi",
            help="בערך אחוזון 90",
        )
        m = st.columns(2)
        mnav_exp = m[0].slider(
            "מכפיל mNAV צפוי",
            0.8,
            2.5,
            1.30,
            0.05,
            key="hyb_mnav",
            help="כמה השוק משלם על כל דולר של ביטקוין שהחברה מחזיקה",
        )
        mnav_rng = m[1].slider("טווח mNAV", 0.6, 3.0, (0.9, 2.2), 0.05, key="hyb_mnav_rng")

        with st.expander("הנחות נוספות"):
            accel = (
                st.slider(
                    "קצב צבירת ביטקוין למניה, בשנה",
                    0,
                    20,
                    8,
                    1,
                    format="%d%%",
                    key="hyb_accel_pct",
                    help="BTC-yield מהנפקות ATM",
                )
                / 100.0
            )
            exp_prior = st.slider(
                "הטיה לשלב ההתרחבות",
                0.0,
                1.0,
                0.35,
                0.05,
                key="hyb_expprior",
                help="לפי שעון ה-halving. גבוה בחלון שאחריו (2025 עד סוף 2026).",
            )
            ui.note("המאזן של Strategy הוא הערכה. כדאי לעדכן מול ה-10Q האחרון.")
            fc = st.columns(2)
            f_btc = fc[0].number_input("החזקות ביטקוין", value=632_000, step=1_000, key="hyb_f_btc")
            f_debt = fc[1].number_input(
                "חוב נטו (מיליארד $)", value=7.2, step=0.1, key="hyb_f_debt"
            )
            f_sh = fc[0].number_input(
                "מניות מדוללות (מיליון)", value=284.0, step=1.0, key="hyb_f_sh"
            )
            f_fee = fc[1].number_input(
                "עמלת הנפקה", value=0.003, step=0.001, format="%.3f", key="hyb_f_fee"
            )

        fund = HYB.StrategyFundamentals(
            btc_holdings=float(f_btc),
            net_debt_usd=float(f_debt) * 1e9,
            diluted_shares=float(f_sh) * 1e6,
            issuance_fee=float(f_fee),
        )
        s0_struct = fund.structural_price(btc_now, mnav_exp)
        gap = s0_struct / last_price - 1
        ui.note(
            f"לפי ההנחות האלה MSTR שווה היום ${s0_struct:,.0f}, מול ${last_price:,.0f} בשוק. "
            f"החישוב: ({fund.btc_per_share():.5f} × ${btc_now:,.0f} − "
            f"${fund.debt_per_share():,.2f}) × {mnav_exp:.2f}."
        )
        if abs(gap) > 0.12:
            ui.callout(
                f"הפער מהשוק הוא {gap:+.0%}: השוק מתמחר mNAV אחר מההנחה שלך. "
                "הסימולציה מתחילה ממחיר השוק.",
                "warn",
            )

    with st.spinner("מריץ את הסימולציה…"):
        hres = HYB.run_scenario(
            btc_series,
            fund,
            m0_nav=mnav_exp,
            horizon=horizon,
            n_paths=n_paths,
            btc_expected=float(btc_exp),
            btc_low=float(btc_lo),
            btc_high=float(btc_hi),
            mnav_low=float(mnav_rng[0]),
            mnav_expected=float(mnav_exp),
            mnav_high=float(mnav_rng[1]),
            accretion_yield=float(accel),
            expansion_prior=float(exp_prior),
            target_price=target,
            s0_mstr_market=float(last_price),
        )
    mc = hres.to_mc_result()

    with ui.card("regime", "מה קורה בדרך"):
        ui.kpis(
            Kpi("מצב השוק עכשיו", he(hres.regime_now)),
            Kpi("ביטקוין, חציון בסוף", f"${np.median(hres.btc_terminal):,.0f}"),
            Kpi("mNAV, חציון בסוף", f"{np.median(hres.mnav_terminal):.2f}"),
            Kpi(
                "ביטקוין למניה בסוף",
                f"{np.median(hres.bps_terminal):.5f}",
                f"{np.median(hres.bps_terminal) / hres.bps_start - 1:+.1%} מהיום",
            ),
        )
        tones = {"bear": "down", "accumulation": "flat", "expansion": "up"}
        ui.split(
            "חלוקת הזמן בין מצבי השוק",
            [(he(k), float(v), tones.get(k, "flat")) for k, v in hres.regime_mix.items()],
        )
    return mc


def _statistical(app: AppState, pm, horizon: int, n_paths: int, target: float):
    rf, custom_mu = 0.045, 0.0
    with ui.card("drift", "קצב השינוי השנתי (μ)"):
        label = (
            st.segmented_control(
                "בסיס הסחיפה", list(_DRIFT), default="ניטרלי-סיכון", label_visibility="collapsed"
            )
            or "ניטרלי-סיכון"
        )
        mode = _DRIFT[label]
        if mode == "risk_neutral":
            rf = st.slider("ריבית חסרת סיכון", 0.0, 0.10, 0.045, 0.005, format="%.3f")
            ui.note("בסיס ההשוואה המקובל: המחיר צומח בממוצע בקצב הריבית, E[Sₜ] = S₀·e^(rT).")
        elif mode == "custom":
            custom_mu = st.slider("סחיפה שנתית", -0.50, 1.50, 0.30, 0.05, format="%.2f")
            ui.note("זו הנחה שלך לתרחיש, לא תחזית.")
        elif mode == "historical":
            ui.callout(
                "μ מחושב מ-504 ימי המסחר האחרונים. תנודתיות גבוהה מושכת את החציון הרבה מתחת "
                "לתוחלת (−½σ²).",
                "warn",
            )
        else:
            ui.note("הסחיפה שהרשת עצמה חוזה. לרוב היא קרובה לאפס ורועשת.")

    with st.spinner("מריץ את הסימולציה…"):
        return monte_carlo_paths(
            pm,
            app.data,
            horizon=horizon,
            n_paths=n_paths,
            drift_mode=mode,
            custom_drift_annual=custom_mu,
            risk_free_rate=rf,
            target_price=target,
        )


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #
def _target_card(mc, last_price: float, target: float) -> None:
    up = target >= last_price
    p_touch = mc.p_touch_up if up else mc.p_touch_down
    p_close = mc.p_close_above if up else 1 - mc.p_close_above
    _t = mc.terminal_prices
    _lo_b = float((_t < last_price).mean())
    _hi_b = float((_t >= max(target, last_price)).mean())
    _mid_b = max(1.0 - _lo_b - _hi_b, 0.0)
    with ui.card("target", f"הסיכוי להגיע ל-${target:,.2f}"):
        ui.kpis(
            Kpi("סיכוי לגעת ביעד", f"{p_touch:.1%}", hint="בכל שלב בדרך"),
            Kpi("סיכוי לסיים מעבר ליעד", f"{p_close:.1%}"),
            Kpi(
                "נגיעה ראשונה בממוצע",
                "—" if not np.isfinite(mc.expected_hit_day) else f"יום {mc.expected_hit_day:.0f}",
            ),
            lead=True,
        )
        parts = [("מתחת למחיר היום", _lo_b, "down")]
        if up:
            parts.append(("בין היום ליעד", _mid_b, "flat"))
        parts.append(("מעל היעד" if up else "מעל המחיר היום", _hi_b, "up"))
        ui.split("איפה המסלולים מסתיימים", parts)


def _cone_card(mc, last_price: float, target: float, horizon: int) -> None:
    with ui.card("cone", "טווח המחירים לאורך הזמן"):
        log_y = st.toggle("סקאלה לוגריתמית", value=False, key="mc_logy")
        x = np.arange(horizon + 1)
        P = mc.percentiles
        cone = pd.DataFrame(
            {"day": x, **{k: P[k] for k in ["p01", "p05", "p25", "p50", "p75", "p95", "p99"]}}
        )
        yscale = alt.Scale(type="log" if log_y else "linear", zero=False, nice=False)

        def _y(f, **kw):
            return alt.Y(f, scale=yscale, **kw)

        base = alt.Chart(cone).encode(x=alt.X("day:Q", title=rtl("ימי מסחר קדימה")))
        b99 = base.mark_area(opacity=0.10, color=C.CYAN).encode(
            y=_y("p01:Q", title=rtl("מחיר ($)")), y2="p99:Q"
        )
        b90 = base.mark_area(opacity=0.16, color=C.CYAN).encode(y=_y("p05:Q"), y2="p95:Q")
        b50 = base.mark_area(opacity=0.28, color=C.CYAN).encode(y=_y("p25:Q"), y2="p75:Q")
        median = base.mark_line(strokeWidth=2.5, color=C.TEXT).encode(y=_y("p50:Q"))
        hover = C.hover("day")
        reader = (
            base.mark_rule(color=C.MUTED)
            .encode(
                opacity=alt.condition(hover, alt.value(0.5), alt.value(0)),
                tooltip=[
                    alt.Tooltip("day:Q", title="יום"),
                    alt.Tooltip("p95:Q", title="95%", format="$,.0f"),
                    alt.Tooltip("p75:Q", title="75%", format="$,.0f"),
                    alt.Tooltip("p50:Q", title="חציון", format="$,.0f"),
                    alt.Tooltip("p25:Q", title="25%", format="$,.0f"),
                    alt.Tooltip("p05:Q", title="5%", format="$,.0f"),
                ],
            )
            .add_params(hover)
        )
        names = [rtl("מחיר נוכחי"), rtl("יעד")]
        rules = (
            alt.Chart(pd.DataFrame({"y": [last_price, target], "label": names}))
            .mark_rule(strokeDash=[4, 4], strokeWidth=1.5)
            .encode(
                y=_y("y:Q"),
                color=alt.Color(
                    "label:N",
                    scale=alt.Scale(domain=names, range=[C.MUTED, C.AMBER]),
                    legend=alt.Legend(orient="top", title=None, symbolType="stroke"),
                ),
            )
        )
        ui.chart(
            alt.layer(b99, b90, b50, median, rules, reader)
            .resolve_scale(y="shared")
            .properties(height=380),
            note="הקו הכהה הוא החציון. האזורים הכחולים, מהכהה לבהיר, מכילים 50%, 90% ו-98% "
            "מהמסלולים.",
        )


def _summary_card(mc, last_price: float) -> None:
    with ui.card("summary", "בסוף התקופה"):
        ui.kpis(
            Kpi(
                "תוחלת",
                f"${mc.expected_price:,.2f}",
                f"{mc.expected_price / last_price - 1:+.1%}",
            ),
            Kpi("חציון", f"${mc.median_price:,.2f}", f"{mc.median_price / last_price - 1:+.1%}"),
            Kpi("סיכוי לעלייה", f"{mc.prob_up:.0%}"),
            Kpi(
                "סחיפה שנתית (μ)",
                f"{mc.mu_annual:+.1%}",
                f"σ {mc.sigma_annual:.0%}" + (f", ν {mc.nu:.1f}" if mc.nu else ""),
                tone="flat",
            ),
        )
        ui.heading("אם זה הולך רע")
        ui.kpis(
            Kpi("VaR 5%", f"${mc.var_5_price:,.2f}", hint="ב-5% מהמקרים המחיר נמוך מזה"),
            Kpi("CVaR 5%", f"${mc.es_5_price:,.2f}", hint="המחיר הממוצע במקרים האלה"),
            Kpi("VaR 1%", f"${mc.var_1_price:,.2f}"),
            Kpi("ירידה מרבית, חציון", f"{mc.max_drawdown_p50:.0%}"),
        )


def _terminal_card(mc, last_price: float, target: float) -> None:
    from scipy.stats import gaussian_kde

    with ui.card("terminal", "התפלגות המחיר הסופי"):
        term = mc.terminal_prices
        lo, hi = np.percentile(term, [0.5, 99.5])
        term_c = term[(term >= lo) & (term <= hi)]
        counts, edges = np.histogram(term_c, bins=60, density=True)
        centers = (edges[:-1] + edges[1:]) / 2
        kde = gaussian_kde(term_c)
        grid = np.linspace(lo, hi, 200)
        hist_df = pd.DataFrame({"price": centers, "density": counts})
        kde_df = pd.DataFrame({"price": grid, "density": kde(grid)})
        bars = (
            alt.Chart(hist_df)
            .mark_bar(opacity=0.35, color=C.CYAN)
            .encode(
                x=alt.X("price:Q", title=rtl("מחיר סופי ($)"), scale=alt.Scale(zero=False)),
                y=alt.Y("density:Q", title=None, axis=None),
                tooltip=[alt.Tooltip("price:Q", title="מחיר", format="$,.0f")],
            )
        )
        curve = (
            alt.Chart(kde_df)
            .mark_line(color=C.CYAN, strokeWidth=2.5)
            .encode(x="price:Q", y=alt.Y("density:Q", axis=None))
        )
        names = [rtl(n) for n in ("מחיר נוכחי", "תוחלת", "חציון", "יעד")]
        vlines = (
            alt.Chart(
                pd.DataFrame(
                    {
                        "price": [last_price, mc.expected_price, mc.median_price, target],
                        "label": names,
                    }
                )
            )
            .mark_rule(strokeWidth=2, strokeDash=[4, 3])
            .encode(
                x="price:Q",
                color=alt.Color(
                    "label:N",
                    scale=alt.Scale(domain=names, range=[C.MUTED, C.VIOLET, C.TEXT, C.AMBER]),
                    legend=alt.Legend(orient="top", title=None, symbolType="stroke", columns=2),
                ),
            )
        )
        ui.chart((bars + curve + vlines).properties(height=280))

        with st.expander("כל האחוזונים"):
            P = mc.percentiles
            keys = ["p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99"]
            ui.table([(f"{int(k[1:])}%", f"${P[k][-1]:,.2f}") for k in keys], ["אחוזון", "מחיר"])
            ui.note(
                f"הטיה {mc.terminal_skew:+.2f}, עודף kurtosis {mc.terminal_kurt:+.2f}, "
                f"{mc.n_paths:,} מסלולים (antithetic), ν = {mc.nu:.2f}, Δt = 1/252."
            )
