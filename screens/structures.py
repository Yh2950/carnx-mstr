"""Mathematical structures: the same price history through different branches of
mathematics, each claim checked against the data. Separate from the network."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import streamlit as st

import charts as C
import math_structures as MS
from app_state import AppState, load_model_cached, model_exists, model_mtime
from inference import predict_distribution
from ui import components as ui
from ui.components import Kpi
from ui.translate import CONSTANTS, he


def render(app: AppState) -> None:
    ui.page_header(
        "מבנים מתמטיים", "אותה היסטוריית מחירים, דרך ענפים שונים של המתמטיקה, מול הנתונים."
    )
    with ui.card("inputs", note="המסך הזה נפרד מהרשת הנוירונית ומשלים אותה."):
        c = st.columns(2)
        lb = int(c[0].slider("כמה ימי היסטוריה", 250, 1200, 504, 21, key="ms_lb"))
        hz = int(
            c[1].select_slider("כמה ימי מסחר קדימה", [5, 10, 20, 40, 60], value=20, key="ms_hz")
        )

    parts = [
        ("פסקל", _pascal),
        ("קטלאן", _catalan),
        ("אלגברה לינארית", _dmd),
        ("מד״ח", _pde),
        ("חדו״א סטוכסטי", _sde),
        ("מסלולים", _path),
        ("פיבונאצ׳י", _fibonacci),
        ("חידות", _puzzles),
        ("קבועים", _constants),
    ]
    with ui.card("body"):
        for tab, (_, draw) in zip(st.tabs([name for name, _ in parts]), parts):
            with tab:
                draw(app, lb, hz)


# ---- Pascal / CRR binomial lattice ------------------------------------------
def _pascal(app: AppState, lb: int, hz: int) -> None:
    close = app.close
    steps = st.slider("צעדים בעץ", 6, 60, min(max(hz, 6), 40), key="ms_steps")
    lat = MS.crr_lattice(close, horizon_days=hz, steps=int(steps), lookback=lb)
    st.markdown(
        "ההסתברות להגיע לצומת $k$ אחרי $n$ צעדים בעץ **Cox–Ross–Rubinstein** היא "
        r"$\binom{n}{k}\,p^k(1-p)^{n-k}$, שורה של משולש פסקל עם משקלות. ככל שמוסיפים צעדים "
        "העץ מתכנס ל-Black–Scholes."
    )
    ui.kpis(
        Kpi("גודל צעד למעלה (u)", f"{lat.u:.4f}"),
        Kpi("הסתברות ניטרלית-סיכון", f"{lat.p_riskneutral:.3f}"),
        Kpi("מחיר צפוי בעץ", f"${lat.expected_terminal_rn:,.1f}"),
        Kpi(
            "הגבול הרציף, S₀·e^(rT)",
            f"${lat.bs_lognormal_mean:,.1f}",
            f"הפרש {lat.expected_terminal_rn / lat.bs_lognormal_mean - 1:+.1e}",
        ),
    )
    term = pd.DataFrame(
        {
            "price": lat.terminal_prices,
            "p_real": lat.terminal_probs_rw,
            "p_rn": lat.terminal_probs_rn,
        }
    )
    overlay = (
        "חמישוני המחיר בפועל לאותה תקופה: "
        + " · ".join(f"{k}: ${v:,.0f}" for k, v in lat.empirical_quantile_overlay.items())
        + "."
        if lat.empirical_quantile_overlay
        else ""
    )
    ui.chart(
        C.stem(term, x="price", y="p_real", percent=True, x_title="מחיר ($)", color=C.CYAN),
        title=f"התפלגות המחיר בעוד {hz} ימי מסחר",
        note=overlay,
    )

    # --- three views of the same forecast: Pascal lattice · history · model ---
    s0 = lat.s0
    xg = np.linspace(np.log(lat.terminal_prices[0] / s0), np.log(lat.terminal_prices[-1] / s0), 240)
    from scipy.stats import gaussian_kde as _gkde

    lays, colors = [], {}
    # (1) CRR lattice terminal density (Pascal row, smoothed for display)
    lat_lr = np.log(lat.terminal_prices / s0)
    lat_kde = _gkde(lat_lr, weights=lat.terminal_probs_rw, bw_method=0.35)
    lays.append(pd.DataFrame({"logret": xg, "density": lat_kde(xg), "src": "עץ פסקל"}))
    colors["עץ פסקל"] = C.CYAN
    # (2) empirical h-day log-returns over the lookback
    _r = np.log(close.astype(float)).diff().dropna().to_numpy()[-lb:]
    if len(_r) > hz + 30:
        _hr = pd.Series(_r).rolling(hz).sum().dropna().to_numpy()
        lays.append(pd.DataFrame({"logret": xg, "density": _gkde(_hr)(xg), "src": "היסטוריה"}))
        colors["היסטוריה"] = C.AMBER
    # (3) the neural model's Student-t predictive density (nearest horizon)
    if model_exists():
        try:
            _pm = load_model_cached(app.data, model_mtime())
            _dist = predict_distribution(_pm, app.data)
            _mh = int(min(_dist.horizon, key=lambda h: abs(h - hz)))
            _row = _dist[_dist.horizon == _mh].iloc[0]
            from scipy.stats import t as _tt

            _d = _tt.pdf((xg - _row.mu_raw) / _row.sigma_raw, df=_row.nu) / _row.sigma_raw
            name = "המודל"
            lays.append(pd.DataFrame({"logret": xg, "density": _d, "src": name}))
            colors[name] = C.MAGENTA
        except Exception:
            pass
    ui.chart(
        C.lines(
            pd.concat(lays, ignore_index=True),
            x="logret",
            y="density",
            series="src",
            colors=colors,
            height=260,
            x_title="לוג-תשואה",
            y_title="צפיפות",
        ),
        title="שלוש זוויות על אותה תחזית",
        note="כשהעקומות דומות, העץ הפשוט תופס את מה שהמודל והשוק אומרים. "
        "הפער מראה איפה הזנבות וההטיה חשובים.",
    )

    with st.expander("משולש פסקל וההתכנסות לנורמלי"):
        tri = MS.pascal_triangle(min(int(steps) + 1, 22))
        tdf = pd.DataFrame(
            [(n, k, float(tri[n, k])) for n in range(tri.shape[0]) for k in range(n + 1)],
            columns=["n", "k", "coef"],
        )
        ui.chart(C.heatmap(tdf, x="k", y="n", val="coef", height=260), title="מקדמי הבינום")
        conv = MS.binomial_to_normal_convergence(p=lat.p_realworld)
        ui.chart(
            C.area_gradient(
                pd.Series(conv.total_variation, index=conv.n_grid), color=C.CYAN, height=180
            ),
            title="המרחק בין הבינום לנורמלי קטן עם מספר הצעדים",
        )
        ui.bullets(
            [f"איפה e מופיע: {he(conv.e_appears_as)}", f"איפה π מופיע: {he(conv.pi_appears_as)}"]
        )


# ---- Catalan / drawdown survival --------------------------------------------
def _catalan(app: AppState, lb: int, hz: int) -> None:
    floor = st.slider("ירידה מרבית מותרת", 5, 50, 20, 1, format="%d%%", key="ms_floor_pct") / 100.0
    ds = MS.drawdown_survival(app.close, floor_pct=float(floor), horizon_days=hz, lookback=lb)
    st.markdown(
        "מסלול שלא שובר רצפה הוא **מסלול סריג לא-שלילי**, ומספרי קטלאן "
        r"$C_n=\frac{1}{n+1}\binom{2n}{n}$ סופרים אותו במדויק."
    )
    ui.heading(f"הסיכוי ש-MSTR לא תרד יותר מ-{floor:.0%} תוך {hz} ימי מסחר")
    ui.prob("קומבינטורי, צעדים סימטריים", ds.p_survive_combinatorial)
    ui.prob("עם סחיפה (עקרון השיקוף)", ds.p_survive_drifted)
    ui.prob("Monte Carlo (bootstrap)", ds.p_survive_montecarlo)
    if ds.p_survive_empirical is not None:
        ui.prob("מה שקרה בפועל בהיסטוריה", ds.p_survive_empirical)
    ui.note(he(ds.note))


# ---- Linear algebra / DMD ---------------------------------------------------
def _dmd(app: AppState, lb: int, hz: int) -> None:
    c = st.columns(2)
    rk = c[0].slider("דרגה (rank)", 4, 16, 10, key="ms_rank")
    dl = c[1].slider("עומק ההשהיה (Hankel)", 10, 60, 30, key="ms_delay")
    dm = MS.dmd_spectrum(app.close, rank=int(rk), delay=int(dl), lookback=lb, horizon_days=hz)
    st.markdown(
        "**Dynamic Mode Decomposition** מוצא את האופרטור הלינארי $A$ שמקיים "
        "$x_{t+1}\\approx A\\,x_t$. הערכים העצמיים שלו מראים אילו מחזורים דועכים, "
        "נמשכים או מתפוצצים."
    )
    ui.kpis(
        Kpi("רדיוס ספקטרלי (ρ)", f"{dm.spectral_radius:.3f}"),
        Kpi("R² של השחזור", f"{dm.reconstruction_r2:.2f}"),
        Kpi(
            "מחזור בולט",
            f"{dm.dominant_period_days:.0f} ימים"
            if math.isfinite(dm.dominant_period_days)
            else "—",
        ),
        Kpi(f"אקסטרפולציה ל-{hz} ימים", f"{dm.forecast[-1]:+.1%}"),
    )
    ui.callout(
        "המספר האחרון הוא **המשך לינארי של המחזורים**. הוא לא נבדק על נתונים חדשים ולא "
        "מתאים למסחר. הערך כאן הוא בזיהוי המבנה.",
        "warn",
    )
    edf = pd.DataFrame(
        {"re": dm.eigenvalues.real, "im": dm.eigenvalues.imag, "amp": dm.mode_amplitude}
    )
    ui.chart(
        C.complex_plane(edf, height=320),
        title="הערכים העצמיים במישור המרוכב",
        note="העיגול הוא |λ| = 1, וגודל הנקודה הוא עוצמת המחזור.",
    )
    per = dm.period_days
    pdf = pd.DataFrame(
        {"period_d": per[np.isfinite(per)], "amp": dm.mode_amplitude[np.isfinite(per)]}
    ).sort_values("period_d")
    if len(pdf):
        ui.chart(
            C.stem(pdf, x="period_d", y="amp", x_title="אורך המחזור (ימים)", color=C.CYAN),
            title="המחזורים שזוהו, לפי עוצמה",
        )
    ui.note(he(dm.note))


# ---- PDE / Fokker-Planck ----------------------------------------------------
def _pde(app: AppState, lb: int, hz: int) -> None:
    lv = st.toggle("תנודתיות שתלויה במצב", value=True, key="ms_lv", help="Nadaraya–Watson מכווץ")
    fp = MS.fokker_planck_density(app.close, horizon_days=hz, lookback=lb, local_vol=bool(lv))
    st.markdown("הצפיפות של לוג-התשואה מתפתחת בזמן לפי משוואת **Fokker–Planck**:")
    st.latex(
        r"\frac{\partial p}{\partial t} = -\frac{\partial}{\partial x}"
        r"\big[a(x)\,p\big] + \frac12\frac{\partial^2}{\partial x^2}"
        r"\big[b(x)^2\,p\big]"
    )
    ui.kpis(
        Kpi(f"לוג-תשואה ממוצעת, {hz} ימים", f"{fp.terminal_mean_logret:+.4f}"),
        Kpi("סטיית תקן", f"{fp.terminal_std_logret:.4f}"),
        Kpi("סטייה משימור מסה", f"{fp.mass_drift:.1e}", hint="קרוב ל-0 הוא תקין"),
        Kpi("בדיקה מול גאוס", f"{fp.analytic_gaussian_check:.1e}", hint="במקדמים קבועים"),
    )
    k = max(1, len(fp.x_grid) // 90)  # keep the row count sane
    cols = np.arange(0, len(fp.x_grid), k)
    surf = pd.DataFrame(
        [
            (int(fp.t_grid[i]), float(fp.x_grid[j]), float(fp.density[i, j]))
            for i in range(len(fp.t_grid))
            for j in cols
        ],
        columns=["day", "logret", "p"],
    )
    ui.chart(
        C.surface_heat(
            surf, x="day", y="logret", val="p", x_title="יום", y_title="לוג-תשואה", height=300
        ),
        title="איך הצפיפות מתפשטת עם הזמן",
        note=he(fp.note) + (" התנודתיות תלויה במצב." if fp.local_vol_used else " המקדמים קבועים."),
    )


# ---- SDE / jump-diffusion ---------------------------------------------------
def _sde(app: AppState, lb: int, hz: int) -> None:
    jd = MS.fit_jump_diffusion(app.close, lookback=min(lb + 252, 900))
    st.markdown(
        "מודל **Merton jump-diffusion**: "
        r"$dS/S = \mu\,dt + \sigma\,dW + (J-1)\,dN$. "
        "כל יום הוא תערובת של רעש רגיל ושל קפיצה נדירה."
    )
    ui.kpis(
        Kpi("סחיפה בשנה (μ)", f"{jd.mu_drift_annual:+.1%}"),
        Kpi("תנודתיות רגילה בשנה (σ)", f"{jd.sigma_diffusion_annual:.0%}"),
        Kpi("קפיצות בשנה (λ)", f"{jd.jump_intensity_annual:.1f}"),
        Kpi("מובהקות", f"p = {jd.lr_pvalue:.1e}", hint="מול מודל בלי קפיצות"),
    )
    ui.note(f"בלי הרעש והקפיצות נשאר `{jd.deterministic_skeleton.split('   ')[0]}`.")
    ui.note(he(jd.note))
    if jd.jump_days:
        ui.table([(d,) for d in jd.jump_days[-6:]], ["ימי הקפיצה האחרונים"])


# ---- Path statistics --------------------------------------------------------
def _path(app: AppState, lb: int, hz: int) -> None:
    ps = MS.path_statistics(app.close, lookback=lb)
    ui.note("האם רצפי העליות והירידות נראים אקראיים? ערך p גבוה אומר שאין סימן לתבנית.")
    ui.kpis(
        Kpi(
            "ימי עלייה",
            f"{ps.up_day_prob:.1%}",
            f"מבחן בינום, p = {ps.up_day_binom_p:.2f}",
            tone="flat",
        ),
        Kpi("מבחן הרצפים", f"z = {ps.runs_z:+.2f}", f"p = {ps.runs_pvalue:.3f}", tone="flat"),
        Kpi("הרצף הארוך ביותר", f"{ps.longest_up_run} עליות", f"{ps.longest_down_run} ירידות"),
        Kpi(
            "הזמן מעל נקודת ההתחלה",
            f"{ps.frac_time_at_high:.1%}",
            f"ארקסינוס, p = {ps.arcsine_pvalue:.2f}",
            tone="flat",
        ),
    )
    ui.note(he(ps.note))


# ---- Fibonacci, tested honestly ---------------------------------------------
def _fibonacci(app: AppState, lb: int, hz: int) -> None:
    ui.note(
        "רמות פיבונאצ׳י הן מוסכמה של גרפים, לא סיגנל. המבחן בודק אם נקודות המפנה מתקבצות "
        "לידן יותר ממה שקורה במקרה."
    )
    fl = MS.fibonacci_levels(app.close, swing_lookback=min(lb, 160))
    ft = MS.fibonacci_pivot_test(app.close, lookback=min(lb * 2, 1200))
    ui.callout(he(ft.verdict), "good" if ft.p_value < 0.05 else "info")
    ui.kpis(
        Kpi("נקודות מפנה ליד רמה", f"{ft.n_near_fib} מתוך {ft.n_pivots}"),
        Kpi("שיעור הפגיעה", f"{ft.hit_rate:.1%}", f"במקרה: {ft.null_hit_rate:.1%}", tone="flat"),
        Kpi("ערך p", f"{ft.p_value:.3f}"),
        Kpi("הרמה הקרובה עכשיו", str(fl.nearest_level), f"במרחק {fl.distance_pct:.1%}"),
    )
    ui.chart(
        C.line_with_levels(app.close.tail(min(lb, 160)), fl.levels),
        title=f"MSTR עם הרמות: {he(fl.direction)}",
    )


# ---- Strategic puzzles ------------------------------------------------------
def _puzzles(app: AppState, lb: int, hz: int) -> None:
    pz = MS.strategic_puzzle_map(app.close, lookback=lb)
    ui.note("חידות מוכרות שמתארות החלטות מסחר.")
    ui.kpis(
        Kpi(
            "ביצים: בדיקות לאיתור תמיכה",
            f"{pz.egg_drop_probes}",
            f"בדיוק של {pz.egg_drop_tol_pct:.0%}",
        ),
        Kpi("משקולות: האופק הטוב ביותר", f"{pz.ternary_best_horizon} ימים", "לפי יחס סיגנל לרעש"),
        Kpi(
            "מדרגות: רמות מחיר",
            f"{pz.staircase_reachable_states}",
            f"מתוך {pz.staircase_distinct_paths:,} מסלולים",
        ),
    )
    bz = pz.bezout_alignment
    if bz["beat_period_days"]:
        ui.note(
            f"שעוני חול (Bézout): מחזור הביטקוין הוא כ-{bz['btc_cycle_days']} ימים והמחזור הבולט "
            f"של MSTR כ-{bz['mstr_dominant_period_days']} ימים. המחלק המשותף הוא "
            f"{bz['gcd_days']} ימים, ושניהם מתיישרים כל {bz['beat_period_days']:,} ימים."
        )
    else:
        ui.note(f"שעוני חול (Bézout): מחזור הביטקוין הוא כ-{bz['btc_cycle_days']} ימים.")
    tdf = pd.DataFrame(
        {
            "horizon": [str(h) for h in pz.ternary_horizon_tstat],
            "tstat": list(pz.ternary_horizon_tstat.values()),
        }
    )
    ui.chart(
        C.hbar_ranked(tdf, cat="horizon", val="tstat", height=220),
        title="עוצמת הסחיפה לפי אופק בימים (t-stat)",
    )
    ui.note(he(pz.note))


# ---- Constants, honestly ----------------------------------------------------
def _constants(app: AppState, lb: int, hz: int) -> None:
    ui.note("איפה הקבועים המפורסמים באמת מופיעים בפיננסים, ואיפה לא.")
    ui.table(CONSTANTS, ["קבוע", "התפקיד האמיתי", "חוזה מחירים?"])
    ui.note("φ, מספרים ראשוניים ו-π כצורה בגרף לא נושאים מידע על העתיד.")
