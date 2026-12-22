"""Trading terminal: full chart, technical figures, and the model's forward cone."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import charts as C
from app_state import AppState, model_exists, model_mtime
from inference import monte_carlo_paths
from ui import components as ui
from ui.components import Kpi

_ASSETS = {
    "MSTR": "mstr",
    "Bitcoin": "btc",
    "IBIT (BTC ETF)": "ibit",
    "MSTU (2x)": "mstu",
    "MSTZ (-2x)": "mstz",
}
_CMP = {
    "Bitcoin": "btc_close",
    "S&P 500": "spx_close",
    "Nasdaq": "ndx_close",
    "זהב": "gld_close",
}


def render(app: AppState) -> None:
    from prob_models import add_trading_days
    from tv_chart import forecast_cone, price_chart_html

    data, panel = app.data, app.panel
    ui.page_header("טרמינל מסחר", "גרף מלא עם אינדיקטורים, וטווח המחירים שהמודל רואה קדימה.")

    with ui.card("controls"):
        tc = st.columns(3)
        sym_name = tc[0].selectbox("נכס", list(_ASSETS), index=0)
        sym = _ASSETS[sym_name]
        tf = (
            tc[1].segmented_control("מסגרת זמן", ["יומי", "שבועי", "חודשי"], default="יומי")
            or "יומי"
        )
        cmp_name = tc[2].selectbox("השוואה", ["ללא", "Bitcoin", "S&P 500", "Nasdaq", "זהב"])

        _oc = [f"{sym}_{x}" for x in ("open", "high", "low", "close", "volume")]
        _raw = panel[_oc].dropna()
        _raw.columns = ["open", "high", "low", "close", "volume"]
        if tf != "יומי":
            _rule = {"שבועי": "W", "חודשי": "ME"}[tf]
            _raw = (
                _raw.resample(_rule)
                .agg(
                    {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
                )
                .dropna()
            )
        ohlc = _raw.reset_index()
        ohlc.columns = ["date", "open", "high", "low", "close", "volume"]
        _lp = float(ohlc["close"].iloc[-1])

        oc = st.columns(3)
        _tgt = oc[0].number_input(
            "מחיר יעד ($)",
            value=float(round(_lp * 1.1, 2)),
            step=1.0,
            help="מצויר כקו אופקי על הגרף",
        )
        show_fc = oc[1].toggle(
            "תחזית המודל על הגרף",
            value=(sym == "mstr"),
            help="טווח Monte Carlo ניטרלי-סיכון, זמין ל-MSTR בלבד",
        )

        compare = None
        if cmp_name in _CMP and _CMP[cmp_name] in panel:
            compare = {"title": cmp_name, "series": panel[_CMP[cmp_name]].dropna()}

        _cone, _mc, _pm = None, None, None
        fc_h = 63
        if show_fc and sym == "mstr" and model_exists():
            fc_h = oc[2].select_slider("כמה ימי מסחר קדימה", [21, 42, 63, 126, 252], value=63)
            try:
                _pm = app.model_or_stop()

                @st.cache_data(ttl=900, show_spinner="מחשב את הטווח…")
                def _term_cone(h: int, mm: float):
                    mc = monte_carlo_paths(
                        _pm, data, horizon=int(h), n_paths=30000, drift_mode="risk_neutral"
                    )
                    return forecast_cone(mc, data.index.max(), add_trading_days), {
                        "e": mc.expected_price,
                        "p50": mc.median_price,
                        "p_up": mc.prob_up,
                        "s0": mc.last_price,
                    }

                _cone, _mc = _term_cone(fc_h, model_mtime())
            except Exception as e:  # noqa: BLE001
                ui.note(f"תחזית המודל לא זמינה כרגע (`{type(e).__name__}`).")

    _span = "שנתי" if tf == "יומי" else "בטווח"
    _plines = [
        {"price": float(ohlc["close"].tail(252).max()), "title": f"שיא {_span}", "color": C.MUTED},
        {"price": float(ohlc["close"].tail(252).min()), "title": f"שפל {_span}", "color": C.MUTED},
        {"price": _tgt, "title": "יעד", "color": C.AMBER},
    ]
    _ev = None
    if sym == "mstr":
        _ev = [
            {
                "time": "2024-08-07",
                "position": "aboveBar",
                "color": C.AMBER,
                "shape": "arrowDown",
                "text": "10:1 split",
            }
        ]
    elif sym in ("btc", "ibit"):
        from btc_cycle import HALVINGS

        _ev = [
            {
                "time": pd.Timestamp(h).strftime("%Y-%m-%d"),
                "position": "belowBar",
                "color": C.AMBER,
                "shape": "arrowUp",
                "text": "halving",
            }
            for h in HALVINGS
            if ohlc["date"].min() <= pd.Timestamp(h) <= ohlc["date"].max()
        ]

    with ui.card("chart"):
        st.iframe(
            price_chart_html(
                ohlc,
                title=sym_name.split(" ")[0],
                chart_type="candles",
                scale="log" if sym in ("btc", "ibit") else "linear",
                overlays=["EMA21", "SMA50", "SMA200"],
                panes=["rsi"],
                forecast=_cone,
                compare=compare,
                events=_ev,
                price_lines=_plines,
            ),
            height=640,
        )
        if compare:
            ui.note(f"הקו הוורוד הוא {cmp_name}, מותאם לנקודת ההתחלה של הנכס.")

    # --- technical figures (Python-computed) ---
    _c = ohlc["close"].to_numpy(float)
    _hi = ohlc["high"].to_numpy(float)
    _lo = ohlc["low"].to_numpy(float)
    _rsi_v = None
    if len(_c) > 15:
        _dd = np.diff(_c)
        _ag = pd.Series(np.clip(_dd, 0, None)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
        _al = pd.Series(np.clip(-_dd, 0, None)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
        _rsi_v = 100 - 100 / (1 + _ag / (_al or 1e-9))
    _tr = np.maximum(_hi[1:] - _lo[1:], np.abs(_hi[1:] - _c[:-1])) if len(_c) > 1 else np.array([])
    _atr = float(pd.Series(_tr).rolling(14).mean().iloc[-1]) if len(_tr) > 14 else np.nan
    _sma200 = float(pd.Series(_c).rolling(200).mean().iloc[-1]) if len(_c) > 200 else np.nan
    _rv = (
        float(pd.Series(np.log(_c)).diff().tail(20).std() * np.sqrt(252))
        if len(_c) > 21
        else np.nan
    )

    with ui.card("technical", "נתונים טכניים"):
        ui.kpis(
            Kpi(
                "מחיר אחרון",
                f"${_lp:,.2f}",
                f"{(_lp / _c[-2] - 1) * 100:+.2f}%" if len(_c) > 1 else "",
            ),
            Kpi(
                "טווח שנתי" if tf == "יומי" else "טווח 252 נרות",
                f"${ohlc['low'].tail(252).min():,.0f} – ${ohlc['high'].tail(252).max():,.0f}",
            ),
            Kpi("RSI (14)", f"{_rsi_v:.0f}" if _rsi_v is not None else "—"),
            Kpi("ATR (14)", f"${_atr:,.2f}" if np.isfinite(_atr) else "—"),
            Kpi(
                "מרחק מ-SMA200",
                f"{(_lp / _sma200 - 1) * 100:+.1f}%" if np.isfinite(_sma200) else "—",
            ),
            Kpi("תנודתיות שנתית", f"{_rv:.0%}" if np.isfinite(_rv) else "—"),
        )

    if _mc:
        if model_exists() and _tgt >= _lp:
            _pt = float(
                monte_carlo_paths(
                    _pm,
                    data,
                    horizon=fc_h,
                    n_paths=20000,
                    drift_mode="risk_neutral",
                    target_price=float(_tgt),
                ).p_touch_up
            )
            touch = Kpi(f"סיכוי לגעת ב-${_tgt:,.0f}", f"{_pt:.0%}")
        else:
            touch = Kpi("סיכוי לגעת ביעד", "—", "היעד מתחת למחיר" if _tgt < _lp else "")
        with ui.card("cone", f"התחזית ל-{fc_h} ימי מסחר"):
            ui.kpis(
                Kpi("תוחלת", f"${_mc['e']:,.2f}", f"{_mc['e'] / _mc['s0'] - 1:+.1%}"),
                Kpi("חציון", f"${_mc['p50']:,.2f}", f"{_mc['p50'] / _mc['s0'] - 1:+.1%}"),
                Kpi("סיכוי לעלייה", f"{_mc['p_up']:.0%}"),
                touch,
            )
            ui.note(
                "ההנחה היא ניטרלית-סיכון (μ = r). **המודל לא חוזה כיוון**, כמו שמראה מסך "
                "ראיות ובדיקות. תרחישים אחרים נמצאים במסך סימולציית Monte Carlo."
            )
