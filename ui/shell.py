"""The frame around every screen: brand, menu, data status and price strip."""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime

import streamlit as st

from ui import components as ui
from ui import dial, scene

_LOG = logging.getLogger(__name__)

# name used for routing -> menu label. The order is the menu order; the group
# titles above items 1, 4, 7 and 10 are drawn by styles/shell.css.
#
# No icon fonts here on purpose: iOS Lockdown Mode blocks web fonts, and an icon
# font that fails to load prints its raw name ("space_dashboard") on screen.
SECTIONS: dict[str, str] = {
    "סקירה": "סקירה",
    "טרמינל מסחר": "טרמינל מסחר",
    "מחזור ביטקוין → MSTR": "מחזור הביטקוין",
    "תחזית הסתברותית": "תחזית הסתברותית",
    "Monte Carlo": "סימולציית Monte Carlo",
    "מחשבון הסתברויות": "מחשבון הסתברויות",
    "אבחון סטטיסטי": "אבחון סטטיסטי",
    "מבנים מתמטיים": "מבנים מתמטיים",
    "ראיות Walk-Forward": "ראיות ובדיקות",
    "סיכון ומינוף": "סיכון ומינוף",
    "העוזר CARN": "העוזר CARN",
    "הגדרות": "הגדרות",
}


_BRAND = '<span class="cx-logo" aria-hidden="true"></span><b>CARN-X</b>'


def menu(default: str = "סקירה") -> str:
    """Draw the menu in the side drawer and return the chosen section."""
    names = list(SECTIONS)
    ss = st.session_state
    ss.setdefault("cx_section", default)
    with st.sidebar:
        st.html(f'<div class="cx-brand">{_BRAND}</div>')
        with st.container(key="cx_nav"):
            picked = st.radio(
                "ניווט",
                names,
                index=names.index(ss["cx_section"]) if ss["cx_section"] in names else 0,
                format_func=SECTIONS.get,
                label_visibility="collapsed",
                key="cx_nav_radio",
            )
    ss["cx_section"] = picked or default
    # the same mark in the top bar, for when the menu is closed (always, on a phone)
    st.html(f'<div class="cx-topbar">{_BRAND}</div>')
    st.html(f"<style>{scene.sky(ss['cx_section'])}</style>")
    dial.render(ss["cx_section"])
    return ss["cx_section"]


def finale() -> None:
    """The artwork that closes every screen."""
    st.html(f'<div class="cx-page cx-foot">{scene.finale(st.session_state["cx_section"])}</div>')


def data_status(state, *, rows: int, model_time: float) -> None:
    """Freshness, live sync and refresh, folded away under the menu."""
    fresh = state.fresh
    title = "נתונים וסנכרון" if fresh["is_current"] else "הנתונים לא עדכניים"
    with st.sidebar.expander(title):
        if fresh["is_current"]:
            ui.note(f"מעודכן לסגירה האחרונה, {fresh['expected_last_session']}.")
        else:
            ui.callout(
                f"חסרים {fresh['sessions_behind']} ימי מסחר: הנתונים עד "
                f"{fresh['panel_last_date']}, והסגירה האחרונה היא {fresh['expected_last_session']}.",
                "warn",
            )
        on = st.toggle(
            "מחיר חי",
            value=st.session_state.get("sync_on", True),
            key="sync_on",
            help="מושך את מחירי MSTR וביטקוין מ-Yahoo ומרענן לבד",
        )
        every = {"15 שנ'": 15, "30 שנ'": 30, "60 שנ'": 60}
        if on:
            pick = st.segmented_control(
                "תדירות רענון", list(every), default="30 שנ'", key="sync_iv"
            )
            st.session_state["sync_every"] = every.get(pick, 30)
        else:
            st.session_state["sync_every"] = None
        if st.button("טעינה מחדש", key="cx_refresh", width="stretch"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
        trained = (
            f"המודל אומן ב-{datetime.fromtimestamp(model_time):%d.%m.%Y}" if model_time else ""
        )
        ui.note(f"{rows:,} ימי מסחר בנתונים. {trained}".strip())


# market state -> (label, class of the dot). Always a pair.
_MARKET: dict[str, tuple[str, str]] = {
    "regular": ("השוק פתוח", "open"),
    "pre": ("לפני הפתיחה", "ext"),
    "post": ("אחרי הסגירה", "ext"),
    "closed": ("השוק סגור", ""),
    "holiday": ("חג, השוק סגור", ""),
}


def _number(value) -> float | None:
    """A finite number, or None for anything a price feed may send instead."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def strip_html(quotes: dict, as_of: str, *, live: bool, now: float) -> str:
    """The price strip for these quotes. Any field of a quote may be missing."""
    cells = []
    for ticker, name in (("MSTR", "MSTR"), ("BTC-USD", "Bitcoin")):
        q = quotes.get(ticker)
        price, chg = _number(getattr(q, "price", None)), _number(getattr(q, "change_pct", None))
        ext = _number(getattr(q, "extended_price", None))
        if ext and q.market_state in ("pre", "post"):
            price, chg = ext, _number(q.extended_change_pct)
        if not price:
            continue
        move = (
            f'<span class="{"up" if chg >= 0 else "down"}">{ui.text(f"{chg:+.2f}%")}</span>'
            if chg is not None
            else ""
        )
        cells.append(
            f'<span class="q">{ui.text(name)} <b>{ui.text(f"${price:,.2f}")}</b>{move}</span>'
        )
    if not cells:
        text = f"מחיר חי לא זמין כרגע. המסכים מציגים את סגירת {as_of}."
        return f'<div class="cx-strip"><span class="s">{ui.text(text)}</span></div>'
    main = quotes.get("MSTR") or next(q for q in quotes.values() if q)
    label, dot = _MARKET.get(main.market_state, ("", ""))
    state = f'<span class="s"><i class="dot {dot}"></i>{ui.text(label)}</span>' if label else ""
    if live:
        age = max(0, int(now - (_number(main.epoch) or now)))
        when = f"עודכן לפני {age} שנ', המודל עובד על סגירת {as_of}"
    else:
        when = f"המחיר החי כבוי, המודל עובד על סגירת {as_of}"
    return (
        f'<div class="cx-strip">{"".join(cells)}{state}<span class="s">{ui.text(when)}</span></div>'
    )


def price_strip(get_quotes, as_of: str) -> None:
    """One line of live prices, refreshed on its own without redrawing the page.

    With the page, it takes the last known quotes and lets the page go on; when it
    refreshes on its own, it waits for new ones.
    """
    with_page = [True]

    @st.fragment(run_every=st.session_state.get("sync_every"))
    def _strip():
        live = st.session_state.get("sync_on", True)
        wait, with_page[0] = not with_page[0], False
        # the strip is an extra: whatever goes wrong here, the page below still opens
        try:
            body = strip_html(get_quotes(wait=wait), as_of, live=live, now=time.time())
        except Exception:  # noqa: BLE001
            _LOG.exception("price strip")
            body = strip_html({}, as_of, live=live, now=time.time())
        st.html(body)

    _strip()
