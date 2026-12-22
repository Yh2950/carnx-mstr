"""CARN-X  --  theme entry point (visual only; no logic, no data, no decisions).

The interface lives in ``ui/``:

    ui/tokens.py       colours and font, the only place a value is defined
    ui/styles/*.css    one stylesheet per concern
    ui/components.py   figures, bars, tables, messages, cards
    ui/shell.py        brand, menu, data status, price strip
    ui/scene.py        the artwork: music, mathematics, growth rates
    ui/dial.py         the logo at the bottom and the wheel it opens
    ui/embed.py        logo and font, carried inside the stylesheet
    ui/bidi.py         Hebrew text that keeps numbers and formulas in order

This module installs them once per run.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import streamlit as st

from ui import dial, scene
from ui.embed import font_faces, pictures

_STYLES = Path(__file__).parent / "ui" / "styles"
_ORDER = ("tokens", "base", "shell", "components", "controls", "agent", "sky", "moves", "dial")


@lru_cache(maxsize=1)
def stylesheet() -> str:
    sheets = "\n".join((_STYLES / f"{n}.css").read_text(encoding="utf-8") for n in _ORDER)
    return font_faces() + pictures() + scene.stylesheet() + dial.stylesheet() + sheets


# react-aria picks a slider's direction from navigator.language; pin it, so
# dragging right always raises the value (see ltr_boot.py for the full story)
_LTR_SHIM = (
    "<script>(function(){try{"
    "var w='en-US';"
    "if((navigator.language||'').slice(0,2).toLowerCase()!=='en'"
    "   || (navigator.languages&&navigator.languages[0]||'').slice(0,2).toLowerCase()!=='en'){"
    "Object.defineProperty(navigator,'language',{get:function(){return w;},configurable:true});"
    "Object.defineProperty(navigator,'languages',{get:function(){return [w];},configurable:true});"
    "window.dispatchEvent(new Event('languagechange'));"
    "requestAnimationFrame(function(){window.dispatchEvent(new Event('languagechange'));});"
    "}"
    "}catch(e){}})();</script>"
)

_ALTAIR_DONE = False


def _register_altair_theme() -> None:
    global _ALTAIR_DONE
    if _ALTAIR_DONE:
        return
    import altair as alt

    from charts import altair_theme

    try:
        alt.theme.register("carnx", enable=True)(altair_theme)  # type: ignore[attr-defined]
    except AttributeError:  # Altair 5.4 and older
        alt.themes.register("carnx", altair_theme)  # type: ignore[attr-defined]
        alt.themes.enable("carnx")  # type: ignore[attr-defined]
    _ALTAIR_DONE = True


def inject_theme() -> None:
    """Install the stylesheet and the chart theme. Call once, right after
    ``st.set_page_config``."""
    st.html(f"<style>{stylesheet()}</style>")
    try:
        st.html(_LTR_SHIM, unsafe_allow_javascript=True)
    except TypeError:
        pass
    _register_altair_theme()
