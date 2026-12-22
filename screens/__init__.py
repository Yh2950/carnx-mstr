"""One module per screen. ``ROUTES`` maps a menu section to its render function.

Modules are imported on first use, so opening one screen does not pay for the
imports of the others.
"""

from __future__ import annotations

from importlib import import_module

_MODULES = {
    "סקירה": "overview",
    "טרמינל מסחר": "terminal",
    "מחזור ביטקוין → MSTR": "btc_cycle_screen",
    "תחזית הסתברותית": "forecast",
    "Monte Carlo": "monte_carlo",
    "מחשבון הסתברויות": "calculator",
    "אבחון סטטיסטי": "diagnosis",
    "מבנים מתמטיים": "structures",
    "ראיות Walk-Forward": "evidence",
    "סיכון ומינוף": "risk",
    "העוזר CARN": "assistant",
    "הגדרות": "settings",
}


def _route(module: str):
    def render(state) -> None:
        import_module(f"screens.{module}").render(state)

    return render


ROUTES = {name: _route(module) for name, module in _MODULES.items()}
