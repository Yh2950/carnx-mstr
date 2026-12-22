"""The logo at the bottom of the screen, and the wheel of screens it opens.

A tap charges the logo, its square frame breaks, and a wheel in the manner of a
camera's zoom dial rises around it with every screen along the arc. The wheel is
a second way to the same menu: picking a screen presses that row of the menu in
the side drawer, so there is one source of truth for where the reader is, and
without the script the menu still does everything.

    ui/dial.js          behaviour: opening, turning, going to a screen
    ui/styles/dial.css  what it looks like at rest and when open

This module supplies the words and the drawings.
"""

from __future__ import annotations

import base64
import json
import math
from functools import lru_cache
from pathlib import Path

import streamlit as st

from ui import notation as nt
from ui.scene import AMBER, BLUE, NAVY, PINK, SIGNS, _uri

_JS = Path(__file__).parent / "dial.js"
GOLD = "#FFD166"  # the chosen screen, on dark glass

# section -> (label on the arc, one line about the screen)
WORDS: dict[str, tuple[str, str]] = {
    "סקירה": ("סקירה", "המחיר, התשואות והגרף במבט אחד"),
    "טרמינל מסחר": ("טרמינל", "גרף מלא עם אינדיקטורים"),
    "מחזור ביטקוין → MSTR": ("מחזור הביטקוין", "ה-halving ומה הוא אומר על MSTR"),
    "תחזית הסתברותית": ("תחזית", "טווח התשואות ל-1, 5 ו-20 ימים"),
    "Monte Carlo": ("Monte Carlo", "אלפי מסלולי מחיר אפשריים"),
    "מחשבון הסתברויות": ("מחשבון", "הסיכוי להגיע למחיר יעד"),
    "אבחון סטטיסטי": ("אבחון", "תנודתיות, זנבות וימי קיצון"),
    "מבנים מתמטיים": ("מבנים", "ההיסטוריה דרך ענפי המתמטיקה"),
    "ראיות Walk-Forward": ("ראיות", "איך המודל הצליח על נתונים חדשים"),
    "סיכון ומינוף": ("סיכון", "כמה חשיפה סבירה"),
    "העוזר CARN": ("העוזר CARN", "הפוזיציה שלך, במילים שלך"),
    "הגדרות": ("הגדרות", "נתונים, אימון ובדיקות"),
}


# --------------------------------------------------------------------------- #
# a small drawing of each screen, for the phone above the wheel. They show the
# kind of picture the screen holds, never a figure
# --------------------------------------------------------------------------- #
def _pen(d: str, colour: str, width: float = 3, more: str = "") -> str:
    return (
        f'<path fill="none" stroke="{colour}" stroke-width="{width}" stroke-linecap="round" '
        f'stroke-linejoin="round" {more} d="{d}"/>'
    )


def _bar(x: float, y: float, w: float, h: float, colour: str, r: float = 3) -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{colour}"/>'


def _curve(fn, x0: float = 14, x1: float = 186, n: int = 44) -> str:
    pts = [(x0 + (x1 - x0) * i / n, fn(i / n)) for i in range(n + 1)]
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in pts)


def _bell(t: float) -> float:
    return 108 - 84 * math.exp(-(((t - 0.5) / 0.17) ** 2))


def _minis() -> dict[str, str]:
    pale, violet, sky = "#BFD9F7", "#7A35C0", "#2F86CF"
    fan = "".join(
        _pen(
            _curve(lambda t, k=k: 66 - (k - 4) * 12 * t**0.6 + 5 * math.sin(9 * t + k * 2.1)),
            (BLUE, PINK, violet, sky)[k % 4],
            2,
        )
        for k in range(9)
    )
    candles = "".join(
        _pen(f"M{22 + i * 17} {y - 13}V{y + 25}", c, 2) + _bar(17 + i * 17, y - 4, 10, 18, c)
        for i, (y, c) in enumerate(
            zip(
                (74, 62, 68, 50, 56, 42, 34, 46, 38, 26),
                (BLUE, BLUE, PINK, BLUE, PINK, BLUE, BLUE, PINK, BLUE, BLUE),
                strict=True,
            )
        )
    )
    staff = "".join(
        _pen(f"M14 {y}H96C130 {y} 150 {y - r * 0.3:.0f} 186 {y - r}", c, 2.5)
        for y, r, c in zip(
            (66, 76, 86, 96, 106), (52, 38, 24, 11, 0), (PINK, violet, BLUE, sky, NAVY), strict=True
        )
    )
    cells = "".join(
        _bar(20 + c * 41, 22 + r * 30, 34, 24, (BLUE, PINK)[(r * 5 + c * 3) % 7 == 0], 6)
        if (r, c) != (2, 3)
        else _bar(143, 82, 34, 24, AMBER, 6)
        for r in range(3)
        for c in range(4)
    )
    lags = "".join(
        _pen(
            f"M{20 + i * 15} 66V{66 - 46 * math.exp(-i / 4) * math.cos(i * 0.9):.0f}",
            BLUE if i % 3 else PINK,
            5,
        )
        for i in range(12)
    )
    points = [
        (34, 96),
        (66, 40),
        (100, 78),
        (136, 28),
        (168, 88),
        (100, 112),
    ]
    links = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (2, 5), (1, 3))
    web = "".join(
        _pen(
            f"M{points[a][0]} {points[a][1]}L{points[b][0]} {points[b][1]}",
            pale if i > 5 else sky,
            2.5,
        )
        for i, (a, b) in enumerate(links)
    ) + "".join(
        f'<circle cx="{x}" cy="{y}" r="8" fill="{(BLUE, PINK, violet)[i % 3]}"/>'
        for i, (x, y) in enumerate(points)
    )
    folds = "".join(
        _bar(18 + i * 22, 24 + i * 15, 66, 9, pale) + _bar(88 + i * 22, 24 + i * 15, 18, 9, PINK)
        for i in range(5)
    )
    gauge = (
        _pen("M36 104A64 64 0 0 1 164 104", pale, 14)
        + _pen("M36 104A64 64 0 0 1 80 43", BLUE, 14)
        + _pen("M100 104L128 60", NAVY, 5)
        + f'<circle cx="100" cy="104" r="8" fill="{NAVY}"/>'
    )
    talk = (
        _bar(18, 20, 104, 26, pale, 13)
        + _bar(70, 54, 112, 26, BLUE, 13)
        + _bar(18, 88, 78, 26, pale, 13)
    )
    knobs = "".join(
        _pen(f"M20 {y}H180", pale, 6) + f'<circle cx="{x}" cy="{y}" r="10" fill="{c}"/>'
        for y, x, c in ((32, 128, BLUE), (66, 62, PINK), (100, 150, violet))
    )
    ring = (
        f'<circle cx="100" cy="66" r="46" fill="none" stroke="{pale}" stroke-width="12"/>'
        + _pen("M100 20A46 46 0 1 1 57 82", BLUE, 12)
        + f'<g fill="{AMBER}" color="{AMBER}">{nt.motif("∞", 34, 100, 66)}</g>'
    )
    return {
        "סקירה": staff,
        "טרמינל מסחר": candles,
        "מחזור ביטקוין → MSTR": ring,
        "תחזית הסתברותית": f'<path fill="{pale}" d="{_curve(_bell)}Z"/>'
        + _pen(_curve(_bell), BLUE, 4),
        "Monte Carlo": fan,
        "מחשבון הסתברויות": cells,
        "אבחון סטטיסטי": _pen("M14 66H186", pale, 2) + lags,
        "מבנים מתמטיים": web,
        "ראיות Walk-Forward": folds,
        "סיכון ומינוף": gauge,
        "העוזר CARN": talk,
        "הגדרות": knobs,
    }


def _svg(w: int, h: int, body: str) -> str:
    return _uri(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">{body}</svg>')


def _mark(symbol: str, colour: str) -> str:
    size = 84 * min(1, 92 / nt.size_of(symbol, 84)[0])
    return _svg(
        100, 100, f'<g color="{colour}" fill="{colour}">{nt.motif(symbol, size, 50, 50)}</g>'
    )


def _reel(kind: int) -> str:
    """One strip of cards that slides behind the wheel."""
    pools = (nt.INTEGRALS, nt.ENGRAVED, nt.PARTIALS)
    inks = (BLUE, PINK, "#7A35C0", NAVY)
    out = []
    for i in range(6):
        what = pools[kind][(i * 5 + kind) % len(pools[kind])]
        size = 40 * min(1, 124 / nt.size_of(what, 40)[0])
        c = inks[(i + kind) % 4]
        out.append(
            f'<rect x="{i * 160 + 6}" y="8" width="148" height="84" rx="16" fill="#fff"/>'
            f'<g color="{c}" fill="{c}">{nt.motif(what, size, i * 160 + 80, 50)}</g>'
        )
    return _svg(960, 100, "".join(out))


@lru_cache(maxsize=1)
def stylesheet() -> str:
    """The drawings of the wheel, as CSS."""
    rules = []
    minis = _minis()
    for i, (section, (symbol, _)) in enumerate(SIGNS.items()):
        rules.append(
            f".cxd-s{i}{{--w:url({_mark(symbol, '#FFFFFF')});--g:url({_mark(symbol, GOLD)});"
            f"--b:url({_mark(symbol, BLUE)})}}"
            f".cxd-m{i}{{background-image:url({_svg(200, 130, minis[section])})}}"
        )
    rules += [
        f".cxd-reel.r{k},.fx-b-roll>i:nth-of-type({k + 1}){{background-image:url({_reel(k)})}}"
        for k in range(3)
    ]
    return "".join(rules)


@lru_cache(maxsize=1)
def _script() -> str:
    items = [{"label": WORDS[s][0], "about": WORDS[s][1]} for s in SIGNS]
    source = _JS.read_text("utf-8").replace("/*ITEMS*/[]", json.dumps(items))
    # base64 of plain ASCII: DOMPurify empties a script that holds a "<", and
    # atob() returns bytes, not text
    ascii_only = source.encode("ascii", "backslashreplace")
    return f'<script>eval(atob("{base64.b64encode(ascii_only).decode()}"))</script>'


def render(section: str) -> None:
    """Mount the logo and tell it which screen is showing."""
    at = list(SIGNS).index(section) if section in SIGNS else 0
    st.html(f'<div class="cx-at" data-at="{at}" hidden></div>')
    try:
        st.html(_script(), unsafe_allow_javascript=True)
    except TypeError:  # an older Streamlit: the menu in the drawer remains
        pass
