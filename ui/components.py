"""Small HTML components shared by every screen.

Each one takes values the screen already computed and only decides how they
look. Text goes through :func:`ui.bidi.bidi` and is escaped, so a label can mix
Hebrew, numbers and formulas safely. ``**bold**`` and `` `code` `` are supported.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import streamlit as st

from ui import scene
from ui.bidi import bidi

_SIGNED = re.compile(r"^\s*([+\-−])\s*\$?\d")


def text(value: object) -> str:
    """Escape, fix direction, then apply the two inline marks."""
    t = html.escape(bidi(value), quote=True)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t, flags=re.S)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t, flags=re.S)
    return t.replace("\n\n", "<br><br>").replace("\n", "<br>")


def _emit(markup: str) -> None:
    st.html(markup)


# --------------------------------------------------------------------------- #
# headings and prose
# --------------------------------------------------------------------------- #
def page_header(title: str, subtitle: str = "") -> None:
    """Title of a screen, under the artwork that belongs to it."""
    sub = f'<p class="cx-page-sub">{text(subtitle)}</p>' if subtitle else ""
    art = scene.stage(st.session_state.get("cx_section", ""))
    _emit(f'<header class="cx-page">{art}<h1>{text(title)}</h1>{sub}</header>')


def hero(
    title: str, subtitle: str, figure: Kpi, closes: Sequence[float], caption: str, issue: str
) -> None:
    """The overview's opening: one large figure beside its own melody."""
    _emit(
        f'<header class="cx-page cx-hero-now">{scene.cover(text(issue))}<div class="t">'
        f'<h1>{text(title)}</h1><p class="cx-page-sub">{text(subtitle)}</p>'
        f'<div class="cx-big">{figure.html()}</div></div>'
        f"<figure>{scene.melody(closes, label=html.escape(caption, quote=True))}"
        f"<figcaption>{text(caption)}</figcaption></figure><i class='cx-barcode'></i></header>"
    )


def heading(title: str, note: str = "") -> None:
    sub = f'<p class="cx-note">{text(note)}</p>' if note else ""
    _emit(f'<div class="cx-head"><h2>{text(title)}</h2>{sub}</div>')


def note(body: str) -> None:
    """Quiet explanatory text under a figure."""
    _emit(f'<p class="cx-note">{text(body)}</p>')


def callout(body: str, tone: str = "info", title: str = "") -> None:
    """A message that must be read. ``tone``: info, warn, bad, good."""
    head = f"<b>{text(title)}</b> " if title else ""
    _emit(f'<div class="cx-callout {tone}" role="note"><p>{head}{text(body)}</p></div>')


def bullets(items: Iterable[str]) -> None:
    lis = "".join(f"<li>{text(i)}</li>" for i in items)
    if lis:
        _emit(f'<ul class="cx-list">{lis}</ul>')


@contextmanager
def card(key: str, title: str = "", note: str = ""):
    """A white surface that groups one question and its answer."""
    with st.container(key=f"card_{key}"):
        if title or note:
            heading(title, note)
        yield


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Kpi:
    label: str
    value: str
    delta: str = ""
    tone: str = "auto"  # auto (by sign) | up | down | flat
    hint: str = ""

    def html(self) -> str:
        tone = self.tone
        if tone == "auto":
            m = _SIGNED.match(self.delta)
            tone = "flat" if not m else "up" if m.group(1) == "+" else "down"
        mark = {"up": "▲ ", "down": "▼ "}.get(tone, "")
        arrow = f'<span aria-hidden="true">{mark}</span>' if mark else ""
        delta = f'<div class="d {tone}">{arrow}{text(self.delta)}</div>' if self.delta else ""
        hint = f'<div class="h">{text(self.hint)}</div>' if self.hint else ""
        return (
            f'<div class="cx-kpi"><div class="l">{text(self.label)}</div>'
            f'<div class="v">{text(self.value)}</div>{delta}{hint}</div>'
        )


def kpis(*items: Kpi | tuple, lead: bool = False) -> None:
    """A row of figures: two per row on a phone, one row on a wide screen."""
    cells = [i if isinstance(i, Kpi) else Kpi(*i) for i in items]
    cls = "cx-kpis lead" if lead else "cx-kpis"
    _emit(f'<div class="{cls}">{"".join(c.html() for c in cells)}</div>')


def _pct(x: float, lo: float, hi: float) -> float:
    if not (hi > lo) or x != x:
        return 0.0
    return max(0.0, min(100.0, (x - lo) / (hi - lo) * 100.0))


def meter(
    label: str,
    value: float,
    shown: str,
    *,
    lo: float = 0.0,
    hi: float = 1.0,
    zones: Sequence[tuple[float, float, str]] = (),
    marks: Sequence[tuple[float, str]] = (),
    ends: tuple[str, str] | None = None,
) -> None:
    """Where a value sits on its scale. Zones: ``(from, to, good|warn|bad|flat)``;
    marks: ``(position, label)`` for a ceiling or a target."""
    zs = "".join(
        f'<i class="{tone}" style="left:{_pct(a, lo, hi):.2f}%;'
        f'width:{_pct(b, lo, hi) - _pct(a, lo, hi):.2f}%"></i>'
        for a, b, tone in zones
        if b > a
    )
    ms = "".join(f'<s style="left:{_pct(x, lo, hi):.2f}%"></s>' for x, _ in marks)
    legend = "".join(f"<span>{text(lbl)}</span>" for _, lbl in marks)
    foot = (
        f'<div class="cx-meter-ends"><span>{text(ends[0])}</span><span>{text(ends[1])}</span></div>'
        if ends
        else ""
    )
    _emit(
        f'<div class="cx-meter"><div class="cx-row"><span class="l">{text(label)}</span>'
        f'<span class="v">{text(shown)}</span></div>'
        f'<div class="cx-track">{zs}{ms}<em style="left:{_pct(value, lo, hi):.2f}%"></em></div>'
        f"{foot}" + (f'<div class="cx-meter-marks">{legend}</div>' if legend else "") + "</div>"
    )


def prob(label: str, p: float, shown: str | None = None) -> None:
    """One probability as a labelled bar."""
    q = 0.0 if p != p else max(0.0, min(1.0, float(p)))
    _emit(
        f'<div class="cx-prob"><div class="cx-row"><span class="l">{text(label)}</span>'
        f'<span class="v">{text(shown or f"{q:.1%}")}</span></div>'
        f'<div class="cx-bar"><i style="width:{q * 100:.2f}%"></i></div></div>'
    )


def split(label: str, parts: Sequence[tuple[str, float, str]], fmt: str = "{:.0%}") -> None:
    """Parts of a whole on one bar. Each part: ``(name, share, tone)``."""
    total = sum(max(0.0, v) for _, v, _ in parts) or 1.0
    bars = "".join(
        f'<i class="{tone}" style="flex:{max(0.0, v) / total:.5f} 1 0"></i>'
        for _, v, tone in parts
        if v > 0
    )
    keys = "".join(
        f'<span><u class="{tone}"></u>{text(name)} <b>{text(fmt.format(v))}</b></span>'
        for name, v, tone in parts
    )
    _emit(
        f'<div class="cx-split"><div class="cx-row"><span class="l">{text(label)}</span></div>'
        f'<div class="cx-stack">{bars}</div><div class="cx-keys">{keys}</div></div>'
    )


def table(rows: Sequence[Sequence[object]], head: Sequence[str]) -> None:
    """A short table that reads right to left and scrolls inside itself."""
    th = "".join(f'<th scope="col">{text(h)}</th>' for h in head)
    body = "".join("<tr>" + "".join(f"<td>{text(c)}</td>" for c in row) + "</tr>" for row in rows)
    _emit(
        f'<div class="cx-table" tabindex="0"><table><thead><tr>{th}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def chart(spec, *, title: str = "", note: str = "") -> None:
    """Draw a chart with its title in the page, where Hebrew reads correctly."""
    if title:
        _emit(f'<h3 class="cx-chart-title">{text(title)}</h3>')
    st.altair_chart(spec, width="stretch", theme=None)
    if note:
        _emit(f'<p class="cx-note">{text(note)}</p>')
