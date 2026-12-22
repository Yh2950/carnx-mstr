"""The artwork behind and around the screens: music, mathematics, growth rates.

One idea ties them together. A musical staff has five lines, and there are five
growth rates everybody learns first. On the overview screen the five lines start
as a staff that plays the last twelve monthly closes, and then open into O(1),
O(log n), O(n), O(n log n) and O(n^2).

Every screen has its own sky, dealt from one repertoire (ui/notation.py): the
whole Greek alphabet, integrals, partial derivatives, asymptotic notation and
the signs of music engraving. Nothing here reads data or decides anything.
"""

from __future__ import annotations

import base64
import math
import random
import re
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache

from ui import notation as nt
from ui.notation import GROWTH, formula, motif, sign

NAVY, BLUE, PINK, AMBER = "#0B2A55", "#1F62F2", "#C8248F", "#D97A12"

# --------------------------------------------------------------------------- #
# the sky behind each screen
# --------------------------------------------------------------------------- #
_TILE = (760, 1040)
_GIANTS = ("∫", "Σ", "m:gClef", "Ω", "∂", "Θ", "m:fClef", "ω", "∮", "tree", "ξ", "Ψ", "m:segno")
# layer: colours, size range, padding and repertoire. Large drawings are placed
# first and the smaller ones fill what is left.
_LAYERS = {
    "far": (("#93CAF3", "#A3D2F5", "#A9C6F6"), (150, 200), 2, _GIANTS),
    "mid": (
        ("#4F9BE3", "#5C86E8", "#A86BD6", "#D05FB0", "#2F86CF"),
        (42, 66),
        5,
        nt.INTEGRALS + nt.PARTIALS + nt.THEOREMS + nt.LETTERS + tuple(nt.MUSIC) + tuple(nt.DOODLES),
    ),
    "near": (
        ("#1F62F2", "#0F4FB8", "#C8248F", "#7A35C0", "#0B2A55"),
        (17, 32),
        4,
        nt.ENGRAVED + nt.SYMBOLS + nt.LETTERS + nt.ASYMPTOTIC,
    ),
}


def _deal(items: Sequence[str], hand: int, rnd: random.Random) -> list[str]:
    """The repertoire in a new order. Each screen starts from a different
    twelfth of it, so together the screens show all of it."""
    deck = list(items)
    random.Random("carn-x deck").shuffle(deck)
    n = len(SIGNS)
    first = deck[hand % n :: n]
    rest = [m for m in deck if m not in first]
    rnd.shuffle(rest)
    return first + rest


def _pack(hand: int) -> dict[str, list[tuple[str, float, float, float, float, str]]]:
    """What stands where: (motif, size, x, y, turn, colour) for each layer."""
    w, h = _TILE
    rnd = random.Random(f"carn-x sky {hand}")
    taken: list[tuple[float, float, float, float]] = []
    layers = {}
    for name, (colours, (small, large), pad, items) in _LAYERS.items():
        out, waiting = [], _deal(items, hand, rnd)
        if name == "far":
            waiting = waiting[:8]
        used: list[str] = []
        first = math.ceil(len(items) / len(SIGNS)) if name != "far" else 0
        idle = 0
        if name == "near":  # small crisp signs may float over the pale giants
            taken = taken[len(layers["far"]) :]
        while waiting and idle < 260:
            what = waiting.pop(0)
            size = rnd.uniform(small, large)
            if nt.is_formula(what):
                size *= 0.44 if name == "mid" else 0.72
            turn = rnd.uniform(-9, 9) if nt.is_formula(what) else rnd.uniform(-18, 18)
            bw, bh = nt.size_of(what, size)
            c, q = abs(math.cos(math.radians(turn))), abs(math.sin(math.radians(turn)))
            hw, hh = (bw * c + bh * q) / 2 + pad, (bw * q + bh * c) / 2 + pad
            must = first > 0  # this screen's own part of the repertoire
            first -= 1
            for _ in range(1500 if must else 130):
                x, y = rnd.uniform(0, w), rnd.uniform(0, h)
                if not any(
                    min(abs(x - a), w - abs(x - a)) < hw + aw
                    and min(abs(y - b), h - abs(y - b)) < hh + ah
                    for a, b, aw, ah in taken
                ):
                    taken.append((x, y, hw, hh))
                    out.append((what, size, x, y, turn, colours[len(out) % len(colours)]))
                    used.append(what)
                    idle = 0
                    break
            else:
                idle += 1
            if not waiting and name == "near":  # small gaps are left: go round again
                waiting, used = [m for m in used if m in nt.LETTERS + nt.SYMBOLS], []
        layers[name] = out
    return layers


def _shared(svg: str) -> str:
    """Write an outline that repeats once, and refer to it after that."""
    seen = Counter(re.findall(r' d="([^"]{60,})"', svg))
    ids = {d: f"g{i}" for i, (d, n) in enumerate(seen.items()) if n > 1}
    svg = re.sub(
        r'<path transform="([^"]*)" d="([^"]{60,})"/>',
        lambda m: f'<use href="#{ids[m[2]]}" transform="{m[1]}"/>' if m[2] in ids else m[0],
        svg,
    )
    defs = "".join(f'<path id="{i}" d="{d}"/>' for d, i in ids.items())
    return svg.replace(">", f"><defs>{defs}</defs>", 1)


@lru_cache(maxsize=16)
def _wallpaper(section: str) -> dict[str, str]:
    """The three layers of one seamless tile."""
    w, h = _TILE
    layers = {}
    for name, items in _pack(list(SIGNS).index(section)).items():
        out = []
        for what, size, x, y, turn, colour in items:
            reach = max(nt.size_of(what, size)) * 0.75
            art = motif(what, size, turn=turn)
            for dx in (-w, 0, w):
                for dy in (-h, 0, h):
                    if -reach < x + dx < w + reach and -reach < y + dy < h + reach:
                        out.append(
                            f'<g color="{colour}" fill="{colour}" '
                            f'transform="translate({x + dx:.0f} {y + dy:.0f})">{art}</g>'
                        )
        layers[name] = _shared(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f"{''.join(out)}</svg>"
        )
    return layers


@lru_cache(maxsize=16)
def sky(section: str) -> str:
    """The background of one screen, as CSS."""
    section = section if section in SIGNS else next(iter(SIGNS))
    urls = "".join(f"--sky-{n}:url({_uri(svg)});" for n, svg in _wallpaper(section).items())
    return f":root{{{urls}}}"


# --------------------------------------------------------------------------- #
# every screen owns one symbol, shown in the menu and in its header
# --------------------------------------------------------------------------- #
# section -> (symbol, the statement written beside it)
SIGNS: dict[str, tuple[str, str]] = {
    "סקירה": ("Σ", "O(1) ⊂ O(log n) ⊂ O(n)"),
    "טרמינל מסחר": ("m:n8Up", "Δt → 0"),
    "מחזור ביטקוין → MSTR": ("∞", "e^{iπ} + 1 = 0"),
    "תחזית הסתברותית": ("ε", "∫_{a}^{b} p(x) dx"),
    "Monte Carlo": ("Θ", "dS=μS dt+σS dW"),
    "מחשבון הסתברויות": ("Π", "p^{k}(1−p)^{n−k}"),
    "אבחון סטטיסטי": ("Δ", "\\o(n) ⊂ O(n)"),
    "מבנים מתמטיים": ("∇", "\\f{∂u}{∂t}=α\\f{∂^{2}u}{∂x^{2}}"),
    "ראיות Walk-Forward": ("Ω", "Θ = O ∩ Ω"),
    "סיכון ומינוף": ("ω", "ω(n) ⊂ Ω(n)"),
    "העוזר CARN": ("m:gClef", "O(log n)"),
    "הגדרות": ("\\o", "T(n) = 2T(n/2) + Θ(n)"),
}


# card key -> the drawing in its corner (cards that open with a form field have none)
CARD_SIGNS: dict[str, str] = {
    "summary": "Σ",
    "terminal": "beam",
    "versus": "Θ",
    "returns": "sixteenth",
    "drawdown": "∇",
    "position": "λ",
    "nav": "≈",
    "technical": "m:sharp",
    "projection": "ε",
    "cycles": "m:fClef",
    "now": "ω",
    "window": "∞",
    "regime": "Δ",
    "shape": "∫",
    "setup": "Π",
    "drift": "θ",
    "target": "Ω",
    "cone": "∂",
    "dist": "m:gClef",
    "answer": "Π",
    "garch": "σ",
    "leverage": "m:flat",
    "size": "√",
    "risk": "ω",
    "advice": "m:segno",
    "pit": "Φ",
    "chart": "m:natural",
    "data": "∈",
    "train": "∂",
    "checks": "∀",
    "h1": "ε",
    "h5": "δ",
    "h20": "Ω",
}
_TINTS = ("#A5D3F8", "#CDB9F0", "#AFC9FC", "#F0B9DD")


def _corner(name: str, tint: str) -> str:
    size = 100 * min(1, 100 / nt.size_of(name, 100)[0])
    art = motif(name, size, 48, 46, -10)
    return _uri(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 104">'
        f'<g color="{tint}" fill="{tint}">{art}</g></svg>'
    )


def _uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode("ascii")


# motion lives inside the picture, and every frame without it is complete
_MOTION = (
    "<style>.cx-note-up{animation:p 5.4s ease-in-out calc(1.4s + var(--i)*.2s) infinite}"
    "@keyframes p{0%,12%,to{transform:translateY(0)}5%{transform:translateY(-7px)}}"
    "@media (prefers-reduced-motion:reduce){.cx-note-up{animation:none}}</style>"
)


def _picture(cls: str, w: float, h: float, top: float, body: str, label: str = "") -> str:
    """A drawing as a CSS background: Streamlit strips inline SVG from its HTML."""
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {top} {w} {h}">{_MOTION}{body}</svg>'
    said = f'role="img" aria-label="{label}"' if label else 'aria-hidden="true"'
    return (
        f'<div class="{cls}" {said} style="aspect-ratio:{w}/{h};'
        f'background:center/contain no-repeat url({_uri(svg)})"></div>'
    )


def _icon(name: str, colour: str) -> str:
    size = 86 * min(1, 94 / nt.size_of(name, 86)[0])
    art = motif(name, size, 50, 50)
    return _uri(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        f'<g color="{colour}" fill="{colour}">{art}</g></svg>'
    )


def _cluster() -> str:
    """The drawings floating over the overview's staff."""
    items = (
        ("Σ", 44, 32, 34, -10, BLUE),
        ("beam", 46, 84, 28, 8, PINK),
        ("tree", 50, 136, 36, 5, "#2F86CF"),
        ("∫_{a}^{b}", 25, 188, 32, 6, NAVY),
        ("ε", 28, 30, 86, 8, "#7A35C0"),
        ("Θ(n)", 20, 80, 70, -6, NAVY),
        ("m:sharp", 30, 64, 102, 8, "#2F86CF"),
        ("ω", 27, 116, 88, -6, AMBER),
        ("O(1)", 16, 160, 82, 8, PINK),
        ("\\f{∂f}{∂x}", 19, 206, 80, 4, BLUE),
        ("∞", 18, 158, 108, -6, "#7A35C0"),
    )
    return "".join(
        f'<g class="cx-note-up" style="--i:{i * 3 % 11}" color="{c}" fill="{c}">{motif(what, size, x, y, turn)}</g>'
        for i, (what, size, x, y, turn, c) in enumerate(items)
    )


@lru_cache(maxsize=1)
def stylesheet() -> str:
    """The menu symbols and the drawings in the cards' corners, as CSS."""
    rules = []
    nav = '.st-key-cx_nav [role="radiogroup"] > *:nth-child(%d)'
    for i, (symbol, _) in enumerate(SIGNS.values(), 1):
        row = nav % i
        rules.append(f"{row}::after{{background-image:url({_icon(symbol, BLUE)})}}")
        rules.append(
            f"{row}:has(input:checked)::after{{background-image:url({_icon(symbol, '#FFFFFF')})}}"
        )
    for i, (key, symbol) in enumerate(CARD_SIGNS.items()):
        rules.append(
            f".st-key-card_{key}::before{{background-image:url({_corner(symbol, _TINTS[i % len(_TINTS)])})}}"
        )
    return "".join(rules)


def _wave(x: float, line: int, w: float, gap: float, top: float, amp: float) -> float:
    return top + line * gap + amp * math.sin(2 * math.pi * x / w + 0.6)


def banner(section: str) -> str:
    """Header art: a staff drifting past the screen's own symbol."""
    w, h, gap, top, amp = 360, 132, 10.5, 50, 9
    lines = "".join(
        '<path class="cx-line" d="M'
        + "L".join(f"{x} {_wave(x, k, w, gap, top, amp):.1f}" for x in range(0, w + 1, 12))
        + '"/>'
        for k in range(5)
    )
    rnd = random.Random(section)
    notes = []
    for j, x in enumerate((148, 182, 224, 258, 290, 334)):
        step = rnd.randrange(8)
        y = _wave(x, 0, w, gap, top, amp) + step * gap / 2
        kind = rnd.choice(("quarter", "n8", "half", "n16", "quarter", "n8"))
        colour = PINK if j % 3 == 1 else NAVY
        art = sign(kind + ("Up" if step >= 4 else "Down"), gap, x - 6, y)
        if j % 3 == 2:
            art += sign(rnd.choice(("sharp", "flat", "natural")), gap, x - 19, y)
        notes.append(
            f'<g class="cx-note-up" style="--i:{j}" color="{colour}" fill="{colour}">{art}</g>'
        )
    symbol, words = SIGNS.get(section, SIGNS["סקירה"])
    wide = nt.size_of(symbol, 112)[0]
    big = motif(symbol, 112 * min(1, 112 / wide), 62, 68, -6)
    text, tw = formula(words, 17)
    return _picture(
        "cx-banner",
        w,
        h - 2,
        2,
        f'<g fill="none" stroke="{NAVY}" stroke-width="1" opacity=".5">{lines}</g>'
        f'<g class="cx-sign" color="{BLUE}" fill="{BLUE}">{big}</g>{"".join(notes)}'
        f'<g fill="{NAVY}" transform="translate({w - tw - 10:.0f} 26)">{text}</g>',
    )


# how each screen makes its entrance (ui/styles/moves.css). Only the artwork
# moves: titles and figures are in place from the first frame
MOVES: dict[str, str] = {
    "טרמינל מסחר": "digital-zoom",
    "מחזור ביטקוין → MSTR": "orbit",
    "תחזית הסתברותית": "studio",
    "Monte Carlo": "green-screen",
    "מחשבון הסתברויות": "crop-zoom",
    "אבחון סטטיסטי": "b-roll",
    "מבנים מתמטיים": "paper",
    "ראיות Walk-Forward": "sharp-zoom",
    "סיכון ומינוף": "frame-break",
    "העוזר CARN": "chat",
    "הגדרות": "liquid",
}


def stage(section: str) -> str:
    """The header art of a screen inside its entrance."""
    move = MOVES.get(section, "sharp-zoom")
    return (
        f'<div class="cx-stage fx-{move}" aria-hidden="true">{banner(section)}{"<i></i>" * 6}</div>'
    )


def cover(issue: str) -> str:
    """The overview opens like the cover of a magazine."""
    letters = "".join(f"<span>{c}</span>" for c in "CARN-X")
    return (
        f'<div class="cx-cover" aria-hidden="true"><b dir="ltr">{letters}</b>'
        f'<p><span dir="ltr">MSTR × BITCOIN</span><span>גיליון {issue}</span></p></div>'
    )


@lru_cache(maxsize=16)
def finale(section: str) -> str:
    """The foot of every screen: the whole Greek alphabet, two equations that
    change from screen to screen, and a line of music signs."""
    hand = list(SIGNS).index(section) if section in SIGNS else 0
    w, h = 360, 318
    inks = (NAVY, BLUE, "#7A35C0", PINK)
    out = []
    for i, (big, small) in enumerate(zip(nt.GREEK, nt.GREEK_SMALL, strict=True)):
        x, y = 24 + (i % 8) * 44.5, 24 + (i // 8) * 40
        text, tw = formula(big + small, 23)
        out.append(
            f'<g fill="{inks[i % 4]}" transform="translate({x - tw / 2:.1f} {y + 8})">{text}</g>'
        )
    for k, pool in enumerate((nt.INTEGRALS, nt.PARTIALS)):
        what = pool[hand % len(pool)]
        size = min(21.0, 21 * (w - 24) / nt.size_of(what, 21)[0])
        out.append(f'<g fill="{(BLUE, PINK)[k]}">{motif(what, size, w / 2, 152 + k * 50)}</g>')
    top, gap = 254, 9
    out.append(
        f'<path fill="none" stroke="{NAVY}" stroke-opacity=".45" d="'
        + "".join(f"M8 {top + i * gap}H{w - 8}" for i in range(5))
        + '"/>'
    )
    out.append(f'<g fill="{NAVY}">{sign("gClef", gap, 14, top + 3 * gap)}</g>')
    signs = nt.ENGRAVED[1:]
    for i in range(7):
        what = signs[(hand * 7 + i) % len(signs)]
        size = 34 * min(1, 36 / nt.size_of(what, 34)[0])
        out.append(f'<g fill="{inks[i % 4]}">{motif(what, size, 72 + i * 43, top + 2 * gap)}</g>')
    return _picture("cx-finale", w, h, 0, "".join(out), "אלפבית יווני, אינטגרלים וסימני תווים")


def melody(closes: Sequence[float], *, label: str = "") -> str:
    """The overview's hero: monthly closes as notes, then the lines open up.

    Pitch is the close itself, on a linear scale from the lowest month to the
    highest. A note is blue when the month closed higher than the one before.
    """
    vals = [float(v) for v in closes if v == v]
    w, h, gap, base = 360, 214, 11, 178  # base: the bottom line
    top = base - 4 * gap
    lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
    x0, x1, xf, xe = 47, 200, 212, 290
    lines, ends = [], []
    # how high each line has climbed at the right edge, top line first
    rise = {0: 126, 1: 84, 2: 50, 3: 20, 4: 0}
    shape = {
        0: lambda t: t * t,
        1: lambda t: t * math.log1p(6 * t) / math.log(7),
        2: lambda t: t,
        3: lambda t: math.log1p(9 * t) / math.log(10),
        4: lambda t: 0.0,
    }
    for k in range(5):
        y = top + k * gap
        pts = [f"6 {y}", f"{xf} {y}"]
        for s in range(1, 25):
            t = s / 24
            pts.append(f"{xf + (xe - xf) * t:.1f} {y - rise[k] * shape[k](t):.1f}")
        colour = (PINK, "#8A3FC4", BLUE, "#1583C7", NAVY)[k]
        lines.append(f'<path stroke="{colour}" d="M{"L".join(pts)}"/>')
        text, tw = formula(GROWTH[k], 12.5)
        ends.append(
            f'<g fill="{colour}" transform="translate({xe + 5} {y - rise[k] + 4:.1f})">{text}</g>'
        )
    notes = []
    for j, v in enumerate(vals):
        x = x0 + (x1 - x0) * (j / max(1, len(vals) - 1))
        step = 0.0 if hi <= lo else (v - lo) / (hi - lo)
        y = base + gap / 2 - step * 5 * gap  # from just under the staff to just over it
        colour = BLUE if j == 0 or v >= vals[j - 1] else PINK
        notes.append(
            f'<g class="cx-note-up" style="--i:{j}" color="{colour}" fill="{colour}">'
            f"{sign('quarterUp' if step < 0.5 else 'quarterDown', gap * 0.88, x - 6, y)}</g>"
        )
    clef = f'<g fill="{NAVY}">{sign("gClef", gap, 8, top + 3 * gap)}</g>'
    return _picture(
        "cx-melody",
        w,
        h,
        0,
        f'<g fill="none" stroke-width="1.5" stroke-linecap="round">{"".join(lines)}</g>'
        f"{clef}{_cluster()}{''.join(notes)}{''.join(ends)}",
        label,
    )
