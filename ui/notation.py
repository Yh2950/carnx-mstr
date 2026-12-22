"""Notation as shapes: formulas, music engraving and small diagrams.

Everything here is SVG paths, so nothing depends on a font being loaded (iOS
Lockdown Mode refuses web fonts). The mathematics is set from outlines of the
KaTeX fonts (MIT licence, assets/glyphs.json), the music from outlines of
Bravura (SIL Open Font License, assets/music.json and Bravura-OFL.txt).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

_ASSETS = Path(__file__).parent / "assets"
_GLYPHS = json.loads((_ASSETS / "glyphs.json").read_text("utf-8"))
_MUSIC = json.loads((_ASSETS / "music.json").read_text("utf-8"))

# --------------------------------------------------------------------------- #
# formulas
# --------------------------------------------------------------------------- #
_REL = "=<>≤≥≈≡≅→⇒⇔↦∈⊂⊆+−∼∩∪∝"
_BIG = "∑∏∐⋃⋂⨁⨂"  # limits go beside these, as in running text
# Greek capitals that look like Latin ones are drawn with the Latin outline
_TWINS = str.maketrans("ΑΒΕΖΗΙΚΜΝΟΡΤΧ", "ABEZHIKMNOPTX")
GREEK = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
GREEK_SMALL = "αβγδεζηθικλμνξοπρστυφχψω"


def _glyph(ch: str, roman: bool = False):
    if ch in GREEK:
        ch, roman = ch.translate(_TWINS), True
    order = "rdia" if roman or ch in "0123456789()O" + _REL else "idra"
    for face in order:
        if ch in _GLYPHS[face]:
            return _GLYPHS[face][ch]
    raise KeyError(f"no outline for {ch!r}; add it to assets/glyphs.json")


def _tokens(src: str) -> list[tuple[str, list[str]]]:
    """Split a formula into (command, arguments) pairs; groups may nest."""
    out, i = [], 0
    arity = {"^": 1, "_": 1, "\\f": 2, "\\s": 1, "\\r": 1, "\\b": 1, "\\v": 1, "\\o": 0}
    while i < len(src):
        word = next((w for w in ("log", "lim", "sin", "ln") if src.startswith(w, i)), "")
        if word:
            out.append(("\\r", [word]))
            i += len(word)
            continue
        cmd = src[i : i + 2] if src[i] == "\\" else src[i]
        i += len(cmd)
        args = []
        for _ in range(arity.get(cmd, 0)):
            depth, start = 1, i + 1
            i += 1
            while depth:
                depth += {"{": 1, "}": -1}.get(src[i], 0)
                i += 1
            args.append(src[start : i - 1])
        out.append((cmd, args))
    return out


@lru_cache(maxsize=1024)
def typeset(src: str, size: float) -> tuple[str, float, float, float]:
    """Paths of ``src`` from the origin, its width, and its reach up and down.

    Letters are italic. ``^{}`` and ``_{}`` raise and lower (stacked when they
    follow each other), ``\\f{a}{b}`` is a fraction, ``\\s{}`` a square root,
    ``\\r{}`` upright text, ``\\b{}`` blackboard bold, ``\\v{}`` a bold vector and ``\\o`` little o.
    """
    k, out, pen, up, down = size / 1000, [], 0.0, size * 0.72, size * 0.12

    def put(part: str, dx: float, dy: float) -> None:
        out.append(f'<g transform="translate({dx:.1f} {dy:.1f})">{part}</g>')

    def draw(face, dx: float = 0, dy: float = 0) -> None:
        out.append(
            f'<path transform="translate({pen + dx:.1f} {dy:.1f}) scale({k:.4f})" d="{face[1]}"/>'
        )

    toks, last, script = _tokens(src), "", None
    for cmd, args in toks:
        if cmd in "^_":
            part, w, u, d = typeset(args[0], round(size * 0.7, 2))
            if last and last in "∫∬∭∮":  # limits sit at the ends of the slanted sign
                dx, dy = (0.4, -0.98) if cmd == "^" else (-0.04, 0.84)
            elif last and last in _BIG:
                dx, dy = (0.04, -1.0) if cmd == "^" else (0.04, 0.5)
            else:
                dx, dy = (0.02, -0.38) if cmd == "^" else (0, 0.2)
            dx, dy = dx * size, dy * size
            base = script[0] if script else pen  # the second script goes under the first
            put(part, base + dx, dy)
            end = base + dx + w + size * 0.05
            pen = max(pen, end)
            script = (base,)
            up, down = max(up, u - dy), max(down, d + dy)
            continue
        if script is None and last and last in "∫∬∭∮":
            pen += size * 0.3
        script, last = None, cmd
        if cmd == " ":
            pen += size * 0.18
        elif cmd == "\\f":
            (a, wa, ua, da), (b, wb, ub, db) = (typeset(t, round(size * 0.82, 2)) for t in args)
            w = max(wa, wb) + size * 0.12
            ya, yb = -size * 0.36 - da, size * -0.12 + ub
            put(a, pen + (w - wa) / 2, ya)
            put(b, pen + (w - wb) / 2, yb)
            out.append(
                f'<path d="M{pen:.1f} {-size * 0.27:.1f}h{w:.1f}v{size * 0.05:.2f}h{-w:.1f}z"/>'
            )
            pen += w + size * 0.08
            up, down = max(up, ua - ya), max(down, yb + db)
        elif cmd == "\\s":
            part, w, _, d = typeset(args[0], size)
            root = _GLYPHS["r"]["√"]
            draw(root)
            x = pen + root[0] * k
            out.append(
                f'<path d="M{x - size * 0.02:.1f} {-size * 0.8:.1f}h{w + size * 0.08:.1f}v{size * 0.05:.2f}h{-w - size * 0.08:.1f}z"/>'
            )
            put(part, x, 0)
            pen = x + w + size * 0.12
            up, down = max(up, size * 0.84), max(down, d, size * 0.2)
        elif cmd in ("\\r", "\\b", "\\v", "\\o"):
            for ch in args[0] if args else "o":
                own = {"\\b": "a", "\\v": "b"}.get(cmd)
                face = _GLYPHS[own][ch] if own else _glyph(ch, cmd == "\\r")
                draw(face)
                pen += face[0] * k
        else:
            face = _glyph(cmd)
            pad = size * 0.2 if cmd in _REL else 0
            draw(face, pad)
            pen += face[0] * k + 2 * pad
            if cmd in "∫∬∭∮" + _BIG or cmd in "()[]":
                up, down = max(up, face[2][3] * k), max(down, -face[2][1] * k)
    return "".join(out), pen, up, down


def formula(src: str, size: float) -> tuple[str, float]:
    """The paths of a formula, baseline at the origin, and their width."""
    return typeset(src, size)[:2]


# --------------------------------------------------------------------------- #
# music. In Bravura one em is four staff spaces, and a note's origin is its head
# --------------------------------------------------------------------------- #
def sign(name: str, space: float, x: float = 0, y: float = 0) -> str:
    """One engraved sign, for a staff whose lines are ``space`` apart."""
    return (
        f'<path transform="translate({x:.1f} {y:.1f}) scale({space / 250:.4f})" '
        f'd="{_MUSIC[name][1]}"/>'
    )


def _row(*parts: tuple[str, float, float]) -> str:
    """Several signs side by side, in units of staff spaces, inside a 100 box."""
    return "".join(sign(n, 17, 50 + x * 17, 50 + y * 17) for n, x, y in parts)


_PEN = 'fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round"'


def _beamed(beams: int, xs: Sequence[float], extra: str = "", rise: float = 8) -> str:
    """Notes joined by beams, climbing to the right."""
    span = xs[-1] - xs[0]
    out = []
    for x in xs:
        dy = -rise * (x - xs[0]) / span
        out.append(sign("head", 17, x, 80 + dy))
        out.append(f'<path d="M{x + 18.6:.1f} {79 + dy:.1f}V{22 + dy:.1f}h2V{77 + dy:.1f}z"/>')
    a, b = xs[0] + 18.6, xs[-1] + 20.6
    for i in range(beams):
        y = 22 + i * 12.5
        out.append(f'<path d="M{a:.1f} {y}L{b:.1f} {y - rise:.1f}v8.5L{a:.1f} {y + 8.5}z"/>')
    return "".join(out) + extra


def _under(mark: str, note: str = "quarterDown", dx: float = 0) -> str:
    """A note that hangs down, with a mark above its head."""
    return sign(note, 13, 40, 48) + sign(mark, 13, 40 + dx, 26)


def _metre(top: str, low: str) -> str:
    return _row(*((f"t{d}", i * 1.8 - len(top) * 0.9, -1.05) for i, d in enumerate(top))) + _row(
        *((f"t{d}", i * 1.8 - len(low) * 0.9, 1.05) for i, d in enumerate(low))
    )


_LEDGER = '<path fill="none" stroke="currentColor" stroke-width="3" d="M14 50H86"/>'
_SCORE_LINES = '<path fill="none" stroke="currentColor" stroke-width="2" d="M2 30H98M2 40H98M2 50H98M2 60H98M2 70H98"/>'

# music that takes more than one sign, in a 100 x 100 box, in currentColor
MUSIC: dict[str, str] = {
    "beam": _beamed(1, (16, 62)),
    "sixteenth": _beamed(2, (16, 62)),
    "thirty-second": _beamed(3, (16, 62)),
    "beam-three": _beamed(1, (4, 38, 72)),
    "triplet": _beamed(1, (4, 38, 72), sign("tuplet3", 17, 50, 12)),
    "four": _beamed(2, (0, 26, 52, 78), rise=5),
    "dotted-quarter": _row(("quarterUp", -0.8, 1.8), ("dot", 0.8, 1.8)),
    "dotted-half": _row(("halfUp", -0.8, 1.8), ("dot", 0.8, 1.8)),
    "dotted-eighth": _row(("n8Up", -1, 1.8), ("dot", 0.6, 1.8)),
    "staccato": _row(("quarterUp", -0.6, 1.2), ("staccato", -0.2, 2.6)),
    "tenuto": _row(("quarterUp", -0.6, 1.2), ("tenuto", -0.6, 2.6)),
    "accent": _row(("quarterUp", -0.6, 1.2), ("accent", -0.7, 3)),
    "marcato": _under("marcato", dx=2),
    "fermata": _under("fermata", dx=-8),
    "trill": _under("trill", "n8Down", -4),
    "tremolo": _row(("halfUp", -0.6, 1.9), ("tremolo", 0.52, -0.3)),
    "slur": sign("quarterDown", 14, 10, 32)
    + sign("quarterDown", 14, 74, 26)
    + f'<path {_PEN} stroke-width="3.4" d="M14 18C32 0 62 -4 80 12"/>',
    "tie": sign("halfDown", 14, 10, 34)
    + sign("halfDown", 14, 74, 34)
    + f'<path {_PEN} stroke-width="3.4" d="M16 20C34 6 62 6 80 20"/>',
    "chord": sign("head", 17, 34, 82)
    + sign("head", 17, 34, 65)
    + sign("head", 17, 34, 48)
    + '<path d="M52.4 81V6h2V81z"/>',
    "crescendo": f'<path {_PEN} stroke-width="3.4" d="M96 36L4 50L96 64"/>',
    "diminuendo": f'<path {_PEN} stroke-width="3.4" d="M4 36L96 50L4 64"/>',
    # whole and half rests only read as rests with the staff line they hang from
    "rest-whole": _LEDGER + sign("restWhole", 26, 36, 50),
    "rest-half": _LEDGER + sign("restHalf", 26, 36, 50),
    "rest-breve": _LEDGER + _LEDGER.replace("50", "24") + sign("restBreve", 26, 43, 50),
    "note-x": sign("headX", 17, 30, 80) + '<path d="M49 78V20h2.2V78z"/>',
    "note-diamond": sign("headDiamond", 17, 30, 80) + '<path d="M45.6 80V20h2.2V80z"/>',
    "note-triangle": sign("headTriangle", 17, 30, 80) + '<path d="M48 86V20h2.2V86z"/>',
    "4/4": _metre("4", "4"),
    "3/4": _metre("3", "4"),
    "6/8": _metre("6", "8"),
    "7/8": _metre("7", "8"),
    "12/8": _metre("12", "8"),
    "staff": _SCORE_LINES
    + sign("gClef", 10, 4, 60)
    + sign("sharp", 10, 34, 30)
    + sign("quarterUp", 10, 50, 65)
    + sign("n8Up", 10, 68, 55)
    + sign("quarterDown", 10, 84, 40),
    "bass-staff": _SCORE_LINES
    + sign("fClef", 10, 4, 40)
    + sign("flat", 10, 36, 60)
    + sign("halfUp", 10, 52, 60)
    + sign("restQuarter", 10, 70, 50)
    + sign("n16Up", 10, 80, 60),
}


_LINE = 'fill="none" stroke="currentColor" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"'


def _dots(points: Sequence[tuple[float, float]], r: float = 7) -> str:
    return "".join(f'<circle cx="{x}" cy="{y}" r="{r}"/>' for x, y in points)


# data structures, curves and instruments, also in a 100 x 100 box
DOODLES: dict[str, str] = {
    "tree": f'<path {_LINE} d="M50 16L26 46M50 16L74 46M26 46L13 78M26 46L38 78M74 46L62 78M74 46L87 78"/>'
    + _dots([(50, 16), (26, 46), (74, 46), (13, 78), (38, 78), (62, 78), (87, 78)]),
    "graph": f'<path {_LINE} d="M18 30L52 14L84 38L70 82L28 76ZM52 14L70 82M18 30L84 38M28 76L84 38"/>'
    + _dots([(18, 30), (52, 14), (84, 38), (70, 82), (28, 76)], 8),
    "list": f'<path {_LINE} d="M4 40H28V62H4ZM40 40H64V62H40ZM76 40H98V62H76ZM28 51H38M64 51H74M34 47L38 51L34 55M70 47L74 51L70 55"/>',
    "array": f'<path {_LINE} d="M6 36H94V64H6ZM28 36V64M50 36V64M72 36V64"/>'
    + _dots([(17, 50), (61, 50)], 5),
    "stack": f'<path {_LINE} d="M20 22V88H80V22M28 76H72M28 62H72M28 48H72"/>',
    "growth": f'<path {_LINE} d="M12 8V88H94M12 84H88M12 86C34 62 60 58 88 54M12 86L82 22M12 86C44 82 56 50 62 12"/>',
    "bell": f'<path {_LINE} d="M4 84H96M8 80C34 78 34 20 50 20C66 20 66 78 92 80M50 20V84"/>',
    "wave": f'<path {_LINE} d="M4 50H96M6 50C16 8 26 8 36 50C46 92 56 92 66 50C74 16 84 14 94 42"/>',
    "circle": f'<circle cx="50" cy="50" r="36" {_LINE}/><path {_LINE} d="M6 50H94M50 6V94M50 50L76 25V50"/>',
    "spiral": f'<path {_LINE} d="M52 54C52 48 60 48 60 56C60 66 44 66 42 54C40 38 60 32 72 44C86 60 74 84 50 84C22 84 10 58 18 36C26 14 56 8 76 16"/>',
    "piano": '<path d="M8 22H92V80H8ZM13 27V75H26V27ZM30 27V75H43V27ZM47 27V75H60V27ZM64 27V75H87V27Z" fill-rule="evenodd"/>'
    '<path d="M22 24H34V54H22ZM56 24H68V54H56Z"/>',
    "metronome": f'<path {_LINE} d="M36 14H64L80 88H20ZM25 66H75M50 64L74 20"/><circle cx="65" cy="36" r="7"/>',
    "fork": f'<path {_LINE} d="M34 10V42C34 62 66 62 66 42V10M50 58V90"/>',
}

SHAPES = MUSIC | DOODLES
_WIDE = {
    "list": 0.42,
    "array": 0.42,
    "crescendo": 0.36,
    "diminuendo": 0.36,
    "tie": 0.8,
    "slur": 0.86,
}


def _single(name: str):
    """The outline of a one-symbol motif, or None for a longer formula."""
    if name.startswith("m:"):
        return _MUSIC[name[2:]]
    ch = "o" if name == "\\o" else name
    return _glyph(ch) if len(ch) == 1 else None


def _fit(face, size: float) -> float:
    """Scale for one symbol: about ``size`` tall, and no wider than 1.5 times that."""
    x0, y0, x1, y1 = face[2]
    return size / max(620, y1 - y0, (x1 - x0) / 1.5)


def is_formula(name: str) -> bool:
    return name not in SHAPES and _single(name) is None


def size_of(name: str, size: float) -> tuple[float, float]:
    """Width and height a motif takes on the page."""
    if name in SHAPES:
        return size, size * _WIDE.get(name, 0.95)
    one = _single(name)
    if one:
        x0, y0, x1, y1 = one[2]
        k = _fit(one, size)
        return (x1 - x0) * k, (y1 - y0) * k
    _, w, up, down = typeset(name, round(size, 2))
    return w, up + down


def motif(name: str, size: float, x: float = 0, y: float = 0, turn: float = 0) -> str:
    """A drawing or a formula, about ``size`` tall, centred on (x, y)."""
    if name in SHAPES:
        k = size / 100
        inner = f'<g transform="scale({k:.3f}) translate(-50 -50)">{SHAPES[name]}</g>'
    elif _single(name):
        _, d, (x0, y0, x1, y1) = _single(name)  # centred on its real outline
        inner = (
            f'<path transform="scale({_fit(_single(name), size):.4f}) '
            f'translate({-(x0 + x1) / 2:.0f} {(y0 + y1) / 2:.0f})" d="{d}"/>'
        )
    else:
        body, w, up, down = typeset(name, round(size, 2))
        inner = f'<g transform="translate({-w / 2:.1f} {(up - down) / 2:.1f})">{body}</g>'
    spin = f" rotate({turn:.0f})" if turn else ""
    return f'<g transform="translate({x:.1f} {y:.1f}){spin}">{inner}</g>'


# --------------------------------------------------------------------------- #
# the repertoire
# --------------------------------------------------------------------------- #
GROWTH = ("O(n^{2})", "O(n log n)", "O(n)", "O(log n)", "O(1)")

ASYMPTOTIC = (
    *(g for g in GROWTH),
    *("O(2^{n})", "O(n!)", "O(n^{3})", "O(\\s{n})", "O(V+E)"),
    *("Θ(1)", "Θ(log n)", "Θ(n)", "Θ(n log n)", "Θ(n^{2})"),
    *("Ω(1)", "Ω(log n)", "Ω(n)", "Ω(n log n)", "Ω(2^{n})"),
    *("\\o(1)", "\\o(n)", "\\o(n^{2})", "ω(1)", "ω(n)", "ω(log n)"),
    *("T(n)=2T(n/2)+Θ(n)", "f=Θ(g)", "\\o(g)⊂O(g)", "Θ=O∩Ω"),
)

INTEGRALS = (
    "∫_{a}^{b} f(x) dx",
    "∫_{0}^{∞} e^{−x} dx=1",
    "∫_{−∞}^{∞} e^{−x^{2}} dx=\\s{π}",
    "∬_{D} f(x,y) dx dy",
    "∭_{V} ρ dV",
    "∮_{γ} f(z) dz=0",
    "∮_{C} \\v{F}⋅d\\v{r}",
    "∫ \\f{dx}{x}=ln∣x∣+C",
    "Γ(z)=∫_{0}^{∞} t^{z−1}e^{−t} dt",
    "∫_{0}^{t} σ dW_{s}",
    "∫ u dv=uv−∫ v du",
)

PARTIALS = (
    "\\f{∂f}{∂x}",
    "\\f{∂^{2}u}{∂x^{2}}",
    "\\f{∂^{2}f}{∂x∂y}",
    "\\f{∂u}{∂t}=α\\f{∂^{2}u}{∂x^{2}}",
    "\\f{∂^{2}u}{∂t^{2}}=c^{2}\\f{∂^{2}u}{∂x^{2}}",
    "\\f{∂V}{∂t}+\\f{1}{2}σ^{2}S^{2}\\f{∂^{2}V}{∂S^{2}}+rS\\f{∂V}{∂S}−rV=0",
    "∇^{2}φ=0",
    "∇×\\v{F}",
    "∇⋅\\v{F}",
    "df=\\f{∂f}{∂x}dx+\\f{∂f}{∂y}dy",
    "dS=μS dt+σS dW",
    "\\f{dy}{dx}",
)

THEOREMS = (
    "e^{iπ}+1=0",
    "∑_{n=1}^{∞} \\f{1}{n^{2}}=\\f{π^{2}}{6}",
    "∑_{k=0}^{n} x^{k}",
    "∏_{i=1}^{n} x_{i}",
    "lim_{x→0} \\f{sin x}{x}=1",
    "x=\\f{−b±\\s{b^{2}−4ac}}{2a}",
    "φ=\\f{1+\\s{5}}{2}",
    "P(A∣B)=\\f{P(A∩B)}{P(B)}",
    "a^{2}+b^{2}=c^{2}",
    "∀ε>0 ∃δ>0",
    "n→∞",
    "Δt→0",
    "x∈\\b{R}",
    "\\b{N}⊂\\b{Z}⊂\\b{Q}⊂\\b{R}⊂\\b{C}",
    "A∪B",
    "p⇒q",
    "¬(p∧q)",
    "\\s{2}",
    "⌊x⌋",
    "⌈x⌉",
    "⟨u,v⟩",
    "ℵ_{0}",
)

SYMBOLS = tuple("∫∬∭∮∂∇∞√∑∏∐∈∋∀∃∅∪∩⊂⊆⊕⊗∧∨¬≤≥≪≫≈≡≅∼∝±×÷⊥∥∠∴∵⇒⇔↦ℏℓℵℜℑ") + tuple("ϑϕϖϱςϵ")

LETTERS = tuple(GREEK + GREEK_SMALL)

_ENGRAVED = (
    "gClef gClef8 cClef fClef percClef repeatLeft repeatRight dalSegno daCapo segno coda "
    "common cut breve whole halfUp halfDown quarterUp quarterDown "
    "n8Up n8Down n16Up n16Down n32Up n32Down n64Up n64Down n128Up flat natural sharp doubleSharp "
    "doubleFlat quarterFlat quarterSharp breath caesura restQuarter "
    "rest8 rest16 rest32 rest64 rest128 dynP dynF dynPpp dynPp dynMp dynMf dynFf dynFff dynFp "
    "dynSfz trill turn turnInverted shortTrill mordent pedal pedalUp downBow upBow ottava "
    "quindicesima gGrace"
)
ENGRAVED = tuple(f"m:{n}" for n in _ENGRAVED.split())
SCORE = ENGRAVED + tuple(MUSIC)
