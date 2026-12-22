"""Right-to-left text that keeps numbers and formulas readable.

A Hebrew paragraph reorders the neutral characters around Latin text and
numbers: ``-20%`` is drawn as ``20%-`` and a closing bracket jumps to the wrong
side. :func:`bidi` wraps each non-Hebrew run in Unicode isolates (LRI ... PDI),
so the run is laid out left to right as one unit and the sentence around it
stays right to left. It works on plain text and on light markdown.
"""

from __future__ import annotations

import re

LRI, PDI = "\u2066", "\u2069"

_HEB = r"\u0590-\u05FF"
_SPLIT = re.compile(rf"([{_HEB}]+(?:['\"׳״][{_HEB}]+)*['׳]?)")
_SEP = re.compile(r"(\s+[·|—–]\s+|\n+|[,.;:]\s+)")
_CORE = re.compile(r"[A-Za-z0-9\u0370-\u03FF]")
_EDGE = " \t\n.,:;!?*_`\"'·—–|="
_PAIR = {")": "(", "]": "["}


def _open_brackets(run: str) -> list[int]:
    """Positions of brackets whose partner is outside ``run``."""
    stack: list[int] = []
    loose: list[int] = []
    for i, ch in enumerate(run):
        if ch in "([":
            stack.append(i)
        elif ch in _PAIR:
            if stack and run[stack[-1]] == _PAIR[ch]:
                stack.pop()
            else:
                loose.append(i)
    return sorted(stack + loose)


def _isolate(run: str) -> str:
    """Wrap ``run``, leaving its outer spaces and punctuation outside."""
    if not _CORE.search(run):
        return run
    start, end = 0, len(run)
    while run[start] in _EDGE:
        start += 1
    while run[end - 1] in _EDGE or run[end - 1] in "-־":
        end -= 1
    return f"{run[:start]}{LRI}{run[start:end]}{PDI}{run[end:]}"


def _wrap(run: str, after_hebrew: bool) -> str:
    """Isolate the Latin / numeric parts of one non-Hebrew run."""
    if not _CORE.search(run) or LRI in run:
        return run
    head = ""
    # "ל-35%": a hyphen glued to a Hebrew letter belongs to the Hebrew word
    if after_hebrew and run[0] in "-־":
        head, run = run[0], run[1:]
    out, prev = [head], 0
    for i in _open_brackets(run):
        out += [_isolate(run[prev:i]) if i > prev else "", run[i]]
        prev = i + 1
    if prev < len(run):
        out.append(_isolate(run[prev:]))
    return "".join(out)


def bidi(text: object) -> str:
    """Return ``text`` with every Latin / numeric run isolated."""
    s = str(text)
    if not s or not re.search(rf"[{_HEB}]", s):
        return f"{LRI}{s}{PDI}" if _CORE.search(s) and LRI not in s else s
    out: list[str] = []
    after = False
    for i, part in enumerate(_SPLIT.split(s)):
        if i % 2:  # a Hebrew word
            out.append(part)
            after = True
            continue
        for j, piece in enumerate(_SEP.split(part)):
            if j % 2:
                out.append(piece)
                after = False
            elif piece:
                out.append(_wrap(piece, after))
        after = False
    return "".join(out)


def rtl(text: str) -> str:
    """Hebrew text for a canvas chart, where CSS direction does not reach."""
    return f"\u202b{bidi(text)}\u202c" if re.search(rf"[{_HEB}]", str(text)) else str(text)
