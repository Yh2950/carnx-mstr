"""
CARN-X  --  interface checks (no network, no model, runs in a second)
====================================================================
    python test_ui.py

* the CSS variables and ui/tokens.py hold the same colours;
* text colours pass WCAG AA on the surfaces they are used on;
* mixed Hebrew / number / formula text keeps its order;
* every English note the engines can return has Hebrew wording.
"""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

from ui import tokens as T
from ui.bidi import LRI, PDI, bidi
from ui.embed import font_faces, pictures
from ui.translate import he

ROOT = Path(__file__).parent
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'✓' if ok else '✗'} {name}{'' if ok else '  -> ' + detail}")
    if not ok:
        FAILS.append(name)


def _lum(h: str) -> float:
    v = [int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a: str, b: str) -> float:
    hi, lo = sorted((_lum(a), _lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


css = (ROOT / "ui/styles/tokens.css").read_text(encoding="utf-8")
var = dict(re.findall(r"--([\w-]+):\s*(#[0-9A-Fa-f]{6})", css))
for css_name, value in {
    "ground": T.GROUND,
    "surface": T.SURFACE,
    "sunk": T.SUNK,
    "line": T.LINE,
    "ink": T.INK,
    "ink-2": T.INK_2,
    "ink-3": T.INK_3,
    "accent": T.ACCENT,
    "accent-deep": T.ACCENT_DEEP,
    "accent-wash": T.ACCENT_WASH,
    "up": T.UP,
    "down": T.DOWN,
    "warn": T.WARN,
}.items():
    check(f"token --{css_name}", var.get(css_name) == value, f"{var.get(css_name)} != {value}")

for fg in ("ink", "ink-2", "ink-3", "up", "down", "accent-deep"):
    for bg in ("ground", "surface", "sunk"):
        c = contrast(var[fg], var[bg])
        check(f"contrast {fg} on {bg} {c:.1f}", c >= 4.5)
for bg in ("good-wash", "warn-wash", "bad-wash", "accent-wash"):
    check(f"contrast ink on {bg}", contrast(var["ink"], var[bg]) >= 4.5)
check("contrast white on accent", contrast("#FFFFFF", var["accent"]) >= 4.5)


sheet = (
    font_faces()
    + pictures()
    + "".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "ui/styles").glob("*.css")))
)
check("logo and coin embedded", sheet.count("data:image/jpeg;base64,") == 2)
check("fonts embedded", sheet.count("data:font/ttf;base64,") == 2)
check("no picture or font is fetched", not re.search(r"url\(\s*(?![\"']?data:)", sheet))
for f in ("ui/shell.py", "screens/assistant.py", "ui/components.py"):
    check(f"no <img> in {f}", "<img" not in (ROOT / f).read_text(encoding="utf-8"))
for f in ("Heebo-Regular.ttf", "Heebo-Bold.ttf"):
    check(f"{f} is not a variable font", b"fvar" not in (ROOT / "ui/assets" / f).read_bytes()[:400])


def shown(s: str) -> str:
    return bidi(s).replace(LRI, "[").replace(PDI, "]")


for src, want in {
    "ירידה של -12.5% (20 ימים)": "ירידה של [-12.5%] ([20] ימים)",
    "חצי-Kelly חסום ל-±35%.": "חצי-[Kelly] חסום ל-[±35%].",
    "b = 1.12 (q75 5.1% מול q25 4.5%)": "[b = 1.12] ([q75 5.1%] מול [q25 4.5%])",
    "S₀ = $308.12 · יעד $339 (+10.0%)": "[S₀ = $308.12] · יעד [$339 (+10.0%)]",
    "-20%": "[-20%]",
    "מינוף (קו = תקרה)": "מינוף (קו = תקרה)",
}.items():
    check(f"bidi {src!r}", shown(src) == want, shown(src))

NOTES = [
    "Leverage 1.25x recommended (ceiling 1.80x, confidence 61.0%).",
    "No meaningful leverage recommended — near 1.0x (low confidence or elevated risk).",
    "Extreme-event severity 0.62 is compressing the leverage ceiling.",
    "NAV premium at an extreme regime — leverage ceiling reduced for mNAV-compression risk.",
    "⚠ Margin-call distance only 12.0% — thin buffer.",
    "macro risk score +0.35 (risk-on)",
    "macro risk score -0.35 (risk-off)",
    "macro risk score +0.05 (neutral)",
    "VIX elevated (z=+1.4) → risk-off",
    "VIX subdued (z=-0.9) → risk-on",
    "USD strengthening (+2.4% / 3m) → headwind",
    "USD weakening (-2.4% / 3m) → tailwind",
    "10y yield +0.52 pts / 3m → tighter liquidity",
    "10y yield -0.52 pts / 3m → easier liquidity",
    "S&P above its 200d mean (+6.1%)",
    "S&P below its 200d mean (-6.1%)",
    "3 cycles · amp ratio vs template 0.31 · blend w_current=0.60 · macro drift +0.04/yr, band ×1.00",
    "3 cycles · amp ratio vs template 0.31 · blend w_current=0.60",
    "floor is ~5 downward lattice steps of size sigma=0.0421; C_10 = 16,796 counts the "
    "strictly-non-negative Dyck paths of length 20.",
    "|lambda|<1: the mode decays (mean-reversion); |lambda|~1: persistent; |lambda|>1: "
    "locally explosive. arg(lambda) gives an oscillation period in trading days.",
    "a slice at t = h is the model-free forward density of the h-day log-return; the peak's "
    "spread grows like sqrt(t) (diffusion).",
    "the ODE skeleton is exponential growth at the drift rate; the SDE adds sigma dW (everyday "
    "noise) and rare Poisson jumps.",
    "Wald-Wolfowitz tests whether the up/down sequence is more streaky (or more alternating) "
    "than fair coin flips.",
    "too few pivots to test",
    "too few clean retracements to test",
    "retracements cluster near Fibonacci levels beyond chance (p<0.05)",
    "no clustering beyond chance -- consistent with the levels having no special predictive role",
    "egg-drop: 5 probe trades bracket a 40% band to 2%; staircase: 10,946 distinct up/down "
    "day-paths over 20 days collapse onto 21 recombined price levels (the same 2^h -> h+1 "
    "reduction the CRR tree uses).",
    "bear",
    "accumulation",
    "expansion",
    "fair_value",
]
for n in NOTES:
    check(f"hebrew: {n[:44]}", bool(re.search("[א-ת]", he(n))), he(n)[:60])

# --- the artwork: valid drawings, a sign for every screen, nothing overlapping
from xml.dom import minidom  # noqa: E402

from ui import notation, scene  # noqa: E402
from ui.shell import SECTIONS  # noqa: E402

check("artwork: a sign for every screen", list(scene.SIGNS) == list(SECTIONS))
_shown: set[str] = set()
for _i, _name in enumerate(SECTIONS):
    for _layer, svg in scene._wallpaper(_name).items():
        minidom.parseString(svg)
    _shown |= {m[0] for items in scene._pack(_i).values() for m in items}
check("artwork: the sky of every screen is a valid picture", True)
_all = {
    *notation.LETTERS, *notation.SYMBOLS, *notation.ASYMPTOTIC, *notation.INTEGRALS,
    *notation.PARTIALS, *notation.THEOREMS, *notation.SCORE, *notation.DOODLES,
}  # fmt: skip
check(f"artwork: the screens show the whole repertoire {_all - _shown or ''}", _all <= _shown)
check("artwork: the Greek alphabet is complete", len(set(notation.LETTERS)) == 48)
_pics = [scene.banner(n) for n in SECTIONS] + [
    scene.melody([3, 1, 2]),
    scene.melody([5, 5]),
    scene.melody([]),
    *(scene.finale(n) for n in SECTIONS),
]
for _p in _pics:
    minidom.parseString(base64.b64decode(re.search(r"base64,([^)]+)\)", _p).group(1)))
check("artwork: headers and melody are valid pictures", True)
check("artwork: names every growth rate", len(scene.GROWTH) == 5)

# the wheel under the logo, and the entrance of each screen
from ui import dial  # noqa: E402

_css = "".join(p.read_text("utf-8") for p in (ROOT / "ui" / "styles").glob("*.css"))
check("wheel: a label and a line for every screen", list(dial.WORDS) == list(SECTIONS))
for _svg in re.findall(r"base64,([^)]+)\)", dial.stylesheet()):
    minidom.parseString(base64.b64decode(_svg))
check("wheel: its drawings are valid pictures", True)
_js = base64.b64decode(re.search(r'atob\("([^"]+)"', dial._script()).group(1)).decode("ascii")
check("wheel: the script carries every screen", _js.count('"label"') == len(SECTIONS))
check(
    "wheel: everything the script draws has a style",
    not (_lost := {c for c in re.findall(r"cxd-[a-z]+", _js) if f".{c}" not in _css}
         - {"cxd-m", "cxd-s", "cxd-seen", "cxd-here"}),
    str(_lost),
)  # fmt: skip
check(
    "entrances: every screen has one, and it is drawn",
    set(scene.MOVES) == set(SECTIONS) - {"סקירה"}
    and all(f".fx-{m} " in _css for m in scene.MOVES.values()),
)

_man = json.loads((ROOT / "static" / "manifest.webmanifest").read_text("utf-8"))
check("icon: opens the app on its own", _man["start_url"] == "/?embed=true" and _man["scope"] == "/")
check(
    "icon: its pictures are where the manifest says",
    all((ROOT / "static" / i["src"]).is_file() for i in _man["icons"]),
)

print()
if FAILS:
    print(f"UI CHECKS: {len(FAILS)} FAILED")
    sys.exit(1)
print("UI CHECKS: ALL GREEN")
