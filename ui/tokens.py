"""Design tokens: the single place a colour is defined.

``styles/tokens.css`` holds the same values as CSS variables, and
``test_ui.py`` fails when the two drift apart.
"""

from __future__ import annotations

GROUND = "#CFEBFD"
SURFACE = "#FFFFFF"
SUNK = "#E6F2FC"
LINE = "#C5DDF1"

INK = "#0B2A55"  # headings, values
INK_2 = "#284468"  # body text
INK_3 = "#48607F"  # labels, notes (still > 5:1 on white)

ACCENT = "#1F62F2"
ACCENT_DEEP = "#1546B8"
ACCENT_WASH = "#E3EEFF"

UP = "#076B47"
DOWN = "#B32A23"
WARN = "#9A5B00"

# data series -- colour follows the entity, on every screen
MSTR = ACCENT
BTC = "#E07A1F"
VIOLET = "#8A4FD3"
MAGENTA = "#C43D7A"
CATEGORICAL = [MSTR, BTC, VIOLET, MAGENTA]

# magnitude (one hue, light to dark) and polarity (two hues, grey middle)
SEQUENTIAL = ["#EAF1FE", "#B9CFF8", "#7FA6F0", "#3F74DE", "#1E47A8"]
DIVERGING = [DOWN, "#E9ECF1", ACCENT]

FONT = "Heebo, system-ui, -apple-system, 'Segoe UI', Arial, sans-serif"
