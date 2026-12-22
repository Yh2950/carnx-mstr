"""Design tokens: the single place a colour is defined.

``styles/tokens.css`` holds the same values as CSS variables, and
``test_ui.py`` fails when the two drift apart.
"""

from __future__ import annotations

GROUND = "#F6F8FB"
SURFACE = "#FFFFFF"
SUNK = "#EEF2F8"
LINE = "#DFE5EE"

INK = "#101828"  # headings, values
INK_2 = "#3D4A5F"  # body text
INK_3 = "#5B677A"  # labels, notes (still > 5:1 on white)

ACCENT = "#2A5BD7"
ACCENT_DEEP = "#1E47A8"
ACCENT_WASH = "#EAF0FD"

UP = "#0A7A52"
DOWN = "#C2352D"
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
