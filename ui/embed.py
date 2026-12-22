"""The logo and the font, carried inside the stylesheet itself.

They used to be separate files behind Streamlit's static route. When a phone or
the host does not deliver those, Safari draws a blue question mark in place of
the logo, and Hebrew falls to whatever font is left. Embedded in the CSS there
is nothing to fetch, so nothing can go missing. As CSS backgrounds the pictures
also sit on a drawn coin (styles/shell.css), so even a device that refuses
images shows a clean mark and never a broken-image icon.

The fonts are plain single-weight files, not a variable font: without variation
support a variable file shows its default weight only (Assistant, used before,
defaults to ExtraLight, which is why the Hebrew looked so thin).
"""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).parent / "assets"


def _data(name: str, mime: str) -> str:
    raw = base64.b64encode((_DIR / name).read_bytes()).decode("ascii")
    return f"data:{mime};base64,{raw}"


@lru_cache(maxsize=1)
def font_faces() -> str:
    """``@font-face`` rules for Heebo, regular and bold."""
    return "".join(
        f"@font-face{{font-family:Heebo;font-weight:{weights};font-display:swap;"
        f'src:url("{_data(name, "font/ttf")}") format("truetype")}}'
        for name, weights in (("Heebo-Regular.ttf", "100 500"), ("Heebo-Bold.ttf", "600 900"))
    )


@lru_cache(maxsize=1)
def pictures() -> str:
    """CSS variables holding the logo and the coin."""
    return (
        f':root{{--logo:url("{_data("logo.jpg", "image/jpeg")}");'
        f'--coin:url("{_data("hub.jpg", "image/jpeg")}")}}'
    )
