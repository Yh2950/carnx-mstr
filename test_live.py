"""The app with fresh data and live quotes.

The other suites run on the committed cache, so the code that only wakes up
when Yahoo answers was never executed by a test. Here Yahoo is a stand-in that
always answers: daily bars up to the last session, a price far below the
cached one, and live quotes in every market state, complete and incomplete.
Nothing is written to data_cache.

    python test_live.py                 all of it
    python test_live.py strip screens   chosen parts
"""

# ruff: noqa: I001, E402  -- the stand-in must be in place before the app is imported
from __future__ import annotations

import envcheck  # noqa: F401

import io
import json
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'✓' if ok else '✗'} {name}{'' if ok else '  ' + detail}")
    if not ok:
        FAILS.append(name)


# --- a stand-in for Yahoo -------------------------------------------------- #
PRICES = {"MSTR": 58.12, "BTC-USD": 41_250.0}  # today, far below the cached closes
ANSWERS: set[str] = set()  # when not empty, the only tickers Yahoo has bars for
QUOTE = {"extended": 57.4, "change": True, "price": True, "missing": ""}
_CACHE = pd.read_parquet(ROOT / "data_cache" / "panel.parquet")
_META = json.loads((ROOT / "data_cache" / "panel_meta.json").read_text())
_KEYS = {ticker: key for key, ticker in _META["tickers"].items()}


def _bars(ticker: str) -> pd.DataFrame:
    """The cached history, carried on to today at the new price."""
    key = _KEYS[ticker]
    names = ["open", "high", "low", "close", "volume"]
    old = _CACHE[[f"{key}_{n}" for n in names]].dropna()
    old.columns = names
    if ticker == "BTC-USD":  # trades every day, and long before the panel starts
        early = pd.date_range("2014-09-17", old.index[0] - pd.Timedelta(days=1))
        past = np.geomspace(400, old["close"].iloc[0], len(early))
        first = pd.DataFrame(dict.fromkeys(names, past), index=early)
        old = pd.concat([first, old.resample("D").ffill()])
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    step = "D" if ticker == "BTC-USD" else "B"
    days = pd.date_range(old.index[-1], today, freq=step)[1:]
    end = PRICES.get(ticker, float(old["close"].iloc[-1]) * 0.9)
    path = np.geomspace(old["close"].iloc[-1], end, len(days) + 1)[1:]
    path = path * np.exp(np.random.default_rng(3).normal(0, 0.02, len(days)))
    path[-1:] = end
    new = pd.DataFrame(
        {
            "open": path * 0.995,
            "high": path * 1.02,
            "low": path * 0.98,
            "close": path,
            "volume": float(old["volume"].tail(20).mean()),
        },
        index=days,
    )
    return pd.concat([old, new])


def _download(ticker, start=None, end=None, **_):
    if ANSWERS and ticker not in ANSWERS:
        raise OSError("no answer")
    df = _bars(ticker).rename(columns=str.capitalize)
    df = df[df.index >= pd.Timestamp(start or "2000-01-01")]
    df.columns = pd.MultiIndex.from_product([df.columns, [ticker]])  # as yfinance returns it
    return df


class _Ticker:
    def __init__(self, ticker):
        self.ticker = ticker

    @property
    def fast_info(self):
        if not QUOTE["price"] or QUOTE["missing"] == self.ticker:
            return {}
        price = PRICES[self.ticker]
        info = {"lastPrice": price, "open": price, "dayHigh": price * 1.03, "yearLow": price}
        if QUOTE["change"]:
            info["previousClose"] = price * 1.031
        return info

    def history(self, **_):
        return pd.DataFrame()


def _urlopen(req, timeout=None):  # noqa: ARG001
    """The chart endpoint: only the last trade outside the regular session."""
    ticker = next((t for t in PRICES if t in req.full_url), "")
    if not QUOTE["extended"] or ticker != "MSTR" or QUOTE["missing"] == ticker:
        raise OSError("no answer")
    price = PRICES[ticker] if QUOTE["price"] else None
    result = {
        "meta": {
            "regularMarketPrice": price,
            "currentTradingPeriod": {"regular": {"start": 100, "end": 200}},
        },
        "timestamp": [50, 150, 250],
        "indicators": {"quote": [{"close": [57.0, None, QUOTE["extended"]]}]},
    }
    return io.BytesIO(json.dumps({"chart": {"result": [result]}}).encode())


yahoo = types.ModuleType("yfinance")
yahoo.download, yahoo.Ticker = _download, _Ticker
sys.modules["yfinance"] = yahoo

import data_layer as dl

_TMP = Path(tempfile.mkdtemp(prefix="carnx_live_"))
shutil.copytree(ROOT / "data_cache", _TMP / "cache")
dl._cache_paths = lambda _dir: (
    _TMP / "cache" / "panel.parquet",
    _TMP / "cache" / "panel_meta.json",
)
dl.urlopen = _urlopen

NOW = pd.Timestamp.now(tz="America/New_York")
_MONDAY = pd.Timestamp("2026-12-21", tz="America/New_York")
CLOCKS = {
    "pre": _MONDAY + pd.Timedelta(hours=7),
    "regular": _MONDAY + pd.Timedelta(hours=12),
    "post": _MONDAY + pd.Timedelta(hours=17),
    "closed": _MONDAY - pd.Timedelta(hours=12),
    "holiday": pd.Timestamp("2026-12-25 12:00", tz="America/New_York"),
}
VARIANTS = {
    "complete": {},
    "no extended price": {"extended": None},
    "no change": {"change": False},
    "MSTR missing": {"missing": "MSTR"},
    "Bitcoin missing": {"missing": "BTC-USD"},
    "nothing": {"price": False, "extended": None},
}


def _quotes(clock: pd.Timestamp, **change) -> dict:
    real, before = dl._now_ny, dict(QUOTE)
    dl._LIVE_FAIL.clear()
    QUOTE.update(change)
    dl._now_ny = lambda: clock
    try:
        return dl.live_quotes()
    finally:
        dl._now_ny = real
        QUOTE.clear()
        QUOTE.update(before)


def strip() -> None:
    """Every market state, with every field of a quote that can be missing."""
    from ui import shell

    labels = {"pre": "לפני", "regular": "פתוח", "post": "אחרי", "closed": "סגור", "holiday": "חג"}
    for state, clock in CLOCKS.items():
        check(f"clock gives '{state}'", dl.market_status("MSTR", clock) == state)
        for name, change in VARIANTS.items():
            out = shell.strip_html(_quotes(clock, **change), "1.1.2026", live=True, now=time.time())
            price = "57.40" if state in ("pre", "post") and "extended" not in change else "58.12"
            want = ["לא זמין"] if name == "nothing" else [labels[state]]
            if name not in ("nothing", "MSTR missing"):
                want.append(price)
            if name not in ("nothing", "Bitcoin missing"):
                want.append("41,250")
            check(f"strip: {state}, {name}", all(w in out for w in want), out)
    odd = _quotes(CLOCKS["regular"])
    odd["MSTR"].change_pct, odd["MSTR"].market_state = float("nan"), "unknown"
    odd["BTC-USD"].price = float("nan")
    out = shell.strip_html(odd, "1.1.2026", live=False, now=time.time())
    check("strip: not-a-number, unknown state", "58.12" in out and "nan" not in out, out)
    check(
        "strip: every state has a label and a dot", all(len(v) == 2 for v in shell._MARKET.values())
    )


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(ROOT / "mstr_app.py"), default_timeout=600)


def _html(at) -> str:
    return " ".join(str(getattr(e.proto, "body", "")) for e in at.get("html"))


def screens(*only: str) -> None:
    """Every screen on a fresh panel, with the market open and prices arriving."""
    from ui.shell import SECTIONS

    dl._now_ny = lambda: CLOCKS["regular"] if CLOCKS["regular"] > NOW else NOW
    at = _app().run()
    check("app opens", not at.exception, str([e.value for e in at.exception]))
    check("live price on the page", "58.12" in _html(at))
    check("Bitcoin price on the page", "41,250" in _html(at))
    for name in only or SECTIONS:
        at.radio(key="cx_nav_radio").set_value(name).run()
        errors = [e.value for e in at.exception]
        check(f"screen: {name}", not errors and "58.12" in _html(at), str(errors))
        if name == "העוזר CARN":
            at.button(key="cx_agent_ex0").click().run()
            check("assistant answers", not at.exception and "השתבש" not in _html(at))
        if name == "טרמינל מסחר":
            for asset in list(at.selectbox[0].options)[1:]:
                at.selectbox[0].set_value(asset).run()
                check(f"terminal: {asset}", not at.exception, str([e.value for e in at.exception]))
        if name == "הגדרות":
            next(b for b in at.button if "רענן" in b.label).click().run()
            check("refresh market data", not at.exception and "הרענון הסתיים" in _html(at))


def partial() -> None:
    """Yahoo answers for MSTR and nothing else, so the rest stays as cached."""
    ANSWERS.add("MSTR")
    screens()
    ANSWERS.clear()


def states() -> None:
    """The whole page in every market state."""
    from app_state import quote_feed

    for state, clock in CLOCKS.items():
        for name in ("complete", "no extended price", "no change", "MSTR missing", "nothing"):
            quotes = _quotes(clock, **VARIANTS[name])
            real = dl.live_quote
            dl.live_quote = lambda t="MSTR", q=quotes: q[t]
            quote_feed().clear()
            at = _app().run()
            dl.live_quote = real
            check(f"page: {state}, {name}", not at.exception, str([e.value for e in at.exception]))


def soft() -> None:
    """A price feed that breaks must not take the page down."""
    import app_state

    real = dl.live_quotes
    for name, bad in (("raises", None), ("returns nonsense", {"MSTR": 7, "BTC-USD": "x"})):

        def broken(_tickers, bad=bad):
            if bad is None:
                raise RuntimeError("feed down")
            return bad

        dl.live_quotes = broken
        app_state.quote_feed().clear()
        at = _app().run()
        check(f"feed {name}: page still opens", not at.exception and "לא זמין" in _html(at))
    dl.live_quotes = real


def loading() -> None:
    """The first load: tickers together, quotes that do not hold up a page, no torch."""
    import subprocess
    import threading

    from app_state import QuoteFeed

    def panel(workers: int) -> pd.DataFrame:
        cfg = dl.DataConfig(parallel=workers)
        return dl.build_panel(cfg, force_refresh=True)

    one, many = panel(1), panel(6)
    check("tickers together give the same panel", one.equals(many) and list(one) == list(many))
    real = yahoo.download
    yahoo.download = lambda ticker, **k: real("MSTR", **k)
    try:
        dl._download_one("GLD", "2019-06-01", None, 1, 0.0)
        check("another asset's prices are refused", False)
    except RuntimeError as e:
        check("another asset's prices are refused", "asked for GLD" in str(e), str(e))
    yahoo.download = real

    calls, gate = [], threading.Event()

    def fetch() -> dict:
        calls.append(1)
        if len(calls) > 1:
            gate.wait(5)
        return {"n": len(calls)}

    feed = QuoteFeed(fetch)
    check("quotes: the first page waits for them", feed.get(wait=False) == {"n": 1})
    check("quotes: fresh ones are not asked for again", feed.get() == {"n": 1} and len(calls) == 1)
    feed._at -= feed.FRESH + 1
    check("quotes: a page takes the last ones meanwhile", feed.get(wait=False) == {"n": 1})
    gate.set()
    check("quotes: the strip waits for the new ones", feed.get() == {"n": 2})
    feed._at -= feed.RECENT + feed.FRESH
    check("quotes: old ones are never shown", feed.get(wait=False) == {"n": 3})

    code = "import sys, app_state, screens.overview; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    check("the first screen does not load torch", out.stdout.strip() == "False", out.stderr[-300:])


PARTS = {"loading": loading, "strip": strip, "screens": screens, "partial": partial, "states": states, "soft": soft}
if __name__ == "__main__":
    for part in sys.argv[1:] or PARTS:
        print(f"\n{part}")
        PARTS[part]()
    shutil.rmtree(_TMP, ignore_errors=True)
    print()
    print(f"LIVE DATA: {len(FAILS)} FAILED" if FAILS else "LIVE DATA: ALL GREEN")
    for f in FAILS:
        print("  -", f)
    sys.exit(bool(FAILS))
