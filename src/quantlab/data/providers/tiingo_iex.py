"""Tiingo IEX — free intraday (minute) bars from the IEX exchange feed.

Endpoint: ``GET https://api.tiingo.com/iex/{ticker}/prices?startDate=&endDate=&resampleFreq=1min
&columns=open,high,low,close,volume&token=`` (same ``TIINGO_API_KEY`` as the daily adapter).

Measured behaviour (2026-12-09, free key; see DATA_PROVIDERS.md "Intraday"):

* history starts **2016-12-12** (SPY/AAPL); earlier ranges return ``[]``;
* a response holds at most **10,000 rows** and, when a range has more, it returns the *most recent*
  10,000 and silently drops the start. Requests are therefore made per calendar month (≤ ~23 sessions ×
  390 = 8,970 regular bars plus a few extended-hours bars), and a full response is split and retried;
* bars are labelled by their **start** (first regular bar 09:30 ET; a normal day has 390 bars);
* extended-hours IEX bars come back too (e.g. after a 13:00 early close); regular-session bars are kept
  by default (``regular_only``), using the real XNYS calendar;
* **volume is IEX-only** (a low single-digit percentage of consolidated volume) and prices are IEX
  prices (often half-cent values, i.e. quote-derived) — not consolidated trades. Flag: PARTIAL_VOLUME;
* some delisted tickers still resolve (CELG 2019; TWX 2018 with every volume 0), but there is no
  delisted master or PIT universe and reused tickers resolve to today's issuer (SURVIVORSHIP_RISK).

Free plan limits (tiingo.com/about/pricing): 50 requests/hour, 1,000/day, 500 unique symbols/month,
1 GB/month. The provider throttles (default one request per 75 s ≈ 48/h), caches complete windows under
``data/raw/tiingo_iex/`` (git-ignored) so an interrupted fetch resumes without re-spending requests,
can enforce a per-run request budget, and stops at once on HTTP 429 or a limit message.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import httpx
import pandas as pd

from quantlab.config import get_settings
from quantlab.data.providers.base import DataProvider, ProviderInfo, ProviderNotConfigured
from quantlab.data.providers.intraday_common import (
    NY,
    build_intraday_frame,
    empty_intraday,
    freq_minutes,
)
from quantlab.data.providers.sharadar import redact
from quantlab.provenance import DataFlag, DataLabel, Dataset, Provenance

SOURCE = "tiingo_iex"
URL = "https://api.tiingo.com/iex/{ticker}/prices"
MAX_ROWS = 10_000
FIRST_AVAILABLE = pd.Timestamp("2016-12-12")  # measured: earliest minute bar on the free feed
NOTES = ("IEX exchange feed only: volume is IEX's own (a small share of consolidated volume); prices are "
         "IEX prices, not consolidated trades. No delisted symbols. Bars labelled by start, UTC.")


class RateLimited(RuntimeError):
    """The vendor refused a request for quota reasons (HTTP 429 or a limit message). Stop and wait."""


class RequestBudgetExhausted(RuntimeError):
    """The per-run request budget would be exceeded; completed windows are cached, so rerun later."""


def month_windows(start: str | pd.Timestamp, end: str | pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Whole calendar months covering [start, end] (inclusive dates). Windows are always full months so
    cached responses are reused whatever dates a later run asks for; results are trimmed afterwards."""
    s, e = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    out = []
    cur = s.replace(day=1)
    while cur <= e:
        month_end = (cur + pd.offsets.MonthEnd(0)).normalize()
        out.append((cur, month_end))
        cur = month_end + pd.Timedelta(days=1)
    return out


def _looks_rate_limited(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in ("allocation", "rate limit", "too many requests", "request limit",
                                "exceeded", "upgrade your plan"))


class TiingoIEXProvider(DataProvider):
    info = ProviderInfo(SOURCE, DataLabel.REAL,
                        frozenset({DataFlag.PARTIAL_VOLUME, DataFlag.SURVIVORSHIP_RISK}), notes=NOTES)

    def __init__(self, api_key: str | None = None, cache_dir: Path | None = None,
                 min_interval: float = 75.0, max_requests: int | None = None,
                 http_get: Callable[..., httpx.Response] | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self._api_key = api_key
        self.cache_dir = cache_dir if cache_dir is not None else get_settings().data_dir / "raw" / SOURCE
        self.min_interval = min_interval
        self.max_requests = max_requests
        self._http_get = http_get or httpx.get
        self._sleep = sleep
        self._last = None
        self.requests = 0  # HTTP requests made by this instance
        self.bytes = 0  # response bytes received (free plan: 1 GB/month)
        self.cache_hits = 0
        self.splits = 0  # windows re-requested in halves because a response hit MAX_ROWS
        self.empty_windows: list[tuple[str, str, str]] = []

    def _key(self) -> str:
        if self._api_key:
            return self._api_key
        k = get_settings().tiingo_api_key
        if not k:
            raise ProviderNotConfigured("TIINGO_API_KEY is not set")
        return k.get_secret_value()

    # --- HTTP -------------------------------------------------------------------------------------
    def _request(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp, freq: str) -> list[dict]:
        if self.max_requests is not None and self.requests >= self.max_requests:
            raise RequestBudgetExhausted(
                f"request budget of {self.max_requests} reached ({symbol} {start.date()}..{end.date()} not "
                "fetched); completed windows are cached — rerun later to resume")
        if self._last is not None:
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
        key = self._key()
        params = {"startDate": f"{start:%Y-%m-%d}", "endDate": f"{end:%Y-%m-%d}", "resampleFreq": freq,
                  "columns": "open,high,low,close,volume", "token": key}
        try:
            r = self._http_get(URL.format(ticker=symbol.lower()), params=params, timeout=120.0)
        except httpx.HTTPError as e:
            # httpx messages embed the full URL, token included
            raise RuntimeError(f"Tiingo IEX {symbol}: request failed: {redact(str(e), key)}") from None
        finally:
            self._last = time.monotonic()
            self.requests += 1
        self.bytes += len(r.content or b"")
        body = redact(r.text[:300], key)
        if r.status_code == 429 or (r.status_code != 200 and _looks_rate_limited(r.text)):
            raise RateLimited(f"Tiingo IEX rate limit (HTTP {r.status_code}) after {self.requests} requests: {body}")
        if r.status_code == 404:
            return []
        if r.status_code in (401, 403):
            raise ProviderNotConfigured(f"Tiingo refused the request (HTTP {r.status_code}): {body}")
        if r.status_code != 200:
            raise RuntimeError(f"Tiingo IEX {symbol}: HTTP {r.status_code}: {body}")
        data = r.json()
        if isinstance(data, dict):  # errors come back as {"detail": "..."}
            detail = redact(str(data.get("detail", data)), key)
            if _looks_rate_limited(detail):
                raise RateLimited(f"Tiingo IEX rate limit after {self.requests} requests: {detail[:300]}")
            if "not found" in detail.lower() or "no data" in detail.lower():
                return []
            raise RuntimeError(f"Tiingo IEX {symbol}: unexpected response: {detail[:300]}")
        return data

    def _cache_path(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp, freq: str) -> Path:
        return self.cache_dir / symbol.upper() / f"{freq}_{start:%Y%m%d}_{end:%Y%m%d}.json"

    def fetch_window(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp, freq: str = "1min") -> list[dict]:
        """All rows in [start, end]; splits the window while a response is truncated at MAX_ROWS."""
        path = self._cache_path(symbol, start, end, freq)
        if path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text())
        rows = self._request(symbol, start, end, freq)
        if len(rows) >= MAX_ROWS:
            if start >= end:
                raise RuntimeError(f"Tiingo IEX {symbol}: one day returned {len(rows)} rows (>= cap); cannot page")
            self.splits += 1
            mid = start + (end - start) // 2
            mid = mid.normalize()
            rows = (self.fetch_window(symbol, start, mid, freq)
                    + self.fetch_window(symbol, mid + pd.Timedelta(days=1), end, freq))
        elif not rows:
            self.empty_windows.append((symbol, f"{start.date()}", f"{end.date()}"))
        # only windows that are over (in New York) are final; today's window may still grow
        if end < pd.Timestamp.now(tz=NY).tz_localize(None).normalize():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rows))
        return rows

    # --- parsing ----------------------------------------------------------------------------------
    @staticmethod
    def parse(records: list[dict], symbol: str, freq: str = "1min", regular_only: bool = True) -> pd.DataFrame:
        if not records:
            return empty_intraday()
        raw = pd.DataFrame(records).rename(columns={"date": "timestamp"})
        return build_intraday_frame(raw, symbol, SOURCE, freq_minutes(freq), regular_only)

    # --- capability -------------------------------------------------------------------------------
    def get_intraday_bars(self, symbols: list[str], start: str, end: str, freq: str = "1min",
                          regular_only: bool = True) -> Dataset:
        freq_minutes(freq)
        s = max(pd.Timestamp(start).normalize(), FIRST_AVAILABLE)
        e = pd.Timestamp(end).normalize()
        frames = []
        for sym in symbols:
            rows: list[dict] = []
            for ws, we in month_windows(s, e):
                rows += self.fetch_window(sym, ws, we, freq)
            df = self.parse(rows, sym, freq, regular_only)
            ny_date = df["bar_start"].dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
            frames.append(df[(ny_date >= s) & (ny_date <= e)].reset_index(drop=True))
        df = pd.concat([f for f in frames if len(f)] or [empty_intraday()], ignore_index=True)
        notes = NOTES + ("" if regular_only else " Includes extended-hours bars (regular_session=False).")
        return Dataset("bars_intraday", df, Provenance(DataLabel.REAL, SOURCE, self.info.flags, notes=notes))
