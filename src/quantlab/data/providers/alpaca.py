"""Alpaca market data — minute bars (IEX feed on the free plan).

Status: **implemented and unit-tested with mocked HTTP only; never exercised live.** It needs an Alpaca
account, which the owner must create themselves (the assistant does not sign up for services).

Endpoint: ``GET https://data.alpaca.markets/v2/stocks/{symbol}/bars?timeframe=1Min&start=&end=&feed=iex
&adjustment=raw&limit=10000[&page_token=]`` with headers ``APCA-API-KEY-ID`` / ``APCA-API-SECRET-KEY``.
Responses carry ``bars`` (``t`` RFC-3339 bar start, ``o h l c v``, ``n`` trades, ``vw`` VWAP) and
``next_page_token`` (null on the last page).

Caveats (same as Tiingo IEX): with ``feed=iex`` volume and prices are IEX-only, and there is no
delisted-symbol coverage. ``feed=sip`` (consolidated) needs a paid plan for recent data.
"""

from __future__ import annotations

import time
from typing import Callable

import httpx
import pandas as pd

from quantlab.config import get_settings
from quantlab.data.providers.base import DataProvider, ProviderInfo, ProviderNotConfigured
from quantlab.data.providers.intraday_common import build_intraday_frame, empty_intraday, freq_minutes
from quantlab.data.providers.sharadar import redact
from quantlab.data.providers.tiingo_iex import RateLimited
from quantlab.provenance import DataFlag, DataLabel, Dataset, Provenance

SOURCE = "alpaca_iex"
URL = "https://data.alpaca.markets/v2/stocks/{symbol}/bars"
PAGE_LIMIT = 10_000
TIMEFRAME = {"1min": "1Min", "5min": "5Min", "15min": "15Min", "30min": "30Min", "1hour": "1Hour"}
NOT_CONFIGURED = ("Alpaca is not configured: set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY in .env. "
                  "The owner must create a free Alpaca account and API keys themselves "
                  "(https://alpaca.markets); the assistant does not create accounts.")


class AlpacaProvider(DataProvider):
    info = ProviderInfo(SOURCE, DataLabel.REAL, frozenset({DataFlag.PARTIAL_VOLUME, DataFlag.SURVIVORSHIP_RISK}),
                        notes="Alpaca IEX feed: IEX-only volume and prices; no delisted symbols. Untested live.")

    def __init__(self, key_id: str | None = None, secret_key: str | None = None, feed: str = "iex",
                 min_interval: float = 0.35, http_get: Callable[..., httpx.Response] | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        s = get_settings()
        self._key_id = key_id or (s.alpaca_api_key_id.get_secret_value() if s.alpaca_api_key_id else None)
        self._secret = secret_key or (s.alpaca_api_secret_key.get_secret_value() if s.alpaca_api_secret_key else None)
        if not self._key_id or not self._secret:
            raise ProviderNotConfigured(NOT_CONFIGURED)
        self.feed = feed
        self.min_interval = min_interval  # free plan: 200 requests/minute
        self._http_get = http_get or httpx.get
        self._sleep = sleep
        self._last = None
        self.requests = 0

    def _scrub(self, text: str) -> str:
        return redact(redact(text, self._secret), self._key_id)

    def _page(self, symbol: str, params: dict) -> dict:
        if self._last is not None:
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                self._sleep(wait)
        headers = {"APCA-API-KEY-ID": self._key_id, "APCA-API-SECRET-KEY": self._secret}
        try:
            r = self._http_get(URL.format(symbol=symbol.upper()), params=params, headers=headers, timeout=60.0)
        except httpx.HTTPError as e:
            raise RuntimeError(f"Alpaca {symbol}: request failed: {self._scrub(str(e))}") from None
        finally:
            self._last = time.monotonic()
            self.requests += 1
        body = self._scrub(r.text[:300])
        if r.status_code == 429:
            raise RateLimited(f"Alpaca rate limit (HTTP 429) after {self.requests} requests: {body}")
        if r.status_code in (401, 403):
            raise ProviderNotConfigured(f"Alpaca refused the credentials (HTTP {r.status_code}): {body}")
        if r.status_code != 200:
            raise RuntimeError(f"Alpaca {symbol}: HTTP {r.status_code}: {body}")
        return r.json()

    def fetch_bars(self, symbol: str, start: str, end: str, freq: str = "1min") -> list[dict]:
        """Every bar in [start, end] (dates, New York), following ``next_page_token``."""
        s = pd.Timestamp(start).tz_localize("America/New_York").tz_convert("UTC")
        e = (pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize("America/New_York").tz_convert("UTC")
        params = {"timeframe": TIMEFRAME[freq], "start": s.strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "end": e.strftime("%Y-%m-%dT%H:%M:%SZ"), "feed": self.feed, "adjustment": "raw",
                  "limit": PAGE_LIMIT, "sort": "asc"}
        bars: list[dict] = []
        token = None
        while True:
            payload = self._page(symbol, {**params, **({"page_token": token} if token else {})})
            bars += payload.get("bars") or []
            token = payload.get("next_page_token")
            if not token:
                return bars

    @staticmethod
    def parse(bars: list[dict], symbol: str, freq: str = "1min", regular_only: bool = True) -> pd.DataFrame:
        if not bars:
            return empty_intraday()
        raw = pd.DataFrame(bars).rename(columns={"t": "timestamp", "o": "open", "h": "high", "l": "low",
                                                 "c": "close", "v": "volume"})
        return build_intraday_frame(raw, symbol, SOURCE, freq_minutes(freq), regular_only)

    def get_intraday_bars(self, symbols: list[str], start: str, end: str, freq: str = "1min",
                          regular_only: bool = True) -> Dataset:
        if freq not in TIMEFRAME:
            raise ValueError(f"unsupported frequency {freq!r}")
        frames = [self.parse(self.fetch_bars(sym, start, end, freq), sym, freq, regular_only) for sym in symbols]
        df = pd.concat([f for f in frames if len(f)] or [empty_intraday()], ignore_index=True)
        return Dataset("bars_intraday", df, Provenance(DataLabel.REAL, SOURCE, self.info.flags, notes=self.info.notes))
