"""Intraday providers (Tiingo IEX, Alpaca) with mocked HTTP — no network."""

import json

import httpx
import pandas as pd
import pytest

from quantlab.config import Settings
from quantlab.data.providers import alpaca as alpaca_mod
from quantlab.data.providers.alpaca import AlpacaProvider
from quantlab.data.providers.base import ProviderNotConfigured
from quantlab.data.providers.intraday_common import coverage_stats
from quantlab.data.providers.tiingo_iex import (
    MAX_ROWS,
    RateLimited,
    RequestBudgetExhausted,
    TiingoIEXProvider,
    month_windows,
)
from quantlab.data.store import DataStore
from quantlab.data.validation import validate_intraday_bars
from quantlab.provenance import DataFlag

SECRET = "sekrit-token-123"


def _minutes(day: str, start_utc: str, n: int, price: float = 100.0) -> list[dict]:
    t0 = pd.Timestamp(f"{day} {start_utc}", tz="UTC")
    return [{"date": (t0 + pd.Timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
             "open": price, "high": price + 0.1, "low": price - 0.1, "close": price + 0.05, "volume": 10.0}
            for i in range(n)]


class FakeHTTP:
    """Records calls; answers with a function of (url, params)."""

    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def __call__(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params or {}), dict(headers or {})))
        status, body = self.responder(url, params or {})
        req = httpx.Request("GET", url, params=params)
        content = body if isinstance(body, str) else json.dumps(body)
        return httpx.Response(status, text=content, request=req)


def _tiingo(tmp_path, responder, **kw):
    fake = FakeHTTP(responder)
    p = TiingoIEXProvider(api_key=SECRET, cache_dir=tmp_path / "raw", min_interval=0, http_get=fake,
                          sleep=lambda s: None, **kw)
    return p, fake


# --- parsing, UTC/ET, sessions -------------------------------------------------------------------
def test_parse_utc_bar_start_and_regular_session_summer_and_winter():
    # 2024-07-01 (EDT: open 13:30 UTC) and 2024-12-02 (EST: open 14:30 UTC); one pre-market bar each
    recs = _minutes("2024-07-01", "13:29", 392) + _minutes("2024-12-02", "14:29", 392)
    all_bars = TiingoIEXProvider.parse(recs, "SPY", regular_only=False)
    assert str(all_bars["bar_start"].dt.tz) == "UTC"
    reg = TiingoIEXProvider.parse(recs, "SPY")
    per = reg.groupby("session").size()
    assert per.tolist() == [390, 390]
    first = reg.groupby("session")["bar_start"].min()
    assert first.dt.tz_convert("America/New_York").dt.strftime("%H:%M").tolist() == ["09:30", "09:30"]
    last = reg.groupby("session")["bar_start"].max().dt.tz_convert("America/New_York")
    assert last.dt.strftime("%H:%M").tolist() == ["15:59", "15:59"]
    assert (reg["bar_end"] - reg["bar_start"] == pd.Timedelta(minutes=1)).all()
    assert (reg["available_at"] == reg["bar_end"]).all()
    assert len(all_bars) - len(reg) == 4  # 2 pre-market + 2 post-close bars flagged, not kept
    assert validate_intraday_bars(reg).ok


def test_half_day_ends_regular_session_at_1300_et():
    # 2024-11-29 (day after Thanksgiving): 09:30-13:00 ET = 14:30-18:00 UTC -> 210 regular bars
    recs = _minutes("2024-11-29", "14:30", 263)  # the feed keeps printing after the early close
    reg = TiingoIEXProvider.parse(recs, "SPY")
    assert len(reg) == 210
    assert reg["bar_start"].max() == pd.Timestamp("2024-11-29 17:59", tz="UTC")
    cov = coverage_stats(reg)["SPY"]
    assert cov["bars_per_session_min"] == 210 and cov["sessions_with_missing_minutes"] == 0


def test_holiday_bars_are_not_sessions():
    recs = _minutes("2024-11-28", "14:30", 5)  # Thanksgiving
    allb = TiingoIEXProvider.parse(recs, "SPY", regular_only=False)
    assert allb["session"].isna().all() and not allb["regular_session"].any()
    assert TiingoIEXProvider.parse(recs, "SPY").empty


def test_coverage_counts_missing_minutes_and_sessions():
    recs = _minutes("2024-12-02", "14:30", 390) + _minutes("2024-12-04", "14:30", 380)
    cov = coverage_stats(TiingoIEXProvider.parse(recs, "SPY"))["SPY"]
    assert cov["missing_sessions"] == 1  # 2024-12-03 absent
    assert cov["missing_minutes"] == 10 and cov["sessions_with_missing_minutes"] == 1


# --- paging ----------------------------------------------------------------------------------------
def test_month_windows_are_whole_months():
    w = month_windows("2024-11-15", "2025-01-03")
    assert [(a.date().isoformat(), b.date().isoformat()) for a, b in w] == [
        ("2024-11-01", "2024-11-30"), ("2024-12-01", "2024-12-31"), ("2025-01-01", "2025-01-31")]


def test_monthly_requests_trim_and_cache(tmp_path):
    def responder(url, params):
        assert params["resampleFreq"] == "1min" and params["columns"] == "open,high,low,close,volume"
        s = params["startDate"]
        return 200, _minutes("2024-11-27" if s.startswith("2024-11") else "2024-12-02", "14:30", 390)

    p, fake = _tiingo(tmp_path, responder)
    ds = p.get_intraday_bars(["SPY"], "2024-11-27", "2024-12-31")
    assert len(fake.calls) == 2 and fake.calls[0][0].endswith("/iex/spy/prices")
    assert ds.frame["session"].dt.strftime("%Y-%m-%d").unique().tolist() == ["2024-11-27", "2024-12-02"]
    assert DataFlag.PARTIAL_VOLUME in ds.provenance.flags and "IEX" in ds.provenance.notes
    # second run is served from the raw cache: no HTTP
    p2, fake2 = _tiingo(tmp_path, responder)
    p2.get_intraday_bars(["SPY"], "2024-12-01", "2024-12-31")
    assert fake2.calls == [] and p2.cache_hits == 1


def test_truncated_response_is_split(tmp_path):
    # pretend the vendor caps at MAX_ROWS: a whole month "overflows", half-months don't
    def responder(url, params):
        s, e = pd.Timestamp(params["startDate"]), pd.Timestamp(params["endDate"])
        if (e - s).days > 20:
            return 200, _minutes("2024-12-02", "14:30", 1) * MAX_ROWS  # truncated response
        day = "2024-12-02" if s.day == 1 else "2024-12-17"
        return 200, _minutes(day, "14:30", 390)

    p, fake = _tiingo(tmp_path, responder)
    ds = p.get_intraday_bars(["SPY"], "2024-12-01", "2024-12-31")
    assert p.splits == 1 and len(fake.calls) == 3
    assert ds.frame.groupby("session").size().tolist() == [390, 390]


def test_start_before_first_available_is_clipped(tmp_path):
    p, fake = _tiingo(tmp_path, lambda u, q: (200, []))
    p.get_intraday_bars(["SPY"], "2010-01-01", "2016-12-31")
    assert len(fake.calls) == 1 and fake.calls[0][1]["startDate"] == "2016-12-01"


def test_request_budget(tmp_path):
    p, fake = _tiingo(tmp_path, lambda u, q: (200, []), max_requests=2)
    with pytest.raises(RequestBudgetExhausted):
        p.get_intraday_bars(["SPY"], "2024-01-01", "2024-06-30")
    assert len(fake.calls) == 2


# --- errors never leak the key ---------------------------------------------------------------------
def test_rate_limit_stops_and_redacts(tmp_path):
    p, _ = _tiingo(tmp_path, lambda u, q: (429, f"over your hourly allocation for token {SECRET}"))
    with pytest.raises(RateLimited) as e:
        p.get_intraday_bars(["SPY"], "2024-12-01", "2024-12-31")
    assert SECRET not in str(e.value) and "<redacted>" in str(e.value)


def test_limit_message_in_200_detail_is_rate_limit(tmp_path):
    p, _ = _tiingo(tmp_path, lambda u, q: (200, {"detail": "Error: You have run over your hourly request allocation."}))
    with pytest.raises(RateLimited):
        p.get_intraday_bars(["SPY"], "2024-12-01", "2024-12-31")


def test_http_error_message_redacts_key(tmp_path):
    p, _ = _tiingo(tmp_path, lambda u, q: (500, f"boom ?token={SECRET}"))
    with pytest.raises(RuntimeError) as e:
        p.get_intraday_bars(["SPY"], "2024-12-01", "2024-12-31")
    assert SECRET not in str(e.value)


def test_transport_error_redacts_url_token(tmp_path):
    def boom(url, params=None, headers=None, timeout=None):
        raise httpx.ConnectError(f"connection failed for {url}?token={params['token']}")

    p = TiingoIEXProvider(api_key=SECRET, cache_dir=tmp_path, min_interval=0, http_get=boom)
    with pytest.raises(RuntimeError) as e:
        p.get_intraday_bars(["SPY"], "2024-12-01", "2024-12-31")
    assert SECRET not in str(e.value) and e.value.__suppress_context__
    assert SECRET not in repr(e.value)


def test_unknown_ticker_is_empty_not_error(tmp_path):
    p, _ = _tiingo(tmp_path, lambda u, q: (404, {"detail": "Not found."}))
    assert p.get_intraday_bars(["ZZZQX"], "2024-12-01", "2024-12-31").frame.empty


def test_tiingo_not_configured(monkeypatch, tmp_path):
    monkeypatch.setattr("quantlab.data.providers.tiingo_iex.get_settings",
                        lambda: Settings(_env_file=None, TIINGO_API_KEY=""))
    with pytest.raises(ProviderNotConfigured):
        TiingoIEXProvider(cache_dir=tmp_path).get_intraday_bars(["SPY"], "2024-12-01", "2024-12-31")


# --- store -----------------------------------------------------------------------------------------
def test_store_validates_bars_intraday(tmp_path):
    p, _ = _tiingo(tmp_path, lambda u, q: (200, _minutes("2024-12-02", "14:30", 390)))
    ds = p.get_intraday_bars(["SPY"], "2024-12-01", "2024-12-31")
    st = DataStore(tmp_path / "store")
    h = st.save("bars_intraday", ds)
    back = st.load("bars_intraday", h)
    assert len(back.frame) == 390 and back.provenance.flags == ds.provenance.flags
    bad = ds.frame.copy()
    bad.loc[0, "available_at"] = bad.loc[0, "bar_start"]  # look-ahead
    assert "available_before_bar_end" in {i.check for i in validate_intraday_bars(bad).errors}


# --- Alpaca ----------------------------------------------------------------------------------------
def _alpaca_settings(**env):
    return lambda: Settings(_env_file=None, **env)


def test_alpaca_not_configured_says_owner_must_create_account(monkeypatch):
    monkeypatch.setattr(alpaca_mod, "get_settings", _alpaca_settings(ALPACA_API_KEY_ID="", ALPACA_API_SECRET_KEY=""))
    with pytest.raises(ProviderNotConfigured, match="owner must create a free Alpaca account"):
        AlpacaProvider()


def test_blank_alpaca_keys_are_unset():
    s = Settings(_env_file=None, ALPACA_API_KEY_ID=" ", ALPACA_API_SECRET_KEY="")
    assert s.alpaca_api_key_id is None and s.alpaca_api_secret_key is None


def _abar(ts: str, px: float = 50.0) -> dict:
    return {"t": ts, "o": px, "h": px + 1, "l": px - 1, "c": px, "v": 100, "n": 3, "vw": px}


def test_alpaca_paging_and_parse(monkeypatch):
    monkeypatch.setattr(alpaca_mod, "get_settings", _alpaca_settings())
    pages = {None: {"bars": [_abar("2024-11-29T14:30:00Z"), _abar("2024-11-29T17:59:00Z")], "symbol": "AAPL",
                    "next_page_token": "p2"},
             "p2": {"bars": [_abar("2024-11-29T18:00:00Z"), _abar("2024-12-02T14:30:00Z")], "symbol": "AAPL",
                    "next_page_token": None}}
    fake = FakeHTTP(lambda url, params: (200, pages[params.get("page_token")]))
    p = AlpacaProvider(key_id="KID", secret_key="SKEY", http_get=fake, sleep=lambda s: None)
    ds = p.get_intraday_bars(["AAPL"], "2024-11-29", "2024-12-02")
    assert len(fake.calls) == 2
    url, params, headers = fake.calls[0]
    assert url.endswith("/v2/stocks/AAPL/bars") and params["timeframe"] == "1Min" and params["feed"] == "iex"
    assert params["start"] == "2024-11-29T05:00:00Z" and params["end"] == "2024-12-03T05:00:00Z"
    assert headers["APCA-API-KEY-ID"] == "KID" and "page_token" not in params
    assert fake.calls[1][1]["page_token"] == "p2"
    # 18:00 UTC on the half day is after the 13:00 ET close -> dropped
    assert ds.frame["bar_start"].dt.strftime("%m-%d %H:%M").tolist() == ["11-29 14:30", "11-29 17:59", "12-02 14:30"]
    assert DataFlag.PARTIAL_VOLUME in ds.provenance.flags and validate_intraday_bars(ds.frame).ok


def test_alpaca_errors_redact_secrets(monkeypatch):
    monkeypatch.setattr(alpaca_mod, "get_settings", _alpaca_settings())
    fake = FakeHTTP(lambda url, params: (500, "bad request for key KID-123 secret SKEY-456"))
    p = AlpacaProvider(key_id="KID-123", secret_key="SKEY-456", http_get=fake)
    with pytest.raises(RuntimeError) as e:
        p.get_intraday_bars(["AAPL"], "2024-12-02", "2024-12-02")
    assert "KID-123" not in str(e.value) and "SKEY-456" not in str(e.value)
    fake429 = FakeHTTP(lambda url, params: (429, "slow down"))
    with pytest.raises(RateLimited):
        AlpacaProvider(key_id="K", secret_key="S", http_get=fake429).get_intraday_bars(["AAPL"], "2024-12-02", "2024-12-02")
