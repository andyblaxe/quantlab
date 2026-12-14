"""Sharadar (sharadar.com) — survivorship-free US equities: prices, actions, S&P 500 history, master.

API: ``GET https://api.sharadar.com/v1.0/data/{table}?api_key=...`` (CSV by default). Whole tables come
as a zip via ``years=full`` (302 to a time-limited URL). The ``test-api-key`` serves a small free
sample (AAPL and a few others, last ~5 years) that is enough to smoke-test this adapter.

Identity. Sharadar's ``ticker`` is a *dataset* id, not the market symbol: when a delisted company's
ticker is reused, the active company keeps it and the delisted one gets a digit appended (``ADT2``),
and after a ticker change the history is rewired to the new ticker. The permanent id is
``permaticker`` (one per share class). Here:

* ``security_id`` = ``SHARADAR:<permaticker>``; bars, actions and membership are keyed by it;
* market-ticker history is rebuilt from ``tickerchangefrom``/``tickerchangeto`` actions;
* the dataset ticker is kept as an identifier of type ``vendor_id``;
* the CIK is parsed from the ``secfilings`` URL (there is no CIK column).

Prices. ``open/high/low/close/volume`` are split-adjusted to today; ``closeunadj`` is raw. The
canonical ``bars_daily`` table is unadjusted, so OHLC are scaled by ``closeunadj / close`` and volume
by its inverse (Sharadar's own imputation formula). Dividends in ``actions`` are split-adjusted too and
are converted back to the cash actually paid using later splits.

Licence (personal use, section 4): data may be processed by models running on the subscriber's own
machine; a hosted AI service may only see limited excerpts — never a full table, a security's full
history or a bulk file. Keep bulk files under ``data/`` (git-ignored) and report aggregates.
"""

from __future__ import annotations

import io
import re
import time
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from quantlab.calendar import get_calendar
from quantlab.config import get_settings
from quantlab.data.providers.base import (
    DataProvider,
    ProviderInfo,
    ProviderNotConfigured,
)
from quantlab.provenance import DataLabel, Dataset, Provenance

NY = "America/New_York"
BASE_URL = "https://api.sharadar.com/v1.0"
SOURCE = "sharadar"
TEST_KEY = "test-api-key"
PAGE = 10_000

# price tables a security can belong to, in order of preference when a permaticker is in both
PRICE_TABLES = ("stocks", "funds")

DELISTING_REASON = {  # actions.action -> securities.delisting_reason, most specific first
    "bankruptcyliquidation": "bankruptcy",
    "acquisitionby": "acquisition",
    "acquisitioncash": "acquisition",
    "acquisitionstock": "acquisition",
    "mergerto": "merger",
    "regulatorydelisting": "exchange_rule",
    "voluntarydelisting": "voluntary",
    "delisted": "other",
}
EVENT_TYPE = {  # actions.action -> security_events.event_type (one event per type and date)
    "listed": "listing",
    "delisted": "delisting", "regulatorydelisting": "delisting", "voluntarydelisting": "delisting",
    "bankruptcyliquidation": "bankruptcy",
    "acquisitionby": "acquisition", "acquisitioncash": "acquisition", "acquisitionstock": "acquisition",
    "mergerto": "merger",
    "spinoff": "spinoff",
    "tickerchangeto": "ticker_change",
    "namechangeto": "name_change",
    "exchangeto": "exchange_change",
}


def redact(text: str, secret: str) -> str:
    return text.replace(secret, "<redacted>") if secret else text


def ticker_batches(tickers: list[str], max_chars: int = 200, max_count: int = 30) -> list[list[str]]:
    """Split a ticker list to fit the API's ``ticker`` limits: 200 characters and 30 tickers."""
    out, cur = [], []
    for t in tickers:
        if cur and (len(",".join(cur + [t])) > max_chars or len(cur) >= max_count):
            out.append(cur)
            cur = []
        cur.append(t)
    return out + ([cur] if cur else [])


def security_id(permaticker) -> str:
    return f"{SOURCE.upper()}:{int(permaticker)}"


def cik_from_secfilings(url) -> str | None:
    if not isinstance(url, str):
        return None
    m = re.search(r"CIK=(\d+)", url)
    return m.group(1).zfill(10) if m else None


def _asset_type(category) -> str:
    c = str(category or "").lower()
    if "etf" in c:
        return "etf"
    if "adr" in c:
        return "adr"
    if "common stock" in c:
        return "stock"
    if "fund" in c or "etn" in c or "etd" in c:
        return "fund"
    return c.replace(" ", "_") or "unknown"


def _dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.replace({"N/A": None, "": None}), errors="coerce").astype("datetime64[ns]")


def _morning(d: pd.Series) -> pd.Series:
    """09:30 New York on each date, in UTC: when a dated change is known (effective at the open)."""
    d = pd.to_datetime(d)
    return (d.dt.normalize() + pd.Timedelta(hours=9, minutes=30)).dt.tz_localize(NY).dt.tz_convert("UTC")


def _evening(d: pd.Series) -> pd.Series:
    """23:59 New York on each date, in UTC: end of the day (e.g. a delisting known after the last session)."""
    d = pd.to_datetime(d)
    return (d.dt.normalize() + pd.Timedelta(hours=23, minutes=59)).dt.tz_localize(NY).dt.tz_convert("UTC")


def _clean_actions(actions: pd.DataFrame) -> pd.DataFrame:
    a = actions.copy()
    a["date"] = _dates(a["date"])
    for c in ("contraticker", "contraname"):
        if c in a:
            a[c] = a[c].replace({"N/A": None, "": None})
    a["value"] = pd.to_numeric(a["value"], errors="coerce")
    return a


# =============================================================================================
# pure parsers (unit-tested against fixtures; no network)
# =============================================================================================
def ticker_map(tickers: pd.DataFrame) -> dict[str, str]:
    """Dataset ticker -> security_id, from ``tickers`` rows of the price tables (stocks before funds)."""
    t = tickers[tickers["table"].isin(PRICE_TABLES)].copy()
    t["_rank"] = t["table"].map({k: i for i, k in enumerate(PRICE_TABLES)})
    t = t.sort_values("_rank").drop_duplicates("ticker", keep="first")
    return {r.ticker: security_id(r.permaticker) for r in t.itertuples()}


def _paired_history(changes: pd.DataFrame, current: str, first, last, col: str) -> list[tuple]:
    """Intervals of an attribute from (date, from_value, to_value) changes, oldest first.

    Returns [(value, valid_from, valid_to)] with ``valid_to`` inclusive (the day before the next
    change) and NaT for the open interval.
    """
    if changes.empty:
        return [(current, first, last)]
    ch = changes.sort_values("date")
    out, start = [], first
    for r in ch.itertuples():
        prev = getattr(r, f"from_{col}")
        if pd.notna(prev) and (pd.isna(start) or r.date > start):
            out.append((prev, start, r.date - pd.Timedelta(days=1)))
        start = r.date
    out.append((ch.iloc[-1][f"to_{col}"] if pd.notna(ch.iloc[-1][f"to_{col}"]) else current, start, last))
    return out


def _pairs(a: pd.DataFrame, from_action: str, to_action: str, field: str) -> pd.DataFrame:
    """Join ``*from``/``*to`` action pairs on (ticker, date) into one row per change."""
    f = a[a["action"] == from_action][["ticker", "date", field]].rename(columns={field: f"from_{field}"})
    t = a[a["action"] == to_action][["ticker", "date", field]].rename(columns={field: f"to_{field}"})
    f = f.drop_duplicates(["ticker", "date"])
    t = t.drop_duplicates(["ticker", "date"])
    return f.merge(t, on=["ticker", "date"], how="outer")


def _market_ticker(dataset_ticker: str, delisted: bool) -> str:
    # a delisted security whose ticker was later reused carries a digit suffix (ADT -> ADT2)
    if delisted:
        m = re.fullmatch(r"([A-Z.\-]*[A-Z])\d+", dataset_ticker)
        if m:
            return m.group(1)
    return dataset_ticker


EXPLICIT, DELISTED_INFERRED, CURRENT_INFERRED = 0, 1, 2  # who wins when a ticker overlaps


def _subtract(vf, vt, cf, ct) -> list[tuple]:
    """Interval [vf, vt] minus [cf, ct] (inclusive; NaT end = open)."""
    end = pd.Timestamp.max.normalize() if pd.isna(vt) else vt
    cend = pd.Timestamp.max.normalize() if pd.isna(ct) else ct
    if cend < vf or cf > end:
        return [(vf, vt)]
    out = []
    if cf > vf:
        out.append((vf, cf - pd.Timedelta(days=1)))
    if cend < end:
        out.append((cend + pd.Timedelta(days=1), vt))
    return out


def _overlap(a_from, a_to, b_from, b_to):
    big = pd.Timestamp.max.normalize()
    lo = max(a_from, b_from)
    hi = min(big if pd.isna(a_to) else a_to, big if pd.isna(b_to) else b_to)
    return (lo, pd.NaT if hi == big else hi) if lo <= hi else None


def resolve_ticker_conflicts(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Make each market ticker belong to at most one security per day.

    1. Higher-priority claims (dated ticker changes, then a delisted holder's own lifetime) keep their
       interval; lower-priority, inferred claims are trimmed around them.
    2. Two *dated* claims that still overlap are a vendor inconsistency (seen in Sharadar: SPAC units
       and shares both labelled with one symbol, OTC and exchange listings sharing a symbol, change
       dates a few days off). Nobody is guessed right: the overlapping days are removed from *every*
       claimant, so resolving that ticker on those days fails loudly instead of returning a wrong
       security. Prices are keyed by permanent id and are unaffected.

    Returns (rows, {"trimmed": n, "ambiguous_tickers": [...], "ambiguous_days_removed": n}).
    """
    kept, trimmed, ambiguous, days_removed = [], 0, [], 0
    for value, g in rows.groupby("value", sort=False):
        if g["security_id"].nunique() < 2:
            kept.append(g)
            continue
        claims: list[list] = []  # [security_id, from, to, row]
        for r in g.sort_values(["priority", "valid_from"]).itertuples(index=False):
            pieces = [(r.valid_from, r.valid_to)]
            if r.priority != EXPLICIT:
                for sid, cf, ct, _ in claims:
                    if sid != r.security_id:
                        pieces = [p for vf, vt in pieces for p in _subtract(vf, vt, cf, ct)]
                if pieces != [(r.valid_from, r.valid_to)]:
                    trimmed += 1
            claims += [[r.security_id, vf, vt, r] for vf, vt in pieces]
        windows = []
        for i, (sa, fa, ta, _) in enumerate(claims):
            for sb, fb, tb, _ in claims[i + 1:]:
                if sa != sb and (w := _overlap(fa, ta, fb, tb)) is not None:
                    windows.append(w)
        if windows:
            ambiguous.append(value)
        for sid, vf, vt, r in claims:
            pieces = [(vf, vt)]
            for wf, wt in windows:
                pieces = [p for a, b in pieces for p in _subtract(a, b, wf, wt)]
            for a, b in pieces:
                kept.append(pd.DataFrame([{**r._asdict(), "valid_from": a, "valid_to": b}]))
            if windows:
                full = ((pd.Timestamp.today().normalize() if pd.isna(vt) else vt) - vf).days + 1
                left = sum(((pd.Timestamp.today().normalize() if pd.isna(b) else b) - a).days + 1 for a, b in pieces)
                days_removed += max(0, full - left)
    out = pd.concat(kept, ignore_index=True) if kept else rows
    return out, {"trimmed": trimmed, "ambiguous_tickers": sorted(ambiguous), "ambiguous_days_removed": days_removed}


def parse_security_master(tickers: pd.DataFrame, actions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """``tickers`` + ``actions`` tables -> the canonical securities / identifiers / events frames."""
    t = tickers[tickers["table"].isin(PRICE_TABLES)].copy()
    t["_rank"] = t["table"].map({k: i for i, k in enumerate(PRICE_TABLES)})
    t = t.sort_values("_rank").drop_duplicates("permaticker", keep="first").drop(columns="_rank")
    t["security_id"] = t["permaticker"].map(security_id)
    t["first"] = _dates(t["firstpricedate"])
    t["last"] = _dates(t["lastpricedate"])
    t["delisted"] = t["isdelisted"].astype(str).str.upper().eq("Y")
    t = t[t["first"].notna()]  # never priced: nothing to trade
    by_ticker = dict(zip(t["ticker"], t["security_id"]))
    a = _clean_actions(actions)
    a = a[a["ticker"].isin(by_ticker)]
    a["security_id"] = a["ticker"].map(by_ticker)

    # --- securities --------------------------------------------------------------------------
    sec = pd.DataFrame({
        "security_id": t["security_id"].values,
        "asset_type": t["category"].map(_asset_type).values,
        "first_session": t["first"].values,
        "last_session": t["last"].where(t["delisted"]).values,
    })
    sec["last_session"] = pd.to_datetime(sec["last_session"]).astype("datetime64[ns]")
    sec["available_at"] = _morning(sec["first_session"])
    gone = sec["last_session"].notna()
    sec.loc[gone, "available_at"] = _evening(sec.loc[gone, "last_session"])
    reason = a[a["action"].isin(DELISTING_REASON)].copy()
    reason["_rank"] = reason["action"].map({k: i for i, k in enumerate(DELISTING_REASON)})
    reason = reason.sort_values("_rank").drop_duplicates("security_id")
    sec["delisting_reason"] = sec["security_id"].map(dict(zip(reason["security_id"], reason["action"].map(DELISTING_REASON))))
    sec.loc[~gone, "delisting_reason"] = None
    cash = a[a["action"] == "acquisitioncash"].groupby("security_id")["value"].sum()
    stock = a[a["action"] == "acquisitionstock"].groupby("security_id")["value"].sum()
    # a cash-only deal's per-share value is known; with a stock leg it needs the acquirer's price
    sec["delisting_value"] = sec["security_id"].map(cash.drop(stock.index, errors="ignore")).astype(float)
    sec["delisting_return"] = np.nan
    sec["source"] = SOURCE

    # --- identifiers -------------------------------------------------------------------------
    rows, tick_rows = [], []
    tick = _pairs(a, "tickerchangefrom", "tickerchangeto", "contraticker")
    names = _pairs(a, "namechangefrom", "namechangeto", "contraname")
    exch = _pairs(a, "exchangefrom", "exchangeto", "contraname")
    for r in t.itertuples():
        sid, first, last = r.security_id, r.first, (r.last if r.delisted else pd.NaT)
        ch = tick[tick["ticker"] == r.ticker]
        prio = EXPLICIT if len(ch) else (DELISTED_INFERRED if r.delisted else CURRENT_INFERRED)
        for value, vf, vt in _paired_history(ch, _market_ticker(r.ticker, r.delisted), first, last, "contraticker"):
            if isinstance(value, str) and value:
                tick_rows.append((sid, "ticker", value, vf, vt, prio))
        for id_type, frame, current in (("name", names, r.name), ("exchange", exch, r.exchange)):
            ch = frame[frame["ticker"] == r.ticker]
            for value, vf, vt in _paired_history(ch, current, first, last, "contraname"):
                if isinstance(value, str) and value:
                    rows.append((sid, id_type, value, vf, vt))
        rows.append((sid, "vendor_id", r.ticker, first, last))
        for id_type, value in (("cik", cik_from_secfilings(r.secfilings)), ("figi", r.figi)):
            if isinstance(value, str) and value and value != "N/A":
                rows.append((sid, id_type, value, first, last))
        for cusip in str(r.cusips or "").split():
            if cusip and cusip != "N/A" and cusip != "nan":
                rows.append((sid, "cusip", cusip, first, last))
    cols = ["security_id", "id_type", "value", "valid_from", "valid_to"]
    tk = pd.DataFrame(tick_rows, columns=cols + ["priority"])
    for c in ("valid_from", "valid_to"):
        tk[c] = pd.to_datetime(tk[c]).astype("datetime64[ns]")
    tk, conflicts = resolve_ticker_conflicts(tk)
    ids = pd.concat([tk.drop(columns="priority"), pd.DataFrame(rows, columns=cols)], ignore_index=True)
    for c in ("valid_from", "valid_to"):
        ids[c] = pd.to_datetime(ids[c]).astype("datetime64[ns]")
    ids = ids.drop_duplicates(["security_id", "id_type", "valid_from"], keep="last")
    ids = ids[ids["valid_to"].isna() | (ids["valid_to"] >= ids["valid_from"])]
    ids["available_at"] = _morning(ids["valid_from"])
    ids["source"] = SOURCE

    # --- events ------------------------------------------------------------------------------
    ev = a[a["action"].isin(EVENT_TYPE)].copy()
    ev["event_type"] = ev["action"].map(EVENT_TYPE)
    ev["counterparty_id"] = ev["contraticker"].map(by_ticker)
    ev["cash_per_share"] = ev["value"].where(ev["action"] == "acquisitioncash")
    ev["shares_per_share"] = ev["value"].where(ev["action"].isin(["acquisitionstock", "spinoff"]))
    ev["detail"] = ev["action"]
    events = (ev.groupby(["security_id", "event_type", "date"], as_index=False)
              .agg(counterparty_id=("counterparty_id", "first"), cash_per_share=("cash_per_share", "sum"),
                   shares_per_share=("shares_per_share", "sum"), detail=("detail", lambda s: ",".join(sorted(set(s))))))
    for c in ("cash_per_share", "shares_per_share"):
        events[c] = events[c].replace(0.0, np.nan)
    events = events.rename(columns={"date": "event_date"})
    events["event_date"] = events["event_date"].astype("datetime64[ns]")
    # delisting-type events are known by the end of the last trading day; others at the open
    late = events["event_type"].isin(["delisting", "bankruptcy", "acquisition", "merger"])
    events["available_at"] = _morning(events["event_date"])
    events.loc[late, "available_at"] = _evening(events.loc[late, "event_date"])
    events["source"] = SOURCE
    events = events[["security_id", "event_type", "event_date", "available_at", "source",
                     "counterparty_id", "cash_per_share", "shares_per_share", "detail"]]
    diagnostics = {
        "securities": len(sec), "delisted": int(gone.sum()),
        "ticker_conflicts_trimmed": conflicts["trimmed"],
        "ambiguous_tickers": conflicts["ambiguous_tickers"],
        "ambiguous_ticker_days_removed": conflicts["ambiguous_days_removed"],
        "with_ticker_change_history": int(tick["ticker"].nunique()),
        "with_cik": int(ids.loc[ids["id_type"] == "cik", "security_id"].nunique()),
    }
    return {"securities": sec.reset_index(drop=True), "security_identifiers": ids.reset_index(drop=True),
            "security_events": events.reset_index(drop=True), "diagnostics": diagnostics}


def parse_bars(sep: pd.DataFrame, ids: dict[str, str], delay_minutes: int = 15) -> pd.DataFrame:
    """``stocks``/``funds`` rows -> unadjusted canonical bars keyed by security_id."""
    cal = get_calendar()
    df = sep[sep["ticker"].isin(ids)].copy()
    df["session"] = _dates(df["date"]).dt.normalize()
    df = df[df["session"].map(cal.is_session)]
    for c in ("open", "high", "low", "close", "volume", "closeunadj"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    factor = (df["closeunadj"] / df["close"]).where(df["close"] > 0)
    out = pd.DataFrame({
        "symbol": df["ticker"].map(ids).values,
        "session": df["session"].values,
        "open": (df["open"] * factor).values,
        "high": (df["high"] * factor).values,
        "low": (df["low"] * factor).values,
        "close": df["closeunadj"].values,
        "volume": (df["volume"] / factor).values,
    })
    out = out.sort_values(["symbol", "session"]).drop_duplicates(["symbol", "session"], keep="last")
    out["available_at"] = cal.daily_bar_available_at(pd.DatetimeIndex(out["session"]), delay_minutes)
    out["source"] = SOURCE
    return out.reset_index(drop=True)


def parse_corporate_actions(actions: pd.DataFrame, ids: dict[str, str]) -> pd.DataFrame:
    """Splits and cash dividends (as paid) keyed by security_id; available at the ex-date open."""
    a = _clean_actions(actions)
    a = a[a["ticker"].isin(ids) & a["action"].isin(["split", "dividend"]) & a["value"].notna()]
    a = a[~((a["action"] == "dividend") & (pd.to_numeric(a["value"], errors="coerce") <= 0))]  # $0 = no payment
    splits = a[a["action"] == "split"]
    out = []
    for tk, g in a.groupby("ticker"):
        sp = splits[splits["ticker"] == tk]
        for r in g.itertuples():
            value = float(r.value)
            if r.action == "dividend":
                # Sharadar's dividend is restated for every later split; undo it to get cash paid then
                later = sp.loc[sp["date"] > r.date, "value"]
                value *= float(later.prod()) if len(later) else 1.0
            out.append((ids[tk], r.date, r.action, value))
    df = pd.DataFrame(out, columns=["symbol", "ex_date", "action", "value"])
    df["ex_date"] = pd.to_datetime(df["ex_date"]).astype("datetime64[ns]")
    df["value"] = df["value"].astype(float)
    df = df.drop_duplicates(["symbol", "ex_date", "action"], keep="last")
    # announcement time unknown: conservatively known at the ex-date open
    df["available_at"] = _morning(df["ex_date"]) if len(df) else pd.Series(dtype="datetime64[ns, UTC]")
    df["source"] = SOURCE
    return df.reset_index(drop=True)


def parse_sp500_membership(sp500: pd.DataFrame, ids: dict[str, str]) -> pd.DataFrame:
    """``sp500`` add/remove events -> membership intervals [start_date, end_date) by security_id.

    Securities already in the index before the table's history starts have no ``added`` row; they open
    at the first quarterly ``historical`` snapshot that lists them (so their true start is unknown and
    earlier). ``end_date`` is the removal's effective date (first session no longer a member).
    """
    s = sp500.copy()
    s["date"] = _dates(s["date"])
    s = s[s["ticker"].isin(ids)]
    first_snapshot = s.loc[s["action"] == "historical", "date"].min()
    rows = []
    for tk, g in s.groupby("ticker"):
        ev = g[g["action"].isin(["added", "removed"])].sort_values("date")
        start = None
        if ev.empty or ev.iloc[0]["action"] == "removed":
            snaps = g.loc[g["action"].isin(["historical", "current"]), "date"]
            if pd.notna(first_snapshot) and (snaps == first_snapshot).any():
                start = first_snapshot
            elif ev.empty and len(snaps):
                start = snaps.min()
        for r in ev.itertuples():
            if r.action == "added":
                if start is None:
                    start = r.date
            elif start is not None:
                rows.append((ids[tk], start, r.date))
                start = None
        if start is not None:
            rows.append((ids[tk], start, pd.NaT))
    m = pd.DataFrame(rows, columns=["symbol", "start_date", "end_date"])
    m.insert(0, "index_id", "SP500")
    for c in ("start_date", "end_date"):
        m[c] = pd.to_datetime(m[c]).astype("datetime64[ns]")
    m["available_at"] = _morning(m["start_date"])
    m["source"] = SOURCE
    return m.drop_duplicates(["index_id", "symbol", "start_date"]).reset_index(drop=True)


def membership_snapshot_mismatches(membership: pd.DataFrame, sp500: pd.DataFrame, ids: dict[str, str]) -> pd.DataFrame:
    """Compare intervals rebuilt from add/remove events with Sharadar's quarterly snapshots.

    Returns one row per (snapshot date, security) where the two disagree. Empty = consistent; this is
    acceptance check 3 (index membership reproduces known history).
    """
    s = sp500.copy()
    s["date"] = _dates(s["date"])
    snaps = s[(s["action"] == "historical") & s["ticker"].isin(ids)]
    out = []
    for d, g in snaps.groupby("date"):
        listed = set(g["ticker"].map(ids))
        m = membership
        active = set(m.loc[(m["start_date"] <= d) & (m["end_date"].isna() | (m["end_date"] > d)), "symbol"])
        out += [(d, sid, "in_snapshot_not_intervals") for sid in listed - active]
        out += [(d, sid, "in_intervals_not_snapshot") for sid in active - listed]
    return pd.DataFrame(out, columns=["date", "security_id", "problem"])


# =============================================================================================
# provider
# =============================================================================================
class SharadarProvider(DataProvider):
    info = ProviderInfo(
        SOURCE, DataLabel.REAL, frozenset(), paid=True,
        notes="Survivorship-free US equities from 1998: SEP prices, actions, S&P 500 history, permaticker master.",
    )

    def __init__(self, api_key: str | None = None, cache_dir: Path | None = None, throttle: float = 0.2):
        self._api_key = api_key
        self.cache_dir = cache_dir or (get_settings().data_dir / "raw" / "sharadar")
        self.throttle = throttle
        self._last = 0.0
        self._frames: dict[str, pd.DataFrame] = {}

    def _key(self) -> str:
        if self._api_key:
            return self._api_key
        k = get_settings().sharadar_api_key
        if not k:
            raise ProviderNotConfigured("SHARADAR_API_KEY is not set")
        return k.get_secret_value()

    def _request(self, table: str, params: dict) -> httpx.Response:
        wait = self.throttle - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(4):
            r = httpx.get(f"{BASE_URL}/data/{table}", params={"api_key": self._key(), **params},
                          timeout=300.0, follow_redirects=True)
            self._last = time.monotonic()
            if r.status_code == 429 or r.status_code >= 500:  # pragma: no cover - network
                time.sleep(2 ** attempt)
                continue
            if r.status_code in (401, 403):
                hint = ""
                if "free tier" in r.text or "includes this table" in r.text:
                    hint = (f" — the subscription on this key does not include the '{table}' table "
                            "(prices need the Prices or Bundle plan; Fundamentals has no prices)")
                raise ProviderNotConfigured(f"Sharadar refused the request ({r.status_code}): {r.text[:120]}{hint}")
            if r.is_error:
                # never let the key reach logs or tracebacks (httpx errors include the full URL)
                raise RuntimeError(f"Sharadar {table}: HTTP {r.status_code}: {redact(r.text[:300], self._key())}")
            return r
        raise RuntimeError(f"Sharadar {table}: repeated server errors")  # pragma: no cover

    def query(self, table_name: str, /, **params) -> pd.DataFrame:
        """A filtered slice (CSV), paged with limit/skip. Use :meth:`bulk` for whole tables."""
        frames, skip = [], 0
        while True:
            r = self._request(table_name, {**params, "limit": PAGE, "skip": skip, "format": "csv"})
            df = pd.read_csv(io.StringIO(r.text), dtype={"ticker": str, "contraticker": str})
            frames.append(df)
            if len(df) < PAGE:
                break
            skip += PAGE
        return pd.concat(frames, ignore_index=True)

    def bulk(self, table: str, years: str = "full", refresh: bool = False) -> pd.DataFrame:
        """Whole table, downloaded once per day to ``data/raw/sharadar`` (git-ignored) and cached."""
        if f"bulk:{table}" in self._frames and not refresh:
            return self._frames[f"bulk:{table}"]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached = sorted(self.cache_dir.glob(f"{table}_{years}_*.zip"))
        path = cached[-1] if cached and not refresh else \
            self.cache_dir / f"{table}_{years}_{pd.Timestamp.now(tz=NY):%Y%m%d}.zip"
        if refresh or not path.exists():
            r = self._request(table, {"years": years})
            path.write_bytes(r.content)
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            with z.open(name) as f:
                df = pd.read_csv(f, dtype={"ticker": str, "contraticker": str}, low_memory=False)
        self._frames[f"bulk:{table}"] = df
        return df

    def bulk_path(self, table: str, years: str = "full", refresh: bool = False) -> Path:
        """The newest cached bulk zip for ``table`` (git-ignored cache); downloads today's copy only if
        none is cached or ``refresh``, so derived datasets built on different days share one vintage."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cached = sorted(self.cache_dir.glob(f"{table}_{years}_*.zip"))
        if cached and not refresh:
            return cached[-1]
        path = self.cache_dir / f"{table}_{years}_{pd.Timestamp.now(tz=NY):%Y%m%d}.zip"
        if not path.exists():
            tmp = path.with_suffix(".part")
            tmp.write_bytes(self._request(table, {"years": years}).content)
            tmp.rename(path)
        return path

    def read_bulk(self, table: str, columns: list[str], tickers: set[str] | None = None,
                  since: str | None = None) -> pd.DataFrame:
        """Selected columns of a large bulk table (pyarrow; filtered by ticker and date)."""
        import pyarrow.csv as pc

        with zipfile.ZipFile(self.bulk_path(table)) as z, z.open(z.namelist()[0]) as f:
            df = pc.read_csv(f, convert_options=pc.ConvertOptions(include_columns=columns)).to_pandas()
        if "date" in df:
            df["date"] = pd.to_datetime(df["date"])
            if since is not None:
                df = df[df["date"] >= pd.Timestamp(since)]
        if tickers is not None:
            df = df[df["ticker"].isin(tickers)]
        return df.reset_index(drop=True)

    def get_us_size_universe(self, since: str = "2001-09-01", **kw) -> tuple[Dataset, Dataset]:
        """All US-listed domestic common stocks ranked monthly by market cap (see ``us_universe``).
        Returns (index_membership with US_LARGE_PIT / US_SMALL_PIT, month-end market_caps)."""
        from quantlab.data.us_universe import monthly_size_membership

        tk = self.tickers()
        common = tk[(tk["table"] == "stocks") & tk["category"].str.startswith("Domestic Common Stock", na=False)
                    & (tk["exchange"] != "OTC")]
        ids = self.ids()
        keep = set(common["ticker"]) & set(ids)
        sep = self.read_bulk("SEP", ["ticker", "date", "closeunadj", "volume"], keep, since)
        day = self.read_bulk("DAILY", ["ticker", "date", "marketcap"], keep, since)
        px = sep.pivot_table(index="date", columns="ticker", values="closeunadj").astype("float32")
        dv = sep.assign(dv=sep["closeunadj"] * sep["volume"]).pivot_table(index="date", columns="ticker", values="dv")
        cap = day.pivot_table(index="date", columns="ticker", values="marketcap") * 1e6  # Sharadar: US$ millions
        cal = get_calendar()
        px = px[[cal.is_session(d) for d in px.index]]
        dv, cap = dv.reindex_like(px).astype("float32"), cap.reindex_like(px).astype("float32")
        member, snap = monthly_size_membership(px, dv, cap, source=SOURCE,
                                               delay_minutes=get_settings().bar_publication_delay_min, **kw)
        member["symbol"] = member["symbol"].map(ids)
        snap["symbol"] = snap["symbol"].map(ids)
        prov = Provenance(DataLabel.REAL, SOURCE)
        return Dataset("index_membership", member, prov), Dataset("market_caps", snap, prov)

    def get_us_micro_universe(self, since: str = "2001-09-01", **kw) -> tuple[Dataset, Dataset]:
        """Microcaps below the large/small universe (``us_universe.monthly_micro_membership``): same
        stock list and inputs as :meth:`get_us_size_universe`. Returns (US_MICRO_PIT membership, caps)."""
        from quantlab.data.us_universe import monthly_micro_membership

        tk = self.tickers()
        common = tk[(tk["table"] == "stocks") & tk["category"].str.startswith("Domestic Common Stock", na=False)
                    & (tk["exchange"] != "OTC")]
        ids = self.ids()
        keep = set(common["ticker"]) & set(ids)
        sep = self.read_bulk("SEP", ["ticker", "date", "closeunadj", "volume"], keep, since)
        day = self.read_bulk("DAILY", ["ticker", "date", "marketcap"], keep, since)
        px = sep.pivot_table(index="date", columns="ticker", values="closeunadj").astype("float32")
        dv = sep.assign(dv=sep["closeunadj"] * sep["volume"]).pivot_table(index="date", columns="ticker", values="dv")
        cap = day.pivot_table(index="date", columns="ticker", values="marketcap") * 1e6
        cal = get_calendar()
        px = px[[cal.is_session(d) for d in px.index]]
        dv, cap = dv.reindex_like(px).astype("float32"), cap.reindex_like(px).astype("float32")
        member, snap = monthly_micro_membership(px, dv, cap, source=SOURCE,
                                                delay_minutes=get_settings().bar_publication_delay_min, **kw)
        member["symbol"] = member["symbol"].map(ids)
        snap["symbol"] = snap["symbol"].map(ids)
        prov = Provenance(DataLabel.REAL, SOURCE)
        return Dataset("index_membership", member, prov), Dataset("market_caps", snap, prov)

    def get_daily_bars_bulk(self, symbols: list[str], since: str) -> Dataset:
        """Daily bars from the bulk stock-price file (for thousands of securities; funds via the API)."""
        tks = set(self._to_dataset_tickers(symbols))
        table_of = dict(zip(self.tickers()["ticker"], self.tickers()["table"]))
        stocks = {t for t in tks if table_of.get(t) == "stocks"}
        sep = self.read_bulk("SEP", ["ticker", "date", "open", "high", "low", "close", "volume", "closeunadj"],
                             stocks, since)
        frames = [sep]
        for batch in ticker_batches(sorted(tks - stocks)):
            frames.append(self.query("funds", ticker=",".join(batch), **{"from": since}))
        bars = parse_bars(pd.concat(frames, ignore_index=True), self.ids(), get_settings().bar_publication_delay_min)
        return Dataset("bars_daily", bars, Provenance(DataLabel.REAL, SOURCE))

    def _table(self, table: str) -> pd.DataFrame:
        """Whole small table: bulk with a real key; the free test key cannot bulk, so page a sample."""
        try:
            return self.bulk(table)
        except ProviderNotConfigured:
            if self._key() != TEST_KEY:
                raise
            return self.query(table, **{"from": "1997-01-01"})

    # --- reference tables --------------------------------------------------------------------
    def tickers(self) -> pd.DataFrame:
        """The securities master snapshot (price tables only).

        Prefer the bulk file. Paging the whole table with limit/skip is NOT stable (rows repeat and go
        missing across pages under the default sort), so the fallback pages each price table sorted by
        its unique ``permaticker``. The free test key cannot use bulk, so it always takes the fallback.
        """
        if "tickers" not in self._frames:
            try:
                t = self.bulk("tickers")
            except ProviderNotConfigured:
                t = pd.concat([self.query("tickers", table=tb, sort="permaticker.asc") for tb in PRICE_TABLES],
                              ignore_index=True)
            t = t[t["table"].isin(PRICE_TABLES)].reset_index(drop=True)
            if t.duplicated(["table", "permaticker"]).any():
                raise RuntimeError("Sharadar tickers: duplicate (table, permaticker) rows — unstable download")
            self._frames["tickers"] = t
        return self._frames["tickers"]

    def ids(self) -> dict[str, str]:
        return ticker_map(self.tickers())

    def _to_dataset_tickers(self, symbols: list[str]) -> list[str]:
        """Accept dataset tickers or SHARADAR:<permaticker> ids."""
        inv = {v: k for k, v in self.ids().items()}
        return [inv.get(s, s) for s in symbols]

    # --- capabilities ------------------------------------------------------------------------
    def get_security_master(self) -> dict[str, Dataset]:
        frames = parse_security_master(self.tickers(), self._table("actions"))
        self.last_diagnostics = frames.pop("diagnostics")
        return {name: Dataset(name, df, Provenance(DataLabel.REAL, SOURCE)) for name, df in frames.items()}

    def get_daily_bars(self, symbols, start, end):
        frames = []
        tks = self._to_dataset_tickers(symbols)
        table_of = dict(zip(self.tickers()["ticker"], self.tickers()["table"]))  # stocks vs funds (ETFs)
        for table in PRICE_TABLES:
            part = [t for t in tks if table_of.get(t, "stocks") == table]
            for batch in ticker_batches(part):
                frames.append(self.query(table, ticker=",".join(batch), **{"from": start, "to": end}))
        sep = pd.concat(frames, ignore_index=True)
        bars = parse_bars(sep, self.ids(), get_settings().bar_publication_delay_min)
        return Dataset("bars_daily", bars, Provenance(DataLabel.REAL, SOURCE))

    def get_corporate_actions(self, symbols, start, end):
        tks = self._to_dataset_tickers(symbols)
        frames = [self.query("actions", ticker=",".join(b), **{"from": "1997-01-01", "to": end})
                  for b in ticker_batches(tks)]
        acts = parse_corporate_actions(pd.concat(frames, ignore_index=True), self.ids())
        acts = acts[(acts["ex_date"] >= pd.Timestamp(start)) & (acts["ex_date"] <= pd.Timestamp(end))]
        return Dataset("corporate_actions", acts.reset_index(drop=True), Provenance(DataLabel.REAL, SOURCE))

    def get_index_membership(self, index_id: str) -> Dataset:
        if index_id.upper() not in ("SP500", "S&P500", "SPX"):
            raise ValueError(f"Sharadar only provides S&P 500 membership, not {index_id!r}")
        m = parse_sp500_membership(self._table("sp500"), self.ids())
        return Dataset("index_membership", m, Provenance(DataLabel.REAL, SOURCE))
