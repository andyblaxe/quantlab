"""Point-in-time US stock universes by size (all listed common stocks, delisted ones included).

Reconstituted monthly, like a Russell index but every month: on the last session of each month,
using only data known at that close, every domestic common stock that

* traded that day at a raw (unadjusted) price >= ``min_price``,
* has a median daily dollar volume >= ``min_adv`` over the last ``adv_window`` sessions,
* has at least ``min_history`` sessions of trading history, and
* has a market capitalisation of at least ``min_mcap`` that day (US$50M by default; smaller values
  are mostly stale share counts),

is ranked by market capitalisation. Ranks 1..``large_n`` form ``US_LARGE_PIT``; ranks
``large_n``+1..``total_n`` form ``US_SMALL_PIT`` (a Russell 2000-like small-cap set). Membership runs
from the next session to the session after the next month end, and is available from that month-end
close (``available_at``), so a strategy can never use a rank before it could have been computed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.calendar import get_calendar

US_LARGE = "US_LARGE_PIT"
US_SMALL = "US_SMALL_PIT"
US_MICRO = "US_MICRO_PIT"


def month_end_sessions(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(sessions, index=sessions)
    return pd.DatetimeIndex(s.groupby([sessions.year, sessions.month]).max().to_numpy())


def monthly_size_membership(px: pd.DataFrame, dollar_volume: pd.DataFrame, market_cap: pd.DataFrame, *,
                            large_n: int = 1000, total_n: int = 3000, min_price: float = 3.0,
                            min_adv: float = 1e6, min_mcap: float = 5e7, adv_window: int = 63, min_history: int = 63,
                            delay_minutes: int = 15, source: str = "derived") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Membership intervals (INDEX_MEMBERSHIP schema) and the month-end market-cap snapshots used.

    ``px``/``dollar_volume``/``market_cap``: sessions x symbols, raw close, raw close x raw volume and
    market cap in dollars (NaN where unknown). All three must share the same index and columns.
    """
    sessions = pd.DatetimeIndex(px.index)
    adv = dollar_volume.rolling(adv_window, min_periods=int(adv_window * 0.65)).median()
    history = px.notna().cumsum()
    mcap = market_cap.ffill(limit=5)  # a stale cap is allowed for a few sessions, no more
    ends = month_end_sessions(sessions)
    pos = sessions.get_indexer(ends)
    rows, snaps = [], []
    for k, (m, i) in enumerate(zip(ends, pos)):
        p, a, h, c = px.iloc[i], adv.iloc[i], history.iloc[i], mcap.iloc[i]
        ok = (p >= min_price) & (a >= min_adv) & (h >= min_history) & c.notna() & (c >= min_mcap)
        cap = c[ok].sort_values(ascending=False, kind="mergesort")
        cap = cap.iloc[:total_n]
        if not len(cap):
            continue
        start = sessions[i + 1] if i + 1 < len(sessions) else None
        if start is None:
            continue
        end = sessions[pos[k + 1] + 1] if k + 1 < len(pos) and pos[k + 1] + 1 < len(sessions) else pd.NaT
        rank = np.arange(1, len(cap) + 1)
        for sym, r in zip(cap.index, rank):
            rows.append((US_LARGE if r <= large_n else US_SMALL, sym, start, end, m))
        snaps.append(pd.DataFrame({"symbol": cap.index, "session": m, "market_cap": cap.to_numpy()}))
    raw = pd.DataFrame(rows, columns=["index_id", "symbol", "start_date", "end_date", "month_end"])
    cal = get_calendar()
    member = _collapse(raw)
    member["available_at"] = cal.daily_bar_available_at(pd.DatetimeIndex(member.pop("month_end")), delay_minutes)
    member["source"] = source
    snap = pd.concat(snaps, ignore_index=True) if snaps else pd.DataFrame(columns=["symbol", "session", "market_cap"])
    snap["available_at"] = cal.daily_bar_available_at(pd.DatetimeIndex(snap["session"]), delay_minutes)
    snap["source"] = source
    return member.reset_index(drop=True), snap


def _collapse(raw: pd.DataFrame) -> pd.DataFrame:
    """Merge consecutive monthly intervals of the same (index, symbol); keep the first month end."""
    if raw.empty:
        return raw
    raw = raw.sort_values(["index_id", "symbol", "start_date"])
    out = []
    for (idx, sym), g in raw.groupby(["index_id", "symbol"], sort=False):
        cur = None
        for r in g.itertuples(index=False):
            if cur is not None and pd.notna(cur[3]) and cur[3] == r.start_date:
                cur[3] = r.end_date
            else:
                if cur is not None:
                    out.append(tuple(cur))
                cur = [idx, sym, r.start_date, r.end_date, r.month_end]
        out.append(tuple(cur))
    return pd.DataFrame(out, columns=raw.columns)


def monthly_micro_membership(px: pd.DataFrame, dollar_volume: pd.DataFrame, market_cap: pd.DataFrame, *,
                             micro_n: int = 3000, min_price: float = 3.0, min_adv: float = 2e5,
                             min_mcap: float = 2e7, base_total_n: int = 3000, base_min_adv: float = 1e6,
                             base_min_mcap: float = 5e7, adv_window: int = 63, min_history: int = 63,
                             delay_minutes: int = 15, source: str = "derived") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Microcaps (US_MICRO_PIT): each month end, stocks passing the looser liquidity filters (price >=
    min_price, ADV >= min_adv, cap >= min_mcap) that are NOT in that month's large/small universe (the
    ``monthly_size_membership`` top ``base_total_n`` under its own filters), the largest ``micro_n`` by
    cap. Same timing as ``monthly_size_membership``."""
    sessions = pd.DatetimeIndex(px.index)
    adv = dollar_volume.rolling(adv_window, min_periods=int(adv_window * 0.65)).median()
    history = px.notna().cumsum()
    mcap = market_cap.ffill(limit=5)
    ends = month_end_sessions(sessions)
    pos = sessions.get_indexer(ends)
    rows, snaps = [], []
    for k, (m, i) in enumerate(zip(ends, pos)):
        p, a, h, c = px.iloc[i], adv.iloc[i], history.iloc[i], mcap.iloc[i]
        base_ok = (p >= min_price) & (a >= base_min_adv) & (h >= min_history) & c.notna() & (c >= base_min_mcap)
        base = set(c[base_ok].sort_values(ascending=False, kind="mergesort").index[:base_total_n])
        ok = (p >= min_price) & (a >= min_adv) & (h >= min_history) & c.notna() & (c >= min_mcap)
        cap = c[ok & ~c.index.isin(base)].sort_values(ascending=False, kind="mergesort").iloc[:micro_n]
        if not len(cap) or i + 1 >= len(sessions):
            continue
        start = sessions[i + 1]
        end = sessions[pos[k + 1] + 1] if k + 1 < len(pos) and pos[k + 1] + 1 < len(sessions) else pd.NaT
        rows += [(US_MICRO, sym, start, end, m) for sym in cap.index]
        snaps.append(pd.DataFrame({"symbol": cap.index, "session": m, "market_cap": cap.to_numpy()}))
    raw = pd.DataFrame(rows, columns=["index_id", "symbol", "start_date", "end_date", "month_end"])
    cal = get_calendar()
    member = _collapse(raw)
    member["available_at"] = cal.daily_bar_available_at(pd.DatetimeIndex(member.pop("month_end")), delay_minutes)
    member["source"] = source
    snap = pd.concat(snaps, ignore_index=True) if snaps else pd.DataFrame(columns=["symbol", "session", "market_cap"])
    snap["available_at"] = cal.daily_bar_available_at(pd.DatetimeIndex(snap["session"]), delay_minutes)
    snap["source"] = source
    return member.reset_index(drop=True), snap
