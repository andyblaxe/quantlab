"""Shared normalisation for intraday (minute) bar providers.

Every intraday adapter turns its vendor rows into the canonical ``bars_intraday`` frame here, so the
session logic (exchange calendar, half days, regular-session flag) lives in one place:

* ``bar_start`` — UTC, start of the bar (vendors label minute bars by their start: the first regular
  bar of a normal day is 13:30/14:30 UTC = 09:30 ET);
* ``bar_end`` = ``bar_start`` + bar length; ``available_at`` = ``bar_end`` (a completed bar is known when
  it closes; the free feeds are real-time, so no publication delay is added);
* ``session`` — the XNYS session date the bar falls on (by its New York date), NaT if that date is not
  a trading day;
* ``regular_session`` — True when ``session open <= bar_start < session close``, from the real calendar,
  so early closes (13:00 ET) end the regular session correctly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.calendar import get_calendar

NY = "America/New_York"

INTRADAY_COLUMNS = ["symbol", "bar_start", "bar_end", "open", "high", "low", "close", "volume",
                    "session", "regular_session", "available_at", "source"]

FREQ_MINUTES = {"1min": 1, "5min": 5, "15min": 15, "30min": 30, "1hour": 60}


def freq_minutes(freq: str) -> int:
    if freq not in FREQ_MINUTES:
        raise ValueError(f"unsupported intraday frequency {freq!r}; one of {sorted(FREQ_MINUTES)}")
    return FREQ_MINUTES[freq]


def empty_intraday() -> pd.DataFrame:
    return pd.DataFrame({
        "symbol": pd.Series(dtype="object"),
        "bar_start": pd.Series(dtype="datetime64[ns, UTC]"),
        "bar_end": pd.Series(dtype="datetime64[ns, UTC]"),
        **{c: pd.Series(dtype="float64") for c in ["open", "high", "low", "close", "volume"]},
        "session": pd.Series(dtype="datetime64[ns]"),
        "regular_session": pd.Series(dtype="bool"),
        "available_at": pd.Series(dtype="datetime64[ns, UTC]"),
        "source": pd.Series(dtype="object"),
    })


def session_flags(bar_start: pd.Series, bar_minutes: int = 1) -> tuple[pd.Series, pd.Series]:
    """(session date or NaT, regular-session flag) for UTC bar start times."""
    cal = get_calendar()
    ny_date = bar_start.dt.tz_convert(NY).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    uniq = pd.DatetimeIndex(ny_date.unique())
    is_sess = pd.Series({d: cal.is_session(d) for d in uniq}, dtype=bool)
    sess_days = pd.DatetimeIndex([d for d in uniq if is_sess[d]])
    opens = pd.Series(cal.session_opens(sess_days), index=sess_days)
    closes = pd.Series(cal.session_closes(sess_days), index=sess_days)
    in_sess = pd.Series(is_sess.reindex(ny_date.values).fillna(False).astype(bool).values, index=ny_date.index)
    session = ny_date.where(in_sess)
    # NaT for non-session days (comparisons with NaT are False)
    o = pd.Series(opens.reindex(ny_date.values).array, index=ny_date.index)
    c = pd.Series(closes.reindex(ny_date.values).array, index=ny_date.index)
    # a bar is regular when it lies entirely inside [open, close)
    end = bar_start + pd.Timedelta(minutes=bar_minutes)
    regular = in_sess & (bar_start >= o) & (end <= c)
    return session.astype("datetime64[ns]"), regular.fillna(False).astype(bool)


def build_intraday_frame(raw: pd.DataFrame, symbol: str, source: str, bar_minutes: int = 1,
                         regular_only: bool = True) -> pd.DataFrame:
    """``raw`` has columns ``timestamp`` (anything ``pd.to_datetime(utc=True)`` reads) and OHLCV."""
    if raw is None or raw.empty:
        return empty_intraday()
    df = pd.DataFrame({"bar_start": pd.to_datetime(raw["timestamp"], utc=True).astype("datetime64[ns, UTC]")})
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(raw[c], errors="coerce").astype(float) if c in raw else np.nan
    df = df.sort_values("bar_start").drop_duplicates("bar_start", keep="last").reset_index(drop=True)
    df["session"], df["regular_session"] = session_flags(df["bar_start"], bar_minutes)
    if regular_only:
        df = df[df["regular_session"]].reset_index(drop=True)
    df["symbol"] = symbol
    df["bar_end"] = df["bar_start"] + pd.Timedelta(minutes=bar_minutes)
    df["available_at"] = df["bar_end"]
    df["source"] = source
    return df[INTRADAY_COLUMNS]


def coverage_stats(df: pd.DataFrame, bar_minutes: int = 1) -> dict:
    """Aggregate coverage of regular-session bars per symbol: sessions present/missing, bars per session."""
    cal = get_calendar()
    out = {}
    reg = df[df["regular_session"]] if "regular_session" in df else df
    for sym, g in reg.groupby("symbol"):
        first, last = g["session"].min(), g["session"].max()
        expected = cal.sessions(first, last)
        per = g.groupby("session").size()
        full = {d: int(round((cal.session_close(d) - cal.session_open(d)).total_seconds() / 60 / bar_minutes))
                for d in per.index}
        short = sum(1 for d, n in per.items() if n < full[d])
        out[sym] = {
            "first_bar": str(g["bar_start"].min()), "last_bar": str(g["bar_start"].max()),
            "sessions": int(len(per)), "missing_sessions": int(len(expected.difference(per.index))),
            "bars": int(len(g)), "bars_per_session_median": float(per.median()),
            "bars_per_session_min": int(per.min()), "sessions_with_missing_minutes": int(short),
            "missing_minutes": int(sum(full[d] - n for d, n in per.items() if n < full[d])),
        }
    return out
