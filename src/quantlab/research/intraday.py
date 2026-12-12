"""Intraday-window research on minute bars (Tiingo IEX cache), for daily strategies that trade a fixed
part of each session using information from earlier the same session.

Timing (per session t, New York clock, early closes respected):

* signal window: the previous session's close -> ``signal_minutes`` after the open. The price at the
  end of the window is the close of the last minute bar that ends by then (it must start within the
  last 5 minutes of the window). Known at open + ``signal_minutes``.
* trade window: ``trade_minutes`` before the close -> the close. Entry is the open of the first bar
  starting in the first 5 minutes of the window; exit is the close of the last bar starting in the
  final 5 minutes of the session.

The signal window always ends before the trade window starts (checked), so nothing from the trade
window is used to decide it. The previous close is the consolidated raw close from the daily store,
put into today's share terms with the corporate-action factor change on ex-dates (a dividend or split
is not a return). Minute bars are read from the local cache only; this module never downloads.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.backtest.costs import CostModel
from quantlab.calendar import get_calendar
from quantlab.data.providers.intraday_common import build_intraday_frame

INTRADAY_UNIVERSE = "intraday_etfs"
INTRADAY_SYMBOLS = ["SPY", "QQQ", "IWM"]
GUARD_MIN = 5  # a window-edge price must come from a bar within 5 minutes of the edge


def read_cached_minutes(symbols: list[str], start: str, end: str, cache_dir: Path) -> pd.DataFrame:
    """Regular-session minute bars from cached month windows (``{SYM}/1min_YYYYMMDD_YYYYMMDD.json``)
    that start on or before ``end``; bars after ``end`` are dropped. Reads files only."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    frames = []
    for sym in symbols:
        for f in sorted((Path(cache_dir) / sym.upper()).glob("1min_*.json")):
            _, ws, we = f.stem.split("_")
            if pd.Timestamp(ws) > e or pd.Timestamp(we) < s:
                continue
            rows = json.loads(f.read_text())
            if not rows:
                continue
            raw = pd.DataFrame(rows).rename(columns={"date": "timestamp"})
            frames.append(build_intraday_frame(raw, sym.upper(), "tiingo_iex", 1, regular_only=True))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["session"] >= s) & (df["session"] <= e)]
    return df.drop_duplicates(["symbol", "bar_start"]).reset_index(drop=True)


def window_prices(minutes: pd.DataFrame, signal_minutes: int, trade_minutes: int) -> pd.DataFrame:
    """One row per (symbol, session): ``sig_px`` (price at open + signal_minutes), ``entry_px`` (close -
    trade_minutes) and ``exit_px`` (the close). NaN where the guard bars are missing."""
    if not signal_minutes < 390 - trade_minutes:
        raise ValueError("the signal window must end before the trade window starts")
    cal = get_calendar()
    df = minutes[["symbol", "session", "bar_start", "open", "close"]].copy()
    sess = pd.DatetimeIndex(sorted(df["session"].unique()))
    opens = pd.Series(cal.session_opens(sess), index=sess)
    closes = pd.Series(cal.session_closes(sess), index=sess)
    o = opens.reindex(df["session"]).to_numpy()
    c = closes.reindex(df["session"]).to_numpy()
    bs = df["bar_start"].to_numpy()
    m_open = (bs - o) / np.timedelta64(1, "m")   # minutes since the open at bar start
    m_close = (c - bs) / np.timedelta64(1, "m")  # minutes from bar start to the close
    sig_end = signal_minutes
    out = []
    sig = df[(m_open < sig_end) & (m_open >= sig_end - GUARD_MIN)]
    out.append(sig.sort_values("bar_start").groupby(["symbol", "session"])["close"].last().rename("sig_px"))
    ent = df[(m_close <= trade_minutes) & (m_close > trade_minutes - GUARD_MIN)]
    out.append(ent.sort_values("bar_start").groupby(["symbol", "session"])["open"].first().rename("entry_px"))
    ex = df[m_close <= GUARD_MIN]
    out.append(ex.sort_values("bar_start").groupby(["symbol", "session"])["close"].last().rename("exit_px"))
    # on early-close days the trade window must still start after the signal window ends
    w = pd.concat(out, axis=1)
    short = (closes - opens) / pd.Timedelta(minutes=1) - trade_minutes <= signal_minutes
    bad = w.index.get_level_values("session").isin(short[short].index)
    w.loc[bad, ["entry_px", "exit_px"]] = np.nan
    return w


def add_intraday_panels(panel: dict[str, pd.DataFrame], minutes: pd.DataFrame,
                        signal_minutes: tuple[int, ...], trade_minutes: tuple[int, ...]) -> None:
    """Adds ``ih_first_{W}`` (previous close -> open + W minutes, dividend/split-neutral),
    ``ih_entry_{T}`` and ``ih_exit`` (raw prices) for every W in signal_minutes, T in trade_minutes."""
    idx, cols = panel["close"].index, panel["close"].columns
    f = panel["close"] / panel["raw_close"]  # adjustment factor; changes only on ex-dates
    prev_eq = panel["raw_close"].shift(1) * f.shift(1) / f  # yesterday's close in today's share terms
    for t in trade_minutes:
        for w in signal_minutes:
            wp = window_prices(minutes, w, t)
            sig = wp["sig_px"].unstack("symbol").reindex(index=idx, columns=cols)
            panel[f"ih_first_{w}"] = sig / prev_eq - 1.0
            panel[f"ih_entry_{t}"] = wp["entry_px"].unstack("symbol").reindex(index=idx, columns=cols)
            panel["ih_exit"] = wp["exit_px"].unstack("symbol").reindex(index=idx, columns=cols)


def intraday_window_run(panel, params, symbols, cost: CostModel, capital: float, max_concurrent: int):
    """Trade each session's last ``trade_minutes`` in the direction of the same session's return from
    the previous close to ``signal_minutes`` after the open (Gao, Han, Li & Zhou 2018). One round trip
    per symbol per traded session, equal slots; |signal| <= ``min_abs_signal`` -> no trade."""
    from quantlab.research.strategies import StrategyRun

    w, t = int(params.get("signal_minutes", 30)), int(params.get("trade_minutes", 30))
    if not w < 390 - t:
        raise ValueError("the signal window must end before the trade window starts")
    thr = float(params.get("min_abs_signal", 0.0))
    sig = panel[f"ih_first_{w}"][symbols]
    ent, ex = panel[f"ih_entry_{t}"][symbols], panel["ih_exit"][symbols]
    # liquidity inputs from completed sessions only
    adv = panel["dollar_volume"][symbols].rolling(20, min_periods=1).mean().shift(1)
    dvol = panel["ret"][symbols].rolling(21, min_periods=5).std().shift(1)
    d = np.sign(sig).where(sig.abs() > thr)
    gross = d * (ex / ent - 1.0)
    ok = gross.notna() & (d != 0)
    idx = sig.index
    notional = capital / max_concurrent
    rows = []
    for sym in symbols:
        m = ok[sym].to_numpy()
        if not m.any():
            continue
        i = np.nonzero(m)[0]
        a = adv[sym].to_numpy()[i]
        a = np.where(np.isfinite(a) & (a > 0), a, np.inf)
        cf = cost.round_trip_frac(notional, ent[sym].to_numpy()[i], a, np.nan_to_num(dvol[sym].to_numpy()[i]))
        g = gross[sym].to_numpy()[i]
        rows.append(pd.DataFrame({"symbol": sym, "signal_session": idx[i], "entry_session": idx[i],
                                  "exit_session": idx[i], "direction": d[sym].to_numpy()[i],
                                  "entry_price_raw": ent[sym].to_numpy()[i], "gross_ret": g, "cost_frac": cf,
                                  "net_ret": g - cf, "participation": notional / a}))
    cols = ["symbol", "signal_session", "entry_session", "exit_session", "direction", "entry_price_raw", "gross_ret",
            "cost_frac", "net_ret", "participation"]
    tr = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)
    tr = tr.sort_values(["entry_session", "symbol"]).reset_index(drop=True)
    n = max(len(symbols), 1)
    dg = tr.groupby("exit_session")["gross_ret"].sum().reindex(idx, fill_value=0.0) / n
    dn = tr.groupby("exit_session")["net_ret"].sum().reindex(idx, fill_value=0.0) / n
    return StrategyRun(tr, dg, dn, "segment", {"segment": "intraday_window", "round_trips_per_day": 1,
                                               "signal_minutes": w, "trade_minutes": t})


def intraday_etf_data(end: str = "2018-12-31", signal_minutes: tuple[int, ...] = (15, 30, 60),
                      trade_minutes: tuple[int, ...] = (30,)):
    """The ETF program's daily data plus intraday-window panels for SPY, QQQ and IWM, built from minute
    bars through ``end`` only (development years; the untouched partition is never read)."""
    from quantlab.config import get_settings
    from quantlab.research.session import real_data

    data = real_data()
    cache = get_settings().data_dir / "raw" / "tiingo_iex"
    mins = read_cached_minutes(INTRADAY_SYMBOLS, "2016-12-01", end, cache)
    if mins.empty:
        raise RuntimeError("no cached minute bars for the intraday ETFs")
    add_intraday_panels(data.panel, mins, signal_minutes, trade_minutes)
    data.universes[INTRADAY_UNIVERSE] = list(INTRADAY_SYMBOLS)
    data.universe_flags.setdefault(INTRADAY_UNIVERSE, [])
    data.dataset_hashes["tiingo_iex_minutes"] = (f"cache:{len(mins)}rows:"
                                                 f"{mins['session'].min():%Y-%m-%d}..{mins['session'].max():%Y-%m-%d}")
    return data
