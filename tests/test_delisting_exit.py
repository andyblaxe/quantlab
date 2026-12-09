"""Trades open when a security delists must exit at its last close, never vanish."""

import numpy as np
import pandas as pd

from quantlab.backtest.costs import COST_PROFILES
from quantlab.backtest.trades import TradeConfig, generate_trades
from quantlab.calendar import get_calendar
from quantlab.data.adjust import build_panel


def _panel(n_live: int, halt: tuple[int, int] | None = None):
    cal = get_calendar()
    sessions = cal.sessions("2020-01-02", "2020-03-31")
    rows = []
    for i, s in enumerate(sessions):
        for sym, live in (("DEAD", n_live), ("ALIVE", len(sessions))):
            if i >= live or (sym == "DEAD" and halt and halt[0] <= i < halt[1]):
                continue
            px = 100.0 * (0.98 ** i) if sym == "DEAD" else 50.0
            rows.append((sym, s, px, px, px, px, 1e6))
    bars = pd.DataFrame(rows, columns=["symbol", "session", "open", "high", "low", "close", "volume"])
    bars["available_at"] = cal.daily_bar_available_at(pd.DatetimeIndex(bars["session"]))
    bars["source"] = "test"
    return build_panel(bars), sessions


def _signal(panel, sessions, at: int):
    sig = pd.DataFrame(0.0, index=sessions, columns=panel["close"].columns)
    sig.iloc[at, sig.columns.get_loc("DEAD")] = 1.0
    return sig


def test_trade_into_a_delisting_exits_at_last_close():
    panel, sessions = _panel(n_live=20)
    tr, _ = generate_trades(panel, _signal(panel, sessions, 15), TradeConfig(holding=10), COST_PROFILES["frictionless"])
    assert len(tr) == 1, "the trade must not be dropped"
    t = tr.iloc[0]
    assert t["delisted_exit"] and not t["delayed_exit"]
    assert t["exit_session"] == sessions[19]  # its last bar
    assert np.isclose(t["gross_ret"], 0.98 ** 19 / 0.98 ** 16 - 1)  # entry next open (day 16) -> last close


def test_delisting_near_data_end_is_still_counted():
    panel, sessions = _panel(n_live=len(sessions_n := get_calendar().sessions("2020-01-02", "2020-03-31")) - 3)
    at = len(sessions_n) - 6
    tr, _ = generate_trades(panel, _signal(panel, sessions, at), TradeConfig(holding=10), COST_PROFILES["frictionless"])
    assert len(tr) == 1 and tr.iloc[0]["delisted_exit"]


def test_temporary_halt_is_a_delayed_exit_not_a_delisting():
    panel, sessions = _panel(n_live=10_000, halt=(25, 30))
    tr, _ = generate_trades(panel, _signal(panel, sessions, 18), TradeConfig(holding=6), COST_PROFILES["frictionless"])
    t = tr.iloc[0]
    assert t["delayed_exit"] and not t["delisted_exit"] and t["exit_session"] == sessions[30]
