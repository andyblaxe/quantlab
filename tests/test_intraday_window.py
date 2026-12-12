import numpy as np
import pandas as pd
import pytest

from quantlab.backtest.costs import COST_PROFILES
from quantlab.calendar import get_calendar
from quantlab.research.intraday import add_intraday_panels, intraday_window_run, window_prices
from quantlab.research.strategies import run_strategy, template_kind


def _minutes(sessions, price_fn, sym="SPY"):
    cal = get_calendar()
    rows = []
    for s in sessions:
        o, c = cal.session_open(s), cal.session_close(s)
        for k, b in enumerate(pd.date_range(o, c - pd.Timedelta(minutes=1), freq="1min")):
            p = price_fn(s, k)
            rows.append({"symbol": sym, "session": s, "bar_start": b, "open": p, "close": p + 0.01})
    return pd.DataFrame(rows)


SESS = pd.DatetimeIndex(["2018-11-20", "2018-11-21", "2018-11-23", "2018-11-26"])  # 11-23 closes at 13:00


def test_window_prices_pick_the_window_edges():
    m = _minutes(SESS, lambda s, k: 100.0 + k)
    w = window_prices(m, 30, 30).loc["SPY"]
    full = w.loc[pd.Timestamp("2018-11-20")]
    assert full["sig_px"] == pytest.approx(100 + 29 + 0.01)      # bar 09:59 close
    assert full["entry_px"] == pytest.approx(100 + 360)          # bar 15:30 open
    assert full["exit_px"] == pytest.approx(100 + 389 + 0.01)    # bar 15:59 close
    early = w.loc[pd.Timestamp("2018-11-23")]                    # 210-minute session
    assert early["entry_px"] == pytest.approx(100 + 180) and early["exit_px"] == pytest.approx(100 + 209 + 0.01)


def test_signal_ignores_the_trade_window_and_missing_guard_bars_give_nan():
    a = window_prices(_minutes(SESS, lambda s, k: 100.0 + k), 30, 30)
    b = window_prices(_minutes(SESS, lambda s, k: 100.0 + k + (50 if k >= 300 else 0)), 30, 30)
    pd.testing.assert_series_equal(a["sig_px"], b["sig_px"])
    gap = _minutes(SESS, lambda s, k: 100.0 + k)
    gap = gap[~((gap["session"] == SESS[0]) & gap["bar_start"].between(
        get_calendar().session_open(SESS[0]) + pd.Timedelta(minutes=20),
        get_calendar().session_open(SESS[0]) + pd.Timedelta(minutes=29)))]
    assert np.isnan(window_prices(gap, 30, 30).loc[("SPY", SESS[0]), "sig_px"])
    with pytest.raises(ValueError):
        window_prices(gap, 370, 30)


def _panel(sessions, raw_close, factor=None):
    idx = pd.DatetimeIndex(sessions)
    rc = pd.DataFrame({"SPY": raw_close}, index=idx)
    f = pd.DataFrame({"SPY": factor if factor is not None else [1.0] * len(idx)}, index=idx)
    return {"close": rc * f, "raw_close": rc, "dollar_volume": rc * 1e9, "ret": (rc * f).pct_change()}


def test_first_window_return_is_dividend_neutral():
    m = _minutes(SESS, lambda s, k: 100.0)  # flat at 100 (bar close 100.01)
    # dividend of 1.00 goes ex on 11-21: yesterday's 101 close is 100 in today's terms
    p = _panel(SESS, [101.0, 100.0, 100.0, 100.0], factor=[100 / 101, 1.0, 1.0, 1.0])
    add_intraday_panels(p, m, (30,), (30,))
    assert p["ih_first_30"].loc["2018-11-21", "SPY"] == pytest.approx(100.01 / 100.0 - 1)


def test_trades_follow_the_sign_of_the_first_window():
    # day 2: up open then rises into the close (win); day 3: down open, rises into the close (loss)
    def px(s, k):
        if s == SESS[1]:
            return 102.0 + 0.01 * k
        if s == SESS[2]:
            return 98.0 + 0.01 * k
        return 100.0
    m = _minutes(SESS, px)
    p = _panel(SESS, [100.0, 100.0, 100.0, 100.0])
    add_intraday_panels(p, m, (30,), (30,))
    cost = COST_PROFILES["frictionless"]
    assert template_kind("intraday_window") == "segment"
    run = run_strategy(p, "intraday_window", {"signal_minutes": 30, "trade_minutes": 30}, ["SPY"], cost)
    tr = run.trades.set_index("entry_session")
    assert tr.loc[SESS[1], "direction"] == 1.0 and tr.loc[SESS[1], "gross_ret"] > 0
    assert tr.loc[SESS[2], "direction"] == -1.0 and tr.loc[SESS[2], "gross_ret"] < 0
    assert SESS[0] not in tr.index  # no previous close, no signal
    assert (tr["signal_session"] == tr["exit_session"]).all()
    costly = intraday_window_run(p, {"signal_minutes": 30, "trade_minutes": 30}, ["SPY"],
                                 COST_PROFILES["retail_etf"], 100_000.0, 5)
    assert (costly.trades["net_ret"] < costly.trades["gross_ret"]).all()
    none = intraday_window_run(p, {"signal_minutes": 30, "trade_minutes": 30, "min_abs_signal": 0.5}, ["SPY"],
                               cost, 100_000.0, 5)
    assert none.trades.empty
