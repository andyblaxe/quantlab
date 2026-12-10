"""Portfolio daily returns from trades must reproduce each trade exactly in equity terms."""

import numpy as np
import pandas as pd

from quantlab.backtest.metrics import trades_to_daily_returns

S = pd.bdate_range("2020-01-01", periods=30)


def _tr(rows):
    return pd.DataFrame(rows, columns=["symbol", "entry_session", "exit_session", "net_ret"])


def test_one_extreme_trade_moves_equity_by_its_slot_share():
    for r in (3.554, -0.977):
        d = trades_to_daily_returns(_tr([("W", S[2], S[7], r)]), S, max_concurrent=5)
        assert np.isclose((1 + d).prod() - 1, 0.2 * r)  # one fifth of equity, exactly


def test_sequential_trades_compound_and_concurrent_are_capped():
    rows = [("A", S[1], S[4], 0.10), ("B", S[4], S[8], -0.05),  # same slot, back to back
            ("C", S[1], S[3], 0.20), ("D", S[1], S[3], 0.20)]  # with max 2 slots, D is skipped
    d = trades_to_daily_returns(_tr(rows), S, max_concurrent=2)
    # A then B in one slot, C in the other; B is funded from equity after A and C closed
    e = 1.0
    e = e + 0.5 * 0.10 + 0.5 * 0.20  # A (in slot 1) and C (in slot 2) both closed by S[4]
    e = e * (1 + 0.5 * -0.05)  # B funded with half of equity
    assert np.isclose((1 + d).prod(), e)


def test_no_trades_is_flat():
    d = trades_to_daily_returns(_tr([]), S)
    assert (d == 0).all()


def _priced(path, start=2):
    px = pd.DataFrame({"W": np.nan}, index=S)
    px.iloc[start:start + len(path), 0] = path
    return px


def test_marked_position_shows_intermediate_swings():
    # bought at 100, closes 100 / 80 / 90 / 105, exits at +5%: the -20% day must show up
    px = _priced([100.0, 80.0, 90.0, 105.0])
    tr = _tr([("W", S[2], S[5], 0.05)]).assign(direction=1.0, entry_price_adj=100.0)
    d = trades_to_daily_returns(tr, S, max_concurrent=1, prices=px)
    assert np.isclose(d.iloc[3], -0.20)  # marked to the 80 close
    assert np.isclose((1 + d).prod() - 1, 0.05)  # still ends at exactly the trade return
    smooth = trades_to_daily_returns(tr.drop(columns=["direction"]), S, max_concurrent=1, prices=px)
    assert d.std() > 5 * smooth.std()  # the old smoothed series hid the swing


def test_marked_short_and_missing_close():
    px = _priced([100.0, np.nan, 110.0, 90.0])  # missing close carries the last mark
    tr = _tr([("W", S[2], S[5], 0.08)]).assign(direction=-1.0, entry_price_adj=100.0)
    d = trades_to_daily_returns(tr, S, max_concurrent=1, prices=px)
    assert np.isclose(d.iloc[3], 0.0)
    assert np.isclose(d.iloc[4], -0.10)  # short loses when price rises
    assert np.isclose((1 + d).prod() - 1, 0.08)


def test_marked_trade_amid_other_slots_moves_equity_by_its_share():
    px = _priced([100.0, 50.0, 100.0])
    tr = _tr([("W", S[2], S[4], 0.0)]).assign(direction=1.0, entry_price_adj=100.0)
    d = trades_to_daily_returns(tr, S, max_concurrent=5, prices=px)
    assert np.isclose(d.iloc[3], 0.2 * -0.5)  # one fifth of equity halves
    assert np.isclose((1 + d).prod() - 1, 0.0)
