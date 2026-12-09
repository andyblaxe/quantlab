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
