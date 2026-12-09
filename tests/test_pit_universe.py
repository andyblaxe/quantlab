"""Point-in-time universes: no entry on a session when the security was not a member."""

import pandas as pd

from quantlab.backtest.costs import COST_PROFILES
from quantlab.research.strategies import run_strategy


def test_signals_outside_membership_are_dropped(small_panel):
    syms = [c for c in small_panel["close"].columns][:6]
    idx = small_panel["close"].index
    params = {"conditions": [["zret(h=1,vol_n=63)", "<", -1.0]]}
    free = run_strategy(small_panel, "threshold_event", params, syms, COST_PROFILES["retail_largecap"], holding=3)
    assert len(free.trades) > 10
    # each symbol is a member only during one half of the history
    mask = pd.DataFrame(False, index=idx, columns=syms)
    half = len(idx) // 2
    for i, s in enumerate(syms):
        mask.loc[idx[:half] if i % 2 else idx[half:], s] = True
    pit = run_strategy(small_panel, "threshold_event", params, syms, COST_PROFILES["retail_largecap"], holding=3,
                       eligible=mask)
    assert 0 < len(pit.trades) < len(free.trades)
    ok = [bool(mask.at[r.signal_session, r.symbol]) for r in pit.trades.itertuples()]
    assert all(ok)


def test_buy_and_hold_is_equal_weight_over_members(small_panel):
    syms = [c for c in small_panel["close"].columns][:4]
    idx = small_panel["close"].index
    mask = pd.DataFrame(True, index=idx, columns=syms)
    mask.loc[:, syms[0]] = False  # never a member
    a = run_strategy(small_panel, "buy_and_hold", {}, syms[1:], COST_PROFILES["frictionless"])
    b = run_strategy(small_panel, "buy_and_hold", {}, syms, COST_PROFILES["frictionless"], eligible=mask)
    assert (a.daily_gross - b.daily_gross).abs().max() < 1e-12
