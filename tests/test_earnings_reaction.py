"""Earnings reaction sessions and the earn_z feature are point-in-time."""

import numpy as np
import pandas as pd

from quantlab.calendar import get_calendar
from quantlab.features.base import check_no_lookahead, get_feature
from quantlab.research.session import earnings_reaction_panel


def test_reaction_session_is_first_close_after_acceptance():
    idx = get_calendar().sessions("2024-01-02", "2024-01-31")
    ev = pd.DataFrame({"symbol": ["A", "B", "C"], "announce_time": pd.to_datetime([
        "2024-01-10 12:30", "2024-01-10 21:05", "2024-01-13 15:00"], utc=True)})  # BMO/DURING, AMC, Saturday
    m = earnings_reaction_panel(ev, idx, pd.Index(["A", "B", "C"]))
    assert m["A"].idxmax() == pd.Timestamp("2024-01-10")  # before the 16:00 ET (21:00 UTC) close
    assert m["B"].idxmax() == pd.Timestamp("2024-01-11")  # after the close -> next session
    assert m["C"].idxmax() == pd.Timestamp("2024-01-16")  # weekend + MLK day -> Tuesday
    assert m.to_numpy().sum() == 3


def test_earn_z_only_on_reaction_days_and_has_no_lookahead(small_panel):
    p = dict(small_panel)
    idx, cols = p["close"].index, p["close"].columns
    rng = np.random.default_rng(0)
    p["earnings_reaction"] = pd.DataFrame((rng.random((len(idx), len(cols))) < 0.02).astype(float), index=idx, columns=cols)
    f = get_feature("earn_z(vol_n=63)")
    z = f.compute(p)
    assert z.notna().to_numpy().sum() > 0
    assert (z.notna() <= (p["earnings_reaction"] > 0)).all().all()
    assert check_no_lookahead(f, p, n_checks=6, seed=1) == []
