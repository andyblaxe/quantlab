"""SF2/SF1 panels: filings count only from the session after their filing date; distinct insiders."""

import numpy as np
import pandas as pd

from quantlab.data import sharadar_panels as sp

IDX = pd.bdate_range("2010-01-04", periods=40)
COLS = pd.Index(["S1", "S2"])


def _sf2(rows):
    base = {"formtype": "4", "transactioncode": "P", "securityadcode": "NA", "isofficer": "Y", "isdirector": "N"}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_insider_filters_and_timing():
    sf2 = _sf2([
        {"ticker": "A", "date": "2010-01-05", "ownername": "X", "transactionvalue": 20_000},
        {"ticker": "A", "date": "2010-01-05", "ownername": "Y", "transactionvalue": 5_000},   # below $10k
        {"ticker": "A", "date": "2010-01-06", "ownername": "Z", "transactionvalue": 50_000, "transactioncode": "S"},
        {"ticker": "A", "date": "2010-01-06", "ownername": "W", "transactionvalue": 50_000, "formtype": "RESTATED - 4"},
        {"ticker": "A", "date": "2010-01-06", "ownername": "V", "transactionvalue": 50_000, "isofficer": "N"},
        {"ticker": "B", "date": "2010-01-05", "ownername": "U", "transactionvalue": 6_000},
        {"ticker": "B", "date": "2010-01-05", "ownername": "U", "transactionvalue": 6_000},   # same filing: summed
    ])
    ev = sp.insider_purchases(sf2, {"A": "S1", "B": "S2"})
    assert sorted(map(tuple, ev[["symbol", "owner"]].to_numpy())) == [("S1", "X"), ("S2", "U")]
    p = sp.distinct_buyer_panel(ev, IDX, COLS, 5)
    filed = IDX.get_loc(pd.Timestamp("2010-01-05"))
    assert p["S1"].iloc[: filed + 1].sum() == 0          # never on or before the filing date
    assert (p["S1"].iloc[filed + 1: filed + 6] == 1).all()  # the 5 sessions after it
    assert p["S1"].iloc[filed + 6:].sum() == 0


def test_distinct_buyers_merge_repeat_filings_of_one_insider():
    ev = pd.DataFrame({"symbol": ["S1"] * 4, "owner": ["X", "X", "Y", "Y"],
                       "filed": pd.to_datetime(["2010-01-04", "2010-01-06", "2010-01-04", "2010-01-25"]), "value": 1e5})
    p = sp.distinct_buyer_panel(ev, IDX, COLS, 10)["S1"].to_numpy()
    # brute force: distinct owners with a known filing in (t-10, t]
    known = {o: [IDX.searchsorted(d, side="right") for d in ev.loc[ev.owner == o, "filed"]] for o in ("X", "Y")}
    brute = [sum(any(t - 10 < k <= t for k in ks) for ks in known.values()) for t in range(len(IDX))]
    np.testing.assert_array_equal(p, brute)
    assert p.max() == 2


def test_fundamentals_known_from_session_after_filing_and_go_stale():
    sf1 = pd.DataFrame({"ticker": ["A", "A", "A"], "dimension": ["ART", "ART", "ARQ"],
                        "date": ["2010-01-08", "2010-01-20", "2010-01-12"],
                        "gp": [1.0, 2.0, 99.0], "assets": [10.0, 10.0, 10.0], "netinccmnusd": [0.5, 0.6, 9.0]})
    out = sp.fundamental_panels(sf1, {"A": "S1"}, IDX, COLS, max_age=15)
    gp = out["f_gp"]["S1"]
    a, b = IDX.get_loc(pd.Timestamp("2010-01-08")), IDX.get_loc(pd.Timestamp("2010-01-20"))
    assert gp.iloc[: a + 1].isna().all()
    assert (gp.iloc[a + 1: b + 1] == 1.0).all()           # ARQ row ignored; new filing not yet known on its date
    assert (gp.iloc[b + 1: b + 17] == 2.0).all() and gp.iloc[b + 17:].isna().all()  # known session + max_age, then stale


def test_accounting_signals_use_prior_year_filing_only():
    sf1 = pd.DataFrame({
        "ticker": ["A", "A", "A"], "dimension": ["ART"] * 3,
        "calendardate": ["2009-12-31", "2010-09-30", "2010-12-31"],
        "date": ["2010-02-20", "2010-11-05", "2011-02-20"],
        "assets": [100.0, 110.0, 120.0], "netinccmn": [5.0, 6.0, 9.0], "ncfo": [4.0, 7.0, 12.0],
        "debt": [50.0, 50.0, 40.0], "currentratio": [1.0, 1.1, 1.5], "grossmargin": [0.3, 0.3, 0.35],
        "assetturnover": [1.0, 1.0, 1.1], "equity": [40.0, 45.0, 50.0]})
    m = sp.accounting_signals(sf1).set_index("calendardate")
    assert np.isnan(m.loc["2009-12-31", "fscore8"]) and np.isnan(m.loc["2010-09-30", "fscore8"])  # no prior year
    r = m.loc["2010-12-31"]
    assert r["fscore8"] == 8  # all eight signals improve vs 2009-12-31
    assert np.isclose(r["asset_growth"], 0.2)
    assert np.isclose(r["accruals"], (9 - 12) / 110)


def test_institutional_holders_known_45_days_after_quarter_end_and_go_stale():
    from quantlab.calendar import get_calendar
    from quantlab.data.sharadar_panels import MAX_INST_AGE, institutional_holders_panel
    idx = get_calendar().sessions("2014-01-01", "2015-06-30")
    cols = pd.Index(["S1", "S2"])
    sf3a = pd.DataFrame({"ticker": ["A", "A", "B"], "date": ["2014-03-31", "2014-06-30", "2014-03-31"],
                         "shrholders": [10, 12, 99]})
    p = institutional_holders_panel(sf3a, {"A": "S1", "B": "S2", "C": "S3"}, idx, cols)
    # 2014-03-31 + 45 days = 2014-05-15 (Thu): first counted on the next session, 2014-05-16
    assert np.isnan(p.at[pd.Timestamp("2014-05-15"), "S1"]) and p.at[pd.Timestamp("2014-05-16"), "S1"] == 10
    assert p.at[pd.Timestamp("2014-08-15"), "S1"] == 12  # 06-30 + 45 = 08-14
    first = idx.get_loc(pd.Timestamp("2014-08-15"))
    assert p["S1"].iloc[first + MAX_INST_AGE] == 12 and np.isnan(p["S1"].iloc[first + MAX_INST_AGE + 1])
