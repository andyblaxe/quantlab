"""Monthly point-in-time size universe."""

import numpy as np
import pandas as pd

from quantlab.calendar import get_calendar
from quantlab.data.universe import MembershipUniverse
from quantlab.data.us_universe import US_LARGE, US_SMALL, monthly_size_membership

S = get_calendar().sessions("2020-01-01", "2020-12-31")
COLS = ["BIG", "MID", "TINY", "CHEAP", "THIN", "NEW"]


def _frames():
    px = pd.DataFrame(10.0, index=S, columns=COLS)
    px["CHEAP"] = 2.0  # below $3
    px.loc[S < pd.Timestamp("2020-06-15"), "NEW"] = np.nan  # listed mid-June
    dv = pd.DataFrame(5e6, index=S, columns=COLS)
    dv["THIN"] = 1e5  # illiquid
    cap = pd.DataFrame({"BIG": 9e9, "MID": 5e9, "TINY": 1e8, "CHEAP": 2e9, "THIN": 3e9, "NEW": 2e10}, index=S)
    cap.loc[S >= pd.Timestamp("2020-04-15"), "TINY"] = 6e9  # grows past MID in April
    return px, dv, cap


def _masks(m, index):
    return {k: MembershipUniverse(k, m[m.index_id == k]).mask(index, pd.Index(COLS)) for k in (US_LARGE, US_SMALL)}


def _first_after(day):
    return S[S > pd.Timestamp(day)][0]


def test_ranking_filters_history_and_reconstitution():
    px, dv, cap = _frames()
    m, snap = monthly_size_membership(px, dv, cap, large_n=1, total_n=3, min_history=40, adv_window=20)
    assert not set(m["symbol"]) & {"CHEAP", "THIN"}  # price and liquidity filters
    k = _masks(m, S)
    assert not k[US_LARGE].loc[:pd.Timestamp("2020-02-28")].any().any()  # 40 sessions of history first
    d = _first_after("2020-02-28")
    assert k[US_LARGE].at[d, "BIG"] and k[US_SMALL].at[d, "MID"] and k[US_SMALL].at[d, "TINY"]
    d = _first_after("2020-04-30")  # TINY now outranks MID; still ranks 2-3 → small
    assert k[US_SMALL].at[d, "TINY"] and k[US_SMALL].at[d, "MID"]
    assert not k[US_LARGE]["NEW"].loc[:pd.Timestamp("2020-08-31")].any()  # needs 40 sessions after listing
    d = _first_after("2020-08-31")
    assert k[US_LARGE].at[d, "NEW"] and k[US_SMALL].at[d, "BIG"] and k[US_SMALL].at[d, "TINY"]  # BIG demoted
    assert not (k[US_LARGE].at[d, "MID"] or k[US_SMALL].at[d, "MID"])  # rank 4 drops out of the top 3
    assert (k[US_LARGE] & k[US_SMALL]).sum().sum() == 0  # never in both
    ny = snap["available_at"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    assert (ny == snap["session"]).all()  # ranks known only after that month-end close


def test_membership_never_changes_when_later_data_arrives():
    px, dv, cap = _frames()
    kw = dict(large_n=1, total_n=3, min_history=40, adv_window=20)
    full = _masks(monthly_size_membership(px, dv, cap, **kw)[0], S)
    later = S[S > pd.Timestamp("2020-07-31")]
    # perturb everything after the cut: decisions up to the cut must not move
    px2, dv2, cap2 = px.copy(), dv.copy(), cap.copy()
    cap2.loc[later] = cap2.loc[later].iloc[:, ::-1].to_numpy()
    part = _masks(monthly_size_membership(px2, dv2, cap2, **kw)[0], S)
    upto = S[S <= _first_after("2020-07-31") - pd.Timedelta(days=1)]
    for k in full:
        assert full[k].loc[upto].equals(part[k].loc[upto])


def test_micro_membership_excludes_the_base_universe_and_applies_loose_filters():
    from quantlab.data.us_universe import US_MICRO, monthly_micro_membership
    px, dv, cap = _frames()
    base = monthly_size_membership(px, dv, cap, large_n=1, total_n=3, min_history=40, adv_window=20)[0]
    micro, snap = monthly_micro_membership(px, dv, cap, micro_n=5, base_total_n=3, min_adv=5e4,
                                           min_history=40, adv_window=20)
    k = MembershipUniverse(US_MICRO, micro[micro.index_id == US_MICRO]).mask(S, pd.Index(COLS))
    kb = _masks(base, S)
    assert not (k & (kb[US_LARGE] | kb[US_SMALL])).any().any()  # never in both
    d = _first_after("2020-02-28")
    assert k.at[d, "THIN"]            # too thin for the base universe, liquid enough for micro
    assert not k["CHEAP"].any()       # the price floor still applies
    assert not k.at[d, "BIG"] and not k.at[d, "MID"]
    assert set(micro["index_id"]) == {US_MICRO}
