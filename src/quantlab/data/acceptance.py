"""Provider acceptance test (DATA_PROVIDERS.md, "Acceptance test before relying on any new provider").

Five checks a survivorship-free vendor must pass before research may depend on it:

1. pre-2013 exits have (near-)complete price history up to their last session;
2. reused and renamed tickers resolve to the right security by date;
3. S&P 500 membership rebuilt from add/remove events matches the vendor's quarterly snapshots and
   has ~500 members at every snapshot;
4. raw prices and corporate actions agree with an independent source (Tiingo) where they overlap;
5. at least 95% of S&P 500 members since 2003 carry a CIK (needed to join EDGAR events).

Results are aggregates only (counts, ratios, pass/fail): vendor licences forbid passing full
histories to hosted services, and aggregates are all a decision needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantlab.calendar import get_calendar
from quantlab.data.security_master import SecurityMaster, UnknownIdentifier

# (name substring in the master, why it matters) — companies that left the market before 2013
PRE_2013_EXITS = [
    ("LEHMAN BROTHERS HOLDINGS", "bankruptcy 2008"),
    ("BEAR STEARNS COMPANIES", "acquired 2008"),
    ("WASHINGTON MUTUAL INC", "bankruptcy 2008"),
    ("WACHOVIA CORP", "acquired 2008"),
    ("COUNTRYWIDE FINANCIAL", "acquired 2008"),
    ("MERRILL LYNCH", "acquired 2009"),
    ("CIRCUIT CITY STORES", "bankruptcy 2008/09"),
    ("ENRON CORP", "bankruptcy 2001"),
    ("WORLDCOM", "bankruptcy 2002"),
    ("GENERAL MOTORS CORP", "bankruptcy 2009 (old GM)"),
]

# (market ticker, date, expected name substring as of that date)
TICKER_CASES = [
    ("DELL", "2010-06-01", "DELL INC"),
    ("DELL", "2020-06-01", "DELL TECHNOLOGIES"),
    ("PCLN", "2010-06-01", "PRICELINE"),
    ("WM", "2007-06-01", "WASHINGTON MUTUAL"),
    ("LEH", "2007-06-01", "LEHMAN"),
    ("WB", "2007-06-01", "WACHOVIA"),
    ("FB", "2020-06-01", "FACEBOOK"),
    ("T", "2004-06-01", "AT&T CORP"),  # old AT&T, before SBC took the name and ticker in 2005
]

TIINGO_OVERLAP = ["AAPL", "MSFT", "JPM", "XOM", "SPY"]


@dataclass
class CheckResult:
    number: int
    name: str
    passed: bool
    summary: str
    details: list[str] = field(default_factory=list)


def check_pre_2013_exits(master: SecurityMaster, bars_for, names: list[tuple] = PRE_2013_EXITS,
                         min_coverage: float = 0.95) -> CheckResult:
    """``bars_for(security_id) -> bars frame``; coverage = sessions with a bar / sessions listed."""
    cal = get_calendar()
    sec = master.securities.set_index("security_id")
    name_rows = master.identifiers[master.identifiers["id_type"] == "name"]
    details, ok = [], 0
    for pattern, why in names:
        sids = name_rows.loc[name_rows["value"].str.contains(pattern, regex=False, na=False), "security_id"].unique()
        sids = [s for s in sids if pd.notna(sec.loc[s, "last_session"]) and sec.loc[s, "last_session"] < pd.Timestamp("2013-01-01")]
        if not sids:
            details.append(f"{pattern} ({why}): NOT FOUND among pre-2013 delistings")
            continue
        # several securities can carry the name over time (WorldCom -> MCI): test the original one
        sids = sorted(sids, key=lambda x: (sec.loc[x, "first_session"], sec.loc[x, "last_session"]))
        sid = sids[0]
        first, last = sec.loc[sid, "first_session"], sec.loc[sid, "last_session"]
        n_exp = len(cal.sessions(first, last))
        try:
            b = bars_for(sid)
        except Exception as e:  # noqa: BLE001 - a refused/failed download is a failed check, not a crash
            details.append(f"{pattern} ({why}): bars unavailable ({type(e).__name__}: {str(e)[:80]}) FAIL")
            continue
        n_bars = int(b["session"].between(first, last).sum()) if len(b) else 0
        cov = n_bars / n_exp if n_exp else 0.0
        last_bar = b["session"].max().date() if len(b) else None
        good = cov >= min_coverage and last_bar is not None and (pd.Timestamp(last) - pd.Timestamp(last_bar)).days <= 7
        ok += good
        details.append(f"{pattern} ({why}): {first.date()}→{last.date()} bars {n_bars}/{n_exp} ({cov:.1%}), "
                       f"last bar {last_bar} {'OK' if good else 'FAIL'}")
    passed = ok == len(names)
    return CheckResult(1, "pre-2013 exits have full price history", passed, f"{ok}/{len(names)} complete", details)


def check_ticker_resolution(master: SecurityMaster, cases: list[tuple] = TICKER_CASES) -> CheckResult:
    details, ok = [], 0
    for ticker, date, expected in cases:
        try:
            sid = master.resolve(ticker, date)
            name = master.attribute(sid, date, "name") or ""
            good = expected.upper() in name.upper()
            details.append(f"{ticker} on {date} -> {sid} '{name}' {'OK' if good else 'FAIL (expected ' + expected + ')'}")
        except (UnknownIdentifier, LookupError) as e:
            good = False
            details.append(f"{ticker} on {date}: FAIL ({type(e).__name__})")
        ok += good
    return CheckResult(2, "reused/renamed tickers resolve by date", ok == len(cases), f"{ok}/{len(cases)} correct", details)


def check_sp500(membership: pd.DataFrame, mismatches: pd.DataFrame, snapshot_dates: list,
                max_mismatch_rate: float = 0.002) -> CheckResult:
    counts = []
    for d in snapshot_dates:
        d = pd.Timestamp(d)
        active = membership[(membership["start_date"] <= d) & (membership["end_date"].isna() | (membership["end_date"] > d))]
        counts.append(active["symbol"].nunique())
    counts = np.array(counts) if counts else np.array([0])
    rate = len(mismatches) / max(1, counts.sum())
    size_ok = bool(((counts >= 490) & (counts <= 510)).all())
    passed = size_ok and rate <= max_mismatch_rate
    details = [(f"members per snapshot: min {counts.min()}, median {int(np.median(counts))}, max {counts.max()} "
                f"over {len(snapshot_dates)} snapshots"),
               f"interval-vs-snapshot disagreements: {len(mismatches)} ({rate:.3%})"]
    if len(mismatches):
        by = mismatches.groupby("problem").size().to_dict()
        details.append(f"by kind: {by}")
    return CheckResult(3, "S&P 500 membership reproduces history", passed,
                       f"size {'OK' if size_ok else 'OUT OF RANGE'}, mismatch rate {rate:.3%}", details)


def check_price_agreement(pairs: list[tuple], max_median_diff: float = 0.001, min_action_match: float = 0.95) -> CheckResult:
    """``pairs`` = [(label, vendor_bars, ref_bars, vendor_actions, ref_actions)] on the same raw basis."""
    details, ok = [], 0
    for label, vb, rb, va, ra in pairs:
        j = vb.merge(rb, on="session", suffixes=("_v", "_r"))
        if j.empty:
            details.append(f"{label}: no overlapping sessions FAIL")
            continue
        rel = (j["close_v"] / j["close_r"] - 1).abs()
        lo, hi = j["session"].min(), j["session"].max()  # compare actions only where both have prices

        def window(a, lo=lo, hi=hi):
            return a[(a["ex_date"] >= lo) & (a["ex_date"] <= hi)][["ex_date", "action", "value"]]

        # same ex-date and type, value within 0.1%: un-adjusting a split-restated dividend (e.g. AAPL
        # 2012 x28 for later splits) carries the vendor's rounding (2.6499 vs 2.65)
        jv = window(va).merge(window(ra), on=["ex_date", "action"], how="outer", suffixes=("_v", "_r"))
        agree = (jv["value_v"] - jv["value_r"]).abs() <= 0.001 * jv["value_r"].abs().clip(lower=1e-9)
        ka, kr = set(jv.index[agree]), set(jv.index)
        match = len(ka) / max(1, len(kr))
        good = rel.median() <= max_median_diff and match >= min_action_match
        ok += good
        details.append(f"{label}: {len(j)} sessions, median |Δclose| {rel.median():.4%}, p99 {rel.quantile(0.99):.4%}; "
                       f"actions matched {len(ka)}/{len(kr)} ({match:.0%}) {'OK' if good else 'FAIL'}")
    return CheckResult(4, "prices/actions agree with Tiingo", ok == len(pairs) and len(pairs) > 0,
                       f"{ok}/{len(pairs)} agree", details)


def check_cik_coverage(master: SecurityMaster, membership: pd.DataFrame, since: str = "2003-01-01",
                       minimum: float = 0.95) -> CheckResult:
    m = membership[membership["end_date"].isna() | (membership["end_date"] > pd.Timestamp(since))]
    members = set(m["symbol"])
    with_cik = set(master.identifiers.loc[master.identifiers["id_type"] == "cik", "security_id"])
    cov = len(members & with_cik) / max(1, len(members))
    return CheckResult(5, f"CIK coverage of S&P 500 members since {since[:4]}", cov >= minimum,
                       f"{len(members & with_cik)}/{len(members)} ({cov:.1%})")


def run_sharadar_acceptance(sharadar, tiingo=None) -> list[CheckResult]:
    """Run all five checks with a configured :class:`SharadarProvider` (and Tiingo for check 4)."""
    from quantlab.data.providers.sharadar import (
        membership_snapshot_mismatches,
        parse_sp500_membership,
    )

    sm_frames = sharadar.get_security_master()
    master = SecurityMaster(*(sm_frames[k].frame for k in ("securities", "security_identifiers", "security_events")))
    ids = sharadar.ids()
    inv = {v: k for k, v in ids.items()}

    def bars_for(sid):
        return sharadar.get_daily_bars([inv[sid]], "1997-01-01", "2013-12-31").frame

    results = [check_pre_2013_exits(master, bars_for), check_ticker_resolution(master)]
    sp = sharadar._table("sp500")
    membership = parse_sp500_membership(sp, ids)
    mism = membership_snapshot_mismatches(membership, sp, ids)
    snaps = sorted(pd.to_datetime(sp.loc[sp["action"] == "historical", "date"]).unique())
    results.append(check_sp500(membership, mism, snaps))
    pairs = []
    if tiingo is not None:
        start, end = "2005-01-01", "2024-12-31"
        for tk in TIINGO_OVERLAP:
            sid = ids.get(tk)
            if sid is None:
                continue
            try:
                vb = sharadar.get_daily_bars([tk], start, end).frame
                va = sharadar.get_corporate_actions([tk], start, end).frame
                rb = tiingo.get_daily_bars([tk], start, end).frame
                ra = tiingo.get_corporate_actions([tk], start, end).frame
            except Exception as e:  # noqa: BLE001 - recorded as a failed comparison
                empty = pd.DataFrame({"session": pd.Series(dtype="datetime64[ns]"), "close": pd.Series(dtype=float)})
                pairs.append((f"{tk} (download failed: {type(e).__name__})", empty, empty, None, None))
                continue
            pairs.append((tk, vb[["session", "close"]], rb[["session", "close"]], va, ra))
    results.append(check_price_agreement(pairs))
    results.append(check_cik_coverage(master, membership))
    return results
