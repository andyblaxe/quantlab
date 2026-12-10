"""Sharadar adapter: pure parsers against small fixtures shaped like the real tables (no network)."""

import pandas as pd
import pytest

from quantlab.data.providers.sharadar import (
    cik_from_secfilings,
    membership_snapshot_mismatches,
    parse_bars,
    parse_corporate_actions,
    parse_security_master,
    parse_sp500_membership,
    ticker_map,
)
from quantlab.data.schemas import ALL_SCHEMAS
from quantlab.data.security_master import SecurityMaster

SEC = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={}"


def _tickers():
    cols = ["table", "permaticker", "ticker", "name", "exchange", "isdelisted", "category", "cusips", "figi",
            "firstpricedate", "lastpricedate", "secfilings"]
    rows = [
        # old Dell: delisted, its ticker reused by Dell Technologies -> dataset ticker DELL1
        ("stocks", 198249, "DELL1", "DELL INC", "NASDAQ", "Y", "Domestic Common Stock", "24702R101", "BBG1",
         "1997-12-31", "2013-10-29", SEC.format("0000826083")),
        ("stocks", 124114, "DELL", "DELL TECHNOLOGIES INC", "NYSE", "N", "Domestic Common Stock Primary Class",
         "24703L202", "BBG2", "2016-09-07", "2026-12-08", SEC.format("0001571996")),
        # Priceline renamed Booking, ticker PCLN -> BKNG (history rewired to BKNG)
        ("stocks", 196456, "BKNG", "BOOKING HOLDINGS INC", "NASDAQ", "N", "Domestic Common Stock", "09857L108", "BBG3",
         "1999-03-31", "2026-12-08", SEC.format("0001075531")),
        # Lehman: bankrupt, never reused
        ("stocks", 188897, "LEHMQ", "LEHMAN BROTHERS HOLDINGS INC", "NYSE", "Y", "Domestic Common Stock", "524908100",
         "N/A", "1997-12-31", "2008-10-15", SEC.format("0000806085")),
        # an ETF and a fundamentals-only row (ignored)
        ("funds", 111111, "SPY", "SPDR S&P 500 ETF", "NYSEARCA", "N", "ETF", "78462F103", "BBG4",
         "1997-12-31", "2026-12-08", None),
        ("fundamentals", 196456, "BKNG", "BOOKING HOLDINGS INC", "NASDAQ", "N", "Domestic Common Stock", "", "",
         "1999-03-31", "2026-12-08", SEC.format("0001075531")),
    ]
    return pd.DataFrame(rows, columns=cols)


def _actions():
    cols = ["date", "action", "ticker", "name", "value", "contraticker", "contraname"]
    rows = [
        ("2018-02-27", "tickerchangefrom", "BKNG", "BOOKING HOLDINGS INC", None, "PCLN", "N/A"),
        ("2018-02-27", "tickerchangeto", "BKNG", "BOOKING HOLDINGS INC", None, "BKNG", "N/A"),
        ("2018-02-21", "namechangefrom", "BKNG", "BOOKING HOLDINGS INC", None, "N/A", "PRICELINE GROUP INC"),
        ("2018-02-21", "namechangeto", "BKNG", "BOOKING HOLDINGS INC", None, "N/A", "BOOKING HOLDINGS INC"),
        ("2008-09-17", "tickerchangefrom", "LEHMQ", "LEHMAN BROTHERS HOLDINGS INC", None, "LEH", "N/A"),
        ("2008-09-17", "tickerchangeto", "LEHMQ", "LEHMAN BROTHERS HOLDINGS INC", None, "LEHMQ", "N/A"),
        ("2008-10-15", "bankruptcyliquidation", "LEHMQ", "LEHMAN BROTHERS HOLDINGS INC", 5.0, "N/A", "N/A"),
        ("2008-10-15", "delisted", "LEHMQ", "LEHMAN BROTHERS HOLDINGS INC", 5.0, "N/A", "N/A"),
        ("2013-10-29", "acquisitioncash", "DELL1", "DELL INC", 13.75, "N/A", "N/A"),
        ("2013-10-29", "delisted", "DELL1", "DELL INC", 24000.0, "N/A", "N/A"),
        # a 2-for-1 split after a dividend: Sharadar restates the earlier dividend to 0.25
        ("2010-06-01", "dividend", "BKNG", "BOOKING HOLDINGS INC", 0.25, "N/A", "N/A"),
        ("2011-01-03", "split", "BKNG", "BOOKING HOLDINGS INC", 2.0, "N/A", "N/A"),
        ("2012-06-01", "dividend", "BKNG", "BOOKING HOLDINGS INC", 0.30, "N/A", "N/A"),
    ]
    return pd.DataFrame(rows, columns=cols)


def _master():
    m = parse_security_master(_tickers(), _actions())
    m.pop("diagnostics")
    return m


def test_cik_parsed_from_secfilings_url():
    assert cik_from_secfilings(SEC.format("0000320193")) == "0000320193"
    assert cik_from_secfilings("https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=320193") == "0000320193"
    assert cik_from_secfilings(None) is None


def test_master_conforms_and_keys_on_permaticker():
    m = _master()
    for name, df in m.items():
        assert ALL_SCHEMAS[name].validate(df) == [], name
    sids = set(m["securities"]["security_id"])
    assert sids == {"SHARADAR:198249", "SHARADAR:124114", "SHARADAR:196456", "SHARADAR:188897", "SHARADAR:111111"}
    sec = m["securities"].set_index("security_id")
    assert sec.loc["SHARADAR:111111", "asset_type"] == "etf"
    assert pd.isna(sec.loc["SHARADAR:124114", "last_session"])  # still listed
    assert sec.loc["SHARADAR:188897", "delisting_reason"] == "bankruptcy"
    assert sec.loc["SHARADAR:198249", "delisting_reason"] == "acquisition"
    assert sec.loc["SHARADAR:198249", "delisting_value"] == pytest.approx(13.75)  # cash-only buyout


def test_reused_and_changed_tickers_resolve_by_date():
    m = _master()
    sm = SecurityMaster(m["securities"], m["security_identifiers"], m["security_events"])
    assert sm.resolve("DELL", "2010-06-01") == "SHARADAR:198249"  # Dell Inc (dataset ticker DELL1)
    assert sm.resolve("DELL", "2020-06-01") == "SHARADAR:124114"  # Dell Technologies
    assert sm.resolve("PCLN", "2010-06-01") == "SHARADAR:196456"  # Priceline before the change
    assert sm.resolve("BKNG", "2019-01-02") == "SHARADAR:196456"
    assert sm.attribute("SHARADAR:196456", "2010-06-01", "name") == "PRICELINE GROUP INC"
    assert sm.attribute("SHARADAR:196456", "2010-06-01", "vendor_id") == "BKNG"
    assert sm.resolve("LEH", "2007-06-01") == "SHARADAR:188897"  # via the recorded LEH -> LEHMQ change
    assert sm.resolve("LEHMQ", "2008-10-01") == "SHARADAR:188897"
    assert sm.attribute("SHARADAR:188897", "2007-06-01", "cik") == "0000806085"


def test_lifecycle_events_one_per_type_and_date():
    ev = _master()["security_events"]
    leh = ev[ev["security_id"] == "SHARADAR:188897"].set_index("event_type")
    assert set(leh.index) == {"ticker_change", "bankruptcy", "delisting"}
    dell = ev[(ev["security_id"] == "SHARADAR:198249") & (ev["event_type"] == "acquisition")]
    assert len(dell) == 1 and dell["cash_per_share"].iloc[0] == pytest.approx(13.75)
    tc = ev[(ev["security_id"] == "SHARADAR:196456") & (ev["event_type"] == "ticker_change")]
    assert tc["event_date"].iloc[0] == pd.Timestamp("2018-02-27")
    # a delisting is not known before that day's end
    d = ev[ev["event_type"] == "delisting"]
    assert (d["available_at"].dt.tz_convert("America/New_York").dt.hour == 23).all()


def test_bars_are_unadjusted_from_split_adjusted_ohlcv():
    ids = ticker_map(_tickers())
    # session before a 2-for-1 split: split-adjusted close 50 = raw 100; volume adjusted 2x
    sep = pd.DataFrame([{"ticker": "BKNG", "date": "2010-12-31", "open": 49.0, "high": 51.0, "low": 48.0,
                         "close": 50.0, "volume": 2000.0, "closeadj": 49.0, "closeunadj": 100.0,
                         "lastupdated": "2026-12-08"}])
    b = parse_bars(sep, ids)
    assert ALL_SCHEMAS["bars_daily"].validate(b) == []
    r = b.iloc[0]
    assert r["symbol"] == "SHARADAR:196456"
    assert (r["open"], r["high"], r["low"], r["close"], r["volume"]) == (98.0, 102.0, 96.0, 100.0, 1000.0)


def test_dividends_restored_to_cash_paid():
    acts = parse_corporate_actions(_actions(), ticker_map(_tickers()))
    assert ALL_SCHEMAS["corporate_actions"].validate(acts) == []
    a = acts.set_index(["ex_date", "action"])["value"]
    assert a[(pd.Timestamp("2010-06-01"), "dividend")] == pytest.approx(0.50)  # before the split: undone
    assert a[(pd.Timestamp("2012-06-01"), "dividend")] == pytest.approx(0.30)  # after: unchanged
    assert a[(pd.Timestamp("2011-01-03"), "split")] == 2.0


def _sp500():
    cols = ["date", "action", "ticker", "name", "contraticker", "contraname", "note"]
    rows = [
        ("1998-03-31", "historical", "LEHMQ", "", "", "", ""),
        ("1998-03-31", "historical", "DELL1", "", "", "", ""),
        ("2008-09-16", "removed", "LEHMQ", "", "", "", ""),
        ("2009-06-30", "historical", "DELL1", "", "", "", ""),
        ("2009-06-30", "historical", "BKNG", "", "", "", ""),
        ("2009-11-19", "added", "BKNG", "", "", "", ""),  # deliberately inconsistent with the snapshot
        ("2013-10-30", "removed", "DELL1", "", "", "", ""),
    ]
    return pd.DataFrame(rows, columns=cols)


def test_sp500_membership_intervals_and_snapshot_check():
    ids = ticker_map(_tickers())
    m = parse_sp500_membership(_sp500(), ids)
    assert ALL_SCHEMAS["index_membership"].validate(m) == []
    iv = m.set_index("symbol")
    assert iv.loc["SHARADAR:188897", "start_date"] == pd.Timestamp("1998-03-31")
    assert iv.loc["SHARADAR:188897", "end_date"] == pd.Timestamp("2008-09-16")  # [start, end)
    assert iv.loc["SHARADAR:196456", "start_date"] == pd.Timestamp("2009-11-19")
    assert pd.isna(iv.loc["SHARADAR:196456", "end_date"])
    bad = membership_snapshot_mismatches(m, _sp500(), ids)
    assert list(bad["security_id"]) == ["SHARADAR:196456"]  # BKNG in the 2009-06-30 snapshot only


def test_inferred_ticker_never_overlaps_a_delisted_holder():
    # no ticker-change history: current DELL's inferred ticker must not cover Dell Inc's lifetime
    t = _tickers()
    t.loc[t["ticker"] == "DELL", "firstpricedate"] = "1997-12-31"
    out = parse_security_master(t, _actions().iloc[0:0])
    assert out["diagnostics"]["ticker_conflicts_trimmed"] >= 1
    ids = out["security_identifiers"]
    cur = ids[(ids["security_id"] == "SHARADAR:124114") & (ids["id_type"] == "ticker")]
    assert cur["valid_from"].min() == pd.Timestamp("2013-10-30")
    SecurityMaster(out["securities"], out["security_identifiers"], out["security_events"])  # validates


def test_acceptance_checks_on_fixture_master():
    from quantlab.data.acceptance import check_cik_coverage, check_ticker_resolution

    m = _master()
    sm = SecurityMaster(m["securities"], m["security_identifiers"], m["security_events"])
    r = check_ticker_resolution(sm, [("DELL", "2010-06-01", "DELL INC"), ("PCLN", "2010-06-01", "PRICELINE"),
                                     ("DELL", "2010-06-01", "DELL TECHNOLOGIES")])
    assert not r.passed and r.summary == "2/3 correct"
    mem = parse_sp500_membership(_sp500(), ticker_map(_tickers()))
    assert check_cik_coverage(sm, mem).passed  # all three members carry a CIK


def test_overlapping_dated_ticker_claims_become_unresolvable_not_guessed():
    # vendor inconsistency: two dated ticker changes give RIF to two funds on 2012-01-25..26
    t = pd.DataFrame([
        ("funds", 1, "RIF2", "RMR REAL ESTATE INCOME FUND", "NYSE", "Y", "CEF", "", "", "2003-12-19", "2012-01-27", None),
        ("funds", 2, "SEVN", "SEVEN HILLS REALTY TRUST", "NYSE", "N", "CEF", "", "", "2006-05-26", "2026-12-08", None),
    ], columns=_tickers().columns)
    a = pd.DataFrame([
        ("2009-07-01", "tickerchangefrom", "RIF2", "", None, "RMR", "N/A"),
        ("2009-07-01", "tickerchangeto", "RIF2", "", None, "RIF", "N/A"),
        ("2012-01-27", "tickerchangefrom", "RIF2", "", None, "RIF", "N/A"),
        ("2012-01-27", "tickerchangeto", "RIF2", "", None, "RIF2", "N/A"),
        ("2012-01-25", "tickerchangefrom", "SEVN", "", None, "RAP", "N/A"),
        ("2012-01-25", "tickerchangeto", "SEVN", "", None, "RIF", "N/A"),
        ("2020-07-30", "tickerchangefrom", "SEVN", "", None, "RIF", "N/A"),
        ("2020-07-30", "tickerchangeto", "SEVN", "", None, "RMRM", "N/A"),
    ], columns=_actions().columns)
    out = parse_security_master(t, a)
    assert out["diagnostics"]["ambiguous_tickers"] == ["RIF"]
    assert out["diagnostics"]["ambiguous_ticker_days_removed"] == 4  # 2 days x 2 claimants
    sm = SecurityMaster(out["securities"], out["security_identifiers"], out["security_events"])
    assert sm.resolve("RIF", "2011-06-01") == "SHARADAR:1"
    assert sm.resolve("RIF", "2015-06-01") == "SHARADAR:2"
    from quantlab.data.security_master import UnknownIdentifier
    with pytest.raises(UnknownIdentifier):
        sm.resolve("RIF", "2012-01-25")


def test_action_agreement_tolerates_unadjustment_rounding_only():
    from quantlab.data.acceptance import check_price_agreement

    bars = pd.DataFrame({"session": pd.to_datetime(["2012-08-08", "2012-08-09", "2012-08-10"]), "close": [620.0] * 3})
    acts = lambda v: pd.DataFrame({"ex_date": pd.to_datetime(["2012-08-09"]), "action": ["dividend"], "value": [v]})  # noqa: E731
    assert check_price_agreement([("AAPL", bars, bars, acts(2.6499), acts(2.65))]).passed
    assert not check_price_agreement([("AAPL", bars, bars, acts(2.40), acts(2.65))]).passed


def test_ticker_batches_respect_the_api_limits():
    from quantlab.data.providers.sharadar import ticker_batches

    tks = [f"T{i:04d}" for i in range(500)] + ["A", "B"] * 40
    batches = ticker_batches(tks)
    assert all(len(",".join(b)) <= 200 and len(b) <= 30 for b in batches)
    assert [t for b in batches for t in b] == tks


def test_http_errors_never_contain_the_api_key(monkeypatch):
    import httpx

    from quantlab.data.providers.sharadar import SharadarProvider

    secret = "SECRETKEY1234567890"

    def fake_get(url, params=None, **kw):
        req = httpx.Request("GET", url, params=params)
        return httpx.Response(400, request=req, text=f'{{"error":"bad","echo":"{params["api_key"]}"}}')

    monkeypatch.setattr(httpx, "get", fake_get)
    with pytest.raises(RuntimeError) as e:
        SharadarProvider(api_key=secret, throttle=0).query("stocks", ticker="AAPL")
    assert secret not in str(e.value) and "<redacted>" in str(e.value)


def test_zero_dividends_are_dropped():
    a = pd.concat([_actions(), pd.DataFrame([("2016-03-23", "dividend", "BKNG", "BOOKING HOLDINGS INC", 0.0,
                                              "N/A", "N/A")], columns=_actions().columns)])
    acts = parse_corporate_actions(a, ticker_map(_tickers()))
    assert ALL_SCHEMAS["corporate_actions"].validate(acts) == []
    assert pd.Timestamp("2016-03-23") not in set(acts["ex_date"])
