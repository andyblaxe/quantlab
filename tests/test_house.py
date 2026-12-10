"""House periodic transaction reports: index, PDF-text parser, timestamps, resolution (no network).

The text fixtures copy the shapes seen in real extracted PTR text (names replaced): small-caps glyphs
extracted as mixed case (``gOOgl``), a transaction line printed before its asset's ``[ST]`` code, an
amount range split over two lines with metadata in between, a 2014 report without asset-type codes,
a 2026 report whose label glyphs come out as NUL bytes, and an asset cell broken by a page break.
"""

import httpx
import numpy as np
import pandas as pd
import pytest

from quantlab.calendar import get_calendar
from quantlab.data.providers.house import (
    HouseProvider,
    available_at,
    build_frames,
    classify_text,
    parse_amount,
    parse_index,
    parse_ptr_text,
    ptr_filings,
    quality_by_year,
    resolve_securities,
    ticker_variants,
)
from quantlab.data.security_master import SecurityMaster
from quantlab.data.validation import validate_generic

D = pd.Timestamp
UTC = lambda s: pd.Timestamp(s, tz="UTC")

HEADER = """Filing ID #20099999
PerioDic tranSaction rePort
Clerk of the House of Representatives • Legislative Resource Center • 135 Cannon Building • Washington, DC 20515
filer information
name: Hon. Jane Doe
Status: Member
State/District: ZZ01
tranSactionS
iD owner asset transaction
type
Date notification
Date
amount cap.
gains >
$200?
"""
FOOTER = """* For the complete list of asset type abbreviations, please visit https://fd.house.gov/reference/asset-type-codes.aspx.
initial Public offeringS
Yes No
certification anD Signature
I CERTIFY that the statements I have made on the attached Periodic Transaction Report are true.
Digitally Signed: Hon. Jane Doe , 03/20/2020
"""

PTR_2020 = HEADER + """2000000597 JT aCI Worldwide, Inc. (aCIW) [ST] P 01/07/2020 02/01/2020 $1,001 - $15,000
FILINg STaTUS: New
SUBHoLDINg oF: Family Trust > Brokerage account 1
Alphabet Inc. - Class A (gOOgl)
[ST]
FIlINg STATuS: New
P 02/28/2020 03/20/2020 $1,001 - $15,000
Royal Dutch Shell PlC Royal
Dutch Shell PlC American
Depositary Shares (RDS.B) [ST]
S 02/21/2020 03/20/2020 $15,001 -
$50,000
FIlINg STATuS: New
SP grocery outlet Holding Corp. (go)
P 01/28/2020 02/01/2020 $1,001 - $15,000
[ST]
FILINg STaTUS: New
Apple Inc. (AAPL) [ST] S (partial) 09/08/2020 09/11/2020 $15,001 -
FILINg STATUS: New
SUbHOLdINg OF: Account 69
$50,000
bANK NOVA SCOTIA 0% 1Y: LKd
EURO STOXX 50 INdEX dUE
09/24/2020 CPN 0.000% dUE
09/24/20 [OT]
S 09/24/2020 09/28/2020 $15,001 -
$50,000
iD owner asset transaction
type
Date notification
Date
amount cap.
gains >
$200?
FILINg STATUS: New
LOCATION: US
Redemption
dESCRIPTION: bANK NOVA SCOTIA 0% 1Y
Principal U.S. Mega-Cap ETF P 09/21/2020 09/25/2020 $1,001 - $15,000
iD owner asset transaction
type
Date notification
Date
amount cap.
gains >
$200?
(USMC) [ST]
FILINg STATUS: New
DC Big Fund Holdings (BIG) [OP] E 01/10/2020 02/01/2020 Over $50,000,000
FILINg STATUS: Amended
""" + FOOTER

PTR_2014 = """Filing ID #20000001
PerioDic tranSaction rePort
filer information
name: Mr. John Roe
tranSactionS
iD owner asset transaction
type
Date notification
Date
amount
sP Northwest Natural gas Company
(NWN)
FIlINg sTaTus: New
P 03/21/2014 04/14/2014 $1,001 - $15,000
Some Municipal Bond Fund
FIlINg sTaTus: New
S 03/25/2014 04/14/2014 $15,001 - $50,000
commentS
initial Public offeringS
"""

PTR_2026 = ("Filing ID #20034000\nP\x00\x00\x00\x00 T\x00\x00\x00 R\x00\x00\nT\x00\x00\x00\x00\n"
            "ID Owner Asset Transaction\nDate Notification\nType\nDate\nAmount Cap.\nGains >\n$200?\n"
            "US Treasury Note 3.5% DUE 1/31/30\n(91282CGJ4) [GS]\n"
            "F\x00\x00\x00\x00\x00 S\x00\x00\x00\x00\x00: New\nS\x00\x00\x00\x00\x00\x00\x00\x00\x00 O\x00: SCH1\n"
            "P 03/24/2026 04/08/2026 $15,001 -\n$50,000\n"
            "Berkshire Hathaway Inc. Class B (BRK/B) [ST] S 03/02/2026 03/30/2026 $50,001 - $100,000\n"
            "F\x00\x00\x00\x00\x00 S\x00\x00\x00\x00\x00: New\n"
            "* For the complete list of asset type abbreviations, please visit https://fd.house.gov/.\n"
            "I\x00\x00\x00\x00\x00\x00\x00\x00\x00 V\x00\x00\x00\x00\x00\x00 D\x00\x00\x00\x00\x00\nSCH1\n"
            "L\x00\x00\x00\x00\x00\x00\x00: US\n")

INDEX_XML = """﻿<?xml version="1.0" encoding="utf-8"?>
<FinancialDisclosure>
  <Member><Prefix>Hon.</Prefix><Last>Doe</Last><First>Jane</First><Suffix /><FilingType>P</FilingType>
    <StateDst>ZZ01</StateDst><Year>2020</Year><FilingDate>3/20/2020</FilingDate><DocID>20099999</DocID></Member>
  <Member><Prefix /><Last>(Roe</Last><First>John</First><Suffix>Jr.</Suffix><FilingType>P</FilingType>
    <StateDst>ZZ02</StateDst><Year>2020</Year><FilingDate>8/20/2020</FilingDate><DocID>8200001</DocID></Member>
  <Member><Prefix /><Last>Doe</Last><First>Jane</First><Suffix /><FilingType>O</FilingType>
    <StateDst>ZZ01</StateDst><Year>2020</Year><FilingDate>5/15/2020</FilingDate><DocID>10000001</DocID></Member>
</FinancialDisclosure>""".encode("utf-8")


def _rows(text):
    rows, diag = parse_ptr_text(text)
    return pd.DataFrame(rows), diag


# --- index ----------------------------------------------------------------------------------------
def test_index_parser_keeps_ptrs_only():
    idx = parse_index(INDEX_XML)
    assert len(idx) == 3
    p = ptr_filings(idx)
    assert p["doc_id"].tolist() == ["20099999", "8200001"]
    assert p["member"].tolist() == ["Jane Doe", "John Roe Jr."]
    assert p["filing_date"].tolist() == [D("2020-03-20"), D("2020-08-20")]
    assert p["state_district"].tolist() == ["ZZ01", "ZZ02"]


# --- PDF text ----------------------------------------------------------------------------------------
def test_scanned_reports_are_flagged_not_guessed():
    assert classify_text("") == "scanned"
    assert classify_text("   \n  ") == "scanned"
    assert classify_text(PTR_2020) == "electronic"


def test_amount_ranges():
    assert parse_amount("$1,001 - $15,000") == (1001.0, 15000.0)
    assert parse_amount("$15,001 -") == (15001.0, 50000.0)  # upper bound from the standard range
    lo, hi = parse_amount("Over $50,000,000")
    assert lo == 50_000_001 and np.isnan(hi)
    lo, hi = parse_amount("Spouse/DC Over $1,000,000")
    assert lo == 1_000_001 and np.isnan(hi)
    assert all(np.isnan(parse_amount("n/a")))
    assert parse_amount("$758.17") == (758.17, 758.17)  # exact amount disclosed
    assert parse_amount("$1,500 - $2,000") == (1500.0, 2000.0)


def test_electronic_2020_report():
    df, diag = _rows(PTR_2020)
    assert diag["has_table"] and diag["transactions"] == 8
    assert diag["no_amount"] == diag["bad_date"] == 0
    assert df["ticker"].fillna("-").tolist() == ["ACIW", "GOOGL", "RDS.B", "GO", "AAPL", "-", "USMC", "BIG"]
    assert df["owner"].tolist() == ["JT", "SELF", "SELF", "SP", "SELF", "SELF", "SELF", "DC"]
    assert df["tx_type"].tolist() == ["P", "P", "S", "P", "S_PARTIAL", "S", "P", "E"]
    assert df["asset_type"].tolist() == ["ST", "ST", "ST", "ST", "ST", "OT", "ST", "OP"]
    assert df.loc[0, "tx_date"] == D("2020-01-07") and df.loc[0, "notification_date"] == D("2020-02-01")
    assert df.loc[2, "asset_name"].startswith("Royal Dutch Shell PlC Royal Dutch")
    assert (df.loc[2, "amount_low"], df.loc[2, "amount_high"]) == (15001.0, 50000.0)
    assert (df.loc[4, "amount_low"], df.loc[4, "amount_high"]) == (15001.0, 50000.0)
    # the description fragment "Redemption" must not leak into the next asset
    assert df.loc[6, "asset_name"] == "Principal U.S. Mega-Cap ETF (USMC)"
    assert df.loc[7, "amount_low"] == 50_000_001 and np.isnan(df.loc[7, "amount_high"])
    assert df["filing_status"].tolist() == ["New"] * 7 + ["Amended"]


def test_2014_report_without_asset_type_codes():
    df, diag = _rows(PTR_2014)
    assert len(df) == 2
    assert df.loc[0, "owner"] == "SP" and df.loc[0, "ticker"] == "NWN" and df.loc[0, "asset_type"] == ""
    # an asset with no ticker or code, separated from its line by metadata, is still kept
    assert df.loc[1, "asset_name"] == "Some Municipal Bond Fund" and pd.isna(df.loc[1, "ticker"])


def test_2026_report_with_dropped_label_glyphs():
    df, diag = _rows(PTR_2026)
    assert len(df) == 2
    assert df.loc[0, "asset_type"] == "GS" and pd.isna(df.loc[0, "ticker"])  # a CUSIP is not a ticker
    assert df.loc[0, "asset_name"] == "US Treasury Note 3.5% DUE 1/31/30 (91282CGJ4)"
    assert df.loc[0, "filing_status"] == "New"
    assert df.loc[1, "ticker"] == "BRK/B" and df.loc[1, "amount_high"] == 100_000


def test_report_without_a_transaction_table():
    rows, diag = parse_ptr_text("Filing ID #1\nsomething else entirely\n" * 20)
    assert rows == [] and not diag["has_table"]


# --- timestamps ----------------------------------------------------------------------------------------
def test_available_at_is_next_open_after_filing_or_later_posting():
    cal = get_calendar()
    fd = pd.Series([D("2020-02-25"), D("2020-08-20"), D("2020-03-20"), D("2020-07-17")])
    posted = pd.Series([UTC("2020-02-25 23:36"),  # electronic, after the close: next open
                        UTC("2020-08-21 14:16"),  # scan posted the next day, after its open
                        pd.NaT,                   # unknown posting time
                        UTC("2020-07-17 15:00")])  # filed on a Friday, posted intraday
    a = available_at(fd, posted)
    assert a[0] == cal.session_open(D("2020-02-26"))
    assert a[1] == UTC("2020-08-21 14:16")
    assert a[2] == cal.session_open(D("2020-03-23"))  # Friday filing → Monday open
    assert a[3] == cal.session_open(D("2020-07-20"))
    assert (a > fd.dt.tz_localize("UTC")).all()  # never on the filing date itself
    sat = available_at(pd.Series([D("2014-07-26"), D("2020-12-24")]))  # Saturday; day before a holiday
    assert sat.tolist() == [cal.session_open(D("2014-07-28")), cal.session_open(D("2020-12-28"))]


def _frames():
    filings = ptr_filings(parse_index(INDEX_XML))
    filings["posted_at"] = [UTC("2020-03-20 15:00"), UTC("2020-08-21 14:16")]
    rows, _ = parse_ptr_text(PTR_2020)
    return build_frames(filings, {"20099999": ("parsed", rows), "8200001": ("scanned", [])})


def test_frames_validate_against_canonical_schemas():
    trades, filings = _frames()
    assert validate_generic(trades, "congress_trades").ok
    assert validate_generic(filings, "congress_filings").ok
    assert filings.set_index("doc_id")["text_status"].to_dict() == {"20099999": "parsed", "8200001": "scanned"}
    assert len(trades) == 8 and (trades["doc_id"] == "20099999").all()
    assert trades["tx_index"].tolist() == list(range(8))
    assert (trades["available_at"] > trades["filing_date"].dt.tz_localize("UTC")).all()
    assert (trades["chamber"] == "house").all() and (trades["source"] == "house_clerk").all()


# --- security resolution and quality -------------------------------------------------------------------
def _master():
    sec = pd.DataFrame([("S:GOOGL", "stock", D("2004-08-19"), pd.NaT), ("S:RDSB", "adr", D("2005-07-20"), D("2022-01-28")),
                        ("S:AAPL", "stock", D("1980-12-12"), pd.NaT), ("S:GO", "stock", D("2019-06-20"), pd.NaT),
                        ("S:GO_OLD", "stock", D("2000-01-03"), D("2010-01-04"))],
                       columns=["security_id", "asset_type", "first_session", "last_session"])
    sec["available_at"], sec["source"] = UTC("2026-01-01"), "test"
    ids = pd.DataFrame([("S:GOOGL", "ticker", "GOOGL", D("2015-10-05"), pd.NaT),
                        ("S:GOOGL", "ticker", "GOOG", D("2004-08-19"), D("2015-10-02")),
                        ("S:RDSB", "ticker", "RDS-B", D("2005-07-20"), D("2022-01-28")),
                        ("S:AAPL", "ticker", "AAPL", D("1980-12-12"), pd.NaT),
                        ("S:GO", "ticker", "GO", D("2019-06-20"), pd.NaT),
                        ("S:GO_OLD", "ticker", "GO", D("2000-01-03"), D("2010-01-04"))],
                       columns=["security_id", "id_type", "value", "valid_from", "valid_to"])
    ids["available_at"], ids["source"] = UTC("2026-01-01"), "test"
    return SecurityMaster(sec, ids)


def test_ticker_variants():
    assert ticker_variants("AAPL") == ["AAPL"]
    assert set(ticker_variants("BRK/B")) == {"BRK/B", "BRK.B", "BRK-B", "BRKB"}


def test_resolution_is_dated_and_reports_unmatched():
    trades, filings = _frames()
    t = resolve_securities(trades, _master())
    got = dict(zip(t["ticker"].fillna("-"), t["resolve_status"]))
    assert got["GOOGL"] == "resolved" and got["RDS.B"] == "resolved" and got["GO"] == "resolved"
    assert got["ACIW"] == "unknown" and got["-"] == "no_ticker"
    sid = dict(zip(t["ticker"].fillna("-"), t["security_id"]))
    assert sid["GO"] == "S:GO"  # the 2020 holder of the reused ticker, not the 2000s one
    assert sid["RDS.B"] == "S:RDSB"  # share-class punctuation differs between filer and vendor
    assert validate_generic(t, "congress_trades").ok


def test_quality_report_is_aggregate():
    trades, filings = _frames()
    q = quality_by_year(filings, resolve_securities(trades, _master()))
    assert list(q.index) == [2020, "all"]
    r = q.loc[2020]
    assert (r["ptr_filings"], r["electronic"], r["scanned"], r["transactions"]) == (2, 1, 1, 8)
    assert r["purchases"] == 4 and r["sales"] == 3 and r["exchanges"] == 1
    assert r["pct_with_ticker"] == 87.5
    assert 0 < r["pct_resolved_of_ticker"] < 100


# --- provider plumbing (mock transport) ------------------------------------------------------------------
def test_provider_caches_and_records_posting_time(tmp_path):
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("2020FD.xml", INDEX_XML)
        z.writestr("2020FD.txt", "ignored")
    calls = []

    def handler(req):
        calls.append(str(req.url))
        if req.url.path.endswith("2020FD.zip"):
            return httpx.Response(200, content=buf.getvalue())
        if req.url.path.endswith("20099999.pdf"):
            return httpx.Response(200, content=b"%PDF-1.4 fake",
                                  headers={"Last-Modified": "Fri, 20 Mar 2020 15:01:33 GMT"})
        return httpx.Response(404, content=b"not found")

    p = HouseProvider(raw_dir=tmp_path, client=httpx.Client(transport=httpx.MockTransport(handler)))
    p._last = -1e9
    assert len(ptr_filings(p.index(2020))) == 2
    path, posted = p.pdf(2020, "20099999")
    assert path is not None and path.read_bytes().startswith(b"%PDF") and posted == UTC("2020-03-20 15:01:33")
    missing, posted2 = p.pdf(2020, "8200001")
    assert missing is None and pd.isna(posted2)
    n = len(calls)
    p.index(2020), p.pdf(2020, "20099999"), p.pdf(2020, "8200001")  # all served from the cache
    assert len(calls) == n
    assert all("User-Agent" not in c for c in calls)


def test_provider_refuses_impolite_throttle(tmp_path):
    with pytest.raises(ValueError):
        HouseProvider(raw_dir=tmp_path, throttle=0.1)


def test_type_letter_printed_before_metadata_and_dates_later():
    text = HEADER + """JT Decatur ala City Brd Ed spl Tax sch Wts P FIlINg sTaTus: New
07/3/2014 07/3/2014 $15,001 - $50,000
georgia St Rd & Twy au 5.0% 06/01/18 S FILINg STaTUS: amended
SUBHoLdINg oF: Brokerage 5000
11/13/2014 12/8/2014 $15,001 - $50,000
Illinois St Unemploy 5.0% 6/15/17 P 11/25/2014 12/8/2014 $100,001 - $250,000
FILINg STaTUS: New
""" + FOOTER
    df, _ = _rows(text)
    assert df["asset_name"].tolist() == ["Decatur ala City Brd Ed spl Tax sch Wts", "georgia St Rd & Twy au 5.0% 06/01/18",
                                         "Illinois St Unemploy 5.0% 6/15/17"]
    assert df["tx_type"].tolist() == ["P", "S", "P"]
    assert df["tx_date"].tolist() == [D("2014-07-03"), D("2014-11-13"), D("2014-11-25")]
    assert df["filing_status"].tolist() == ["New", "Amended", "New"]
    assert df["owner"].tolist() == ["JT", "SELF", "SELF"]


def test_resolution_falls_back_to_the_filing_date_ticker():
    t = pd.DataFrame({"ticker": ["GOOGL", "GOOGL", "ZZZZF"], "tx_date": [D("2015-09-21")] * 3,
                      "filing_date": [D("2015-10-20"), D("2015-09-30"), D("2015-10-20")]})
    r = resolve_securities(t, _master())
    # GOOGL only existed from 2015-10-05: the filer wrote the ticker current at filing
    assert r["resolve_status"].tolist() == ["resolved", "unknown", "unknown"]
    assert r.loc[0, "security_id"] == "S:GOOGL"


def test_visual_order_layout_and_wrapped_amounts():
    """Text rebuilt from page coordinates: the transaction shares a row with the cell's first line."""
    from quantlab.data.providers.house import layout_text
    tsv = "\n".join([
        "0\t700.0\t25.0\tID Owner Asset Transaction", "0\t700.0\t327.0\tDate Notification",
        "0\t688.0\t262.0\tType", "0\t688.0\t383.0\tDate Gains >",
        "0\t650.0\t65.0\tSP", "0\t650.0\t104.0\tAdvanced Drainage Systems, Inc.",
        "0\t650.0\t262.0\tP 06/17/2025 08/13/2025 $1,001 - $15,000", "0\t640.0\t104.0\tCommon Stock (WMS) [ST]",
        "0\t623.0\t104.0\tF\x00\x00\x00\x00\x00 S\x00\x00\x00\x00\x00: New",
        "0\t590.0\t65.0\tSP", "0\t590.0\t104.0\tBlue Water Investors LLC",
        "0\t590.0\t262.0\tS 05/04/2018 05/31/2018 Spouse/DC over", "0\t580.0\t104.0\t[OL] $1,000,000",
        "0\t563.0\t104.0\tF\x00\x00\x00\x00\x00 S\x00\x00\x00\x00\x00: New",
        "0\t556.0\t104.0\tD\x00\x00\x00\x00\x00: Shares were exchanged in the merger for shares of",
        "0\t548.0\t104.0\tMedtronic plc (NYSE: MDT).",
        "0\t540.0\t104.0\tApple Inc. (AAPL) [ST]", "0\t540.0\t262.0\tS (partial) 07/10/2025 08/13/2025 $15,001 -",
        "0\t530.0\t262.0\t$50,000",
    ])
    text = layout_text(tsv)
    assert text.splitlines()[2] == "SP Advanced Drainage Systems, Inc. P 06/17/2025 08/13/2025 $1,001 - $15,000"
    df, diag = _rows(text)
    assert df["ticker"].fillna("-").tolist() == ["WMS", "-", "AAPL"]
    assert df.loc[0, "asset_name"] == "Advanced Drainage Systems, Inc. Common Stock (WMS)"
    assert df.loc[1, "amount_low"] == 1_000_001 and np.isnan(df.loc[1, "amount_high"])
    assert df.loc[1, "asset_type"] == "OL" and df.loc[1, "asset_name"] == "Blue Water Investors LLC"
    assert (df.loc[2, "amount_low"], df.loc[2, "amount_high"]) == (15001.0, 50000.0)
    assert df.loc[2, "asset_name"] == "Apple Inc. (AAPL)"  # the wrapped description is not glued on
    assert diag["no_asset"] == diag["no_amount"] == 0
