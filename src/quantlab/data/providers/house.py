"""US House periodic transaction reports (PTRs) from the Clerk of the House — free, official.

Sources
-------
* Yearly index ``financial-pdfs/{YEAR}FD.zip`` → ``{YEAR}FD.xml``: one ``<Member>`` per disclosure
  (Prefix, Last, First, Suffix, FilingType, StateDst, Year, FilingDate, DocID). FilingType ``P`` = PTR.
* One PDF per PTR, ``ptr-pdfs/{YEAR}/{DocID}.pdf``. Electronically filed reports (DocID ``2…``) have a
  text layer; paper filings (DocID ``8…``/``9…``) are scans. Scans are counted and flagged
  (``text_status = "scanned"``), never guessed at — OCR is out of scope.

Point-in-time rules (see DATA.md)
---------------------------------
* The signal time is the **filing**, never the trade: members may report a trade up to 45 days
  after it happens (and some report later). ``tx_date`` is kept for measuring the lag only.
* The index publishes a filing *date* without a time. The PDF's HTTP ``Last-Modified`` header is the
  time the Clerk's server got the file: for electronic reports it falls on the filing date, sometimes
  after the close; paper scans are often posted the next day, after that day's open. So
  ``available_at = max(open of the first session after filing_date, posted_at)`` — ``posted_at`` can
  only make the timestamp later, never earlier. (A later re-upload would also make it later: safe.)

Text extraction
---------------
``pypdf`` when installed; otherwise macOS PDFKit through ``osascript`` (no extra dependency). The
two order text differently, so the parser does not rely on line order within a transaction beyond
"asset text, then the type/date/amount line": metadata lines are recognised by their label, the
amount's upper bound is derived from the standard disclosure ranges, and a stray ``[ST]`` asset-type
code after the transaction line is attached back to it. Extracted text is cached next to the PDF.

Be polite to the Clerk's server: requests are throttled (``throttle`` ≥ 0.5 s), raw files are cached
under ``data/raw/house/`` (git-ignored) and the User-Agent is generic.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from quantlab.calendar import get_calendar
from quantlab.config import get_settings
from quantlab.data.providers.base import DataProvider, ProviderInfo, ProviderNotConfigured
from quantlab.data.schemas import CONGRESS_FILINGS, CONGRESS_TRADES
from quantlab.data.security_master import AmbiguousIdentifier, SecurityMaster, UnknownIdentifier
from quantlab.provenance import DataLabel, Dataset, Provenance

SOURCE = "house_clerk"
BASE = "https://disclosures-clerk.house.gov/public_disc"
INDEX_URL = BASE + "/financial-pdfs/{year}FD.zip"
PTR_URL = BASE + "/ptr-pdfs/{year}/{doc_id}.pdf"
USER_AGENT = "Mozilla/5.0 (compatible; research-data-client)"

# disclosure ranges: lower bound -> upper bound (USD). The STOCK Act form uses exactly these.
AMOUNT_RANGES = {
    1: 1_000, 1_001: 15_000, 15_001: 50_000, 50_001: 100_000, 100_001: 250_000, 250_001: 500_000,
    500_001: 1_000_000, 1_000_001: 5_000_000, 5_000_001: 25_000_000, 25_000_001: 50_000_000,
}
# House asset-type codes (https://fd.house.gov/reference/asset-type-codes.aspx), the ones that can
# carry an exchange ticker. Others (GS treasuries, CS corporate bonds, ...) put CUSIPs in brackets.
LISTED_ASSET_TYPES = frozenset({"ST", "EF", "OP", "RE", "ET"})

OWNER_RE = re.compile(r"^(SP|JT|DC)\s+(.*)$", re.I)
TX_RE = re.compile(
    r"(?:^|(?<=\s))(P|S\s*\(\s*partial\s*\)|S|E)\s+(\d{1,2}/\d{1,2}/\d{2,4})\s+(\d{1,2}/\d{1,2}/\d{2,4})\b\s*(.*)$",
    re.I)
TX_TYPE_ONLY_RE = re.compile(r"^(P|S\s*\(\s*partial\s*\)|S|E)$", re.I)
TX_NO_DATES_RE = re.compile(r"^(P|S\s*\(\s*partial\s*\)|S|E)\s+\d{1,2}/\d{1,2}/\d{2,4}$", re.I)
AMOUNT_RE = re.compile(r"(?:(spouse/dc\s+)?over\s+\$\s*([\d,]+))|(?:\$\s*([\d,]+(?:\.\d+)?)\s*(-\s*(?:\$\s*([\d,]+))?)?)", re.I)
AMOUNT_TAIL_RE = re.compile(r"^-?\s*\$\s*[\d,]+\s*-?$")
CODE_RE = re.compile(r"\[\s*([A-Za-z0-9]{2})\s*\]")
CODE_ONLY_RE = re.compile(r"^\[\s*[A-Za-z0-9]{2}\s*\]$")
# the tail of an asset cell pushed past a page break: "(USMC) [ST]"
CELL_TAIL_RE = re.compile(r"^\([^()]{1,12}\)\s*(?:\[\s*[A-Za-z0-9]{2}\s*\])?$")
PAREN_RE = re.compile(r"\(([^()]{1,15})\)")
TICKER_SHAPE = re.compile(r"^[A-Z]{1,5}(?:[.\-/][A-Z]{1,2})?$")
# per-transaction metadata: "FILING STATUS: New", "SUBHOLDING OF: ...", "DESCRIPTION: ...". Newer
# PDFs lose most label glyphs ("F      S     : New"): a letter followed by wide gaps, then a colon.
META_RE = re.compile(r"^(?:(filing\s*status|subholding\s*of|location|description|comments?|cap\.?\s*gains)\s*:"
                     r"|[A-Za-z](?:\s{2,}[A-Za-z]?)+\s*:)(.*)$", re.I)
SKELETON_RE = re.compile(r"^[A-Za-z](?:\s{2,}[A-Za-z])+\s*$")  # glyph-stripped section heading
# "<asset> P FILING STATUS: New" with the dates and amount on a later line
TYPE_THEN_META_RE = re.compile(r"^(.*?)\s(P|S\s*\(\s*partial\s*\)|S|E)\s+((?:filing\s*status|F\s{2,}S\s*)\s*:.*)$", re.I)
DATES_ONLY_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}/\d{1,2}/\d{2,4}\b")
START_RE = re.compile(r"^id\s+owner\s+asset", re.I)
STOP_PREFIXES = ("initial public offering", "investment vehicle details", "certification and signature",
                 "i certify", "digitally signed", "asset class details")
NOISE = {"id", "owner", "asset", "transaction", "type", "transaction type", "date", "notification",
         "date notification", "notification date", "amount", "amount cap.", "cap.", "gains >", "$200?",
         "gains > $200?", "cap. gains > $200?"}
HEADER_WORDS = {"id", "owner", "asset", "transaction", "type", "date", "notification", "amount", "cap.",
                "gains", ">", "$200?"}  # column-header fragments, alone or merged on one row
NOISE_PREFIXES = ("id owner asset", "* for the complete list", "filing id #", "clerk of the house",
                  "* asset class details")


# --- index ---------------------------------------------------------------------------------------
def parse_index(xml_bytes: bytes) -> pd.DataFrame:
    """``{YEAR}FD.xml`` → one row per disclosure (all filing types)."""
    root = ET.fromstring(xml_bytes.decode("utf-8-sig").encode())
    rows = []
    for m in root.iter("Member"):
        g = {c.tag: (c.text or "").strip() for c in m}
        name = " ".join(p for p in (g.get("First", ""), g.get("Last", ""), g.get("Suffix", "")) if p)
        rows.append({"doc_id": g.get("DocID", ""), "year": int(g["Year"]) if g.get("Year", "").isdigit() else None,
                     "filing_type": g.get("FilingType", ""), "member": re.sub(r"[()]", "", name).strip(),
                     "state_district": g.get("StateDst", ""),
                     "filing_date": pd.to_datetime(g.get("FilingDate", ""), format="%m/%d/%Y", errors="coerce")})
    df = pd.DataFrame(rows, columns=["doc_id", "year", "filing_type", "member", "state_district", "filing_date"])
    df["filing_date"] = pd.to_datetime(df["filing_date"])
    return df


def ptr_filings(index: pd.DataFrame) -> pd.DataFrame:
    return index[index["filing_type"] == "P"].drop_duplicates("doc_id").reset_index(drop=True)


# --- PTR text --------------------------------------------------------------------------------------
def classify_text(text: str) -> str:
    """'electronic' when the PDF has a usable text layer, else 'scanned'."""
    t = (text or "").lower()
    return "electronic" if len(t.strip()) > 200 and "transaction" in t else "scanned"


def _norm(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def _date(s: str) -> pd.Timestamp:
    for fmt in ("%m/%d/%Y", "%m/%d/%y"):
        d = pd.to_datetime(s, format=fmt, errors="coerce")
        if d is not pd.NaT and not pd.isna(d):
            return d
    return pd.NaT


def parse_amount(text: str) -> tuple[float, float]:
    """'$15,001 - $50,000' / '$15,001 -' / 'Over $50,000,000' → (low, high). Unknown → (nan, nan)."""
    m = AMOUNT_RE.search(text or "")
    if not m:
        return np.nan, np.nan
    if m.group(2):  # "Over $X" / "Spouse/DC Over $X": open-ended
        return float(int(m.group(2).replace(",", "")) + 1), np.nan
    low = float(m.group(3).replace(",", ""))
    if low in AMOUNT_RANGES:
        return low, float(AMOUNT_RANGES[int(low)])
    if m.group(5):
        return low, float(m.group(5).replace(",", ""))
    if not m.group(4):  # a single figure: some filers disclose the exact amount
        return low, low
    return low, np.nan


def _asset_fields(lines: list[str]) -> dict:
    owner = "SELF"
    lines = [ln for ln in lines if ln]
    if lines:  # some filers fill the ID column ("2000000597 SP Akamai ...")
        lines[0] = re.sub(r"^\d{5,}\s+", "", lines[0])
    # an owner code marks the start of a transaction's asset cell; anything before it is spill-over
    for i, ln in enumerate(lines):
        m = OWNER_RE.match(ln)
        if m and (i == 0 or len(m.group(2)) > 2):
            owner, lines = m.group(1).upper(), [m.group(2)] + lines[i + 1:]
            break
    text = _norm(" ".join(lines))
    codes = CODE_RE.findall(text)
    asset_type = codes[-1].upper() if codes else ""
    name = _norm(CODE_RE.sub(" ", text))
    ticker = None
    parens = PAREN_RE.findall(name)
    if parens and asset_type not in ("GS", "CS"):
        cand = parens[-1].strip().upper().replace(" ", "")
        if TICKER_SHAPE.match(cand):
            ticker = cand
    return {"owner": owner, "asset_name": name, "ticker": ticker, "asset_type": asset_type}


def _complete(lines: list[str]) -> bool:
    """Does pending asset text already look like a whole asset cell (type code or trailing ticker)?"""
    text = _norm(" ".join(lines))
    return bool(CODE_RE.search(text)) or bool(re.search(r"\([A-Za-z.\-/]{1,8}\)\s*$", text))


def _preprocess(text: str) -> list[str]:
    # newer PDFs map dropped label glyphs to NUL; treat them as spaces
    raw = [ln.rstrip() for ln in (text or "").replace("\x00", " ").replace("\r", "\n").split("\n")]
    out: list[str] = []
    i = 0
    while i < len(raw):
        ln = raw[i].strip()
        # a transaction type or a half transaction line split from the rest of it
        if (TX_TYPE_ONLY_RE.match(ln) or TX_NO_DATES_RE.match(ln)) and i + 1 < len(raw):
            ln = ln + " " + raw[i + 1].strip()
            i += 1
        if ln:
            out.append(ln)
        i += 1
    return out


def parse_ptr_text(text: str) -> tuple[list[dict], dict]:
    """Transactions in an electronic PTR's text. Returns (rows, diagnostics); rows lack filing fields."""
    lines = _preprocess(text)
    diag = {"has_table": False, "transactions": 0, "no_amount": 0, "bad_date": 0, "no_asset": 0}
    rows: list[dict] = []
    pending: list[str] = []
    discarded: list[str] = []
    held_status: str | None = None
    held_type: str | None = None
    cell_open = False  # the last record's asset cell may continue on the following lines
    after_meta = False  # pending text started after a metadata line (likely a wrapped description)
    started = False
    i = 0
    while i < len(lines):
        raw = lines[i]
        ln = _norm(raw)
        low = ln.lower()
        i += 1
        if not started:
            if START_RE.match(ln):
                started = diag["has_table"] = True
            continue
        if low.startswith(STOP_PREFIXES) or low == "comments" or SKELETON_RE.match(raw):
            break
        if low in NOISE or set(low.split()) <= HEADER_WORDS or low.startswith(NOISE_PREFIXES) or re.match(r"^page \d+ of \d+$", low):
            continue
        split = TYPE_THEN_META_RE.match(raw)
        if split and not TX_RE.search(ln):
            if split.group(1).strip():
                pending.append(_norm(split.group(1)))
            held_type, raw = split.group(2), split.group(3)
            ln = _norm(raw)
        if held_type and DATES_ONLY_RE.match(ln):
            ln = f"{held_type} {ln}"
        meta = META_RE.match(raw)
        if meta and not TX_RE.search(ln):
            label = (meta.group(1) or "").lower().replace(" ", "")
            value = _norm(meta.group(2)).capitalize()
            is_status = label == "filingstatus" or (not label and raw.strip()[:1].upper() == "F"
                                                    and value.lower() in ("new", "amended", "amendment", "deleted"))
            cell_open = False
            after_meta = True
            dropped = bool(pending) and not _complete(pending)
            if dropped:
                discarded, pending = pending, []
            if is_status:
                if pending or dropped or held_type:
                    held_status = value
                elif rows:
                    rows[-1]["filing_status"] = value
            continue
        m = TX_RE.search(ln)
        if m:
            before = ln[:m.start()].strip()
            if before and (OWNER_RE.match(re.sub(r"^\d{5,}\s+", "", before)) or (after_meta and pending)):
                # the row starts the cell (visual order); loose text since the last metadata line is a
                # wrapped description of the previous transaction
                pending = [before]
            elif before:
                pending.append(before)
            asset_lines = pending or discarded
            fields = _asset_fields(asset_lines)
            amount = m.group(4)
            if not re.search(r"\$\s*[\d,]+", amount or ""):
                # the amount cell (or its dollar figure, after "Spouse/DC over") can come a few lines later
                for j in range(i, min(i + 4, len(lines))):
                    nxt = _norm(lines[j])
                    if nxt.startswith("$") or nxt.lower().startswith(("over", "spouse/dc")):
                        amount = f"{amount} {nxt}".strip()
                        del lines[j]
                        break
                    dollars = re.search(r"\$\s*[\d,]+", nxt)
                    if dollars and (amount or "").strip().lower().endswith("over"):
                        amount = f"{amount} {dollars.group(0)}"
                        rest = _norm(nxt[:dollars.start()] + nxt[dollars.end():])
                        if rest:
                            lines[j] = rest
                        else:
                            del lines[j]
                        break
            lo, hi = parse_amount(amount)
            tx_type = re.sub(r"\s+", "", m.group(1).upper())
            row = {**fields, "_lines": list(asset_lines), "tx_type": "S_PARTIAL" if tx_type.startswith("S(") else tx_type,
                   "tx_date": _date(m.group(2)), "notification_date": _date(m.group(3)),
                   "amount_low": lo, "amount_high": hi, "filing_status": held_status}
            rows.append(row)
            diag["no_amount"] += int(np.isnan(lo))
            diag["bad_date"] += int(pd.isna(row["tx_date"]))
            cell_open = True
            pending, discarded, held_status, held_type, after_meta = [], [], None, None, False
            continue
        if AMOUNT_TAIL_RE.match(ln):
            if rows and np.isnan(rows[-1]["amount_high"]) and not np.isnan(rows[-1]["amount_low"]):
                rows[-1]["amount_high"] = parse_amount(ln.lstrip("- "))[0]
            continue
        tail = re.search(r"\s+-?\s*\$\s*[\d,]+\s*$", ln)  # amount's upper bound on the same row
        if tail:
            ln = ln[:tail.start()].strip()
            if rows and np.isnan(rows[-1]["amount_high"]) and not np.isnan(rows[-1]["amount_low"]):
                rows[-1]["amount_high"] = parse_amount(tail.group(0).strip().lstrip("- "))[0]
        # in visual order a multi-line asset cell continues below its transaction row
        if cell_open and not pending and rows and (CODE_ONLY_RE.match(ln) or CELL_TAIL_RE.match(ln)
                                                   or not _complete(rows[-1]["_lines"])):
            last = rows[-1]
            last["_lines"] = last["_lines"] + [ln]
            fields = _asset_fields(last["_lines"])
            last.update(fields)
            continue
        cell_open = False
        pending.append(ln)
    for r in rows:
        r.pop("_lines", None)
    diag["transactions"] = len(rows)
    diag["no_asset"] = sum(not r["asset_name"] for r in rows)
    return rows, diag


# --- timestamps ------------------------------------------------------------------------------------
def available_at(filing_date: pd.Series, posted_at: pd.Series | None = None) -> pd.Series:
    """max(open of the first session strictly after the filing date, posting time)."""
    cal = get_calendar()
    fd = pd.to_datetime(filing_date)
    days = pd.DatetimeIndex(fd.dropna().unique())
    # first session strictly after the filing date (the date itself may be a weekend or holiday)
    opens = {d: cal.session_open(cal.sessions(d + pd.Timedelta(days=1), d + pd.Timedelta(days=10))[0]) for d in days}
    out = pd.Series([opens.get(d, pd.NaT) for d in fd], index=fd.index, dtype="datetime64[ns, UTC]")
    if posted_at is not None:
        p = pd.to_datetime(posted_at, utc=True)
        later = p.notna() & (out.isna() | (p > out))
        out = out.where(~later, p)
    return out


# --- trades frame -----------------------------------------------------------------------------------
TRADE_COLUMNS = list(CONGRESS_TRADES.columns) + ["notification_date", "filing_status", "posted_at"]
FILING_COLUMNS = list(CONGRESS_FILINGS.columns) + ["posted_at"]


def build_frames(filings: pd.DataFrame, parsed: dict[str, tuple[str, list[dict]]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """filings (index rows + ``posted_at``) and {doc_id: (text_status, rows)} → (trades, filings)."""
    f = filings.copy()
    if "posted_at" not in f:
        f["posted_at"] = pd.NaT
    f["posted_at"] = pd.to_datetime(f["posted_at"], utc=True)
    f["available_at"] = available_at(f["filing_date"], f["posted_at"])
    f["chamber"] = "house"
    f["source"] = SOURCE
    f["text_status"] = [parsed.get(d, ("missing", []))[0] for d in f["doc_id"]]
    f["n_transactions"] = [len(parsed.get(d, ("missing", []))[1]) for d in f["doc_id"]]
    trades = []
    for r in f.itertuples(index=False):
        for k, tx in enumerate(parsed.get(r.doc_id, ("missing", []))[1]):
            trades.append({"member": r.member, "state_district": r.state_district, "chamber": "house",
                           "filing_date": r.filing_date, "doc_id": r.doc_id, "tx_index": k, **tx,
                           "available_at": r.available_at, "posted_at": r.posted_at, "source": SOURCE})
    t = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    for c in ("filing_date", "tx_date", "notification_date"):
        t[c] = pd.to_datetime(t[c])
    for c in ("available_at", "posted_at"):
        t[c] = pd.to_datetime(t[c], utc=True)
    for c in ("amount_low", "amount_high"):
        t[c] = t[c].astype(float)
    t["tx_index"] = t["tx_index"].astype("int64")
    f["year"] = f["year"].astype("int64")
    f["n_transactions"] = f["n_transactions"].astype("int64")
    return t, f[FILING_COLUMNS].reset_index(drop=True)


# --- security resolution ---------------------------------------------------------------------------
def ticker_variants(ticker: str) -> list[str]:
    """Share-class spellings differ between filers and vendors: BRK.B / BRK-B / BRK/B / BRKB."""
    out = [ticker]
    m = re.match(r"^([A-Z]+)[.\-/]([A-Z]{1,2})$", ticker)
    if m:
        out += [f"{m.group(1)}{sep}{m.group(2)}" for sep in (".", "-", "/", "")]
    return list(dict.fromkeys(out))


def resolve_securities(trades: pd.DataFrame, master: SecurityMaster) -> pd.DataFrame:
    """Add ``security_id`` and ``resolve_status`` using the master as of the trade date.

    The trade date only decides *which* company the filer meant — identity, not timing. When the
    ticker did not exist on the trade date, the filing date is tried (filers sometimes write the
    ticker current when they file, e.g. GOOGL for a January 2013 trade). Status: resolved |
    no_ticker | unknown | ambiguous.
    """
    t = trades.copy()
    as_of = t["tx_date"].where(t["tx_date"].notna() & (t["tx_date"] <= t["filing_date"]), t["filing_date"])
    cache: dict[tuple, tuple[str | None, str]] = {}
    sids, status = [], []
    for tk, d, fd in zip(t["ticker"], as_of, t["filing_date"]):
        if tk is None or (isinstance(tk, float) and np.isnan(tk)) or tk == "":
            sids.append(None)
            status.append("no_ticker")
            continue
        key = (tk, d, fd)
        if key not in cache:
            res: tuple[str | None, str] = (None, "unknown")
            for day in dict.fromkeys(x for x in (d, fd) if pd.notna(x)):
                for v in ticker_variants(tk):
                    try:
                        res = (master.resolve(v, day), "resolved")
                        break
                    except AmbiguousIdentifier:
                        res = (None, "ambiguous")
                        break
                    except UnknownIdentifier:
                        continue
                if res[1] != "unknown":
                    break
            cache[key] = res
        sids.append(cache[key][0])
        status.append(cache[key][1])
    t["security_id"] = pd.Series(sids, index=t.index, dtype=object)
    t["resolve_status"] = status
    return t


# --- data-quality report -----------------------------------------------------------------------------
def quality_by_year(filings: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """Aggregate data-quality table, one row per index year (plus 'all')."""
    t = trades.merge(filings[["doc_id", "year"]], on="doc_id", how="left")
    t = t.assign(lag=(t["filing_date"] - t["tx_date"]).dt.days)

    def row(f: pd.DataFrame, x: pd.DataFrame) -> dict:
        st = f["text_status"].value_counts()
        lag = x["lag"].dropna()
        lag_ok = lag[lag >= 0]
        listed = x[x["asset_type"].isin(LISTED_ASSET_TYPES) | (x["asset_type"] == "")]
        with_tk = x["ticker"].notna()
        res = x.get("resolve_status")
        return {
            "ptr_filings": int(len(f)),
            "electronic": int(st.get("parsed", 0) + st.get("no_transactions", 0)),
            "scanned": int(st.get("scanned", 0)),
            "missing": int(st.get("missing", 0)),
            "electronic_no_tx": int(st.get("no_transactions", 0)),
            "transactions": int(len(x)),
            "tx_per_parsed_filing": round(len(x) / max(int(st.get("parsed", 0)), 1), 1),
            "pct_with_ticker": round(100 * with_tk.mean(), 1) if len(x) else np.nan,
            "pct_listed_type": round(100 * len(listed) / len(x), 1) if len(x) else np.nan,
            "pct_resolved_of_ticker": (round(100 * (res[with_tk] == "resolved").mean(), 1)
                                       if res is not None and with_tk.any() else np.nan),
            "pct_unresolved_otc_of_ticker": (round(100 * (res[with_tk] != "resolved").mean() * x.loc[with_tk & (res != "resolved"),
                                         "ticker"].str.fullmatch(r"[A-Z]{4}[FY]").mean(), 1)
                                         if res is not None and with_tk.any() and (with_tk & (res != "resolved")).any() else 0.0),
            "pct_resolved_of_all": (round(100 * (res == "resolved").mean(), 1)
                                    if res is not None and len(x) else np.nan),
            "lag_median_d": float(lag_ok.median()) if len(lag_ok) else np.nan,
            "lag_p90_d": float(lag_ok.quantile(0.9)) if len(lag_ok) else np.nan,
            "pct_lag_gt45": round(100 * (lag_ok > 45).mean(), 1) if len(lag_ok) else np.nan,
            "neg_or_bad_date": int((lag < 0).sum() + x["tx_date"].isna().sum()),
            "purchases": int((x["tx_type"] == "P").sum()),
            "sales": int(x["tx_type"].isin(["S", "S_PARTIAL"]).sum()),
            "exchanges": int((x["tx_type"] == "E").sum()),
            "no_amount": int(x["amount_low"].isna().sum()),
            "no_asset_text": int((x["asset_name"].fillna("") == "").sum()),
            "amended_or_deleted": int(x["filing_status"].isin(["Amended", "Deleted"]).sum()),
        }

    out = {int(y): row(f, t[t["year"] == y]) for y, f in filings.groupby("year")}
    out["all"] = row(filings, t)
    return pd.DataFrame(out).T


# --- text extraction backends -----------------------------------------------------------------------
TEXT_SUFFIX = ".layout.txt"  # cache name; bump when the extraction changes so old caches are ignored

# PDFKit's plain ``string`` reading order sometimes detaches runs of transaction lines from their
# asset cells. Its per-line selections carry page coordinates, so each line is written as
# "page<TAB>y<TAB>x<TAB>text" and :func:`layout_text` rebuilds the table's visual row order.
_JXA = r"""
ObjC.import('PDFKit');
function run(argv) {
  for (var i = 0; i + 1 < argv.length; i += 2) {
    var out = [];
    var doc = $.PDFDocument.alloc.initWithURL($.NSURL.fileURLWithPath(argv[i]));
    if (!doc.isNil()) {
      for (var p = 0; p < doc.pageCount; p++) {
        var page = doc.pageAtIndex(p);
        var sel = page.selectionForRect(page.boundsForBox(0));
        if (sel.isNil()) continue;
        var lines = sel.selectionsByLine;
        for (var j = 0; j < lines.count; j++) {
          var l = lines.objectAtIndex(j);
          var b = l.boundsForPage(page);
          var t = l.string.isNil() ? "" : ObjC.unwrap(l.string);
          out.push(p + "\t" + b.origin.y.toFixed(1) + "\t" + b.origin.x.toFixed(1) + "\t" + t.replace(/[\t\r\n]+/g, " "));
        }
      }
    }
    $(out.join("\n")).writeToFileAtomicallyEncodingError(argv[i + 1], true, $.NSUTF8StringEncoding, null);
  }
  return "";
}
"""


def layout_text(tsv: str, y_tol: float = 2.0) -> str:
    """'page, y, x, text' lines → text in visual order: top to bottom, fragments on one row joined
    left to right. (PDF y grows upwards.)"""
    recs = []
    for ln in (tsv or "").splitlines():
        parts = ln.split("\t", 3)
        if len(parts) == 4 and parts[3].strip():
            try:
                recs.append((int(parts[0]), float(parts[1]), float(parts[2]), parts[3].strip()))
            except ValueError:
                continue
    recs.sort(key=lambda r: (r[0], -r[1], r[2]))
    rows: list[list[tuple]] = []
    for r in recs:
        if rows and rows[-1][0][0] == r[0] and abs(rows[-1][0][1] - r[1]) <= y_tol:
            rows[-1].append(r)
        else:
            rows.append([r])
    return "\n".join(" ".join(t for *_, t in sorted(row, key=lambda r: r[2])) for row in rows)


def extract_texts(pairs: list[tuple[Path, Path]]) -> None:
    """Write the text layer of each PDF, in visual row order, to its paired text path.

    macOS PDFKit (positions → :func:`layout_text`) is preferred: the parser was validated on it.
    Elsewhere ``pypdf`` is used if installed (content-stream order; re-check data quality).
    """
    if not pairs:
        return
    if sys.platform == "darwin" and shutil.which("osascript"):
        for k in range(0, len(pairs), 100):
            chunk = pairs[k:k + 100]
            tmp = [txt.with_suffix(".tsv") for _, txt in chunk]
            args = [str(a) for (pdf, _), t in zip(chunk, tmp) for a in (pdf.resolve(), t.resolve())]
            subprocess.run(["osascript", "-l", "JavaScript", "-e", _JXA, *args], check=True,
                           capture_output=True, timeout=1800)
            for (_, txt), t in zip(chunk, tmp):
                txt.write_text(layout_text(t.read_text() if t.exists() else ""))
                t.unlink(missing_ok=True)
        return
    try:
        import pypdf  # type: ignore
    except ImportError as e:
        raise ProviderNotConfigured("PDF text extraction needs macOS PDFKit or `pypdf` (pip install pypdf)") from e
    for pdf, txt in pairs:
        try:
            text = "\n".join(pg.extract_text() or "" for pg in pypdf.PdfReader(str(pdf)).pages)
        except Exception:  # unreadable PDF → treated as having no text layer
            text = ""
        txt.write_text(text)


# --- provider ------------------------------------------------------------------------------------------
class HouseProvider(DataProvider):
    info = ProviderInfo(
        SOURCE, DataLabel.REAL, frozenset(),
        notes="House Clerk periodic transaction reports (2013+); electronic filings parsed, scans counted.",
    )

    def __init__(self, raw_dir: Path | None = None, throttle: float = 0.5, client: httpx.Client | None = None):
        if throttle < 0.5:
            raise ValueError("throttle must be at least 0.5 s (be polite to the Clerk's server)")
        self.raw_dir = Path(raw_dir or (get_settings().data_dir / "raw" / "house"))
        self.throttle = throttle
        self._client = client
        self._last = 0.0
        self.failed: list[str] = []  # documents whose download failed in this run (reported as missing)

    def _get(self, url: str) -> httpx.Response:
        client = self._client or httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60.0,
                                              follow_redirects=True)
        self._client = client
        for attempt in range(6):
            wait = self.throttle - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                r = client.get(url)
            except httpx.HTTPError:  # pragma: no cover - network
                self._last = time.monotonic()
                time.sleep(2 ** (attempt + 1))
                continue
            self._last = time.monotonic()
            if r.status_code == 429 or r.status_code >= 500:  # pragma: no cover - network
                time.sleep(2 ** (attempt + 1))
                continue
            return r
        raise RuntimeError(f"GET {url}: repeated failures")  # pragma: no cover

    def index(self, year: int, refresh: bool = False) -> pd.DataFrame:
        path = self.raw_dir / "index" / f"{year}FD.zip"
        if refresh or not path.exists():
            r = self._get(INDEX_URL.format(year=year))
            r.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".xml"))
            return parse_index(z.read(name))

    def pdf(self, year: int, doc_id: str) -> tuple[Path | None, pd.Timestamp]:
        """Cached PDF path (None if the Clerk has none) and its posting time (Last-Modified)."""
        d = self.raw_dir / "ptr" / str(year)
        path, meta_path = d / f"{doc_id}.pdf", d / f"{doc_id}.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
        else:
            try:
                r = self._get(PTR_URL.format(year=year, doc_id=doc_id))
            except RuntimeError:  # pragma: no cover - network; not cached, so the next run retries
                self.failed.append(doc_id)
                return None, pd.NaT
            d.mkdir(parents=True, exist_ok=True)
            ok = r.status_code == 200 and r.content[:5] == b"%PDF-"
            if ok:
                path.write_bytes(r.content)
            meta = {"status": r.status_code, "pdf": ok, "last_modified": r.headers.get("last-modified")}
            meta_path.write_text(json.dumps(meta))
        posted = pd.to_datetime(meta.get("last_modified"), utc=True, errors="coerce") if meta.get("last_modified") else pd.NaT
        return (path if meta.get("pdf") and path.exists() else None), posted

    def get_congress_trades(self, years, progress=None) -> tuple[Dataset, Dataset, dict]:
        """Download (cached), extract and parse every PTR filed in ``years``.

        Returns (congress_trades, congress_filings, per-document diagnostics).
        """
        filings = pd.concat([ptr_filings(self.index(y)) for y in years], ignore_index=True)
        paths: dict[str, Path | None] = {}
        posted = []
        for n, r in enumerate(filings.itertuples(index=False)):
            p, ts = self.pdf(int(r.year), r.doc_id)
            paths[r.doc_id] = p
            posted.append(ts)
            if progress and (n + 1) % 100 == 0:
                progress(f"{n + 1}/{len(filings)} PDFs")
        filings["posted_at"] = pd.Series(posted, index=filings.index, dtype="datetime64[ns, UTC]")
        todo = [(p, p.with_suffix(TEXT_SUFFIX)) for p in paths.values() if p is not None and not p.with_suffix(TEXT_SUFFIX).exists()]
        extract_texts(todo)
        parsed: dict[str, tuple[str, list[dict]]] = {}
        diags: dict[str, dict] = {}
        for doc_id, p in paths.items():
            if p is None:
                continue
            text = p.with_suffix(TEXT_SUFFIX).read_text()
            if classify_text(text) == "scanned":
                parsed[doc_id] = ("scanned", [])
                continue
            rows, diag = parse_ptr_text(text)
            parsed[doc_id] = ("parsed" if rows else "no_transactions", rows)
            diags[doc_id] = diag
        trades, fil = build_frames(filings, parsed)
        prov = Provenance(DataLabel.REAL, SOURCE, self.info.flags)
        return Dataset("congress_trades", trades, prov), Dataset("congress_filings", fil, prov), diags


def frame_to_markdown(df: pd.DataFrame) -> str:
    """Small aggregate table → GitHub markdown (no tabulate dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| year | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, r in df.iterrows():
        cells = ["" if (isinstance(v, float) and np.isnan(v)) else (f"{v:g}" if isinstance(v, float) else str(v))
                 for v in r.tolist()]
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


__all__ = ["HouseProvider", "parse_index", "ptr_filings", "parse_ptr_text", "parse_amount", "classify_text",
           "available_at", "build_frames", "resolve_securities", "quality_by_year", "ticker_variants",
           "frame_to_markdown"]
