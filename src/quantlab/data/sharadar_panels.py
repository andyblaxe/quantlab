"""Point-in-time panels from Sharadar SF2 (insider transactions, Form 4) and SF1 (fundamentals).

Both read the bulk files in the git-ignored ``data/raw/sharadar`` cache (personal-use licence: the
files stay local; only derived session x security panels enter research).

Timing (no look-ahead): a Form 4 is dated by its SEC filing date and an SF1 ``ART`` row by its
``datekey`` (the 10-K/10-Q filing date). Filing times within the day are unknown, so a filing
counts from the first session *after* its filing date (conservative by up to a day); the strategy
then trades at the next open after that session's close.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

INSIDER_WINDOWS = (21, 42, 63, 126)  # sessions; insider_buyers(n) is precomputed for these
FUNDAMENTAL_FIELDS = {"gp": "f_gp", "assets": "f_assets", "netinccmnusd": "f_netinc_usd"}
MAX_FUNDAMENTAL_AGE = 300  # sessions a filing stays current (a missed annual filing goes stale)


def latest_bulk(cache_dir: Path, table: str) -> Path | None:
    files = sorted(Path(cache_dir).glob(f"{table}_full_*.zip"))
    return files[-1] if files else None


def file_tag(path: Path) -> str:
    """Cheap content identity for provenance: name, size and a hash of the first and last MB."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))
        f.seek(max(0, path.stat().st_size - (1 << 20)))
        h.update(f.read())
    return f"{path.name}:{path.stat().st_size}:{h.hexdigest()[:16]}"


def read_bulk_columns(path: Path, columns: list[str]) -> pd.DataFrame:
    import pyarrow as pa
    import pyarrow.csv as pc

    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        types = {c: pa.string() for c in columns if c in ("ticker", "date", "transactioncode", "securityadcode",
                                                           "formtype", "isofficer", "isdirector", "ownername",
                                                           "dimension")}
        return pc.read_csv(f, convert_options=pc.ConvertOptions(include_columns=columns,
                                                                column_types=types)).to_pandas()


def first_session_after(dates: pd.Series, index: pd.DatetimeIndex) -> np.ndarray:
    """Position in ``index`` of the first session strictly after each date (len(index) if none)."""
    d = pd.to_datetime(dates).dt.normalize().to_numpy()
    return index.normalize().searchsorted(d, side="right")


# ------------------------------------------------------------------------------------------------
# SF2: insider open-market purchases
# ------------------------------------------------------------------------------------------------

def insider_purchases(sf2: pd.DataFrame, ticker_to_id: dict[str, str], min_value: float = 10_000.0) -> pd.DataFrame:
    """Open-market purchases (code P) of common stock (non-derivative) by officers or directors,
    original Form 4 filings only (amendments would double count), one row per (security, insider,
    filing date) whose purchases on that filing total at least ``min_value`` US$. Ten-percent
    owners who are neither officer nor director are excluded (funds, not insiders)."""
    t = sf2[(sf2["transactioncode"] == "P") & (sf2["securityadcode"] == "NA") & (sf2["formtype"] == "4")
            & ((sf2["isofficer"] == "Y") | (sf2["isdirector"] == "Y"))]
    t = t.assign(symbol=t["ticker"].map(ticker_to_id), filed=pd.to_datetime(t["date"]))
    t = t[t["symbol"].notna()]
    g = (t.groupby(["symbol", "ownername", "filed"], as_index=False)["transactionvalue"].sum())
    return g[g["transactionvalue"] >= min_value].rename(columns={"ownername": "owner", "transactionvalue": "value"})


def distinct_buyer_panel(events: pd.DataFrame, index: pd.DatetimeIndex, columns: pd.Index, n: int) -> pd.DataFrame:
    """Number of *distinct* insiders with a purchase that became known within the last ``n``
    sessions (the session it became known included). Exact: each insider covers the sessions
    [known, known + n) of each filing; overlapping spans of the same insider are merged."""
    arr = np.zeros((len(index) + 1, len(columns)), dtype="float32")
    ev = events[events["symbol"].isin(columns)]
    if len(ev):
        pos = first_session_after(ev["filed"], index)
        ev = ev.assign(pos=pos)
        ev = ev[ev["pos"] < len(index)]
        col = columns.get_indexer(ev["symbol"])
        ev = ev.assign(col=col).sort_values(["col", "owner", "pos"])
        starts, ends, cols = [], [], []
        for (c, _), grp in ev.groupby(["col", "owner"], sort=False):
            p = grp["pos"].to_numpy()
            s, e = p[0], p[0] + n
            for q in p[1:]:
                if q <= e:
                    e = q + n
                else:
                    starts.append(s), ends.append(e), cols.append(c)
                    s, e = q, q + n
            starts.append(s), ends.append(e), cols.append(c)
        starts, ends, cols = np.array(starts), np.minimum(np.array(ends), len(index)), np.array(cols)
        np.add.at(arr, (starts, cols), 1.0)
        np.add.at(arr, (ends, cols), -1.0)
        arr = np.cumsum(arr, axis=0)
    return pd.DataFrame(arr[: len(index)], index=index, columns=columns)


# ------------------------------------------------------------------------------------------------
# SF1: as-reported trailing-twelve-month fundamentals
# ------------------------------------------------------------------------------------------------

ACCOUNTING_SOURCE_COLUMNS = ["calendardate", "equity", "netinccmn", "ncfo", "debt", "currentratio", "grossmargin",
                             "assetturnover"]
ACCOUNTING_FIELDS = {"equity": "f_equity", "fscore8": "f_fscore8", "asset_growth": "f_asset_growth",
                     "accruals": "f_accruals"}


def accounting_signals(sf1: pd.DataFrame) -> pd.DataFrame:
    """Year-over-year accounting signals for each as-reported TTM (``ART``) filing, using only that
    filing and the same company's filing for the period one year earlier (same standardized
    ``calendardate`` minus one year), both known by the later filing date.

    * ``fscore8``: Piotroski (2000) F-score without its equity-issuance signal (added from market
      data by the ``piotroski`` feature, because SF1 share counts are not split-adjusted): ROA > 0,
      CFO > 0, ROA up, CFO > net income, leverage (debt/assets) down, current ratio up, gross
      margin up, asset turnover up. NaN without a prior-year filing.
    * ``asset_growth``: assets / prior-year assets - 1 (Cooper, Gulen & Schill 2008).
    * ``accruals``: (net income - operating cash flow) / average assets (Sloan 1996, cash-flow form).
    """
    a = sf1[sf1["dimension"] == "ART"].copy()
    a["calendardate"] = pd.to_datetime(a["calendardate"])
    a["date"] = pd.to_datetime(a["date"])
    a = a.sort_values("date").drop_duplicates(["ticker", "calendardate"], keep="first")  # original filing
    prev = a[["ticker", "calendardate", "date", "assets", "netinccmn", "debt", "currentratio", "grossmargin",
              "assetturnover"]].copy()
    prev["calendardate"] = prev["calendardate"] + pd.DateOffset(years=1)
    m = a.merge(prev, on=["ticker", "calendardate"], how="left", suffixes=("", "_p"))
    late = m["date_p"] > m["date"]  # prior-year filing not yet known (should not happen): treat as missing
    m.loc[late, [c for c in m.columns if c.endswith("_p")]] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        assets = m["assets"].where(m["assets"] > 0)
        assets_p = m["assets_p"].where(m["assets_p"] > 0)
        roa, roa_p = m["netinccmn"] / assets, m["netinccmn_p"] / assets_p
        lev, lev_p = m["debt"] / assets, m["debt_p"] / assets_p
        has_p = assets_p.notna()
        sig = pd.concat([roa > 0, m["ncfo"] > 0, roa > roa_p, m["ncfo"] > m["netinccmn"], lev < lev_p,
                         m["currentratio"] > m["currentratio_p"], m["grossmargin"] > m["grossmargin_p"],
                         m["assetturnover"] > m["assetturnover_p"]], axis=1)
        m["fscore8"] = sig.sum(axis=1).astype("float32").where(has_p)
        m["asset_growth"] = (assets / assets_p - 1.0)
        m["accruals"] = (m["netinccmn"] - m["ncfo"]) / ((assets + assets_p) / 2)
    return m



def fundamental_panels(sf1: pd.DataFrame, ticker_to_id: dict[str, str], index: pd.DatetimeIndex,
                       columns: pd.Index, fields: dict[str, str] = FUNDAMENTAL_FIELDS,
                       max_age: int = MAX_FUNDAMENTAL_AGE) -> dict[str, pd.DataFrame]:
    """Each field from the latest as-reported TTM (``ART``) filing known at each session: a filing
    is known from the first session after its filing date (``date`` = datekey) and stays current
    for at most ``max_age`` sessions."""
    a = sf1[sf1["dimension"] == "ART"]
    a = a.assign(symbol=a["ticker"].map(ticker_to_id))
    a = a[a["symbol"].isin(columns)]
    pos = first_session_after(a["date"], index)
    a = a.assign(pos=pos)
    a = a[a["pos"] < len(index)].sort_values(["pos", "date"])
    out = {}
    for src, key in fields.items():
        last = a.drop_duplicates(["pos", "symbol"], keep="last")
        arr = np.full((len(index), len(columns)), np.nan, dtype="float32")
        arr[last["pos"].to_numpy(), columns.get_indexer(last["symbol"])] = last[src].to_numpy(dtype="float32")
        out[key] = pd.DataFrame(arr, index=index, columns=columns).ffill(limit=max_age)
    return out


# ------------------------------------------------------------------------------------------------
# SF3A: institutional holders (13F), quarterly, from 2013-06-30
INST_FILING_LAG_DAYS = 45   # 13F reports are due 45 days after the quarter end
MAX_INST_AGE = 130          # sessions a quarter's count stays current (two quarters)


def institutional_holders_panel(sf3a: pd.DataFrame, ticker_to_id: dict[str, str], index: pd.DatetimeIndex,
                                columns: pd.Index) -> pd.DataFrame:
    """Number of 13F institutions holding each stock's shares (``shrholders``), counted from the first
    session after quarter end + 45 days (the filing deadline), carried for at most MAX_INST_AGE sessions.
    Late filings and amendments in the vendor's aggregate may still add a little hindsight."""
    df = sf3a[["ticker", "date", "shrholders"]].dropna()
    df = df.assign(security=df["ticker"].map(ticker_to_id)).dropna(subset=["security"])
    df = df[df["security"].isin(columns)]
    known = pd.to_datetime(df["date"]) + pd.Timedelta(days=INST_FILING_LAG_DAYS)
    pos = first_session_after(known, index)
    df = df.assign(pos=pos)[pos < len(index)]
    df = df.sort_values(["security", "pos", "date"]).drop_duplicates(["security", "pos"], keep="last")
    out = pd.DataFrame(np.nan, index=index, columns=columns, dtype="float32")
    piv = df.pivot_table(index="pos", columns="security", values="shrholders", aggfunc="last")
    out.loc[index[piv.index], piv.columns] = piv.to_numpy(dtype="float32")
    return out.ffill(limit=MAX_INST_AGE)
