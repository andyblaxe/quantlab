"""Wiring: build a registry + data + pipeline for the real research store or the SIMULATED demo.

The demo lives under ``<data_dir>/demo`` with its own registry, so simulated results can never be
mixed into the real research record.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.config import Settings, get_settings
from quantlab.data.providers.synthetic import SyntheticConfig, SyntheticMarket
from quantlab.data.store import DataStore
from quantlab.provenance import Dataset
from quantlab.research.artifacts import ArtifactStore
from quantlab.research.data import ResearchData, universe_flags_from_kinds
from quantlab.research.pipeline import ResearchPipeline
from quantlab.research.program import MARKET_SYMBOL_V1, UNIVERSE_KINDS_V1, UNIVERSES_V1
from quantlab.research.registry import Registry
from quantlab.research.splits import SplitPlan, active_split_plan, register_split_plan

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


def load_split_plan(path: Path | None = None) -> SplitPlan:
    with open(path or CONFIG_DIR / "splits.toml", "rb") as f:
        d = tomllib.load(f)["split"]
    return SplitPlan(train_end=d["train_end"], validation_end=d["validation_end"],
                     embargo_sessions=int(d.get("embargo_sessions", 21)))


@dataclass
class Workspace:
    root: Path
    registry: Registry
    artifacts: ArtifactStore
    simulated: bool

    @property
    def reports_dir(self) -> Path:
        d = self.root / "reports"
        d.mkdir(parents=True, exist_ok=True)
        return d


def open_workspace(demo: bool = False, settings: Settings | None = None) -> Workspace:
    s = settings or get_settings()
    root = Path(s.data_dir) / ("demo" if demo else "")
    root.mkdir(parents=True, exist_ok=True)
    return Workspace(root, Registry(root / "registry.sqlite"), ArtifactStore(root / "artifacts"), demo)


def ensure_split_plan(ws: Workspace, plan: SplitPlan, reason: str) -> SplitPlan:
    cur = active_split_plan(ws.registry)
    if cur is None:
        register_split_plan(ws.registry, plan, reason)
        return plan
    return cur


def demo_market(seed: int = 42) -> SyntheticMarket:
    return SyntheticMarket(SyntheticConfig(n_symbols=21, start="2000-01-01", end="2025-12-31", seed=seed,
                                           idio_ar1=-0.35))


def demo_data(market: SyntheticMarket) -> ResearchData:
    """SIMULATED stand-in for the v1 universes (a data swap only; research code is unchanged)."""
    S = market.symbols
    unis = {"spy": ["SYNMKT"], "us_index_etfs": ["SYNMKT"] + S[:3], "sector_spdrs": S[3:12],
            "multi_asset_etfs": ["SYNMKT"] + S[12:19], "synthetic_all": S}
    return ResearchData.from_datasets(market.bars(), market.corporate_actions(), unis, "SYNMKT", {"VIX": market.vix()})


DEMO_PLAN = SplitPlan("2012-12-31", "2018-12-31", embargo_sessions=21)


def real_data(settings: Settings | None = None) -> ResearchData:
    """Assemble ResearchData from the local store (latest versions). Raises if nothing is stored."""
    s = settings or get_settings()
    st = DataStore(s.store_dir)
    bars = st.load("bars_daily", name="bars_daily")  # the ETF program's data, never another named set
    try:
        actions = st.load("corporate_actions", name="corporate_actions")
    except KeyError:
        actions = None
    macro = {}
    for key in ("VIX", "VIX3M"):
        try:
            macro[key] = st.load("macro_series", name=key)
        except KeyError:
            pass
    data = ResearchData.from_datasets(bars, actions, UNIVERSES_V1, MARKET_SYMBOL_V1, macro,
                                      universe_flags=universe_flags_from_kinds(UNIVERSES_V1, UNIVERSE_KINDS_V1))
    data.quality_issues = forced_validation_errors(st, [("bars_daily", bars), ("corporate_actions", actions),
                                                        *[("macro_series", m) for m in macro.values()]])
    return data


SP500_PIT = "sp500_pit"
US_PIT = "us_pit"  # dataset name; universes us_large_pit / us_small_pit / us_all_pit


def earnings_reaction_panel(events: pd.DataFrame, index: pd.DatetimeIndex, columns: pd.Index) -> pd.DataFrame:
    """1.0 on each release's reaction session: the first session whose close is after the SEC
    acceptance time (same day for releases before/during the session, next day after the close)."""
    from quantlab.calendar import get_calendar

    import numpy as np

    arr = np.zeros((len(index), len(columns)))
    ev = events[events["symbol"].isin(columns)]
    if len(ev):
        closes = get_calendar().session_closes(index)
        pos = closes.searchsorted(pd.DatetimeIndex(ev["announce_time"]).tz_convert("UTC"), side="right")
        ok = pos < len(index)
        arr[pos[ok], columns.get_indexer(ev["symbol"][ok])] = 1.0
    return pd.DataFrame(arr, index=index, columns=columns)


def congress_purchase_panel(trades: pd.DataFrame, index: pd.DatetimeIndex, columns: pd.Index,
                            min_amount: float = 0.0) -> pd.DataFrame:
    """Number of House purchase disclosures per security on the session they became public: the
    first session whose close is after ``available_at`` (filing/posting time; never the trade date).

    Purchases only (``tx_type == "P"``), resolved securities, Deleted filings excluded. Re-filed
    duplicates — same (member, security, trade date, amount range, owner) — count once, at the
    earliest ``available_at``. ``min_amount`` keeps disclosures whose range starts at or above it.
    """
    from quantlab.calendar import get_calendar

    import numpy as np

    t = trades[(trades["tx_type"] == "P") & trades["security_id"].notna()]
    if "filing_status" in t:
        t = t[t["filing_status"] != "Deleted"]
    t = t[t["amount_low"].fillna(0) >= min_amount]
    t = (t.sort_values("available_at")
          .drop_duplicates(["member", "security_id", "tx_date", "amount_low", "amount_high", "owner"]))
    t = t[t["security_id"].isin(columns)]
    arr = np.zeros((len(index), len(columns)), dtype="float32")
    if len(t):
        closes = get_calendar().session_closes(index)
        pos = closes.searchsorted(pd.DatetimeIndex(t["available_at"]).tz_convert("UTC"), side="right")
        ok = pos < len(index)
        np.add.at(arr, (pos[ok], columns.get_indexer(t["security_id"][ok])), 1.0)
    return pd.DataFrame(arr, index=index, columns=columns)


def sp500_pit_data(settings: Settings | None = None) -> ResearchData:
    """Survivorship-free S&P 500 research data (Sharadar, accepted 5/5 on 2026-12-08).

    Universe ``sp500_pit`` = every security that was a member at any time in the stored window; the
    point-in-time mask allows entries only while it was a member (and from the day after that was
    known). Bars include delisted securities to their last session. Market proxy: SPY.
    """
    from quantlab.data.universe import MembershipUniverse

    s = settings or get_settings()
    st = DataStore(s.store_dir)
    bars = st.load("bars_daily", name=SP500_PIT)
    actions = st.load("corporate_actions", name=SP500_PIT)
    membership = st.load("index_membership", name=SP500_PIT)
    ids = st.load("security_identifiers", name=SP500_PIT).frame
    market = ids.loc[(ids["id_type"] == "vendor_id") & (ids["value"] == "SPY"), "security_id"].iloc[0]
    members = sorted(set(membership.frame["symbol"]) & set(bars.frame["symbol"]))
    universes = {SP500_PIT: members}
    data = ResearchData.from_datasets(bars, actions, universes, market,
                                      universe_flags=universe_flags_from_kinds(universes, {SP500_PIT: "stock_pit"}))
    idx, cols = data.panel["close"].index, data.panel["close"].columns
    data.universe_masks[SP500_PIT] = MembershipUniverse(SP500_PIT, membership.frame).mask(idx, cols)
    data.dataset_hashes["index_membership"] = membership.content_hash
    try:
        events = st.load("earnings_events", name=SP500_PIT)
    except KeyError:
        events = None
    if events is not None:
        data.panel["earnings_reaction"] = earnings_reaction_panel(events.frame, idx, cols)
        data.dataset_hashes["earnings_events"] = events.content_hash
    data.quality_issues = forced_validation_errors(st, [("bars_daily", bars), ("corporate_actions", actions)])
    return data


US_UNIVERSES = {"us_large_pit": ("US_LARGE_PIT",), "us_small_pit": ("US_SMALL_PIT",),
                "us_all_pit": ("US_LARGE_PIT", "US_SMALL_PIT")}


US_MICRO = "us_micro_pit"  # dataset and universe name (US_MICRO_PIT membership)
US_MICRO_UNIVERSES = {"us_micro_pit": ("US_MICRO_PIT",)}


def us_micro_data(settings: Settings | None = None, start: str | None = None, end: str | None = None,
                  float32: bool = True) -> ResearchData:
    """Microcaps below the us_pit universes (see ``data fetch-us-micro``); same assembly as us_pit_data."""
    return us_pit_data(settings, start, end, float32, dataset=US_MICRO, universes=US_MICRO_UNIVERSES)


def us_pit_data(settings: Settings | None = None, start: str | None = None, end: str | None = None,
                float32: bool = True, dataset: str = US_PIT, universes: dict | None = None) -> ResearchData:
    """All-US point-in-time stock universes by size (Sharadar; monthly market-cap ranks, delisted
    securities included). Universes: ``us_large_pit`` (ranks 1-1000), ``us_small_pit`` (1001-3000),
    ``us_all_pit`` (both). Market proxy SPY; IWM is loaded as a small-cap benchmark.

    ~8,000 securities: only the ``start``..``end`` window of bars is loaded (the panel is forward-
    adjusted from each series' first close, so a window adds no look-ahead) and stored as float32.
    ``panel["market_cap"]`` holds each member's last month-end cap from the session it was known.
    """
    from quantlab.data.universe import MembershipUniverse

    s = settings or get_settings()
    st = DataStore(s.store_dir)
    bars = st.load("bars_daily", name=dataset)
    actions = st.load("corporate_actions", name=dataset)
    membership = st.load("index_membership", name=dataset)
    caps = st.load("market_caps", name=dataset)
    ids = st.load("security_identifiers", name=dataset).frame
    stored = {"bars_daily": bars.content_hash, "corporate_actions": actions.content_hash,
              "index_membership": membership.content_hash, "market_caps": caps.content_hash}
    b = bars.frame
    if start is not None:
        b = b[b["session"] >= pd.Timestamp(start)]
    if end is not None:
        b = b[b["session"] <= pd.Timestamp(end)]
    bars_w = Dataset("bars_daily", b.reset_index(drop=True), bars.provenance)
    vid = ids[ids["id_type"] == "vendor_id"]
    market = vid.loc[vid["value"] == "SPY", "security_id"].iloc[0]
    m = membership.frame
    members = {u: sorted(set(m.loc[m["index_id"].isin(k), "symbol"]) & set(b["symbol"]))
               for u, k in (universes or US_UNIVERSES).items()}
    data = ResearchData.from_datasets(bars_w, actions, members, market,
                                      universe_flags=universe_flags_from_kinds(members, dict.fromkeys(members, "stock_pit")))
    if float32:
        for k, v in data.panel.items():
            if k != "available_at" and v.dtypes.iloc[0] == "float64":
                data.panel[k] = v.astype("float32")
    idx, cols = data.panel["close"].index, data.panel["close"].columns
    for u, k in (universes or US_UNIVERSES).items():
        data.universe_masks[u] = MembershipUniverse(u, m[m["index_id"].isin(k)]).mask(idx, cols)
    c = caps.frame
    known = c["available_at"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    c = c.assign(eff=idx[np.minimum(idx.searchsorted(known, side="right"), len(idx) - 1)])
    c = c[known < idx[-1]]
    mc = c.pivot_table(index="eff", columns="symbol", values="market_cap").reindex(index=idx, columns=cols)
    data.panel["market_cap"] = mc.ffill(limit=30).astype("float32" if float32 else "float64")
    data.dataset_hashes.update(stored)  # the stored datasets (a window of them was loaded)
    data.dataset_hashes["window"] = f"{start or 'all'}..{end or 'all'}"
    data.benchmarks = {"IWM": vid.loc[vid["value"] == "IWM", "security_id"].iloc[0]}
    try:
        congress = st.load("congress_trades")
    except KeyError:
        congress = None
    if congress is not None:  # House disclosures (2014-): purchase counts on the session made public
        data.panel["congress_buy"] = congress_purchase_panel(congress.frame, idx, cols)
        data.panel["congress_buy_large"] = congress_purchase_panel(congress.frame, idx, cols, min_amount=15_001.0)
        data.dataset_hashes["congress_trades"] = congress.content_hash
    try:
        events = st.load("earnings_events", name=dataset)
    except KeyError:
        events = None
    if events is not None:  # EDGAR 8-K Item 2.02 release times (all US stocks)
        data.panel["earnings_reaction"] = earnings_reaction_panel(events.frame, idx, cols)
        data.dataset_hashes["earnings_events"] = events.content_hash
    add_sharadar_fundamental_panels(data, s, dict(zip(vid["value"], vid["security_id"])))
    data.quality_issues = forced_validation_errors(st, [("bars_daily", bars), ("corporate_actions", actions)])
    return data


def add_sharadar_fundamental_panels(data: ResearchData, s: Settings, ticker_to_id: dict[str, str]) -> None:
    """Insider purchases (SF2, 2008-) and TTM fundamentals (SF1) from the local bulk files, when
    present: ``insider_buyers_{n}`` for n in INSIDER_WINDOWS and ``f_gp``/``f_assets``/``f_netinc_usd``."""
    from quantlab.data import sharadar_panels as sp

    cache = Path(s.data_dir) / "raw" / "sharadar"
    idx, cols = data.panel["close"].index, data.panel["close"].columns
    sf2 = sp.latest_bulk(cache, "SF2")
    if sf2 is not None:
        raw = sp.read_bulk_columns(sf2, ["ticker", "date", "formtype", "ownername", "isdirector", "isofficer",
                                         "transactioncode", "securityadcode", "transactionvalue"])
        ev = sp.insider_purchases(raw, ticker_to_id)
        del raw
        for n in sp.INSIDER_WINDOWS:
            data.panel[f"insider_buyers_{n}"] = sp.distinct_buyer_panel(ev, idx, cols, n)
        data.dataset_hashes["sharadar_sf2"] = sp.file_tag(sf2)
    sf1 = sp.latest_bulk(cache, "SF1")
    if sf1 is not None:
        raw = sp.read_bulk_columns(sf1, ["ticker", "dimension", "date", *sp.FUNDAMENTAL_FIELDS,
                                         *[c for c in sp.ACCOUNTING_SOURCE_COLUMNS if c not in sp.FUNDAMENTAL_FIELDS]])
        data.panel.update(sp.fundamental_panels(raw, ticker_to_id, idx, cols))
        acc = sp.accounting_signals(raw)
        del raw
        data.panel.update(sp.fundamental_panels(acc.assign(dimension="ART"), ticker_to_id, idx, cols,
                                                fields=sp.ACCOUNTING_FIELDS))
        data.dataset_hashes["sharadar_sf1"] = sp.file_tag(sf1)
    sf3a = sp.latest_bulk(cache, "SF3A")
    if sf3a is not None:  # 13F institutional holders, 2013-06-30 onwards
        raw = sp.read_bulk_columns(sf3a, ["ticker", "date", "shrholders"])
        data.panel["f_inst_holders"] = sp.institutional_holders_panel(raw, ticker_to_id, idx, cols)
        data.dataset_hashes["sharadar_sf3a"] = sp.file_tag(sf3a)


# development evaluations load the US universe only through the end of validation (2018), so the
# untouched test years are physically absent; the test stage must call us_pit_data(end=None)
DEV_END_US = "2018-12-31"
def _intraday_loader():
    from quantlab.research.intraday import intraday_etf_data
    return intraday_etf_data(end=DEV_END_US)


DATA_LOADERS = {SP500_PIT: sp500_pit_data, "intraday_etfs": _intraday_loader,
                **dict.fromkeys(US_UNIVERSES, lambda: us_pit_data(end=DEV_END_US)),
                US_MICRO: lambda: us_micro_data(end=DEV_END_US)}  # universe name -> loader; anything else: real_data()


def forced_validation_errors(st: DataStore, datasets: list) -> list[dict]:
    """ERROR-level validation issues of datasets that were saved with force=True."""
    out = []
    for table, ds in datasets:
        if ds is None:
            continue
        man = st.manifest(table, ds.content_hash)
        if man.get("forced"):
            out += [{"table": table, "check": i["check"], "count": i.get("count")}
                    for i in man["validation"]["issues"] if i["severity"] == "ERROR"]
    return out


def make_pipeline(ws: Workspace, data: ResearchData, plan: SplitPlan, **kw) -> ResearchPipeline:
    return ResearchPipeline(ws.registry, data, plan, ws.artifacts, **kw)
