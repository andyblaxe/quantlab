"""Wiring: build a registry + data + pipeline for the real research store or the SIMULATED demo.

The demo lives under ``<data_dir>/demo`` with its own registry, so simulated results can never be
mixed into the real research record.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from quantlab.config import Settings, get_settings
from quantlab.data.providers.synthetic import SyntheticConfig, SyntheticMarket
from quantlab.data.store import DataStore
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


SP500_PIT = "sp500_pit"  # dataset name in the store and universe name in hypotheses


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


DATA_LOADERS = {SP500_PIT: sp500_pit_data}  # universe name -> loader; anything else: real_data()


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
