"""QuantLab command line. Every research action goes through here (and is journaled)."""

from __future__ import annotations

import json
from typing import Optional

import typer

from quantlab.config import get_settings

app = typer.Typer(help="QuantLab: local quantitative research laboratory (research only; no live trading).",
                  no_args_is_help=True, pretty_exceptions_show_locals=False)
data_app = typer.Typer(help="Fetch, validate and store market data.", no_args_is_help=True, pretty_exceptions_show_locals=False)
research_app = typer.Typer(help="Register and evaluate hypotheses.", no_args_is_help=True, pretty_exceptions_show_locals=False)
app.add_typer(data_app, name="data")
app.add_typer(research_app, name="research")


def _ws(demo: bool):
    from quantlab.research.session import open_workspace
    return open_workspace(demo=demo)


# ---------------------------------------------------------------------------------------------
@app.command()
def init() -> None:
    """Create the data directories and register the project split plan (config/splits.toml)."""
    from quantlab.research.session import ensure_split_plan, load_split_plan
    ws = _ws(False)
    plan = ensure_split_plan(ws, load_split_plan(), "initial project split plan from config/splits.toml")
    get_settings().store_dir.mkdir(parents=True, exist_ok=True)
    typer.echo(f"workspace: {ws.root.resolve()}\nsplit plan: {plan.to_dict()}")


# ---------------------------------------------------------------------------------------------
@data_app.command("fetch")
def data_fetch(provider: str = typer.Option("tiingo", help="tiingo | stooq"),
               symbols: Optional[str] = typer.Option(None, help="comma list; default = all v1 universe symbols"),
               start: str = "1993-01-01", end: str = typer.Option(None)) -> None:
    """Download daily bars (and corporate actions where the provider has them) into the store."""
    import pandas as pd

    from quantlab.data.providers.free import StooqProvider, TiingoProvider
    from quantlab.data.store import DataStore
    from quantlab.research.program import UNIVERSES_V1
    syms = symbols.split(",") if symbols else sorted({s for u in UNIVERSES_V1.values() for s in u})
    end = end or str(pd.Timestamp.today().date())
    p = {"tiingo": TiingoProvider, "stooq": StooqProvider}[provider]()
    st = DataStore(get_settings().store_dir)
    bars = p.get_daily_bars(syms, start, end)
    actions = p.get_corporate_actions(syms, start, end) if "get_corporate_actions" in p.capabilities() else None
    if actions is not None:
        typer.echo(f"corporate_actions: {st.save('corporate_actions', actions)}")
    h = st.save("bars_daily", bars, actions=actions.frame if actions is not None else None)
    typer.echo(f"bars_daily: {h} ({len(bars.frame)} rows, label={bars.label}, flags={sorted(bars.provenance.flags)})")


@data_app.command("fetch-macro")
def data_fetch_macro(series: str = typer.Option("VIX,VIX3M"), provider: str = "cboe",
                     start: str = "1990-01-01", end: str = typer.Option(None)) -> None:
    """Download index/macro series (Cboe VIX family by default; FRED with provider=fred)."""
    import pandas as pd

    from quantlab.data.providers.free import CboeIndexProvider, FredProvider
    from quantlab.data.store import DataStore
    end = end or str(pd.Timestamp.today().date())
    p = {"cboe": CboeIndexProvider, "fred": FredProvider}[provider]()
    st = DataStore(get_settings().store_dir)
    for sid in series.split(","):
        ds = p.get_macro_series(sid, start, end)
        typer.echo(f"{sid}: {st.save('macro_series', ds, name=sid)} ({len(ds.frame)} rows)")


@data_app.command("fetch-earnings")
def data_fetch_earnings(symbols: str = typer.Option(..., help="comma list of stock tickers"),
                        start: str = "2004-08-23", end: str = typer.Option(None)) -> None:
    """Download earnings announcement timestamps (SEC EDGAR 8-K Item 2.02) into the store."""
    import pandas as pd

    from quantlab.data.providers.edgar import EdgarProvider
    from quantlab.data.store import DataStore
    end = end or str(pd.Timestamp.today().date())
    p = EdgarProvider()
    ds = p.get_earnings_events(symbols.split(","), start, end)
    for sym, c in p.last_counts.items():
        typer.echo(f"{sym:6s} releases={c['matched']:>3} (item 2.02 filings={c['item_202_filings']}, "
                   f"dropped={c['unmatched']}, ambiguous periods={c['ambiguous_periods']})")
    h = DataStore(get_settings().store_dir).save("earnings_events", ds)
    typer.echo(f"earnings_events: {h} ({len(ds.frame)} rows, label={ds.label}, flags={sorted(ds.provenance.flags)})")


@data_app.command("fetch-intraday")
def data_fetch_intraday(provider: str = typer.Option("tiingo_iex", help="tiingo_iex | alpaca"),
                        symbols: str = typer.Option(..., help="comma list, e.g. SPY,QQQ,AAPL"),
                        start: str = typer.Option(..., help="first date (Tiingo IEX: from 2016-12-12)"),
                        end: str = typer.Option(None, help="last date (default today)"),
                        freq: str = "1min",
                        all_sessions: bool = typer.Option(False, help="keep extended-hours bars too"),
                        min_interval: float = typer.Option(75.0, help="seconds between Tiingo requests (free: 50/h)"),
                        max_requests: int = typer.Option(45, help="Tiingo request budget for this run (free: 50/h, 1000/day)"),
                        name: Optional[str] = typer.Option(None, help="version label in the store")) -> None:
    """Download minute bars into the store (``bars_intraday``). Tiingo windows are cached under
    data/raw/tiingo_iex, so a run stopped by the request budget or a rate limit resumes where it left off."""
    import pandas as pd

    from quantlab.data.providers.intraday_common import coverage_stats, freq_minutes
    from quantlab.data.store import DataStore
    end = end or str(pd.Timestamp.today().date())
    syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    if provider == "tiingo_iex":
        from quantlab.data.providers.tiingo_iex import TiingoIEXProvider
        p = TiingoIEXProvider(min_interval=min_interval, max_requests=max_requests)
    elif provider == "alpaca":
        from quantlab.data.providers.alpaca import AlpacaProvider
        p = AlpacaProvider()
    else:
        raise typer.BadParameter(f"unknown provider {provider!r}")
    from quantlab.data.providers.tiingo_iex import RateLimited, RequestBudgetExhausted
    try:
        ds = p.get_intraday_bars(syms, start, end, freq, regular_only=not all_sessions)
    except (RateLimited, RequestBudgetExhausted) as e:
        typer.echo(f"stopped: {e}", err=True)
        raise typer.Exit(2)
    finally:
        extra = (f", cache hits={p.cache_hits}, split windows={p.splits}, MB={p.bytes / 1e6:.1f}"
                 if provider == "tiingo_iex" else "")
        typer.echo(f"{provider}: HTTP requests={p.requests}{extra}")
    for sym, c in coverage_stats(ds.frame, freq_minutes(freq)).items():
        typer.echo(f"{sym:6s} {c['first_bar'][:10]}→{c['last_bar'][:10]} sessions={c['sessions']} "
                   f"missing_sessions={c['missing_sessions']} bars={c['bars']} "
                   f"bars/session median={c['bars_per_session_median']:.0f} min={c['bars_per_session_min']} "
                   f"short sessions={c['sessions_with_missing_minutes']}")
    for sym in sorted(set(syms) - set(ds.frame["symbol"])):
        typer.echo(f"{sym:6s} no bars returned")
    h = DataStore(get_settings().store_dir).save("bars_intraday", ds, name=name)
    typer.echo(f"bars_intraday: {h} ({len(ds.frame):,} rows, label={ds.label}, flags={sorted(ds.provenance.flags)})")


@data_app.command("fetch-house")
def data_fetch_house(years: str = typer.Option("2013-2026", help="YYYY or YYYY-YYYY"),
                     resolve: bool = typer.Option(True, help="map tickers to Sharadar security ids (needs SHARADAR_API_KEY "
                                                            "or a stored security master)"),
                     throttle: float = typer.Option(0.5, help="seconds between requests to the Clerk (>= 0.5)")) -> None:
    """Download House periodic transaction reports, parse electronic ones and store congress_trades.

    Prints an aggregate per-year data-quality table only (no individual transactions).
    """
    from quantlab.data.providers.house import HouseProvider, frame_to_markdown, quality_by_year, resolve_securities
    from quantlab.data.security_master import SecurityMaster
    from quantlab.data.store import DataStore
    from quantlab.provenance import Dataset
    a, _, b = years.partition("-")
    yrs = list(range(int(a), int(b or a) + 1))
    st = DataStore(get_settings().store_dir)
    hp = HouseProvider(throttle=throttle)
    trades, filings, diags = hp.get_congress_trades(yrs, progress=typer.echo)
    if hp.failed:
        typer.echo(f"WARNING: {len(hp.failed)} PDFs failed to download (stored as 'missing'; re-run to retry)")
    t = trades.frame
    if resolve:
        try:
            sec = st.load("securities").frame
            ids = st.load("security_identifiers").frame
        except KeyError:
            from quantlab.data.providers.sharadar import SharadarProvider
            m = SharadarProvider().get_security_master()
            sec, ids = m["securities"].frame, m["security_identifiers"].frame
        master = SecurityMaster(sec, ids[ids["id_type"] == "ticker"].reset_index(drop=True))
        t = resolve_securities(t, master)
        trades = Dataset(trades.name, t, trades.provenance)
    typer.echo(f"congress_filings: {st.save('congress_filings', filings)} ({len(filings.frame)} rows)")
    typer.echo(f"congress_trades: {st.save('congress_trades', trades)} ({len(t)} rows, label={trades.label})")
    no_table = sum(not d["has_table"] for d in diags.values())
    typer.echo(f"electronic reports without a recognisable transaction table: {no_table}")
    typer.echo(frame_to_markdown(quality_by_year(filings.frame, t)))


@data_app.command("sharadar-acceptance")
def data_sharadar_acceptance(skip_tiingo: bool = typer.Option(False, help="skip check 4 (needs TIINGO_API_KEY)")) -> None:
    """Run the 5-point provider acceptance test against Sharadar (needs SHARADAR_API_KEY). Prints aggregates only."""
    from quantlab.data.acceptance import run_sharadar_acceptance
    from quantlab.data.providers.free import TiingoProvider
    from quantlab.data.providers.sharadar import SharadarProvider
    sh = SharadarProvider()
    results = run_sharadar_acceptance(sh, None if skip_tiingo else TiingoProvider())
    typer.echo(f"security master: {sh.last_diagnostics}")
    for r in results:
        typer.echo(f"[{'PASS' if r.passed else 'FAIL'}] {r.number}. {r.name}: {r.summary}")
        for d in r.details:
            typer.echo(f"      {d}")
    n = sum(r.passed for r in results)
    typer.echo(f"\n{n}/{len(results)} checks passed — " + ("ACCEPTED" if n == len(results) else "NOT ACCEPTED: do not rely on this provider yet"))
    raise typer.Exit(0 if n == len(results) else 1)


@data_app.command("fetch-sp500-pit")
def data_fetch_sp500_pit(start: str = typer.Option("2002-01-01", help="bars from (a year of warm-up before 2003)"),
                         members_since: str = "2003-01-01", end: str = typer.Option(None)) -> None:
    """Survivorship-free S&P 500 dataset from Sharadar: every member since ``members_since`` (including
    delisted ones), its bars and actions, the membership intervals and SPY. Stored under 'sp500_pit'."""
    import pandas as pd

    from quantlab.data.providers.sharadar import SharadarProvider
    from quantlab.data.store import DataStore
    from quantlab.provenance import Dataset
    from quantlab.research.session import SP500_PIT
    end = end or str(pd.Timestamp.today().date())
    sh = SharadarProvider()
    st = DataStore(get_settings().store_dir)
    mem = sh.get_index_membership("SP500")
    m = mem.frame
    m = m[m["end_date"].isna() | (m["end_date"] > pd.Timestamp(members_since))].reset_index(drop=True)
    mem = Dataset("index_membership", m, mem.provenance)
    ids = sh.ids()
    spy = ids["SPY"]
    syms = sorted(set(m["symbol"])) + [spy]
    typer.echo(f"members since {members_since}: {len(syms) - 1} securities (+ SPY {spy}); downloading bars {start}→{end}")
    bars = sh.get_daily_bars(syms, start, end)
    actions = sh.get_corporate_actions(syms, start, end)
    missing = sorted(set(syms) - set(bars.frame["symbol"]))
    typer.echo(f"bars: {len(bars.frame):,} rows for {bars.frame['symbol'].nunique()} securities; "
               f"no bars for {len(missing)}: {missing[:10]}")
    typer.echo(f"index_membership: {st.save('index_membership', mem, name=SP500_PIT)} ({len(m)} intervals)")
    typer.echo(f"corporate_actions: {st.save('corporate_actions', actions, name=SP500_PIT)} ({len(actions.frame):,} rows)")
    typer.echo(f"bars_daily: {st.save('bars_daily', bars, name=SP500_PIT, actions=actions.frame)}")
    sm = sh.get_security_master()
    for name, ds in sm.items():
        typer.echo(f"{name}: {st.save(name, ds, name=SP500_PIT)} ({len(ds.frame):,} rows)")


@data_app.command("fetch-us-micro")
def data_fetch_us_micro(since: str = typer.Option("2001-09-01")) -> None:
    """Microcaps from Sharadar bulk files (US_MICRO_PIT): each month, the 3,000 largest stocks below the
    us_pit large/small universe with price >= $3, ADV >= $200k and cap >= $20M; their bars and actions,
    plus SPY and IWM. Stored under 'us_micro_pit'."""
    import pandas as pd

    from quantlab.data.providers.sharadar import SharadarProvider, parse_corporate_actions
    from quantlab.data.store import DataStore
    from quantlab.provenance import Dataset
    from quantlab.research.session import US_MICRO
    sh = SharadarProvider()
    st = DataStore(get_settings().store_dir)
    mem, caps = sh.get_us_micro_universe(since)
    m = mem.frame
    ids = sh.ids()
    syms = sorted(set(m["symbol"])) + [ids["SPY"], ids["IWM"]]
    typer.echo(f"US_MICRO_PIT: {m['symbol'].nunique()} securities ever, {len(m)} intervals")
    bars = sh.get_daily_bars_bulk(syms, since)
    acts = parse_corporate_actions(sh._table("actions"), {t: i for t, i in ids.items() if i in set(syms)})
    acts = acts[acts["ex_date"] >= pd.Timestamp(since)].reset_index(drop=True)
    actions = Dataset("corporate_actions", acts, mem.provenance)
    typer.echo(f"bars: {len(bars.frame):,} rows for {bars.frame['symbol'].nunique()} securities")
    typer.echo(f"index_membership: {st.save('index_membership', mem, name=US_MICRO)}")
    typer.echo(f"market_caps: {st.save('market_caps', caps, name=US_MICRO)}")
    typer.echo(f"corporate_actions: {st.save('corporate_actions', actions, name=US_MICRO)}")
    typer.echo(f"bars_daily: {st.save('bars_daily', bars, name=US_MICRO, actions=acts)}")
    for name, ds in sh.get_security_master().items():
        typer.echo(f"{name}: {st.save(name, ds, name=US_MICRO)} ({len(ds.frame):,} rows)")


@data_app.command("fetch-us-pit")
def data_fetch_us_pit(since: str = typer.Option("2001-09-01", help="bars and ranks from (warm-up before 2003)")) -> None:
    """Survivorship-free US stock universe by size from Sharadar bulk files: every domestic common stock
    ranked monthly by market cap (US_LARGE_PIT = top 1000, US_SMALL_PIT = 1001-3000, price >= $3,
    ADV >= $1M, cap >= $50M), its bars and actions, plus SPY and IWM. Stored under 'us_pit'."""
    import pandas as pd

    from quantlab.data.providers.sharadar import SharadarProvider, parse_corporate_actions
    from quantlab.data.store import DataStore
    from quantlab.provenance import Dataset
    from quantlab.research.session import US_PIT
    sh = SharadarProvider()
    st = DataStore(get_settings().store_dir)
    mem, caps = sh.get_us_size_universe(since)
    m = mem.frame
    ids = sh.ids()
    bench = [ids["SPY"], ids["IWM"]]
    syms = sorted(set(m["symbol"])) + bench
    for k, g in m.groupby("index_id"):
        typer.echo(f"{k}: {g['symbol'].nunique()} securities ever, {len(g)} intervals")
    bars = sh.get_daily_bars_bulk(syms, since)
    acts = parse_corporate_actions(sh._table("actions"), {t: i for t, i in ids.items() if i in set(syms)})
    acts = acts[acts["ex_date"] >= pd.Timestamp(since)].reset_index(drop=True)
    actions = Dataset("corporate_actions", acts, mem.provenance)
    typer.echo(f"bars: {len(bars.frame):,} rows for {bars.frame['symbol'].nunique()} securities; "
               f"actions: {len(acts):,}")
    typer.echo(f"index_membership: {st.save('index_membership', mem, name=US_PIT)}")
    typer.echo(f"market_caps: {st.save('market_caps', caps, name=US_PIT)} ({len(caps.frame):,} month-end values)")
    typer.echo(f"corporate_actions: {st.save('corporate_actions', actions, name=US_PIT)}")
    typer.echo(f"bars_daily: {st.save('bars_daily', bars, name=US_PIT, actions=acts)}")
    for name, ds in sh.get_security_master().items():
        typer.echo(f"{name}: {st.save(name, ds, name=US_PIT)} ({len(ds.frame):,} rows)")


@data_app.command("fetch-earnings-pit")
def data_fetch_earnings_pit(start: str = "2004-08-23", end: str = typer.Option(None),
                            dataset: str = typer.Option("sp500_pit", help="sp500_pit | us_pit")) -> None:
    """Earnings announcement timestamps (EDGAR 8-K Item 2.02) for every security of ``dataset``, by the CIK
    in the Sharadar security master (delisted companies included). Stored under that dataset's name."""
    import collections

    import pandas as pd

    from quantlab.data.providers.edgar import EdgarProvider
    from quantlab.data.store import DataStore
    from quantlab.research.session import SP500_PIT
    end = end or str(pd.Timestamp.today().date())
    st = DataStore(get_settings().store_dir)
    if dataset not in (SP500_PIT, "us_pit", "us_micro_pit"):
        raise typer.BadParameter("dataset must be sp500_pit, us_pit or us_micro_pit")
    members = set(st.load("index_membership", name=dataset).frame["symbol"])
    ids = st.load("security_identifiers", name=dataset).frame
    cik = ids[(ids["id_type"] == "cik") & ids["security_id"].isin(members)].drop_duplicates("security_id")
    cik_by_sid = {r.security_id: int(r.value) for r in cik.itertuples()}
    typer.echo(f"{len(cik_by_sid)}/{len(members)} members have a CIK; fetching EDGAR submissions (~0.15 s/request)")
    p = EdgarProvider()
    ds = p.get_earnings_events_by_cik(cik_by_sid, start, end)
    errors = {k: v["error"] for k, v in p.last_counts.items() if "error" in v}
    c = collections.Counter()
    for v in p.last_counts.values():
        for k in ("matched", "unmatched", "ambiguous_periods", "item_202_filings"):
            c[k] += v.get(k, 0)
    with_events = ds.frame["symbol"].nunique() if len(ds.frame) else 0
    typer.echo(f"events: {len(ds.frame):,} for {with_events} securities; totals {dict(c)}; fetch errors: {len(errors)}")
    for k, v in list(errors.items())[:10]:
        typer.echo(f"  {k}: {v}")
    typer.echo(f"earnings_events: {st.save('earnings_events', ds, name=dataset)}")


@data_app.command("list")
def data_list() -> None:
    """List stored dataset versions."""
    from quantlab.data.store import DataStore
    st = DataStore(get_settings().store_dir)
    for table in sorted(p.name for p in st.root.iterdir() if p.is_dir()):
        for v in st.versions(table):
            m = st.manifest(table, v["content_hash"])
            typer.echo(f"{table:18s} {v['name']:12s} {v['content_hash'][:12]} rows={m['rows']:>8} "
                       f"label={m['provenance']['label']} warnings={len([i for i in m['validation']['issues'] if i['severity'] == 'WARNING'])}")


# ---------------------------------------------------------------------------------------------
@research_app.command("register-program")
def register_program(name: str = "v1", demo: bool = False) -> None:
    """Pre-register a research program's hypotheses (before evaluating any of them)."""
    from quantlab.research.hypotheses import DuplicateHypothesis, register_hypothesis
    from quantlab.research.program import PROGRAMS
    ws = _ws(demo)
    by_name = {h["name"]: h["id"] for h in ws.registry.find("hypotheses")}
    for spec in PROGRAMS[name]():
        if spec.name in by_name:  # e.g. registered under an earlier AcceptanceCriteria version
            typer.echo(f"{by_name[spec.name]}  (already registered under this name; not re-registered) {spec.name}")
            continue
        try:
            typer.echo(f"{register_hypothesis(ws.registry, spec, reason=f'program {name}')}  {spec.name}")
        except DuplicateHypothesis as e:
            typer.echo(f"{e.existing_id}  (already registered) {spec.name}")


@research_app.command("generate")
def generate(template: str, universe: str, budget: int = 24, demo: bool = False) -> None:
    """Generate a budgeted batch from a template and register every hypothesis before evaluation."""
    from quantlab.research.generator import generate as gen, register_batch
    ws = _ws(demo)
    ids = register_batch(ws.registry, gen(template, universe, budget), f"generator {template} on {universe}")
    typer.echo(f"registered {len(ids)}: {', '.join(ids)}")


def _pipeline(demo: bool, universe: str | None = None, untouched: bool = False):
    """Pipeline on the dataset that holds ``universe`` (the ETF program's data by default). The US
    universes load data through the validation end only, unless ``untouched`` (the one-time test)."""
    from quantlab.research.session import (
        DATA_LOADERS, DEMO_PLAN, US_UNIVERSES, demo_data, demo_market, ensure_split_plan, load_split_plan,
        make_pipeline, real_data, us_micro_data, us_pit_data,
    )
    ws = _ws(demo)
    if demo:
        plan = ensure_split_plan(ws, DEMO_PLAN, "demo split plan (SIMULATED data)")
        return ws, make_pipeline(ws, demo_data(demo_market()), plan)
    plan = ensure_split_plan(ws, load_split_plan(), "initial project split plan")
    loader = (lambda: us_pit_data(end=None)) if untouched and universe in US_UNIVERSES else \
        (lambda: us_micro_data(end=None)) if untouched and universe == "us_micro_pit" else \
        DATA_LOADERS.get(universe, lambda: real_data())
    if untouched and universe == "intraday_etfs":  # the one-time test reads minute bars past 2018
        from quantlab.research.intraday import intraday_etf_data
        loader = lambda: intraday_etf_data(end="2100-01-01")  # noqa: E731
    return ws, make_pipeline(ws, loader(), plan)


def _universe_of(ws, hid: str) -> str:
    from quantlab.research.hypotheses import load_hypothesis
    return load_hypothesis(ws.registry, hid).universe


@research_app.command("evaluate")
def evaluate(hypothesis_id: Optional[str] = typer.Argument(None), all_registered: bool = False,
             demo: bool = False) -> None:
    """Run development-stage evaluation (never touches the untouched test partition)."""
    from quantlab.research.hypotheses import HypothesisStatus, hypothesis_status
    ws = _ws(demo)
    ids = [hypothesis_id] if hypothesis_id else [
        h["id"] for h in ws.registry.find("hypotheses")
        if hypothesis_status(ws.registry, h["id"]) == HypothesisStatus.REGISTERED] if all_registered else []
    if not ids:
        raise typer.BadParameter("give a hypothesis id or --all-registered")
    pipes: dict = {}
    for hid in ids:
        from quantlab.research.session import DATA_LOADERS
        uni = None if demo else _universe_of(ws, hid)
        key = id(DATA_LOADERS.get(uni)) if uni in DATA_LOADERS else uni
        if key not in pipes:  # one dataset load per dataset (the us_* universes share one)
            pipes[key] = _pipeline(demo, uni)[1]
        from quantlab import status
        akey = f"eval:{hid}"
        status.start(akey, f"Evaluating {hid} on development data", kind="job")
        pipes[key].progress = lambda stage, frac, k=akey: status.update(k, progress=frac, note=stage)
        try:
            out = pipes[key].evaluate(hid)
        except Exception as e:
            status.finish(akey, ok=False, note=repr(e)[:200])
            raise
        status.finish(akey, note=f"{out['signal_status']}: {out['conclusion']}")
        typer.echo(f"{hid} → {out['signal_status']}: {out['conclusion']}\n    next: {out['next_step']}")


@research_app.command("explore")
def research_explore(universe: str = typer.Option("us_small_pit"), horizons: str = "1,5,21,63",
                     features: str = typer.Option("default", help="comma-separated specs or 'default'"),
                     ml: bool = typer.Option(True, help="also run the walk-forward gradient-boosting scan"),
                     label: str = "scan") -> None:
    """Explore the TRAIN years only (data after train_end is never loaded): scan signals x horizons x
    slices, journal every trial, write a report under reports/exploration/. Findings become hypotheses
    only via ExplorationSandbox.candidate and must then pass on validation data."""
    from pathlib import Path

    from quantlab.research.explore import DEFAULT_FEATURES, ExplorationSandbox
    from quantlab.research.session import US_UNIVERSES, load_split_plan, us_pit_data
    ws = _ws(False)
    plan = load_split_plan()
    if universe not in US_UNIVERSES:
        raise typer.BadParameter(f"exploration is set up for {sorted(US_UNIVERSES)}")
    data = us_pit_data(end=plan.train_end)
    sb = ExplorationSandbox(data, plan, universe, registry=ws.registry, label=label)
    feats = DEFAULT_FEATURES if features == "default" else [f.strip() for f in features.split(",")]
    hs = tuple(int(h) for h in horizons.split(","))
    out_dir = Path("reports/exploration") / f"{universe}_{label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = sb.scan(feats, hs)
    res.to_csv(out_dir / "scan.csv", index=False)
    typer.echo(f"scan: {len(res)} trials; total exploration trials on {universe}: {sb.total_trials()}")
    top = res[res["slice"] == "all"].assign(abs_t=lambda d: d["ic_t"].abs()).nlargest(15, "abs_t")
    typer.echo(top[["feature", "horizon", "mean_ic", "ic_t", "years_same_sign", "top_minus_all",
                    "bottom_minus_all"]].round(4).to_string(index=False))
    if ml:
        mlr = sb.ml_walk_forward([f for f in feats if f != "price"], h=21)
        mlr.to_csv(out_dir / "ml_walk_forward.csv", index=False)
        typer.echo(mlr.round(4).to_string(index=False))
    typer.echo(f"report: {out_dir}")


@research_app.command("test")
def untouched_test(hypothesis_id: str, demo: bool = False) -> None:
    """Open the vault ONCE for a FROZEN hypothesis and evaluate it on untouched data."""
    ws = _ws(demo)
    ws, pipe = _pipeline(demo, None if demo else _universe_of(ws, hypothesis_id), untouched=True)
    out = pipe.run_untouched_test(hypothesis_id)
    typer.echo(f"{hypothesis_id} → {out['signal_status']}: {out['conclusion']}\n    next: {out['next_step']}")


@research_app.command("status")
def status(demo: bool = False) -> None:
    """Counts of hypotheses/experiments/signals by status."""
    from quantlab.analyst.facts import FactBase
    fb = FactBase(_ws(demo).registry)
    typer.echo(json.dumps(fb.counts(), indent=2, default=str))


# ---------------------------------------------------------------------------------------------
@app.command()
def demo(evaluate_generated: bool = True) -> None:
    """End-to-end run on SIMULATED data in a separate demo registry (machinery demonstration only)."""
    from quantlab.research.generator import generate as gen, register_batch
    from quantlab.research.hypotheses import DuplicateHypothesis, HypothesisStatus, hypothesis_status, register_hypothesis
    from quantlab.research.program import program_v1
    ws, pipe = _pipeline(True)
    typer.secho("DEMO — all data SIMULATED; results are machinery checks, not findings.", fg="red", bold=True)
    for spec in program_v1():
        try:
            register_hypothesis(ws.registry, spec, reason="demo program v1")
        except DuplicateHypothesis:
            pass
    if evaluate_generated:
        register_batch(ws.registry, gen("extreme_move_reversal", "synthetic_all", 24), "demo generator batch")
    for h in ws.registry.find("hypotheses"):
        if hypothesis_status(ws.registry, h["id"]) == HypothesisStatus.REGISTERED:
            out = pipe.evaluate(h["id"])
            typer.echo(f"{h['id']} {out['signal_status']:13s} {h['name'][:60]}")
            if out["signal_status"] == "VALIDATING" and "run_untouched_test" in out["next_step"]:
                t = pipe.run_untouched_test(h["id"])
                typer.echo(f"         untouched test → {t['signal_status']}")
    typer.echo(f"demo registry: {ws.root / 'registry.sqlite'}")


def _fb(demo: bool):
    from quantlab.analyst.facts import FactBase
    ws = _ws(demo)
    return ws, FactBase(ws.registry, ws.artifacts)


@app.command()
def report(mode: str = typer.Option("plain", help="plain | quant"), demo: bool = False) -> None:
    """Generate and save the Research Report (includes what changed since the last one)."""
    from quantlab.analyst.reports import build_research_report, save_report
    ws, fb = _fb(demo)
    out = save_report(ws.registry, build_research_report(fb, mode), "research", mode, ws.reports_dir)
    typer.echo(json.dumps(out, indent=2))


@app.command("strategy-report")
def strategy_report(ref: str, mode: str = typer.Option("plain", help="plain | quant"), demo: bool = False) -> None:
    """Generate and save the Strategy Research Report for a strategy/hypothesis (e.g. 4, SIG-000004)."""
    from quantlab.analyst.reports import build_strategy_report, save_report
    ws, fb = _fb(demo)
    out = save_report(ws.registry, build_strategy_report(fb, ref, mode), "strategy", f"{ref}_{mode}", ws.reports_dir)
    typer.echo(json.dumps(out, indent=2))


@app.command()
def ask(question: str, demo: bool = False) -> None:
    """Ask the Research Assistant about the platform's own research (answers cite record IDs)."""
    from quantlab.analyst.assistant import ResearchAssistant
    _, fb = _fb(demo)
    typer.echo(ResearchAssistant(fb).ask(question).text)


@app.command()
def dashboard(demo: bool = False, port: int = 8765) -> None:
    """Serve the local dashboard on 127.0.0.1 (read-only views over the research record)."""
    import uvicorn

    from quantlab.dashboard.app import create_app
    uvicorn.run(create_app(demo=demo), host="127.0.0.1", port=port, log_level="warning")


@app.command()
def calibrate(n_null: int = 10, n_power: int = 3, demo_dir: bool = True) -> None:
    """Measure the pipeline's false-positive rate (null markets) and power (planted effect)."""
    from quantlab.research.calibration import run_calibration
    ws = _ws(True)
    res = run_calibration(ws, n_null=n_null, n_power=n_power)
    typer.echo(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":  # pragma: no cover
    app()


@app.command("status-page")
def status_page(serve: bool = typer.Option(False, help="Serve on localhost and rebuild on every reload"),
                port: int = 8766) -> None:
    """Status page: what is being worked on (with progress), every hypothesis and why it failed."""
    from quantlab import statuspage as db
    if serve:
        db.serve(port)
    else:
        typer.echo(db.build())


activity_app = typer.Typer(help="Log what is being worked on (shown on the status dashboard).", no_args_is_help=True)
app.add_typer(activity_app, name="activity")


@activity_app.command("start")
def activity_start(key: str, title: str, steps: str = typer.Option("", help="Step names separated by |"),
                   expected_seconds: Optional[float] = None, kind: str = "claude", note: str = "") -> None:
    from quantlab import status
    status.start(key, title, [s.strip() for s in steps.split("|") if s.strip()] or None, kind=kind,
                 expected_seconds=expected_seconds, note=note)


@activity_app.command("update")
def activity_update(key: str, step: Optional[int] = None, progress: Optional[float] = None,
                    note: Optional[str] = None) -> None:
    """--step N marks steps before N done (0-based); --progress takes 0-1."""
    from quantlab import status
    status.update(key, progress=progress, step=step, note=note)


@activity_app.command("done")
def activity_done(key: str, failed: bool = False, note: Optional[str] = None) -> None:
    from quantlab import status
    status.finish(key, ok=not failed, note=note)
