"""Cross-sectional portfolio templates: whole-quantile holdings, hold between rebalances, causal model."""

import numpy as np
import pandas as pd
import pytest

from quantlab.backtest.costs import get_cost_model
from quantlab.data.providers.synthetic import SyntheticConfig, SyntheticMarket
from quantlab.research import cross_section as cs
from quantlab.research.data import ResearchData
from quantlab.research.strategies import run_strategy


@pytest.fixture(scope="module")
def data():
    m = SyntheticMarket(SyntheticConfig(n_symbols=60, start="2008-01-01", end="2013-12-31", seed=7, idio_ar1=-0.4))
    return ResearchData.from_synthetic(m)


def _syms(data):
    return list(data.universes["synthetic_all"])


def test_quantile_weights_set_on_rebalance_rows_only(data):
    syms = _syms(data)
    elig = pd.DataFrame(True, index=data.panel["close"].index, columns=syms)
    w = cs.quantile_portfolio(data.panel, {"feature": "ret(h=5)", "side": "bottom", "quantile": 0.1,
                                           "rebalance_every": 5}, syms, {"__eligible__": elig})
    set_rows = w.notna().any(axis=1).to_numpy()
    assert set_rows.sum() > 100
    assert not set_rows[~cs.rebalance_rows(w.index, 5)].any()  # never between rebalances
    sums = w[set_rows].sum(axis=1)
    assert np.allclose(sums, 1.0)
    assert ((w[set_rows] > 0).sum(axis=1) == 6).all()  # 10% of 60 names, equal-weighted


def test_portfolio_holds_between_rebalances(data):
    syms = _syms(data)
    elig = pd.DataFrame(True, index=data.panel["close"].index, columns=syms)
    elig.iloc[300:, :5] = False  # names leaving the universe are dropped at the next rebalance only
    run = run_strategy(data.panel, "quantile_portfolio",
                       {"feature": "ret(h=5)", "side": "bottom", "quantile": 0.1, "rebalance_every": 21},
                       syms, get_cost_model("retail_smallcap"), holding=21, eligible=elig)
    tr = run.trades
    assert len(tr) > 100
    assert set(tr["symbol"]) and not (tr.loc[tr["signal_session"] >= data.panel["close"].index[300], "symbol"]
                                      .isin(syms[:5]).any())
    held = (pd.DatetimeIndex(tr["exit_session"]) - pd.DatetimeIndex(tr["entry_session"])).days
    assert (held > 21).all()  # 21 sessions ≈ a month of calendar days
    # a trade's gross return is the open-to-open return over its holding period
    r = tr.iloc[10]
    o = data.panel["open"][r["symbol"]]
    assert np.isclose(r["gross_ret"], o[r["exit_session"]] / o[r["entry_session"]] - 1)


def test_model_scores_are_causal(data):
    """Predictions before T are identical whether or not the data after T exist."""
    syms = _syms(data)
    params = {"features": ["ret(h=1)", "ret(h=5)", "vol(n=21)"], "horizon": 5, "sample_every": 5,
              "rebalance_every": 5, "min_train_years": 2, "max_iter": 30}
    full = data.panel
    elig = pd.DataFrame(True, index=full["close"].index, columns=syms) & full["close"][syms].notna()
    s_full = cs.model_scores(full, syms, elig, params)
    T = pd.Timestamp("2011-08-15")
    cut = {k: v.loc[:T] if isinstance(v, pd.DataFrame) else v for k, v in full.items()}
    s_cut = cs.model_scores(cut, syms, elig.loc[:T], params)
    a = s_full.loc[:T].iloc[:-1]
    b = s_cut.iloc[:-1]
    assert a.notna().sum().sum() > 1000
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=1e-9, equal_nan=True)
    assert s_full.loc[: "2009-12-31"].isna().all().all()  # nothing before the first fit


def test_model_portfolio_learns_planted_reversal(data):
    syms = _syms(data)
    params = {"features": ["ret(h=1)", "ret(h=5)", "vol(n=21)"], "horizon": 5, "sample_every": 5,
              "rebalance_every": 5, "min_train_years": 2, "max_iter": 50, "quantile": 0.1}
    run = run_strategy(data.panel, "model_portfolio", params, syms, get_cost_model("frictionless"), holding=5)
    tr = run.trades
    assert len(tr) > 500 and tr["signal_session"].min() >= pd.Timestamp("2010-01-01")
    assert tr["gross_ret"].mean() > 0  # negative-AR(1) residuals are predictable


def test_pipeline_evaluates_quantile_portfolio_end_to_end(tmp_path):
    from quantlab.research.artifacts import ArtifactStore
    from quantlab.research.hypotheses import HypothesisSpec, Mechanism, register_hypothesis
    from quantlab.research.pipeline import ResearchPipeline
    from quantlab.research.registry import Registry
    from quantlab.research.splits import SplitPlan, register_split_plan

    plan = SplitPlan("2013-12-31", "2017-12-31", embargo_sessions=10)
    m = SyntheticMarket(SyntheticConfig(n_symbols=40, start="2006-01-01", end="2021-12-31", seed=3, idio_ar1=-0.45))
    reg = Registry(tmp_path / "r.sqlite")
    register_split_plan(reg, plan, "test")
    pipe = ResearchPipeline(reg, ResearchData.from_synthetic(m), plan, ArtifactStore(tmp_path / "art"),
                            n_boot=100, n_perm=100, mc_paths=100, wf_min_train=504, wf_test=252)
    p = {"feature": "ret(h=1)", "side": "bottom", "rebalance_every": 1}
    hid = register_hypothesis(reg, HypothesisSpec(
        name="xs reversal", question="q", statement="s", mechanism=Mechanism.LIQUIDITY, rationale="r",
        family="mr", universe="synthetic_all", strategy="quantile_portfolio", params={**p, "quantile": 0.1},
        param_neighbors=[{**p, "quantile": 0.2}], holding_period=1, cost_profile="frictionless",
        generated_by="exploration:t:trials=5", exploratory=True))
    out = pipe.evaluate(hid)
    res = out["results"]
    assert res["train"]["trades_net"]["n_trades"] > 1000
    assert res["train"]["random_entry"]["p_value"] < 0.05  # planted reversal beats random holdings
    names = [c["name"] for c in res["validation_decision"]["results"]]
    assert "validation_p_value_post_discovery" in names


def test_congress_panel_uses_availability_not_trade_date():
    from quantlab.research.session import congress_purchase_panel
    idx = pd.bdate_range("2020-03-02", periods=10)
    cols = pd.Index(["S:1", "S:2"])
    ny = "America/New_York"
    t = pd.DataFrame({
        "member": ["A", "A", "B", "C", "D"],
        "security_id": ["S:1", "S:1", "S:1", "S:2", "S:2"],
        "tx_type": ["P", "P", "P", "S", "P"],
        "filing_status": ["New", "New", "New", "New", "Deleted"],
        "tx_date": pd.to_datetime(["2020-01-02"] * 5),
        "amount_low": [1001.0, 1001.0, 15001.0, 1001.0, 1001.0],
        "amount_high": [15000.0, 15000.0, 50000.0, 15000.0, 15000.0],
        "owner": ["SELF"] * 5,
        "available_at": [pd.Timestamp("2020-03-03 09:30", tz=ny), pd.Timestamp("2020-03-05 09:30", tz=ny),  # re-filed
                         pd.Timestamp("2020-03-04 17:00", tz=ny), pd.Timestamp("2020-03-03 09:30", tz=ny),
                         pd.Timestamp("2020-03-03 09:30", tz=ny)],
    })
    p = congress_purchase_panel(t, idx, cols)
    assert p.at[idx[1], "S:1"] == 1  # made public at the 03-03 open → that session's close decides
    assert p.at[idx[3], "S:1"] == 1  # posted after the 03-04 close → next session
    assert p["S:1"].sum() == 2  # the re-filed duplicate counts once; sales and Deleted filings never
    assert p["S:2"].sum() == 0
    big = congress_purchase_panel(t, idx, cols, min_amount=15_001.0)
    assert big["S:1"].sum() == 1 and big.at[idx[3], "S:1"] == 1


def test_period_trades_charge_costs_only_on_entry_and_exit():
    idx = pd.bdate_range("2020-01-01", periods=12)
    px = pd.DataFrame({"A": np.linspace(10, 11, 12), "B": np.linspace(20, 21, 12)}, index=idx)
    panel = {"open": px, "close": px, "raw_open": px, "raw_close": px}
    w = pd.DataFrame(np.nan, index=idx, columns=["A", "B"])
    w.iloc[0] = [1.0, 0.0]
    w.iloc[3] = [0.5, 0.5]  # A kept, B bought
    w.iloc[6] = [0.0, 1.0]  # A sold, B kept
    w.iloc[9] = [0.0, 1.0]
    tr = cs.period_trades(w, panel, "next_open", 0.001).set_index(["symbol", "signal_session"])["cost_frac"]
    assert np.isclose(tr[("A", idx[0])], 0.001)  # bought, kept
    assert np.isclose(tr[("A", idx[3])], 0.001)  # kept from before, sold after
    assert np.isclose(tr[("B", idx[3])], 0.001)  # bought, kept
    assert np.isclose(tr[("B", idx[6])], 0.0)  # held throughout


def test_threshold_portfolio_holds_all_names_meeting_conditions(data):
    syms = _syms(data)
    w = cs.threshold_portfolio(data.panel, {"conditions": [["ret(h=5)", "<", -0.03]], "rebalance_every": 5},
                               syms, {})
    rows = w.notna().any(axis=1)
    x = data.panel["close"][syms] / data.panel["close"][syms].shift(5) - 1
    t = w.index[rows][200]
    assert set(w.columns[w.loc[t] > 0]) == set(x.columns[(x.loc[t] < -0.03)])
