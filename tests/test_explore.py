"""Exploration sandbox: train-only, every look counted, delisting kept, candidates tagged."""

import numpy as np
import pandas as pd
import pytest

from quantlab.data.providers.synthetic import SyntheticConfig, SyntheticMarket
from quantlab.research.data import ResearchData
from quantlab.research.explore import ExplorationSandbox, forward_open_to_open, xs_ic
from quantlab.research.hypotheses import HypothesisSpec
from quantlab.research.splits import SplitPlan

PLAN = SplitPlan("2012-12-31", "2016-12-31", embargo_sessions=10)


@pytest.fixture(scope="module")
def data():
    m = SyntheticMarket(SyntheticConfig(n_symbols=40, start="2008-01-01", end="2018-12-31", seed=5, idio_ar1=-0.4))
    return ResearchData.from_synthetic(m)


def test_sandbox_never_holds_data_after_train_end(data):
    sb = ExplorationSandbox(data, PLAN, "synthetic_all")
    for k, v in sb.panel.items():
        assert v.index.max() <= pd.Timestamp("2012-12-31"), k
    f = sb.forward(21)
    assert f.iloc[-21:].isna().all().all()  # outcomes ending after train_end are unknown


def test_scan_finds_planted_reversal_and_counts_trials(data, registry):
    sb = ExplorationSandbox(data, PLAN, "synthetic_all", registry=registry, label="t", min_names=10)
    out = sb.scan(["ret(h=1)", "vol(n=21)"], horizons=(1, 5), slices=["all", "size_lower_half"])
    assert len(out) == 8 and sb.n_trials == 8
    rev = out[(out.feature == "ret(h=1)") & (out.horizon == 1) & (out.slice == "all")].iloc[0]
    assert rev.mean_ic < 0 and rev.ic_p < 0.01  # the synthetic market has negative AR(1) residuals
    assert sb.total_trials() == 8  # journaled
    sb.scan(["ret(h=1)"], horizons=(1,), slices=["all"])
    assert sb.total_trials() == 9


def test_forward_return_keeps_delisted_losses():
    idx = pd.bdate_range("2020-01-01", periods=10)
    o = pd.DataFrame({"A": [10.0] * 10, "D": [10.0, 10, 10, 8, 5] + [np.nan] * 5}, index=idx)
    c = o.copy()
    c.loc[idx[4], "D"] = 2.0  # last close before it stops trading
    f = forward_open_to_open({"open": o, "close": c}, 5)
    assert np.isclose(f.at[idx[0], "D"], 2.0 / 10.0 - 1)  # exits at the last close, not dropped
    assert f.iloc[-5:].isna().all().all()


def test_ic_is_spearman_among_valid():
    idx = pd.bdate_range("2020-01-01", periods=2)
    x = pd.DataFrame([[1, 2, 3, 4], [1, 2, 3, 4]], index=idx, dtype=float)
    y = pd.DataFrame([[10, 20, 30, 40], [40, 30, 20, 10]], index=idx, dtype=float)
    ic = xs_ic(x, y, pd.DataFrame(True, index=idx, columns=x.columns), min_names=3)
    assert np.allclose(ic, [1.0, -1.0])


def test_candidate_is_a_valid_tagged_spec(data, registry):
    sb = ExplorationSandbox(data, PLAN, "synthetic_all", registry=registry, label="t", min_names=10)
    sb.scan(["ret(h=1)"], horizons=(1,), slices=["all"])
    spec = HypothesisSpec(**sb.candidate("ret(h=1)", "bottom", 1, cost_profile="retail_etf"))
    assert spec.generated_by.startswith("exploration:t:trials=1")
    assert spec.strategy == "quantile_event" and spec.params["side"] == "bottom"


def test_ml_walk_forward_runs_inside_train(data):
    sb = ExplorationSandbox(data, PLAN, "synthetic_all", min_names=10)
    out = sb.ml_walk_forward(["ret(h=1)", "vol(n=21)", "mom(lookback=63,skip=0)"], h=1, every=5, min_train_years=2)
    assert len(out) and out["year"].max() <= 2012
    assert out["oos_ic"].mean() > 0  # learns the planted reversal out of sample


def test_exploration_candidates_get_post_discovery_criteria(data, registry, tmp_path):
    from quantlab.research.artifacts import ArtifactStore
    from quantlab.research.hypotheses import register_hypothesis
    from quantlab.research.pipeline import ResearchPipeline
    from quantlab.research.splits import register_split_plan

    register_split_plan(registry, PLAN, "t")
    pipe = ResearchPipeline(registry, data, PLAN, ArtifactStore(tmp_path / "a"), n_boot=100, n_perm=100,
                            mc_paths=100, wf_min_train=504, wf_test=252)
    sb = ExplorationSandbox(data, PLAN, "synthetic_all", registry=registry, label="t", min_names=10)
    sb.scan(["ret(h=1)"], horizons=(1,), slices=["all"])
    hid = register_hypothesis(registry, HypothesisSpec(**sb.candidate("ret(h=1)", "bottom", 1, cost_profile="retail_etf")))
    out = pipe.evaluate(hid)
    vd = out["results"]["validation_decision"]
    assert vd is not None, out["results"]["screening"]  # planted reversal passes screening (selection)
    names = {c["name"] for c in vd["results"]}
    assert {"validation_p_value_post_discovery", "walk_forward_post_discovery"} <= names


def test_default_catalogue_computes_on_synthetic(data):
    from quantlab.research.explore import DEFAULT_FEATURES
    sb = ExplorationSandbox(data, PLAN, "synthetic_all", min_names=10)
    for f in DEFAULT_FEATURES:
        if f == "log_mcap":
            continue  # needs the us_pit market-cap panel
        x = sb.feature(f)
        assert x.shape == sb.mask.shape and x.notna().any().any(), f
