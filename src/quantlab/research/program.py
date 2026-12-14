"""Research program v1 — the first ten pre-registered hypotheses (see PLAN.md §12).

These specs are committed to git *before any real data has been examined* (git history is the
timestamp). Registering them in a local registry (``quantlab research register-program v1``) hashes
them; any later edit produces a different hash and therefore a *new* hypothesis, visible in the
multiple-testing count.

Every hypothesis states how it could be false. Several were proposed by the project owner; they are
framed here so that they can be rejected.

Universes use ETFs to limit survivorship bias (ETFs that existed through the sample, with
inception dates enforced by the data itself: an ETF has no bars before it launched).
"""

from __future__ import annotations

from quantlab.research.hypotheses import HypothesisSpec, Mechanism

UNIVERSES_V1: dict[str, list[str]] = {
    "spy": ["SPY"],
    "us_index_etfs": ["SPY", "QQQ", "IWM", "DIA"],
    # the nine original Select Sector SPDRs (Dec 1998); XLRE (2015) and XLC (2018) excluded for history
    "sector_spdrs": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"],
    "multi_asset_etfs": ["SPY", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC", "VNQ"],
}
# Every universe must declare its kind (see research.data.universe_flags_from_kinds); an undeclared
# universe is treated as survivorship-biased and its results cannot be promoted.
UNIVERSE_KINDS_V1: dict[str, str] = {name: "etf" for name in UNIVERSES_V1}
MARKET_SYMBOL_V1 = "SPY"
MACRO_V1 = {"VIX": "cboe:VIX", "VIX3M": "cboe:VIX3M"}

_ZRET = "zret(h=3,vol_n=63)"


def program_v1() -> list[HypothesisSpec]:
    return [
        HypothesisSpec(
            name="H1 time-series momentum (multi-asset ETFs)",
            question="Does an asset's own 12-1 month return predict whether holding it beats holding everything?",
            statement="Holding each multi-asset ETF only while its 12-1 month return is positive beats equal-weight "
                      "buy-and-hold on a risk-adjusted, after-cost basis.",
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Documented across asset classes (Moskowitz, Ooi & Pedersen 2012); explanations include "
                      "under-reaction and slow-moving capital. Could be false if the effect decayed after publication "
                      "or is driven only by 2008.",
            family="trend", universe="multi_asset_etfs", strategy="state_position",
            params={"conditions": [["mom(lookback=252,skip=21)", ">", 0.0]], "fixed_slots": True},
            param_neighbors=[{"conditions": [["mom(lookback=189,skip=21)", ">", 0.0]], "fixed_slots": True},
                             {"conditions": [["mom(lookback=315,skip=21)", ">", 0.0]], "fixed_slots": True}],
            direction="long", holding_period=21, execution="next_close",
            primary_metric="excess_vs_buy_and_hold", cost_profile="retail_etf", instrument_type="etf",
        ),
        HypothesisSpec(
            name="H2 SPY 200-day moving-average filter",
            question="Does holding SPY only above its 200-day average improve on buy-and-hold after costs?",
            statement="SPY held only while close > SMA(200), else cash, has higher net returns than buy-and-hold.",
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Owner-proposed and widely claimed. Expected to reduce drawdowns; whether it adds return after "
                      "whipsaw costs is the question. Likely false on returns, possibly true on drawdown.",
            family="trend", universe="spy", strategy="state_position",
            params={"conditions": [["sma_ratio(n=200)", ">", 0.0]]},
            param_neighbors=[{"conditions": [["sma_ratio(n=150)", ">", 0.0]]},
                             {"conditions": [["sma_ratio(n=250)", ">", 0.0]]}],
            direction="long", holding_period=21, execution="next_close",
            primary_metric="excess_vs_buy_and_hold", cost_profile="retail_etf", instrument_type="etf",
        ),
        HypothesisSpec(
            name="H3 SPY golden/death cross (50/200)",
            question="Does the 50/200-day moving-average cross add value over buy-and-hold?",
            statement="SPY held only while SMA(50) > SMA(200) has higher net returns than buy-and-hold.",
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Owner-proposed. Few crossings per decade ⇒ small effective sample; likely INCONCLUSIVE or "
                      "subsumed by H2. Compare with H2 in reports (correlation of daily returns).",
            family="trend", universe="spy", strategy="state_position",
            params={"conditions": [["ma_cross(fast=50,slow=200)", ">", 0.0]]},
            param_neighbors=[{"conditions": [["ma_cross(fast=40,slow=200)", ">", 0.0]]},
                             {"conditions": [["ma_cross(fast=50,slow=150)", ">", 0.0]]}],
            direction="long", holding_period=21, execution="next_close",
            primary_metric="excess_vs_buy_and_hold", cost_profile="retail_etf", instrument_type="etf",
        ),
        HypothesisSpec(
            name="H4 short-term reversal in index ETFs within an uptrend",
            question="Do sharp 3-day declines in index ETFs revert when the long-term trend is up?",
            statement="After a 3-day standardized return below -2 while above SMA(200), index ETFs earn positive "
                      "net 5-day returns, beating random entries.",
            mechanism=Mechanism.LIQUIDITY,
            rationale="Short-horizon reversal as compensation for liquidity provision; conditioning on trend avoids "
                      "catching falling knives in bear markets. Could be false if it only worked pre-2010, or only "
                      "because of a few crash rebounds (outlier test).",
            family="mean_reversion", universe="us_index_etfs", strategy="threshold_event",
            params={"conditions": [[_ZRET, "<", -2.0], ["sma_ratio(n=200)", ">", 0.0]]},
            param_neighbors=[{"conditions": [[_ZRET, "<", -1.5], ["sma_ratio(n=200)", ">", 0.0]]},
                             {"conditions": [[_ZRET, "<", -2.5], ["sma_ratio(n=200)", ">", 0.0]]},
                             {"conditions": [[_ZRET, "<", -2.0], ["sma_ratio(n=150)", ">", 0.0]]}],
            direction="long", holding_period=5, execution="next_open", cost_profile="retail_etf", instrument_type="etf",
        ),
        HypothesisSpec(
            name="H5 Bollinger bands: incremental information beyond z-scored returns",
            question="Do Bollinger-band extremes predict reversal when a plain standardized-return signal is NOT firing?",
            statement="Entries where bollinger(20,2) < -1 but the 3-day z-return is above -1 (so H4-type signal "
                      "absent) earn positive net 5-day returns beating random entries.",
            mechanism=Mechanism.UNKNOWN,
            rationale="Owner asked whether Bollinger Bands matter. BB position is close to a z-score of price versus "
                      "its mean, so it may be redundant. Testing BB only where the simpler signal is silent isolates "
                      "any incremental information. Expected: none.",
            family="mean_reversion", universe="us_index_etfs", strategy="threshold_event",
            params={"conditions": [["bollinger(n=20,k=2.0)", "<", -1.0], [_ZRET, ">", -1.0]]},
            param_neighbors=[{"conditions": [["bollinger(n=20,k=2.0)", "<", -0.8], [_ZRET, ">", -1.0]]},
                             {"conditions": [["bollinger(n=15,k=2.0)", "<", -1.0], [_ZRET, ">", -1.0]]}],
            direction="long", holding_period=5, execution="next_open", cost_profile="retail_etf", instrument_type="etf",
        ),
        HypothesisSpec(
            name="H6 SPY overnight drift is tradable after costs",
            question="Is holding SPY only overnight (close→open) profitable after paying a round trip every day?",
            statement="SPY overnight-only holding earns positive net returns after daily round-trip costs.",
            mechanism=Mechanism.STRUCTURAL,
            rationale="The overnight/intraday return asymmetry is documented. With ~250 round trips a year, costs "
                      "are the crux: this tests the executability filter. Expected: gross positive, net negative.",
            family="calendar", universe="spy", strategy="segment_hold",
            params={"segment": "overnight"},
            param_neighbors=[{"segment": "overnight", "conditions": [["sma_ratio(n=200)", ">", 0.0]]}],
            direction="long", holding_period=1, execution="next_close", cost_profile="retail_etf", instrument_type="etf",
        ),
        HypothesisSpec(
            name="H7 volatility risk premium (measurement)",
            question="Does implied variance (VIX²) exceed subsequently realized SPY variance on average?",
            statement="Mean of VIX²/10⁴ minus realized variance over the next 21 sessions is positive.",
            mechanism=Mechanism.RISK_PREMIUM,
            rationale="Foundational for any option-selling idea; insurers of crash risk should be paid. Measured "
                      "only — trading it requires historical option bid/ask (paid data).",
            family="volatility", universe="spy", strategy="measurement:vrp",
            params={"horizon": 21, "implied": "VIX"},
            direction="volatility", holding_period=21, execution="next_close", data_requirements=["bars_daily", "VIX"],
            instrument_type="index",
        ),
        HypothesisSpec(
            name="H8 VIX term-structure inversion predicts higher realized volatility (measurement)",
            question="When VIX > VIX3M, is subsequent 21-day realized SPY volatility higher?",
            statement="Forward 21-day realized vol is higher on days with VIX/VIX3M > 1 than on other days.",
            mechanism=Mechanism.VOLATILITY,
            rationale="Inversion signals acute stress; useful for risk sizing even if it carries no return edge. "
                      "Few independent episodes ⇒ inference must count episodes, not days.",
            family="volatility", universe="spy", strategy="measurement:conditional_forward",
            params={"numerator": "VIX", "denominator": "VIX3M", "threshold": 1.0, "horizon": 21},
            direction="volatility", holding_period=21, execution="next_close",
            data_requirements=["bars_daily", "VIX", "VIX3M"], instrument_type="index",
        ),
        HypothesisSpec(
            name="H9 sector ETF cross-sectional momentum",
            question="Do the strongest sectors over 12-1 months outperform over the next month?",
            statement="Holding the top third of sector SPDRs by 12-1 momentum (monthly) beats random sector picks "
                      "after costs.",
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Industry momentum literature (Moskowitz & Grinblatt 1999). Only nine assets ⇒ low breadth "
                      "and power; a null result here is weak evidence either way.",
            family="cross_sectional", universe="sector_spdrs", strategy="quantile_event",
            params={"feature": "mom(lookback=252,skip=21)", "quantile": 0.34, "side": "top", "rebalance_every": 21},
            param_neighbors=[{"feature": "mom(lookback=189,skip=21)", "quantile": 0.34, "side": "top", "rebalance_every": 21},
                             {"feature": "mom(lookback=126,skip=21)", "quantile": 0.34, "side": "top", "rebalance_every": 21}],
            direction="long", holding_period=21, execution="next_close", cost_profile="retail_etf", instrument_type="etf",
        ),
        HypothesisSpec(
            name="H10 turn-of-the-month effect in SPY",
            question="Are SPY returns higher from the last trading day of a month through the third day of the next?",
            statement="Holding SPY only in the turn-of-month window earns more per day than random holding periods.",
            mechanism=Mechanism.INSTITUTIONAL,
            rationale="Attributed to month-end fund flows and payroll investment. Documented, possibly decayed. "
                      "Belongs to the calendar family, which is corrected jointly.",
            family="calendar", universe="spy", strategy="state_position",
            params={"conditions": [["turn_of_month(before=1,after=3,lead=2)", ">", 0.5]]},
            param_neighbors=[{"conditions": [["turn_of_month(before=2,after=3,lead=2)", ">", 0.5]]},
                             {"conditions": [["turn_of_month(before=1,after=2,lead=2)", ">", 0.5]]}],
            direction="long", holding_period=4, execution="next_close", cost_profile="retail_etf", instrument_type="etf",
        ),
    ]


# ---------------------------------------------------------------------------------------------
# Exploration promotions (us_small_pit). Found by `quantlab research explore --label scan1` on the
# TRAIN years only (2002-2012): 760 scan trials + 7 walk-forward model years = 767 looks. Registered
# 2026-12-10 before any 2013-2018 data was loaded for them. Train statistics are selection, not
# evidence: the pipeline adds post-discovery validation and walk-forward requirements.
EXPLORATION_TRIALS_SCAN1 = 767
US_MARKET_ID = "SHARADAR:118691"  # SPY in the Sharadar security master (market for beta/corr/rel_ret)


def _ml_features() -> list[str]:
    from quantlab.research.explore import DEFAULT_FEATURES
    return [f.replace("market=MKT", f"market={US_MARKET_ID}") for f in DEFAULT_FEATURES if f != "price"]


def program_exploration_v1() -> list[HypothesisSpec]:
    tag = f"exploration:scan1:trials={EXPLORATION_TRIALS_SCAN1}"
    q = (0.05, 0.2)
    common = dict(universe="us_small_pit", strategy="quantile_portfolio", direction="long", instrument_type="equity",
                  cost_profile="retail_smallcap", generated_by=tag, exploratory=True, family="exploration_us_small")
    rv = {"feature": "rel_volume(n=20)", "side": "top", "rebalance_every": 21}
    st = {"feature": "ret(h=5)", "side": "bottom", "rebalance_every": 5}
    ml = {"features": _ml_features(), "horizon": 21, "sample_every": 5, "rebalance_every": 21, "min_train_years": 4,
          "side": "top", "seed": 0}
    return [
        HypothesisSpec(
            name="explore_small_rel_volume_top_decile_21d",
            question="Do small caps with unusually high recent volume outperform over the next month?",
            statement="An equal-weighted portfolio of the top 10% of us_small_pit members by 20-day relative "
                      "volume, rebalanced every 21 sessions at the next open, earns a positive mean net return "
                      "per holding that beats random holdings in the same universe and period.",
            mechanism=Mechanism.BEHAVIORAL,
            rationale="High-volume return premium (Gervais, Kaniel & Mingelgrin 2001): attention raises later "
                      "demand. Strongest and most stable scan1 signal (IC t 7.7 at 21d, 11/11 years same sign); "
                      "top decile +0.25%/21d over the universe before costs.",
            params={**rv, "quantile": 0.1}, param_neighbors=[{**rv, "quantile": x} for x in q],
            holding_period=21, **common),
        HypothesisSpec(
            name="explore_small_st_reversal_bottom_decile_5d",
            question="Do last week's biggest small-cap losers outperform next week?",
            statement="An equal-weighted portfolio of the bottom 10% of us_small_pit members by 5-day return, "
                      "rebalanced every 5 sessions at the next open, earns a positive mean net return per "
                      "holding that beats random holdings in the same universe and period.",
            mechanism=Mechanism.LIQUIDITY,
            rationale="Short-term reversal as compensation for liquidity provision (Lehmann 1990; Nagel 2012). "
                      "scan1: IC t -5.1 at 5d, 10/11 years; bottom decile +0.15%/5d over the universe before "
                      "costs — likely below weekly round-trip costs, tested to measure that.",
            params={**st, "quantile": 0.1}, param_neighbors=[{**st, "quantile": x} for x in q],
            holding_period=5, **common),
        HypothesisSpec(
            name="explore_small_gbm_composite_top_decile_21d",
            question="Does a yearly-refit gradient-boosting model of 37 price/volume features pick small caps "
                     "that outperform over the next month?",
            statement="An equal-weighted portfolio of the top 10% of us_small_pit members by the prediction of a "
                      "gradient-boosted model of the 21-day forward-return rank (refit every January on earlier "
                      "data only), rebalanced every 21 sessions, earns a positive mean net return per holding "
                      "that beats random holdings in the same universe and period.",
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Combining weak cross-sectional signals (Gu, Kelly & Xiu 2020). scan1 walk-forward inside "
                      "train: out-of-sample IC 0.006-0.059 every year 2006-2012, top decile above median in 6 "
                      "of 7 years.",
            params={**ml, "quantile": 0.1}, param_neighbors=[{**ml, "quantile": x} for x in q],
            holding_period=21, **{**common, "strategy": "model_portfolio"}),
    ]


US_SMALLCAP_HEDGE_ID = "SHARADAR:118273"  # IWM (Russell 2000 ETF), the small-cap market hedge


def program_exploration_v2() -> list[HypothesisSpec]:
    """Market-hedged follow-up to H-000028 (owner request 2026-12-10). Designed AFTER H-000028's
    train and validation results were seen: its development evidence is not independent of them, and
    only the untouched 2019+ test can confirm it. Same model, features, seed and picks as H-000028;
    the book also shorts IWM equal to the long notional at every rebalance, so the claim is about the
    picks' return over the small-cap market rather than about the market's direction."""
    ml = {"features": _ml_features(), "horizon": 21, "sample_every": 5, "rebalance_every": 21, "min_train_years": 4,
          "side": "top", "seed": 0, "hedge": US_SMALLCAP_HEDGE_ID, "hedge_ratio": 1.0}
    return [
        HypothesisSpec(
            name="explore_small_gbm_composite_top_decile_21d_iwm_hedged",
            question="Do the gradient-boosting model's top-decile small caps beat the small-cap market (IWM) "
                     "over the next month, after costs, when the market's direction is hedged out?",
            statement="An equal-weighted portfolio of the top 10% of us_small_pit members by the prediction of "
                      "the H-000028 model (gradient-boosted 21-day forward-return rank of 37 price/volume "
                      "features, refit every January on earlier data only), rebalanced every 21 sessions at "
                      "the next open and short IWM equal to the long notional, earns a positive mean net "
                      "return per holding (name minus IWM over the same window, after spread, slippage and "
                      "borrow) that beats equally hedged random holdings in the same universe and period.",
            mechanism=Mechanism.BEHAVIORAL,
            rationale="H-000028 picked names that beat random holdings in train and validation (+0.55% and "
                      "+0.30% per month gross) but failed on HAC p 0.13: its daily returns carry the "
                      "small-cap market's swings (train volatility 34%, max drawdown -73% in 2007-08). Removing "
                      "that common component should leave the selection skill with far less noise. Post-hoc: "
                      "proposed after seeing H-000028's validation; confirmation rests on the untouched test.",
            family="exploration_us_small", universe="us_small_pit", instrument_type="equity",
            strategy="model_portfolio", params={**ml, "quantile": 0.1},
            param_neighbors=[{**ml, "quantile": x} for x in (0.05, 0.2)],
            direction="long_short", holding_period=21, cost_profile="retail_smallcap",
            generated_by=f"exploration:scan1:trials={EXPLORATION_TRIALS_SCAN1 + 4}:posthoc_of=H-000028",
            exploratory=True),
    ]


# ---------------------------------------------------------------------------------------------
# Insider purchases (SF2) and fundamentals (SF1), owner request 2026-12-10. Designed before any
# return was looked at (only data coverage counts). Lesson of H-000028/32: a long-only book's daily
# returns are dominated by the market, so each book is hedged with the index of its universe (SPY
# for large caps, IWM for small) and the claim is about beating that index after costs.
# SF2 starts in January 2008: the insider hypotheses use data from April 2008 (a full 63-session
# window of filings) with the project's train end, validation and untouched partition unchanged.
INSIDER_SPLIT = {"data_start": "2008-04-01", "train_end": "2012-12-31"}


def program_sharadar_fundamentals_v1() -> list[HypothesisSpec]:
    ins_lit = ("Officers and directors buying their own stock on the open market predict higher returns "
               "(Seyhun 1986; Lakonishok & Lee 2001; Jeng, Metrick & Zeckhauser 2003); purchases carry more "
               "information than sales, which are often for liquidity, and several insiders buying together "
               "carry more than one (Cohen, Malloy & Pomorski 2012 on opportunistic trades). The tradable "
               "signal is the Form 4 filing, usually within two business days of the trade.")
    small = dict(universe="us_small_pit", cost_profile="retail_smallcap",
                 hedge={"hedge": US_SMALLCAP_HEDGE_ID, "hedge_ratio": 1.0})
    large = dict(universe="us_large_pit", cost_profile="retail_largecap",
                 hedge={"hedge": US_MARKET_ID, "hedge_ratio": 1.0})

    def ins(u, name, q, st, gt):
        def par(n):
            return {"conditions": [[f"insider_buyers(n={n})", ">", gt]], "rebalance_every": 21, **u["hedge"]}
        return HypothesisSpec(
            name=name, question=q, statement=st, mechanism=Mechanism.BEHAVIORAL, rationale=ins_lit,
            family="insider", universe=u["universe"], strategy="threshold_portfolio", params=par(63),
            param_neighbors=[par(42), par(126)], direction="long_short", holding_period=21,
            cost_profile=u["cost_profile"], data_requirements=["bars_daily", "sharadar_sf2"],
            split_override=INSIDER_SPLIT)

    hedge_txt = {"us_small_pit": "IWM", "us_large_pit": "SPY"}

    def ins_statement(u, k):
        who = "at least one officer or director" if k == 1 else "at least two different officers or directors"
        return (f"An equal-weighted portfolio of {u['universe']} members where {who} made an open-market purchase "
                f"(Form 4, >= $10,000 per filing) that became public in the last 63 sessions, rebalanced every 21 "
                f"sessions at the next open and short {hedge_txt[u['universe']]} equal to the long notional, earns a "
                f"positive mean net return per holding (name minus {hedge_txt[u['universe']]}, after costs and "
                f"borrow) that beats equally hedged random holdings of {u['universe']} members.")

    fund_common = dict(family="fundamentals", universe="us_large_pit", strategy="quantile_portfolio",
                       direction="long_short", holding_period=63, cost_profile="retail_largecap",
                       data_requirements=["bars_daily", "sharadar_sf1"])

    def fund(name, q, st, mech, why, feat):
        par = {"feature": feat, "side": "top", "rebalance_every": 63, **large["hedge"]}
        return HypothesisSpec(name=name, question=q, statement=st, mechanism=mech, rationale=why,
                              params={**par, "quantile": 0.2},
                              param_neighbors=[{**par, "quantile": x} for x in (0.1, 0.3)], **fund_common)

    def fund_statement(what):
        return (f"An equal-weighted portfolio of the top 20% of us_large_pit members by {what}, using only filings "
                "known at the time, rebalanced every 63 sessions at the next open and short SPY equal to the long "
                "notional, earns a positive mean net return per holding (name minus SPY, after costs and borrow) "
                "that beats equally hedged random holdings of us_large_pit members.")

    return [
        ins(small, "insider_buys_small_any_63d",
            "Do small caps whose officers or directors recently bought shares beat the small-cap index?",
            ins_statement(small, 1), 0.5),
        ins(small, "insider_buys_small_cluster_63d",
            "Do small caps bought by two or more of their own officers or directors beat the small-cap index?",
            ins_statement(small, 2), 1.5),
        ins(large, "insider_buys_large_any_63d",
            "Do large caps whose officers or directors recently bought shares beat the S&P 500?",
            ins_statement(large, 1), 0.5),
        fund("fund_large_gross_profitability_q",
             "Do the most profitable large caps (gross profit / assets) beat the market?",
             fund_statement("gross profitability (trailing-twelve-month gross profit / total assets)"),
             Mechanism.BEHAVIORAL, "Gross profitability predicts returns as strongly as value, and the two are "
             "negatively correlated (Novy-Marx 2013); investors under-price durable profitability (quality, "
             "Asness, Frazzini & Pedersen 2019). Quarterly rebalancing of large caps keeps costs small.",
             "gross_prof"),
        fund("fund_large_earnings_yield_q",
             "Do the cheapest large caps by earnings yield beat the market?",
             fund_statement("earnings yield (trailing-twelve-month net income / market cap)"),
             Mechanism.RISK_PREMIUM, "Value premium (Basu 1977; Fama & French 1992): cheap stocks have earned "
             "more, as compensation for distress risk or from over-extrapolation of past growth. Known to have "
             "been weak since 2007, which this test should reflect.", "earn_yield"),
        fund("fund_large_quality_value_q",
             "Do large caps that are both profitable and cheap beat the market?",
             fund_statement("the average of their gross-profitability and earnings-yield percentile ranks"),
             Mechanism.BEHAVIORAL, "Profitability and value hedge each other (Novy-Marx 2013): combining them "
             "gave a steadier premium than either alone.", "quality_value"),
    ]


# ---------------------------------------------------------------------------------------------
# Value track and accounting signals (owner request 2026-12-11; protocol docs/VALUE_PROTOCOL.md).
# Registered before any return was computed. Value ideas are flagged as informed by H-000037.
def program_value_accounting_v1() -> list[HypothesisSpec]:
    hedge = {"hedge": US_MARKET_ID, "hedge_ratio": 1.0}
    common = dict(universe="us_large_pit", direction="long_short", cost_profile="retail_largecap",
                  data_requirements=["bars_daily", "sharadar_sf1"])
    value_tag = "value_track:pre2013_literature:informed_by=H-000037"
    vm = {"feature": "value_momentum", "side": "top", "rebalance_every": 21, **hedge}

    def pio(f):
        return {"conditions": [["bm_rank_large", ">", 0.8], ["piotroski", ">", f]], "rebalance_every": 63, **hedge}

    def acc(feat):
        return {"feature": feat, "side": "bottom", "rebalance_every": 63, **hedge}

    def acc_statement(what):
        return (f"An equal-weighted portfolio of the bottom 20% of us_large_pit members by {what}, using only "
                "information known at the time, rebalanced every 63 sessions at the next open and short SPY "
                "equal to the long notional, earns a positive mean net return per holding (name minus SPY, after "
                "costs and borrow) that beats equally hedged random holdings of us_large_pit members.")

    return [
        HypothesisSpec(
            name="value_large_value_momentum_21d",
            question="Do large caps that are both cheap (book-to-market) and rising (12-1 month momentum) beat the "
                     "market?",
            statement="An equal-weighted portfolio of the top 20% of us_large_pit members by the average of their "
                      "book-to-market and 12-1 month momentum percentile ranks, rebalanced every 21 sessions at the "
                      "next open and short SPY equal to the long notional, earns a positive mean net return per "
                      "holding (name minus SPY, after costs and borrow) that beats equally hedged random holdings of "
                      "us_large_pit members.",
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Value and momentum are each rewarded and negatively correlated, so a combined rank avoids "
                      "cheap stocks that are still falling (Asness 1997; Asness, Moskowitz & Pedersen 2013, data "
                      "to 2011). 50/50 weights as in the paper; monthly rebalancing because momentum decays.",
            family="value", strategy="quantile_portfolio", params={**vm, "quantile": 0.2},
            param_neighbors=[{**vm, "quantile": x} for x in (0.1, 0.3)], holding_period=21,
            generated_by=value_tag, **common),
        HypothesisSpec(
            name="value_large_piotroski_fscore_63d",
            question="Among the cheapest large caps, do the financially strongest (Piotroski F-score 8-9) beat the "
                     "market?",
            statement="An equal-weighted portfolio of us_large_pit members in the cheapest fifth by book-to-market "
                      "(among the 1,000 largest stocks) with a Piotroski F-score of 8 or 9, rebalanced every 63 "
                      "sessions at the next open and short SPY equal to the long notional, earns a positive mean net "
                      "return per holding (name minus SPY, after costs and borrow) that beats equally hedged random "
                      "holdings of us_large_pit members.",
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Piotroski (2000): within high book-to-market stocks, nine simple accounting signals separate "
                      "improving firms from value traps; high-score firms beat low-score ones. Score cut-off (8-9) "
                      "and the cheapest-fifth screen are the paper's. Thin: 4-24 names at a time.",
            family="value", strategy="threshold_portfolio", params=pio(7.5),
            param_neighbors=[pio(6.5), pio(8.5)], holding_period=63, generated_by=value_tag, **common),
        HypothesisSpec(
            name="acct_large_low_issuance_63d",
            question="Do large caps that bought back shares (low net issuance) beat the market?",
            statement=acc_statement("composite share issuance over the last 252 sessions (market-cap growth minus "
                                    "total return; buybacks lowest)"),
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Firms issue shares when overvalued and buy back when undervalued; markets under-react "
                      "(Ikenberry, Lakonishok & Vermaelen 1995; Daniel & Titman 2006; Pontiff & Woodgate 2008).",
            family="accounting", strategy="quantile_portfolio", params={**acc("issuance(n=252)"), "quantile": 0.2},
            param_neighbors=[{**acc("issuance(n=252)"), "quantile": x} for x in (0.1, 0.3)], holding_period=63,
            **common),
        HypothesisSpec(
            name="acct_large_low_asset_growth_63d",
            question="Do large caps that grew their assets least beat the market?",
            statement=acc_statement("year-over-year total asset growth from the latest filing"),
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Fast-growing firms (acquisitions, capex, issuance) subsequently under-perform and slow growers "
                      "out-perform (Cooper, Gulen & Schill 2008); consistent with over-extrapolation of growth and "
                      "with investment-based asset pricing.",
            family="accounting", strategy="quantile_portfolio", params={**acc("asset_growth"), "quantile": 0.2},
            param_neighbors=[{**acc("asset_growth"), "quantile": x} for x in (0.1, 0.3)], holding_period=63,
            **common),
        HypothesisSpec(
            name="acct_large_low_accruals_63d",
            question="Do large caps whose earnings are backed by cash (low accruals) beat the market?",
            statement=acc_statement("accruals: (net income - operating cash flow) / average assets"),
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Earnings made of accruals are less persistent than cash earnings, and investors fail to "
                      "tell them apart (Sloan 1996; cash-flow measure per Hribar & Collins 2002).",
            family="accounting", strategy="quantile_portfolio", params={**acc("accruals"), "quantile": 0.2},
            param_neighbors=[{**acc("accruals"), "quantile": x} for x in (0.1, 0.3)], holding_period=63,
            **common),
    ]


# Program 7 (2026-12-12): small-cap versions of the two large-cap accounting signals that came closest
# (H-000040 Piotroski, p 0.06; H-000043 accruals, p 0.052). The original papers found both effects
# strongest in small firms (Piotroski 2000: small, low-volume, low-coverage firms; Sloan 1996 and
# Fama-French 2008: accruals across sizes, strongest in small). Same pre-2013 parameters as the large-cap
# versions; universe us_small_pit, IWM hedge, small-cap costs. Informed by the large-cap results: flagged.
def program_smallcap_accounting_v1() -> list[HypothesisSpec]:
    hedge = {"hedge": US_SMALLCAP_HEDGE_ID, "hedge_ratio": 1.0}
    common = dict(universe="us_small_pit", direction="long_short", cost_profile="retail_smallcap",
                  data_requirements=["bars_daily", "sharadar_sf1"], holding_period=63)

    def pio(f):
        return {"conditions": [["bm_rank_small", ">", 0.8], ["piotroski", ">", f]], "rebalance_every": 63, **hedge}

    acc = {"feature": "accruals", "side": "bottom", "rebalance_every": 63, **hedge}
    return [
        HypothesisSpec(
            name="value_small_piotroski_fscore_63d",
            question="Among the cheapest small caps, do the financially strongest (Piotroski F-score 8-9) beat the "
                     "small-cap market?",
            statement="An equal-weighted portfolio of us_small_pit members in the cheapest fifth by book-to-market "
                      "(among stocks ranked 1,001-3,000 by market cap) with a Piotroski F-score of 8 or 9, "
                      "rebalanced every 63 sessions at the next open and short IWM equal to the long notional, earns "
                      "a positive mean net return per holding (name minus IWM, after costs and borrow) that beats "
                      "equally hedged random holdings of us_small_pit members.",
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Piotroski (2000): within high book-to-market stocks, nine accounting signals separate "
                      "improving firms from value traps, and the effect is concentrated in small, thinly traded, "
                      "little-followed firms where information is slower to be priced. Paper's cut-off (8-9) and "
                      "cheapest-fifth screen. Thin: median ~10 names, at times 1-2.",
            family="value", strategy="threshold_portfolio", params=pio(7.5),
            param_neighbors=[pio(6.5), pio(8.5)],
            generated_by="value_track:pre2013_literature:informed_by=H-000040", **common),
        HypothesisSpec(
            name="acct_small_low_accruals_63d",
            question="Do small caps whose earnings are backed by cash (low accruals) beat the small-cap market?",
            statement="An equal-weighted portfolio of the bottom 20% of us_small_pit members by accruals ((net income "
                      "- operating cash flow) / average assets, latest filing known), rebalanced every 63 sessions at "
                      "the next open and short IWM equal to the long notional, earns a positive mean net return per "
                      "holding (name minus IWM, after costs and borrow) that beats equally hedged random holdings of "
                      "us_small_pit members.",
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Accrual earnings are less persistent than cash earnings and investors fail to tell them "
                      "apart (Sloan 1996; Hribar & Collins 2002); the effect is larger among small firms with less "
                      "analyst and institutional attention (Fama & French 2008).",
            family="accounting", strategy="quantile_portfolio", params={**acc, "quantile": 0.2},
            param_neighbors=[{**acc, "quantile": x} for x in (0.1, 0.3)],
            generated_by="value_track:pre2013_literature:informed_by=H-000043", **common),
    ]


# Program 8 (2026-12-12, owner request): a Buffett-style composite. Frazzini, Kabiller & Pedersen
# ("Buffett's Alpha", NBER 2013, data to 2011) explain Berkshire's returns by cheap, high-quality, low-risk
# stocks plus cheap leverage. Ingredients are pre-2013 (value; gross profitability, Novy-Marx 2010/13;
# betting-against-beta, Frazzini & Pedersen 2010/14). Annual rebalancing reflects Buffett's long holding.
# Hedge ratio 0.7 = the median beta (0.68) of the top-fifth book in a counts-only check, before returns,
# so the book is roughly market-neutral as in the paper. Informed by H-000036/H-000038: flagged.
def program_buffett_v1() -> list[HypothesisSpec]:
    bf = {"feature": f"buffett_rank(n=252,market={US_MARKET_ID})", "side": "top", "rebalance_every": 252,
          "hedge": US_MARKET_ID, "hedge_ratio": 0.7}
    return [HypothesisSpec(
        name="value_large_buffett_composite_252d",
        question="Do large caps that are low-risk, highly profitable and cheap at once (the traits that explain "
                 "Buffett's record) beat the market, held a year at a time?",
        statement="An equal-weighted portfolio of the top 20% of us_large_pit members by the average of their "
                  "percentile ranks of low 252-session beta, gross profitability and book-to-market, rebalanced "
                  "every 252 sessions at the next open and short SPY equal to 0.7 x the long notional, earns a "
                  "positive mean net return per holding (name minus 0.7 x SPY, after costs and borrow) that beats "
                  "equally hedged random holdings of us_large_pit members.",
        mechanism=Mechanism.BEHAVIORAL,
        rationale="Buffett's Alpha (Frazzini, Kabiller & Pedersen; data to 2011): Berkshire's returns load on "
                  "value, quality and betting-against-beta, levered ~1.6x. Leverage is not replicable at retail "
                  "cost, so this tests the stock-selection part, market-neutral. Equal weights across the three "
                  "traits (no fitting); top fifth and annual holding fixed in advance.",
        family="value", strategy="quantile_portfolio", params={**bf, "quantile": 0.2},
        param_neighbors=[{**bf, "quantile": x} for x in (0.1, 0.3)], holding_period=252,
        universe="us_large_pit", direction="long_short", cost_profile="retail_largecap",
        data_requirements=["bars_daily", "sharadar_sf1"],
        generated_by="value_track:pre2013_literature:informed_by=H-000038")]


# Program 9 (2026-12-12, owner request): intraday momentum on minute bars (Tiingo IEX, 2017 onwards).
# Only 2017-2018 is development data (2019+ is the project's untouched partition), so this hypothesis carries
# its own split: train 2017, validation 2018. Low power is stated in advance: if the published effect
# (Sharpe ~1 a year, gross) were real here, a one-year train would reach p < 0.05 only about a quarter of
# the time, and costs (retail_etf, ~6 bps a round trip, every day) exceed the paper's gross daily edge.
INTRADAY_SPLIT = {"data_start": "2017-01-03", "train_end": "2017-12-29"}


def program_intraday_v1() -> list[HypothesisSpec]:
    def iw(w):
        return {"signal_minutes": w, "trade_minutes": 30}

    return [HypothesisSpec(
        name="intraday_momentum_etfs_last30",
        question="Does the first half hour of the day (including the overnight move) predict the last half hour "
                 "in SPY, QQQ and IWM, enough to trade after costs?",
        statement="Trading SPY, QQQ and IWM each session from 30 minutes before the close to the close, long when "
                  "the return from the previous close to 30 minutes after the open is positive and short when it "
                  "is negative (equal slots, retail_etf costs per round trip), earns a positive mean daily net "
                  "return.",
        mechanism=Mechanism.STRUCTURAL,
        rationale="Gao, Han, Li & Zhou (2018, JFE; sample 1993-2013): the first half-hour return of SPY predicts "
                  "its last half-hour return, out of sample, stronger on volatile days; also in other index ETFs. "
                  "Explained by late-informed traders and by end-of-day rebalancing (option hedgers, leveraged "
                  "ETFs) that moves with the day's direction. Paper's windows; neighbours change the signal "
                  "window to 15 and 60 minutes. Expected: underpowered on one train year; costs likely exceed "
                  "the gross edge.",
        family="intraday", universe="intraday_etfs", strategy="intraday_window", params=iw(30),
        param_neighbors=[iw(15), iw(60)], direction="long_short", holding_period=1, execution="next_close",
        cost_profile="retail_etf", instrument_type="etf", split_override=INTRADAY_SPLIT,
        data_requirements=["bars_daily", "bars_intraday"])]


# Program 10 (2026-12-14, owner decision): every stock-picking hypothesis first tested on large caps or
# the S&P 500, re-run on small caps (us_small_pit, ranks 1,001-3,000) with the same rules, small-cap
# costs and, where hedged, IWM instead of SPY. This is a replication across universes chosen after the
# large-cap results were known: each is tagged ``small_cap_replication:of=<id>`` and counts as a trial
# (the deflated-Sharpe test uses every registered hypothesis). Not ported: ETF and intraday hypotheses
# (no stock universe), and those that already have small-cap twins (H-000033/35 insider, H-000040/44
# Piotroski, H-000043/45 accruals).
SMALL_BUFFETT_HEDGE = 0.7  # median 252-day beta to IWM of the small-cap top-fifth book: 0.68 (counts-only check)


def _to_small(spec: HypothesisSpec, of: str) -> HypothesisSpec:
    def swap(d):
        d = dict(d)
        if "hedge" in d:
            d["hedge"] = US_SMALLCAP_HEDGE_ID
        if str(d.get("feature", "")).startswith("buffett_rank"):
            d["feature"] = f"buffett_rank(n=252,market={US_SMALLCAP_HEDGE_ID},lo=1001,hi=3000)"
            d["hedge_ratio"] = SMALL_BUFFETT_HEDGE
        return d

    def text(t):
        return (t.replace("us_large_pit", "us_small_pit").replace("sp500_pit", "us_small_pit")
                .replace("large caps", "small caps").replace("Large caps", "Small caps")
                .replace("short SPY", "short IWM").replace("minus SPY", "minus IWM")
                .replace("0.7 x SPY", f"{SMALL_BUFFETT_HEDGE} x IWM").replace("SPY", "IWM"))

    name = spec.name.replace("_large_", "_small_") if not spec.name.startswith("congress") else spec.name
    if name == spec.name:
        name = f"small_{spec.name}" if not spec.name.startswith("[gen:") else spec.name.replace("[gen:", "[small:gen:")
    return spec.model_copy(update=dict(
        name=name, question=text(spec.question), statement=text(spec.statement), universe="us_small_pit",
        cost_profile="retail_smallcap", params=swap(spec.params),
        param_neighbors=[swap(n) for n in spec.param_neighbors],
        generated_by=f"small_cap_replication:of={of}"))


def program_small_replication_v1() -> list[HypothesisSpec]:
    from quantlab.research.generator import generate

    out = []
    for template, first in (("kotegawa_ma_deviation", 11), ("earnings_reaction_drift", 20)):
        for k, sp in enumerate(generate(template, "sp500_pit")):
            out.append(_to_small(sp, f"H-{first + k:06d}"))
    for k, sp in enumerate(program_congress_v1()):
        out.append(_to_small(sp, f"H-{29 + k:06d}"))
    fund = {sp.name: sp for sp in program_sharadar_fundamentals_v1()}
    for nm, of in (("fund_large_gross_profitability_q", 36), ("fund_large_earnings_yield_q", 37),
                   ("fund_large_quality_value_q", 38)):
        out.append(_to_small(fund[nm], f"H-{of:06d}"))
    va = {sp.name: sp for sp in program_value_accounting_v1()}
    for nm, of in (("value_large_value_momentum_21d", 39), ("acct_large_low_issuance_63d", 41),
                   ("acct_large_low_asset_growth_63d", 42)):
        out.append(_to_small(va[nm], f"H-{of:06d}"))
    out.append(_to_small(program_buffett_v1()[0], "H-000046"))
    return out


# Program 10b (2026-12-14): ideas research places in small and tiny stocks, chosen before any small-cap
# or microcap result of these signals. Attention (13F holders, SF3A) starts 2013-06-30, so those two carry
# their own split inside the development window (train to 2016, validation 2017-18), like the House trades.
# Microcaps (us_micro_pit: the 3,000 largest stocks below the top 3,000 with price >= $3, ADV >= $200k,
# cap >= $20M) use retail_microcap costs (~1.5% a round trip), fixed before any microcap return.
ATTENTION_SPLIT = {"data_start": "2013-08-15", "train_end": "2016-12-30"}


def program_small_new_v1() -> list[HypothesisSpec]:
    hedge = {"hedge": US_SMALLCAP_HEDGE_ID, "hedge_ratio": 1.0}
    att = dict(universe="us_small_pit", direction="long_short", cost_profile="retail_smallcap",
               family="attention", split_override=ATTENTION_SPLIT, mechanism=Mechanism.BEHAVIORAL,
               data_requirements=["bars_daily", "sharadar_sf3a"])
    neg = {"feature": "inst_holders_rank(lo=1001,hi=3000)", "side": "bottom", "rebalance_every": 63, **hedge}
    hls = {"feature": "mom_neglected(lookback=126,skip=21,lo=1001,hi=3000)", "side": "top",
           "rebalance_every": 126, **hedge}
    micro = dict(universe="us_micro_pit", cost_profile="retail_microcap",
                 generated_by="small_cap_program:microcap")

    def ins(n):
        return {"conditions": [[f"insider_buyers(n={n})", ">", 0.5]], "rebalance_every": 21, **hedge}

    return [
        HypothesisSpec(
            name="attention_small_neglected_63d",
            question="Do small caps held by the fewest institutions (neglected stocks) beat the small-cap market?",
            statement="An equal-weighted portfolio of the bottom 20% of us_small_pit members by the number of 13F "
                      "institutions holding them (known 45 days after quarter end), rebalanced every 63 sessions "
                      "at the next open and short IWM equal to the long notional, earns a positive mean net return "
                      "per holding that beats equally hedged random holdings of us_small_pit members.",
            rationale="Neglected-firm effect (Arbel, Carvell & Strebel 1983; Arbel & Strebel 1982): stocks few "
                      "institutions follow are priced with less information and earn a premium beyond size. "
                      "13F data start in 2013, so train is 2013-2016 only. Holder counts are correlated with size "
                      "even within small caps; a pass could be a size effect.",
            strategy="quantile_portfolio", params={**neg, "quantile": 0.2},
            param_neighbors=[{**neg, "quantile": x} for x in (0.1, 0.3)], holding_period=63,
            generated_by="small_cap_program:attention", **att),
        HypothesisSpec(
            name="attention_small_momentum_neglected_126d",
            question="Among neglected small caps, do recent winners keep winning?",
            statement="An equal-weighted portfolio of the top 20% by 6-1 month momentum among us_small_pit members "
                      "in the bottom third by 13F holder count, rebalanced every 126 sessions at the next open and "
                      "short IWM equal to the long notional, earns a positive mean net return per holding that "
                      "beats equally hedged random holdings of us_small_pit members.",
            rationale="Hong, Lim & Stein (2000): news travels slowly where few follow a stock, so momentum is "
                      "strongest among low-coverage firms; 6-month formation and holding as in the paper, skipping "
                      "the latest month to avoid short-term reversal. Train is 2013-2016 only.",
            strategy="quantile_portfolio", params={**hls, "quantile": 0.2},
            param_neighbors=[{**hls, "quantile": x} for x in (0.1, 0.3)], holding_period=126,
            generated_by="small_cap_program:attention", **att),
        HypothesisSpec(
            name="micro_earnings_reaction_drift_63d",
            question="After a strongly positive earnings reaction, do microcaps keep drifting up for three months?",
            statement="Entries in us_micro_pit members on the session after an earnings reaction with earn_z(vol_n="
                      "63) > 1.0, held 63 sessions, earn positive net returns (retail_microcap costs) beating random "
                      "entries in us_micro_pit members.",
            mechanism=Mechanism.BEHAVIORAL,
            rationale="Post-earnings-announcement drift is largest in the smallest, least-followed stocks (Bernard "
                      "& Thomas 1989; Chordia et al. 2009 find it concentrated where trading costs are highest). The "
                      "S&P 500 version's parameters; the question is whether it survives microcap costs.",
            family="event_drift", strategy="threshold_event",
            params={"conditions": [["earn_z(vol_n=63)", ">", 1.0]]},
            param_neighbors=[{"conditions": [["earn_z(vol_n=63)", ">", 1.5]]}], direction="long", holding_period=63,
            execution="next_open", data_requirements=["bars_daily", "earnings_events"], **micro),
        HypothesisSpec(
            name="micro_insider_buys_63d",
            question="Do microcaps that officers or directors recently bought beat the small-cap market?",
            statement="An equal-weighted portfolio of us_micro_pit members with at least one officer or director "
                      "open-market purchase (Form 4, >= $10k) in the last 63 sessions, rebalanced every 21 sessions "
                      "at the next open and short IWM equal to the long notional, earns a positive mean net return "
                      "per holding (retail_microcap costs) that beats equally hedged random holdings of us_micro_pit "
                      "members.",
            mechanism=Mechanism.INSTITUTIONAL,
            rationale="Insider purchases predict returns mostly in small firms (Lakonishok & Lee 2001; Jeng, "
                      "Metrick & Zeckhauser 2003). Same rule as H-000033 (small caps), one size bucket down.",
            family="insider", strategy="threshold_portfolio", params=ins(63),
            param_neighbors=[ins(42), ins(126)], direction="long_short", holding_period=21,
            split_override=INSIDER_SPLIT, data_requirements=["bars_daily", "sharadar_sf2"], **micro),
    ]


# ---------------------------------------------------------------------------------------------
# House of Representatives purchase disclosures (owner proposal, 2026-12; data: DATA_GAPS.md G9).
# Disclosures start in 2014, after the project's train_end, so these hypotheses carry their own split
# inside the development window (owner decision 2026-12-10): train 2014-2016, validation 2017-2018;
# the untouched partition (2019+) is the project's and does not move.
CONGRESS_SPLIT = {"data_start": "2014-01-02", "train_end": "2016-12-30"}


def program_congress_v1() -> list[HypothesisSpec]:
    common = dict(universe="us_large_pit", strategy="threshold_portfolio", direction="long", instrument_type="equity",
                  cost_profile="retail_largecap", family="congress", holding_period=5,
                  split_override=CONGRESS_SPLIT, mechanism=Mechanism.INSTITUTIONAL,
                  data_requirements=["bars_daily", "congress_trades"])

    def cond(n, large=0, gt=0.5):
        return {"conditions": [[f"congress_buys(n={n},large={large})", ">", gt]], "rebalance_every": 5}

    lit = ("Members of Congress may trade on policy information (Ziobrowski et al. 2004, 2011 found abnormal "
           "returns before 2002; Eggers & Hainmueller 2013 found none 2004-2008; the 2012 STOCK Act made "
           "trades public within 45 days). The tradable signal is the public filing, weeks after the trade.")
    return [
        HypothesisSpec(
            name="congress_house_buys_21d",
            question="Do large caps that House members disclosed buying in the last month beat other large caps?",
            statement="An equal-weighted portfolio of us_large_pit members with at least one House purchase "
                      "disclosure made public in the last 21 sessions, rebalanced every 5 sessions at the next "
                      "open, earns a positive mean net return per holding that beats random holdings of "
                      "us_large_pit members over the same periods.",
            rationale=lit, params=cond(21), param_neighbors=[cond(10), cond(42)], **common),
        HypothesisSpec(
            name="congress_house_large_buys_21d",
            question="Do larger disclosed purchases ($15,001+) carry more information?",
            statement="As congress_house_buys_21d, counting only purchases whose disclosed range starts at "
                      "$15,001 or more.",
            rationale=lit + " Larger positions should reflect more conviction than the common $1,001-$15,000 "
                            "range.",
            params=cond(21, 1), param_neighbors=[cond(10, 1), cond(42, 1)], **common),
        HypothesisSpec(
            name="congress_house_cluster_buys_63d",
            question="Do stocks bought in two or more disclosures within three months beat other large caps?",
            statement="An equal-weighted portfolio of us_large_pit members with at least two House purchase "
                      "disclosures made public in the last 63 sessions, rebalanced every 5 sessions, earns a "
                      "positive mean net return per holding that beats random us_large_pit holdings.",
            rationale=lit + " Repeated or multi-member buying is a stronger signal than one disclosure "
                            "(cf. insider-purchase clusters).",
            params=cond(63, 0, 1.5), param_neighbors=[cond(63, 0, 2.5), cond(42, 0, 1.5)], **common),
    ]


PROGRAMS = {"v1": program_v1, "exploration_v1": program_exploration_v1, "congress_v1": program_congress_v1,
            "exploration_v2": program_exploration_v2, "sharadar_fundamentals_v1": program_sharadar_fundamentals_v1,
            "value_accounting_v1": program_value_accounting_v1,
            "smallcap_accounting_v1": program_smallcap_accounting_v1,
            "buffett_v1": program_buffett_v1, "intraday_v1": program_intraday_v1,
            "small_replication_v1": program_small_replication_v1,
            "small_new_v1": program_small_new_v1}
