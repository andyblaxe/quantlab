"""The reusable feature library (all trailing-window, point-in-time).

Price-based features use the forward-adjusted panel (``close``/``open``/``high``/``low``), whose
ratios are PIT-safe. Level-sensitive features (price filters, dollar volume) use raw fields.

Naming: ``family(param=value,...)`` e.g. ``sma_ratio(n=200)``; see :func:`quantlab.features.base.get_feature`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.calendar import get_calendar
from quantlab.features.base import Panel, feature_family, get_feature

ANN = 252


def _logret(p: Panel) -> pd.DataFrame:
    return np.log1p(p["ret"])


def _sma(x: pd.DataFrame, n: int) -> pd.DataFrame:
    return x.rolling(n, min_periods=n).mean()


def _wilder(x: pd.DataFrame, n: int) -> pd.DataFrame:
    # Recursive smoothing; adjust=False makes each value depend only on the past.
    return x.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


# ---------------------------------------------------------------------------------------------
# Returns and momentum
# ---------------------------------------------------------------------------------------------
@feature_family("ret", defaults={"h": 1}, lookback=lambda q: q["h"], category="returns",
                description="h-session total return (close to close).")
def _ret(h):
    return lambda p: p["close"] / p["close"].shift(h) - 1.0


@feature_family("mom", defaults={"lookback": 252, "skip": 21}, lookback=lambda q: q["lookback"],
                category="momentum", description="Return from t-lookback to t-skip (classic 12-1 momentum by default).")
def _mom(lookback, skip):
    return lambda p: p["close"].shift(skip) / p["close"].shift(lookback) - 1.0


@feature_family("vol", defaults={"n": 21}, lookback=lambda q: q["n"], category="volatility",
                description="Annualised realised volatility of daily log returns over n sessions.")
def _vol(n):
    return lambda p: _logret(p).rolling(n, min_periods=n).std() * np.sqrt(ANN)


@feature_family("zret", defaults={"h": 1, "vol_n": 63}, lookback=lambda q: q["h"] + q["vol_n"],
                category="returns",
                description="h-session log return divided by the volatility measured *before* the move "
                            "(window ending at t-h), scaled by sqrt(h).")
def _zret(h, vol_n):
    def f(p):
        lr = _logret(p)
        move = lr.rolling(h, min_periods=h).sum()
        sd = lr.rolling(vol_n, min_periods=vol_n).std().shift(h)
        return move / (sd * np.sqrt(h))
    return f


@feature_family("vol_adj_mom", defaults={"lookback": 252, "skip": 21, "vol_n": 63},
                lookback=lambda q: q["lookback"] + 1, category="momentum",
                description="Momentum divided by trailing annualised volatility.")
def _vol_adj_mom(lookback, skip, vol_n):
    def f(p):
        m = p["close"].shift(skip) / p["close"].shift(lookback) - 1.0
        v = _logret(p).rolling(vol_n, min_periods=vol_n).std() * np.sqrt(ANN)
        return m / v
    return f


@feature_family("overnight_ret", defaults={}, lookback=lambda q: 1, category="intraday",
                description="Open / previous close - 1 (adjusted; dividends/splits accounted for).",
                inputs=("open", "close"))
def _overnight():
    return lambda p: p["open"] / p["close"].shift(1) - 1.0


@feature_family("intraday_ret", defaults={}, lookback=lambda q: 0, category="intraday",
                description="Close / open - 1 for the same session.", inputs=("open", "close"))
def _intraday():
    return lambda p: p["close"] / p["open"] - 1.0


# ---------------------------------------------------------------------------------------------
# Trend / moving averages / oscillators
# ---------------------------------------------------------------------------------------------
@feature_family("sma_ratio", defaults={"n": 50}, lookback=lambda q: q["n"], category="trend",
                description="Close / SMA(n) - 1.")
def _sma_ratio(n):
    return lambda p: p["close"] / _sma(p["close"], n) - 1.0


@feature_family("sma_slope", defaults={"n": 50, "k": 5}, lookback=lambda q: q["n"] + q["k"], category="trend",
                description="SMA(n)_t / SMA(n)_{t-k} - 1: direction of the moving average.")
def _sma_slope(n, k):
    return lambda p: _sma(p["close"], n) / _sma(p["close"], n).shift(k) - 1.0


@feature_family("ma_cross", defaults={"fast": 50, "slow": 200}, lookback=lambda q: q["slow"], category="trend",
                description="SMA(fast) / SMA(slow) - 1 (>0 ⇔ 'golden cross' state).")
def _ma_cross(fast, slow):
    return lambda p: _sma(p["close"], fast) / _sma(p["close"], slow) - 1.0


@feature_family("bollinger", defaults={"n": 20, "k": 2.0}, lookback=lambda q: q["n"], category="mean_reversion",
                description="(Close - SMA(n)) / (k * rolling std(n)); ±1 = on the bands.")
def _bollinger(n, k):
    def f(p):
        c = p["close"]
        return (c - _sma(c, n)) / (k * c.rolling(n, min_periods=n).std())
    return f


@feature_family("rsi", defaults={"n": 14}, lookback=lambda q: q["n"] + 1, category="mean_reversion",
                description="Wilder RSI (0-100).")
def _rsi(n):
    def f(p):
        d = p["close"].diff()
        up = _wilder(d.clip(lower=0), n)
        dn = _wilder((-d).clip(lower=0), n)
        rs = up / dn
        return 100 - 100 / (1 + rs)
    return f


@feature_family("atr_pct", defaults={"n": 14}, lookback=lambda q: q["n"] + 1, category="volatility",
                description="Wilder ATR as a fraction of close.", inputs=("high", "low", "close"))
def _atr(n):
    def f(p):
        pc = p["close"].shift(1)
        tr = np.maximum(np.maximum(p["high"] - p["low"], (p["high"] - pc).abs()), (p["low"] - pc).abs())
        return _wilder(tr, n) / p["close"]
    return f


@feature_family("drawdown", defaults={"n": 252}, lookback=lambda q: q["n"], category="trend",
                description="Close / rolling max close over n sessions - 1.")
def _drawdown(n):
    return lambda p: p["close"] / p["close"].rolling(n, min_periods=1).max() - 1.0


@feature_family("breakout", defaults={"n": 55}, lookback=lambda q: q["n"] + 1, category="trend",
                description="Close / highest high of the *previous* n sessions - 1 (>0 = breakout).",
                inputs=("high", "close"))
def _breakout(n):
    return lambda p: p["close"] / p["high"].rolling(n, min_periods=n).max().shift(1) - 1.0


# ---------------------------------------------------------------------------------------------
# Volume / liquidity
# ---------------------------------------------------------------------------------------------
@feature_family("rel_volume", defaults={"n": 20}, lookback=lambda q: q["n"] + 1, category="volume",
                description="Volume / mean volume of the previous n sessions (split-adjusted).", inputs=("volume",))
def _rel_volume(n):
    return lambda p: p["volume"] / p["volume"].rolling(n, min_periods=n).mean().shift(1)


@feature_family("adv_dollar", defaults={"n": 20}, lookback=lambda q: q["n"], category="liquidity",
                description="Average raw dollar volume over n sessions (liquidity / capacity filter).",
                inputs=("raw_close", "raw_volume"))
def _adv_dollar(n):
    return lambda p: p["dollar_volume"].rolling(n, min_periods=n).mean()


@feature_family("price", defaults={}, lookback=lambda q: 0, category="liquidity",
                description="Raw (as-traded) close, for price filters.", inputs=("raw_close",))
def _price():
    return lambda p: p["raw_close"].copy()


# ---------------------------------------------------------------------------------------------
# Relative / market features
# ---------------------------------------------------------------------------------------------
@feature_family("beta", defaults={"n": 63, "market": "SPY"}, lookback=lambda q: q["n"], category="market",
                description="Rolling OLS beta of daily returns to the market symbol.")
def _beta(n, market):
    def f(p):
        r = p["ret"]
        m = r[market]
        cov = r.rolling(n, min_periods=n).cov(m)
        var = m.rolling(n, min_periods=n).var()
        return cov.div(var, axis=0)
    return f


@feature_family("corr", defaults={"n": 63, "market": "SPY"}, lookback=lambda q: q["n"], category="market",
                description="Rolling correlation of daily returns with the market symbol.")
def _corr(n, market):
    return lambda p: p["ret"].rolling(n, min_periods=n).corr(p["ret"][market])


@feature_family("rel_ret", defaults={"h": 21, "market": "SPY"}, lookback=lambda q: q["h"], category="relative",
                description="h-session return minus the market's h-session return.")
def _rel_ret(h, market):
    def f(p):
        r = p["close"] / p["close"].shift(h) - 1.0
        return r.sub(r[market], axis=0)
    return f


@feature_family("breadth", defaults={"n": 50}, lookback=lambda q: q["n"], category="market",
                description="Fraction of the panel's symbols above their SMA(n) (same value in every column).")
def _breadth(n):
    def f(p):
        c = p["close"]
        above = (c > _sma(c, n)).where(_sma(c, n).notna())
        frac = above.mean(axis=1, skipna=True)
        return pd.DataFrame(np.repeat(frac.to_numpy()[:, None], c.shape[1], axis=1), index=c.index, columns=c.columns)
    return f


@feature_family("xs_rank_mom", defaults={"lookback": 252, "skip": 21}, lookback=lambda q: q["lookback"],
                category="cross_sectional",
                description="Cross-sectional percentile rank (0-1) of momentum on each date.")
def _xs_rank_mom(lookback, skip):
    def f(p):
        m = p["close"].shift(skip) / p["close"].shift(lookback) - 1.0
        return m.rank(axis=1, pct=True)
    return f


# ---------------------------------------------------------------------------------------------
# Calendar features (known in advance, from the exchange calendar)
# ---------------------------------------------------------------------------------------------
@feature_family("turn_of_month", defaults={"before": 1, "after": 3, "lead": 1}, lookback=lambda q: 0,
                category="calendar",
                description="1 if the session `lead` sessions ahead is within the turn-of-month window "
                            "(last `before` sessions of a month through the first `after`), else 0. "
                            "Use lead=2 with next_close execution to hold exactly the flagged session.")
def _tom(before, after, lead):
    def f(p):
        idx = p["close"].index
        # Uses the exchange calendar, which is published in advance — not future panel rows.
        # Caveat: unscheduled closures (e.g. 2012 Hurricane Sandy) are in today's calendar but were
        # not known in advance; the effect on a turn-of-month flag is negligible and documented.
        cal = get_calendar()
        sess = cal.sessions(idx[0], idx[-1] + pd.Timedelta(days=70))
        s = pd.Series(sess, index=sess)
        month = s.dt.to_period("M")
        pos_from_start = s.groupby(month).cumcount() + 1
        pos_from_end = s.groupby(month).cumcount(ascending=False) + 1
        in_window = ((pos_from_start <= after) | (pos_from_end <= before)).astype(float)
        nxt = in_window.shift(-lead).reindex(idx)
        return pd.DataFrame(np.repeat(nxt.to_numpy()[:, None], p["close"].shape[1], axis=1),
                            index=idx, columns=p["close"].columns)
    return f


# ---------------------------------------------------------------------------------------------
# Event features (need an event panel added by the data loader)
# ---------------------------------------------------------------------------------------------
@feature_family("earn_z", defaults={"vol_n": 63}, lookback=lambda q: q["vol_n"] + 1, category="events",
                description="Earnings-reaction surprise proxy: on the reaction session of an earnings release "
                            "(panel['earnings_reaction'] == 1; the first session whose close is after the SEC "
                            "acceptance time), the stock's return minus the cross-sectional median return, "
                            "divided by the volatility of that abnormal return over the vol_n sessions before. "
                            "NaN on every other session.")
def _earn_z(vol_n):
    def f(p):
        if "earnings_reaction" not in p:
            raise KeyError("earn_z needs panel['earnings_reaction'] (load a dataset with earnings events)")
        ab = p["ret"].sub(p["ret"].median(axis=1), axis=0)
        sd = ab.rolling(vol_n, min_periods=vol_n).std().shift(1)
        ev = p["earnings_reaction"].reindex_like(ab).fillna(0.0) > 0
        return (ab / sd).where(ev)
    return f


@feature_family("congress_buys", defaults={"n": 21, "large": 0}, lookback=lambda q: q["n"], category="events",
                inputs=("congress_buy", "congress_buy_large"),
                description="House members' purchase disclosures of the stock made public in the last n sessions "
                            "(panel['congress_buy'], or panel['congress_buy_large'] for ranges starting at "
                            "$15,001+ when large=1), counted on the first session whose close follows the "
                            "filing's availability — never the trade date.")
def _congress_buys(n, large):
    def f(p):
        key = "congress_buy_large" if int(large) else "congress_buy"
        if key not in p:
            raise KeyError(f"congress_buys needs panel[{key!r}] (load us_pit data with congress_trades stored)")
        return p[key].reindex_like(p["close"]).fillna(0.0).rolling(int(n), min_periods=1).sum()
    return f


@feature_family("insider_buyers", defaults={"n": 63}, lookback=lambda q: q["n"], category="events",
                inputs=("insider_buyers_21", "insider_buyers_42", "insider_buyers_63", "insider_buyers_126"),
                description="Distinct officers/directors with an open-market purchase (Form 4, >= $10k per "
                            "filing) that became known in the last n sessions (n in 21/42/63/126). A filing "
                            "counts from the first session after its SEC filing date (Sharadar SF2, 2008-).")
def _insider_buyers(n):
    def f(p):
        key = f"insider_buyers_{int(n)}"
        if key not in p:
            raise KeyError(f"insider_buyers needs panel[{key!r}] (us_pit data with the SF2 bulk file)")
        return p[key].reindex_like(p["close"]).fillna(0.0)
    return f


def _need(p, *keys):
    for k in keys:
        if k not in p:
            raise KeyError(f"needs panel[{k!r}] (us_pit data with the SF1 bulk file)")


@feature_family("gross_prof", defaults={}, lookback=lambda q: 0, category="fundamental",
                inputs=("f_gp", "f_assets"),
                description="Gross profitability (Novy-Marx 2013): trailing-twelve-month gross profit / total "
                            "assets from the latest as-reported filing known at the session (SF1 ART, counted "
                            "from the first session after the filing date).")
def _gross_prof():
    def f(p):
        _need(p, "f_gp", "f_assets")
        a = p["f_assets"]
        return (p["f_gp"] / a.where(a > 0)).reindex_like(p["close"])
    return f


@feature_family("earn_yield", defaults={}, lookback=lambda q: 0, category="fundamental",
                inputs=("f_netinc_usd", "market_cap"),
                description="Earnings yield: trailing-twelve-month net income to common (US$, latest filing "
                            "known) / the last month-end market cap known at the session.")
def _earn_yield():
    def f(p):
        _need(p, "f_netinc_usd", "market_cap")
        m = p["market_cap"]
        return (p["f_netinc_usd"] / m.where(m > 0)).reindex_like(p["close"])
    return f


@feature_family("quality_value", defaults={}, lookback=lambda q: 0, category="fundamental",
                inputs=("f_gp", "f_assets", "f_netinc_usd", "market_cap"),
                description="Average of the cross-sectional percentile ranks (that session, all stocks with "
                            "both values) of gross_prof and earn_yield: profitable and cheap.")
def _quality_value():
    def f(p):
        gp, ey = _gross_prof()(p), _earn_yield()(p)
        ok = gp.notna() & ey.notna()
        return ((gp.where(ok).rank(axis=1, pct=True) + ey.where(ok).rank(axis=1, pct=True)) / 2)
    return f


def _largest(p, n: int = 1000) -> pd.DataFrame:
    """The n largest securities by the market cap known at each session (approximates us_large_pit,
    for features that need a cross-section of large caps)."""
    m = p["market_cap"].reindex_like(p["close"])
    return m.rank(axis=1, ascending=False, method="first") <= n


@feature_family("book_to_market", defaults={}, lookback=lambda q: 0, category="fundamental",
                inputs=("f_equity", "market_cap"),
                description="Book-to-market (Fama-French value): book equity from the latest as-reported "
                            "TTM filing known at the session / last month-end market cap. NaN if equity <= 0.")
def _book_to_market():
    def f(p):
        _need(p, "f_equity", "market_cap")
        e, m = p["f_equity"], p["market_cap"]
        return (e.where(e > 0) / m.where(m > 0)).reindex_like(p["close"])
    return f


@feature_family("bm_rank_large", defaults={}, lookback=lambda q: 0, category="fundamental",
                inputs=("f_equity", "market_cap"),
                description="Percentile rank of book_to_market among the 1,000 largest stocks that session "
                            "(NaN outside them).")
def _bm_rank_large():
    def f(p):
        return _book_to_market()(p).where(_largest(p)).rank(axis=1, pct=True)
    return f


def _size_band(p, lo: int, hi: int) -> pd.DataFrame:
    """Securities ranked lo..hi by the market cap known at each session (1 = largest)."""
    m = p["market_cap"].reindex_like(p["close"])
    r = m.rank(axis=1, ascending=False, method="first")
    return (r >= lo) & (r <= hi)


@feature_family("bm_rank_small", defaults={}, lookback=lambda q: 0, category="fundamental",
                inputs=("f_equity", "market_cap"),
                description="Percentile rank of book_to_market among stocks ranked 1,001-3,000 by market cap "
                            "that session (approximates us_small_pit; NaN outside them).")
def _bm_rank_small():
    def f(p):
        return _book_to_market()(p).where(_size_band(p, 1001, 3000)).rank(axis=1, pct=True)
    return f


@feature_family("buffett_rank", defaults={"n": 252, "market": "SPY", "lo": 1, "hi": 1000}, lookback=lambda q: q["n"],
                category="fundamental", inputs=("f_gp", "f_assets", "f_equity", "market_cap"),
                description="Buffett-style composite (Frazzini, Kabiller & Pedersen, 'Buffett's Alpha', data to "
                            "2011): among stocks ranked lo..hi by market cap (default the 1,000 largest) with "
                            "all three values, the average percentile "
                            "rank of low beta (n-session daily beta to the market), quality (gross_prof) and "
                            "cheapness (book_to_market). Higher = safer, more profitable, cheaper.")
def _buffett_rank(n, market, lo, hi):
    def f(p):
        big = _size_band(p, int(lo), int(hi))
        b = _beta(n, market)(p).reindex_like(p["close"])
        q = _gross_prof()(p)
        v = _book_to_market()(p)
        ok = big & b.notna() & q.notna() & v.notna()
        return ((-b).where(ok).rank(axis=1, pct=True) + q.where(ok).rank(axis=1, pct=True)
                + v.where(ok).rank(axis=1, pct=True)) / 3
    return f


@feature_family("inst_holders_rank", defaults={"lo": 1001, "hi": 3000}, lookback=lambda q: 0,
                category="attention", inputs=("f_inst_holders", "market_cap"),
                description="Percentile rank of the number of 13F institutions holding the stock (SF3A, known "
                            "45 days after quarter end) among stocks ranked lo..hi by market cap. Low = neglected.")
def _inst_holders_rank(lo, hi):
    def f(p):
        _need(p, "f_inst_holders")
        h = p["f_inst_holders"].reindex_like(p["close"])
        return h.where(_size_band(p, int(lo), int(hi))).rank(axis=1, pct=True)
    return f


@feature_family("mom_neglected", defaults={"lookback": 126, "skip": 21, "lo": 1001, "hi": 3000},
                lookback=lambda q: q["lookback"], category="attention", inputs=("f_inst_holders", "market_cap"),
                description="Momentum (return from t-lookback to t-skip) for stocks in the bottom third of "
                            "inst_holders_rank within the lo..hi size band; NaN otherwise (Hong, Lim & Stein "
                            "2000: momentum is strongest where few follow the stock).")
def _mom_neglected(lookback, skip, lo, hi):
    def f(p):
        r = _inst_holders_rank(lo, hi)(p)
        return _mom(lookback, skip)(p).where(r <= 1 / 3)
    return f


@feature_family("issuance", defaults={"n": 252}, lookback=lambda q: q["n"], category="fundamental",
                inputs=("market_cap",),
                description="Composite share issuance (Daniel & Titman 2006): log growth of market cap over n "
                            "sessions minus the log total return. Positive = new shares issued, negative = "
                            "buybacks. Split-proof because both sides move together in a split.")
def _issuance(n):
    def f(p):
        _need(p, "market_cap")
        m = p["market_cap"].reindex_like(p["close"])
        m = m.where(m > 0)
        c = p["close"].where(p["close"] > 0)
        return np.log(m / m.shift(int(n))) - np.log(c / c.shift(int(n)))
    return f


@feature_family("piotroski", defaults={}, lookback=lambda q: 252, category="fundamental",
                inputs=("f_fscore8", "market_cap"),
                description="Piotroski (2000) F-score, 0-9: eight accounting signals from the latest filing vs "
                            "the prior year (panel f_fscore8) plus one point for no net share issuance over the "
                            "last 252 sessions (issuance <= 0).")
def _piotroski():
    def f(p):
        _need(p, "f_fscore8")
        iss = _issuance(252)(p)
        return p["f_fscore8"].reindex_like(p["close"]) + (iss <= 0).astype("float32").where(iss.notna())
    return f


@feature_family("value_momentum", defaults={}, lookback=lambda q: 252, category="fundamental",
                inputs=("f_equity", "market_cap"),
                description="Value and momentum combined (Asness, Moskowitz & Pedersen 2013): average of the "
                            "cross-sectional percentile ranks of book_to_market and 12-1 month momentum among "
                            "stocks with both values.")
def _value_momentum():
    def f(p):
        bm = _book_to_market()(p)
        mo = get_feature("mom(lookback=252,skip=21)").compute(p)
        ok = bm.notna() & mo.notna()
        return (bm.where(ok).rank(axis=1, pct=True) + mo.where(ok).rank(axis=1, pct=True)) / 2
    return f


@feature_family("value_spread_high", defaults={"min_years": 3}, lookback=lambda q: 252 * q["min_years"],
                category="fundamental", inputs=("f_equity", "market_cap"),
                description="Market-level value-timing state (Asness et al. 2000; Cohen, Polk & Vuolteenaho "
                            "2003): 1 when today's value spread among the 1,000 largest stocks, log(median "
                            "book-to-market of the cheapest fifth / median of the most expensive fifth), is "
                            "above the median of all its earlier values (at least min_years of history), else "
                            "0. Same value for every security.")
def _value_spread_high(min_years):
    def f(p):
        bm = _book_to_market()(p).where(_largest(p))
        r = bm.rank(axis=1, pct=True)
        spread = np.log(bm.where(r > 0.8).median(axis=1) / bm.where(r <= 0.2).median(axis=1))
        past_med = spread.expanding(min_periods=int(252 * min_years)).median().shift(1)
        state = (spread > past_med).astype("float32").where(past_med.notna() & spread.notna())
        return pd.DataFrame(np.repeat(state.to_numpy()[:, None], p["close"].shape[1], axis=1),
                            index=p["close"].index, columns=p["close"].columns)
    return f


@feature_family("asset_growth", defaults={}, lookback=lambda q: 0, category="fundamental",
                inputs=("f_asset_growth",),
                description="Year-over-year total asset growth from the latest filing known (Cooper, Gulen & "
                            "Schill 2008).")
def _asset_growth():
    def f(p):
        _need(p, "f_asset_growth")
        return p["f_asset_growth"].reindex_like(p["close"])
    return f


@feature_family("accruals", defaults={}, lookback=lambda q: 0, category="fundamental",
                inputs=("f_accruals",),
                description="Accruals (Sloan 1996, cash-flow form): (net income - operating cash flow) / "
                            "average assets, latest filing known.")
def _accruals():
    def f(p):
        _need(p, "f_accruals")
        return p["f_accruals"].reindex_like(p["close"])
    return f


# ---------------------------------------------------------------------------------------------
# Size and lottery features
# ---------------------------------------------------------------------------------------------
@feature_family("log_mcap", defaults={}, lookback=lambda q: 0, category="size", inputs=("market_cap",),
                description="Log market capitalisation (US$): the last month-end value known at the session "
                            "(panel['market_cap'], added by the us_pit loader).")
def _log_mcap():
    def f(p):
        if "market_cap" not in p:
            raise KeyError("log_mcap needs panel['market_cap'] (load the us_pit dataset)")
        return np.log(p["market_cap"].where(p["market_cap"] > 0))
    return f


@feature_family("max_ret", defaults={"n": 21}, lookback=lambda q: q["n"], category="lottery",
                description="Largest single-day total return over the last n sessions (the 'MAX' lottery effect).")
def _max_ret(n):
    def f(p):
        return p["ret"].rolling(n, min_periods=n).max()
    return f


@feature_family("ret_skew", defaults={"n": 63}, lookback=lambda q: q["n"], category="lottery",
                description="Skewness of daily total returns over the last n sessions.")
def _ret_skew(n):
    def f(p):
        return p["ret"].rolling(n, min_periods=n).skew()
    return f
