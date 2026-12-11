"""Cross-sectional portfolio templates: hold a quantile of the universe, rebalanced every k sessions.

Event templates (``quantile_event``) fund each signal with 1/max_concurrent of equity, so a decile of
~150 names is cut down to the first few signals of the day — a weak test of a cross-sectional
signal. These position templates hold the *whole* quantile, equal-weighted:

* ``quantile_portfolio`` ranks a feature among the day's universe members.
* ``model_portfolio`` ranks the prediction of a gradient-boosted model of the cross-sectional
  forward-return rank, refit at the start of every calendar year on earlier data only.

Weights are set on rebalance rows only (every ``rebalance_every`` sessions); the rows in between are
NaN, which the portfolio engine treats as "hold" (positions drift, no daily re-trading). Trades for
the per-trade statistics are one row per name per holding period (entry at the open after the
rebalance decision, exit at the open after the next one), so they line up with fixed-horizon
random entries.

Causality of ``model_portfolio``: the model used from the first session R of year Y is fit only on
(feature at t, return from open t+1 to open t+1+h) pairs whose exit open t+1+h is before R, and the
labels are computed on the panel truncated before R (so "this security never traded again" is not
known early either). Features are the library's point-in-time features.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from quantlab.features import get_feature

MIN_NAMES = 30  # fewest eligible names with a score for a rebalance to happen


def rebalance_rows(index: pd.Index, every: int) -> np.ndarray:
    keep = np.zeros(len(index), dtype=bool)
    keep[:: max(int(every), 1)] = True
    return keep


def _eligible_frame(cache: dict, panel, symbols: list[str]) -> pd.DataFrame:
    e = cache.get("__eligible__")
    close = panel["close"].reindex(columns=symbols)
    base = close.notna()
    return base if e is None else (base & e.reindex(index=close.index, columns=symbols).fillna(False).astype(bool))


def select_weights(score: pd.DataFrame, eligible: pd.DataFrame, quantile: float, side: str, every: int,
                   min_names: int = MIN_NAMES) -> pd.DataFrame:
    """Equal weights on the top/bottom ``quantile`` of ``score`` among eligible names, set on rebalance
    rows only (0 for unselected names); every other row is NaN (= hold)."""
    s = score.where(eligible)
    reb = rebalance_rows(s.index, every) & (s.notna().sum(axis=1) >= min_names).to_numpy()
    pct = s.rank(axis=1, pct=True)
    pick = (pct > 1 - quantile) if side == "top" else (pct <= quantile)
    pick &= s.notna()
    w = pick.astype(float).div(pick.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    w.loc[~reb] = np.nan
    return w


def quantile_portfolio(panel, params, symbols, cache) -> pd.DataFrame:
    spec = params["feature"]
    if spec not in cache:
        cache[spec] = get_feature(spec).compute(panel)
    x = cache[spec].reindex(columns=symbols)
    w = select_weights(x, _eligible_frame(cache, panel, symbols), float(params.get("quantile", 0.1)),
                       params.get("side", "top"), int(params.get("rebalance_every", 21)))
    return _apply_gate(w, panel, params, cache)


def _apply_gate(w: pd.DataFrame, panel, params, cache) -> pd.DataFrame:
    """Optional market-level gate (``params['gate']``: conditions as in threshold_portfolio, true
    for at least one security): on a rebalance row where it is off, the book goes to cash."""
    if not params.get("gate"):
        return w
    from quantlab.research.strategies import _conditions_mask

    on = _conditions_mask(panel, params["gate"], cache).reindex(index=w.index).fillna(False).any(axis=1)
    decide = w.notna().any(axis=1)
    w = w.copy()
    w.loc[decide & ~on] = 0.0
    return w


def threshold_portfolio(panel, params, symbols, cache) -> pd.DataFrame:
    """Equal weights on every eligible name whose conditions all hold, set on rebalance rows only."""
    from quantlab.research.strategies import _conditions_mask

    m = _conditions_mask(panel, params["conditions"], cache).reindex(columns=symbols).fillna(False).astype(bool)
    m &= _eligible_frame(cache, panel, symbols)
    reb = rebalance_rows(m.index, int(params.get("rebalance_every", 5)))
    w = m.astype(float).div(m.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)  # none: cash
    w.loc[~reb] = np.nan
    return w


# --- model ------------------------------------------------------------------------------------
_MODEL_KEYS = ("features", "horizon", "sample_every", "rebalance_every", "min_train_years", "seed",
               "max_iter", "learning_rate", "max_leaf_nodes", "l2_regularization")
_MEMO: dict[str, pd.DataFrame] = {}  # identical model runs (parameter neighbours, cost stress) reuse scores


def _forward_open_to_open(o: pd.DataFrame, c: pd.DataFrame, h: int) -> pd.DataFrame:
    from quantlab.research.explore import forward_open_to_open
    return forward_open_to_open({"open": o, "close": c}, h)


def model_scores(panel, symbols: list[str], eligible: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Out-of-sample model predictions on rebalance rows (NaN elsewhere and before the first fit)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    idx = panel["close"].index
    key = json.dumps({k: params.get(k) for k in _MODEL_KEYS}, sort_keys=True, default=str) + \
        f"|{len(idx)}|{idx[0]}|{idx[-1]}|{len(symbols)}|{hash(tuple(symbols))}|{int(eligible.to_numpy().sum())}"
    if key in _MEMO:
        return _MEMO[key]
    feats = list(params["features"])
    h = int(params.get("horizon", 21))
    every = int(params.get("sample_every", 5))
    reb_every = int(params.get("rebalance_every", h))
    min_years = int(params.get("min_train_years", 4))
    sample = rebalance_rows(idx, every)
    reb = rebalance_rows(idx, reb_every)
    rows = idx[sample | reb]
    E = eligible.loc[rows]
    st = E.stack()
    keys = st[st].index  # (session, symbol) pairs of members on sample/rebalance rows
    X = np.empty((len(keys), len(feats)), dtype=np.float32)
    for j, f in enumerate(feats):  # one feature in memory at a time
        x = get_feature(f).compute(panel).reindex(index=rows, columns=symbols)
        X[:, j] = x.stack(future_stack=True).reindex(keys).to_numpy(dtype=np.float32)
    dates = keys.get_level_values(0)
    syms = keys.get_level_values(1)
    is_sample = pd.Index(idx[sample]).get_indexer(dates) >= 0
    is_reb = pd.Index(idx[reb]).get_indexer(dates) >= 0
    o = panel["open"].reindex(columns=symbols)
    c = panel["close"].reindex(columns=symbols)
    first_year = int(idx[0].year)
    vals = np.full((len(idx), len(symbols)), np.nan)
    pos = {s: i for i, s in enumerate(symbols)}
    for yr in range(first_year + min_years, int(idx[-1].year) + 1):
        iR = int(idx.searchsorted(pd.Timestamp(f"{yr}-01-01")))
        if iR >= len(idx):
            break
        R = idx[iR]
        nxt = pd.Timestamp(f"{yr + 1}-01-01")
        # labels known before R only: computed on the panel truncated before R
        y = _forward_open_to_open(o.iloc[:iR], c.iloc[:iR], h)
        tr = is_sample & (dates < R)
        if tr.sum() < 1000:
            continue
        lab = y.stack(future_stack=True).reindex(keys[tr]).to_numpy(dtype=float)
        d_tr = dates[tr]
        ok = np.isfinite(lab)
        target = pd.Series(lab[ok]).groupby(np.asarray(d_tr[ok])).rank(pct=True).to_numpy()
        if ok.sum() < 1000:
            continue
        model = HistGradientBoostingRegressor(
            max_iter=int(params.get("max_iter", 200)), learning_rate=float(params.get("learning_rate", 0.05)),
            max_leaf_nodes=int(params.get("max_leaf_nodes", 31)),
            l2_regularization=float(params.get("l2_regularization", 1.0)), random_state=int(params.get("seed", 0)))
        model.fit(X[tr][ok], target)
        te = is_reb & (dates >= R) & (dates < nxt)
        if te.any():
            ri = idx.get_indexer(dates[te])
            ci = np.array([pos[s] for s in syms[te]])
            vals[ri, ci] = model.predict(X[te])
    out = pd.DataFrame(vals, index=idx, columns=symbols)
    _MEMO.clear()  # keep one model's scores at a time (memory)
    _MEMO[key] = out
    return out


def model_portfolio(panel, params, symbols, cache) -> pd.DataFrame:
    elig = _eligible_frame(cache, panel, symbols)
    score = model_scores(panel, symbols, elig, params)
    return select_weights(score, elig, float(params.get("quantile", 0.1)), params.get("side", "top"),
                          int(params.get("rebalance_every", params.get("horizon", 21))))


def period_trades(weights: pd.DataFrame, panel, execution: str, cost_frac_per_side: float,
                  hedge: str | None = None, hedge_ratio: float = 1.0,
                  borrow_bps_annual: float = 0.0) -> pd.DataFrame:
    """One trade per name per holding period: decision on a rebalance row t (weight > 0), entry at
    the session after t, exit at the session after the next rebalance row (or the last close within
    the period if the security stops trading first). A one-way cost is charged only where the name
    is bought (not held in the previous period) and where it is sold (not kept in the next); the
    rebalancing of retained names is in the portfolio engine's daily returns only.

    With ``hedge`` (a security id), each trade is the name's return minus hedge_ratio x the hedge
    security's return over the same entry and exit, less the borrow cost of that short for the
    holding period; the hedge's own spread costs are in the engine's daily returns."""
    cols = list(weights.columns)
    px = (panel["open"] if execution == "next_open" else panel["close"]).reindex(columns=cols).to_numpy(dtype=float)
    raw = (panel["raw_open"] if execution == "next_open" else panel["raw_close"]).reindex(columns=cols).to_numpy(dtype=float)
    last_close = panel["close"].reindex(columns=cols).ffill().to_numpy(dtype=float)
    W = weights.to_numpy(dtype=float)
    idx = weights.index
    reb = np.flatnonzero(~np.all(np.isnan(W), axis=1))
    hpx = None
    if hedge is not None:
        hpx = (panel["open"] if execution == "next_open" else panel["close"])[hedge].to_numpy(dtype=float)
        hlast = panel["close"][hedge].ffill().to_numpy(dtype=float)
    held = np.nan_to_num(W[reb]) > 0  # held after each rebalance
    out = []
    for k in range(len(reb) - 1):
        t, e, x = reb[k], reb[k] + 1, reb[k + 1] + 1
        if x >= len(idx):
            break
        j = np.flatnonzero(held[k])
        # costs where the name is actually bought (not held before) and sold (not kept after)
        bought = ~held[k - 1, j] if k > 0 else np.ones(len(j), dtype=bool)
        cost = cost_frac_per_side * (bought.astype(float) + (~held[k + 1, j]).astype(float))
        p_in = px[e, j]
        p_out = np.where(np.isfinite(px[x, j]), px[x, j], last_close[x, j])  # stopped: last close
        g = p_out / p_in - 1.0
        if hpx is not None:
            h_out = hpx[x] if np.isfinite(hpx[x]) else hlast[x]
            g = g - hedge_ratio * (h_out / hpx[e] - 1.0)
            cost = cost + hedge_ratio * borrow_bps_annual / 1e4 * (x - e) / 252
        ok = np.isfinite(g)
        for jj, gg, cc in zip(j[ok], g[ok], cost[ok]):
            out.append((cols[jj], idx[t], idx[e], idx[x], 1.0, float(raw[e, jj]), float(gg), float(cc), float(gg - cc)))
    return pd.DataFrame(out, columns=["symbol", "signal_session", "entry_session", "exit_session", "direction",
                                      "entry_price_raw", "gross_ret", "cost_frac", "net_ret"])
