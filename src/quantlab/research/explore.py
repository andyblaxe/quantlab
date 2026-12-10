"""Exploration sandbox: look at the TRAIN years freely, count every look, promote candidates.

Discovery and confirmation are kept apart:

* The sandbox physically holds only sessions up to the split plan's ``train_end``; forward returns
  that would end after it are NaN, so nothing from validation or test can enter any statistic.
* Every statistic computed (feature x horizon x slice) counts as one *trial*. Trials are journaled
  in the registry, so the size of the search is on the record next to anything it finds.
* A finding becomes a hypothesis only through :meth:`ExplorationSandbox.candidate`, which marks it
  ``generated_by="exploration:..."``. The pipeline then treats its train statistics as selection,
  not evidence, and additionally requires significance on validation data alone (see
  ``ResearchPipeline.evaluate``). Selection on train does not bias tests on validation data, so the
  multiple-testing burden falls on the number of candidates promoted, which is why promotions
  should be few.

Delisted securities stay in: a forward return whose exit falls after a security's last bar uses
its last close (the same rule as the trade engine), so failures are not silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantlab.features.base import get_feature
from quantlab.research.data import ResearchData
from quantlab.research.splits import SplitPlan
from quantlab.stats.core import mean_test_hac


# A broad first-pass catalogue (price/volume only; fundamentals come later). ~40 signals.
DEFAULT_FEATURES = [
    "ret(h=1)", "ret(h=5)", "ret(h=21)", "zret(h=1,vol_n=63)", "zret(h=5,vol_n=63)",
    "mom(lookback=63,skip=0)", "mom(lookback=126,skip=21)", "mom(lookback=252,skip=21)",
    "vol_adj_mom(lookback=252,skip=21,vol_n=63)", "xs_rank_mom(lookback=252,skip=21)",
    "vol(n=21)", "vol(n=63)", "atr_pct(n=14)", "max_ret(n=21)", "ret_skew(n=63)",
    "sma_ratio(n=10)", "sma_ratio(n=25)", "sma_ratio(n=50)", "sma_ratio(n=200)", "sma_slope(n=50,k=5)",
    "ma_cross(fast=50,slow=200)", "bollinger(n=20,k=2.0)", "rsi(n=2)", "rsi(n=14)",
    "drawdown(n=252)", "drawdown(n=21)", "breakout(n=55)", "breakout(n=252)",
    "rel_volume(n=20)", "rel_volume(n=63)", "adv_dollar(n=20)", "price",
    "overnight_ret", "intraday_ret", "beta(n=63,market=MKT)", "corr(n=63,market=MKT)",
    "rel_ret(h=21,market=MKT)", "log_mcap",
]


def forward_open_to_open(panel: dict[str, pd.DataFrame], h: int) -> pd.DataFrame:
    """Return from the open after the signal session (t+1) to the open h sessions later (t+1+h).
    If the security stopped trading before t+1+h, exit at its last close."""
    o, c = panel["open"].astype("float64"), panel["close"].astype("float64")
    entry = o.shift(-1)
    exit_ = o.shift(-1 - h)
    has = c.notna().to_numpy()
    T = len(c)
    last = np.where(has.any(axis=0), T - 1 - np.argmax(has[::-1], axis=0), -1)
    ended = pd.DataFrame(np.arange(T)[:, None] > last[None, :], index=c.index, columns=c.columns)
    last_close = c.ffill()
    fallback = last_close.shift(-1 - h).where(ended.shift(-1 - h, fill_value=False))
    # beyond the panel end shift() gives NaN: outcomes after train_end are unknown, never filled
    exit_ = exit_.fillna(fallback)
    return exit_ / entry - 1.0


def xs_ic(x: pd.DataFrame, y: pd.DataFrame, valid: pd.DataFrame, min_names: int = 30) -> pd.Series:
    """Daily cross-sectional Spearman correlation between x and y among ``valid`` names."""
    v = valid & x.notna() & y.notna()
    xr = x.where(v).rank(axis=1)
    yr = y.where(v).rank(axis=1)
    xr = xr.sub(xr.mean(axis=1), axis=0)
    yr = yr.sub(yr.mean(axis=1), axis=0)
    ic = (xr * yr).sum(axis=1) / np.sqrt((xr ** 2).sum(axis=1) * (yr ** 2).sum(axis=1))
    return ic.where(v.sum(axis=1) >= min_names)


def quantile_spreads(x: pd.DataFrame, y: pd.DataFrame, valid: pd.DataFrame, q: float = 0.1) -> pd.DataFrame:
    """Per day: mean y of the top and bottom ``q`` of x, and of all valid names."""
    v = valid & x.notna() & y.notna()
    pct = x.where(v).rank(axis=1, pct=True)
    yy = y.where(v)
    top = yy.where(pct > 1 - q).mean(axis=1)
    bot = yy.where(pct <= q).mean(axis=1)
    allm = yy.mean(axis=1)
    return pd.DataFrame({"top": top, "bottom": bot, "all": allm})


@dataclass
class ExplorationSandbox:
    data: ResearchData
    plan: SplitPlan
    universe: str
    registry: object | None = None  # quantlab.research.registry.Registry; None = not journaled
    label: str = "exploration"
    slices: dict[str, pd.DataFrame] = field(default_factory=dict)
    n_trials: int = 0
    min_names: int = 30  # fewest names per day for a cross-sectional statistic

    def __post_init__(self):
        te = pd.Timestamp(self.plan.train_end)
        idx = self.data.panel["close"].index
        self.sessions = idx[idx <= te]
        if self.universe not in self.data.universes:
            raise KeyError(f"universe {self.universe!r} not in data")
        cols = pd.Index(self.data.universes[self.universe])
        self.panel = {k: v.loc[self.sessions].reindex(columns=cols) if v.shape[1] > 1 else v.loc[self.sessions]
                      for k, v in self.data.panel.items()}
        mk = self.data.market_symbol
        self._market = {k: self.data.panel[k][[mk]].loc[self.sessions] for k in ("open", "close", "ret")}
        self.panel["market_close"] = self._market["close"]
        m = self.data.universe_masks.get(self.universe)
        self.mask = (m.loc[self.sessions, cols] if m is not None
                     else pd.DataFrame(True, index=self.sessions, columns=cols))
        self._fwd: dict[int, pd.DataFrame] = {}
        self._feat: dict[str, pd.DataFrame] = {}
        if not self.slices:
            self.slices = self.default_slices()

    # --- building blocks ---------------------------------------------------------------------
    def forward(self, h: int) -> pd.DataFrame:
        if h not in self._fwd:
            self._fwd[h] = forward_open_to_open(self.panel, h)
        return self._fwd[h]

    def feature(self, spec: str, cache: bool = False) -> pd.DataFrame:
        """Computed on the train panel. Not cached by default (thousands of columns: memory)."""
        if spec in self._feat:
            return self._feat[spec]
        fdef = get_feature(spec.replace("market=MKT", f"market={self.data.market_symbol}"))
        panel = self.panel
        if fdef.family in ("beta", "corr", "rel_ret"):  # these read the market's own column
            panel = {**panel, **{k: pd.concat([self.panel[k], v], axis=1) for k, v in self._market.items()}}
        x = fdef.compute(panel).reindex(columns=self.mask.columns).astype("float64")
        if cache:
            self._feat[spec] = x
        return x

    def default_slices(self) -> dict[str, pd.DataFrame]:
        """'all', size halves (by log market cap if loaded, else dollar volume) and the market's trend."""
        out = {"all": self.mask}
        size = self.panel.get("market_cap")
        size = size if size is not None and size.notna().any().any() else self.panel["dollar_volume"]
        med = size.where(self.mask).median(axis=1)
        out["size_lower_half"] = self.mask & size.lt(med, axis=0)
        out["size_upper_half"] = self.mask & size.ge(med, axis=0)
        mc = self.panel["market_close"].iloc[:, 0]
        up = (mc > mc.rolling(200, min_periods=200).mean()).to_numpy()[:, None]
        out["market_above_200d"] = self.mask & up
        out["market_below_200d"] = self.mask & ~up
        return out

    # --- scans ---------------------------------------------------------------------------------
    def scan(self, features: list[str], horizons: tuple[int, ...] = (1, 5, 21, 63), q: float = 0.1,
             slices: list[str] | None = None) -> pd.DataFrame:
        """IC and quantile-spread statistics for every feature x horizon x slice (each one a trial)."""
        rows = []
        names = slices or list(self.slices)
        for spec in features:
            x = self.feature(spec)
            for h in horizons:
                y = self.forward(h)
                for sl in names:
                    v = self.slices[sl]
                    ic = xs_ic(x, y, v, self.min_names).dropna()
                    if len(ic) < 60:
                        continue
                    sp = quantile_spreads(x, y, v, q).dropna()
                    ls = sp["top"] - sp["bottom"]
                    t_ex = sp["top"] - sp["all"]
                    test = mean_test_hac(ic, lags=max(h, 5), alternative="two-sided")
                    yearly = ic.groupby(ic.index.year).mean()
                    sign = np.sign(ic.mean())
                    rows.append({
                        "feature": spec, "horizon": h, "slice": sl, "n_days": len(ic),
                        "mean_ic": float(ic.mean()), "ic_t": float(test.statistic), "ic_p": float(test.p_value),
                        "years_same_sign": float((np.sign(yearly) == sign).mean()), "n_years": len(yearly),
                        "top_minus_bottom": float(ls.mean()), "top_minus_all": float(t_ex.mean()),
                        "bottom_minus_all": float((sp["bottom"] - sp["all"]).mean()),
                        "avg_names": float(v.sum(axis=1).mean()),
                    })
        out = pd.DataFrame(rows)
        self._record("scan", out, {"features": features, "horizons": list(horizons), "slices": names, "q": q})
        return out

    def ml_walk_forward(self, features: list[str], h: int = 21, every: int = 5, min_train_years: int = 4,
                        seed: int = 0) -> pd.DataFrame:
        """Gradient-boosted model of the cross-sectional forward-return rank, refit each year on all
        earlier train years (purged by h sessions) and scored on the next year — all inside train.
        Reports the out-of-sample daily IC per year. Counts as one trial per year scored."""
        from sklearn.ensemble import HistGradientBoostingRegressor

        y = self.forward(h)
        days = self.sessions[::every]
        v = (self.mask.loc[days] & y.loc[days].notna())
        v = v[v.sum(axis=1) >= self.min_names]
        stacked = v.stack()
        keys = stacked[stacked].index  # (date, symbol) pairs used
        df = pd.DataFrame(index=keys)
        for f in features:  # one feature in memory at a time
            df[f] = self.feature(f).loc[v.index].stack(future_stack=True).reindex(keys).to_numpy()
        tgt = y.loc[v.index].where(v).rank(axis=1, pct=True).stack().reindex(keys)
        df["target"] = tgt.to_numpy()
        df["date"] = keys.get_level_values(0)
        df = df.reset_index(drop=True)
        years = sorted(df["date"].dt.year.unique())
        rows = []
        for yr in years[min_train_years:]:
            start = pd.Timestamp(f"{yr}-01-01")
            cut = self.sessions[max(self.sessions.searchsorted(start) - h - 1, 0)]  # purge overlap
            tr, te = df[df["date"] < cut], df[df["date"].dt.year == yr]
            if len(te) == 0 or len(tr) < 1000:
                continue
            model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                                  l2_regularization=1.0, random_state=seed)
            model.fit(tr[features], tr["target"])
            te = te.assign(pred=model.predict(te[features]))
            ic = te.groupby("date").apply(lambda g: g["pred"].corr(g["target"], method="spearman"))
            top = te.groupby("date").apply(lambda g: g.loc[g["pred"].rank(pct=True) > 0.9, "target"].mean() - 0.5)
            rows.append({"year": yr, "n_dates": len(ic), "oos_ic": float(ic.mean()),
                         "oos_ic_positive_days": float((ic > 0).mean()), "top_decile_rank_excess": float(top.mean())})
        out = pd.DataFrame(rows)
        self._record("ml_walk_forward", out, {"features": features, "horizon": h, "every": every})
        return out

    # --- promotion -----------------------------------------------------------------------------
    def candidate(self, feature: str, side: str, horizon: int, *, universe: str | None = None,
                  quantile: float = 0.1, cost_profile: str = "retail_smallcap", family: str = "exploration",
                  rationale: str = "", mechanism: str = "BEHAVIORAL") -> dict:
        """A hypothesis spec (as a dict for ``HypothesisSpec(**d)``) for a finding, tagged with the
        search size so far. Register it before any validation data is loaded."""
        total = self.total_trials()
        return dict(
            name=f"explore_{feature}_{side}_{horizon}".replace("(", "_").replace(")", "").replace("=", "").replace(",", "_"),
            question=f"Do stocks in the {side} {quantile:.0%} of {feature} beat random entries over {horizon} sessions?",
            statement=f"Buying the {side} {quantile:.0%} of {universe or self.universe} by {feature} at the next "
                      f"open and holding {horizon} sessions earns a positive mean net return that beats random "
                      f"entries in the same stocks.",
            mechanism=mechanism, rationale=(rationale + f" Found by exploration of train data (<= "
                                            f"{self.plan.train_end}) after {total} trials."),
            family=family, universe=universe or self.universe, strategy="quantile_event",
            params={"feature": feature, "side": side, "quantile": quantile, "rebalance_every": horizon},
            param_neighbors=[{"feature": feature, "side": side, "quantile": qq, "rebalance_every": horizon}
                             for qq in (quantile / 2, min(quantile * 2, 0.5))],
            direction="long", holding_period=horizon, cost_profile=cost_profile,
            generated_by=f"exploration:{self.label}:trials={total}", exploratory=True,
        )

    # --- bookkeeping ---------------------------------------------------------------------------
    def total_trials(self) -> int:
        if self.registry is None:
            return self.n_trials
        rows = self.registry.find("journal")
        return int(sum(r["payload"].get("trials", 0) for r in rows
                       if r.get("action") == "exploration" and r["payload"].get("universe") == self.universe))

    def _record(self, kind: str, result: pd.DataFrame, params: dict) -> None:
        n = len(result)
        self.n_trials += n
        if self.registry is not None:
            self.registry.journal("exploration", question=f"{kind} on {self.universe}", kind=kind,
                                  universe=self.universe, label=self.label, train_end=self.plan.train_end,
                                  trials=n, parameters=params,
                                  dataset_hashes=dict(self.data.dataset_hashes))
