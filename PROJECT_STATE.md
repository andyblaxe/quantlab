# PROJECT_STATE.md

_Last updated: 2026-12-09, third session (Sharadar ACCEPTED 5/5; `sp500_pit` built; Kotegawa (9) and PEAD (6)
evaluated on it — all 15 REJECTED at screening; portfolio accounting fixed and daily series now marked to market)._

**Permanent rule (RESEARCH_METHODOLOGY.md §1a):** nothing with unresolved material research-integrity
problems — survivorship bias above all — may be promoted to ACCEPTED, PAPER_TRADING or LIVE_ELIGIBLE.
It is enforced in code (`research/integrity.py`); do not remove, weaken or bypass it. The principles
are permanent; the numeric thresholds are pre-registered per hypothesis and cannot be loosened after
results are seen.

This is the hand-off document. A new session should be able to continue from here without the
conversation history. Vocabulary: **IMPLEMENTED** (code exists) · **TESTED** (automated tests cover
it) · **SIMULATED** (only exercised on synthetic data) · **PLANNED** (not built).

## 1. Research findings

Program v1 (10 pre-registered hypotheses, `research/program.py`, PLAN.md §12) was registered
(H-000001…H-000010) and evaluated at **development stage only** on REAL data (Tiingo bars + Cboe VIX,
see §7) on 2026-09-27. The untouched test partition (after 2018 + embargo) was **not** opened for any
hypothesis.

| ID | Hypothesis | Result | Where it stopped |
|---|---|---|---|
| H-000001 | Time-series momentum (multi-asset ETFs) | REJECTED | screening: train p-value |
| H-000002 | SPY 200-day MA filter | REJECTED | screening: train p-value |
| H-000003 | SPY golden/death cross | REJECTED | screening: train p-value |
| H-000004 | Short-term reversal in index ETFs within an uptrend | REJECTED | passed screening; failed walk-forward and BY multiple testing |
| H-000005 | Bollinger bands beyond z-scored returns | REJECTED | screening: net mean ≤ 0, p-value |
| H-000006 | SPY overnight drift after costs | REJECTED | screening: net mean ≤ 0, p-value |
| H-000007 | Volatility risk premium (measurement) | SUPPORTED | estimate 0.01144, BY q = 0.00036, same sign over the development period |
| H-000008 | VIX term-structure inversion → higher realised vol (measurement) | INCONCLUSIVE | only 20 independent observations (VIX3M starts ~2009) |
| H-000009 | Sector ETF cross-sectional momentum | REJECTED | screening: net mean ≤ 0, p-value |
| H-000010 | Turn-of-the-month in SPY | REJECTED | screening: train p-value |

Reading: no trading hypothesis in v1 shows an after-cost edge on these ETFs. H-000007 is a measurement;
a positive average premium is **not** evidence that selling options is profitable (needs option bid/ask
data). Caveats: 20-symbol static universe of today's ETFs (SURVIVORSHIP_RISK flag).

**Program 2 (2026-12-09), point-in-time S&P 500 (`sp500_pit`: Sharadar, delisted members included,
2003–2012 train), development stage only, untouched test not opened.**

| IDs | Hypothesis | Result | Where it stopped |
|---|---|---|---|
| H-000011…19 | Kotegawa: buy close 15/20/25% below 25-day SMA, hold 1/3/5 | all 9 REJECTED | screening: HAC p 0.33–0.96 |
| H-000020…25 | PEAD: buy after earnings reaction earn_z > 1/1.5/2, hold 21/63 | all 6 REJECTED | screening: vs random entries p 0.64–0.99 |

Reading: Kotegawa's average signal is positive (+0.3% to +4.0%/trade, beats random entries, p 0.001) but
the profit sits in late-2008/March-2009 crash clusters that a 5-slot portfolio cannot collect (it fills
with the first, worst falling knives; H-000013's taken trades average −0.7%). PEAD trades earn
+0.3%…+2.1% but no more than random entries in the same stocks over the same holds (market drift) —
consistent with the literature that PEAD has decayed in large caps.

Recheck with marked-to-market daily series (2026-12-09, from stored trades): verdicts unchanged. PEAD's
daily Sharpe fell from 1.2–4.8 (smoothed) to 0.3–0.5 and annual vol rose from ~3% to ~19–23%; its HAC
p-values are now 0.011–0.088, but every variant still fails the random-entry test (p ≥ 0.64), which
is part of the screening rule. Kotegawa HAC p 0.13–0.91.

**Program 3 (2026-12-10): exploration promotions and House trades, development stage only, untouched
test not opened.** Whole-quantile portfolio templates (`research/cross_section.py`: equal weight,
rebalance every k sessions, hold in between; engine costs on actual turnover).
Per-holding returns below are % per holding period. The excess-vs-random figure is gross.

| ID | Hypothesis | Train (net/holding, Sharpe, p HAC / random) | Validation 2013–18 (same) | Result |
|---|---|---|---|---|
| H-000026 | us_small_pit top 10% rel_volume(20), 21d | +0.19%, 0.20, 0.24 / 0.60 | +0.38%, 0.27, 0.26 / 0.70 | REJECTED (screen: p) |
| H-000027 | us_small_pit bottom 10% 5-day return, 5d | −0.23%, −0.26, 0.80 / 0.00 | −0.23%, −0.49, 0.87 / 0.00 | REJECTED (screen: net ≤ 0, p) |
| H-000028 | us_small_pit top 10% by yearly-refit GBM of 37 features, 21d | +0.78%, 0.39, 0.13 / 0.00 | +0.95%, 0.70, 0.04 / 0.01 | REJECTED (screen: HAC p 0.13) |
| H-000029 | us_large_pit with a House purchase disclosed in last 21 sessions, 5d | +0.14%, 0.40, 0.24 / 0.48 | −0.03%, 0.37, 0.30 / 0.98 | REJECTED (screen: p) |
| H-000030 | same, purchases ≥ $15,001 | +0.01%, 0.15, 0.40 / 0.95 | −0.04%, −0.15, 0.58 / 0.83 | REJECTED (screen: p) |
| H-000031 | ≥ 2 House purchase disclosures in 63 sessions, 5d | +0.06%, 0.35, 0.27 / 0.98 | −0.07%, 0.57, 0.22 / 1.00 | REJECTED (screen: p) |
| H-000032 | H-000028 short IWM 1:1 (post-hoc) | +0.25%, 0.30, 0.23 / 0.00 | +0.15%, 0.22, 0.29 / 0.00 | REJECTED (screen: HAC p 0.23) |

House hypotheses use their own split (owner decision 2026-12-10; `split_override`): train 2014–2016,
validation 2017–2018; the untouched partition is unchanged.

Reading:
* Stocks bought by House members (as disclosed) do no better than random large caps over the same
  weeks, in either period.
* The rel_volume premium is real before costs (+0.74%/month gross) but most of it goes to costs and
  it does not beat random holdings.
* Short-term reversal beats random holdings in both periods (+0.09–0.10%/week gross) but loses
  0.23%/week after small-cap costs.
* The GBM composite is the only lead. Its picks beat random holdings in both periods (+0.55% then
  +0.30% per month, gross). Validation alone gave Sharpe 0.70, 10.5% CAGR, p 0.04. It fails as a
  long-only strategy:
  * train: annual volatility 34% and maximum drawdown −73% (2007–08);
  * without the best 5% of holdings, the mean holding is −1.1% (lottery-like small caps);
  * deflated Sharpe 0.16.
  Its 2013–2018 results have now been seen. Any variant (market-hedged, large caps, trimmed tails)
  is therefore informed by validation, and only the one-time 2019+ test can confirm it.

**H-000032 (owner request, evaluated 2026-12-10): REJECTED at screening (HAC p 0.23).** H-000028's
model and picks, short IWM equal to the long notional at every rebalance (`params.hedge`, generic for
the holding templates; per-holding returns and the random-holdings null are both net of the hedge).
Post-hoc of H-000028 (flagged in `generated_by`). Train / validation: net +0.25% / +0.15% per month,
Sharpe 0.30 / 0.22, volatility 12% / 6%, max drawdown −36% / −13%; still beats hedged random holdings
(+0.55% / +0.39% gross, p 0.001). Cost ×2 −0.24%, trimmed mean −1.6%, walk-forward 0.64, DSR 0.10.
Reading: the selection skill is real but small; hedging removes the noise and most of the return, and
small-cap costs take most of what is left. Closes this line in small caps.

**Program 5 (2026-12-10, owner request): insider purchases (SF2) and fundamentals (SF1), H-000033…38,
all REJECTED; untouched test not opened.** Registered before any return was computed. Each book
hedged with its index (IWM small, SPY large). Insider hypotheses: train 2008-04…2012 (`INSIDER_SPLIT`).
Per-holding net is per month (insider) or per quarter (fundamentals).

| ID | Hypothesis | Train (net/holding, Sharpe, p HAC / random) | Validation 2013–18 | Result |
|---|---|---|---|---|
| H-000033 | us_small_pit, ≥1 officer/director open-market buy in 63d, short IWM | +0.37%, 0.42, 0.19 / 0.01 | −0.04%, −0.21, 0.72 / 0.10 | REJECTED (screen: HAC p) |
| H-000034 | same, ≥2 distinct insiders | +0.55%, 0.47, 0.16 / 0.00 | −0.23%, −0.46, 0.89 / 0.11 | REJECTED (screen: HAC p) |
| H-000035 | us_large_pit, ≥1 insider buy, short SPY | +0.24%, 0.32, 0.21 / 0.24 | −0.32%, −0.69, 0.96 / 0.83 | REJECTED (screen: p) |
| H-000036 | us_large_pit top 20% gross profitability, quarterly, short SPY | +1.06%, 0.59, 0.01 / 0.38 | +0.18%, 0.13, 0.38 / 0.79 | REJECTED (screen: random p) |
| H-000037 | top 20% earnings yield | +1.34%, 0.62, 0.02 / 0.00 | −0.86%, −0.59, 0.93 / 0.46 | REJECTED (validation) |
| H-000038 | top 20% quality-value composite | +1.53%, 0.84, 0.00 / 0.00 | −0.37%, −0.28, 0.77 / 0.84 | REJECTED (validation; BY q 0.01, DSR 0.75) |

Reading: every variant earned money in the earlier period and none in 2013–2018. Insider buying in
small caps beat random holdings in 2008–12 (the 2008–09 crash and recovery) but was too noisy and then
faded; in large caps it never beat random. Gross profitability's excess over SPY was the equal-weight
effect (no better than random large caps). Earnings yield and the quality-value composite passed
screening (first strategies to do so since H-000004) and then lost in validation: the post-2007
decline of value. New code: `data/sharadar_panels.py` (SF2/SF1 point-in-time panels), features
`insider_buyers`, `gross_prof`, `earn_yield`, `quality_value`.

**Program 6 (2026-12-11, owner request): value track + accounting signals, H-000039…43, all
REJECTED at screening; untouched test not opened.** Protocol `docs/VALUE_PROTOCOL.md` (pre-2013
literature, papers' parameters, value ideas flagged informed by H-000037; value-spread timing
recorded as untestable on 2001+ history before any return). Large caps, SPY-hedged.

| ID | Hypothesis | Train (net/holding, Sharpe, p HAC / random) | Validation 2013–18 | Result |
|---|---|---|---|---|
| H-000039 | top 20% value+momentum rank, monthly | +0.17%, 0.28, 0.15 / 0.69 | −0.43%, −0.94, 0.99 / 0.92 | REJECTED (screen: p) |
| H-000040 | cheapest fifth B/M with Piotroski F ≥ 8, quarterly | +1.78%, 0.47, 0.06 / 0.07 | −1.01%, −0.57, 0.94 / 0.25 | REJECTED (screen: p, narrowly) |
| H-000041 | bottom 20% composite issuance (buybacks) | +0.69%, 0.37, 0.03 / 0.89 | +0.04%, 0.01, 0.49 / 0.00 | REJECTED (screen: random p) |
| H-000042 | bottom 20% asset growth | +0.49%, 0.25, 0.18 / 0.84 | −0.81%, −0.61, 0.94 / 0.52 | REJECTED (screen: p) |
| H-000043 | bottom 20% accruals | +1.08%, 0.48, 0.05 / 0.21 | −0.67%, −0.40, 0.82 / 0.45 | REJECTED (screen: p, narrowly) |

Reading: neither value fix worked in large caps; every accounting signal's excess over SPY in
2002–12 was mostly the equal-weight effect (no better than random large caps), and all but buybacks
lost in 2013–18. Published large-cap anomalies have not survived here.

**Program 7 (2026-12-12, owner request): small-cap Piotroski and accruals, H-000044…45, both
REJECTED; untouched test not opened.** The two near misses of program 6 on `us_small_pit`, where the
papers found them strongest; same parameters, IWM hedge, `retail_smallcap` costs, flagged informed by
H-000040/H-000043 (`docs/VALUE_PROTOCOL.md`). New feature `bm_rank_small` (B/M rank within cap ranks
1,001–3,000). Coverage (counts only): F ≥ 8 cheap small caps median ~10 names, at times 1–2.

| ID | Hypothesis | Train (net/holding, Sharpe, p) | Validation 2013–18 | Result |
|---|---|---|---|---|
| H-000044 | cheapest fifth B/M (small) with F ≥ 8, quarterly | +3.02%, 0.77, 0.003 | −0.30%, −0.16, 0.67 (mdd −37%) | REJECTED (validation: net, Sharpe, walk-forward, DSR 0.60, outliers) |
| H-000045 | bottom 20% accruals (small) | +0.08%, 0.10, 0.62 | +0.33%, 0.14, 0.37 | REJECTED (screen: p) |

Reading: Piotroski repeats the value pattern (strong to 2012, gone after) on a thin book; accruals has
no effect in small caps, so the large-cap near miss was likely partly luck.

**Program 8 (2026-12-12, owner request): Buffett-style composite, H-000046, REJECTED at screening.**
Top 20% of large caps by equal-weighted rank of low 252-day beta, gross profitability and B/M
(`buffett_rank`), annual rebalance, 0.7x SPY hedge (book beta 0.68 in a counts-only check). Train net
+5.6%/holding-year, Sharpe 0.98, HAC p 0.003, but hedged random large caps +6.1% (random p 0.55);
validation +0.27% vs random −0.21% (p 0.17). Selection added nothing beyond equal-weighting.

**Program 9 (2026-12-12, owner request): intraday momentum, H-000047, REJECTED at screening.** First
minute-bar hypothesis. New: `research/intraday.py` (cache-only reader of Tiingo IEX minute bars,
window prices with 5-minute guards and early closes, dividend-neutral previous close, template
`intraday_window`), loader `intraday_etfs` (SPY/QQQ/IWM; development loads bars through 2018 only;
the untouched loader reads past 2018). Own split `INTRADAY_SPLIT` (train 2017, validation 2018),
retail_etf costs. Trade 15:30→close in the sign of previous close→10:00 (Gao, Han, Li & Zhou 2018).
Train gross −0.006%/trade, net −0.066% (752 trades, HAC p 1.0); validation gross +0.002%, net −0.058%
(689 trades). No gross edge in either year; costs ~6 bps a day dominate. Underpowered by design.

**Program 10 (2026-12-14, owner request): every stock hypothesis on small caps + new small-cap ideas,
H-000048..076, ALL 29 REJECTED.** 25 replications of large-cap/S&P 500 hypotheses on `us_small_pit`
(IWM hedge, small-cap costs; tagged `small_cap_replication:of=…`) and 4 new ideas: 13F neglect and
neglected-stock momentum (Sharadar SF3A, `ATTENTION_SPLIT`), microcap earnings drift and microcap insider
buys (new `us_micro_pit` universe, `retail_microcap` costs ~1.5%/round trip). Details and counts-only
checks in `docs/VALUE_PROTOCOL.md`. Dependencies pinned back to pandas 3.0.6 / scikit-learn 1.9.1 /
numpy 2.5.3 after an accidental upgrade.
Results: 28 rejected at screening; H-000064 (small-cap large House buys) passed screening (train +25%/yr, p 0.04) and
failed validation (-21%/yr). Kotegawa on small caps lost 25-60%/yr (costs on 1-5 day holds). Near misses: small Buffett
(p 0.058), small quality+value (HAC p 0.035, random p 0.09), microcap earnings drift (train +6.2%/yr net, random p 0.001,
HAC p 0.085; validation +14%/yr). None can be promoted; the 2019+ vault stays closed.

**Status page:** `quantlab status-page --serve` → http://127.0.0.1:8766 (also `/status` in the main
dashboard). Shows running work with progress (activity log `data/status/activity.json`, written by
`quantlab activity …` and by `research evaluate`), the intraday backfill, the research funnel, and
every hypothesis with a plain-English reason (`docs/hypothesis_notes.json`, keep it updated).

## 2. What is built

| Component | Module | Status |
|---|---|---|
| Config from env vars, `.env.example` | `config.py` | IMPLEMENTED, TESTED |
| Provenance labels/flags, dataset hashing | `provenance.py` | IMPLEMENTED, TESTED |
| NYSE calendar, bar availability timestamps (early closes) | `calendar.py` | IMPLEMENTED, TESTED |
| Canonical schemas (11 tables) | `data/schemas.py` | IMPLEMENTED (bars/actions/earnings/macro/options exercised) |
| Provider interface | `data/providers/base.py` | IMPLEMENTED, TESTED |
| Synthetic market (SIMULATED; GARCH, regimes, splits, dividends, earnings, VIX-like; planted effects) | `data/providers/synthetic.py` | IMPLEMENTED, TESTED |
| Stooq / Tiingo / FRED-ALFRED / Cboe adapters | `data/providers/free.py` | parsers TESTED on fixtures; **live fetch never run** |
| Local CSV loader (for purchased data) | `data/providers/local_csv.py` | IMPLEMENTED, untested |
| Validation | `data/validation.py` | IMPLEMENTED, TESTED |
| Write-once versioned store + DuckDB | `data/store.py` | IMPLEMENTED, TESTED |
| PIT forward total-return adjustment | `data/adjust.py` | IMPLEMENTED, TESTED (matches simulator truth to 1e-10) |
| PIT frames / as-of joins (vintages) | `data/pit.py` | IMPLEMENTED, TESTED |
| PIT universes | `data/universe.py` | IMPLEMENTED, TESTED |
| Feature library (24 families) + automatic truncation test | `features/` | IMPLEMENTED, TESTED |
| Cost model, portfolio engine, event-trade engine, metrics, benchmarks | `backtest/` | IMPLEMENTED, TESTED |
| Event study | `backtest/event_study.py` | IMPLEMENTED, lightly tested; no earnings data source yet |
| Statistics (HAC, bootstrap, permutation, random-entry, effective N, BH/BY/Holm, PSR/DSR, IC, Bayes) | `stats/` | IMPLEMENTED, TESTED incl. size/power calibration |
| Append-only hash-chained registry (thread-safe) | `research/registry.py` | IMPLEMENTED, TESTED |
| Hypothesis pre-registration + lifecycle; acceptance criteria frozen into hash | `research/hypotheses.py`, `acceptance.py` | IMPLEMENTED, TESTED |
| Split plan, embargo, purging, walk-forward; test vault | `research/splits.py`, `vault.py` | IMPLEMENTED, TESTED |
| Strategy templates (threshold/quantile events, state positions, overnight/intraday segments) | `research/strategies.py` | IMPLEMENTED, TESTED |
| Validation pipeline + one-shot untouched test | `research/pipeline.py` | IMPLEMENTED, TESTED (SIMULATED) |
| Measurement hypotheses (VRP, conditional forward) | `research/measurements.py` | IMPLEMENTED, TESTED |
| Signal catalog + enforced status machine | `research/catalog.py` | IMPLEMENTED, TESTED |
| Research program v1; budgeted generator; calibration | `research/program.py`, `generator.py`, `calibration.py` | IMPLEMENTED, TESTED |
| Relative-value toolkit (rolling corr, Engle–Granger, PIT spreads/z, half-life, PCA residuals, clustering) | `research/relative_value.py` | IMPLEMENTED, TESTED — not yet wired into hypothesis templates |
| ML benchmarks (walk-forward logistic / gradient boosting, OOS evaluation vs baselines, calibration, permutation importance, PDP) | `research/models.py` | IMPLEMENTED, TESTED — not yet wired into the pipeline |
| Monte Carlo ($100–$100k; fixed costs, min size, ruin, stressed) | `montecarlo/simulate.py` | IMPLEMENTED, TESTED |
| Options: BSM, Greeks, IV (no-arb bounds), CRR American, parity (bid/ask), expected & event moves, RND, payoffs, multi-leg, chain analytics, conservative option trade simulator | `options/` | IMPLEMENTED, TESTED on model/simulated chains; **no historical option data** |
| Risk: VaR/ES/CF, exposures, fractional Kelly on lower-bound edge, ruin, RiskGate | `risk/` | IMPLEMENTED, TESTED |
| Signal combination (no double counting) + fractional-Kelly portfolio | `portfolio/combine.py` | IMPLEMENTED, TESTED |
| Current opportunities (NO TRADE explicit) | `research/opportunities.py` | IMPLEMENTED, exercised via dashboard (SIMULATED) |
| Research Analyst: fact layer, research & 14-section strategy reports (plain/quant), change-since-last, assistant | `analyst/` | IMPLEMENTED, TESTED |
| Dashboard (11 pages, local, read-only except report generation) | `dashboard/app.py` | IMPLEMENTED, smoke-TESTED, screenshots checked light/dark |
| Paper broker, forward ledger, forward-vs-history, CUSUM degradation, LIVE_ELIGIBLE check, live lock | `paper/` | IMPLEMENTED, TESTED; no real-time quote feed |
| CLI | `cli.py` | IMPLEMENTED; `data fetch`, `fetch-macro`, `fetch-earnings` run live |
| EDGAR 8-K Item 2.02 earnings timestamps (release matched by usual reporting lag) | `data/providers/edgar.py` | IMPLEMENTED, TESTED on fixtures, run live (AAPL/MSFT/JPM/BRK-B) |
| Security master: permanent ids, dated tickers/names/exchanges, lifecycle events, listed/tradable masks | `data/security_master.py` | IMPLEMENTED, TESTED; not populated (no source) |
| **Research-integrity promotion gate (PERMANENT RULE)**: permanent principles in code; numeric thresholds pre-registered per hypothesis (`AcceptanceCriteria` v2026-09-27.2; looser-than-default needs a registered justification); INTEGRITY_FAILURE vs INSUFFICIENT_EVIDENCE; automatic + manual findings; union over record history; no override; enforced in catalog, pipeline (vault withheld), paper trading and live eligibility | `research/integrity.py`, `acceptance.py`, `catalog.py`, `pipeline.py`, `paper/forward.py` | IMPLEMENTED, TESTED (`tests/test_integrity.py`) |

Tests: `.venv/bin/python -m pytest` (from the repo root) → 218 passed (~3 min; the pipeline tests dominate).

Environment (this Mac): Python 3.12 venv at `.venv`, created with uv (`~/.local/bin/uv venv --python 3.12`,
then `uv pip install -e '.[dev,ml]'`). Resolved to **pandas 3.0.6**; the full suite passes on it.

## 3. Machinery calibration and demo (SIMULATED)

* `quantlab calibrate` (after the DSR fix): null markets 0/10 accepted; planted 1-day reversal
  (AR(1) = −0.45) 3/3 detected and accepted after the untouched test. An earlier run (0/20 nulls,
  5/5 power) predates the DSR fix but nulls failed at screening there too. 0/N bounds the
  false-positive rate only loosely (0/20 ⇒ ≤ ~14% at 95%); run more for a tight bound.
* `quantlab demo` (synthetic market with a planted 1-day idiosyncratic reversal): the two generated
  hypotheses matching the planted mechanism (1-day z-score, 1-day hold) were ACCEPTED; the 10
  mismatched variants and all eight program-v1 trading hypotheses were REJECTED; VRP measurement
  SUPPORTED (true by construction); VIX term structure INCONCLUSIVE (no VIX3M in the demo).
  Note: this synthetic path (seed 42) fell ~70% over 26 years, so "market drawdown > 20%" dominates
  its regime table — a property of that path, not a bug.
* A weaker planted effect (−0.15) is real but below costs and is correctly rejected; −0.3 failed
  screening once because a stressed regime in TRAIN hurt it. The pipeline errs toward false negatives.

## 4. What is simulated / what uses real data

Simulated: §3 (calibration, demo). Real data: program v1 development-stage results in §1.

## 5. Bugs found and fixed this session (recorded for auditability)

1. **Deflated Sharpe benchmark inflated** by heterogeneous, cost-crushed trials (empirical cross-trial
   Sharpe dispersion). Fixed: criterion uses the null sampling dispersion; empirical version kept as a
   diagnostic. Regression test added. The pre-fix demo registry was archived, not deleted
   (`data/demo_archive_dsr_bug_20260927`, local only).
2. Option trade simulator dropped trades with a missing exit quote (survivorship). Fixed: exit is
   delayed (recorded) or settled at expiry.
3. IVs from min-tick and deep-ITM quotes were trusted. Fixed: `iv_reliable` flag (bid > 0, spread <
   25%, OTM/near-ATM); surfaces use reliable quotes only.
4. Segment (overnight) strategy too slow (Python loop); vectorised.
5. Registry not usable from the dashboard's thread pool; now thread-safe.
6. **`src/quantlab/data/` was never committed** (first session): the unanchored `.gitignore` rule
   `data/` matched it, so fresh clones could not import. Recovered from
   `credit-research-lab@recover-data-package`; rule anchored to `/data/` (commit e2cc99d).
7. Tiingo adapter: symbols without corporate actions returned untyped empty frames ⇒ concatenated
   `ex_date`/`value` became object and failed validation. Fixed; also one request per symbol (5bb4ba6).
8. Store integrity check failed on data it had just saved under pandas 3 (object string columns reload
   as `str`, changing the content hash). The store now hashes the frame as Parquet returns it; regression
   test added (5bb4ba6). The pre-fix store was archived at `data/store_archive_hash_bug_20260927`.

## 6. Known limitations / open issues

- Stooq is blocked by a bot challenge (use Tiingo). FRED adapter has a working key but no v1 series use it.
- Cboe VIX3M history starts ~2009, which starves H-000008 (INCONCLUSIVE).
- **Survivorship (BLOCKING for single stocks):** Tiingo has almost no pre-2013 delisted prices and no
  index-membership history (DATA_GAPS.md G1). Current-members stock universes are enforced as
  PRELIMINARY / SURVIVORSHIP-BIASED: no promotion, untouched test withheld. Provider evaluation and
  recommendation in DATA_PROVIDERS.md. **Do not buy data without the owner's approval.**
- Security master (`data/security_master.py`): schemas/class/tests only; no source fills it yet.
- EDGAR adapter maps tickers via SEC's current map (G3); switch to CIK from the security master.
- No historical options data ⇒ option strategies cannot be backtested (analytics only). Model-priced
  chains are labelled SIMULATED and must never be used as evidence of option mispricing.
- Relative-value and ML modules are tools; no hypothesis templates use them yet.
- Event-study bootstrap treats events as independent (clustered bootstrap planned).
- Effective-N is a calendar-block heuristic.
- `turn_of_month` uses today's calendar (unscheduled historical closures were not known in advance).
- Tiingo corporate-action announcement times unknown (conservative: ex-date open).
- VIX series are timestamped close+30 min while bars are close+15 min, so VIX used at a session's
  decision time is the previous day's value — conservative, documented.
- Position-strategy "trades" (holding spells) use a spread+slippage per-side cost approximation;
  daily returns come from the full engine.
- Pipeline test runtime (~3 min) — consider a `slow` marker.
- SHAP not implemented (permutation importance and PDP are).
- Taxes / wash sales not modelled.
- The vault is a guard rail with an audit trail, not a cryptographic barrier.

## 7. Current data providers

Sharadar (2026-12-08): adapter built, free-sample dry run done (DATA_PROVIDERS.md "Decision"); paid
key not yet configured. Working live (2026-09-27): Tiingo daily bars + dividends/splits (`TIINGO_API_KEY`; free tier, keep
requests low), Cboe VIX/VIX3M (no key), FRED/ALFRED key verified (`FRED_API_KEY`), EDGAR user agent set
(`EDGAR_USER_AGENT`). Stooq: blocked by a bot challenge. Synthetic: SIMULATED.

Stored (local `data/store`): `bars_daily` 1c54f7fe8a66 (20 ETFs, 132,677 rows, from each ETF's launch to
2026-09-25; 1 warning: 3 zero-volume bars), `corporate_actions` b09f31b09981 (2,421 rows, 10 splits),
`macro_series` VIX 6479851c7c53 (9,247 rows), VIX3M 236d37344f90 (4,281 rows). Splits verified (no
spurious −50% returns); all |daily return| > 15% fall on known crisis dates. Paid options/intraday/
estimates/PIT-membership providers: interface only.

## 8. Next development tasks (in priority order)

1. ~~Get real data~~ — done 2026-09-27: `quantlab init`, `data fetch --provider tiingo`,
   `data fetch-macro`, `research register-program --name v1`, `research evaluate --all-registered`.
   Nothing in v1 reached FROZEN, so no untouched test is pending.
2. **Sharadar (in progress).** Owner decided 2026-12-08: Prices plan, full history (US$39/month or
   US$299/year; the US$29 card is the 5-year Bundle and is not enough). Built: `SharadarProvider`
   (security master keyed `SHARADAR:<permaticker>` with ticker/name/exchange history, CIKs, lifecycle
   events and delisting reasons; unadjusted bars; dividends restored to cash paid; S&P 500 intervals)
   and `quantlab data sharadar-acceptance`. **ACCEPTED 5/5 on 2026-12-08** (journal `provider_accepted`).
   **Next:** build `sp500_pit` (MembershipUniverse, kind `stock_pit`)
   with bars for every member on each date, re-point EDGAR to the master's CIKs, then run PEAD and
   Kotegawa.
2b. **Congressional trades (data merged 2026-12-10; H-000029…31 evaluated, all rejected — §1):**
   `data/providers/house.py` + `quantlab data fetch-house`; 58,100 transactions from 6,020 electronic
   House PTRs 2014–2026, 2,463 scanned PTRs counted but not parsed (no OCR); data quality in
   DATA_GAPS.md G9 (≈18k usable purchase events). Original proposal: House Clerk periodic transaction reports (free;
   yearly XML index with filing dates + one PDF per report). Signal = filing date (trades may be
   disclosed up to 45 days late), purchases only, next-open entry, hold 21/63, vs S&P 500 and random
   entries. Senate eFD left out pending the owner's decision (terms of use; Ethics in Government Act
   commercial-use restriction). Prior: likely rejected (post-2012 studies find no outperformance).
3. Built (adapter done): EDGAR 8-K Item 2.02 adapter (earnings announcement timestamps) + PEAD hypothesis via event study.
3a. **Kotegawa template** (`generator.py`, `kotegawa_ma_deviation`): buy when close is 15/20/25% below
   the 25-day SMA, hold 1/3/5 sessions, next-open entry, `retail_largecap` costs — 9 exploratory specs,
   to be registered on `sp500_pit` before any of its data is loaded. A small-cap variant (closer to
   what Kotegawa actually traded) needs a broader PIT universe built from all listed Sharadar stocks
   with a point-in-time liquidity filter, and the `retail_smallcap` cost profile.
4. Hypothesis templates for pairs/spreads (using `relative_value.py`) and ML-model hypotheses (using
   `models.py`) so they flow through the same pipeline, multiple-testing and vault.
5. Clustered (by date) bootstrap for event studies; `slow` test marker.
6. Historical options data adapter (ORATS / Cboe DataShop) → earnings straddle hypothesis
   (framed for rejection: implied moves > realised after spreads).
7. **Evidence taxonomy (future; not started).** Make three evidence classes explicit:
   1. **COMPROMISED EVIDENCE** — a material methodological/integrity defect; cannot support
      conclusions or promotion (today: `INTEGRITY_FAILURE`, grades `BIASED / …`, `PRELIMINARY / …`).
   2. **INSUFFICIENT EVIDENCE** — valid methodology, but not enough evidence to establish or reject
      the edge with the required confidence (today: `INSUFFICIENT_EVIDENCE`).
   3. **VALID NEGATIVE EVIDENCE** — methodologically valid and sufficiently informative, and the edge
      was not supported (today: plain REJECTED, not distinguished from the other two).
   Valid negative results must stay permanently linked to the hypothesis and its strategy family, so the
   automated generator (`research/generator.py`) can detect previously tested failures and avoid
   re-discovering materially equivalent rejected ideas (needs an equivalence notion over specs:
   template, universe, feature family, parameter neighbourhood, holding period).
