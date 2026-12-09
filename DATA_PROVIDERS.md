# DATA_PROVIDERS.md — survivorship-free equity data: evaluation

_Researched 2026-09-27 (updated same day: Sharadar prices, EODHD, Massive, requirements, acceptance test).
Updated 2026-12-08: **owner decision — Sharadar Prices plan, full history** (the owner subscribes and
pays; nothing is bought by the assistant). Prices and terms change; confirm before buying._

## Decision (2026-12-08)

* **Plan: Sharadar Prices, Full History — US$39 / month or US$299 / year.** Tables: tickers, actions,
  sp500, stocks, funds, metrics, descriptions. The cheaper "from US$29" card on the subscribe page is
  the **Bundle with 5 years of history** (≈2021–2026): it would miss every pre-2013 delisting and cut
  PEAD to five years, so it does not meet requirement 1. Bundle full history is US$69 / month.
* **Licence points that shape the code** (personal-use terms, from sharadar.com/llms.txt):
  * a model on the subscriber's own machine may process the data; a hosted AI service may only see
    limited excerpts — never a full table, a security's full history or a bulk file. The adapter keeps
    bulk files under `data/raw/sharadar/` (git-ignored) and the acceptance test prints aggregates only;
  * data may be kept after the subscription ends only after an annual plan or twelve paid monthly
    periods. A one-month trial means deleting the data on cancellation; the annual plan (US$299, less
    than 8 months at US$39) keeps it.
* **Adapter:** `data/providers/sharadar.py` (`SharadarProvider`), key `SHARADAR_API_KEY`. Acceptance
  test: `quantlab data sharadar-acceptance` (`data/acceptance.py`).
* **Free-sample dry run (test-api-key, 2026-12-08):** the full `tickers` master downloads (31,259
  priced securities, 18,512 delisted, CIK on 30,654), including Lehman (`LEHMQ`, 1997-12-31 →
  2008-10-15) and Washington Mutual (`WAMUQ`, → 2008-10-30). Check 2: DELL 2010 → Dell Inc and DELL
  2020 → Dell Technologies, WB 2007 → Wachovia, T 2004 → old AT&T Corp resolve correctly; PCLN, LEH,
  WM (2007) and FB fail only because the sample has no ticker-change actions. Check 4 on the overlap:
  raw closes for AAPL/MSFT/JPM match Tiingo exactly (median and p99 |Δ| 0.0000%, 769 sessions) and
  12/12 dividends match. Pre-2013 prices and S&P 500 history need the paid key.

### Acceptance — **ACCEPTED 5/5** (2026-12-08, after switching to the Prices plan)

1. pre-2013 exits: 10/10 complete to their last session (Lehman 2,715/2,715 sessions, Bear Stearns,
   WaMu, Wachovia, Countrywide, Merrill, Circuit City, Enron, WorldCom, old GM);
2. tickers by date: 8/8; 3. S&P 500: 500–505 members on 115 snapshots, 0 mismatches;
4. vs Tiingo 2005–2024: AAPL, MSFT, JPM, XOM, SPY raw closes median |Δ| 0.0000%, actions 98–100%
   (values compared within 0.1%: un-adjusting split-restated dividends carries vendor rounding);
5. CIK 996/996. Recorded in the registry journal (`provider_accepted`).

### First acceptance run with the owner's key (2026-12-08) — 3/5, NOT ACCEPTED

The key's subscription is the **Fundamentals** plan (full history: tickers, actions, sp500,
fundamentals, daily, events), not **Prices** — both are US$39/month at full history. Bulk status is
refused for `stocks`, `funds` and `metrics`; price requests outside the free sample return "Exceeds
free tier". Results:

1. pre-2013 exits — **not testable** (no price entitlement);
2. reused/renamed tickers — **PASS 8/8** (DELL 2010/2020, PCLN, WM 2007 = Washington Mutual, LEH, WB,
   FB, T 2004 = old AT&T);
3. S&P 500 membership — **PASS**: 500–505 members on all 115 quarterly snapshots since 1998, 0
   disagreements between add/remove intervals and snapshots;
4. Tiingo agreement — MSFT and JPM agree (median |Δclose| 0.0000%, 80/80 actions); AAPL closes agree
   but actions 50/56 (to investigate once prices are entitled); XOM and SPY not entitled;
5. CIK coverage — **PASS 996/996** S&P 500 members since 2003.

Master: 31,259 securities, 18,512 delisted, ticker history for 10,130. Five tickers (BPAC, GNCI, NORD,
RIF, SPP) have overlapping dated claims in Sharadar's own actions; their overlapping days are made
unresolvable rather than guessed. **Next:** switch the subscription to Prices (or Bundle full, US$69)
and rerun `quantlab data sharadar-acceptance`.

## Requirements (from DATA_GAPS.md G1–G3)

1. Delisted US stocks with daily prices back to ≤ 2004 (PEAD) and ideally ≤ 1998.
2. Point-in-time index membership (S&P 500 minimum; S&P 100, Russell 1000/2000 useful).
3. Permanent security id with ticker/name history.
4. Corporate actions (splits, dividends) and lifecycle events (delistings with reasons, M&A,
   bankruptcy).
5. Works on this Mac and later in the cloud from Python, without re-architecting.
6. Desirable: delisting returns, PIT fundamentals, CIK cross-reference.

## Data requirements by research line

| Research line | Needs | Tiingo today |
|---|---|---|
| ETF program v1 (trend, reversal, calendar, VRP) | ETF daily bars + actions since launch; Cboe VIX | **met** (ETFs didn't delist; G4 minor) |
| PEAD on large caps (EDGAR events from 2004) | PIT index membership from ≥ 2003 (warm-up); daily bars incl. delisted members from 2003; splits/dividends; delisting dates and reasons; ticker history; CIK per security for EDGAR | **not met** (G1, G3) |
| Cross-sectional stock factors / relative value | as PEAD, plus PIT fundamentals by filing date; ideally delisting returns | not met |
| Option strategies | historical option bid/ask | not met (G6; separate vendor) |

Minimum to unblock PEAD: **PIT S&P 500 membership + delisted daily bars + actions + ticker history +
CIK**, from 2003. S&P 100 membership is *not* required: the pre-registered PEAD universe can be the
PIT S&P 500 (decided before any evaluation, so no bias). Delisting returns are desirable, not
blocking, provided the planned conservative rule (DATA_GAPS G2) is applied.

## Comparison

| | Tiingo (current, free) | Norgate Data Platinum | Sharadar (sharadar.com / Nasdaq Data Link) | CRSP |
|---|---|---|---|---|
| Delisted stocks with prices | mostly 2013+ only (see DATA_GAPS G1) | yes, back to 1990 (Diamond: 1950); 25,222 delisted securities 1950 → Sep 2022 | yes; >21,000 active + delisted tickers, prices from 1998 | yes; the reference dataset (>36,000 securities), from 1925 |
| PIT index membership | none | S&P 500 (1957), S&P 100 (1989), S&P 400/600, Russell 1000/2000/3000 (1990), Nasdaq-100, DJIA | S&P 500 additions/removals + quarterly snapshots (1998) only | CRSP indices; S&P 500 membership in CRSP/Compustat products via WRDS |
| Permanent id | permaTicker (undocumented in price API) | `assetid` — stable through symbol/name/exchange changes and delisting | `permaticker` | PERMNO / PERMCO |
| Ticker history | no | yes (via assetid) | yes (ACTIONS `tickerchangefrom/to`) | yes |
| Delisting reason | no | **no** (stated in their FAQ) | yes (ACTIONS: `delisted`, `acquisitionby`, `mergerto`, `bankruptcyliquidation`, `regulatorydelisting`, `voluntarydelisting`, …) | yes (delisting codes) |
| Delisting return | no | **no** | no | **yes** (DLRET) |
| Fundamentals | DOW 30, 3 y (free) | no | yes, PIT by filing date (SF1, 1990+) | via Compustat (separate) |
| Access / OS | REST API | **Windows-only** Norgate Data Updater; Python `norgatedata` package reads its local database (Mac: Windows VM) | REST API / bulk export, any OS, cloud-friendly | WRDS (institutional) or direct CRSP licence |
| Cost | free tier (low request limits) | **US$630 / year** (US$346.50 / 6 months); Diamond US$787.50 / year | Personal-use licence (sharadar.com/subscribe): **Prices plan** (tickers, actions, sp500, stocks, funds, metrics) full history **US$39 / month**; **Bundle** (adds PIT fundamentals, events, insiders, holdings) full history **US$69 / month or US$499 / year**. Professional use: via Nasdaq Data Link, separate pricing | institutional pricing; not realistic without a university/WRDS affiliation |

Sources: [Norgate packages & prices](https://norgatedata.com/stockmarketpackages.php),
[Norgate content tables](https://norgatedata.com/data-content-tables.php),
[Norgate FAQ](https://norgatedata.com/data-package-faq.php),
[Norgate Data Updater](https://norgatedata.com/ndu-overview.php),
[norgatedata on PyPI](https://pypi.org/project/norgatedata/),
[Sharadar bundle](https://data.nasdaq.com/databases/SFA), [Sharadar prices](https://sharadar.com/prices),
[QuantRocket Sharadar summary](https://www.quantrocket.com/pricing/data/sharadar/),
[CRSP US Stock Databases](https://www.crsp.org/research/crsp-us-stock-databases/),
[Tiingo fundamentals docs](https://www.tiingo.com/documentation/fundamentals),
[Tiingo search docs](https://www.tiingo.com/documentation/utilities/search).

### Also evaluated and not recommended as the primary source

* **EODHD** — delisted US prices "mostly from Jan 2000", but S&P 500 membership history only from
  **4 April 2012** (S&P 400/600 from 2012, S&P 100 from 2013), so it cannot build the 2003–2012
  universe; delisted tickers use the plain ticker (e.g. `ATVI.US`) with no documented permanent id
  or handling of reused tickers. ([delisted data](https://eodhd.com/financial-apis/delisted-stock-companies-data-2),
  [S&P 500 constituents](https://eodhd.com/financial-apis-blog/sp-500-historical-constituents-data))
* **Massive (formerly Polygon.io)** — survivorship-free US stocks with delisted tickers, FIGI/CIK
  reference data and ticker events, but 20+ years of history needs **Stocks Advanced at US$199 /
  month** (US$2,388 / year; Starter US$29 = 5 years, Developer US$79 = 10 years), and I could not
  verify historical index membership. Worth revisiting for intraday data later.
  ([pricing](https://massive.com/pricing))
* **Tiingo paid tiers** — the gap is in Tiingo's coverage (its supported-tickers file lists all
  covered securities), not the request tier, so upgrading would not add pre-2013 delisted prices
  (inference from the file; not confirmed with Tiingo).

## Recommendation

**Primary (adopted 2026-12-08, pending acceptance): Sharadar Prices plan, full history (US$39 / month or US$299 / year, personal use).** It meets every
requirement for PEAD (table above) *and* the Mac/cloud requirement: REST/bulk access from Python on
any OS, permaticker, ticker history, delisting events with reasons and acquisition counterparties,
PIT S&P 500 additions/removals and quarterly snapshots since 1998, prices since 1998. Upgrade to the **Bundle** (US$69 / month or
US$499 / year) only when PIT fundamentals are needed. Gaps: S&P 500 is the only membership history,
and no delisting returns. Licence is personal use; re-check terms before any commercial use.

**Alternative: Norgate Platinum (US$630/yr)** if the Sharadar quote is high or broader index history
(Russell, S&P 100/400/600) matters more than portability. Best index coverage for the price, but it
needs a Windows VM on this Mac and ties research to a desktop process, which conflicts with a later
cloud deployment. No delisting reasons or returns.

**CRSP** only if a university/WRDS affiliation is available; it is the only source of delisting
returns and the academic reference, but not practical to license individually.

**Not recommended:** building the historical universe from Tiingo — it cannot supply the pre-2013
delisted prices, and it has no membership history.

## Acceptance test before relying on any new provider

Subscribe month-to-month first (owner's approval required), run these checks, and keep the result in
the registry. The provider is adopted only if all pass:

1. **Pre-2013 exits have full daily history:** Bear Stearns, Lehman, Wachovia, Countrywide, National
   City, Merrill Lynch, Wyeth, Schering-Plough, TXU, KeySpan, Dow Jones, Ambac, WorldCom (to 2002),
   Enron (to 2001) — each with a delisting date and, where offered, a reason.
2. **Reused and renamed tickers resolve by date:** old Dell (to 2013) vs Dell Technologies (2018+);
   PCLN → BKNG as one security; G (Gillette vs Genpact), WB (Wachovia vs Weibo), CC (Circuit City vs
   Chemours).
3. **PIT S&P 500 membership** reproduces known changes (e.g. Lehman removed Sept 2008) and has ~500
   members on random dates 2003–2026.
4. **Prices and actions** agree with Tiingo on overlapping active securities (splits, dividends,
   closes within tolerance), and pass `data/validation.py` without forced saves.
5. **CIK** is available for ≥ 95% of S&P 500 members 2004–2026, so EDGAR events can be fetched by CIK.

## Migration contract (so the switch touches only an adapter)

A new vendor is one class implementing `DataProvider` (`data/providers/base.py`):

* `get_security_master()` → `securities`, `security_identifiers`, `security_events` with ids
  namespaced by vendor (`SHARADAR:<permaticker>`, `NORGATE:<assetid>`, `CRSP:<permno>`).
* `get_daily_bars`, `get_corporate_actions`, `get_index_membership` keyed by that id in the
  `symbol` column.
* Universes are declared `stock_pit` (MembershipUniverse over `index_membership`) and bars come from
  every security listed on each date (`SecurityMaster.listed_on`), not from today's ticker list.

The panel's columns are security ids, so features, strategies, backtests, statistics, the catalog
gate and the reports are unchanged. Only display code maps ids back to the ticker valid on each date
(`SecurityMaster.attribute`).
