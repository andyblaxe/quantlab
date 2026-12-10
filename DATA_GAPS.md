# DATA_GAPS.md — data quality and coverage gaps

_Created 2026-09-27. One entry per known gap: what is missing, what it biases, how the platform
contains it today, and what would close it. Update an entry when the gap changes; never delete one —
mark it CLOSED with the date and the fix._

Severity: **BLOCKING** (research of that kind cannot produce promotable evidence) · **MATERIAL**
(biases results; flagged) · **MINOR** (documented, conservative handling in place).

## G1. Survivorship-free stock universe — BLOCKING for single-stock research

_Status 2026-12-08: remedy chosen — Sharadar Prices, full history; adapter and acceptance test built
(`data/providers/sharadar.py`, `quantlab data sharadar-acceptance`). Open until the paid key passes all
five checks. G3 is closed by the same step (CIK per security from Sharadar's master)._

**Gap.** No point-in-time list of which US stocks existed (and were index members) on each past date,
with prices for the ones that later delisted.

**What Tiingo (our current access) provides — measured 2026-09-27:**

| Item | Finding |
|---|---|
| Delisted stocks with prices | `supported_tickers.zip` lists 13,147 US stocks whose data ends before Sep 2026, but almost all ended **2013 or later** (by end year: 2008: 5, 2009: 48, 2010: 49, 2011: 81, 2012: 66, then hundreds to ~1,800 per year). |
| Pre-2013 exits | Of 20 large companies that left the S&P 500 in 2004–2012 (Bear Stearns, Lehman, Wachovia, Countrywide, National City, Merrill Lynch, Wyeth, Schering-Plough, TXU, KeySpan, Dow Jones, Ambac, WorldCom, Enron, …), **none** has full price history; Merrill Lynch has 2006-12 → 2008-12 only. |
| Identity of delisted companies | The fundamentals metadata endpoint lists 20,325 companies (12,518 inactive, incl. Lehman, Enron, WorldCom) with a permanent `permaTicker`, but on the free tier sector/industry/SIC/location fields read "Field not available for free/evaluation", and a permaTicker with no price history (Lehman) returns no bars. |
| permaTicker | Works as the ticker in `/tiingo/daily/<id>/prices` (undocumented; documented only as a search-response "placeholder"). |
| Reused tickers | 1,958 US-stock rows share a ticker. `/tiingo/daily/dell/prices` for 2010 returns **nothing**: the ticker resolves to today's Dell Technologies; the old Dell Inc. is unreachable by ticker. Wrong-company risk: `G` is Genpact (not Gillette), `WB` Weibo (not Wachovia), `CC` Chemours (not Circuit City). |
| Renames | The new ticker carries the full history (BKNG from 1999; META from 2012) **and** the old ticker's row may remain (PCLN 1999–2018): the same security can appear twice. |
| Ticker / name / exchange history | Not provided (only the current ticker per permaTicker). |
| Delisting date | Implied by the last bar / `endDate`. |
| Delisting reason, delisting return | Not provided. Metadata description starts "DELISTED -" (free text). The final bar can be a flat zero-volume placeholder (TWTR 2022-10-28 at $53.70 vs the $54.20 cash-out). |
| Historical index membership | Not provided. |
| Fundamentals | Free tier: 3 years of the DOW 30 only. |
| Search | Returns active securities only; no parameter to include delisted ones. |

**Conclusion.** Tiingo cannot materially reduce survivorship bias for any study whose sample starts
before ~2013 (the 2008–09 failures are exactly the missing ones), and has no index-membership history
at all. PEAD's EDGAR events start in 2004 and its training period ends 2012.

**Containment in the platform (enforced, 2026-09-27; part of the permanent research-integrity gate,
RESEARCH_METHODOLOGY.md §1a):**
* Universe-level flag `SURVIVORSHIP_BIASED_UNIVERSE`. Every universe must declare its kind
  (`etf`, `stock_pit`, `stock_current`); an undeclared universe is treated as `stock_current`.
* Records carrying the flag have `Evidence_Grade = "PRELIMINARY / SURVIVORSHIP-BIASED"`. The catalog
  refuses ACCEPTED, PAPER_TRADING and LIVE_ELIGIBLE for them regardless of approval, and the pipeline
  withholds the one-shot untouched test so the vault is not spent on biased data.

**To close.** A source with (a) delisted US stocks with prices back to at least 1998–2004, (b)
point-in-time index membership (S&P 500 at minimum; S&P 100 / Russell for other studies), (c) a
permanent security id with ticker history, loaded into the security master (DATA.md). See
DATA_PROVIDERS.md for the evaluation. Ideally also (d) delisting returns (CRSP only).

## G2. Delisting returns — MATERIAL for strategies that hold stocks into a delisting

**Gap.** The value a holder actually received when a stock delisted (cash-out, final OTC price,
zero in liquidation). Without it, a backtest that holds a stock through a bankruptcy delisting
silently books the last exchange close instead of a large loss.
**Available from:** CRSP (DLRET / delisting price). Norgate: explicitly not provided. Sharadar: delist
events and acquisition counterparties, not returns.
**Containment:** the security master has `delisting_return`/`delisting_value` columns (NaN until a
source fills them). Planned rule: when unknown, bankruptcy/regulatory delistings are booked at −100%
for the remaining position in stress tests, and results report the share of trades affected.

## G3. EDGAR ticker → CIK map is current-only — MATERIAL (depends on G1)

**Gap.** `company_tickers.json` maps today's tickers, so delisted issuers' earnings events cannot be
fetched by ticker. The EDGAR submissions themselves exist for delisted CIKs.
**To close:** resolve CIK from the security master (CIK as a dated identifier; Sharadar exposes SEC
filing links per permaticker) and fetch by CIK instead of ticker.

## G4. ETF universes chosen with hindsight — MINOR

The v1 ETF sets are funds that exist today. ETFs that closed are absent. The sector SPDRs and the
index ETFs existed throughout their samples, so the bias is small. Tiingo's provider-level
`SURVIVORSHIP_RISK` flag remains on these results, but they are not promotion-blocked.

## G5. Earnings estimates / surprises — BLOCKING for estimate-based signals

No consensus estimates, so PEAD must proxy surprise by the announcement-window abnormal return.
Needs I/B/E/S, Zacks, Estimize or similar.

## G6. Historical options data — BLOCKING for option strategies

Unchanged from PLAN.md §11. Model-priced chains are SIMULATED and never evidence.

## G7. Announcement timing precision — MINOR

EDGAR acceptance time can trail the wire release by minutes to hours; day 0 may be one session late
(never early). Event windows should start at day −1.

## G8. Intraday data is IEX-only and survivorship-biased — MATERIAL for intraday research

_Added 2026-12-09._ The free minute bars (Tiingo IEX, `quantlab data fetch-intraday`; Alpaca IEX stub)
start 2016-12-12, carry **IEX-only volume** (a few percent of consolidated volume) and IEX prices (no
auction prints; empty minutes are filled with zero-volume bars), and have no delisted universe. The
free plan's 50 requests/hour and 1 GB/month allow ≈ 4 symbol-years per hour and ≈ 90–140 per month.
**Containment:** every dataset carries `PARTIAL_VOLUME` and `SURVIVORSHIP_RISK`; use it only for
price-path studies on liquid ETFs/mega caps (DATA_PROVIDERS.md, "Intraday"). **To close:** a
consolidated (SIP) minute-bar source with delisted symbols — e.g. Massive/Polygon (paid), Alpaca SIP
(paid for recent data). Sharadar has no intraday data.

## G9. Congressional trades (House PTRs) — MATERIAL for disclosure-based signals

_Measured 2026-12-09 on the full House Clerk archive 2013–2026 (`quantlab data fetch-house`; store
versions `congress_trades@bf98012b…`, `congress_filings@9e972c9f…`). Senate not covered (out of scope)._

**Gap.** (a) 29% of periodic transaction reports are paper scans with no text layer — their
transactions are missing from `congress_trades` (OCR not done). (b) Trades are disclosed late, so the
tradable signal is the filing, weeks after the trade. (c) Not every disclosed asset maps to a listed
US security.

**Per index year** (filings = PTRs in the yearly index; transactions only from electronic filings;
"resolved" = ticker mapped to a Sharadar `security_id`; lag = filing date − trade date, calendar days,
negative/invalid dates excluded):

| year | PTR filings | electronic | scanned | transactions | % with ticker | % resolved (of ticker) | % resolved (of all) | lag median | lag p90 | % lag > 45 d | purchases | sales | exchanges |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2013 | 8 | 0 | 8 | 0 | – | – | – | – | – | – | 0 | 0 | 0 |
| 2014 | 708 | 285 | 423 | 1,930 | 85.9 | 96.4 | 82.8 | 27 | 193 | 19.0 | 961 | 954 | 15 |
| 2015 | 728 | 390 | 338 | 3,952 | 77.7 | 94.0 | 73.1 | 26 | 45 | 10.0 | 1,999 | 1,903 | 50 |
| 2016 | 765 | 450 | 315 | 3,943 | 73.4 | 94.2 | 69.2 | 26 | 53 | 13.7 | 1,954 | 1,885 | 104 |
| 2017 | 801 | 506 | 295 | 3,838 | 76.4 | 93.6 | 71.5 | 28 | 226 | 18.7 | 2,192 | 1,565 | 81 |
| 2018 | 830 | 533 | 297 | 4,284 | 77.9 | 91.7 | 71.4 | 26 | 257 | 21.0 | 2,316 | 1,910 | 58 |
| 2019 | 683 | 520 | 163 | 5,272 | 85.3 | 91.4 | 78.0 | 28 | 45 | 9.9 | 2,493 | 2,744 | 35 |
| 2020 | 733 | 596 | 137 | 6,995 | 90.9 | 93.2 | 84.7 | 28 | 170 | 19.2 | 3,472 | 3,432 | 91 |
| 2021 | 680 | 565 | 115 | 5,541 | 90.6 | 96.7 | 87.6 | 29 | 543 | 29.1 | 2,909 | 2,614 | 18 |
| 2022 | 624 | 505 | 119 | 3,625 | 86.3 | 96.0 | 82.9 | 28 | 352 | 16.2 | 1,827 | 1,780 | 18 |
| 2023 | 460 | 388 | 72 | 4,211 | 85.8 | 85.6 | 73.5 | 31 | 47 | 10.5 | 1,760 | 2,437 | 14 |
| 2024 | 451 | 394 | 57 | 2,738 | 81.3 | 95.8 | 77.9 | 24 | 297 | 17.0 | 1,445 | 1,270 | 23 |
| 2025 | 515 | 449 | 66 | 7,667 | 90.2 | 96.8 | 87.2 | 28 | 65 | 16.2 | 3,836 | 3,808 | 23 |
| 2026 | 497 | 439 | 58 | 4,104 | 85.0 | 96.8 | 82.2 | 25 | 173 | 14.8 | 1,961 | 2,098 | 45 |
| **all** | **8,483** | **6,020** | **2,463** | **58,100** | **84.6** | **94.0** | **79.5** | **28** | **142** | **16.8** | **29,125** | **28,400** | **575** |

(2026 = filings through 2026-12-08. "Sales" includes partial sales: 7,268 of 28,400.)

**Parse quality (electronic filings).** All 6,020 electronic filings had a recognisable transaction
table and yielded transactions. In every filing the number of parsed rows equals the number of
"date date $amount" patterns in its text (0 mismatches). 2 rows lack an amount, 0 lack asset text,
67 have an invalid trade date or one after the filing date. Spot checks of random rows matched the
PDFs. The text layer is rebuilt from PDFKit's per-line page coordinates: its plain reading order
detached transaction rows from their asset cells in ~1% of rows (fixed before measuring).
Asset-type codes (`[ST]`, `[GS]`, …) appear only from 2018; earlier rows have `asset_type = ""`.

**Unresolved tickers** (6% of rows with a ticker): mostly foreign OTC symbols (5 letters ending in
F/Y — 5.1% of tickered rows, 13.9% in 2023 from one heavy foreign-stock filer), which Sharadar does not
cover. Resolution uses the ticker as of the trade date, then as of the filing date (filers sometimes
write the later ticker, e.g. GOOGL for a January 2013 trade), trying BRK.B / BRK-B / BRK/B spellings.
Rows without a ticker (15%) are mostly municipal/treasury/corporate bonds, mutual funds and private
holdings — out of scope for a stock signal anyway.

**Timestamps.** The index gives only a filing date. The PDF's HTTP `Last-Modified` (known for 100%
of filings) shows electronic reports are posted on the filing date (98.8%; 1.1% posted after the
next session's open). Scans are posted a median 2 days later (p90 6 days); 80% of them appear after
the "next open after filing date". `available_at` therefore takes the later of the two. Using the
filing date alone would have been look-ahead for most scanned filings.

**Other caveats.**
* Amendments: 658 rows are marked Amended and 55 Deleted (exclude Deleted). 451 groups of
  content-identical transactions appear in more than one filing (re-filed reports) — deduplicate on
  (member, ticker, trade date, type, amount, owner), keeping the earliest `available_at`.
* Concentration: 343 members filed transactions; the top 5 account for 24% and the top 10 for 36%
  of rows (similar for usable purchases). Results should be checked with per-member caps or
  member-clustered standard errors.
* Owner: SELF 48%, joint 27%, spouse 22%, dependent child 4%.
* Amounts are ranges (mostly $1,001–$15,000), a few filers give exact amounts (`amount_low = amount_high`).
* Filing lag is heavy-tailed: 17% of trades are disclosed more than 45 days after the trade (the
  legal limit; late filings are common), p90 142 days.

**Usable sample for a "buy on disclosure" test:** 22,520 resolved stock/ETF purchases (not Deleted),
17,949 distinct (filing, security) events, 2,411 distinct securities, 216 members, 645–2,641 events
per filing year (2014–2026). Median trade→filing lag for these purchases: 28 days (p90 229, 20% > 45 days).

**Containment.** Signal time is `available_at` (never `tx_date`). Scanned filings are listed in
`congress_filings` (`text_status = "scanned"`) so their share is visible per year. The sample over-
represents members who file electronically (scans were 36–60% of filings 2014–2018, 12–19% since 2021).

**To close.** OCR the 2,463 scanned filings (raw PDFs are cached under `data/raw/house/ptr/`), and
check it against a sample transcribed by hand; add a Senate source if the owner decides the terms of
use allow it.
