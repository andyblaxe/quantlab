# Value-investing track: how to study it without fitting the past

_Written 2026-12-11, before any value-track result was computed._

## The problem

We have already seen how value did here. H-000037 (cheapest large caps by earnings yield) made
money in 2002-2012 and lost in 2013-2018, and H-000038 (profitable + cheap) did the same. Any
value idea chosen *now* is at risk of being picked because it would have avoided that 2013-2018
loss. That is fitting the past, even with nobody tuning a parameter.

## Rules for the value track

1. **Only ideas published before 2013.** Their authors could not have seen our validation years
   (2013-2018) or the untouched test (2019+). Papers written after value's 2007-2020 slump
   (e.g. intangible-adjusted book value, 2020-2022) were designed to explain that slump, so on our
   data they would be judged on the very period that inspired them. They are excluded.
2. **Parameters come from the papers, not from our data.** The same quintiles, holding periods,
   score cut-offs and value measure (book-to-market, the original Fama-French definition). Our
   only choices are project conventions used everywhere: large caps, quarterly rebalancing
   (monthly when momentum is involved), and an SPY hedge.
3. **Every variant we considered is written down.** There were three. The two that can be tested
   are registered in one family, and the multiple-testing correction covers them. The third is
   recorded below with the reason, decided before any return was seen. Nothing is evaluated and
   then quietly dropped.
4. **Flagged as informed.** `generated_by` marks them as chosen after H-000037's results. A pass
   on 2013-2018 is therefore weaker evidence than usual, and the one-time 2019+ test is the
   verdict.
5. **Pass rules unchanged.** Same thresholds as every other hypothesis; nothing loosened.

## The ideas

| Idea | Source | Why it might hold up where plain value failed |
|---|---|---|
| Value + momentum | Asness 1997; Asness, Moskowitz & Pedersen 2013 | Cheap stocks that have started rising, not falling knives. The two effects are negatively correlated, so the mix is steadier. |
| ~~Value only when the value spread is wide~~ (not registered, see below) | Asness, Friedman, Krail & Liew 2000; Cohen, Polk & Vuolteenaho 2003 | Value tends to pay most when cheap stocks are unusually cheap relative to expensive ones. Uses only past spreads to decide. |
| Piotroski F-score | Piotroski 2000 | Among cheap stocks, buy only financially improving ones (profits, cash flow, less debt, no new shares). Filters out value traps. |

**Value-spread timing was considered and not registered (decided before any return was computed).**
Its signal compares today's spread with the spread's own history, and our history starts in 2001.
A data check (no returns) showed the spread above its 2001-onwards median continuously from 2008 to
2018. In those years the "timed" book would be plain value, already tested as H-000037. The papers
measured the spread against decades of history, which we do not have. Changing its rules until it
switched more often would be fitting, so it is recorded as untestable here instead. (The generic
`gate` option it needed is kept in `quantile_portfolio`.)

**Piotroski is thin:** the cheapest fifth of large caps with F-score 8-9 is 4-24 stocks at a time.
The paper's cut-offs are kept; the neighbours (F >= 7, F = 9) show how sensitive that is.

## New non-value ideas registered alongside

All three are accounting signals, published before 2013, tested on large caps, rebalanced
quarterly, and SPY-hedged: low net share issuance (buybacks; Daniel & Titman 2006; Pontiff &
Woodgate 2008), low asset growth (Cooper, Gulen & Schill 2008) and low accruals (Sloan 1996).
Published anomalies lose about a third of their returns after publication (McLean & Pontiff 2016),
so expectations should be modest.

## Program 7: small-cap versions (H-000044..45, registered 2026-12-12)

The two large-cap signals that came closest (Piotroski, p 0.06; accruals, p 0.052) were re-registered
on small caps (`us_small_pit`, market-cap ranks 1,001-3,000), where the original research found both
effects strongest: Piotroski (2000) in small, thinly traded, little-followed firms; accruals across
sizes but larger among small firms (Fama & French 2008). Same rules as above: the papers' parameters
(cheapest fifth by book-to-market within the small-cap band, F-score 8-9; bottom fifth by accruals),
quarterly rebalancing, short IWM against the long book, small-cap costs (about 5x the large-cap
spread and slippage per trade). Flagged as informed by H-000040 and H-000043.

Not re-registered on small caps: value + momentum, buybacks and asset growth. They were not close on
large caps, and re-testing everything on a second universe would be a search across universes.

Coverage check before registering (counts only, 2002-2018): ~1,500 small-cap members, ~95% with an
accruals value. Cheap small caps with F-score 8-9: median ~10 names, at times only 1-2. Thin, as on
large caps; the neighbours (F >= 7: ~40 names; F = 9: ~2) show the sensitivity.

## Program 8: Buffett-style composite (H-000046, registered 2026-12-12)

Frazzini, Kabiller & Pedersen (*Buffett's Alpha*, NBER 2013, data to 2011) found Berkshire's record
is explained by buying cheap, high-quality, low-risk stocks and levering them about 1.6x with
insurance float. Leverage at that cost is not available to us, so the test is the stock selection:
the top fifth of large caps by the equal-weighted average rank of low beta (252 sessions), gross
profitability and book-to-market, held a year at a time (Buffett holds for years). Every ingredient
was published before 2013. The SPY hedge is 0.7x the long book: the median beta of that book was
0.68 in a counts-only check (all members: 1.0), so a 1:1 hedge would have been a bet against the
market. Fixed before any return was computed. Flagged as informed by H-000036 and H-000038.

## Program 10: every stock hypothesis on small caps, plus three small-cap ideas (H-000048..076, registered 2026-12-14)

**Owner decision.** Program 7 deliberately ported only the two closest large-cap signals, because
re-testing everything on a second universe is a search across universes. The owner asked for the full
port anyway. That is a legitimate question (most anomalies are documented as strongest in small caps),
but the cost is honesty about multiple testing: each port is tagged `small_cap_replication:of=<id>`,
every one counts in the deflated-Sharpe trial count, and a lone pass among 29 is weak evidence.

**10a, replications (25):** Kotegawa moving-average deviation (H-11..19 → H-48..56), earnings-reaction
drift (H-20..25 → H-57..62), House trades (H-29..31 → H-63..65, `CONGRESS_SPLIT`), gross profitability,
earnings yield and quality-value (H-36..38 → H-66..68), value + momentum, buybacks, asset growth
(H-39, 41, 42 → H-69..71), Buffett composite (H-46 → H-72). Rules identical to the originals except:
universe `us_small_pit`, `retail_smallcap` costs, IWM hedge instead of SPY, and bands restricted to
market-cap ranks 1,001-3,000. The small Buffett hedge is 0.7x (median beta of the top-fifth book to IWM
0.68 in a counts-only check), the same rule as large caps. Not ported: ETF/intraday hypotheses and
those that already had small-cap twins (insider, Piotroski, accruals).

**10b, new ideas (4), chosen before any small/micro result of these signals:**
- *Neglect* (Arbel & Strebel 1983; Hong, Lim & Stein 2000): bottom fifth of small caps by number of 13F
  holders (Sharadar SF3A), quarterly, IWM-hedged (H-073); and 126-day momentum restricted to the least-held
  third (H-074). SF3A starts mid-2013, so both use `ATTENTION_SPLIT` (train 2013-08..2016, validation 2017-18).
  Holder counts are used only from 45 days after quarter end (the 13F filing deadline).
- *Microcaps* (`us_micro_pit`: the largest 3,000 stocks below the top 3,000 with price >= $3,
  ADV >= $200k, cap >= $20M; ~430-790 members at a time): earnings-reaction drift, earn_z > 1.0 held 63
  sessions, long only (H-075); insider buying, any open-market insider purchase in 63 sessions, monthly,
  IWM-hedged (H-076, `INSIDER_SPLIT`). Costs `retail_microcap`, about 1.5% a round trip, fixed before
  any microcap return.

Counts-only checks before registering (no returns): small-cap earn_z > 1 events ~1,450-2,400 a year
from 2005; microcap ~400-570 a year; microcaps with an insider buy ~100-145 at a time from 2008; small
caps with a 13F holder rank ~1,600; small caps with House buys only 3-11 at a time (thin).

**Environment note:** on 2026-12-14 an unpinned dependency resync moved pandas/scikit-learn/numpy to
newer releases. They were pinned back (`pandas<3.1`, `scikit-learn<1.10`, `numpy<2.5.4`) to the versions
programs 1-9 ran on before any program 10 evaluation.
