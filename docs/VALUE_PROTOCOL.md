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
