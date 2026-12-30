# Changelog

Written for a reader who knows investing but not this code. "Published" means the numbers on the
live site before this change, built 3 December 2026.

## Unreleased

### Part 1: Backtest corrections

These are fixes to the math, not new strategies. The stock-picking rules did not change.

**1. The portfolio was being rebalanced every day for free**

- *What was wrong:* the backtest held each stock at the same weight on every day of the month.
  Holding weights constant means selling a little of what rose and buying a little of what fell
  every single day, and none of that trading was charged.
- *Why it matters:* no real fund gets free daily trading. It also hid costs: a portfolio that
  drifted during the month looked as if it had nothing to correct at month-end.
- *What changed:* positions are now tracked in dollars and left alone between month-ends, so
  winners grow and losers shrink. At month-end, turnover is measured from where the portfolio
  actually ended up to its new targets, and the 0.10% cost is charged on that. Cash now counts as
  a position, so the initial purchase is 100% turnover (it was counted as 50%). The "Avg Turnover"
  column leaves that first purchase out, because it isn't a rebalance.

**2. Missing prices were read as "0% return today"**

- *What was wrong:* two different problems were hidden by one shortcut.
  - *Temporary gaps:* if a stock had no price for more than a week and came back 20% lower, the 20%
    loss was never counted.
  - *Permanent ends:* if a stock stopped trading for good, it sat in the portfolio at its last
    price with no loss and no record that anything had happened. A stock could even be bought up to
    five days after it stopped trading.
- *Why it matters:* stocks disappear for two opposite reasons, takeovers and failures. Treating a
  failure as 0% flatters the result.
- *What changed:*
  - A stock that comes back has its whole move booked on the day it returns.
  - A stock that never comes back is sold on its first missing day. If it had already fallen more
    than 50% from its three-month high, it is treated as a failure and marked down a further 30%.
    Otherwise it is treated as a takeover and sold at its last price. The proceeds sit in cash
    until the next month-end.
  - A stock needs a real price on the decision date to be bought.
  - Every such event is saved with its date and treatment, and printed during the data check.
- *Why this fix:* the proper answer is a database that records why each stock left and what holders
  received (CRSP). It isn't free. At best, Yahoo shows that prices stop. Writing everything down would
  punish ordinary takeovers, and writing nothing down is the flattering error being fixed, so the
  last quotes are used to tell the two apart. The 30% figure is the average delisting return for
  performance-related delistings in Shumway (1997), "The Delisting Bias in CRSP Data".
- *How often it matters:* on the real prices checked below, never. Yahoo doesn't leave a dead stock's
  prices in place; it deletes the company's whole history. Of 773 stocks that were in the index at some
  point since late 2013, 156 have no data at all, including Twitter, Celgene and Silicon Valley Bank. So the rule is a
  safeguard for stocks that disappear between refreshes. The larger problem is the missing companies.
- *What it can't fix:* the rule can misjudge a case (a takeover agreed after a crash, a slow
  failure, or a ticker symbol later reused by another company). And a stock with no free price history at all still can't be picked. That gap is large
  in the early years: Yahoo had prices for about three quarters of S&P 500 members in 2015, rising
  to about 98% in 2026. Some survivorship bias remains, and it is concentrated in the early years.

**3. SPY started one day later than the strategies**

- *What was wrong:* every strategy bought at the close of 31 December 2014 and earned the return of
  2 January 2015. SPY's return for that day was set to zero. Separately, the metrics dropped the
  strategies' first day as well.
- *Why it matters:* one day is tiny over 12 years, but a benchmark has to follow the same rules as
  what it is compared with.
- *What changed:* every line, SPY included, now starts at $1.00 on 31 December 2014. The data check
  refuses to publish if they ever start differently. The factor regressions also gain January 2015,
  which was being dropped.

**4. Sharpe and Sortino**

- *Sharpe:* the formula was right, but it used a fixed 3% risk-free rate for every year. T-bills paid
  close to 0% in 2020-21 and more than 5% in 2023. A fixed rate makes strategies look worse than
  they were in the first period and better in the second, which matters most on the Rolling Sharpe
  chart. It now uses the actual 13-week T-bill yield, set at the end of the previous month. The 3%
  is only a fallback, and the data check won't publish a build that needed it.
- *Yearly return:* years are now counted on the calendar instead of as 252-day blocks, which moves
  figures by less than 0.1 points and keeps the tabs consistent with each other.
- *Sortino:* the formula was wrong. It divided by how *spread out* the losing days were, not by how
  *large* they were. A portfolio that lost exactly 1% on every down day would have shown no downside
  risk at all. It now uses the standard definition: the typical size of the shortfall below the
  T-bill rate, across all days.
- *Direction:* the Sortino fix alone makes every published figure **higher**, by about 0.05 to 0.11
  (SPY 0.76 to 0.87, Momentum 0.73 to 0.82). It is a correction, not an improvement in the strategies.

**Tests**

`tests/test_backtest.py` checks each of these on two or three made-up stocks, with the arithmetic
written out so it can be followed with a calculator. `tests/made_up_data.py` runs the whole refresh
offline on random data. Its output is labeled as made-up and the data check refuses to publish it.

### Part 2: Honest headlines

- *What was wrong:* the top cards named the best strategy for each measure in green, with no risk
  next to the return. Momentum's 17.5% a year was shown without saying it had just had the worst
  drop of its whole history. Green also implied the results were proven, when no strategy's alpha
  passes a standard significance test.
- *What changed:*
  - One sentence at the top states the main finding. It is written from the data at each refresh,
    so it changes if the facts do.
  - Every card shows yearly return, worst drop and the current drop from peak together, for the
    leading strategies and for SPY.
  - Green appears on a return only if that strategy's alpha is statistically significant (t-statistic
    of 2 or more). Bars on the alpha chart are gray unless significant. Strategy Explorer no longer
    colors differences green and red.
  - The attribution tab says that testing seven strategies at once gives about a 30% chance of at
    least one false positive (1 - 0.95^7, treating the tests as independent).
  - The universe note now gives data coverage at the start (74%) as well as now (99%), instead of
    calling the remaining survivorship bias "a little".
- *Display fixes:* filter checkboxes no longer sit on top of each other. The pie uses seven distinct
  colors plus gray for "Other" and never repeats one; the treemap still shows every holding. The
  hindsight chart is now horizontal so its labels can be read on a phone. The correlation chart was
  described as monthly but uses daily returns, so the label was corrected.

### Part 3: Manager X-Ray (new tab)

- *What it does:* pick one of ten real funds (MTUM, QUAL, USMV, VLUE, RSP, Contrafund, Magellan, Growth
  Fund of America, Dodge & Cox Stock, Windsor II) and see its return against SPY, its worst and current
  drops, which factors it leans on, how much of its movement they explain, its alpha with a 95% range,
  and how its exposures changed over time. A short plain-English read and five analyst questions are
  written from those numbers by fixed rules.
- *It also compares* my Momentum, Quality, Min Volatility and Value strategies with MTUM, QUAL, USMV
  and VLUE over the same months.
- *Choices worth knowing:*
  - Six factors are used here (the Fama-French five plus momentum), because judging a momentum fund
    without a momentum factor would call its style "alpha". The Factor Attribution tab still uses five,
    so alphas on the two tabs are not directly comparable.
  - The 95% ranges use Newey-West standard errors, which allow for neighboring months being related.
  - An exposure is only called a tilt if its range leaves out zero.
  - History starts in 2000 or at the fund's launch. Factor data runs a month or two behind.
- *Limits:* the ten funds were chosen because they are well known and still exist, so as a group they
  look better than the average fund. Fund returns are after fees; factor returns have none. Funds that
  hold foreign stocks will show some movement US factors can't explain. The questions are prompts for
  a conversation, not conclusions about any fund.
- All of it is worked out in `manager_xray.py` during the monthly refresh. The live server only
  displays it. If the data can't be built, the tab stays hidden and the rest of the site is unaffected.

### Part 4: What Went Wrong (new tab)

- *What it does:* breaks Momentum's recent drop down by stock and by sector, from its peak to its low.
  Each bar is the money made or lost on a holding as a share of the portfolio at the peak, so the bars
  plus trading costs add up exactly to the drop. The data check refuses to publish if they don't.
- *The risk-limit test:* the same stock picks are rerun with no stock above 5%, and separately with no
  sector above 30%. Both are round numbers set before seeing any result.
- *It uses hindsight, and the tab says so.* The window is reviewed because it was bad. To show the
  other side, each limit is also run over the full backtest, so its effect in good years appears next
  to what it did in the drop.
- *Sectors:* these are Ken French's 12 industries, based on the industry code each company files under
  at the SEC. That is free and rule-based, but it isn't the commercial GICS classification: Visa, for
  example, lands in "Other". Stocks the SEC no longer lists are "Unclassified" and face only the
  single-stock limit.
- It is worked out in `drawdown_review.py` during the monthly refresh. The tab stays hidden until its
  data exists.

### How this was tested

- *Hand checks:* `python -m pytest tests`.
- *Made-up data:* the full refresh, the data check and every tab were run on random numbers.
- *Real prices, partly:* the old and new engines were run on the same Yahoo prices through 30 November
  2026. The old engine reproduced the published returns to within about 0.2 points, so differences below come from the
  corrections. A separate calculation that doesn't use the backtester matched the new returns.

| | Return / yr, old | Return / yr, new | Sharpe, old | Sharpe, new | Sortino, old | Sortino, new |
|---|---|---|---|---|---|---|
| Equal Weight | 15.6% | 15.1% | 0.66 | 0.69 | 0.83 | 0.97 |
| Momentum | 17.5% | 16.8% | 0.59 | 0.60 | 0.72 | 0.84 |
| Min Volatility | 11.5% | 11.3% | 0.62 | 0.68 | 0.77 | 0.96 |
| Minimum Variance | 9.7% | 9.4% | 0.52 | 0.57 | 0.64 | 0.79 |
| SPY | 13.1% | 13.1% | 0.62 | 0.67 | 0.76 | 0.94 |

Returns fall because the free daily rebalancing is gone. Sharpe rises because actual T-bill rates
averaged less than 3%. Sortino rises mostly because its formula was wrong. None of these four
strategies has a statistically significant alpha before or after.

- *Not tested on real data:* Value, Quality and Multi-Factor, and the sector half of What Went Wrong.
  They need SEC filings, which weren't available where this was written. The first real refresh is
  their first real test, so read its output before it goes live.
- `pipeline_cache.json` was not touched. The table above is a check, not the published result.
