# Backtest results (2026-11-29)

Data: HistData 1-minute CFD bars, Jan 2015 – Nov 13 2026. In-sample 2015–2023, out-of-sample 2024 onward.
Default `config.yaml` (1% risk, 2R minimum target from the 2% daily target, spread 1.5 pts NAS100 / 0.5 pts US500).

| | NAS100 in-sample | NAS100 out-of-sample | US500 in-sample | US500 out-of-sample |
|---|---|---|---|---|
| Setups found | 314 | 97 | 299 | 89 |
| Trades filled | 134 | 40 | 134 | 37 |
| Win rate | 28% | 28% | 23% | 30% |
| Average R per trade | −0.08 | −0.08 | −0.35 | −0.09 |
| Profit factor | 0.90 | 0.90 | 0.60 | 0.89 |
| Max drawdown (R) | 23 | 10 | 50 | 14 |

$250 account, out-of-sample with all rules: NAS100 ends at $244.62 (max drawdown 7.7%),
US500 at $240.60 (13.1%). About 1 trade a month.

ML filter (walk-forward, never scored on data it trained on): it did not help.
NAS100 trades it took averaged −0.21R, the ones it skipped +0.07R. US500: −0.16R taken vs −0.13R skipped.
With ~15 trades a year there is too little history for it to learn from.

Variations tried on in-sample data only (none fixed it): deeper sweeps allowed, 2h to confirm, 1h order life,
50% zone entry (worse), FVG only (worse), entry at the BOS close, trading until 12:00, wider swings,
1.5R targets (worse), only PDH/PDL + Asia + London levels (+0.23R but on just 19 trades: noise).

With the spread charged as a share of price (fairer to 2015–2019, see ORB section) the NAS100 5m sweep is
+0.02R / PF 1.03 in-sample and unchanged out-of-sample (−0.08R / PF 0.90). Same conclusion.

Reproduce: `python -m sweepbot.run backtest data/NAS100.parquet --out reports/NAS100`.
Example charts: `python -m sweepbot.chart data/NAS100.parquet reports/NAS100/setups.csv charts 8`.

## 1-minute entries (added 2026-11-29)

`timeframes: [1]` or `[1, 5]` in `config.yaml`. On the 1m chart the sweep, BOS and FVG/OB entry use 1m bars;
liquidity levels and targets still come from 10-minute swings. NAS100, same 9:30–11:30 window and risk rules.

| | 5m only | 1m only | 1m + 5m (one trade at a time) |
|---|---|---|---|
| Trades a month | 1.2 | 2.8 | 3.8 |
| In-sample win rate / PF | 29% / 0.90 | 27% / 0.87 | 28% / 0.89 |
| Out-of-sample win rate / PF | 28% / 0.92 | 22% / 0.64 | 24% / 0.73 |
| $250 out-of-sample ends at | $244.62 | $191.11 | $192.03 |
| Out-of-sample max drawdown | 7.7% | 23.8% | 23.6% |

Before the spread is charged, the in-sample edge is about +0.07R (5m) and +0.10R (1m) per trade, and it turns
negative out of sample (−0.04R and −0.26R), so it is not a stable edge. The ML filter picked slightly better trades
on 1m + 5m (−0.15R taken vs −0.32R skipped) but they were still losing.

## Opening range breakout (added 2026-11-29)

`python -m sweepbot.run backtest data/NAS100.parquet --strategy orb`. Rules taken unchanged from the published
5-minute ORB study on Nasdaq (Zarattini, Barbon & Aziz, 2023), nothing tuned: the first 5m candle after 9:30 gives the
direction, enter at the next open, stop at the other end of that candle, target 10R, else out at 15:55. One trade a day.
Spread is now charged as a share of price (1.5 pts at 21,000), which is fairer to the cheaper early years. 1% risk.

| NAS100 | Rules only, 2015–2023 | Rules only, 2024–2026 | Rules + ML filter, 2024–2026 |
|---|---|---|---|
| Trades | 2,228 | 741 | 355 |
| Win rate | 23% | 25% | 34% |
| Average R | +0.09 | +0.07 | +0.23 |
| Profit factor | 1.10 | 1.05 | 1.27 |
| $250 account | $444 + $507 withdrawn | $328 | $497 |
| Max drawdown | 48% | 37% | 20% |

Checks:
- Double spread: rules only drop to break-even out of sample; rules + ML still +0.20R/trade ($250 → $448, 21% drawdown).
- ML trades beat skipped trades in 10 of 12 years, but not in 2015 or 2025.
- US500: rules +0.05R in-sample, −0.05R out-of-sample; ML does not rescue it. The edge is Nasdaq-only.
- Fast-exit version (2R target, out by 11:30): rules −0.03R; with ML +0.08R, $250 → $322.

### ORB: win rate vs profit target (NAS100, out of sample 2024–2026, exit 15:55)

| Target | Win rate, rules only | Win rate, with ML | Avg R with ML | $250 with ML | Max drawdown with ML |
|---|---|---|---|---|---|
| 0.5R | 65% | 70% | +0.01 | $260 | 12% |
| 0.75R | 57% | 60% | +0.02 | $259 | 12% |
| 1R | 50% | 55% | +0.06 | $309 | 10% |
| 1.5R | 42% | 46% | +0.09 | $341 | 13% |
| 2R | 35% | 39% | +0.09 | $344 | 15% |
| 3R | 30% | 35% | +0.14 | $386 | 15% |
| 10R | 25% | 34% | +0.23 | $497 | 20% |

Without the ML filter every target from 0.5R to 2R loses money (in- and out-of-sample).

### ORB closing at 11:00 New York (18:00 Sofia) instead of 15:55 — now the default
NAS100 2024–2026 with the ML filter: 361 trades, 44% win rate, +0.19R per trade, profit factor 1.29,
$250 → $452, max drawdown 17% (vs 34% / +0.23R / $497 / 20% when holding to 15:55).

## ORB at the London and Asia opens (added 2026-11-29)

Same rules, first 5m candle after 08:00 London / 09:00 Tokyo (in their own clocks), held at most 85 minutes like
NY (9:35 → 11:00). `orb.open_tz`, `orb.open_time`, `orb.hold_minutes` in `config.yaml`.

| Session | Rules only 2015–2023 | Rules only 2024–2026 | ML-taken 2016–2023 | ML-taken 2024–2026 | Win rate with ML, 2024–2026 |
|---|---|---|---|---|---|
| **NY, NAS100** | **+0.03R** | **+0.03R** | **+0.12R** | **+0.19R** | **44%** |
| London, NAS100 | −0.10R | −0.16R | +0.04R | +0.00R | 33% |
| Asia, NAS100 | −0.17R | −0.06R | −0.02R | +0.03R | 35% |
| NY, US500 | −0.01R | −0.09R | | −0.07R | 33% |
| London, US500 | −0.19R | −0.30R | | +0.05R | 36% |
| Asia, US500 | −0.32R | −0.37R | | −0.01R | 35% |

Decision: **NY on NAS100 only.** It is the only one positive both before and after 2024.
Mixing sessions (one position at a time, 2024–2026): NY+London $415 / 22% drawdown, NY+Asia $555 / 21%,
all three $492 / 25%, vs NY alone $452 / 17%. NY+Asia looks best only because Asia happened to do well after 2024
after losing in every earlier year, so picking it would be picking on luck.

## Pattern scanner, 16:30–18:00 Sofia (added 2026-11-30)

Nikolay asked for a bot that recognises patterns and trades all through 9:30–11:00 New York instead of one decision
at 9:35. `sweepbot/patterns.py` scans every 5m (and 1m) candle for 8 patterns: first 5m candle (the live strategy),
15-minute range break, momentum candle, engulfing, inside-bar break, session-average reclaim, EMA pullback and FVG
retest. Market entry at the candle close, stop beyond the pattern, stops under 0.05% of price skipped (live 20x cap),
out at 11:00. `python -m sweepbot.run backtest data/NAS100.parquet --strategy patterns`.

Each pattern alone, average R per trade (5m, 2015–2023 / 2024–2026):

| Pattern | 2R target | 3R target | Hold to 11:00 |
|---|---|---|---|
| first 5m candle | +0.01 / −0.02 | +0.03 / +0.03 | **+0.06 / +0.09** |
| momentum candle | +0.01 / +0.05 | +0.02 / +0.08 | **+0.03 / +0.07** |
| 15m range break | −0.04 / +0.02 | −0.02 / +0.03 | +0.00 / +0.03 |
| session-average reclaim | −0.03 / −0.02 | −0.02 / −0.01 | +0.01 / −0.01 |
| inside-bar break | −0.04 / −0.01 | −0.05 / −0.01 | −0.05 / −0.01 |
| engulfing | −0.05 / −0.04 | −0.03 / −0.04 | −0.02 / −0.01 |
| FVG retest | −0.04 / −0.05 | −0.04 / −0.01 | −0.04 / +0.01 |
| EMA pullback | −0.08 / −0.04 | −0.08 / −0.04 | −0.07 / −0.02 |

On 1-minute candles every pattern loses at 1R–3R targets (the spread is too big a share of the small stops).

With the walk-forward ML filter and the account rules ($250, 1%, one position at a time):

| | Trades/month | Win rate | R per trade 2016–2023 | R per trade 2024–2026 | $250 → (2024–2026) | Max DD 2016–2023 / 2024–2026 |
|---|---|---|---|---|---|---|
| All 8 patterns, 3R | 31 | 47% | +0.02 (lost 2019–2023) | +0.09 | $545 | 53% / 20% |
| First candle + momentum, hold | 22 | 46% | +0.04 | +0.09 | $435 | 29% / 20% |
| **Current: first candle only (ORB)** | **11** | **44%** | **+0.12** | **+0.19** | **$452** | — / 17% |

At twice the spread the all-pattern mix loses before 2024. Scanning the whole window gives 2–3x more trades but the
extra trades are close to break-even, so profit doesn't grow and the drawdown does. The first-candle-only bot stays the
best per trade.

**Chosen 2026-11-30: first candle + momentum, held to 11:00, with the filter** (Nikolay's pick, now the live bot's
default). `--strategy patterns` with `patterns.use: [orb5, momentum]`, `target_r: 0`: 2024–2026 742 trades
(22 a month), 46% win rate, +0.09R per trade, profit factor 1.18, $250 → $432, max drawdown 21%.
Rules alone (no filter): 2016–2023 +0.04R, 2024–2026 +0.07R per setup.

## Higher win rate search (added 2026-11-30)

Nikolay asked for a higher win rate, judged on 2024–2026 because the market changes. Tested on the opening candle +
momentum entries: targets 0.5R–2R or hold, stops 1x/1.5x/2x the candle's, a break-even stop, stricter filter
thresholds, and a filter trained on all history vs only the last 2 years. Also five new strategies: gap fill at
9:30, fading moves stretched 2+ ATR from the session average, failed break of the 15-minute range, rejection of the
prior day's high/low, and fading four candles in a row. "Last 6 months" = June–November 2026.

| | Win rate | R per trade | $250 → (2024–2026) | Max DD | Trades/month | Last 6 months | 2016–2023 |
|---|---|---|---|---|---|---|---|
| Live until now (1x stop, hold, filter on all history) | 46% | +0.085 | $428 | 21% | 22 | −0.11R | +0.03R |
| **2x stop, 2R target, stop to entry at +1R, filter on last 2 years** | **51%** | **+0.080** | **$383** | **9%** | **19** | **+0.04R** | **+0.03R** |
| 2x stop, 2R target, break-even, filter on all history | 53% | +0.089 | $380 | 8% | 19 | −0.06R | +0.01R |
| 2x stop, hold, break-even, filter on last 2 years | 51% | +0.072 | $367 | 10% | 19 | +0.04R | +0.02R |

The new strategies win 52–57% of the time but make about 0R after the spread (gap fill +0.03R at best), or lost in
the last 6 months (prior-day level rejection). 60–70% win rates only come with targets of 0.5R–0.75R, and those lose
money after the spread. Chosen (Nikolay, 2026-11-30): the bold row, now the default in config.yaml.

Fix the same day: the `pos_in_or` filter input read the whole 9:30–9:45 range for candles before 9:45 (look-ahead).
The live-vs-backtest test caught it. All numbers above are after the fix (the chosen row was $402 before it).

## Trading later into the US session (added 2026-11-30)

The chosen version (2x stop, 2R, break-even, 2-year filter), with the close moved later. "Entries to 18:00" keeps
new trades to 16:30–17:55 Sofia but holds them longer (`patterns.entry_end`).

| Close (Sofia) | Entries until | Win rate 2024–26 | PF | $250 → | Max DD | Trades/month | Last 6 months | Max DD 2016–23 |
|---|---|---|---|---|---|---|---|---|
| **18:00 (now)** | **17:55** | **51%** | **1.30** | **$383** | **9%** | **19** | **+0.04R** | **15%** |
| 19:00 | 18:50 | 48% | 1.10 | $300 | 13% | 21 | −0.06R | 19% |
| 20:00 | 19:50 | 48% | 1.23 | $408 | 12% | 22 | −0.06R | 17% |
| 21:00 | 20:50 | 47% | 1.18 | $372 | 12% | 23 | −0.03R | 39% |
| 22:55 | 22:45 | 44% | 1.17 | $418 | 13% | 27 | −0.06R | 26% |
| 20:00 | 17:55 | 48% | 1.25 | $382 | 8% | 19 | +0.02R | 24% |
| 22:55 | 17:55 | 43% | 1.20 | $370 | 10% | 19 | −0.00R | 39% |

Later closes add trades and sometimes a little profit, but lower the win rate, raise the drawdown, and all of them
lost or broke even in the last 6 months. Decision: keep the 18:00 close.

$100 a day: on HeroFX sizing ($100/point/lot) the chosen version averages 0.067% of the account per trading day at
1% risk (2024–2026: 309 winning days, 283 losing, 148 without a trade), so about $150,000 for $100/day on average
(~$75,000 at 2% risk, with a 22% drawdown instead of 12%).

## Risk per trade and a $1,000 account (added 2026-11-30)

Chosen version, 2024–2026, lots rounded like the real broker. On HeroFX NAS100.PRO the smallest trade (0.01 lot) is
$1 per point, and the bot's stops are 66–224 points (median 125), so one minimum trade risks 7–22% of $1,000:

| $1,000 on HeroFX NAS100.PRO | 1% | 2% | 5% | 10% | 15% | 20% |
|---|---|---|---|---|---|---|
| Trades it can take | 0 | 1 | 19 | 62 | 221 | 652 |
| $1,000 becomes | $1,000 | $1,003 | $870 | $447 | $305 | $11,727 after a 95% drawdown |

At a broker whose smallest NAS100 trade is $0.01 per point:

| $1,000, small contract | 1% | **2%** | 3% |
|---|---|---|---|
| $1,000 becomes | $1,607 | **$2,495** | $3,239 |
| Max drawdown | 12% | **22%** | 29% |
| Worst month | −8.5% | **−16.8%** | −21.7% |
| Last 6 months | −1% | **−1%** | −8% |

Set to 2% (also on the demo, where 2% of the balance behaves like 2% of $1,000 with fine lot sizes).

## Other markets, and $500–1,500 a month from $1,000–3,000 (added 2026-11-30)

Nikolay asked which strategy could make $500–1,500 a month from a $1,000–3,000 account. That is 17% to 150% a month.

Same entries as the live bot (opening candle + momentum, 2x stop, 2R target, break-even at +1R, filter trained on the
last 2 years), 1% risk, fine lot sizes. Gold from HistData XAUUSD (spread 0.01%), DAX from GRXEUR (spread 0.008%):

| Market and session | Trades/month | R per trade | Account 2024–26 | Last 6 months |
|---|---|---|---|---|
| NAS100, New York open (live bot) | 19.5 | +0.087 | +74%, DD 12% | +2% |
| Gold, New York open 9:30–11:00 | 15 | −0.015 | −9% | −1% |
| Gold, US data 8:30–10:00 NY | 17 | −0.024 | −14% | +3% |
| Gold, London open 8:00–9:30 London | 13 | −0.025 | −12% | +1% |
| DAX, open 9:00–10:30 Berlin | 18 | −0.023 | −15% | −4% |

Holding to the close without a target lost too (gold −12% to −46%, DAX −4%). All three gold sessions and the DAX
also lost in 2015–2023. End-of-day momentum (the first half hour, or the day so far, predicts the last 30 or 60 minutes) lost after
the spread on NAS100 and US500 in 2024–2026 (−1 to −3 basis points a trade). So nothing new to add to the NAS100 bot.

The live bot at higher risk (2024–2026): 1% 1.6% a month, DD 12%; 2% 3.1% a month, DD 22%; 5% 6.2% a month, DD 42%;
10% 9.7% a month, DD 69%. $500 a month at 2% risk needs about $16,000 ($48,000 for $1,500).

Funded account (prop firm) simulation: the same bot on a generic 2-step challenge (+8%, then +5%, max loss 10% of the
start, 5% a day), then funded with 80% of each month's profit paid out. 4,000 block-bootstrapped paths of the
2024–2026 daily results:

| Risk per trade | Funded within 12 months | Months to fund (median) | Paid per month on $100k, first funded year | Funded account lost in that year |
|---|---|---|---|---|
| 0.5% | 36% | 9.1 | $700 | 1% |
| **0.75%** | **66%** | **7.2** | **$1,040** | **4%** |
| 1% | 79% | 5.7 | $1,360 | 14% |
| 0.75%, half the 2024–26 edge | 34% | 8.1 | $635 | 14% |
| 0.75%, no edge | 13% | 8.4 | $340 | 34% |

## Passing a prop challenge fast (added 2026-11-30)

FunderPro Classic rules (+10% then +5%, max loss 10% of the start, 5% a day), the bot's real filter-taken signals
2024–2026, started on every day in turn, with the live bot's limits (risk capped at 80% of the day's room). 4% is the
most a 5% daily limit allows.

| Challenge setting | Phase 1 within 4 days | Within 2 weeks | Phase 2 within 4 days | Both within 4 days each |
|---|---|---|---|---|
| Normal exits (2R, break-even, out 11:00), 2% | 1% | 8% | — | 0% |
| Normal exits, 4% | 9% | 31% | 28% | 3% |
| 4%, target = rest of the phase, out 11:00 | 16% | 38% | 44% | 7% |
| **4%, target = rest of the phase, held to 15:55 (pass mode)** | **32%** | **55%** | **57%** | **17%** |
| Same with break-even at +1R | 30% | 50% | 57% | 17% |
| 4.5%, held to 15:55 | 36% | 54% | 61% | 20% |

Pass mode is used for phases 1 and 2 (`--phase 1`, `--phase 2`). Within 60 days about 65% of attempts pass phase 1
and 76% pass phase 2; the rest mostly get stuck after two losses near the max loss line. 4.5% was left out because a
stop-out plus slippage could break the 5% daily limit.

These numbers ignore FunderPro's minimum of 4 trading days per phase, found on 2026-12-01: see the section below.

## Moving (trailing) stops (added 2026-11-30)

Same filter-taken signals 2024–2026. The trailing stop follows the best price at a set distance once the trade is a set
amount in profit, and only ever moves forward (applied from the next minute).

| Challenge pass mode (4%, held to 15:55) | Phase 1 within 4 days | Within 2 weeks | Both phases within 4 days each |
|---|---|---|---|
| **Fixed stop (used)** | **32%** | **55%** | **16%** |
| Break-even at +1R | 29% | 50% | 16% |
| Trail 0.5R behind from +1R | 22% | 48% | 12% |
| Trail 1R behind from +1R | 28% | 50% | 15% |
| Trail 1.5R behind from +1.5R | 30% | 53% | 16% |
| Trail 2R behind from +2R | 31% | 54% | 16% |

| Normal / funded bot (1% risk, out 11:00) | Win rate | R per trade | 2024–26 | Max DD | Last 6 months |
|---|---|---|---|---|---|
| **2R target + break-even at +1R (used)** | 51% | +0.086 | +73% | 11% | +2% |
| 2R target + trail 1R behind from +1R | 53% | +0.086 | +73% | 11% | +3% |
| No target, trail 1R behind from +1R | 53% | +0.085 | +70% | 12% | +3% |
| No target, trail 1.5R behind from +1.5R | 53% | +0.089 | +73% | 13% | +2% |
| 3R target + trail 1R behind from +1R | 53% | +0.089 | +75% | 12% | +3% |

A moving stop makes the challenge slightly harder to pass (the tighter, the worse) and changes nothing that matters
for the normal bot, so both stay as they are.

## FunderPro's 4-trading-day minimum (added 2026-12-01)

FunderPro's own pages (the-challenge, T&Cs of March 2026) say a Classic phase needs at least 4 trading days, and
the T&Cs (13.7) ban small trades made just to meet that. The old pass mode stopped at the target, so an early
target left it stuck: phase 1 within 4 days fell from 32% to 3%. Now, if the target comes before day 4, the bot
places one normal trade a day (0.75% risk, 2R, break-even at +1R, out 11:00) until it has traded on 4 days.
The filter takes a signal on 79% of days and no filter on 98%, so without the filter the 4 days come sooner.

| 2024–2026, 620 start days | Phase 1 within 4 days | 1 week | 2 weeks | Both phases 1 + 1 week | 2 + 2 weeks | Funded in the end |
|---|---|---|---|---|---|---|
| Old rule, no day minimum (what was quoted before) | 32% | 37% | 55% | 24% | 39% | 46% |
| Filter, stops at the target (old code) | 3% | 7% | 24% | 0% | 3% | 5% |
| Filter, one normal trade a day until day 4 | 12% | 25% | 51% | 10% | 32% | 42% |
| Same, but that trade may be a signal the filter rejected | 15% | 27% | 50% | 13% | 33% | 43% |
| Filter, plus one unfiltered 0.75% trade if nothing traded yet by 10:00 (live-possible) | 16% | 29% | 51% | 13% | 34% | 43% |
| **No filter, one normal trade a day until day 4 (used)** | **30%** | **41%** | **51%** | **27%** | **37%** | **38%** |

2019–2023 (1,174 start days) gives the same order: no filter 28% / 37% / 48%, 1 + 1 week 21%, funded 33%; with the
filter (day trade on any signal) 13% / 24% / 47%, 1 + 1 week 9%, funded 44%. The risk of the day-count trade (0.5%, 0.75% or 1%) changes
nothing. (A first version of the middle row knew in advance whether a filter signal would come that day and
showed 22% / 17% / 45%; done candle by candle it's the row above.) So the challenge phases run without the filter (`filter: false` in `config.yaml`): about twice as fast,
with fewer accounts funded in the end. The funded phase keeps the filter: without it the normal bot made +17% in
2024–26 at 0.75% risk with a 19% drawdown, against +51% and 9% with it.


## SMT divergence as a 2nd check, liquidity targets as the 3rd (added 2026-12-01)

Nikolay's idea: enter only when 3 things line up: an entry signal (the bot's opening candle or momentum candle),
an SMT divergence between NAS100 and US500, and a target at a level that makes sense. SMT here: in the 15 minutes
before the signal one index takes out the high (or low) of the hour before, or of the overnight range, and the other
doesn't; it "agrees" when it points the same way as the trade. Target: the nearest prior-day or overnight high/low
in the trade's direction, used only if it is at least 1R away. All signals 2016–2026, stop and exits as the live bot.

| Signals | 2016–23 trades, wins, R/trade | 2024–26 trades, wins, R/trade |
|---|---|---|
| All (challenge, filter off) | 7,932, 45%, +0.020 | 2,884, 47%, +0.030 |
| Filter on (normal bot) | 3,945, 48%, +0.039 | 1,472, 50%, +0.058 |
| SMT agrees | 1,767, 45%, −0.004 | 601, 47%, −0.019 |
| SMT against the trade | 2,301, 45%, +0.020 | 737, 48%, +0.066 |
| SMT agrees + filter | 840, 48%, +0.012 | 320, 51%, +0.010 |
| All, liquidity target | 1,823, 41%, −0.033 | 649, 43%, +0.018 |
| SMT agrees + liquidity target | 429, 38%, −0.096 | 156, 42%, −0.037 |
| SMT + filter + liquidity target | 157, 38%, −0.123 | 71, 44%, −0.065 |

SMT agreement takes the edge away rather than adding to it, and the liquidity targets lose in both periods (the
nearest level is often less than 1R away or too far). Not used. SMT as the entry itself is close to the
liquidity-sweep strategy tested first, which also lost (PF 0.90).

## Exit grid: hold until 15:55 (added 2026-12-14)

312 exit variants on the filter-taken signals 2016–2026 (same entries, bot day rules): close at 11:00, 12:00, 13:30
or 15:55 New York; target 1–4R or none; break-even at +0.5/1/1.5R or none; trailing 1R/1.5R behind. Holding to
15:55 lifts almost every combination. R per trade:

| Exit | 2016–19 | 2020–23 | 2024–26 | Jun–Nov 2026 | 2024–26 at 2% risk, max DD |
|---|---|---|---|---|---|
| Old: out 11:00, 2R, break-even at +1R | 0.049 | 0.017 | 0.091 | 0.025 | +196%, 21% |
| **New: held to 15:55, 2R, break-even at +1.5R** | 0.072 | 0.075 | 0.106 | 0.091 | +230%, 24% |
| Held to 15:55, no target, trail 1R behind from +2R | 0.079 | 0.101 | 0.102 | 0.175 | +200%, 24% |

New beats old in 8 of 11 years (worse in 2020 and 2024). On the broker's own candles Nov 16 – Dec 10 2026 (live
code replayed, `sweepbot/replay.py`): old −$2,413, new +$736 on the $85k demo. Live since 2026-12-14
(`patterns.hold`, `patterns.breakeven_r`); the Mac has to stay awake until 23:00 Sofia. This differs from the
2026-11-30 "later closes" test, which re-trained the filter on each close time; here the live filter's picks are fixed.

## 30+ new ideas, and a correction (added 2026-12-18)

**Correction.** The signal file behind the 2026-12-14 exit grid (and the trend test) still had the old `pos_in_or`
look-ahead in its first 10 minutes, so those R numbers were too high. The live model is fine (trained on fixed
features). Everything below is re-run on signals regenerated with the current code, filter = the live model's
walk-forward (logistic regression, 2 years, 11:00 labels). Bot day rules, spread included.
R **per weekday** (1R = the bot's risk; at 2% on the $85k demo 0.1R/day ≈ $170/day):

| Variant | 2016–19 | 2020–23 | 2024–26 | Jun–Nov 2026 | 2024–26 at 2%, max DD |
|---|---|---|---|---|---|
| Old exits (11:00, 2R, BE +1R) | 0.041 | 0.007 | 0.056 | 0.007 | +114%, 28% |
| **Live now (15:55, 2R, BE +1.5R)** | 0.052 | 0.050 | 0.071 | 0.005 | +148%, 26% |
| **+ pyramid: add a 2nd equal unit at +0.5R, both stops to entry, both out at 2R** | 0.059 | 0.080 | 0.097 | 0.014 | +230%, 26% |
| Filter threshold −0.02 (looser) | 0.050 | 0.120 | 0.110 | 0.010 | +334%, 24% |
| Looser threshold + pyramid | 0.076 | 0.174 | 0.135 | 0.029 | +452%, 32% |
| No filter | 0.027 | 0.027 | 0.079 | 0.079 | +156%, 34% |

Pyramid numbers use pessimistic fills (a reversal in the minute of the add counts as stopped). Pyramid adds at
0.4/0.5/0.6R all beat the live bot in 3–4 of 4 periods; win rate drops to 27% (most of the extra "losses" are
the added unit's −0.5R when price comes back to entry). Max risk at any moment stays 1R.

Worse than the live bot or not stable (R/weekday 2016–19 / 2020–23 / 2024–26 / Jun–Nov 2026):
- Daily trend filter (only trade with the 20- or 50-day trend): Jun–Nov 2026 −0.05 / −0.10.
- Re-trained filter on 15:55 outcomes (LR 2y/4y/monthly), gradient boosting, random forest, ridge on R: all
  0.00–0.06 in 2016–19 and negative Jun–Nov 2026. (Gradient boosting looked like 0.19/0.17/0.25 on the old file:
  that was the look-ahead.)
- Size by model confidence: more R, but DD 31–39%. Stricter thresholds (+0.02 to +0.06): fewer and worse trades.
- Scale-out (half at 0.5/1/1.5R): 0.03–0.05 / 0.03–0.05 / 0.04–0.06 / negative.
- Limit entry on a 25–50% pullback: misses the best trades, 2024–26 −0.03 to +0.03.
- Fading the filter's rejects: about 0.
- Equity-curve switch (skip after a losing streak): −0.01 to 0.04.
- Volatility regime (10d/100d range), weekday skips, max 1/2/5 trades a day, no daily stop: no robust gain.
- Entries after 10:50 (to 12:00/13:30/14:50 New York): late signals alone ≈ 0R.
- Overnight / previous-day high-low breakout as a new entry: −0.015 / 0.070 / 0.051 / 0.110 (loses 2016–19).
- US500 as a 2nd market with its own filter: 0.013 / 0.034 / 0.027 / 0.042; added to NAS100 it lifts R but DD
  24% → 40% at full size (daily correlation 0.37).

$250/day on average (2024–26 rate): live bot ~$176k at 2% risk; with the pyramid ~$129k. Jun–Nov 2026 was
almost flat for every filtered variant.

## New data check, Nov 16 – Dec 18 2026 (added 2026-12-20)

Live code replayed (`sweepbot/replay.py`) on the demo account's own 5-minute candles, $85,211.60 start. None of
these weeks were in any backtest.

| Variant | Total | Trades | Max DD | Nov 16–20 | Nov 23–27 | Nov 30–Dec 4 | Dec 7–11 | Dec 14–18 |
|---|---|---|---|---|---|---|---|---|
| **Live now (filter + pyramid 0.5R)** | **+7,387** | 31 | 12% | +7,927 | −5,445 | +2,364 | −4,506 | +7,047 |
| Without pyramid | +2,738 | 22 | 11% | +6,623 | −5,138 | +3,776 | −4,172 | +1,648 |
| Filter threshold −0.02 | +4,380 | 35 | 15% | +7,927 | −5,445 | +737 | −5,395 | +6,557 |
| No filter (+ pyramid) | +14,733 | 52 | 7% | +9,651 | −6,593 | +4,380 | −3,804 | +11,099 |

No filter won these 5 weeks, but over 2016–2026 it is unstable: 2024 −0.116R/day, max DD 65% in 2024–26 (with
pyramid), vs the live bot positive in every year 2015–2026 (R per weekday 2024 +0.093, 2025 +0.170, 2026 +0.027).
Kept as is. Also tested 2026-12-20 on 2016–26 (no look-ahead), not adopted: filter without the `side` feature
(0.070/0.118/0.115/−0.002, DD 32%), no re-entry in the same direction after a loss (0.079/0.100/0.098/−0.003,
DD 28%), time stop at 30/60/120 min if never +0.5R (all worse).


## A second strategy next to the first, for $1,500-3,000 a month on $100k (added 2026-12-22)

Nikolay's target: $1,500-3,000 a month (1.5-3%) on $100,000. The pattern bot alone reaches it on average, but at 2% risk
with drawdowns of $30-52k. What helped was a second strategy that earns on other days, with both at a smaller size.

**New: intraday trend ("noise area", Zarattini, Aziz & Barbon 2024, `sweepbot/noise.py`).** Every half hour from 10:00
New York: buy when price is further above the open than it usually is at that time of day and above the session
average, sell the mirror image, out when it comes back or at 15:55. About 0.7 trades a day, 40% win. The rules are
published (paper data to early 2024). Lookback 30 days and band 1.25 were taken from the middle of the good
region on 2012-2023; the paper's own 14 / 1.0 works too. Sharpe ratio by period:

| NAS100, spread included | 2012-15 | 2016-19 | 2020-23 | 2024-26 | Jun-Nov 2026 |
|---|---|---|---|---|---|
| Used: 30 days, band 1.25 | 1.28 | 1.06 | 0.97 | 1.00 | 1.67 |
| Paper: 14 days, band 1.0 | 0.75 | 0.73 | 1.40 | 0.86 | 1.86 |
| Used, at 3x the spread | 0.79 | 0.61 | 0.71 | 0.59 | 1.40 |
| All 24 combinations of 14/30/60 days, band 0.75-1.5, every 15/30 min | 0.40-1.36 | 0.55-1.15 | 0.74-1.46 | 0.30-0.96 | all positive |

Positive in 14 of 15 years (2023 lost). Daily correlation with the pattern trades 0.29.

**Together, dollars a month on a fixed $100,000**, real lot steps, spread included (`python -m research.both`):

| | 2012-15 | 2016-19 | 2020-23 | 2024-26 | Max drawdown by period | Losing months | Worst month |
|---|---|---|---|---|---|---|---|
| Pattern bot alone, 2% (until now) | $1,952 | $2,822 | $3,675 | $3,923 | $30-72k | 42% | -$15,806 |
| **Both: pattern 0.75% + noise 1x (`--strategy both`)** | **$2,034** | **$2,206** | **$2,203** | **$2,396** | **$14-27k** | **35%** | **-$9,347** |

Other sizes: 0.5% + 0.75x about $1,600 with $9-18k drawdown; 1% + 1.5x about $3,300 with $19-37k drawdown.
By year with the recommended size: 2016 $6k, 2017 $38k, 2018 $53k, 2019 $9k, 2020 $30k, 2021 $41k, 2022 $30k, 2023 $5k,
2024 $31k, 2025 $43k, 2026 to mid-November $10k. So it is an average, not a salary: half of the months are over $1,500 and
a third lose. 4,000 resampled years: 68% average $1,500 a month or more, 8% lose money, 80% see a drawdown over 10%,
15% over 20%. If only half of the past edge is left: 41%, 25%, 91%, 33%.
The pattern leg is sensitive to speed: entering one minute late cuts its 2012-19 result by a fifth to almost half.

**Days no test had seen, Nov 16 - Dec 21 2026** (25 sessions, Dukascopy 1-minute prices, the live code replayed with
`sweepbot/replay.py`, $100,000 start, 2 points of spread taken off each trade):

| | Profit | Max drawdown (closed trades, by day) | Trades |
|---|---|---|---|
| Pattern bot alone, 2% | +$3,381 | $17,151 | 34 orders |
| **Both** | **+$3,268** (noise +$2,128, pattern +$1,140) | **$5,969** | 50 orders |

Five weeks are too few to prove an edge; they show the same picture as the long test: about the same money, a third of
the drawdown.

Tested and not used:
- Noise area on US500 (0.72 / 0.09 / 1.42 / -0.11), DAX (0.87 / -0.07 / -0.54 / 0.85), gold, oil and Nikkei: not stable.
- Without the exit at the session average: 0.16 / 0.08 / 1.00 / 1.12. A daily stop or fewer re-entries: no gain.
- Holding overnight on NAS100, US500, DAX and gold with 7% a year financing: buy after a weak close (IBS, RSI-2), 60- and
  250-day trend, turn of the month, overnight only. Only IBS on NAS100 is positive in all periods (0.75 / 0.81 / 1.28 / 0.62) and
  it isn't on US500 or DAX. As a third leg it would lift the Sharpe ratio by about a tenth, with gap risk overnight. Left out.
- The pattern bot's daily profit target and loss limit: without them the result is the same, so `both` doesn't use them.

Correction to how orders were sent: the TradeLocker library repeats every request that times out up to 3 times,
orders too, so a slow answer could have opened the same trade twice. Orders now go out once; after an unclear answer the
bot looks for the position instead of sending again.

## The Dec 22 loss, an entry confirmation, and a trade memory (added 2026-12-22)

**The trade.** Buy at 17:20 Sofia, 27,499.98, stop 27,314.88, -$555.39. The filter gave it 56% (47% needed). It got 0.29R into
profit and turned. Price was well inside the day's normal range (noise lines 27,376 / 28,087) and below the open.

**Is the filter any good?** Yes, modestly. All signals 2012-2026, each traded on its own (2R, break-even +1.5R, no add-on):
passed vs rejected win rate 42/35% (2012-15), 43/37% (2016-19), 44/39% (2020-23), 45/39% (2024-26).

**How it was tested.** Ideas were picked on 2012-2023 and then looked at once on 2024 - Nov 2026. (2024-26 is not virgin
data for the bot itself: its exits were chosen there earlier.) Live rules, add-on at +0.5R, spread included.

**1. Confirmation: price outside the day's normal range (the noise lines already used by the second strategy), on the trade's
side. ADOPTED** (`both.confirm`). No new number was tuned: the line is the one in `noise:`. R per trade, win rate:

| | 2012-15 | 2016-19 | 2020-23 | 2024-26 (final check) |
|---|---|---|---|---|
| Filter only (until now) | +0.060, 26% | +0.087, 26% | +0.091, 28% | +0.100, 30% |
| **Filter + outside the range** | **+0.192, 31%** | **+0.174, 31%** | **+0.300, 35%** | **+0.264, 36%** |
| The trades it drops (inside)* | +0.001, 24% | +0.049, 24% | +0.062, 26% | -0.031, 25% |

*Traded on their own; days without a known range left in the outside group. The further out, the better (0.5, 0.75, 1, 1.25 half-ranges from the middle), so it is not one lucky
line. It keeps about a third of the pattern trades. Both strategies on $100,000, real lots (`python -m research.both`):

| | 2012-15 | 2016-19 | 2020-23 | 2024-26 |
|---|---|---|---|---|
| Without: $/month, max drawdown, Sharpe | 2,229, 28.6k, 1.11 | 2,440, 18.4k, 1.15 | 2,131, 15.9k, 1.20 | 2,364, 14.2k, 1.35 |
| **With** | 2,274, 21.9k, 1.39 | 2,040, 21.4k, 1.20 | 1,985, 10.0k, 1.41 | 2,166, 10.8k, 1.48 |

So slightly less money with a steadier account, not more money. **Nov 16 - Dec 21** (broker and Dukascopy 5-minute candles, live
code replayed, no spread): with +$1,922, drawdown $2,416, 7 pattern trades, 1 won; without +$3,347, drawdown $5,600, 24
pattern trades, 6 won. The confirmation lost on these five weeks; 7 trades are too few to decide anything.

**2. Memory: skip when the most similar past setups lost on average. NOT used to block trades.** 27 versions (which facts, 2/5/20
years, 25/50/100 neighbours). On 2012-2023 it looked strong (0.079 -> 0.130R a trade; none of 60 random filters of the same
size did as well). On 2024-26 the version chosen beforehand made 0.093 against 0.100 without it. It is kept as
information: `sweepbot/brain.py` logs how similar setups ended, adds every day's setups to the memory and writes a diary with
the reason for each result (`orb_diary.md`).

**3. Other confirmations** (dev only): with the day's direction, new session high/low, straightness of the move, 15m/1h/4h trend,
US500 agreeing, room to yesterday's or the overnight high/low: weaker than 1 or not the same in every period.

**4. Exits for a higher win rate**, with the confirmation, both strategies at the normal size. Win rate of pattern trades and $/month:

| Exit | Win rate 2012-23 / 2024-26 | 2012-15 | 2016-19 | 2020-23 | 2024-26 |
|---|---|---|---|---|---|
| **2R + add-on (now)** | 32 / 36% | 2,395 | 2,167 | 2,082 | 2,322 |
| 2R, no add-on | 48 / 49% | 1,694 | 1,771 | 1,636 | 1,819 |
| 1R, no add-on | 55 / 53% | 1,765 | 1,655 | 1,343 | 1,409 |
| 0.75R, no add-on | 59 / 60% | 1,540 | 1,520 | 1,196 | 1,447 |

(Fractional lots, so slightly above the table before.) Without the confirmation a 0.5R target wins 66% and earns nothing.

Fixed on the way: `pos_in_or` exploded when the first candles were flat (81 setups in the HistData history, 67 of them in 2023) and spoiled the
backtest filter trained on them; now capped at 20. The live model was not affected.

## The second strategy: a margin to enter and a target (added 2026-12-22, evening)

About 45 variants of the noise trades tried on 2012-2023, 13 of them then looked at on 2024 - Nov 2026. **Adopted: `noise.entry_margin: 1.1`
and `noise.target_vol: 0.5`.** Trades opened barely past the line (under 1.1) were a third of all and earned -3 / +2 / -6 basis
points in the three periods. A target at half a usual day's move banks the ones that got going; a later check may enter again.

| Noise trades, 1x, $100,000 | 2012-15 | 2016-19 | 2020-23 | 2024-26 (final check) |
|---|---|---|---|---|
| Before: win rate, $/month, max drawdown, Sharpe | 40%, 1,309, 13.6k, 1.28 | 38%, 1,202, 15.3k, 1.06 | 42%, 916, 9.4k, 0.97 | 39%, 1,029, 9.6k, 1.00 |
| **Now** | 50%, 1,327, 11.3k, 1.39 | 51%, 1,088, 12.8k, 1.05 | 52%, 1,157, 8.1k, 1.33 | 49%, 1,322, 7.0k, 1.47 |

Neighbours (margin 1.05-1.2, target 0.4-0.6) are all similar in 2012-23 and all beat the old rules in 2024-26. Honest note: the version picked before the final
check also had a stop half as far; it made $922 a month, Sharpe 1.05, 46% there, so no better in money than before. The stop was left
as it was because that is the smaller change, which was decided after seeing both. At 3x the spread the new rules earn less than the old ones in 2012-19 (more trades).

**Both strategies with today's two changes**, real lots (`python -m research.both`):

| | 2012-15 | 2016-19 | 2020-23 | 2024-26 |
|---|---|---|---|---|
| This morning: $/month, max drawdown, Sharpe | 2,229, 28.6k, 1.11 | 2,440, 18.4k, 1.15 | 2,131, 15.9k, 1.20 | 2,364, 14.2k, 1.35 |
| **Now** | 2,285, 20.7k, 1.49 | 1,928, 19.1k, 1.21 | 2,228, 8.3k, 1.67 | 2,478, 7.2k, 1.84 |

Nov 16 - Dec 21, live code replayed: +$2,197, drawdown $2,106 (noise +$2,534, 7 of 13 won; pattern -$337), against +$3,347 and $5,600 for this morning's bot.

Not used: US500 also past its line, a second check 15 minutes before, checks every 5/15 minutes, one trade a day, break-even stops,
long only. Skipping trades in the direction of a big move the day before looks good in every period; worth a look on fresh data.

## Old and new version on all data, year by year (added 2026-12-24)

Old = `--strategy both` as it ran on Dec 22 (branch x7f1z9). New = this branch (entry confirmation, entry margin, target). Same data,
spread and filter, fixed $100,000, real lots. 2012-2023 helped design the new rules, so only 2024 on is a real check. 2026 = to Nov 13.

| Year | Old $ | New $ | Old max drawdown | New max drawdown |
|---|---|---|---|---|
| 2012 | 24,966 | 22,310 | 15,056 | 9,419 |
| 2013 | 23,876 | 7,475 | 16,687 | 20,687 |
| 2014 | 65,836 | 58,394 | 9,428 | 6,161 |
| 2015 | -7,681 | 21,502 | 21,873 | 6,942 |
| 2016 | 12,891 | 12,361 | 18,441 | 19,057 |
| 2017 | 44,907 | 8,761 | 13,542 | 12,018 |
| 2018 | 50,813 | 69,237 | 7,899 | 6,071 |
| 2019 | 8,499 | 2,177 | 13,039 | 13,202 |
| 2020 | 29,980 | 23,687 | 11,491 | 5,416 |
| 2021 | 40,914 | 50,279 | 8,567 | 8,319 |
| 2022 | 30,207 | 27,171 | 10,552 | 6,958 |
| 2023 | 1,208 | 5,827 | 15,944 | 8,108 |
| 2024 | 31,100 | 21,905 | 9,450 | 6,810 |
| 2025 | 41,582 | 34,778 | 14,207 | 7,192 |
| 2026 | 10,059 | 30,044 | 12,328 | 6,460 |
| **All** | **409,157** | **395,907** | **28,638** | **20,687** |

Per month 2,286 / 2,212; worst month -16,654 / -8,258; losing months 38% / 37%; trades 6,111 / 3,917; won 32% / 45%; Sharpe 1.18 / 1.51.

Nov 16 - Dec 23 2026, each version's own live code replayed on broker and Dukascopy candles, 2 points of spread taken off: old +$2,682,
drawdown $5,734, 14 of 44 won; new +$2,057, drawdown $2,156, 8 of 20 won. (Dec 22: -738 / 0. Dec 23: +361 / 0.)
