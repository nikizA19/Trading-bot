# Run the bot on your HeroFX TradeLocker demo (Mac)

The bot runs on your Mac and trades through TradeLocker's official API. It needs the Mac awake and online
from 16:30 to 18:00 Sofia time (9:30 to 11:00 New York) on weekdays. Keep the lid open and the charger in.

What it does: every 5 minutes from 16:35 to 17:55 it looks at the candle that just closed. If it is the opening
candle (16:30) or a momentum candle (range at least 1.5x the average, body at least 60%) and the filter scores it
high enough, it buys (up candle) or sells (down candle) at market, risking 2% of the balance (`risk_per_trade`). The stop is twice as far as the candle's other
end, the target is 2x that stop, and once the price is one stop-distance in profit the bot moves the stop to the
entry price. One position at a time, at most 3 trades a day, no new trades after -3% or +2% on the day, everything
closed at 18:00. The filter learns from the last 2 years only. Backtest 2024–2026: about 19 trades a month, 51%
winners, profit factor about 1.25; at 2% risk the worst drawdown was 22% (12% at 1% risk).
`--strategy orb` runs the older one-trade-a-day version instead.

## One-time setup (Terminal)
```bash
# 1. Python, if you don't have it
brew install python

# 2. Get the code (or download the ZIP of this branch from GitHub and unzip it)
git clone -b claude/project-thread-64zd80 https://github.com/nikizA19/Trading-bot.git
cd Trading-bot
python3 -m pip install -r requirements.txt

# 3. Your login, kept only on your Mac
cp tradelocker.env.example tradelocker.env
open -e tradelocker.env
```
In `tradelocker.env` fill in your TradeLocker email and password, and the **server** name exactly as it appears on the
TradeLocker login screen (HEROFX). Keep `TL_ENVIRONMENT=https://demo.tradelocker.com` for the demo account, set
`TL_ACCOUNT_ID` to the demo's number (e.g. 1567702, shown next to DEMO in TradeLocker), and `TL_SYMBOL` to the Nasdaq
instrument's name exactly as TradeLocker shows it (HeroFX: NAS100.PRO).

## Check the connection with one test trade (demo only)
```bash
python3 -m sweepbot.live_tradelocker --test-trade
```
Buys 0.01 lot with a 50-point stop, moves the stop to 30 points and adds a target 100 points away (the same call
the break-even step uses), closes it about 15 seconds later and exits. Costs about the spread.

## Dry run (places nothing)
```bash
caffeinate -i python3 -m sweepbot.live_tradelocker
```
`caffeinate` stops the Mac from going to sleep. From 16:35 Sofia time the window (and `orb_live.log`) shows a line
for each candle that is a pattern, e.g. `16:45 candle: {'pattern': 'momentum', ..., 'trade': True}`, and
`DRY RUN would BUY/SELL ...` when it would trade. The first lines show the account (check it is the DEMO and its
balance) and `$... per point per lot`, which the bot reads from the broker and uses for the position size. If the
broker doesn't report it clearly, the bot says so and doesn't trade. It also skips any trade worth more than
`max_leverage` (20x) times the balance.

## Then: let it trade the demo
```bash
caffeinate -i python3 -m sweepbot.live_tradelocker --live
```
Stop it any time with Ctrl+C. Positions keep their stop on the broker side even if the script stops,
but the 18:00 close only happens while it runs.

One day only (Nikolay's choice, Dec 18): it trades one session (today's if started before 17:50 Sofia on a
weekday, otherwise the next weekday's), closes anything still open at 22:55 Sofia and then stops by itself.
```bash
caffeinate -dis python3 -m sweepbot.live_tradelocker --live --one-day
```
The Mac must stay awake (plugged in) from the start until 22:55 that day.

## Both strategies together (recommended since 2026-12-22)
The pattern trades (0.75% risk each) plus the intraday trend trades of `sweepbot/noise.py`. Trades 16:35-22:30 Sofia,
everything closed at 22:55 Sofia. One session, then it stops by itself:
```bash
cd ~/Trading-bot && source .venv/bin/activate
git fetch && git checkout claude/project-thread-x7f1z9 && git pull
caffeinate -dis python3 -m sweepbot.live_tradelocker --strategy both --live --one-day
```
Without `--live` it is a dry run: real prices, no orders. Leave out `--one-day` to run every weekday.
Sizes are under `both:` in `config.yaml`. After an error the bot logs in again and goes on with the same day; after a
restart it picks its open trades up again (`orb_both.json`, don't delete it during the day). It stays out on US market
holidays and half days. Stopping it with Ctrl+C leaves open trades at the broker with their stops, but nobody closes
them at 22:55 then.

Diary: `orb_diary.md` says for every closed trade how it ended, why, and how similar past setups did. `orb_memory.csv` and
`orb_trades.jsonl` are the data behind it; keep them. The entry confirmation is `both.confirm` in `config.yaml`.

## Test pass mode on a second demo account first (free)
1. In TradeLocker (HeroFX), open a second demo account, $100,000 if it lets you choose, and note its number.
2. Make a second login file and change only the account number in it:
   ```bash
   cd ~/Trading-bot && cp tradelocker.env demo2.env && open -e demo2.env
   ```
   Set `TL_ACCOUNT_ID=` to the new demo's number, save, close.
3. In a second Terminal window (the normal demo bot keeps running in the first):
   ```bash
   cd ~/Trading-bot && source .venv/bin/activate
   caffeinate -i python3 -m sweepbot.live_tradelocker --live --env demo2.env --phase 1 --prop-start 100000
   ```
   Use the new demo's balance after `--prop-start` if it isn't 100,000. It logs to `demo2_live.log` and trades
   like a FunderPro phase 1: 4% risk, no filter, aims at +10%, holds until 22:55 Sofia, and stops once +10% is
   reached on at least 4 trading days.

## Prop firm challenge (FunderPro Classic 2-step, $100k)
Before buying, ask FunderPro support to confirm in writing that your own Python bot may trade the account through
the TradeLocker API. Their T&Cs ban "AI-driven tools" (13.5), so tell them what it is: your own code, a few
market orders a day with a stop and a target, no high-frequency trading, and (funded phase) a filter that is a
logistic regression, a fixed formula with weights fitted to past prices.

1. In the Trading-bot folder make a second login file, `funderpro.env`, with the challenge account's details as
   FunderPro's TradeLocker shows them (it is never committed):
   ```
   TL_ENVIRONMENT=https://demo.tradelocker.com     (or https://live.tradelocker.com, see the login page)
   TL_EMAIL=...
   TL_PASSWORD=...
   TL_SERVER=...                                   (the server name on the login page)
   TL_ACCOUNT_ID=...
   TL_SYMBOL=...                                   (their Nasdaq 100 name, e.g. NAS100 or US100)
   ```
2. Check `prop:` in `config.yaml`: `start_balance` is the account size (100000), max loss 10%, daily loss 5%.
3. Start it in a second Terminal window (the demo bot can keep running in the first):
   ```bash
   cd ~/Trading-bot && source .venv/bin/activate
   caffeinate -i python3 -m sweepbot.live_tradelocker --live --env funderpro.env --phase 1
   ```
   Add `--real-money` if their `TL_ENVIRONMENT` is the live server. It logs to `funderpro_live.log`.
   The first lines should say `risk 4% per trade` and `prop phase 1: ... target +10%`.
   Phases 1 and 2 run in pass mode: 4% risk per trade, each trade aims at the rest of the phase target and stays
   open until 22:55 Sofia (15:55 New York) unless its stop or target comes first. Leave the Mac on until 23:00.
4. A phase needs at least 4 trading days, and tiny trades just to fill days are banned (T&Cs 13.7). If the
   target comes sooner, the bot places one normal trade a day (0.75% risk, normal stop, 2x target, break-even,
   out at 18:00 Sofia) until it has traded on 4 days. It keeps the days in `funderpro_state.json`: don't delete it.
5. Phase 1 stops trading once it's passed (+10% on 4 or more trading days). Request phase 2 from FunderPro, put
   the new account's details in `funderpro.env`, and run with `--phase 2` (+5%). Once funded: `--phase funded`
   (0.75% risk, filter on, no target). Funded accounts can't open trades within 2 minutes of high-impact news,
   so check with me before starting the funded phase.

A trade never risks more than 80% of what is left of the day's 5% limit. Above the 10% max loss line it may use all
but 0.5% of the room in pass mode, and half of it once funded, so a losing streak shrinks the trades before it can
break a rule. On the bot's real 2024–2026 signals with the 4-day minimum, pass mode (no filter) passed phase 1
within 4 days 30% of the time, both phases within a week each 27%, and 38% of attempts got funded in the end.
Most other attempts end up stuck near the loss line rather than failed.
