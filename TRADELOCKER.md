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
