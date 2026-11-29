# Run the breakout bot on your HeroFX TradeLocker demo (Mac)

The bot runs on your Mac and trades through TradeLocker's official API. It needs the Mac awake and online
from 16:35 to 22:55 Sofia time (9:35 to 15:55 New York) on weekdays. Keep the lid open and the charger in.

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
TradeLocker login screen. `TL_SYMBOL` must be the Nasdaq instrument's name exactly as TradeLocker shows it (e.g. NAS100).

## Day 1–2: dry run (places nothing)
```bash
caffeinate -i python3 -m sweepbot.live_tradelocker
```
`caffeinate` stops the Mac from going to sleep. At 16:35 Sofia time the window (and `orb_live.log`) shows
`decision {...}` and `DRY RUN would buy/sell ...`. The first lines also print the instrument's details:
check its lot/contract size matches `value_per_point_per_lot` in `config.yaml` (1 lot = $1 per point by default).

## Then: let it trade the demo
```bash
caffeinate -i python3 -m sweepbot.live_tradelocker --live
```
Stop it any time with Ctrl+C. Positions keep their stop and target on the broker side even if the script stops,
but the 15:55 close only happens while it runs.
