# ORB_Nasdaq Expert Advisor (HeroFX MT5 demo)

One trade a day on NAS100. At 9:35 New York (normally 16:35 in Sofia) it reads the 9:30–9:35 candle,
scores it with the ML filter and, if it passes, enters in that candle's direction with the stop at the
other end of the candle and the target at 10x the risk. Anything still open is closed at 15:55 New York.

## Install
1. In MT5: **File > Open Data Folder**, then open `MQL5/Experts`. Copy `ORB_Nasdaq.mq5` and `ORB_Model.mqh` there.
2. Press **F4** (MetaEditor), open `ORB_Nasdaq.mq5`, press **F7** to compile. It must say 0 errors.
3. **Tools > Options > Charts > Max bars in chart: Unlimited** (the filter needs ~70 days of 1-minute history).
4. Open a NAS100 chart, drag `ORB_Nasdaq` onto it, tick "Allow Algo Trading", and switch on the **Algo Trading** button.
5. In the **Experts** tab check the line `server clock = New York + X h. Check: New York now ...`:
   the New York time it prints must be right.

## Test it first
Strategy Tester (**Ctrl+R**): Expert `ORB_Nasdaq`, symbol NAS100, "1 minute OHLC" or "Every tick based on real ticks",
a date range like 2025. Set `TesterServerMinusNY` to the X from step 5 (most brokers: 7).

## Settings
`RiskPercent` 1, `TargetR` 10, `UseMLFilter` true, `DailyLossLimitPct` 3, `MaxSpreadPoints` 5.
Withdrawal: an alert (and a phone push, if set up in Tools > Options > Notifications) at $1,000 telling you
to withdraw half, then again each time the rest has tripled. MT5 cannot withdraw by itself.

## Updating the filter
`python -m sweepbot.run backtest data/NAS100.parquet --strategy orb --out reports/NAS100_orb`
then `python -m sweepbot.export_mt5 reports/NAS100_orb/setups.csv` rewrites `ORB_Model.mqh`. Recompile.
`expected_last_days.csv` lists what the backtest decided on the last 30 days, to compare with the EA's log.
