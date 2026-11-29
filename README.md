# Liquidity sweep bot (NAS100 / US500)

Trades one setup on 5-minute bars, New York session only:

1. **Liquidity**: previous day high/low, Asia high/low, London high/low, equal highs/lows.
2. **Sweep**: price trades through one of those levels without running away (a breakout is skipped).
3. **Confirmation**: a 5m candle closes beyond the last swing point (BOS / CHoCH) within an hour.
4. **Entry**: limit order at the fair value gap the move left (order block if there is no gap), valid 30 min.
5. **Stop**: just beyond the sweep extreme.
6. **Target**: the nearest untouched liquidity (swing high/low, previous day high/low) that pays at least the daily profit target.
7. **Account rules**: risk % per trade, daily profit target, daily loss limit, max trades per day,
   one position at a time, withdraw 50% at $1,000 then every time the rest triples.
8. **ML filter**: a small walk-forward model scores each setup and skips the weak ones. It is only ever
   tested on months it was not trained on.

Every number is in `config.yaml`.

```bash
pip install -r requirements.txt
python -m sweepbot.run download NAS100 2019-01-01 2026-11-27   # Dukascopy CFD prices, 1-minute
python -m sweepbot.run backtest data/NAS100.parquet            # writes reports/
pytest -q
```

An MT5 export works too: `sweepbot.data.load_mt5_csv(path, server_utc_offset_hours)`.

Fills are simulated on 1-minute bars. If the stop and target are both touched in the same minute,
the stop is assumed. The spread from the config is charged on every trade.
