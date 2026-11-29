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

Reproduce: `python -m sweepbot.run backtest data/NAS100.parquet --out reports/NAS100`.
Example charts: `python -m sweepbot.chart data/NAS100.parquet reports/NAS100/setups.csv charts 8`.
