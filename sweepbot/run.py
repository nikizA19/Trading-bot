"""python -m sweepbot.run download NAS100 2019-01-01 2026-11-27
   python -m sweepbot.run backtest data/NAS100.parquet [--config config.yaml]"""
import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from . import backtest, data, ml, orb, patterns, strategy


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("symbol", choices=list(data.HISTDATA))
    d.add_argument("start")
    d.add_argument("end")
    d.add_argument("--source", choices=["histdata", "dukascopy"], default="histdata")
    b = sub.add_parser("backtest")
    b.add_argument("data")
    b.add_argument("--config", default="config.yaml")
    b.add_argument("--out", default="reports")
    b.add_argument("--strategy", choices=["sweep", "orb", "patterns"], default="sweep")
    a = ap.parse_args()

    if a.cmd == "download":
        out = Path(f"data/{a.symbol}.parquet")
        if a.source == "histdata":
            df = data.download_histdata(a.symbol, int(a.start[:4]), int(a.end[:4]), out)
        else:
            df = data.download_dukascopy(a.symbol, a.start, a.end, out)
        print(f"{len(df)} bars {df.index[0]} -> {df.index[-1]}")
        return

    cfg = yaml.safe_load(open(a.config))
    df1 = data.load(Path(a.data))
    setups = []
    if a.strategy == "orb":
        setups = orb.find_setups(df1, cfg)
    elif a.strategy == "patterns":
        for tf in cfg["patterns"]["timeframes"]:
            setups += patterns.find_setups(df1, cfg, tf)
    else:
        for tf in cfg["strategy"]["timeframes"]:
            setups += strategy.find_setups(df1 if tf == 1 else data.resample(df1, tf), cfg, tf)
    setups.sort(key=lambda s: s.confirm_time)
    trades = backtest.simulate(setups, df1, cfg)
    oos = pd.Timestamp(cfg["backtest"]["oos_start"], tz=data.NY)
    is_, os_ = trades[trades["confirm_time"] < oos], trades[trades["confirm_time"] >= oos]
    bal = cfg["risk"]["start_balance"]

    feats = {"orb": ml.ORB_FEATURES, "patterns": patterns.PATTERN_FEATURES}.get(a.strategy, ml.FEATURES)
    trades[feats] = trades[feats].fillna(0)
    scored = ml.walk_forward(trades, cfg, feats)
    sc_oos = scored[(scored["fill_time"] >= oos) & scored["p_win"].notna()]
    base = os_[os_["filled"] & os_.index.isin(sc_oos.index)]

    rep = {
        "data": f"{df1.index[0]:%Y-%m-%d} -> {df1.index[-1]:%Y-%m-%d}",
        "timeframes": cfg["strategy"]["timeframes"],
        "rules_in_sample_R": {int(tf): backtest.r_stats(is_[is_["tf"] == tf]) for tf in is_["tf"].unique()},
        "rules_out_of_sample_R": {int(tf): backtest.r_stats(os_[os_["tf"] == tf]) for tf in os_["tf"].unique()},
        "account_in_sample": backtest.stats(backtest.run_account(is_, cfg), bal),
        "account_out_of_sample": backtest.stats(backtest.run_account(os_, cfg), bal),
        "ml_out_of_sample": {
            "all_setups_R": backtest.r_stats(base.assign(filled=True)),
            "ml_taken_R": backtest.r_stats(sc_oos[sc_oos["take"]].assign(filled=True)),
            "ml_skipped_R": backtest.r_stats(sc_oos[~sc_oos["take"]].assign(filled=True)),
            "account_with_ml": backtest.stats(
                backtest.run_account(os_, cfg, take=scored["take"]), bal),
        },
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out / "setups_scored.csv", index=False)
    trades.to_csv(out / "setups.csv", index=False)
    (out / "report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
