"""Opening range breakout, as published for Nasdaq (Zarattini, Barbon & Aziz, 2023):
the first 5-minute candle after 9:30 sets the direction. Up candle -> buy at the next
candle's open, down candle -> sell. Stop at the other end of the first candle.
Target = a fixed multiple of the risk, otherwise out at flat_time. Doji days are skipped."""
import numpy as np
import pandas as pd

from .strategy import Setup, _atr, _mins


def find_setups(df1: pd.DataFrame, cfg: dict) -> list[Setup]:
    o = cfg["orb"]
    n = o["range_minutes"]
    df = df1.resample(f"{n}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    day_rng = df1.resample("1D").agg({"high": "max", "low": "min", "open": "first", "close": "last"}).dropna()
    d_atr = pd.Series(_atr(day_rng["high"].to_numpy(), day_rng["low"].to_numpy(),
                           day_rng["close"].to_numpy(), 14), index=day_rng.index)
    # Which open: New York by default, or e.g. London 08:00 / Tokyo 09:00 in their own clocks.
    local = df.index.tz_convert(o.get("open_tz", "America/New_York"))
    first = df[(local.hour * 60 + local.minute) == _mins(o.get("open_time", cfg["session"]["trade_start"]))]
    hold = o.get("hold_minutes")
    or_rng = (first["high"] - first["low"])
    avg_or = or_rng.rolling(14).mean().shift(1)  # only past days
    prev_close = day_rng["close"].shift(1)

    out = []
    for t, b in first.iterrows():
        if b["close"] == b["open"] or np.isnan(avg_or.get(t, np.nan)):
            continue
        side = 1 if b["close"] > b["open"] else -1
        entry = b["close"]  # = next candle's open on continuous data
        stop = b["low"] if side == 1 else b["high"]
        risk = abs(entry - stop)
        if risk <= 0:
            continue
        day = t.normalize()
        pc = prev_close.get(day, np.nan)
        atr_d = d_atr.shift(1).get(day, np.nan)
        f = {
            "side": side, "tf": n, "market": 1,
            "or_vs_avg": (b["high"] - b["low"]) / avg_or[t],
            "body_share": abs(b["close"] - b["open"]) / (b["high"] - b["low"]),
            "gap_atr": side * (b["open"] - pc) / atr_d if atr_d == atr_d else 0.0,
            "or_atr": (b["high"] - b["low"]) / atr_d if atr_d == atr_d else 0.0,
            "weekday": t.weekday(),
        }
        out.append(Setup(side, t, t + pd.Timedelta(minutes=n), entry, stop,
                         entry + side * o["target_r"] * risk, ["opening_range"], f,
                         t + pd.Timedelta(minutes=n + hold) if hold else None))
    return out
