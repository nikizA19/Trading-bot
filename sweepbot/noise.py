"""Intraday trend leg: trade NAS100 once it leaves its normal range for that time of day.

Published rules (Zarattini, Aziz & Barbon 2024, "Beat the Market", tested there on SPY since 2007). For every
time of day the usual move away from the 9:30 open is the average of the last `lookback` days. Upper line =
higher of today's open and yesterday's close, plus band x that move; lower line the mirror image. Every
`step` minutes from 10:00 New York:

  no trade open   close above the upper line and the session average -> buy; below the lower ones -> sell
  long open       close under the upper line or the session average  -> out (and short if below the lower line)
  short open      the mirror image

Two rules on top of the paper (RESULTS.md, 2026-12-22): a new trade needs the price `entry_margin` times as far from the
middle of the lines as the line itself (barely past it earned nothing), and it takes profit `target_vol` daily
volatilities from the entry. After that a later check may open a new one.

Everything is closed at `hold`. Size: the position is worth `size` x min(max_mult, day_vol / the last vol_days
days' daily volatility) of the balance, so quiet and wild markets risk about the same. A stop sent with the
order, `stop_vol` daily volatilities away, is there for the case the bot or the connection dies.

The backtest and the live bot both call levels() and next_side(), on 5-minute candles.
"""
import numpy as np
import pandas as pd

from .strategy import _mins

BAR = 5


def sessions(df5: pd.DataFrame, cfg: dict, today: pd.Timestamp | None = None) -> dict:
    """5m bars -> one row per full session (arrays days x bars from trade_start to 16:00). Holidays, half days
    and days with big gaps are left out. today: that day is kept even though it isn't finished."""
    start, end = _mins(cfg["session"]["trade_start"]), 16 * 60
    tod = df5.index.hour * 60 + df5.index.minute
    df = df5[(tod >= start) & (tod < end) & (df5.index.weekday < 5)]
    day = df.index.normalize()
    slot = (df.index.hour * 60 + df.index.minute - start) // BAR
    n = (end - start) // BAR
    g = {k: pd.Series(df[k].to_numpy(), index=pd.MultiIndex.from_arrays([day, slot])).unstack().reindex(columns=range(n))
         for k in ("open", "high", "low", "close")}
    ok = g["close"].notna().sum(axis=1) > 0.85 * n
    if today is not None and today.normalize() in ok.index:
        ok[today.normalize()] = True
    c = g["close"][ok].ffill(axis=1).bfill(axis=1)
    return {"days": c.index, "close": c.to_numpy(), **{k: g[k][ok].fillna(c).to_numpy() for k in ("open", "high", "low")}}


def levels(s: dict, i: int, j: int, cfg: dict) -> dict | None:
    """The lines for day i right after bar j has closed, using nothing later. None: not enough history."""
    p = cfg["noise"]
    look, nv = p["lookback"], p["vol_days"]
    if i < max(look, nv + 1):
        return None
    O, H, L, C = s["open"], s["high"], s["low"], s["close"]
    usual = np.abs(C[i - look:i, j] / O[i - look:i, 0] - 1).mean()
    closes = C[i - nv - 1:i, -1]
    vol = float((closes[1:] / closes[:-1] - 1).std())
    mean = float((H[i, :j + 1] + L[i, :j + 1] + C[i, :j + 1]).mean() / 3)
    return {"price": float(C[i, j]), "avg": mean, "vol": vol,
            "up": float(max(O[i, 0], C[i - 1, -1]) * (1 + p["band"] * usual)),
            "down": float(min(O[i, 0], C[i - 1, -1]) * (1 - p["band"] * usual)),
            "mult": min(p["max_mult"], p["day_vol"] / vol) if vol > 0 else 0.0}


def next_side(side: int, v: dict) -> int:
    """Position to hold now (1 long, -1 short, 0 none), given the one held until now."""
    if v["price"] > max(v["up"], v["avg"]):
        return 1
    if v["price"] < min(v["down"], v["avg"]):
        return -1
    return 0


def entry_side(v: dict, cfg: dict) -> int:
    """Side of a new trade (0 none): next_side, and past the line by entry_margin."""
    side, mid, half = next_side(0, v), (v["up"] + v["down"]) / 2, (v["up"] - v["down"]) / 2
    return side if side * (v["price"] - mid) > cfg["noise"].get("entry_margin", 1) * half else 0


def target(px: float, side: int, v: dict, cfg: dict) -> float | None:
    x = cfg["noise"].get("target_vol")
    return px * (1 + side * x * v["vol"]) if x else None


def check_slots(cfg: dict) -> list[tuple[int, bool]]:
    """(bar index, may open a new trade) for every check of the day."""
    p, start = cfg["noise"], _mins(cfg["session"]["trade_start"])
    return [((t - start) // BAR - 1, t <= _mins(p["last_entry"]))
            for t in range(start + p["step"], _mins(p["hold"]), p["step"])]


def backtest(df5: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per trade; ret = profit as a share of the balance at size 1 (spread included)."""
    p, sp = cfg["noise"], cfg["instrument"]["spread_pct"]
    s = sessions(df5, cfg)
    O, H, L, C, days = s["open"], s["high"], s["low"], s["close"], s["days"]
    last = (_mins(p["hold"]) - _mins(cfg["session"]["trade_start"])) // BAR  # closed at this bar's open
    checks = dict(check_slots(cfg))
    rows = []

    def close(px, k, why):
        nonlocal t
        rows.append({"day": days[i], "side": t["side"], "entry_bar": t["j"], "exit_bar": k, "why": why, "mult": t["mult"],
                     "ret": (t["side"] * (px / t["px"] - 1) - sp) * t["mult"]})
        t = None

    for i in range(len(days)):
        t = None
        for j in range(last):  # bar j has just been traded through
            if t and p["stop_vol"] and t["side"] * ((L if t["side"] == 1 else H)[i, j] - t["stop"]) <= 0:
                o = O[i, j]
                close(t["stop"] if t["side"] * (o - t["stop"]) > 0 else o, j, "stop")
            if t and t["tp"] and t["side"] * ((H if t["side"] == 1 else L)[i, j] - t["tp"]) >= 0:
                o = O[i, j]
                close(t["tp"] if t["side"] * (o - t["tp"]) < 0 else o, j, "target")
            if j not in checks or (v := levels(s, i, j, cfg)) is None:
                continue
            want = next_side(t["side"] if t else 0, v)
            x = O[i, j + 1]
            if t and want != t["side"]:
                close(x, j + 1, "line")
            if t is None and (want := entry_side(v, cfg)) and checks[j]:
                t = {"side": want, "px": x, "tp": target(x, want, v, cfg), "j": j + 1, "mult": v["mult"], "stop": x * (1 - want * p["stop_vol"] * v["vol"])}
        if t:
            close(O[i, last], last, "time")
    return pd.DataFrame(rows)
