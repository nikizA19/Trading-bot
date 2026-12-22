"""Candle patterns scanned on every bar from the 9:30 New York open to flat_time (16:30-18:00 Sofia).

Each pattern gives a market entry at the signal candle's close, a stop beyond the pattern and a
target of target_r times the risk (0 = no target); anything still open is closed at flat_time.
Optional: stop_x puts the stop stop_x times as far as the pattern's own stop, and breakeven_r moves
the stop to the entry once the trade is breakeven_r risks in profit. Shorts are the same
code run on the price series turned upside down. The ML filter then learns which ones to take.

  orb5          first 5-minute candle's direction (the current live strategy, 5m only)
  or15_break    close beyond the first 15 minutes' high/low
  momentum      a big candle (range >= 1.5 ATR, body >= 60%), followed
  engulfing     engulfing candle after three closes the other way
  inside_break  close beyond the mother candle of an inside bar
  avg_reclaim   close back across the session's average price
  ema_pullback  9 EMA above 21 EMA, dip to the 21 EMA, close back above the 9
  fvg_retest    price dips into a fair value gap left earlier today and closes back out of it
"""
import numpy as np
import pandas as pd

from .data import resample
from .strategy import Setup, _atr, _mins

PATTERNS = ["orb5", "or15_break", "momentum", "engulfing", "inside_break", "avg_reclaim",
            "ema_pullback", "fvg_retest"]
PATTERN_FEATURES = ["side", "tf", "minutes_from_open", "weekday", "risk_atr", "risk_datr", "range_atr",
                    "body_share", "dist_avg_atr", "pos_in_or", "day_move_atr", "gap_datr", "ema_trend",
                    "n_today"] + [f"pat_{p}" for p in PATTERNS]


def _ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def _scan(O, H, L, C, atr, e9, e21, tod, start, last):
    """Long signals on one day's bars (mirror the prices for shorts). Returns [(i, pattern, stop)]."""
    out = []
    w = np.flatnonzero((tod >= start) & (tod <= last))
    if len(w) == 0:
        return out
    a = w[0]
    tp = (H + L + C) / 3
    avg = np.full(len(C), np.nan)
    avg[a:] = np.cumsum(tp[a:]) / np.arange(1, len(C) - a + 1)
    or15 = np.flatnonzero((tod >= start) & (tod < start + 15))
    or_hi = H[or15].max() if len(or15) else np.nan
    gaps = []  # (top, bottom) of bullish gaps still open
    for i in w:
        rng = H[i] - L[i]
        if rng <= 0:
            continue
        up = C[i] > O[i]
        if i - 2 >= a and L[i] > H[i - 2]:
            gaps.append((L[i], H[i - 2]))
        if i == a and up:
            out.append((i, "orb5", L[i]))
        if i - 1 >= a and tod[i] >= start + 15 and C[i] > or_hi >= C[i - 1]:
            out.append((i, "or15_break", L[i]))
        if up and rng >= 1.5 * atr[i] and (C[i] - O[i]) / rng >= 0.6:
            out.append((i, "momentum", L[i]))
        if i >= 3 and up and C[i - 1] < O[i - 1] and C[i] > O[i - 1] and O[i] <= C[i - 1] \
                and C[i - 1] < C[i - 2] < C[i - 3]:
            out.append((i, "engulfing", min(L[i], L[i - 1])))
        if i - 2 >= a and H[i - 1] <= H[i - 2] and L[i - 1] >= L[i - 2] and C[i] > H[i - 2]:
            out.append((i, "inside_break", L[i - 2]))
        if i - 1 >= a and C[i - 1] < avg[i - 1] and C[i] > avg[i]:
            out.append((i, "avg_reclaim", L[i]))
        if e9[i] > e21[i] and L[i] <= e21[i] and C[i] > e9[i]:
            out.append((i, "ema_pullback", L[i]))
        keep = []
        for top, bot in gaps:
            if C[i] < bot:
                continue  # gap filled through: gone
            if L[i] <= top < C[i] and up and (top, bot) != (L[i], H[i - 2]):
                out.append((i, "fvg_retest", min(L[i], bot)))
                continue  # used once
            keep.append((top, bot))
        gaps = keep
    return out


def find_setups(df1: pd.DataFrame, cfg: dict, tf: int = 5, only_day: pd.Timestamp | None = None) -> list[Setup]:
    """df1: 1-minute bars (or already tf-minute bars). only_day: scan just that day (the live bot)."""
    p, ss = cfg["patterns"], cfg["session"]
    target_r = p["target_r"] or 1e6
    stop_x, be_r = p.get("stop_x", 1), p.get("breakeven_r", 0)
    step = df1.index.to_series().diff().min()
    df = df1 if step == pd.Timedelta(minutes=tf) else resample(df1, tf)
    O, H, L, C = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    atr = _atr(H, L, C, 14)
    tod = (df.index.hour * 60 + df.index.minute).to_numpy()
    day = df.index.normalize()
    d = df1.resample("1D").agg({"high": "max", "low": "min", "open": "first", "close": "last"}).dropna()
    d_atr = pd.Series(_atr(d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy(), 14),
                      index=d.index).shift(1)
    prev_close = d["close"].shift(1)
    start = _mins(ss["trade_start"])
    last = _mins(p.get("entry_end") or ss["flat_time"]) - 2 * tf  # the trade needs at least one bar to run
    use = set(p["use"])
    out = []
    bounds = np.flatnonzero(np.r_[True, day[1:] != day[:-1], True])
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        t0 = day[lo]
        if only_day is not None and t0 != only_day.normalize():
            continue
        da, pc = d_atr.get(t0, np.nan), prev_close.get(t0, np.nan)
        sl = slice(max(lo - 60, 0), hi)  # some bars before the open so ATR/EMA are warm
        if not (da > 0) or not np.any((tod[lo:hi] >= start) & (tod[lo:hi] <= last)):
            continue
        n_today = 0
        sigs = []
        for side in (1, -1):
            o, h, l, c = (side * O[sl], side * H[sl], side * L[sl], side * C[sl]) if side == 1 else \
                (-O[sl], -L[sl], -H[sl], -C[sl])
            e9, e21 = _ema(c, 9), _ema(c, 21)
            off = sl.start
            day_mask = np.arange(off, hi) >= lo
            t = np.where(day_mask, tod[sl], -1)
            for i, name, stop in _scan(o, h, l, c, atr[sl], e9, e21, t, start, last):
                sigs.append((i + off, side, name, stop, o, h, l, c, e9, e21, i, t))
        sigs.sort(key=lambda s: s[0])
        for gi, side, name, stop_m, o, h, l, c, e9, e21, i, t in sigs:
            if name not in use or (name == "orb5" and tf != 5):
                continue
            risk = c[i] - stop_m
            if risk <= 0 or risk < p["min_stop_pct"] * abs(c[i]):
                continue
            ts = df.index[gi]
            a = np.flatnonzero(t >= start)[0]
            tp = (h + l + c) / 3
            avg = tp[a:i + 1].mean()
            orb = np.flatnonzero((t >= start) & (t < start + 15))
            orb = orb[orb <= i]  # only the part of the opening range that has happened by this candle
            or_hi, or_lo = (h[orb].max(), l[orb].min()) if len(orb) else (c[a], c[a])
            rng = h[i] - l[i]
            f = {"side": side, "tf": tf, "market": 1, "pattern": name,
                 "minutes_from_open": int(tod[gi] - start), "weekday": ts.weekday(),
                 "risk_atr": risk / atr[gi], "risk_datr": risk / da, "range_atr": rng / atr[gi],
                 "body_share": (c[i] - o[i]) / rng if rng > 0 else 0.0,
                 "dist_avg_atr": (c[i] - avg) / atr[gi],
                 "pos_in_or": float(np.clip((c[i] - (or_hi + or_lo) / 2) / max(or_hi - or_lo, 1e-9), -20, 20)),
                 "day_move_atr": (c[i] - o[a]) / da, "gap_datr": (o[a] - side * pc) / da,
                 "ema_trend": (e9[i] - e21[i]) / atr[gi], "n_today": n_today,
                 **{f"pat_{q}": int(q == name) for q in PATTERNS}}
            n_today += 1
            entry, s = side * c[i], stop_x * risk  # the stop goes stop_x pattern-risks away
            out.append(Setup(side, ts, ts + pd.Timedelta(minutes=tf), entry, entry - side * s,
                             entry + side * target_r * s, [name], f,
                             breakeven=entry + side * be_r * s if be_r else None))
    return out
