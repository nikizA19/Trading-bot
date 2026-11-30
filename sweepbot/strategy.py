"""Liquidity sweep setups on 5-minute bars.

Long:  sell-side liquidity (PDL, Asia low, London low, equal lows) is swept
       -> a 5m candle closes above the last swing high (BOS / CHoCH)
       -> limit buy at the bullish FVG (or order block) left by that move
       -> stop below the sweep low
       -> target = nearest buy-side liquidity (swing high, session high, PDH)
          that pays at least the daily profit target.
Short: the same on the price series turned upside down, so both sides run
       through one piece of code.
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


FUNNEL = Counter()  # where candidate setups drop out, for tuning on in-sample data


def _mins(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _in_window(tod: np.ndarray, start: str, end: str) -> np.ndarray:
    s, e = _mins(start), _mins(end)
    return (tod >= s) & (tod < e) if s < e else (tod >= s) | (tod < e)


def _atr(h, l, c, n):
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def _pivots(x: np.ndarray, k: int, highs: bool) -> np.ndarray:
    """Bars that are the extreme of the k bars on each side (confirmed k bars later)."""
    s = pd.Series(x)
    w = s.rolling(2 * k + 1, center=True)
    ext = w.max() if highs else w.min()
    return np.flatnonzero((s == ext).to_numpy())


@dataclass
class Setup:
    side: int                 # 1 long, -1 short
    sweep_time: pd.Timestamp
    confirm_time: pd.Timestamp  # close of the BOS candle; the limit order goes in here
    entry: float
    stop: float
    target: float
    swept: list
    features: dict = field(default_factory=dict)
    flat: pd.Timestamp | None = None  # close time if not the config's flat_time
    breakeven: float | None = None  # once price trades here, the stop moves to the entry


def find_setups(df5: pd.DataFrame, cfg: dict, tf: int = 5) -> list[Setup]:
    """df5: bars of `tf` minutes (5 or 1). Times in the config are minutes, so they mean
    the same thing on either chart."""
    st, ss, rk = cfg["strategy"], cfg["session"], cfg["risk"]
    spread_pct = cfg["instrument"]["spread_pct"]
    need_rr = rk["daily_profit_target"] / rk["risk_per_trade"]

    idx = df5.index
    tod = (idx.hour * 60 + idx.minute).to_numpy()
    # Session day runs 18:00 -> 17:00 New York (index CFD / futures day).
    sday = (idx + pd.Timedelta(hours=6)).normalize().to_numpy()
    days, day_start = np.unique(sday, return_index=True)
    day_end = np.append(day_start[1:], len(idx))
    in_asia = _in_window(tod, *ss["asia"])
    in_london = _in_window(tod, *ss["london"])
    in_trade = _in_window(tod, ss["trade_start"], ss["trade_end"])

    out = []
    for side in (1, -1):
        if side == 1:
            O, H, L, C = (df5[c].to_numpy() for c in ("open", "high", "low", "close"))
        else:  # mirror the chart: highs become lows, a short becomes a long
            O, H, L, C = (-df5[c].to_numpy() for c in ("open", "low", "high", "close"))
        atr = _atr(H, L, C, st["atr_period"])
        k = st["swing_lookback"]  # structure (BOS) swings, in bars of this chart
        kl = max(k, round(st["liquidity_swing_minutes"] / tf))  # liquidity swings, same on any chart
        sw = {"k": k, "kl": kl, "bos_hi": _pivots(H, k, True),
              "liq_lo": _pivots(L, kl, False), "liq_hi": _pivots(H, kl, True), "tf": tf}

        for d in range(1, len(days)):
            a, b = day_start[d], day_end[d]
            pa, pb = day_start[d - 1], day_end[d - 1]
            trade_bars = a + np.flatnonzero(in_trade[a:b])
            if len(trade_bars) == 0:
                continue
            out += _scan_day(side, idx, O, H, L, C, atr, sw, a, b, pa, pb,
                             trade_bars, in_asia, in_london, st, need_rr, spread_pct)
    out.sort(key=lambda s: s.confirm_time)
    return out


def _scan_day(side, idx, O, H, L, C, atr, sw, a, b, pa, pb,
              trade_bars, in_asia, in_london, st, need_rr, spread_pct):
    setups = []
    k, kl, tf = sw["k"], sw["kl"], sw["tf"]
    sw_lo, sw_hi, bos_hi = sw["liq_lo"], sw["liq_hi"], sw["bos_hi"]
    use = set(st["levels"])
    # Liquidity below price: (name, price, index of the bar after which it must stay untouched)
    levels = []
    if "pdh_pdl" in use:
        levels.append(("pdl", L[pa:pb].min(), a - 1))
    for name, mask in (("asia", in_asia), ("london", in_london)):
        if name in use:
            m = a + np.flatnonzero(mask[a:b])
            m = m[m < trade_bars[0]]
            if len(m):
                levels.append((name, L[m].min(), m[-1]))
    pdh = H[pa:pb].max()

    i, last = trade_bars[0], trade_bars[-1]
    while i <= last:
        # Equal lows: two confirmed swing lows from yesterday or today, close together.
        lv = list(levels)
        if "equal_hl" in use:
            piv = sw_lo[(sw_lo >= pa) & (sw_lo + kl < i)]
            tol = st["equal_hl_tolerance_atr"] * atr[i - 1]
            v = L[piv]
            xs, ys = np.nonzero(np.triu(abs(v[:, None] - v[None, :]) <= tol, 1))
            lv += [("equal", min(v[x], v[y]), piv[y]) for x, y in zip(xs, ys)]
        alive = [(n, p) for n, p, f in lv if f + 1 >= i or L[f + 1:i].min() > p]
        hit = [(n, p) for n, p in alive if L[i] < p]
        if not hit:
            i += 1
            continue

        FUNNEL["sweeps"] += 1
        # Sweep at bar i. Structure to break: last confirmed swing high before it.
        top = max(p for _, p in hit)
        prior = bos_hi[(bos_hi < i) & (bos_hi + k <= i)]
        i_next = i + 1
        if len(prior) == 0:
            FUNNEL["no_prior_swing"] += 1
            i = i_next
            continue
        bos = H[prior[-1]]
        ext, ext_i = L[i], i
        conf = None
        for j in range(i, min(i + st["max_minutes_sweep_to_bos"] // tf + 1, b)):
            if L[j] < ext:
                ext, ext_i = L[j], j
            if top - ext > st["max_sweep_depth_atr"] * atr[j]:
                break  # kept going: a breakout, not a sweep
            if C[j] > bos:
                conf = j
                break
        if conf is None or idx[conf] > idx[last]:
            FUNNEL["no_bos"] += 1
            i = i_next
            continue
        j = conf
        i_next = j + 1

        market = st["entry_price"] == "market"  # enter on the close of the BOS candle
        zone = ("none", C[j], C[j]) if market else _entry_zone(O, H, L, C, ext_i, j, st)
        if zone is None:
            FUNNEL["no_zone"] += 1
            i = i_next
            continue
        ztype, zlo, zhi = zone
        entry = zhi if st["entry_price"] in ("edge", "market") else (zlo + zhi) / 2
        stop = ext - st["stop_buffer_atr"] * atr[j]
        risk = entry - stop
        if risk <= 0 or risk > st["max_stop_atr"] * atr[j]:
            FUNNEL["stop_too_wide"] += 1
            i = i_next
            continue

        # Buy-side liquidity above: PDH and today's/yesterday's swing highs still untouched.
        cands = [(pdh, a - 1)] + [(H[p], p) for p in sw_hi[(sw_hi >= pa) & (sw_hi + kl <= j)]]
        tgt = None
        for p, f in sorted(cands):
            if p <= entry or (f + 1 <= j and H[f + 1:j + 1].max() >= p):
                continue
            rr = (p - entry - abs(entry) * spread_pct) / risk
            if need_rr <= rr <= st["max_rr"]:
                tgt = p
                break
        if tgt is None:
            FUNNEL["no_target"] += 1
            i = i_next
            continue

        rng = max(pdh - L[pa:pb].min(), 1e-9)
        f = {
            "side": side,
            "tf": tf,
            "minutes_from_open": int((idx[j] - idx[j].normalize()).seconds / 60) - 570,
            "weekday": idx[j].weekday(),
            "risk_atr": risk / atr[j],
            "rr": (tgt - entry - abs(entry) * spread_pct) / risk,
            "sweep_depth_atr": (top - ext) / atr[j],
            "n_swept": len(hit),
            "swept_pd": int(any(n == "pdl" for n, _ in hit)),
            "swept_asia": int(any(n == "asia" for n, _ in hit)),
            "swept_london": int(any(n == "london" for n, _ in hit)),
            "swept_equal": int(any(n == "equal" for n, _ in hit)),
            "minutes_to_bos": (j - i) * tf,
            "displacement_atr": (C[j] - ext) / atr[j],
            "zone_fvg": int(ztype == "fvg"),
            "market": int(market),
            "zone_atr": (zhi - zlo) / atr[j],
            "atr_regime": atr[j] / np.median(atr[max(0, j - 1380):j + 1]),
            "prev_day_dir": (C[pb - 1] - O[pa]) / rng,
            "pos_in_prev_range": (entry - L[pa:pb].min()) / rng,
            "day_move_atr": (C[j] - O[a]) / atr[j],
        }
        FUNNEL["setups"] += 1
        setups.append(Setup(side, idx[i], idx[j] + pd.Timedelta(minutes=tf), side * entry, side * stop, side * tgt,
                            [("pdh" if side == -1 else "pdl") if n == "pdl" else n for n, _ in hit], f))
        i = i_next
    return setups


def _entry_zone(O, H, L, C, ext_i, j, st):
    """Unfilled bullish FVG (or order block) created by the move off the sweep low."""
    mode = st["entry_zone"]
    if mode in ("fvg", "fvg_then_ob"):
        for m in range(j, ext_i + 1, -1):  # most recent gap first
            lo, hi = H[m - 2], L[m]
            if hi > lo and (m == j or L[m + 1:j + 1].min() > hi):
                return "fvg", lo, hi
    if mode in ("ob", "fvg_then_ob"):
        for m in range(ext_i, max(ext_i - 4, -1), -1):  # last down candle at the low
            if C[m] < O[m]:
                lo, hi = L[m], O[m]
                if ext_i + 1 > j or L[ext_i + 1:j + 1].min() > hi:
                    return "ob", lo, hi
                return None
    return None

