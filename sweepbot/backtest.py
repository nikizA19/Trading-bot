"""Trade every setup on 1-minute bars, then run the account with the risk rules."""
import math

import numpy as np
import pandas as pd

from .strategy import Setup, _mins


def simulate(setups: list[Setup], df1: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Outcome of each setup on its own (no account rules). One row per setup."""
    ss, st = cfg["session"], cfg["strategy"]
    spread_pct = cfg["instrument"]["spread_pct"]
    o, h, l, c = (df1[x].to_numpy() for x in ("open", "high", "low", "close"))
    rows = []
    for s in setups:
        day = s.confirm_time.normalize()
        deadline = min(s.confirm_time + pd.Timedelta(minutes=st["order_valid_minutes"]),
                       day + pd.Timedelta(minutes=_mins(ss["trade_end"])))
        flat = s.flat or day + pd.Timedelta(minutes=_mins(ss["flat_time"]))
        a, d, z = df1.index.searchsorted([s.confirm_time, deadline, flat])
        if s.side == 1:
            O, H, L, C = o[a:z], h[a:z], l[a:z], c[a:z]
        else:
            O, H, L, C = -o[a:z], -l[a:z], -h[a:z], -c[a:z]
        e, sl, tp = s.side * s.entry, s.side * s.stop, s.side * s.target
        risk = e - sl
        row = {"confirm_time": s.confirm_time, "side": s.side, "entry": s.entry,
               "stop": s.stop, "target": s.target, "risk_points": risk,
               "swept": "+".join(s.swept), **s.features}
        if z <= a:  # no bars left before the close (data gap)
            rows.append({**row, "filled": False})
            continue
        n = d - a
        touch = np.array([0]) if s.features.get("market") else np.flatnonzero(L[:n] <= e)
        missed = np.flatnonzero(H[:n] >= tp)
        if len(touch) == 0 or (len(missed) and missed[0] < touch[0]):
            rows.append({**row, "filled": False})
            continue
        f = touch[0]
        stop_hit = np.flatnonzero(L[f:] <= sl)
        tgt_hit = np.flatnonzero(H[f + 1:] >= tp) + 1  # a target in the fill minute is not counted
        ks = stop_hit[0] if len(stop_hit) else 10**9
        kt = tgt_hit[0] if len(tgt_hit) else 10**9
        if s.breakeven is not None:  # stop to entry from the minute after price reaches the trigger
            kb = np.flatnonzero(H[f:] >= s.side * s.breakeven)
            if len(kb) and kb[0] < ks:
                be_hit = np.flatnonzero(L[f + kb[0] + 1:] <= e) + kb[0] + 1
                if len(be_hit) and be_hit[0] < ks:
                    ks, sl = be_hit[0], e
        if ks <= kt and ks < 10**9:
            k, px, why = ks, min(sl, O[f + ks]) if ks > 0 else sl, "stop"
        elif kt < 10**9:
            k, px, why = kt, tp, "target"
        else:
            k, px, why = len(C) - f - 1, C[-1], "time"
        rows.append({**row, "filled": True, "fill_time": df1.index[a + f],
                     "exit_time": df1.index[a + f + k], "exit_reason": why,
                     "R": (px - e - abs(e) * spread_pct) / risk})
    return pd.DataFrame(rows)


def run_account(trades: pd.DataFrame, cfg: dict, take: pd.Series | None = None) -> dict:
    """Apply risk per trade, daily stop/target, one position at a time and withdrawals."""
    rk, ins, wd = cfg["risk"], cfg["instrument"], cfg["withdrawals"]
    tr = trades[trades["filled"]].copy()
    if take is not None:
        tr = tr[take.reindex(tr.index).fillna(False).astype(bool)]
    tr = tr.sort_values("fill_time", kind="stable")

    bal, withdrawn, next_wd = rk["start_balance"], 0.0, wd["first_target"]
    busy_until, day, day_start, day_pnl, day_n = None, None, bal, 0.0, 0
    log, curve, wlog = [], [], []
    for _, r in tr.iterrows():
        d = r["fill_time"].date()
        if d != day:
            if day is not None and bal >= next_wd:
                w = bal * wd["withdraw_fraction"]
                bal -= w
                withdrawn += w
                wlog.append((day, w))
                next_wd = bal * wd["next_multiple"]
            day, day_start, day_pnl, day_n = d, bal, 0.0, 0
        if busy_until is not None and r["fill_time"] < busy_until:
            continue
        if day_n >= rk["max_trades_per_day"] or day_pnl <= -rk["daily_loss_limit"] * day_start \
                or day_pnl >= rk["daily_profit_target"] * day_start:
            continue
        risk_cash = bal * rk["risk_per_trade"]
        lots = math.floor(risk_cash / (r["risk_points"] * ins["value_per_point_per_lot"])
                          / ins["lot_step"]) * ins["lot_step"]
        if lots < ins["min_lot"] - 1e-9:
            continue  # stop too wide for this balance at the minimum lot
        pnl = r["R"] * r["risk_points"] * ins["value_per_point_per_lot"] * lots \
            - ins["commission_per_lot"] * lots
        bal += pnl
        day_pnl += pnl
        day_n += 1
        busy_until = r["exit_time"]
        log.append({**r.to_dict(), "lots": lots, "pnl": pnl, "balance": bal})
        curve.append((r["exit_time"], bal + withdrawn))
    return {"trades": pd.DataFrame(log), "balance": bal, "withdrawn": withdrawn,
            "withdrawals": wlog, "curve": curve}


def stats(res: dict, start_balance: float) -> dict:
    t = res["trades"]
    if t.empty:
        return {"trades": 0}
    wins, losses = t[t["pnl"] > 0], t[t["pnl"] <= 0]
    eq = np.array([start_balance] + [v for _, v in res["curve"]])
    peak = np.maximum.accumulate(eq)
    days = (t["exit_time"].iloc[-1] - t["fill_time"].iloc[0]).days or 1
    return {
        "trades": len(t),
        "win_rate": round(len(wins) / len(t), 3),
        "avg_R": round(t["R"].mean(), 3),
        "profit_factor": round(wins["pnl"].sum() / max(-losses["pnl"].sum(), 1e-9), 2),
        "net_pnl": round(res["balance"] + res["withdrawn"] - start_balance, 2),
        "end_balance": round(res["balance"], 2),
        "withdrawn": round(res["withdrawn"], 2),
        "max_drawdown_pct": round(((peak - eq) / peak).max() * 100, 1),
        "trades_per_month": round(len(t) / days * 30.4, 1),
    }


def r_stats(trades: pd.DataFrame) -> dict:
    """Account-free view: every filled setup at 1R risk."""
    f = trades[trades["filled"]]
    if f.empty:
        return {"setups": len(trades), "filled": 0}
    cum = f.sort_values("fill_time")["R"].cumsum().to_numpy()
    dd = (np.maximum.accumulate(np.concatenate([[0], cum])) - np.concatenate([[0], cum])).max()
    pos, neg = f.loc[f["R"] > 0, "R"].sum(), -f.loc[f["R"] <= 0, "R"].sum()
    return {"setups": len(trades), "filled": len(f), "win_rate": round((f["R"] > 0).mean(), 3),
            "avg_R": round(f["R"].mean(), 3), "total_R": round(f["R"].sum(), 1),
            "profit_factor": round(pos / max(neg, 1e-9), 2), "max_dd_R": round(dd, 1)}
