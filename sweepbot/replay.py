"""Replay the live bot (live_tradelocker.run_day_patterns, unchanged) on past 5-minute candles.

    python -m sweepbot.replay orb_bars.csv 2026-12-03 2026-12-04 --phase 1 --prop-start 88726 --balance 85211.60
    python -m sweepbot.replay orb_bars.csv 2026-12-03 --balance 85211.60          # the normal bot
    python -m sweepbot.replay broker 2026-12-14 --balance 85211.60               # candles straight from TradeLocker

orb_bars.csv: 5-minute candles in New York time (the live bot writes <name>_bars.csv after each session).
A fake broker serves the candles up to the replay clock, fills market orders at the next candle's open
(no spread or slippage), and closes on the stop or target as candles pass. If a candle touches both, it
counts the stop. Nothing is sent to any broker.
"""
import argparse
import json
import logging
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from . import live_both, live_tradelocker as lt
from .data import NY


class ReplayBroker:
    def __init__(self, bars: pd.DataFrame, clock: dict, acct: dict):
        self.bars, self.clock, self.a = bars, clock, acct
        self.details = {"lotSize": 100, "minLot": 0.01, "lotStep": 0.01, "quotingCurrency": "USD"}
        self.api = type("Api", (), {"account_id": "replay", "account_name": "replay"})()

    def _now(self):
        return self.clock["t"]

    def _update(self):
        """Close open positions on any stop or target the candles up to now have touched."""
        for p in list(self.a["pos"]):
            done = self.bars[(self.bars.index >= p["checked"]) & (self.bars.index + pd.Timedelta(minutes=5) <= self._now())]
            for t, r in done.iterrows():
                s = p["side"]
                hit_sl = (r.low <= p["sl"]) if s == 1 else (r.high >= p["sl"])
                hit_tp = p["tp"] is not None and ((r.high >= p["tp"]) if s == 1 else (r.low <= p["tp"]))
                if hit_sl or hit_tp:
                    px = p["sl"] if hit_sl else p["tp"]
                    if hit_sl:  # a gap through the stop fills at the open
                        px = min(px, r.open) if s == 1 else max(px, r.open)
                    self._close(p, px, t + pd.Timedelta(minutes=5), "stop" if hit_sl else "target")
                    break
                p["checked"] = t + pd.Timedelta(minutes=5)

    def _close(self, p, px, t, why):
        self.a["pos"].remove(p)
        pnl = p["side"] * (px - p["entry"]) * p["lots"] * 100
        self.a["balance"] += pnl
        self.a["trades"].append({**{k: p[k] for k in ("time", "side", "lots", "entry", "sl0", "tp")},
                                 "exit_time": t, "exit": round(px, 2), "why": why, "tag": p["tag"], "pnl": round(pnl, 2)})

    def history(self, days):
        t = self._now()
        return self.bars[(self.bars.index >= t - pd.Timedelta(days=days)) & (self.bars.index + pd.Timedelta(minutes=5) <= t)]

    def balance(self):
        self._update()
        return self.a["balance"]

    def has_position(self):
        self._update()
        return bool(self.a["pos"])

    def positions(self):
        self._update()
        return [{"id": p["id"], "avgPrice": p["entry"], "side": "buy" if p["side"] == 1 else "sell",
                 "strategyId": p["tag"]} for p in self.a["pos"]]

    def position(self):
        p = self.positions()
        return p[0] if p else None

    def quote(self, side):
        i = self.bars.index.searchsorted(self._now() - pd.Timedelta(seconds=59))
        return float(self.bars["open"].iloc[i])

    def open(self, side, lots, sl, tp, tag="sweepbot"):
        n = self.market(side, lots, sl, tp, tag)
        return next(p for p in self.positions() if p["id"] == n)

    def market(self, side, lots, sl, tp, tag="sweepbot"):
        i = self.bars.index.searchsorted(self._now() - pd.Timedelta(seconds=59))
        t = self.bars.index[i]
        self.a["n"] = self.a.get("n", 0) + 1
        self.a["pos"].append({"id": self.a["n"], "time": t, "side": side, "lots": lots, "entry": float(self.bars["open"].iloc[i]),
                              "sl": float(sl), "sl0": float(sl), "tp": tp, "tag": tag, "checked": t})
        return self.a["n"]

    def move_stop(self, pid, sl, tp):
        for p in self.a["pos"]:
            if p["id"] == pid:
                p["sl"] = sl
        return True

    def close_position(self, pid):
        self.close_all(pid)

    def close_all(self, pid=None):
        self._update()
        i = self.bars.index.searchsorted(self._now() - pd.Timedelta(seconds=59))
        for p in [p for p in self.a["pos"] if pid in (None, p["id"])]:
            self._close(p, float(self.bars["open"].iloc[min(i, len(self.bars) - 1)]), self._now(), "time")

    def today_net(self):
        return 0.0


def replay(bars: pd.DataFrame, days: list[str], cfg: dict, m: dict, balance: float, state: Path,
           day_fn=None) -> list[dict]:
    clock, acct = {"t": None}, {"balance": balance, "trades": [], "pos": []}
    lt.sleep_until = lambda t: clock.update(t=max(clock["t"], t))
    lt.time.sleep = lambda s: clock.update(t=clock["t"] + pd.Timedelta(seconds=s))
    lt.pd.Timestamp.now = classmethod(lambda cls, tz=None: clock["t"])
    lt.Broker = lambda env: ReplayBroker(bars, clock, acct)
    for d in days:
        clock["t"] = pd.Timestamp(d, tz=NY) + pd.Timedelta(hours=8)
        start = acct["balance"]
        (day_fn or lt.run_day_patterns)({}, cfg, m, True, state)
        lt.log.info(f"{d}: {acct['balance'] - start:+,.2f}, balance {acct['balance']:,.2f}")
    return acct["trades"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bars")
    ap.add_argument("days", nargs="+")
    ap.add_argument("--balance", type=float, required=True)
    ap.add_argument("--phase")
    ap.add_argument("--prop-start", type=float)
    ap.add_argument("--days-done", type=int, default=0, help="prop trading days already done in this phase")
    ap.add_argument("--strategy", choices=["patterns", "both"], default="patterns")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = yaml.safe_load(open(a.config))
    if a.phase:
        lt.apply_phase(cfg, a.phase)
        if a.prop_start:
            cfg["prop"]["start_balance"] = a.prop_start
    m = json.loads(Path("models/patterns_model.json").read_text())
    if a.bars == "broker":  # the account's own candles, read with the login in tradelocker.env (no orders)
        env = {k.strip(): v.strip() for k, v in (l.split("=", 1) for l in open("tradelocker.env")
                                                 if "=" in l and not l.lstrip().startswith("#"))}
        bars = lt.Broker(env).history(90)
    else:
        bars = pd.read_csv(a.bars, index_col=0)
        bars.index = pd.to_datetime(bars.index, utc=True).tz_convert(NY)
    state = Path(tempfile.mkdtemp()) / "replay_state.json"
    state.write_text(json.dumps({"prop_days": {f"replay:{a.phase or ''}": [f"2000-01-{k + 1:02d}" for k in range(a.days_done)]}}))
    trades = replay(bars, a.days, cfg, m, a.balance, state,
                    live_both.run_day if a.strategy == "both" else None)
    for t in trades:
        print(f"{t['time']:%a %d %b %H:%M} NY  {'BUY ' if t['side'] == 1 else 'SELL'} {t['lots']} lots at {t['entry']:.2f}, "
              f"stop {t['sl0']:.2f}, target {t['tp']}, out {t['exit_time']:%H:%M} at {t['exit']:.2f} ({t['why']}, {t['tag'].split('-')[0]}): {t['pnl']:+,.2f}")


if __name__ == "__main__":
    main()
