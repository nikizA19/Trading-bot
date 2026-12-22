"""--strategy both: the pattern trades (patterns.py) and the intraday trend trades (noise.py) on one account.

One loop looks every few seconds at what is due: a closed 5-minute candle (pattern entries, 9:35-10:55 New York), a
half-hour check (noise, 10:00-15:30), the open pattern trade's add-on or break-even price. Everything is closed at
15:55 New York (22:55 Sofia).

After an error the loop logs in again and carries on with the same day. What has been done is written to
<name>_both.json before each order, so neither an error nor a restart repeats an entry; after a restart the bot picks
its open trades up again. A pattern trade also needs the entry confirmation (both.confirm): price outside the day's
normal range, on the trade's side. Every trade goes into the diary (brain.py). Every order carries a tag (orb-... or noise-...) to recognise it by.
"""
import json
import logging
from pathlib import Path

import pandas as pd

from . import brain, live_tradelocker as lt, noise
from .calendar_us import no_trading
from .data import NY
from .strategy import _mins

log = logging.getLogger("orb")
FRESH = pd.Timedelta(minutes=2)  # an entry later than this after its candle is skipped


class PaperBroker:
    """Dry run: real prices and balance, made-up positions. Nothing is sent."""

    def __init__(self, real):
        self.real, self.pos, self.n = real, [], 0

    def __getattr__(self, k):
        return getattr(self.real, k)

    def positions(self):
        for p in list(self.pos):
            s = 1 if p["side"] == "buy" else -1
            px = self.real.quote(-s)
            if s * (px - p["sl"]) <= 0 or (p["tp"] and s * (px - p["tp"]) >= 0):
                self.pos.remove(p)
        return list(self.pos)

    def open(self, side, lots, sl, tp, tag="sweepbot"):
        self.n += 1
        p = {"id": self.n, "side": "buy" if side == 1 else "sell", "avgPrice": self.real.quote(side), "qty": lots,
             "sl": sl, "tp": tp, "strategyId": tag}
        self.pos.append(p)
        return p

    def move_stop(self, pid, sl, tp):
        for p in self.pos:
            if p["id"] == pid:
                p["sl"] = sl
        return True

    def close_position(self, pid):
        self.pos = [p for p in self.pos if p["id"] != pid]

    def close_all(self):
        self.pos = []


class Day:
    """One trading day. `st` is the part that survives a restart."""

    def __init__(self, b, cfg: dict, m: dict, state_file: Path, hist: pd.DataFrame, balance: float):
        self.b, self.cfg, self.m, self.file, self.hist = b, cfg, m, state_file, hist
        self.spec = lt.contract_spec(b.details, cfg)
        self.brain = brain.Brain(state_file.with_name(state_file.stem.removesuffix("_both")), cfg)
        self.today = pd.Timestamp.now(tz=NY).normalize()
        self.open_at = self.at(cfg["session"]["trade_start"])
        self.hold = self.at(cfg["noise"]["hold"])
        self.last_bar = self.at(cfg["session"]["flat_time"]) - pd.Timedelta(minutes=10)
        self.checks = {self.open_at + pd.Timedelta(minutes=5 * j): new for j, new in noise.check_slots(cfg)}
        key = f"{self.today.date()}:{getattr(getattr(b, 'api', None), 'account_id', '')}"
        old = json.loads(state_file.read_text()) if state_file.exists() else {}
        self.st = old if old.get("key") == key else {"key": key, "day_start": balance, "done": [], "taken": 0,
                                                     "pattern": None, "noise": None}
        if self.st is old:
            log.info(f"carrying on with today: {self.st['taken']} pattern trades so far, "
                     f"open: pattern {bool(self.st['pattern'])}, noise {bool(self.st['noise'])}")
        self.save()

    def at(self, hhmm: str) -> pd.Timestamp:
        return self.today + pd.Timedelta(hours=_mins(hhmm) // 60, minutes=_mins(hhmm) % 60)

    def save(self):
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.st))
        tmp.replace(self.file)

    # --- open trades

    def held(self, t: dict, positions: list[dict]) -> list[dict]:
        """The broker's positions that belong to trade t (also one that showed up late)."""
        got = [p for p in positions if p["id"] in t["ids"] or str(p.get("strategyId")) == t["tag"]]
        if new := [p["id"] for p in got if p["id"] not in t["ids"]]:
            t["ids"] += new
            self.save()
        return got

    def refresh(self) -> dict:
        """Forget trades that the broker has closed (stop or target). Returns the positions by leg."""
        ps, out = self.b.positions(), {}
        for leg in ("pattern", "noise"):
            t = self.st[leg]
            out[leg] = self.held(t, ps) if t else []
            unsure = t and not t["ids"] and pd.Timestamp.now(tz=NY) < pd.Timestamp(t["sent"]) + FRESH
            if t and not out[leg] and not unsure:
                log.info(f"{leg} trade closed" if t["ids"] else f"{leg} order never turned into a position")
                self.brain.closed(leg, t, "closed at the broker")
                self.st[leg] = None
                self.save()
        return out

    def may_open(self) -> bool:
        lost = self.st["day_start"] - self.b.balance()
        if lost >= self.cfg["both"]["max_day_loss"] * self.st["day_start"]:
            log.info(f"down {lost:,.2f} today, no new trades")
            return False
        return True

    def send(self, leg: str, side: int, lots: float, sl: float, tp: float | None, extra: dict) -> None:
        """One entry order. The trade is written down first, so it is never sent twice."""
        now = pd.Timestamp.now(tz=NY)
        t = {"tag": f"{leg}-{now:%m%d-%H%M%S}", "side": int(side), "lots": lots, "sl": sl, "tp": tp, "ids": [],
             "sent": now.isoformat(), **extra}
        self.st[leg] = t
        self.save()
        try:
            p = self.b.open(side, lots, sl, tp, t["tag"])
        except lt.OrderNotPlaced as e:
            log.warning(f"{leg} order not placed ({e})")
            self.st[leg] = None
        except lt.OrderUnclear as e:
            log.warning(f"{leg}: {e}. It won't be sent again; if the position shows up the bot takes it over")
        else:
            t["ids"].append(p["id"])
            t["entry"] = float(p["avgPrice"])
            log.info(f"{leg}: {'BUY' if side == 1 else 'SELL'} {lots} lots at {t['entry']:.2f}, stop {sl:.2f}, "
                     f"target {tp or 'none'}")
            if leg == "pattern":
                self.st["taken"] += 1
        self.save()

    def close(self, leg: str):
        for p in self.held(self.st[leg], self.b.positions()):
            self.b.close_position(p["id"])
        for _ in range(5):
            lt.time.sleep(1)
            if not self.held(self.st[leg], self.b.positions()):
                self.brain.closed(leg, self.st[leg], "closed by the bot")
                self.st[leg] = None
                self.save()
                return
        raise RuntimeError(f"{leg} position still open after closing it")

    # --- pattern leg

    def pattern_candle(self, bar: pd.Timestamp):
        sigs = lt.decide_patterns(self.hist, bar, self.cfg, self.m)
        for d in sigs:
            log.info(f"{bar:%H:%M} candle: {d}")
        go = [d for d in sigs if d["trade"]]
        if go and self.cfg["both"].get("confirm"):
            v = brain.Context(self.hist, self.cfg, today=self.today).levels(bar)
            go = [d for d in go if brain.outside(v, d["side"])]
            if not go:
                return log.info("no entry confirmation: " + (f"price {v['price']:.1f} is not past the line on the trade's side "
                                f"({v['down']:.1f} / {v['up']:.1f})" if v else "not enough history for the day's normal range"))
        if not go:
            return
        self.refresh()
        if self.st["pattern"] or self.st["taken"] >= self.cfg["risk"]["max_trades_per_day"]:
            return log.info("pattern trade already open, or the daily maximum reached")
        if not self.may_open():
            return
        d, p, s = go[0], self.cfg["patterns"], go[0]["side"]
        bal, px, vpp = self.b.balance(), self.b.quote(s), self.spec["value_per_point_per_lot"]
        risk = s * (px - d["stop"])
        lots = lt.lots_for(bal, risk, self.cfg, self.spec, bal * self.cfg["both"]["pattern_risk"]) if risk > 0 else 0
        room = self.cfg["risk"]["max_leverage"] - self.cfg["noise"]["max_mult"] * self.cfg["both"]["noise_size"]
        worth = lots * vpp * px / bal
        if lots <= 0 or worth > room:
            return log.info(f"skip: risk {risk:.2f} points, {lots} lots, {worth:.1f}x the balance")
        self.send("pattern", s, lots, round(d["stop"], 2), round(px + s * p["target_r"] * risk, 2), {
            "add": round(px + s * p["pyramid_r"] * risk, 2) if p.get("pyramid_r") and 2 * worth <= room else None,
            "trigger": round(px + s * p["breakeven_r"] * risk, 2) if p.get("breakeven_r") else None,
            "to_entry": False, "at_entry": []})
        if self.st["pattern"]:  # after the order, so the look-up never delays it
            self.st["pattern"]["known"] = self.brain.before(self.hist, bar, s)
            self.save()

    def pattern_watch(self):
        """Add-on at +pyramid_r, or stop to the entry at +breakeven_r."""
        t = self.st["pattern"]
        if not t or not t["ids"]:
            return
        t.setdefault("entry", next((float(p["avgPrice"]) for p in self.b.positions() if p["id"] in t["ids"]), None))
        s = t["side"]
        if not t["to_entry"]:
            level = t["add"] or t["trigger"]
            if level is None or s * (self.b.quote(s if t["add"] else -s) - level) < 0:
                return
            if not self.refresh()["pattern"]:
                return
            adding, t["add"], t["to_entry"] = t["add"], None, True
            self.save()  # written down before the order: the add-on is sent once
            if adding:
                try:
                    p = self.b.open(s, t["lots"], round(t["entry"], 2), t["tp"], t["tag"])
                    t["ids"].append(p["id"])
                    t["added_at"] = float(p["avgPrice"])
                    self.save()
                    log.info(f"pattern: price reached {adding}, added {t['lots']} lots at {float(p['avgPrice']):.2f}")
                except (lt.OrderNotPlaced, lt.OrderUnclear) as e:
                    log.warning(f"add-on not confirmed ({e}), it won't be sent again")
        for p in self.refresh()["pattern"]:
            if p["id"] in t["at_entry"]:
                continue
            try:
                ok = self.b.move_stop(p["id"], round(t["entry"], 2), t["tp"])
            except Exception as e:
                ok = False
                log.warning(f"could not move the stop ({type(e).__name__}: {str(e)[:200]})")
            if ok:
                t["at_entry"].append(p["id"])
                self.save()
                log.info(f"pattern: stop at the entry {t['entry']:.2f}")
            elif s * (self.b.quote(-s) - t["entry"]) <= 0:
                log.info("price is already back at the entry: closing instead")
                return self.close("pattern")

    # --- noise leg

    def noise_check(self, bar: pd.Timestamp, may_enter: bool):
        s = noise.sessions(self.hist, self.cfg, today=self.today)
        if not len(s["days"]) or s["days"][-1] != self.today:
            raise RuntimeError("no candles for today yet")
        j = int((bar - self.open_at) / pd.Timedelta(minutes=5))
        v = noise.levels(s, len(s["days"]) - 1, j, self.cfg)
        if v is None:
            return log.warning(f"noise: only {len(s['days'])} full days of history, not enough")
        self.refresh()
        t = self.st["noise"]
        want = noise.next_side(t["side"] if t else 0, v)
        log.info(f"noise {bar + pd.Timedelta(minutes=5):%H:%M}: price {v['price']:.1f}, lines {v['down']:.1f} / {v['up']:.1f}, "
                 f"average {v['avg']:.1f}, size {v['mult']:.2f}x -> {({1: 'long', -1: 'short', 0: 'none'})[want]}")
        if t and want != t["side"]:
            self.close("noise")
            log.info("noise: closed, price is back inside the lines")
            t = None
        want = noise.entry_side(v, self.cfg)
        if t or not want or not may_enter or f"n{bar:%H%M}" in self.st["done"] or not self.may_open():
            return
        self.st["done"].append(f"n{bar:%H%M}")  # at most one entry per check, whatever happens next
        bal, px = self.b.balance(), self.b.quote(want)
        step, vpp = self.spec["lot_step"], self.spec["value_per_point_per_lot"]
        lots = round(round(v["mult"] * self.cfg["both"]["noise_size"] * bal / (px * vpp) / step) * step, 8)
        if lots < self.spec["min_lot"] - 1e-9:
            return log.info(f"noise: {lots} lots is under the broker's minimum, skip")
        tp = noise.target(px, want, v, self.cfg)
        self.send("noise", want, lots, round(px * (1 - want * self.cfg["noise"]["stop_vol"] * v["vol"]), 2),
                  round(tp, 2) if tp else None, {})

    # --- the loop

    def due(self, now: pd.Timestamp) -> list[pd.Timestamp]:
        """Closed candles not dealt with yet: every 5 minutes until 10:55, then the half-hour checks."""
        out, bar = [], self.open_at
        while bar + pd.Timedelta(minutes=5, seconds=3) <= now:
            if (bar <= self.last_bar or bar in self.checks) and f"{bar:%H%M}" not in self.st["done"]:
                out.append(bar)
            bar += pd.Timedelta(minutes=5)
        return out

    def tick(self):
        now = pd.Timestamp.now(tz=NY)
        bars = self.due(now)
        for bar in bars[:-1]:  # an old candle: only the newest one still counts
            self.st["done"].append(f"{bar:%H%M}")
            log.info(f"{bar:%H:%M} candle was missed")
        if bars:
            bar = bars[-1]
            close = bar + pd.Timedelta(minutes=5)
            self.hist = lt._bar_history(self.b, self.hist, bar, 5)
            have = (self.hist.index == bar).any()
            fresh = have and pd.Timestamp.now(tz=NY) <= close + FRESH
            if not have:
                log.warning(f"{bar:%H:%M} candle missing from the broker's history")
            missed_check = any(x in self.checks for x in bars[:-1])
            if have and (bar in self.checks or missed_check):
                self.noise_check(bar, fresh and self.checks.get(bar, False))  # an exit counts even when late
            if have and bar <= self.last_bar and fresh:
                self.st["done"].append(f"{bar:%H%M}")
                self.save()  # written down first: a candle gives one entry at most
                self.pattern_candle(bar)
            elif bar <= self.last_bar and have:
                log.info(f"{bar:%H:%M} candle came too late for an entry")
            if have or pd.Timestamp.now(tz=NY) > close + FRESH:
                if f"{bar:%H%M}" not in self.st["done"]:
                    self.st["done"].append(f"{bar:%H%M}")
            self.save()
        self.pattern_watch()

    def wait(self) -> float:
        """Seconds until the next look: 10 while a pattern trade has a price to watch, else up to a minute."""
        now = pd.Timestamp.now(tz=NY)
        t = self.st["pattern"]
        w = 10.0 if t and (not t["to_entry"] or len(t["at_entry"]) < len(t["ids"])) else 60.0
        late = pd.Timedelta(seconds=3)
        nxt = (now - late).floor("5min") + pd.Timedelta(minutes=5) + late
        return max(1.0, min(w, (nxt - now).total_seconds(), (self.hold - now).total_seconds()))

    def run(self):
        while pd.Timestamp.now(tz=NY) < self.hold:
            try:
                self.tick()
                pause = self.wait()
            except Exception:
                log.exception("error, carrying on")
                pause = 10
            lt.time.sleep(pause)


def run_day(env: dict, cfg: dict, m: dict, live: bool, state_file: Path):
    now = pd.Timestamp.now(tz=NY)
    today = now.normalize()
    if why := no_trading(now.date()):
        return log.info(f"no trades today: {why}")
    start = today + pd.Timedelta(minutes=_mins(cfg["session"]["trade_start"]) + 4)
    hold = today + pd.Timedelta(minutes=_mins(cfg["noise"]["hold"]))
    lt.sleep_until(start)
    file = state_file.with_name(state_file.stem.removesuffix("_state") + ("_both.json" if live else "_both_dry.json"))

    def begin():
        b = lt.Broker(env)
        return Day(b if live else PaperBroker(b), cfg, m, file, b.history(75), b.balance())

    day = lt.connect(begin, hold)
    if day is None:
        return lt.flatten(env, live)
    if day.spec["value_per_point_per_lot"] is None:
        log.error(f"no trades today: contract size unknown ({day.spec['why']})")
        return lt.flatten(env, live)
    day.brain.review(day.hist, day.spec["value_per_point_per_lot"])  # trades closed before a restart
    day.run()
    for leg in ("pattern", "noise"):
        if day.st[leg]:
            day.brain.closed(leg, day.st[leg], "closed by the bot")
            day.st[leg] = None
            day.save()
    lt.flatten(env, live)
    end = day.b.balance() if live else day.st["day_start"]
    log.info(f"day done: {end - day.st['day_start']:+,.2f}, balance {end:,.2f}")
    try:
        bars = pd.concat([day.hist, day.b.history(1)])
        bars = bars[~bars.index.duplicated(keep="last")].sort_index()
        day.brain.review(bars, day.spec["value_per_point_per_lot"])
        day.brain.learn(bars, today)
        lt.save_bars(bars, file.with_name(state_file.stem.removesuffix("_state") + "_bars.csv"))
    except Exception:
        log.exception("could not save today's candles")
