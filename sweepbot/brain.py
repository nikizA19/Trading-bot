"""The bot's trade memory for --strategy both: what it knew before each trade, how the trade ended and why.

similar()  before an entry: how the most similar past setups ended. The past is models/memory.csv.gz (every setup
           since 2021, taken or not) plus the bot's own days, which learn() adds each evening. It is written to the
           log and the diary but does NOT block trades: as a filter it helped in 2012-2023 and not in 2024-2026
           (RESULTS.md, 2026-12-22). What does block trades is outside() in live_both.
Brain      the diary, <name>_diary.md (in Bulgarian, for Nikolay): one entry per closed trade with the reason.

    python -m sweepbot.brain        # rebuild models/memory.csv.gz from data/NAS100.parquet
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest, noise, patterns
from .data import NY, resample
from .strategy import Setup, _mins

log = logging.getLogger("orb")
FEATURES = ["side", "minutes_from_open", "risk_atr", "risk_datr", "day_move_atr", "gap_datr", "range_atr",
            "zone", "straight", "hour_trend", "range_used"]
SEED = Path(__file__).parent.parent / "models" / "memory.csv.gz"
SIMILAR, YEARS = 100, 5
SOFIA = "Europe/Sofia"


class Context:
    """Extra facts about a setup, from 5-minute candles that had closed by then."""

    def __init__(self, hist: pd.DataFrame, cfg: dict, today: pd.Timestamp | None = None):
        self.cfg, self.s = cfg, noise.sessions(hist, cfg, today=today)
        self.row = {d: i for i, d in enumerate(self.s["days"])}
        self.hour = hist["close"].resample("60min", label="right", closed="left").last().dropna()
        self.ema = self.hour.ewm(span=20).mean()

    def levels(self, bar: pd.Timestamp) -> dict | None:
        i = self.row.get(bar.normalize())
        j = (bar.hour * 60 + bar.minute - _mins(self.cfg["session"]["trade_start"])) // noise.BAR
        return None if i is None else noise.levels(self.s, i, j, self.cfg)

    def features(self, x: Setup) -> dict | None:
        """x.features plus: zone (+1 = on the line on the trade's side, 0 = the middle, -1 = the far line), straight
        (how directly the day moved the trade's way), hour_trend, range_used."""
        v = self.levels(x.sweep_time)
        k = self.hour.index.searchsorted(x.confirm_time, side="right") - 1
        if v is None or k < 0:
            return None
        i = self.row[x.sweep_time.normalize()]
        j = int(x.features["minutes_from_open"]) // noise.BAR
        half, mid = (v["up"] - v["down"]) / 2, (v["up"] + v["down"]) / 2
        o, c = self.s["open"][i, 0], self.s["close"][i, :j + 1]
        path = abs(c[0] - o) + np.abs(np.diff(c)).sum()
        return {**{f: x.features[f] for f in FEATURES if f in x.features},
                "zone": x.side * (v["price"] - mid) / half,
                "straight": x.side * (c[-1] - o) / max(path, 1e-9),
                "hour_trend": x.side * (x.entry - self.ema.iloc[k]) / abs(x.entry - x.stop),
                "range_used": (self.s["high"][i, :j + 1].max() - self.s["low"][i, :j + 1].min()) / half}


def outside(v: dict | None, side: int) -> bool:
    """The entry confirmation: price has left the day's normal range (the noise lines) on the trade's side."""
    return v is not None and (v["price"] > v["up"] if side == 1 else v["price"] < v["down"])


def outcomes(setups: list[Setup], bars: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Every setup traded on its own to its stop, target or patterns.hold. One row each, with R."""
    for x in setups:
        x.flat = x.confirm_time.normalize() + pd.Timedelta(minutes=_mins(cfg["patterns"]["hold"]))
    return backtest.simulate(setups, bars, cfg)


def remember(setups: list[Setup], bars: pd.DataFrame, ctx: Context, cfg: dict) -> pd.DataFrame:
    """The memory's rows for these setups: time, features, result R."""
    if not setups:
        return pd.DataFrame()
    r = outcomes(setups, bars, cfg)
    rows = [{"time": x.confirm_time, **f, "R": round(R, 3)} for x, R in zip(setups, r.get("R", pd.Series(np.nan, r.index)))
            if R == R and (f := ctx.features(x))]
    return pd.DataFrame(rows)


def similar(f: dict, mem: pd.DataFrame, now: pd.Timestamp) -> dict | None:
    """How the SIMILAR nearest setups of the last YEARS years, before today, ended."""
    m = mem[(mem["time"] < now.normalize()) & (mem["time"] >= now - pd.DateOffset(years=YEARS))]
    if len(m) < 4 * SIMILAR:
        return None
    X = m[FEATURES].astype(float)
    lo, hi = X.quantile(.005), X.quantile(.995)
    X, x = X.clip(lo, hi, axis=1), pd.Series(f)[FEATURES].astype(float).clip(lo, hi)
    d = (((X - x) / X.std().replace(0, 1)) ** 2).sum(axis=1)
    R = m.loc[d.nsmallest(SIMILAR).index, "R"]
    return {"n": len(R), "wins": int((R > 0).sum()), "avg": round(float(R.mean()), 3)}


def read_memory(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    m = pd.read_csv(path)
    m["time"] = pd.to_datetime(m["time"], utc=True).dt.tz_convert(NY)
    return m


def why(t: dict, bars: pd.DataFrame) -> dict:
    """What happened to a closed trade, from the 5-minute candles between its entry and its end."""
    s, e = t["side"], t["entry"]
    a, z = pd.Timestamp(t["sent"]).tz_convert(NY), pd.Timestamp(t["closed"]).tz_convert(NY)
    b = bars[(bars.index >= a.floor("5min")) & (bars.index < z)]
    risk = abs(e - t["sl"])
    if b.empty or risk == 0:
        return {"R": None, "reason": "няма свещи за проверка"}
    best = max(0.0, ((b["high"] - e) if s == 1 else (e - b["low"])).max() / risk)
    to = lambda level, up: ((b["high"] >= level) if (s == 1) == up else (b["low"] <= level)).any()
    tp, moved = t.get("tp"), bool(t.get("at_entry"))
    if t.get("how") == "closed by the bot":
        px, end = float(b["close"].iloc[-1]), "затворена от бота (линия или край на деня)"
    elif tp and to(tp, True):
        px, end = tp, "цел"
    elif moved:
        px, end = e, "върна се на входа"
    else:
        px, end = t["sl"], "стоп"
    R = s * (px - e) / risk + (s * (px - t["added_at"]) / risk if t.get("added_at") else 0)
    if R > 0.02:
        reason = "тръгна в наша посока"
    elif moved or t.get("added_at"):
        reason = "тръгна добре, но се върна на входа"
    elif best < 0.25:
        reason = "тръгна срещу нас почти веднага"
    elif best < 0.5:
        reason = "тръгна малко в наша посока и се обърна"
    else:
        reason = "имаше печалба, но се обърна"
    return {"R": round(float(R), 2), "best": round(float(best), 2), "end": end, "reason": reason}


class Brain:
    """Nothing here may stop the bot: every public method catches its own errors."""

    def __init__(self, base: Path, cfg: dict):
        """base: path without the ending, e.g. orb -> orb_memory.csv, orb_trades.jsonl, orb_diary.md."""
        self.cfg = cfg
        self.own, self.trades, self.diary = (base.with_name(base.name + x) for x in ("_memory.csv", "_trades.jsonl", "_diary.md"))

    def before(self, hist: pd.DataFrame, bar: pd.Timestamp, side: int) -> dict:
        """What is known when a trade opens, for the log and the diary."""
        try:
            x = next(x for x in patterns.find_setups(hist, self.cfg, 5, only_day=bar) if x.sweep_time == bar and x.side == side)
            f = Context(hist, self.cfg, today=bar).features(x)
            if f is None:
                return {}
            known = {"zone": round(f["zone"], 2), "straight": round(f["straight"], 2)}
            own = read_memory(self.own)
            mem = read_memory(SEED)
            sim = similar(f, pd.concat([mem, own], ignore_index=True) if len(own) else mem, bar)
            if sim:
                log.info(f"memory: {sim['wins']} of the {sim['n']} most similar past setups won, {sim['avg']:+.2f}R on average")
            return {**known, "similar": sim}
        except Exception:
            log.exception("memory: could not look up similar setups")
            return {}

    def closed(self, leg: str, t: dict, how: str):
        """Written down the moment a trade is gone; the diary entry follows in review(), once the candles are in."""
        try:
            if t.get("entry") is None:
                return
            row = {**t, "leg": leg, "how": how, "closed": pd.Timestamp.now(tz=NY).isoformat(), "reviewed": False}
            with self.trades.open("a") as f:
                f.write(json.dumps(row) + "\n")
        except Exception:
            log.exception("memory: could not write the closed trade down")

    def review(self, bars: pd.DataFrame, value_per_point: float):
        """Diary entries for the closed trades that don't have one yet."""
        try:
            if not self.trades.exists():
                return
            rows = [json.loads(x) for x in self.trades.read_text().splitlines()]
            for t in rows:
                if t["reviewed"]:
                    continue
                t.update(why(t, bars), reviewed=True)
                same = [x for x in rows if x["reviewed"] and (x.get("R") or 0) < 0]
                with self.diary.open("a") as f:
                    f.write(self._entry(t, value_per_point, sum(x["reason"] == t["reason"] for x in same), len(same)))
            tmp = self.trades.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(x) + "\n" for x in rows))
            tmp.replace(self.trades)
        except Exception:
            log.exception("memory: could not write the diary")

    def _entry(self, t: dict, vpp: float, same: int, losses: int) -> str:
        a, z = (pd.Timestamp(t[k]).tz_convert(SOFIA) for k in ("sent", "closed"))
        out = [f"\n## {a:%d.%m.%Y %H:%M} {'Покупка' if t['side'] == 1 else 'Продажба'} {t['lots']} лота на {t['entry']:.2f} "
               f"({'модел' if t['leg'] == 'pattern' else 'тренд'})"]
        if t["R"] is None:
            return "\n".join(out + [f"- Край около {z:%H:%M}: {t['reason']}"]) + "\n"
        usd = t["R"] * abs(t["entry"] - t["sl"]) * t["lots"] * vpp
        out += [f"- Резултат: {t['R']:+.2f}R, около {usd:+,.0f}$ ({t['end']}, около {z:%H:%M})",
                f"- Защо: {t['reason']}. Най-голяма отворена печалба: {t['best']:.2f}R"]
        k = t.get("known") or {}
        if k.get("zone") is not None:
            out.append(f"- Преди входа: цената беше {'извън' if k['zone'] > 1 else 'вътре в'} нормалния диапазон ({k['zone']:+.2f}, "
                       f"линията е 1), посока на деня {k['straight']:+.2f}")
        if sim := k.get("similar"):
            out.append(f"- Подобни минали случаи: {sim['wins']} от {sim['n']} печеливши, средно {sim['avg']:+.2f}R")
        if t["R"] < 0:
            out.append(f"- Същата причина: {same} от {losses} записани загуби")
        return "\n".join(out) + "\n"

    def learn(self, bars: pd.DataFrame, day: pd.Timestamp):
        """Adds all of the day's setups, taken or not, with how they would have ended."""
        try:
            old = read_memory(self.own)
            if len(old) and (old["time"].dt.normalize() == day.normalize()).any():
                return
            new = remember(patterns.find_setups(bars, self.cfg, 5, only_day=day), bars,
                           Context(bars, self.cfg, today=day), self.cfg)
            if len(new):
                pd.concat([old, new], ignore_index=True).to_csv(self.own, index=False)
                log.info(f"memory: learned {len(new)} setups from today")
        except Exception:
            log.exception("memory: could not learn from today")


def build():
    import yaml
    from .data import load
    cfg = yaml.safe_load(open("config.yaml"))
    df = load("data/NAS100.parquet")
    df = df[df.index >= "2020-09-01"]
    b5 = resample(df, 5)
    m = remember([x for x in patterns.find_setups(df, cfg, 5) if x.confirm_time.year >= 2021], df, Context(b5, cfg), cfg)
    m.round(4).to_csv(SEED, index=False)
    print(f"{len(m)} setups, {m['time'].iloc[0]} to {m['time'].iloc[-1]}, {(m['R'] > 0).mean():.0%} won, {m['R'].mean():+.3f}R")


if __name__ == "__main__":
    build()
