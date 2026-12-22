"""The entry confirmation, the trade memory and the diary."""
import json

import pandas as pd
import pytest
import yaml

from sweepbot import brain, data, patterns
from tests.test_both import DAYS, bars, clock, entries, needs_data, no_fail, play  # noqa: F401

NY = data.NY


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(open("config.yaml"))


@needs_data
def test_confirmation_only_removes_trades_inside_the_range(monkeypatch, clock, bars, tmp_path, cfg):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    pick = lambda a: [e for e in entries(a) if e[1] == "pattern"]
    free = pick(play(monkeypatch, clock, bars, tmp_path / "a", DAYS, no_fail))
    acct = play(monkeypatch, clock, bars, tmp_path / "b", DAYS, no_fail, confirm=True)
    ctx, first = brain.Context(bars, cfg), {}
    for x in sorted((x for x in acct["trades"] if x["tag"].startswith("pattern")), key=lambda x: x["time"]):
        first.setdefault(x["tag"], x)  # the entry, not its add-on
    assert free and first and len(first) < len({e for e in free})
    for x in first.values():
        assert brain.outside(ctx.levels(x["time"] - pd.Timedelta(minutes=5)), x["side"])


def test_outside():
    v = {"price": 105, "up": 104, "down": 96}
    assert brain.outside(v, 1) and not brain.outside(v, -1)
    assert brain.outside({**v, "price": 95}, -1) and not brain.outside({**v, "price": 100}, 1)
    assert not brain.outside(None, 1)  # range unknown: no trade


@needs_data
@pytest.mark.parametrize("stop_at", [None, "10:42"])
def test_every_trade_gets_one_diary_entry(monkeypatch, clock, bars, tmp_path, stop_at):
    acct = play(monkeypatch, clock, bars, tmp_path, DAYS[:2], no_fail, stop_at=stop_at)
    trades = [json.loads(x) for x in (tmp_path / "x_trades.jsonl").read_text().splitlines()]
    assert {t["tag"] for t in trades} == {t["tag"] for t in acct["trades"]} and len(trades) == len({t["tag"] for t in trades})
    assert all(t["reviewed"] for t in trades)
    assert (tmp_path / "x_diary.md").read_text().count("\n## ") == len(trades)
    for t in trades:  # the diary's result has the broker's sign
        pnl = sum(x["pnl"] for x in acct["trades"] if x["tag"] == t["tag"])
        risk = abs(t["entry"] - t["sl"]) * t["lots"] * 100
        assert t["R"] == pytest.approx(pnl / risk, abs=0.15)
    mem = brain.read_memory(tmp_path / "x_memory.csv")
    assert set(mem["time"].dt.strftime("%Y-%m-%d")) == set(DAYS[:2])
    assert len(mem) == sum(str(x.sweep_time.date()) in DAYS[:2] for x in patterns.find_setups(bars, yaml.safe_load(open("config.yaml")), 5))


@needs_data
def test_a_broken_memory_never_stops_the_bot(monkeypatch, clock, bars, tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    clean = entries(play(monkeypatch, clock, bars, tmp_path / "a", DAYS[:1], no_fail))

    def broken(*a, **k):
        raise ValueError("broken")

    for f in ("similar", "why", "remember"):
        monkeypatch.setattr(brain, f, broken)
    assert entries(play(monkeypatch, clock, bars, tmp_path / "b", DAYS[:1], no_fail)) == clean


@needs_data
def test_features_use_only_the_past(bars, cfg):
    x = next(x for x in patterns.find_setups(bars, cfg, 5) if str(x.sweep_time.date()) == DAYS[2])
    cut = bars[bars.index <= x.sweep_time]
    assert brain.Context(cut, cfg, today=x.sweep_time).features(x) == pytest.approx(brain.Context(bars, cfg).features(x), rel=1e-6)


@pytest.mark.parametrize("highs, lows, extra, reason, R", [
    ([101, 100], [98, 89], {}, "тръгна срещу нас почти веднага", -1),
    ([104, 100], [98, 89], {}, "тръгна малко в наша посока и се обърна", -1),
    ([109, 100], [98, 89], {}, "имаше печалба, но се обърна", -1),
    ([106, 100], [98, 99], {"at_entry": [1], "added_at": 105.0}, "тръгна добре, но се върна на входа", -0.5),
    ([110, 121], [98, 105], {"at_entry": [1], "added_at": 105.0}, "тръгна в наша посока", 3.5),
])
def test_reason_of_a_trade(highs, lows, extra, reason, R):
    t0 = pd.Timestamp("2026-12-22 10:20", tz=NY)
    b = pd.DataFrame({"open": 100.0, "high": highs, "low": lows, "close": 100.0}, index=pd.date_range(t0, periods=2, freq="5min"))
    t = {"side": 1, "entry": 100.0, "sl": 90.0, "tp": 120.0, "sent": t0.isoformat(),
         "closed": (t0 + pd.Timedelta(minutes=10)).isoformat(), "how": "closed at the broker", **extra}
    got = brain.why(t, b)
    assert got["reason"] == reason and got["R"] == R
