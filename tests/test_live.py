"""The live bot, fed only 75 days of 5-minute bars up to 9:35, must make the backtest's decision."""
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from sweepbot import data, live_tradelocker as lt, orb

DATA = Path("data/NAS100.parquet")


@pytest.mark.skipif(not DATA.exists(), reason="needs downloaded data")
def test_live_decision_matches_backtest():
    cfg = yaml.safe_load(open("config.yaml"))
    m = json.loads(Path("models/orb_model.json").read_text())
    df1 = data.load(DATA)
    df1 = df1[df1.index >= df1.index[-1] - pd.Timedelta(days=200)]
    ref = {s.confirm_time.normalize(): s for s in orb.find_setups(df1, cfg)}
    days = sorted(ref)[-25:]
    for day in days:
        now = day + pd.Timedelta(hours=9, minutes=35)
        hist = data.resample(df1[(df1.index >= now - pd.Timedelta(days=75)) & (df1.index < now)], 5)
        d = lt.decide(hist, day, cfg, m)
        r = ref[day]
        assert d["side"] == r.side and d["or_stop"] == r.stop
        assert abs(d["p_win"] - lt.p_win(r.features, m)) < 0.01
        assert d["trade"] == (lt.p_win(r.features, m) >= m["threshold"]) or abs(d["p_win"] - m["threshold"]) < 0.01


def test_lots():
    cfg = yaml.safe_load(open("config.yaml"))
    assert lt.lots_for(250, 25, cfg) == 0.1          # $2.50 risk / (25 pts * $1) = 0.1 lot
    assert lt.lots_for(250, 400, cfg) == 0.0         # stop too wide for the minimum lot
    spec = lt.contract_spec({"lotSize": 100, "tickSize": [{"leftRangeLimit": 0, "rightRangeLimit": 1e9, "tickSize": 0.01}],
                             "tickCost": [{"leftRangeLimit": 0, "rightRangeLimit": 1e9, "tickCost": 1}],
                             "minLot": 0.01, "lotStep": 0.01, "quotingCurrency": "USD"}, cfg)
    assert spec["value_per_point_per_lot"] == 100
    assert lt.lots_for(88731, 60, cfg, spec) == 0.14  # $887 risk / (60 pts * $100) = 0.147 -> 0.14
    assert lt.lots_for(250, 60, cfg, spec) == 0.0     # $2.50 can't buy 0.01 lot = $60 risk
    bad = lt.contract_spec({"lotSize": 100, "tickSize": 0.01, "tickCost": 0.01}, cfg)
    assert bad["value_per_point_per_lot"] is None     # the two disagree: no trading
    assert lt.contract_spec({}, cfg)["value_per_point_per_lot"] is None


@pytest.mark.skipif(not DATA.exists(), reason="needs downloaded data")
def test_run_day_places_one_bracket_order(monkeypatch, tmp_path):
    cfg = yaml.safe_load(open("config.yaml"))
    m = json.loads(Path("models/orb_model.json").read_text())
    df1 = data.load(DATA)
    ref = [s for s in orb.find_setups(df1[df1.index >= df1.index[-1] - pd.Timedelta(days=120)], cfg)
           if lt.p_win(s.features, m) >= m["threshold"]][-1]
    day = ref.confirm_time.normalize()
    now = day + pd.Timedelta(hours=9, minutes=35, seconds=6)
    orders = []

    class Fake:
        def __init__(self, env): self.iid, self.details = 1, {"lotSize": 1, "minLot": 0.01, "lotStep": 0.01}
        def history(self, days):
            return data.resample(df1[(df1.index >= now - pd.Timedelta(days=days)) & (df1.index < now)], 5)
        def balance(self): return 250.0
        def today_net(self): return 0.0
        def has_position(self): return bool(orders) and False
        def quote(self, side): return ref.entry
        def market(self, *a): orders.append(a); return 1
        def close_all(self): pass

    monkeypatch.setattr(lt, "Broker", Fake)
    monkeypatch.setattr(lt, "sleep_until", lambda t: None)
    monkeypatch.setattr(lt.pd.Timestamp, "now", classmethod(lambda cls, tz=None: now))
    lt.run_day({}, cfg, m, True, tmp_path / "state.json")
    assert len(orders) == 1
    side, lots, sl, tp = orders[0]
    assert side == ref.side and sl == ref.stop and abs(tp - ref.target) < 1e-6 and lots > 0
