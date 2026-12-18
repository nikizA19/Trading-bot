"""The live bot, fed only 75 days of 5-minute bars up to 9:35, must make the backtest's decision."""
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from sweepbot import data, live_tradelocker as lt, orb, patterns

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
    cfg["risk"]["risk_per_trade"] = 0.01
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
    assert side == ref.side and sl == ref.stop and abs(tp - ref.target) < 0.01 and lots > 0


def _clock(monkeypatch, start):
    now = {"t": start}
    monkeypatch.setattr(lt, "sleep_until", lambda t: now.update(t=max(now["t"], t)))
    monkeypatch.setattr(lt.time, "sleep", lambda s: now.update(t=now["t"] + pd.Timedelta(seconds=s)))
    monkeypatch.setattr(lt.pd.Timestamp, "now", classmethod(lambda cls, tz=None: now["t"]))
    return now


@pytest.mark.skipif(not DATA.exists(), reason="needs downloaded data")
def test_live_patterns_match_backtest():
    """Candle by candle, with only 75 days of 5m bars up to that candle, the live bot finds the
    backtest's signals and gives them the same score."""
    cfg = yaml.safe_load(open("config.yaml"))
    m = json.loads(Path("models/patterns_model.json").read_text())
    df1 = data.load(DATA)
    df1 = df1[df1.index >= df1.index[-1] - pd.Timedelta(days=200)]
    ref = {}
    for s in patterns.find_setups(df1, cfg, 5):
        ref.setdefault(s.sweep_time, []).append(s)
    days = sorted({t.normalize() for t in ref})[-4:]
    checked = 0
    for day in days:
        for k in range(17):  # 9:30 ... 10:50
            bar = day + pd.Timedelta(hours=9, minutes=30 + 5 * k)
            close = bar + pd.Timedelta(minutes=5)
            hist = data.resample(df1[(df1.index >= close - pd.Timedelta(days=75)) & (df1.index < close)], 5)
            got = lt.decide_patterns(hist, bar, cfg, m)
            want = ref.get(bar, [])
            assert [(d["pattern"], d["side"], d["stop"]) for d in got] == \
                [(s.swept[0], s.side, s.stop) for s in want]
            for d, s in zip(got, want):
                assert abs(d["p_win"] - lt.p_win(s.features, m)) < 0.01
                checked += 1
    assert checked > 0


@pytest.mark.skipif(not DATA.exists(), reason="needs downloaded data")
# 9000: the +10% target (9,900) is already reached, so one normal trade only counts the day, none after 4 days
@pytest.mark.parametrize("prop_start,days_done", [(None, 0), (10000, 0), (9000, 0), (9000, 4)])
def test_run_day_patterns_trades_each_passing_candle(monkeypatch, tmp_path, prop_start, days_done):
    cfg = yaml.safe_load(open("config.yaml"))
    if prop_start:
        lt.apply_phase(cfg, "1")
        cfg["prop"]["start_balance"] = prop_start
    m = json.loads(Path("models/patterns_model.json").read_text())
    df1 = data.load(DATA)
    df1 = df1[df1.index >= df1.index[-1] - pd.Timedelta(days=150)]
    df5 = data.resample(df1, 5)
    use = cfg["ml"]["use_filter"]  # off in the challenge phases: every signal
    passing = [s for s in patterns.find_setups(df1, cfg, 5) if not use or lt.p_win(s.features, m) >= m["threshold"]]
    day = passing[-1].sweep_time.normalize()
    first = {}
    for s in passing:
        if s.sweep_time.normalize() == day:
            first.setdefault(s.sweep_time, s)
    want = list(first.values())[:cfg["risk"]["max_trades_per_day"]]
    now = _clock(monkeypatch, day + pd.Timedelta(hours=8))
    orders = []

    class Fake:
        def __init__(self, env): self.iid, self.details = 1, {"lotSize": 1, "minLot": 0.01, "lotStep": 0.01}
        def history(self, days):
            t = now["t"]
            return df5[(df5.index >= t - pd.Timedelta(days=days)) & (df5.index + pd.Timedelta(minutes=5) <= t)]
        def balance(self): return 10000.0
        def has_position(self): return False
        def position(self): return None
        def quote(self, side):  # the next candle's open
            return df5["open"].iloc[df5.index.searchsorted(now["t"] - pd.Timedelta(seconds=3))]
        def market(self, *a): orders.append((now["t"], *a)); return len(orders)
        def close_all(self): pass

    monkeypatch.setattr(lt, "Broker", Fake)
    state = tmp_path / "state.json"
    if days_done:
        state.write_text(json.dumps({"prop_days": {":1": [f"2026-11-0{k}" for k in range(1, days_done + 1)]}}))
    lt.run_day_patterns({}, cfg, m, True, state)
    if days_done:
        assert not orders
        return
    assert orders
    if prop_start == 9000:
        want = want[:1]
    k = cfg["patterns"]["target_r"]
    got = [(t - pd.Timedelta(minutes=5, seconds=3), side, sl, tp) for t, side, lots, sl, tp in orders]
    exp = []
    spec = lt.contract_spec(Fake(None).details, cfg)
    for s in want:
        px = df5["open"].iloc[df5.index.searchsorted(s.confirm_time)]
        risk = s.side * (px - s.stop)
        if prop_start == 10000:  # pass mode: the target is where the trade makes the rest of the +10% (plus 1%)
            lots = lt.lots_for(10000, risk, cfg, spec, lt.prop_risk_cash(10000, 10000, cfg)[0])
            tp = round(px + s.side * max(0.5 * risk, 1000 * 1.01 / (lots * spec["value_per_point_per_lot"])), 2)
        else:
            tp = round(px + s.side * k * risk, 2) if k else None
        exp.append((s.sweep_time, s.side, s.stop, tp))
    assert got == exp
    if prop_start:
        assert lt.trading_days(state, ":1") == [str(day.date())]


def test_breakeven_moves_stop_once(monkeypatch):
    t0 = pd.Timestamp("2026-12-01 09:40", tz=data.NY)
    now = _clock(monkeypatch, t0)
    bids = iter([20010.0, 20030.0, 20055.0, 20060.0] + [20060.0] * 100)
    moves = []

    class Fake:
        def quote(self, side): return next(bids)
        def position(self): return {"id": 7, "avgPrice": 20000.5}
        def has_position(self): return True
        def move_stop(self, pid, sl, tp): moves.append((pid, sl, tp)); return True

    trade = {"side": 1, "entry": 20000.0, "tp": 20200.0, "trigger": 20050.0}
    left = lt.manage_until(t0 + pd.Timedelta(minutes=5), Fake(), trade, True)
    assert moves == [(7, 20000.5, 20200.0)] and left is None


def test_pyramid_adds_once_and_moves_both_stops(monkeypatch):
    t0 = pd.Timestamp("2026-12-01 09:40", tz=data.NY)
    _clock(monkeypatch, t0)
    asks = iter([20010.0, 20049.0, 20051.0] + [20060.0] * 100)
    orders, moves, pos = [], [], [{"id": 7, "avgPrice": 20000.5}]

    class Fake:
        def quote(self, side): return next(asks)
        def position(self): return pos[0]
        def positions(self): return list(pos)
        def has_position(self): return True
        def market(self, side, lots, sl, tp):
            orders.append((side, lots, sl, tp)); pos.append({"id": 8, "avgPrice": 20051.0}); return 8
        def move_stop(self, pid, sl, tp): moves.append((pid, sl, tp)); return True

    trade = {"side": 1, "entry": 20000.0, "tp": 20200.0, "trigger": 20150.0, "add": 20050.0, "lots": 0.5}
    left = lt.manage_until(t0 + pd.Timedelta(minutes=5), Fake(), trade, True)
    assert orders == [(1, 0.5, 20000.5, 20200.0)]
    assert moves == [(7, 20000.5, 20200.0), (8, 20000.5, 20200.0)] and left is None


def test_place_sets_the_add_on_price():
    cfg = yaml.safe_load(open("config.yaml"))

    class Fake:
        def quote(self, side): return 20000.0

    spec = {"value_per_point_per_lot": 1.0, "min_lot": 0.01, "lot_step": 0.01, "max_lot": 100}
    t = lt.place(Fake(), 1, 19900.0, 2, 100000, cfg, spec, False, 1.5, pyramid_r=0.5)
    assert t["add"] == 20050.0 and t["trigger"] == 20150.0 and t["tp"] == 20200.0
    assert lt.place(Fake(), 1, 19900.0, 2, 100000, cfg, spec, False, 1.5)["add"] is None


def test_prop_risk_cash():
    cfg = yaml.safe_load(open("config.yaml"))
    cfg["risk"]["risk_per_trade"] = 0.02
    assert lt.prop_risk_cash(100000, 100000, cfg) == (2000, None)      # no --phase: plain 2%
    lt.apply_phase(cfg, "1")
    assert cfg["risk"]["risk_per_trade"] == 0.04 and cfg["prop"]["target"] == 0.10 and cfg["prop"]["pass_mode"]
    assert lt.prop_risk_cash(100000, 100000, cfg) == (4000, None)              # 4% fits under 80% of the 5% day
    assert not cfg["ml"]["use_filter"]                                   # challenge: every signal
    cash, why = lt.prop_risk_cash(110000, 109000, cfg, days=4)
    assert cash == 0 and "phase passed" in why                           # +10% of 100,000 on 4 trading days
    assert lt.prop_risk_cash(110000, 109000, cfg, days=2) == (825, None)  # sooner: one normal 0.75% trade a day
    assert lt.prop_risk_cash(110000, 109000, cfg, 2, traded_today=True)[0] == 0
    assert lt.prop_risk_cash(92000, 92000, cfg)[0] == 1500               # pass mode: all but 500 of the 2,000 left
    assert lt.prop_risk_cash(91400, 91400, cfg)[0] == 0                  # 900 is under 1% of the balance: no trade
    assert lt.prop_risk_cash(96500, 100000, cfg)[0] == pytest.approx(1200)  # 80% of the 1,500 left today
    assert lt.prop_risk_cash(90000, 91000, cfg)[0] == 0
    cfg["prop"]["pass_mode"] = False
    assert lt.prop_risk_cash(92000, 92000, cfg)[0] == 1000               # otherwise half of the 2,000 left
    assert lt.lots_for(100000, 100, cfg, risk_cash=1000) == 10.0         # $1,000 / (100 pts * $1)
    lt.apply_phase(cfg, "funded")
    assert cfg["risk"]["risk_per_trade"] == 0.0075 and not cfg["prop"]["target"] and cfg["ml"]["use_filter"]
    assert lt.prop_risk_cash(150000, 150000, cfg) == (1125, None)        # no target once funded
    with pytest.raises(SystemExit):
        lt.apply_phase(cfg, "3")


def test_place_targets_the_rest_of_the_phase():
    cfg = yaml.safe_load(open("config.yaml"))
    sent = []

    class Fake:
        def quote(self, side): return 20000.0
        def market(self, *a): sent.append(a); return 1

    spec = {"value_per_point_per_lot": 1.0, "min_lot": 0.01, "lot_step": 0.01}
    t = lt.place(Fake(), 1, 19900.0, 2, 100000, cfg, spec, True, 0, risk_cash=4000, tp_cash=10100)
    assert sent == [(1, 40.0, 19900.0, 20252.5)]                         # 40 lots x 252.5 pts = $10,100
    assert t["trigger"] is None
    lt.place(Fake(), -1, 20100.0, 2, 100000, cfg, spec, True, 0, risk_cash=4000, tp_cash=100)
    assert sent[-1] == (-1, 40.0, 20100.0, 19950.0)                      # never closer than half the risk


def test_save_bars_merges(tmp_path):
    ix = pd.DatetimeIndex(["2026-10-30 09:30", "2026-10-30 09:35", "2026-11-02 09:30", "2026-11-02 09:35"], tz=data.NY)
    df = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5}, index=ix)
    f = tmp_path / "x_bars.csv"
    lt.save_bars(df.iloc[:3], f)
    lt.save_bars(df.iloc[2:], f)
    got = pd.read_csv(f, index_col=0)
    got.index = pd.to_datetime(got.index, utc=True).tz_convert(data.NY)
    assert list(got.index) == list(ix) and got["close"].eq(1.5).all()
