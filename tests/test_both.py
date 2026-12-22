"""Both strategies together, on a pretend TradeLocker that fails a lot: no entry may be lost, doubled or left open."""
import json
import random
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import requests
import yaml

from sweepbot import data, live_both, live_tradelocker as lt, noise, replay
from sweepbot.calendar_us import no_trading

DATA = Path("data/NAS100.parquet")
needs_data = pytest.mark.skipif(not DATA.exists(), reason="needs downloaded data")
DAYS = ["2026-10-26", "2026-10-27", "2026-10-30", "2026-11-03"]


class TLAPIOrderException(Exception):
    pass


class FakeAPI:
    """The TLAPI calls the bot uses, answered by the replay broker. fail(name) may raise before or after acting."""
    account_id, account_name = "t", "t"

    def __init__(self, sim, fail):
        self.sim, self.fail = sim, fail

    def _do(self, name, f):
        self.fail(name, "before")
        out = f()
        self.fail(name, "after")
        return out

    def get_price_history(self, iid, resolution, start_timestamp, end_timestamp):
        def f():
            h = self.sim.history(80)
            t = h.index.as_unit("ms").asi8
            h = h.assign(t=t)[(t >= start_timestamp) & (t <= end_timestamp)]
            return h.rename(columns={"open": "o", "high": "h", "low": "l", "close": "c"}).reset_index(drop=True)
        return self._do("history", f)

    def get_account_state(self):
        return self._do("state", lambda: {"balance": self.sim.balance()})

    def get_all_positions(self):
        return self._do("positions", lambda: pd.DataFrame([{**p, "tradableInstrumentId": 1} for p in self.sim.positions()]))

    def get_latest_asking_price(self, iid):
        return self._do("quote", lambda: self.sim.quote(1))

    get_latest_bid_price = get_latest_asking_price

    def create_order(self, iid, quantity, side, type_, stop_loss, stop_loss_type, take_profit, take_profit_type, strategy_id):
        return self._do("order", lambda: self.sim.market(1 if side == "buy" else -1, quantity, stop_loss, take_profit, strategy_id))

    def modify_position(self, pid, params):
        return self._do("modify", lambda: self.sim.move_stop(pid, params["stopLoss"], params.get("takeProfit")))

    def close_position(self, position_id):
        return self._do("close", lambda: self.sim.close_position(position_id))

    def close_all_positions(self, iid):
        return self._do("close", lambda: self.sim.close_all())


def make_broker(sim, fail):
    class B(lt.Broker):
        def __init__(self, env=None):
            self.env, self.iid, self.details = {}, 1, sim.details
            self._login()

        def _login(self):
            fail("login", "before")
            self.api = FakeAPI(sim, fail)

    return B


@pytest.fixture
def clock(monkeypatch):
    c = {"t": pd.Timestamp("2026-10-26 08:00", tz=data.NY)}
    monkeypatch.setattr(lt, "sleep_until", lambda t: c.update(t=max(c["t"], t)))
    monkeypatch.setattr(lt.time, "sleep", lambda s: c.update(t=c["t"] + pd.Timedelta(seconds=s)))
    monkeypatch.setattr(lt.time, "time", lambda: c["t"].timestamp())
    monkeypatch.setattr(lt.pd.Timestamp, "now", classmethod(lambda cls, tz=None: c["t"]))
    return c


@pytest.fixture(scope="module")
def bars():
    df = data.load(DATA)
    return data.resample(df[(df.index >= "2026-07-20") & (df.index < "2026-11-07")], 5)


def play(monkeypatch, clock, bars, tmp_path, days, fail, stop_at=None, confirm=False):
    """Run the days; stop_at: the program is killed at that time of the first day and started again.
    confirm is off by default: more pattern trades, so more to go wrong."""
    cfg = yaml.safe_load(open("config.yaml"))
    cfg["both"]["confirm"] = confirm
    m = json.loads(Path("models/patterns_model.json").read_text())
    acct = {"balance": 1e6, "trades": [], "pos": []}
    sim = replay.ReplayBroker(bars, clock, acct)
    monkeypatch.setattr(lt, "Broker", make_broker(sim, fail))
    for d in days:
        clock["t"] = pd.Timestamp(d, tz=data.NY) + pd.Timedelta(hours=8)
        if stop_at:
            tick = live_both.Day.tick

            def killed(self):
                if clock["t"] >= pd.Timestamp(f"{d} {stop_at}", tz=data.NY):
                    raise KeyboardInterrupt
                tick(self)

            with monkeypatch.context() as k:
                k.setattr(live_both.Day, "tick", killed)
                with pytest.raises(KeyboardInterrupt):
                    live_both.run_day({}, cfg, m, True, tmp_path / "x_state.json")
            clock["t"] += pd.Timedelta(seconds=40)
        live_both.run_day({}, cfg, m, True, tmp_path / "x_state.json")
        assert not acct["pos"], "a position was left open"
    return acct


def entries(acct):
    return sorted((str(t["time"]), t["tag"].split("-")[0], t["side"]) for t in acct["trades"])


def no_fail(name, when):
    pass


@needs_data
def test_noise_trades_match_the_backtest(monkeypatch, clock, bars, tmp_path):
    acct = play(monkeypatch, clock, bars, tmp_path, DAYS, no_fail)
    cfg = yaml.safe_load(open("config.yaml"))
    bt = noise.backtest(bars, cfg)
    want = [(str(r.day + pd.Timedelta(minutes=570 + 5 * r.entry_bar)), "noise", r.side) for r in bt.itertuples()
            if str(r.day.date()) in DAYS]
    got = [e for e in entries(acct) if e[1] == "noise"]
    assert got == want and got


@needs_data
@pytest.mark.parametrize("seed", range(4))
def test_random_errors_change_nothing(monkeypatch, clock, bars, tmp_path, seed):
    clean = entries(play(monkeypatch, clock, bars, tmp_path / "..", DAYS[:2], no_fail))
    rnd = random.Random(seed)

    def fail(name, when):  # one call in six fails; half of those after the broker has already acted
        if rnd.random() < 1 / 12:
            raise requests.exceptions.ReadTimeout(f"{name} timed out {when}")

    (tmp_path / "f").mkdir()
    got = entries(play(monkeypatch, clock, bars, tmp_path / "f", DAYS[:2], fail))
    assert len(got) == len(set(got)), "an entry was sent twice"
    # an order that timed out before reaching the broker is lost on purpose, and errors can delay a fill by a candle
    assert len(got) >= len(clean) - 3
    tags = pd.Series([f"{e[0][:10]} {e[1]}" for e in got]).value_counts()
    assert (tags <= 6).all()


@needs_data
@pytest.mark.parametrize("at", ["09:52", "10:42", "11:20", "13:10"])
def test_restart_in_the_middle_of_the_day(monkeypatch, clock, bars, tmp_path, at):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    clean = entries(play(monkeypatch, clock, bars, tmp_path / "a", DAYS[:1], no_fail))
    again = entries(play(monkeypatch, clock, bars, tmp_path / "b", DAYS[:1], no_fail, stop_at=at))
    assert again == clean


@needs_data
def test_no_connection_all_morning(monkeypatch, clock, bars, tmp_path):
    """The Dec 14-17 failure: the login fails at the open. The bot must trade once the connection is back."""
    def fail(name, when):
        if clock["t"] < pd.Timestamp("2026-10-26 10:20", tz=data.NY):
            raise requests.exceptions.ConnectionError("NameResolutionError")

    acct = play(monkeypatch, clock, bars, tmp_path, DAYS[:1], fail)
    assert acct["trades"]


class OneOrder:
    """Just enough of a broker to look at a single order."""

    def __init__(self, error, acts):
        self.error, self.acts, self.sent, self.pos = error, acts, 0, []
        self.details = {}

    def positions(self):
        return list(self.pos)

    def market(self, side, lots, sl, tp, tag):
        self.sent += 1
        if self.acts:
            self.pos.append({"id": self.sent, "side": "buy", "avgPrice": 1.0, "strategyId": tag})


def order_with(error, acts, times=99):
    sim = OneOrder(error, acts)
    left = [times]

    def fail(name, when):
        if name == "order" and when == ("after" if acts else "before") and left[0] > 0:
            left[0] -= 1
            sim.sent += not acts
            raise error

    return make_broker(sim, fail)(), sim


def test_order_that_timed_out_but_filled_is_not_sent_again(clock):
    b, sim = order_with(requests.exceptions.ReadTimeout("read timed out"), acts=True)
    assert b.open(1, 0.1, 90.0, 110.0)["id"] == 1 and sim.sent == 1


def test_order_without_an_answer_is_not_sent_again(clock):
    b, sim = order_with(requests.exceptions.ReadTimeout("read timed out"), acts=False)
    with pytest.raises(lt.OrderUnclear):
        b.open(1, 0.1, 90.0, 110.0)
    assert sim.sent == 1


def test_order_that_never_left_is_sent_again(clock):
    b, sim = order_with(requests.exceptions.ConnectTimeout("no route"), acts=False, times=1)
    b.api.sim.acts = True
    assert b.open(1, 0.1, 90.0, 110.0)["id"] == 2


def test_refused_order_is_given_up(clock):
    b, sim = order_with(TLAPIOrderException("not enough margin"), acts=False)
    with pytest.raises(lt.OrderNotPlaced):
        b.open(1, 0.1, 90.0, 110.0)
    assert sim.sent == 1


def test_real_library_sends_an_order_once(monkeypatch, clock):
    """TLAPI repeats every request that times out, orders too. The bot switches that off for orders."""
    tl = pytest.importorskip("tradelocker")
    calls = []

    def fake_init(self, **kw):
        pass

    def request(self, request_type, url, retry_request=True, **kw):
        calls.append((request_type, url, retry_request))

    monkeypatch.setattr(tl.TLAPI, "__init__", fake_init)
    monkeypatch.setattr(tl.TLAPI, "_request", request)
    b = lt.Broker.__new__(lt.Broker)
    b.env = {"TL_ENVIRONMENT": "x", "TL_EMAIL": "x", "TL_PASSWORD": "x", "TL_SERVER": "x"}
    b._login()
    b.api._request("post", "http://x/trade/accounts/1/orders", json_data={})
    b.api._request("get", "http://x/trade/accounts/1/orders")
    assert [c[2] for c in calls] == [False, True]


def test_market_calendar():
    shut = {date(2026, 12, 25), date(2026, 11, 26), date(2026, 11, 27), date(2026, 12, 24), date(2026, 7, 3),
            date(2027, 1, 1), date(2027, 3, 26), date(2026, 4, 3), date(2026, 5, 25), date(2026, 9, 7),
            date(2026, 1, 19), date(2026, 2, 16), date(2026, 6, 19), date(2021, 12, 24)}
    assert all(no_trading(d) for d in shut)
    assert not any(no_trading(d) for d in (date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 28), date(2026, 12, 31),
                                           date(2021, 12, 31), date(2026, 7, 2), date(2026, 11, 25)))


@needs_data
def test_noise_levels_use_only_the_past(bars):
    cfg = yaml.safe_load(open("config.yaml"))
    s = noise.sessions(bars, cfg)
    i, j = len(s["days"]) - 3, 17
    a = noise.levels(s, i, j, cfg)
    for k in ("open", "high", "low", "close"):
        s[k] = s[k].copy()
        s[k][i, j + 1:] = 1.0
        s[k][i + 1:] = 1.0
    assert noise.levels(s, i, j, cfg) == a


def test_noise_entry_needs_a_margin_and_has_a_target():
    c = {"noise": {"entry_margin": 1.1, "target_vol": 0.5}}
    v = {"up": 110.0, "down": 90.0, "avg": 100.0, "vol": 0.01}
    assert noise.next_side(0, {**v, "price": 110.5}) == 1 and noise.entry_side({**v, "price": 110.5}, c) == 0
    assert noise.entry_side({**v, "price": 111.5}, c) == 1 and noise.entry_side({**v, "price": 88.5}, c) == -1
    assert noise.target(100, 1, v, c) == pytest.approx(100.5) and noise.target(100, -1, v, c) == pytest.approx(99.5)
    assert noise.target(100, 1, v, {"noise": {}}) is None
