"""Run the bot on a TradeLocker account.

    python -m sweepbot.live_tradelocker                  # dry run: logs what it would do, places nothing
    python -m sweepbot.live_tradelocker --live           # places orders on the account in tradelocker.env
    python -m sweepbot.live_tradelocker --test-trade     # demo: open the minimum lot, move its stop, close it
    python -m sweepbot.live_tradelocker --live --env funderpro.env --phase 1   # prop firm challenge, see config prop:

Default strategy (--strategy patterns): from 9:35 to 10:55 New York (16:35-17:55 Sofia) it looks at every
5-minute candle as it closes, finds the opening candle and momentum candles with the same code as the
backtest, scores them with the filter, and places a market order with a stop when one passes. One
position at a time, at most max_trades_per_day, daily loss limit and profit target as in config.yaml.
Anything still open is closed at flat_time (11:00 New York, 18:00 Sofia).
--strategy both: these trades plus the intraday trend trades of noise.py, held to 15:55, see live_both.py.
--strategy orb: the older one-decision-a-day opening range breakout. Login details are read from
tradelocker.env next to config.yaml (never committed):

    TL_ENVIRONMENT=https://demo.tradelocker.com     (or https://live.tradelocker.com)
    TL_EMAIL=you@example.com
    TL_PASSWORD=...
    TL_SERVER=...                                   (the server name shown on the TradeLocker login page)
    TL_ACCOUNT_ID=1567702                           (the account number shown in TradeLocker, or 0 = first)
    TL_SYMBOL=NAS100.PRO                            (the instrument's name in TradeLocker)

Position size uses the contract size the broker reports for the instrument, never a guess.
With --phase (prop firm account): risk from that phase in config.yaml, and a trade never risks more than half
of what is left above the firm's max loss line, or more than 80% of what is left of the firm's daily loss limit.
A phase with pass_mode aims every trade at the whole rest of the target, holds it until prop.hold (15:55 New
York, 22:55 Sofia) unless the stop or target comes first, and may use all but 0.5% of the room above the max
loss line. A phase passes only after prop.min_days trading days: if the target comes sooner, the bot places one
normal trade a day (prop.day_risk, normal stop, target and break-even, out at flat_time) until it has traded on
that many days, then stops. The days are kept in <name>_state.json. A --env other than tradelocker.env logs to
<name>_live.log.
"""
import argparse
import json
import logging
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

from . import orb, patterns
from .data import NY
from .strategy import _mins

log = logging.getLogger("orb")


def p_win(features: dict, m: dict) -> float:
    x = np.array([features[k] for k in m["features"]], dtype=float)
    z = m["intercept"] + np.dot(m["coef"], (x - np.array(m["mean"])) / np.array(m["scale"]))
    return float(1 / (1 + math.exp(-z)))


def decide(hist: pd.DataFrame, today: pd.Timestamp, cfg: dict, m: dict) -> dict:
    """Same code path as the backtest. hist: bars (1m or 5m) in New York time, up to 9:35 today."""
    s = [x for x in orb.find_setups(hist, cfg) if x.confirm_time.normalize() == today.normalize()]
    if not s:
        return {"trade": False, "why": "no usable opening candle today (missing data or doji)"}
    s = s[0]
    p = p_win(s.features, m)
    out = {"side": s.side, "or_stop": s.stop, "p_win": round(p, 4), "need": round(m["threshold"], 4),
           **{k: round(v, 4) for k, v in s.features.items()}}
    if cfg["ml"].get("use_filter", True) and p < m["threshold"]:
        return {**out, "trade": False, "why": "filter says skip"}
    return {**out, "trade": True}


def decide_patterns(hist: pd.DataFrame, bar: pd.Timestamp, cfg: dict, m: dict) -> list[dict]:
    """Signals on the 5-minute candle that opened at `bar`. hist: closed 5m bars in New York time,
    up to and including that candle. Same code path as the backtest."""
    out = []
    for s in patterns.find_setups(hist, cfg, 5, only_day=bar):
        if s.sweep_time != bar:
            continue
        p = p_win(s.features, m)
        out.append({"pattern": s.swept[0], "side": s.side, "stop": s.stop, "p_win": round(p, 4),
                    "need": round(m["threshold"], 4),
                    "trade": not cfg["ml"].get("use_filter", True) or p >= m["threshold"]})
    return out


def _first(v):
    """TradeLocker gives tickSize/tickCost as price ranges: [{"tickSize": x, ...}]. Take the first."""
    if isinstance(v, list):
        v = v[0] if v else None
    if isinstance(v, dict):
        v = next((x for k, x in v.items() if "Range" not in k), None)
    try:
        return float(v) if v is not None and float(v) > 0 else None
    except (TypeError, ValueError):
        return None


def contract_spec(d: dict, cfg: dict) -> dict:
    """$ per 1.0 point per 1.0 lot, min lot and lot step, from the broker's instrument details.
    value is None (no trading) if the broker doesn't say, or its two ways of saying it disagree."""
    ins = cfg["instrument"]
    tick, cost, size = _first(d.get("tickSize")), _first(d.get("tickCost")), _first(d.get("lotSize"))
    by_tick = cost / tick if tick and cost else None
    by_size = size if d.get("quotingCurrency", "USD") == "USD" else None
    value, why = by_tick or by_size, ""
    if by_tick and by_size and not 0.5 <= by_tick / by_size <= 2:
        value, why = None, f"tickCost/tickSize says {by_tick:g} but lotSize says {by_size:g}"
    elif value is None:
        why = f"instrument details have no tickSize/tickCost or lotSize: {d}"
    return {"value_per_point_per_lot": value, "why": why,
            "min_lot": _first(d.get("minLot")) or ins["min_lot"],
            "lot_step": _first(d.get("lotStep")) or ins["lot_step"]}


def lots_for(balance: float, risk_points: float, cfg: dict, spec: dict | None = None,
             risk_cash: float | None = None) -> float:
    ins = {**cfg["instrument"], **(spec or {})}
    cash = balance * cfg["risk"]["risk_per_trade"] if risk_cash is None else risk_cash
    lots = math.floor(cash / (risk_points * ins["value_per_point_per_lot"]) / ins["lot_step"] + 1e-9) * ins["lot_step"]
    return round(lots, 8) if lots >= ins["min_lot"] - 1e-9 else 0.0


def apply_phase(cfg: dict, phase: str) -> dict:
    """--phase: that phase's risk and target from config.yaml prop.phases, prop rules on."""
    pr = cfg["prop"]
    if phase not in pr["phases"]:
        raise SystemExit(f"--phase must be one of {list(pr['phases'])}")
    ph = pr["phases"][phase]
    cfg["risk"]["risk_per_trade"] = ph["risk_per_trade"]
    cfg["ml"]["use_filter"] = bool(ph.get("filter", True))
    pr.update(active=True, phase=phase, target=ph["target"], pass_mode=bool(ph.get("pass_mode")))
    return cfg


def phase_goal(cfg: dict) -> float | None:
    """The balance that passes the prop phase, or None (no --phase, or funded)."""
    pr = cfg.get("prop") or {}
    return round(pr["start_balance"] * (1 + pr["target"]), 2) if pr.get("active") and pr.get("target") else None


def prop_risk_cash(bal: float, day_start: float, cfg: dict, days: int = 0,
                   traded_today: bool = False) -> tuple[float, str | None]:
    """Cash the next trade may risk under the prop firm's rules (--phase), or 0 and the reason.
    days: trading days so far in this phase, today included once it has a trade."""
    risk = bal * cfg["risk"]["risk_per_trade"]
    pr = cfg.get("prop") or {}
    if not pr.get("active"):
        return risk, None
    start = pr["start_balance"]
    room = bal - start * (1 - pr["max_loss"])         # left above the firm's max loss line
    day_room = day_start * pr["daily_loss"] - (day_start - bal)  # left of the firm's daily loss limit
    if (goal := phase_goal(cfg)) and bal >= goal:
        need = pr.get("min_days", 0)
        if days >= need:
            return 0.0, (f"phase passed: target reached ({bal:,.2f} >= {goal:,.2f}) on {days} trading days, "
                         "no more trades, request the next phase")
        if traded_today:
            return 0.0, f"target reached, trading day {days} of {need} done: the next trade tomorrow"
        risk = bal * pr["day_risk"]  # one normal trade, so the day counts (no tiny filler trades)
        if risk > min(0.5 * room, 0.8 * day_room):
            return 0.0, f"target reached but too close to the firm's loss limits for a normal trade, no trade"
        return risk, None
    cap = min(room - 0.005 * start if pr.get("pass_mode") else 0.5 * room, 0.8 * day_room)
    if cap <= 0 or (pr.get("pass_mode") and min(risk, cap) < 0.01 * bal):
        return 0.0, f"too close to the firm's loss limits ({room:,.2f} above max loss, {day_room:,.2f} today), no trade"
    return min(risk, cap), None


class OrderNotPlaced(Exception):
    """The broker surely does not have this order: refused, or it never left this computer."""


class OrderUnclear(Exception):
    """No answer, and no new position seen: the order may still have gone through. Never send it again."""


def _never_sent(e: BaseException | None) -> bool:
    """The connection was never made, or the request was turned away at the door (expired login, too many requests)."""
    if re.search(r"\b(401|429) Client Error", str(e)):
        return True
    while e is not None:
        if isinstance(e, requests.exceptions.ConnectTimeout) or "NewConnectionError" in repr(e) \
                or "NameResolutionError" in repr(e):
            return True
        e = e.__cause__
    return False


class Broker:
    """TradeLocker with retries. Questions (prices, positions, balance) are asked again after an error, with a
    fresh login. An order is sent once: the library's own retry is switched off for it, because an order that
    timed out may have gone through."""

    def __init__(self, env: dict):
        self.env = env
        self._login()
        self.iid = self._ask(lambda: self.api.get_instrument_id_from_symbol_name(env.get("TL_SYMBOL", "NAS100.PRO")))
        self.details = self._ask(lambda: self.api.get_instrument_details(self.iid))

    def _login(self):
        from tradelocker import TLAPI  # pip install tradelocker
        env = self.env
        # Log in afresh every time: after the Mac sleeps, a cached session can hold an expired refresh token.
        TLAPI._instances.clear()
        api = TLAPI(environment=env["TL_ENVIRONMENT"], username=env["TL_EMAIL"],
                    password=env["TL_PASSWORD"], server=env["TL_SERVER"],
                    account_id=int(env.get("TL_ACCOUNT_ID", "0").lstrip("#") or 0),
                    acc_num=int(env.get("TL_ACC_NUM", "0") or 0), log_level="info")
        api._TIMEOUT = (5, 15)
        send = api._request

        def once(request_type, url, **kw):
            if request_type == "post" and url.endswith("/orders"):
                kw["retry_request"] = False
            return send(request_type, url, **kw)

        api._request = once
        self.api = api

    def _ask(self, f, tries: int = 3):
        """f() again after an error, with a new login before each new try. Only for calls that are safe to repeat."""
        for k in range(tries):
            try:
                return f()
            except Exception as e:
                if k == tries - 1:
                    raise
                log.warning(f"TradeLocker error ({type(e).__name__}: {str(e)[:200]}), logging in again and retrying")
                time.sleep(2 + 3 * k)
                try:
                    self._login()
                except Exception as e2:
                    log.warning(f"login failed ({type(e2).__name__})")

    def history(self, days: int) -> pd.DataFrame:
        end = int(time.time() * 1000)
        parts, step = [], 10 * 86400 * 1000
        for start in range(end - days * 86400 * 1000, end, step):
            parts.append(self._ask(lambda: self.api.get_price_history(
                self.iid, resolution="5m", start_timestamp=start, end_timestamp=min(start + step, end))))
        df = pd.concat(parts).drop_duplicates("t").sort_values("t")
        df.index = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert(NY)
        return df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close"})[
            ["open", "high", "low", "close"]].astype(float)

    def balance(self) -> float:
        return float(self._ask(lambda: self.api.get_account_state()["balance"]))

    def today_net(self) -> float:
        return float(self._ask(lambda: self.api.get_account_state().get("todayNet", 0.0)))

    def has_position(self) -> bool:
        return bool(self.positions())

    def quote(self, side: int) -> float:
        return self._ask(lambda: self.api.get_latest_asking_price(self.iid) if side == 1
                         else self.api.get_latest_bid_price(self.iid))

    def open(self, side: int, lots: float, sl: float, tp: float | None, tag: str = "sweepbot") -> dict:
        """Market order, sent once. Returns the new position. After an error it looks for the position before
        giving up; it only sends again when the first try never reached the broker."""
        before = {p["id"] for p in self.positions()}
        word = "buy" if side == 1 else "sell"
        for attempt in (1, 2, 3):
            err = None
            try:
                self.api.create_order(self.iid, quantity=lots, side=word, type_="market", stop_loss=sl,
                                      stop_loss_type="absolute", take_profit=tp,
                                      take_profit_type="absolute" if tp else None, strategy_id=tag)
            except Exception as e:
                err = e
                if _never_sent(e):
                    if attempt == 3:
                        raise OrderNotPlaced(f"no connection: {e}") from e
                    log.warning("no connection, the order was not sent: trying again")
                    time.sleep(2)
                    try:
                        self._login()
                    except Exception as e2:
                        log.warning(f"login failed ({type(e2).__name__})")
                    continue
                if type(e).__name__ == "TLAPIOrderException" or re.search(r"\b4\d\d Client Error", str(e)):
                    raise OrderNotPlaced(f"refused: {e}") from e
                log.warning(f"no clear answer to the order ({type(e).__name__}: {str(e)[:200]}), looking for the position")
            for _ in range(8):
                time.sleep(2)
                new = [p for p in self.positions() if p["id"] not in before and p["side"] == word]
                if new:
                    return new[0]
            raise OrderUnclear("order sent but no new position seen") from err

    def market(self, side: int, lots: float, sl: float, tp: float | None):
        return self.open(side, lots, sl, tp)["id"]

    def close_all(self):
        self._ask(lambda: self.api.close_all_positions(self.iid))

    def close_position(self, position_id: int):
        self._ask(lambda: self.api.close_position(position_id=int(position_id)))

    def position(self) -> dict | None:
        p = self.positions()
        return p[0] if p else None

    def positions(self) -> list[dict]:
        p = self._ask(lambda: self.api.get_all_positions())
        p = p[p["tradableInstrumentId"] == self.iid] if len(p) else p
        return [{**r.to_dict(), "id": int(r["id"])} for _, r in p.iterrows()] if len(p) else []

    def move_stop(self, position_id: int, sl: float, tp: float | None) -> bool:
        params = {"stopLoss": sl, **({"takeProfit": tp} if tp else {})}  # resend the target so it stays
        return self._ask(lambda: self.api.modify_position(int(position_id), params))


def test_trade(b: Broker, spec: dict):
    """Buy the minimum lot with a 50-point stop, move the stop and add a target (as the break-even
    step does), close it 15 seconds later. Costs about the spread."""
    lots, before = spec["min_lot"], b.balance()
    px = b.quote(1)
    log.info(f"TEST: buying {lots} lot at ~{px} with stop {px - 50:.2f}")
    log.info(f"TEST: order {b.market(1, lots, round(px - 50, 2), None)} placed, look at Positions in TradeLocker")
    time.sleep(5)
    pos = b.position()
    if pos is not None:
        sl, tp = round(px - 30, 2), round(px + 100, 2)
        log.info(f"TEST: moving the stop to {sl} and setting a target {tp}: "
                 f"{'ok' if b.move_stop(pos['id'], sl, tp) else 'FAILED'} (check SL/TP in TradeLocker)")
    time.sleep(10)
    log.info(f"TEST: in a position: {b.has_position()}. Closing it now")
    b.close_all()
    time.sleep(3)
    log.info(f"TEST: in a position: {b.has_position()}. Balance {before:,.2f} -> {b.balance():,.2f}. Done")


def sleep_until(t: pd.Timestamp):
    while (left := (t - pd.Timestamp.now(tz=NY)).total_seconds()) > 0:
        time.sleep(min(left, 300))


def place(b, side: int, stop: float, target_r: float, bal: float, cfg: dict, spec: dict, live: bool,
          breakeven_r: float = 0, risk_cash: float | None = None, tp_cash: float | None = None,
          pyramid_r: float = 0) -> dict | None:
    """Market order with the stop (and target, unless target_r is 0). tp_cash: put the target where the
    trade makes that much money instead (at least half the risk away). pyramid_r: once this many risks in
    profit, add the same size again, with both stops at the first entry. None if skipped."""
    px = b.quote(side)
    risk = side * (px - stop)
    lots = lots_for(bal, risk, cfg, spec, risk_cash) if risk > 0 else 0.0
    if tp_cash and lots > 0:
        tp = round(px + side * max(0.5 * risk, tp_cash / (lots * spec["value_per_point_per_lot"])), 2)
    else:
        tp = round(px + side * target_r * risk, 2) if target_r else None
    worth = lots * spec["value_per_point_per_lot"] * px
    if lots <= 0:
        log.info(f"skip: risk {risk:.2f} pts too wide or already past the stop for balance {bal:.2f}")
        return None
    if worth > cfg["risk"]["max_leverage"] * bal:
        log.warning(f"skip: {lots} lots is a ${worth:,.0f} position, over "
                    f"{cfg['risk']['max_leverage']}x the ${bal:,.0f} balance")
        return None
    what = (f"{'BUY' if side == 1 else 'SELL'} {lots} lots at ~{px} stop {stop} target {tp or 'none (out at the close time)'}, "
            f"risking ${lots * risk * spec['value_per_point_per_lot']:.2f}")
    if live:
        log.info(f"order {b.market(side, lots, stop, tp)}: {what}")
    else:
        log.info(f"DRY RUN would {what}")
    trigger = round(px + side * breakeven_r * risk, 2) if breakeven_r else None
    add = round(px + side * pyramid_r * risk, 2) if pyramid_r else None
    if add and 2 * worth > cfg["risk"]["max_leverage"] * bal:
        log.info(f"no add-on for this trade: 2 x {lots} lots would be over {cfg['risk']['max_leverage']}x the balance")
        add = None
    return {"side": side, "entry": px, "tp": tp, "trigger": trigger, "add": add, "lots": lots}


def manage_until(t: pd.Timestamp, b, trade: dict | None, live: bool) -> dict | None:
    """Wait until t. Meanwhile, if the open trade reaches its add-on price, buy (sell) the same size again
    and put both stops at the first entry; or if it reaches its break-even trigger, move its stop to the
    entry price (once). Returns the trade while it still needs watching, else None."""
    while (left := (t - pd.Timestamp.now(tz=NY)).total_seconds()) > 0:
        if trade and trade.get("add"):
            side = trade["side"]
            if side * (b.quote(side) - trade["add"]) >= 0:  # the add-on fills at the ask for a long
                pos = b.position() if live else None
                if live and pos is None:
                    log.info("position already closed")
                elif live:
                    e = round(float(pos["avgPrice"]), 2)
                    log.info(f"price reached {trade['add']}: order {b.market(side, trade['lots'], e, trade['tp'])} "
                             f"adds {trade['lots']} lots, stop {e} (the first entry), target {trade['tp']}")
                    oks = [b.move_stop(p["id"], e, trade["tp"]) for p in b.positions()]
                    log.info(f"both stops at the entry {e} ({'ok' if all(oks) else 'FAILED'})")
                else:
                    log.info(f"DRY RUN would add {trade['lots']} lots at ~{trade['add']} and put both stops at {trade['entry']}")
                trade = None  # both stops sit at the entry now: nothing left to move
            elif live and not b.has_position():
                log.info("position closed")
                trade = None
        elif trade and trade["trigger"]:
            side = trade["side"]
            if side * (b.quote(-side) - trade["trigger"]) >= 0:  # bid for a long, ask for a short
                pos = b.position() if live else None
                if live and pos is None:
                    log.info("position already closed")
                elif live:
                    ok = b.move_stop(pos["id"], round(float(pos["avgPrice"]), 2), trade["tp"])
                    log.info(f"price reached {trade['trigger']}: stop moved to the entry "
                             f"{float(pos['avgPrice']):.2f} ({'ok' if ok else 'FAILED'})")
                else:
                    log.info(f"DRY RUN would move the stop to the entry {trade['entry']} (price reached {trade['trigger']})")
                trade = None
            elif live and not b.has_position():
                log.info("position closed")
                trade = None
        time.sleep(min(left, 10 if trade and (trade["trigger"] or trade.get("add")) else 300))
    return trade


def watch(t: pd.Timestamp, b, trade: dict | None, live: bool) -> dict | None:
    """manage_until that carries on watching the same trade after an error."""
    while True:
        try:
            return manage_until(t, b, trade, live)
        except (OrderNotPlaced, OrderUnclear) as e:
            log.warning(f"add-on not confirmed ({e}), it won't be sent again")
            trade = {**trade, "add": None}
        except Exception:
            log.exception("error watching the open trade, carrying on")
            time.sleep(10)


def trading_days(state_file: Path, key: str) -> list[str]:
    """Days (YYYY-MM-DD) this prop account and phase has had a trade on: firms want a minimum number."""
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    return state.get("prop_days", {}).get(key, [])


def add_trading_day(state_file: Path, key: str, day: str) -> list[str]:
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    days = state.setdefault("prop_days", {}).setdefault(key, [])
    if day not in days:
        days.append(day)
        state_file.write_text(json.dumps(state))
    return days


def withdraw_reminder(b, bal: float, cfg: dict, state_file: Path):
    rk, wd = cfg["risk"], cfg["withdrawals"]
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    acct = str(getattr(getattr(b, "api", None), "account_id", ""))
    if state.get("account") != acct:
        # First day on this account: the plan's $250 -> $1,000 means withdraw at 4x the starting balance.
        state = {**state, "account": acct, "next_withdraw": bal * wd["first_target"] / rk["start_balance"]}
        state_file.write_text(json.dumps(state))
        log.info(f"first withdraw reminder at balance {state['next_withdraw']:,.2f}")
    if bal >= state["next_withdraw"]:
        w = bal * wd["withdraw_fraction"]
        log.warning(f"WITHDRAW {w:.2f} now: balance {bal:.2f} reached {state['next_withdraw']:.2f}")
        state["next_withdraw"] = (bal - w) * wd["next_multiple"]
        state_file.write_text(json.dumps(state))


def flatten(env: dict, live: bool, tries: int = 30):
    """Close what is still open, and look again to be sure. Keeps trying for about half an hour."""
    for k in range(tries):
        try:
            b = Broker(env)
            if not b.has_position():
                return
            if not live:
                return log.info("flat time: a position is open, a dry run leaves it alone")
            log.info("flat time: closing what is still open")
            b.close_all()
            time.sleep(3)
            if not b.has_position():
                return
            log.warning("a position is still open after closing, trying again")
        except Exception:
            log.exception("could not close what is open, trying again")
        time.sleep(min(60, 5 * (k + 1)))
    log.error("A POSITION MAY STILL BE OPEN: close it by hand in TradeLocker")


def connect(make, until: pd.Timestamp):
    """make() again and again after an error, until it works or it is too late (then None)."""
    wait = 10
    while True:
        try:
            return make()
        except Exception as e:
            log.warning(f"TradeLocker error at the start of the day ({type(e).__name__}: {str(e)[:200]})")
            if pd.Timestamp.now(tz=NY) + pd.Timedelta(seconds=wait) >= until:
                log.error("no connection all through the entry hours, no trades today")
                return None
            log.info(f"trying again in {wait} seconds")
            time.sleep(wait)
            wait = min(60, wait * 2)


def run_day(env: dict, cfg: dict, m: dict, live: bool, state_file: Path):
    """--strategy orb: one decision at 9:35."""
    ss, rk = cfg["session"], cfg["risk"]
    today = pd.Timestamp.now(tz=NY).normalize()
    entry_at = today + pd.Timedelta(minutes=_mins(ss["trade_start"]) + cfg["orb"]["range_minutes"], seconds=5)
    flat_at = today + pd.Timedelta(minutes=_mins(ss["flat_time"]))
    sleep_until(entry_at)
    b = Broker(env)  # fresh login each session, tokens expire
    spec = contract_spec(b.details, cfg)
    if spec["value_per_point_per_lot"] is None:
        log.error(f"no trade: contract size unknown ({spec['why']})")
    elif pd.Timestamp.now(tz=NY) > entry_at + pd.Timedelta(minutes=2):
        log.info("started too late for today's entry")
    elif b.has_position():
        log.info("already in a position, no new trade")
    else:
        bal = b.balance()
        withdraw_reminder(b, bal, cfg, state_file)
        if b.today_net() <= -rk["daily_loss_limit"] * bal:
            log.info("daily loss limit hit, no trade")
        else:
            d = decide(b.history(75), today, cfg, m)
            log.info(f"decision {d}")
            if d["trade"]:
                place(b, d["side"], d["or_stop"], cfg["orb"]["target_r"], bal, cfg, spec, live)
    sleep_until(flat_at)
    flatten(env, live)


def _bar_history(b, hist: pd.DataFrame, bar: pd.Timestamp, tf: int) -> pd.DataFrame:
    """hist plus the latest bars, waiting up to 30 s for the candle that opened at `bar`."""
    for _ in range(7):
        new = b.history(1)
        if (new.index == bar).any():
            break
        time.sleep(5)
    hist = pd.concat([hist, new])
    hist = hist[~hist.index.duplicated(keep="last")].sort_index()
    return hist[hist.index < bar + pd.Timedelta(minutes=tf)]  # drop the candle still forming


def save_bars(bars: pd.DataFrame, path: Path):
    """Keep the broker's 5-minute candles in a CSV next to the log (a few MB a year), so trades can be
    checked against the real chart later."""
    if path.exists():
        old = pd.read_csv(path, index_col=0)
        old.index = pd.to_datetime(old.index, utc=True).tz_convert(NY)  # mixed -05:00/-04:00 offsets
        bars = pd.concat([old, bars])
    bars = bars[~bars.index.duplicated(keep="last")].sort_index()
    bars.to_csv(path)


def run_day_patterns(env: dict, cfg: dict, m: dict, live: bool, state_file: Path):
    """--strategy patterns: look at every 5-minute candle from 9:30 to 10:50 as it closes."""
    ss, rk, tf = cfg["session"], cfg["risk"], 5
    today = pd.Timestamp.now(tz=NY).normalize()
    bar = today + pd.Timedelta(minutes=_mins(ss["trade_start"]))
    flat_at = today + pd.Timedelta(minutes=_mins(ss["flat_time"]))
    pr = cfg.get("prop") or {}
    pm = pr.get("active") and pr.get("pass_mode")  # pass-or-bust challenge trades, held longer
    step = pd.Timedelta(minutes=tf)
    sleep_until(bar + step - pd.Timedelta(seconds=60))  # log in and load history before the first close

    def start():
        b = Broker(env)
        return b, b.balance(), b.history(75)

    if (got := connect(start, flat_at - 2 * step)) is None:
        return flatten(env, live)
    b, day_start, hist = got
    spec = contract_spec(b.details, cfg)
    if spec["value_per_point_per_lot"] is None:
        log.error(f"no trades today: contract size unknown ({spec['why']})")
        return flatten(env, live)
    taken, trade = 0, None
    if not pr.get("active"):  # a prop firm pays out on its own schedule
        withdraw_reminder(b, day_start, cfg, state_file)
    key = f"{getattr(getattr(b, 'api', None), 'account_id', '')}:{pr.get('phase', '')}"
    days, day = trading_days(state_file, key) if pr.get("active") else [], str(today.date())
    goal = phase_goal(cfg)
    reached = bool(goal) and day_start >= goal  # target already reached: today's trade only counts the day
    normal_hold = cfg["patterns"].get("hold") or ss["flat_time"]  # normal trades stay open until this time
    hold_at = today + pd.Timedelta(minutes=_mins(pr["hold"] if pm and not reached else normal_hold))
    while bar + 2 * step <= flat_at:  # the 10:50 candle is the last one that can start a trade
        close = bar + step
        trade = watch(close + pd.Timedelta(seconds=3), b, trade, live)
        if pd.Timestamp.now(tz=NY) > close + pd.Timedelta(minutes=2):
            bar = close  # started late or a slow call: never trade a stale candle
            continue
        try:
            hist = _bar_history(b, hist, bar, tf)
            sigs = decide_patterns(hist, bar, cfg, m) if (hist.index == bar).any() else None
            if sigs is None:
                log.warning(f"{bar:%H:%M} candle missing from the broker's history")
            for d in sigs or []:
                log.info(f"{bar:%H:%M} candle: {d}")
            go = [d for d in sigs or [] if d["trade"]]
            if go:
                pnl = b.balance() - day_start
                if b.has_position():
                    log.info("already in a position, no new trade")
                elif taken >= rk["max_trades_per_day"]:
                    log.info(f"{taken} trades today, that's the daily maximum")
                elif not pm and pnl <= -rk["daily_loss_limit"] * day_start:
                    log.info(f"daily loss limit hit ({pnl:,.2f}), no more trades today")
                elif not pm and pnl >= rk["daily_profit_target"] * day_start:
                    log.info(f"daily profit target reached ({pnl:,.2f}), no more trades today")
                elif reached and taken:
                    log.info("the target was reached before today: one trade a day, the next one tomorrow")
                elif (cash := prop_risk_cash(day_start + pnl, day_start, cfg, len(days), day in days))[1]:
                    log.info(cash[1])
                else:
                    d, pc = go[0], cfg["patterns"]
                    aim = pm and not (goal and day_start + pnl >= goal)  # pass mode until the target is reached
                    trade = place(b, d["side"], d["stop"], pc["target_r"], day_start + pnl, cfg, spec, live,
                                  0 if aim else pc.get("breakeven_r", 0), cash[0],
                                  (goal - day_start - pnl) * 1.01 if aim else None,
                                  0 if aim else pc.get("pyramid_r", 0))
                    taken += trade is not None
                    if trade and pr.get("active"):
                        days = add_trading_day(state_file, key, day)
                        if pr.get("min_days") and goal:
                            log.info(f"trading day {len(days)} of the {pr['min_days']} this phase needs")
        except Exception:
            log.exception(f"error on the {bar:%H:%M} candle, carrying on")
        bar = close
    watch(hold_at, b, trade, live)
    flatten(env, live)
    try:
        save_bars(pd.concat([hist, b.history(1)]), state_file.with_name(state_file.stem.removesuffix("_state") + "_bars.csv"))
    except Exception:
        log.exception("could not save today's candles")


def main():
    from . import live_both
    from .calendar_us import no_trading
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="place orders (default: dry run)")
    ap.add_argument("--real-money", action="store_true",
                    help="also needed with --live on live.tradelocker.com (real-money accounts)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--strategy", choices=["patterns", "orb", "both"], default="patterns",
                    help="both: the pattern trades plus the intraday trend trades, sized by config.yaml both:")
    ap.add_argument("--model", help="default: models/patterns_model.json, or models/orb_model.json with --strategy orb")
    ap.add_argument("--env", default="tradelocker.env")
    ap.add_argument("--test-trade", action="store_true",
                    help="demo only: open the minimum lot, close it 10 seconds later, then exit")
    ap.add_argument("--phase", help="prop firm account: a phase from config.yaml prop.phases (1, 2 or funded)")
    ap.add_argument("--one-day", action="store_true",
                    help="trade one session (today's, or the next weekday's if today's entries are over), "
                         "then exit once the last trade is closed (22:55 Sofia)")
    ap.add_argument("--prop-start", type=float,
                    help="with --phase: the account's starting balance instead of prop.start_balance (a demo test)")
    a = ap.parse_args()
    name = "orb" if Path(a.env).name == "tradelocker.env" else Path(a.env).stem  # two accounts, two logs
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(f"{name}_live.log")])
    cfg = yaml.safe_load(open(a.config))
    if a.phase:
        if a.strategy != "patterns":
            raise SystemExit("--phase works with --strategy patterns only")
        apply_phase(cfg, a.phase)
        if a.prop_start:
            cfg["prop"]["start_balance"] = a.prop_start
    m = json.loads(Path(a.model or f"models/{'orb' if a.strategy == 'orb' else 'patterns'}_model.json").read_text())
    day_fn = {"patterns": run_day_patterns, "orb": run_day, "both": live_both.run_day}[a.strategy]
    last_start = cfg["noise"]["hold"] if a.strategy == "both" else cfg["session"]["flat_time"]
    env = {k.strip(): v.strip() for k, v in (l.split("=", 1) for l in open(a.env)
                                             if "=" in l and not l.lstrip().startswith("#"))}
    if a.live and "demo." not in env["TL_ENVIRONMENT"] and not a.real_money:
        raise SystemExit("TL_ENVIRONMENT is not the demo server. Use https://demo.tradelocker.com, "
                         "or add --real-money if you really mean a real-money account.")
    b = Broker(env)
    spec = contract_spec(b.details, cfg)
    log.info(f"connected to account {b.api.account_id} ({b.api.account_name}), balance {b.balance():,.2f}, "
             f"{'LIVE ORDERS' if a.live else 'dry run'}, strategy {a.strategy} {cfg['patterns']['use'] if a.strategy != 'orb' else ''}, "
             + (f"pattern risk {cfg['both']['pattern_risk'] * 100:g}%, noise size {cfg['both']['noise_size']:g}x"
                if a.strategy == "both" else f"risk {cfg['risk']['risk_per_trade'] * 100:g}% per trade"))
    log.info(f"{env.get('TL_SYMBOL', 'NAS100.PRO')}: ${spec['value_per_point_per_lot']} per point per lot, "
             f"min lot {spec['min_lot']}, step {spec['lot_step']} {spec['why']}")
    log.info(f"instrument details {b.details}")
    if a.phase:
        pr = cfg["prop"]
        target = f"+{pr['target']:.0%}" if pr["target"] else "none"
        done = len(trading_days(Path(f"{name}_state.json"), f"{b.api.account_id}:{a.phase}"))
        log.info(f"prop phase {a.phase}: start balance {pr['start_balance']:,.0f}, target {target}, "
                 f"max loss {pr['max_loss']:.0%}, daily loss {pr['daily_loss']:.0%}, "
                 f"filter {'on' if cfg['ml'].get('use_filter', True) else 'off'}"
                 + (f", pass mode: each trade aims at the whole target, held to {pr['hold']} New York" if pr["pass_mode"] else "")
                 + (f", needs {pr['min_days']} trading days ({done} done)" if pr["target"] and pr.get("min_days") else ""))
    if a.test_trade:
        if "demo." not in env["TL_ENVIRONMENT"]:
            raise SystemExit("--test-trade only runs on the demo server")
        return test_trade(b, spec)
    while True:
        now = pd.Timestamp.now(tz=NY)
        if now.weekday() < 5 and now < now.normalize() + pd.Timedelta(minutes=_mins(last_start)):
            if why := no_trading(now.date()):
                log.info(f"no trades today: {why}")
                if a.one_day:  # wait for a day that trades
                    sleep_until(now.normalize() + pd.Timedelta(days=1, minutes=1))
                    continue
            else:
                try:
                    day_fn(env, cfg, m, a.live, Path(f"{name}_state.json"))
                except Exception:
                    log.exception("error today, trying again in a minute")
                    time.sleep(60)
                    continue
        elif a.one_day:  # started after today's entries or at the weekend: wait for the next session
            log.info("--one-day: no more entries today, waiting for the next weekday session")
            sleep_until(now.normalize() + pd.Timedelta(days=1, minutes=1))
            continue
        if a.one_day:  # whatever happened today, nothing stays open past the hold time (22:55 Sofia)
            hold = cfg["patterns"].get("hold") or cfg["session"]["flat_time"]
            sleep_until(now.normalize() + pd.Timedelta(minutes=_mins(hold)))
            flatten(env, a.live)
            log.info("--one-day: session done, bot stopped")
            return
        sleep_until(now.normalize() + pd.Timedelta(days=1, minutes=1))


if __name__ == "__main__":
    main()
