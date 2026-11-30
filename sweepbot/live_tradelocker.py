"""Run the opening range breakout on a TradeLocker account.

    python -m sweepbot.live_tradelocker            # dry run: logs what it would do, places nothing
    python -m sweepbot.live_tradelocker --live     # places real orders on the account in tradelocker.env

It wakes at 9:35 New York every weekday, rebuilds the filter's inputs from the broker's own
5-minute history with the same code as the backtest, places one market order with stop and
target attached, and closes anything still open at flat_time. Login details are read from
tradelocker.env next to config.yaml (never committed):

    TL_ENVIRONMENT=https://demo.tradelocker.com     (or https://live.tradelocker.com)
    TL_EMAIL=you@example.com
    TL_PASSWORD=...
    TL_SERVER=...                                   (the server name shown on the TradeLocker login page)
    TL_ACC_NUM=0                                    (0 = first account; else its accNum)
    TL_SYMBOL=NAS100                                (the instrument's name in TradeLocker)
"""
import argparse
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import orb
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


def lots_for(balance: float, risk_points: float, cfg: dict) -> float:
    ins = cfg["instrument"]
    lots = math.floor(balance * cfg["risk"]["risk_per_trade"]
                      / (risk_points * ins["value_per_point_per_lot"]) / ins["lot_step"]) * ins["lot_step"]
    return round(lots, 8) if lots >= ins["min_lot"] - 1e-9 else 0.0


class Broker:
    def __init__(self, env: dict):
        from tradelocker import TLAPI  # pip install tradelocker
        self.api = TLAPI(environment=env["TL_ENVIRONMENT"], username=env["TL_EMAIL"],
                         password=env["TL_PASSWORD"], server=env["TL_SERVER"],
                         acc_num=int(env.get("TL_ACC_NUM", 0)), log_level="info")
        self.iid = self.api.get_instrument_id_from_symbol_name(env.get("TL_SYMBOL", "NAS100"))

    def history(self, days: int) -> pd.DataFrame:
        end = int(time.time() * 1000)
        parts, step = [], 10 * 86400 * 1000
        for start in range(end - days * 86400 * 1000, end, step):
            parts.append(self.api.get_price_history(self.iid, resolution="5m", start_timestamp=start,
                                                    end_timestamp=min(start + step, end)))
        df = pd.concat(parts).drop_duplicates("t").sort_values("t")
        df.index = pd.to_datetime(df["t"], unit="ms", utc=True).dt.tz_convert(NY)
        return df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close"})[
            ["open", "high", "low", "close"]].astype(float)

    def balance(self) -> float:
        return float(self.api.get_account_state()["balance"])

    def today_net(self) -> float:
        return float(self.api.get_account_state().get("todayNet", 0.0))

    def has_position(self) -> bool:
        p = self.api.get_all_positions()
        return len(p) > 0 and (p["tradableInstrumentId"] == self.iid).any()

    def quote(self, side: int) -> float:
        return self.api.get_latest_asking_price(self.iid) if side == 1 else self.api.get_latest_bid_price(self.iid)

    def market(self, side: int, lots: float, sl: float, tp: float):
        return self.api.create_order(self.iid, quantity=lots, side="buy" if side == 1 else "sell",
                                     type_="market", stop_loss=sl, stop_loss_type="absolute",
                                     take_profit=tp, take_profit_type="absolute", strategy_id="sweepbot-orb")

    def close_all(self):
        self.api.close_all_positions(self.iid)


def sleep_until(t: pd.Timestamp):
    while (left := (t - pd.Timestamp.now(tz=NY)).total_seconds()) > 0:
        time.sleep(min(left, 300))


def run_day(env: dict, cfg: dict, m: dict, live: bool, state_file: Path):
    ss, rk, wd = cfg["session"], cfg["risk"], cfg["withdrawals"]
    today = pd.Timestamp.now(tz=NY).normalize()
    entry_at = today + pd.Timedelta(minutes=_mins(ss["trade_start"]) + cfg["orb"]["range_minutes"], seconds=5)
    flat_at = today + pd.Timedelta(minutes=_mins(ss["flat_time"]))
    sleep_until(entry_at)
    b = Broker(env)  # fresh login each session, tokens expire
    if pd.Timestamp.now(tz=NY) > entry_at + pd.Timedelta(minutes=2):
        log.info("started too late for today's entry")
    elif b.has_position():
        log.info("already in a position, no new trade")
    else:
        bal = b.balance()
        state = json.loads(state_file.read_text()) if state_file.exists() else {"next_withdraw": wd["first_target"]}
        if bal >= state["next_withdraw"]:
            w = bal * wd["withdraw_fraction"]
            log.warning(f"WITHDRAW {w:.2f} now: balance {bal:.2f} reached {state['next_withdraw']:.2f}")
            state["next_withdraw"] = (bal - w) * wd["next_multiple"]
            state_file.write_text(json.dumps(state))
        if b.today_net() <= -rk["daily_loss_limit"] * bal:
            log.info("daily loss limit hit, no trade")
        else:
            d = decide(b.history(75), today, cfg, m)
            log.info(f"decision {d}")
            if d["trade"]:
                side = d["side"]
                px = b.quote(side)
                risk = side * (px - d["or_stop"])
                lots = lots_for(bal, risk, cfg) if risk > 0 else 0.0
                tp = px + side * cfg["orb"]["target_r"] * risk
                if lots <= 0:
                    log.info(f"skip: risk {risk:.2f} pts too wide or already past the stop for balance {bal:.2f}")
                elif live:
                    log.info(f"order {b.market(side, lots, d['or_stop'], tp)}: {lots} lots at ~{px} stop {d['or_stop']} target {tp:.2f}")
                else:
                    log.info(f"DRY RUN would {'buy' if side == 1 else 'sell'} {lots} lots at ~{px} stop {d['or_stop']} target {tp:.2f}")
    sleep_until(flat_at)
    b = Broker(env)
    if b.has_position():
        log.info("flat time: closing what is still open")
        if live:
            b.close_all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="place orders (default: dry run)")
    ap.add_argument("--real-money", action="store_true",
                    help="also needed with --live on live.tradelocker.com (real-money accounts)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", default="models/orb_model.json")
    ap.add_argument("--env", default="tradelocker.env")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler("orb_live.log")])
    cfg = yaml.safe_load(open(a.config))
    m = json.loads(Path(a.model).read_text())
    env = {k.strip(): v.strip() for k, v in (l.split("=", 1) for l in open(a.env)
                                             if "=" in l and not l.lstrip().startswith("#"))}
    if a.live and "demo." not in env["TL_ENVIRONMENT"] and not a.real_money:
        raise SystemExit("TL_ENVIRONMENT is not the demo server. Use https://demo.tradelocker.com, "
                         "or add --real-money if you really mean a real-money account.")
    b = Broker(env)
    log.info(f"connected, instrument {b.iid}, balance {b.balance():.2f}, {'LIVE' if a.live else 'dry run'}")
    log.info(f"instrument details (check lot size vs value_per_point_per_lot in config.yaml): "
             f"{b.api.get_instrument_details(b.iid)}")
    while True:
        now = pd.Timestamp.now(tz=NY)
        if now.weekday() < 5 and now < now.normalize() + pd.Timedelta(minutes=_mins(cfg["session"]["flat_time"])):
            try:
                run_day(env, cfg, m, a.live, Path("orb_state.json"))
            except Exception:
                log.exception("error today, will try again tomorrow")
        sleep_until(now.normalize() + pd.Timedelta(days=1, minutes=1))


if __name__ == "__main__":
    main()
