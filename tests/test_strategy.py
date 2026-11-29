"""Hand-made chart with one textbook long: London low swept at the NY open,
5m closes above the last swing high, price comes back into the FVG, runs to PDH."""
import pandas as pd
import yaml

from sweepbot import backtest, data, strategy


def bars_1m(rows):
    out = []
    for ts, o, h, l, c in rows:
        path = [o, l, h, c] if c >= o else [o, h, l, c]
        pts = path + [c, c]
        for n in range(5):
            a, b = pts[n], pts[n + 1]
            out.append((pd.Timestamp(ts, tz=data.NY) + pd.Timedelta(minutes=n), a, max(a, b), min(a, b), b))
    df = pd.DataFrame(out, columns=["t", "open", "high", "low", "close"]).set_index("t")
    return df


def chart():
    rows = []
    t = pd.Timestamp("2024-03-04 18:00")          # previous session day: 100 - 130
    for n, (o, h, l, c) in enumerate([(115, 130, 114, 128), (128, 129, 100, 102), (102, 112, 101, 110)] * 4):
        rows.append((t + pd.Timedelta(hours=2 * n), o, h, l, c))
    t = pd.Timestamp("2024-03-05 20:00")          # Asia 105-115
    rows += [(t, 110, 115, 108, 112), (t + pd.Timedelta(hours=1), 112, 113, 107, 108)]
    t = pd.Timestamp("2024-03-06 02:00")          # London low 105
    rows += [(t, 108, 114, 105, 110), (t + pd.Timedelta(hours=1), 110, 112, 106, 110)]
    ny = [(110, 111, 109, 110), (110, 112, 109, 111), (111, 113, 110, 112), (112, 112.5, 108, 108.5),
          (108.5, 109, 106, 106.5), (106.5, 107, 105.5, 106), (106, 106.5, 104, 104.5),
          (104.5, 107, 104.2, 106.8), (106.8, 110, 106.7, 109.8), (109.8, 114, 109.5, 113.8),
          (113.8, 114, 110, 111), (111, 112, 109.4, 110)]
    ny += [(110 + 2 * n, 112.5 + 2 * n, 109.8 + 2 * n, 112 + 2 * n) for n in range(12)]
    t = pd.Timestamp("2024-03-06 09:00")
    rows += [(t + pd.Timedelta(minutes=5 * n), *b) for n, b in enumerate(ny)]
    return bars_1m(rows)


def test_textbook_long():
    cfg = yaml.safe_load(open("config.yaml"))
    cfg["strategy"]["levels"] = ["pdh_pdl", "asia", "london"]
    df1 = chart()
    setups = strategy.find_setups(data.resample(df1), cfg)
    longs = [s for s in setups if s.side == 1]
    assert len(longs) == 1, setups
    s = longs[0]
    assert s.swept == ["london"]
    assert s.sweep_time == pd.Timestamp("2024-03-06 09:30", tz=data.NY)
    assert s.confirm_time == pd.Timestamp("2024-03-06 09:50", tz=data.NY)
    assert s.entry == 109.5 and s.target == 130 and s.stop < 104
    t = backtest.simulate(longs, df1, cfg).iloc[0]
    assert t["filled"] and t["exit_reason"] == "target"
    cost = 109.5 * cfg["instrument"]["spread_pct"]
    assert abs(t["R"] - (130 - 109.5 - cost) / (109.5 - s.stop)) < 1e-9


def test_mirrored_chart_gives_the_same_short():
    cfg = yaml.safe_load(open("config.yaml"))
    cfg["strategy"]["levels"] = ["pdh_pdl", "asia", "london"]
    up = chart()
    down = pd.DataFrame({"open": 300 - up["open"], "high": 300 - up["low"],
                         "low": 300 - up["high"], "close": 300 - up["close"]})
    s = [x for x in strategy.find_setups(data.resample(down), cfg) if x.side == -1]
    assert len(s) == 1 and s[0].entry == 300 - 109.5 and s[0].target == 300 - 130
    t = backtest.simulate(s, down, cfg).iloc[0]
    assert t["exit_reason"] == "target" and t["R"] > 2
