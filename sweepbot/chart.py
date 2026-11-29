"""Draw setups so the rules can be checked by eye.
python -m sweepbot.chart data/NAS100.parquet reports/NAS100/setups.csv out_dir [n]"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import data


def draw(df5: pd.DataFrame, row: pd.Series, path: Path):
    t = row["confirm_time"]
    day = df5.loc[t.normalize() + pd.Timedelta(hours=8):t.normalize() + pd.Timedelta(hours=13)]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for x, (ts, b) in enumerate(day.iterrows()):
        col = "#2e7d32" if b["close"] >= b["open"] else "#c62828"
        ax.vlines(x, b["low"], b["high"], color=col, lw=1)
        ax.vlines(x, min(b["open"], b["close"]), max(b["open"], b["close"]), color=col, lw=5)
    xs = {ts: x for x, ts in enumerate(day.index)}
    x0 = xs.get(t - pd.Timedelta(minutes=5), 0)
    for name, y, c in (("entry", row["entry"], "#1565c0"), ("stop", row["stop"], "#c62828"),
                       ("target", row["target"], "#2e7d32")):
        ax.hlines(y, x0, len(day) - 1, colors=c, linestyles="--", lw=1.2)
        ax.text(len(day) - 1, y, f" {name} {y:.1f}", color=c, va="center", fontsize=9)
    if row.get("filled"):
        for k, c in (("fill_time", "#1565c0"), ("exit_time", "#555")):
            ts = pd.Timestamp(row[k]).tz_convert(data.NY).floor("5min")
            if ts in xs:
                ax.axvline(xs[ts], color=c, lw=0.8, alpha=0.6)
    ticks = [x for x, ts in enumerate(day.index) if ts.minute == 0]
    ax.set_xticks(ticks, [day.index[x].strftime("%H:%M") for x in ticks])
    res = f"{row['exit_reason']} {row['R']:+.2f}R" if row.get("filled") else "not filled"
    side = "LONG" if row["side"] == 1 else "SHORT"
    ax.set_title(f"{t:%Y-%m-%d}  {side}  swept: {row['swept']}  BOS close {t - pd.Timedelta(minutes=5):%H:%M}  -> {res}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    df5 = data.resample(data.load(Path(sys.argv[1])))
    s = pd.read_csv(sys.argv[2])
    s["confirm_time"] = pd.to_datetime(s["confirm_time"], utc=True).dt.tz_convert(data.NY)
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    for _, r in s.sample(n, random_state=1).sort_values("confirm_time").iterrows():
        draw(df5, r, out / f"{r['confirm_time']:%Y%m%d_%H%M}_{'long' if r['side'] == 1 else 'short'}.png")


if __name__ == "__main__":
    main()
