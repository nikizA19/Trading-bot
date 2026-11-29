"""Price data: download Dukascopy CFD history or load an MT5 CSV export.

Everything is returned as 1-minute OHLC bars indexed in New York time.
"""
import lzma
import struct
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

NY = "America/New_York"

# Dukascopy CFD symbols and their price divisor.
DUKASCOPY = {
    "NAS100": ("USATECHIDXUSD", 1000),
    "US500": ("USA500IDXUSD", 1000),
}


def _fetch_day(symbol: str, divisor: int, day: date) -> pd.DataFrame | None:
    url = (f"https://datafeed.dukascopy.com/datafeed/{symbol}/"
           f"{day.year}/{day.month - 1:02d}/{day.day:02d}/BID_candles_min_1.bi5")
    try:
        raw = urllib.request.urlopen(url, timeout=30).read()
    except Exception:
        return None
    if not raw:
        return None
    buf = lzma.decompress(raw)
    rows = [struct.unpack(">5if", buf[i:i + 24]) for i in range(0, len(buf), 24)]
    df = pd.DataFrame(rows, columns=["t", "open", "close", "low", "high", "volume"])
    df = df[df["volume"] > 0]  # Dukascopy pads closed hours with flat zero-volume bars
    if df.empty:
        return None
    start = pd.Timestamp(day, tz="UTC")
    df.index = start + pd.to_timedelta(df.pop("t"), unit="s")
    df[["open", "high", "low", "close"]] /= divisor
    return df[["open", "high", "low", "close"]]


def download_dukascopy(symbol: str, start: str, end: str, out: Path) -> pd.DataFrame:
    duka, divisor = DUKASCOPY[symbol]
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    days = [d0 + timedelta(n) for n in range((d1 - d0).days + 1)]
    days = [d for d in days if d.weekday() != 5]  # no Saturday sessions
    with ThreadPoolExecutor(16) as pool:
        parts = [p for p in pool.map(lambda d: _fetch_day(duka, divisor, d), days) if p is not None]
    df = pd.concat(parts).sort_index()
    df.index = df.index.tz_convert(NY)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return df


def load_mt5_csv(path: Path, server_utc_offset_hours: float) -> pd.DataFrame:
    """MT5: View > Symbols > Bars > M1 > Export. Times are broker server time."""
    df = pd.read_csv(path, sep="\t")
    df.columns = [c.strip("<>").lower() for c in df.columns]
    ts = pd.to_datetime(df["date"] + " " + df["time"], format="%Y.%m.%d %H:%M:%S")
    ts = ts - pd.Timedelta(hours=server_utc_offset_hours)
    df.index = ts.dt.tz_localize("UTC").dt.tz_convert(NY)
    return df[["open", "high", "low", "close"]].sort_index()


def load(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df.tz_convert(NY)


def resample(df1: pd.DataFrame, minutes: int = 5) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    return df1.resample(f"{minutes}min", label="left", closed="left").agg(agg).dropna()
