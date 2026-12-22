"""Price data: download Dukascopy CFD history or load an MT5 CSV export.

Everything is returned as 1-minute OHLC bars indexed in New York time.
"""
import io
import lzma
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

NY = "America/New_York"

# Dukascopy CFD symbols and their price divisor.
DUKASCOPY = {
    "NAS100": ("USATECHIDXUSD", 1000),
    "US500": ("USA500IDXUSD", 1000),
}


def _get(url: str) -> bytes | None:
    """One file, slowly. The site rate-limits hard, so back off for minutes, not seconds."""
    for wait in (0, 10, 30, 60, 120, 300, 600):
        time.sleep(wait)
        try:
            return urllib.request.urlopen(url, timeout=30).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except Exception:
            pass
    raise RuntimeError(f"gave up on {url}")


def _parse_day(raw: bytes, divisor: int, day: date) -> pd.DataFrame | None:
    buf = lzma.decompress(raw) if raw else b""
    rows = [struct.unpack(">5if", buf[i:i + 24]) for i in range(0, len(buf), 24)]
    df = pd.DataFrame(rows, columns=["t", "open", "close", "low", "high", "volume"])
    df = df[df["volume"] > 0]  # Dukascopy pads closed hours with flat zero-volume bars
    if df.empty:
        return None
    df.index = pd.Timestamp(day, tz="UTC") + pd.to_timedelta(df.pop("t"), unit="s")
    df[["open", "high", "low", "close"]] /= divisor
    return df[["open", "high", "low", "close"]]


def download_dukascopy(symbol: str, start: str, end: str, out: Path,
                       pause: float = 2.0) -> pd.DataFrame:
    """Resumable: each day is cached under data/raw/, so a rerun skips what it has."""
    duka, divisor = DUKASCOPY[symbol]
    cache = out.parent / "raw" / symbol
    cache.mkdir(parents=True, exist_ok=True)
    d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    parts = []
    for n in range((d1 - d0).days + 1):
        day = d0 + timedelta(n)
        if day.weekday() == 5:  # no Saturday sessions
            continue
        f = cache / f"{day}.bi5"
        if not f.exists():
            raw = _get(f"https://datafeed.dukascopy.com/datafeed/{duka}/"
                       f"{day.year}/{day.month - 1:02d}/{day.day:02d}/BID_candles_min_1.bi5")
            f.write_bytes(raw or b"")
            print(f"{symbol} {day}", flush=True)
            time.sleep(pause)
        p = _parse_day(f.read_bytes(), divisor, day)
        if p is not None:
            parts.append(p)
    df = pd.concat(parts).sort_index()
    df.index = df.index.tz_convert(NY)
    df.to_parquet(out)
    return df


HISTDATA = {"NAS100": "nsxusd", "US500": "spxusd", "GER40": "grxeur", "XAUUSD": "xauusd", "US2000": "rutusd",
            "JP225": "jpxjpy", "EURUSD": "eurusd", "WTI": "wtiusd"}


def download_histdata(symbol: str, first_year: int, last_year: int, out: Path) -> pd.DataFrame:
    """HistData.com free 1-minute bars: one zip per past year, one per month this year.
    """
    pair = HISTDATA[symbol]
    cache = out.parent / "raw" / symbol
    cache.mkdir(parents=True, exist_ok=True)
    today = date.today()
    jobs = [(y, None) for y in range(first_year, min(last_year, today.year - 1) + 1)]
    if last_year >= today.year:
        jobs += [(today.year, m) for m in range(1, today.month + 1)]
    parts = []
    for y, m in jobs:
        f = cache / (f"{y}.zip" if m is None else f"{y}-{m:02d}.zip")
        if not f.exists():
            page = f"https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/{pair}/{y}" \
                   + ("" if m is None else f"/{m}")
            html = urllib.request.urlopen(urllib.request.Request(page, headers=_UA), timeout=60).read().decode()
            form = dict(re.findall(r'<input type="hidden" name="(\w+)" id="\w+" value="([^"]*)"', html))
            if "tk" not in form:
                continue  # that period is not published (yet)
            req = urllib.request.Request("https://www.histdata.com/get.php",
                                         data=urllib.parse.urlencode(form).encode(),
                                         headers={**_UA, "Referer": page})
            body = urllib.request.urlopen(req, timeout=300).read()
            time.sleep(2)
            if not zipfile.is_zipfile(io.BytesIO(body)):
                continue  # the current month is listed before its file exists
            f.write_bytes(body)
        with zipfile.ZipFile(f) as z:
            name = next(n for n in z.namelist() if n.endswith(".csv"))
            df = pd.read_csv(z.open(name), sep=";", header=None,
                             names=["t", "open", "high", "low", "close", "v"])
        # Measured on the data (NY open volatility jump, Sunday open): the clock is London
        # time minus 5h, i.e. it follows European daylight saving, not fixed EST.
        t = pd.to_datetime(df.pop("t"), format="%Y%m%d %H%M%S") + pd.Timedelta(hours=5)
        df.index = t.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT")
        parts.append(df.loc[df.index.notna(), ["open", "high", "low", "close"]])
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    df.index = df.index.tz_convert(NY)
    df.to_parquet(out)
    return df


_UA = {"User-Agent": "Mozilla/5.0"}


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
