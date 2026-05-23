"""depth_fetch.py - download free historical ORDER-BOOK DEPTH (Binance futures
bookDepth public dumps) + 1m klines, and build compact per-minute depth bars.

bookDepth is the closest free analog to true L2: every ~30s it snapshots the total
resting liquidity (depth = qty, notional = value) within +/-1/2/3/4/5% of mid, on BOTH
the bid and ask side. This is *passive* liquidity (walls), not executed aggression - the
thing aggTrades cannot see and where absorption lives. Files are tiny (~0.5MB/day).

We pivot each snapshot to bid1..bid5 / ask1..ask5 (cumulative depth within that % band),
resample to 1-min (mean over the ~2 snapshots/min), and merge a 1m kline price series
(open/high/low/close/volume) for structure. Coverage ~2023-01-01..2024-05-18.

    python -m perps_research.depth_fetch --coins BTC SOL DOGE --start 2024-01-01 --end 2024-03-31
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DEPTH = "https://data.binance.vision/data/futures/um/daily/bookDepth"
KLINE = "https://data.binance.vision/data/futures/um/daily/klines"
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
         "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
BANDS = {-1: "bid1", -2: "bid2", -3: "bid3", 1: "ask1", 2: "ask2", 3: "ask3"}
_SESSION = requests.Session()


def _get(url: str):
    r = _SESSION.get(url, timeout=180)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    return z


def load_depth_day(coin: str, date: str) -> pd.DataFrame | None:
    z = _get(f"{DEPTH}/{coin}USDT/{coin}USDT-bookDepth-{date}.zip")
    if z is None:
        return None
    with z.open(z.namelist()[0]) as fh:
        df = pd.read_csv(fh)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    piv = df.pivot_table(index="timestamp", columns="percentage", values="depth", aggfunc="last")
    piv = piv.reindex(columns=list(BANDS)).rename(columns=BANDS)
    return piv.resample("1min").mean()                 # 30s snapshots -> 1-min mean


def load_kline_day(coin: str, date: str) -> pd.DataFrame | None:
    z = _get(f"{KLINE}/{coin}USDT/1m/{coin}USDT-1m-{date}.zip")
    if z is None:
        return None
    with z.open(z.namelist()[0]) as fh:
        first = fh.readline()
    has_header = b"open_time" in first.lower()
    with z.open(z.namelist()[0]) as fh:
        df = pd.read_csv(fh) if has_header else pd.read_csv(fh, header=None, names=KCOLS)
    df = df[["open_time", "open", "high", "low", "close", "volume"]].copy()
    t = df["open_time"].astype("int64")
    if t.iloc[0] > 1e14:                               # microseconds -> milliseconds
        t = t // 1000
    df["time"] = pd.to_datetime(t, unit="ms", utc=True)
    return df.set_index("time")[["open", "high", "low", "close", "volume"]].astype(float)


def fetch_coin(coin: str, dates: list[str], out_dir: Path) -> int:
    parts = []
    ok = 0
    for d in dates:
        try:
            dep = load_depth_day(coin, d)
            kln = load_kline_day(coin, d)
        except Exception as e:
            print(f"  {coin} {d} ERR {e}"); continue
        if dep is None or kln is None or dep.empty or kln.empty:
            continue
        m = kln.join(dep, how="inner")                 # price + depth on the 1-min grid
        if m.empty:
            continue
        parts.append(m)
        ok += 1
        if ok % 15 == 0:
            print(f"  {coin}: {ok}/{len(dates)} days, last {d}", flush=True)
    if not parts:
        print(f"  {coin}: no data"); return 0
    out = pd.concat(parts).sort_index()
    out.index.name = "time"
    path = out_dir / f"{coin}_depth_1m.csv"
    out.reset_index().to_csv(path, index=False)
    print(f"  {coin}: wrote {len(out)} 1-min depth bars from {ok} days -> {path.name}")
    return len(out)


def main():
    ap = argparse.ArgumentParser(description="Fetch Binance futures order-book depth + price.")
    ap.add_argument("--coins", nargs="+", default=["BTC", "SOL", "DOGE"])
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2024-03-31")
    ap.add_argument("--out", default="data/depth")
    args = ap.parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range(args.start, args.end, freq="D")]
    print(f"[depth] {len(args.coins)} coins x {len(dates)} days ({args.start}..{args.end}) -> {out_dir}")
    for coin in args.coins:
        print(f"[depth] {coin} ...", flush=True)
        fetch_coin(coin, dates, out_dir)
    print("[depth] done")


if __name__ == "__main__":
    main()
