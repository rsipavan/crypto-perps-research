"""l1_fetch.py - download free historical TOP-OF-BOOK L1 (Binance futures bookTicker
public dumps) + 1m klines, and build compact per-minute L1 feature bars.

bookTicker logs every best-bid/best-ask update: best_bid_price/qty, best_ask_price/qty.
This is the *passive top of book* (resting size at the touch) - what aggTrades cannot see.
Files are heavy (~150-180MB/day), so we stream each day in chunks and keep only
per-minute aggregates that are order- and sort-independent (the dumps are NOT time-sorted):
mean best-bid qty, mean best-ask qty, mean spread. Price/structure comes from 1m klines.
Coverage ~2023-05-16..2024-03-30.

    python -m perps_research.l1_fetch --coins SOL --start 2024-02-01 --end 2024-02-29
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BT = "https://data.binance.vision/data/futures/um/daily/bookTicker"
KLINE = "https://data.binance.vision/data/futures/um/daily/klines"
BTCOLS = ["update_id", "best_bid_price", "best_bid_qty", "best_ask_price",
          "best_ask_qty", "transaction_time", "event_time"]
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
         "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore"]
USE = ["best_bid_price", "best_bid_qty", "best_ask_price", "best_ask_qty", "transaction_time"]
CHUNK = 4_000_000
_SESSION = requests.Session()


def _open_zip(url: str):
    r = _SESSION.get(url, timeout=240)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return zipfile.ZipFile(io.BytesIO(r.content))


def load_bt_day(coin: str, date: str) -> pd.DataFrame | None:
    z = _open_zip(f"{BT}/{coin}USDT/{coin}USDT-bookTicker-{date}.zip")
    if z is None:
        return None
    name = z.namelist()[0]
    with z.open(name) as fh:
        has_header = b"best_bid" in fh.readline().lower()
    reader_kw = dict(usecols=USE) if has_header else dict(header=None, names=BTCOLS, usecols=USE)
    gs = []
    with z.open(name) as fh:
        for ch in pd.read_csv(fh, chunksize=CHUNK, **reader_kw):
            T = ch["transaction_time"].astype("int64")
            if T.iloc[0] > 1e14:                       # microseconds -> milliseconds
                T = T // 1000
            minute = (T // 60000) * 60000
            spread = ch["best_ask_price"].astype(float) - ch["best_bid_price"].astype(float)
            tmp = pd.DataFrame({"minute": minute.to_numpy(),
                                "bidq": ch["best_bid_qty"].astype(float).to_numpy(),
                                "askq": ch["best_ask_qty"].astype(float).to_numpy(),
                                "spread": spread.to_numpy()})
            gs.append(tmp.groupby("minute").agg(n=("bidq", "size"), bidq=("bidq", "sum"),
                                                askq=("askq", "sum"), spread=("spread", "sum")))
    day = pd.concat(gs).groupby(level=0).sum()
    out = pd.DataFrame({
        "bidq": day["bidq"] / day["n"], "askq": day["askq"] / day["n"],
        "spread": day["spread"] / day["n"]})
    out.index = pd.to_datetime(day.index, unit="ms", utc=True)
    out.index.name = "time"
    return out


def load_kline_day(coin: str, date: str) -> pd.DataFrame | None:
    z = _open_zip(f"{KLINE}/{coin}USDT/1m/{coin}USDT-1m-{date}.zip")
    if z is None:
        return None
    name = z.namelist()[0]
    with z.open(name) as fh:
        has_header = b"open_time" in fh.readline().lower()
    with z.open(name) as fh:
        df = pd.read_csv(fh) if has_header else pd.read_csv(fh, header=None, names=KCOLS)
    df = df[["open_time", "open", "high", "low", "close", "volume"]].copy()
    t = df["open_time"].astype("int64")
    if t.iloc[0] > 1e14:
        t = t // 1000
    df["time"] = pd.to_datetime(t, unit="ms", utc=True)
    return df.set_index("time")[["open", "high", "low", "close", "volume"]].astype(float)


def fetch_coin(coin: str, dates: list[str], out_dir: Path) -> int:
    parts = []
    ok = 0
    for d in dates:
        try:
            bt = load_bt_day(coin, d)
            kln = load_kline_day(coin, d)
        except Exception as e:
            print(f"  {coin} {d} ERR {e}", flush=True); continue
        if bt is None or kln is None or bt.empty or kln.empty:
            continue
        parts.append(kln.join(bt, how="inner"))
        ok += 1
        print(f"  {coin}: {ok}/{len(dates)} days done ({d})", flush=True)
    if not parts:
        print(f"  {coin}: no data"); return 0
    out = pd.concat(parts).sort_index()
    out.index.name = "time"
    path = out_dir / f"{coin}_l1_1m.csv"
    out.reset_index().to_csv(path, index=False)
    print(f"  {coin}: wrote {len(out)} 1-min L1 bars from {ok} days -> {path.name}")
    return len(out)


def main():
    ap = argparse.ArgumentParser(description="Fetch Binance futures top-of-book L1 + price.")
    ap.add_argument("--coins", nargs="+", default=["SOL"])
    ap.add_argument("--start", default="2024-02-01")
    ap.add_argument("--end", default="2024-02-29")
    ap.add_argument("--out", default="data/l1")
    args = ap.parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range(args.start, args.end, freq="D")]
    print(f"[l1] {len(args.coins)} coins x {len(dates)} days ({args.start}..{args.end}) -> {out_dir}")
    for coin in args.coins:
        print(f"[l1] {coin} ...", flush=True)
        fetch_coin(coin, dates, out_dir)
    print("[l1] done")


if __name__ == "__main__":
    main()
