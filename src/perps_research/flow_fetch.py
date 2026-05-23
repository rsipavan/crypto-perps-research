"""flow_fetch.py - download free historical trade-level order flow (Binance futures
aggTrades public dumps) and aggregate to compact 1-minute flow bars.

Each daily dump (data.binance.vision) is parsed trade-by-trade for aggressor side
(is_buyer_maker: False = aggressive BUY, True = aggressive SELL), then collapsed to
1-min bars: OHLC (for effort-vs-result), aggressive buy/sell volume, large-print
volume (trades >= the day's 99th-pct size), and trade count. Raw trades are discarded.

    python -m perps_research.flow_fetch --coins BTC SOL DOGE --start 2026-03-22 --end 2026-05-21
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://data.binance.vision/data/futures/um/daily/aggTrades"
COLS = ["agg_id", "p", "q", "f", "l", "T", "m"]   # futures um aggTrades column order
_SESSION = requests.Session()


def load_day(coin: str, date: str) -> pd.DataFrame | None:
    url = f"{BASE}/{coin}USDT/{coin}USDT-aggTrades-{date}.zip"
    r = _SESSION.get(url, timeout=180)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    name = z.namelist()[0]
    with z.open(name) as fh:
        first = fh.readline()
    has_header = b"price" in first.lower() or b"agg" in first.lower()
    with z.open(name) as fh:
        if has_header:
            df = pd.read_csv(fh).rename(columns={
                "price": "p", "quantity": "q", "transact_time": "T", "is_buyer_maker": "m"})
        else:
            df = pd.read_csv(fh, header=None, names=COLS)
    df = df[["p", "q", "T", "m"]].copy()
    df["p"] = df["p"].astype(float)
    df["q"] = df["q"].astype(float)
    df["T"] = df["T"].astype("int64")
    if df["T"].iloc[0] > 1e14:                    # microseconds -> milliseconds
        df["T"] = df["T"] // 1000
    df["m"] = df["m"].astype(str).str.lower().isin(["true", "1"])
    return df


def to_1min(df: pd.DataFrame) -> pd.DataFrame:
    buy = ~df["m"]                                # aggressive buy = buyer is taker
    p99 = df["q"].quantile(0.99)
    big = df["q"] >= p99
    df = df.assign(
        minute=(df["T"] // 60000) * 60000,
        buyvol=df["q"].where(buy, 0.0),
        sellvol=df["q"].where(~buy, 0.0),
        bigbuy=df["q"].where(buy & big, 0.0),
        bigsell=df["q"].where(~buy & big, 0.0),
    )
    g = df.groupby("minute")
    out = g.agg(open=("p", "first"), high=("p", "max"), low=("p", "min"), close=("p", "last"),
                buyvol=("buyvol", "sum"), sellvol=("sellvol", "sum"),
                bigbuy=("bigbuy", "sum"), bigsell=("bigsell", "sum"), ntr=("p", "size"))
    out["time"] = pd.to_datetime(out.index, unit="ms", utc=True)
    return out.reset_index(drop=True)


def fetch_coin(coin: str, dates: list[str], out_dir: Path) -> int:
    parts = []
    ok = 0
    for d in dates:
        try:
            raw = load_day(coin, d)
        except Exception as e:
            print(f"  {coin} {d} ERR {e}"); continue
        if raw is None or raw.empty:
            print(f"  {coin} {d} (no file)"); continue
        parts.append(to_1min(raw))
        ok += 1
        if ok % 10 == 0:
            print(f"  {coin}: {ok}/{len(dates)} days, last {d}", flush=True)
    if not parts:
        return 0
    flow = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)
    path = out_dir / f"{coin}_flow_1m.csv"
    flow.to_csv(path, index=False)
    print(f"  {coin}: wrote {len(flow)} 1-min bars from {ok} days -> {path.name}")
    return len(flow)


def main():
    ap = argparse.ArgumentParser(description="Fetch + aggregate Binance futures order flow.")
    ap.add_argument("--coins", nargs="+", default=["BTC", "SOL", "DOGE"])
    ap.add_argument("--start", default="2026-03-22")
    ap.add_argument("--end", default="2026-05-21")
    ap.add_argument("--out", default="data/flow")
    args = ap.parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range(args.start, args.end, freq="D")]
    print(f"[flow] {len(args.coins)} coins x {len(dates)} days ({args.start}..{args.end}) -> {out_dir}")
    for coin in args.coins:
        print(f"[flow] {coin} ...", flush=True)
        fetch_coin(coin, dates, out_dir)
    print("[flow] done")


if __name__ == "__main__":
    main()
