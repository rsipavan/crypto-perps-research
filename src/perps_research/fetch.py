"""Public-data fetch layer for the crypto-perps funding/basis study.

Read-only public REST data from Binance USD-M futures and Hyperliquid.
No auth, no capital, no trading. Endpoints verified live 2026-05.

CLI:
    python -m perps_research.fetch --symbols BTC ETH --days 365 --out data

Writes normalized, UTC-stamped CSVs to the output dir, one per (symbol, source,
dataset), plus a manifest.json recording exactly what was fetched.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

BINANCE = "https://fapi.binance.com"
HYPERLIQUID = "https://api.hyperliquid.xyz/info"

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "crypto-perps-research/0.1 (public-data research)"})

# Binance kline column order (USD-M futures).
_KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]


def _now_ms() -> int:
    return int(time.time() * 1000)


def _days_ago_ms(days: float) -> int:
    return _now_ms() - int(days * 86_400_000)


def _get(url: str, params: dict, retries: int = 5):
    for i in range(retries):
        try:
            r = _SESSION.get(url, params=params, timeout=30)
            if r.status_code in (429, 418):
                time.sleep(2 ** i + 1)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if i == retries - 1:
                raise
            time.sleep(1 + i)


def _post(url: str, payload: dict, retries: int = 5):
    for i in range(retries):
        try:
            r = _SESSION.post(url, json=payload, timeout=30)
            if r.status_code == 429:
                time.sleep(2 ** i + 1)
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if i == retries - 1:
                raise
            time.sleep(1 + i)


# --------------------------------------------------------------------------- #
# Binance USD-M futures
# --------------------------------------------------------------------------- #
def binance_funding(symbol: str, start_ms: int, end_ms: int | None = None) -> list[dict]:
    """Funding-rate history (settles every 8h). Paginated; ascending by time."""
    end_ms = end_ms or _now_ms()
    out: list[dict] = []
    cur = start_ms
    while cur < end_ms:
        chunk = _get(
            f"{BINANCE}/fapi/v1/fundingRate",
            {"symbol": symbol, "startTime": cur, "endTime": end_ms, "limit": 1000},
        )
        if not chunk:
            break
        out.extend(chunk)
        last = chunk[-1]["fundingTime"]
        if len(chunk) < 1000:
            break
        cur = last + 1
        time.sleep(0.25)
    return out


def binance_klines(symbol: str, interval: str, start_ms: int, end_ms: int | None = None) -> list[list]:
    """Perp OHLCV. Paginated (max 1500/call); ascending by open_time."""
    end_ms = end_ms or _now_ms()
    out: list[list] = []
    cur = start_ms
    while cur < end_ms:
        chunk = _get(
            f"{BINANCE}/fapi/v1/klines",
            {"symbol": symbol, "interval": interval, "startTime": cur,
             "endTime": end_ms, "limit": 1500},
        )
        if not chunk:
            break
        out.extend(chunk)
        if len(chunk) < 1500:
            break
        cur = chunk[-1][0] + 1
        time.sleep(0.25)
    return out


# --------------------------------------------------------------------------- #
# Hyperliquid
# --------------------------------------------------------------------------- #
def hl_funding(coin: str, start_ms: int, end_ms: int | None = None) -> list[dict]:
    """Funding-rate + premium history (hourly). Paginated by startTime."""
    end_ms = end_ms or _now_ms()
    out: list[dict] = []
    cur = start_ms
    while cur < end_ms:
        chunk = _post(
            HYPERLIQUID,
            {"type": "fundingHistory", "coin": coin, "startTime": cur, "endTime": end_ms},
        )
        if not chunk:
            break
        out.extend(chunk)
        last = chunk[-1]["time"]
        if len(chunk) < 500 or last <= cur:
            break
        cur = last + 1
        time.sleep(0.25)
    return out


def hl_candles(coin: str, interval: str, start_ms: int, end_ms: int | None = None) -> list[dict]:
    """Perp OHLCV (candleSnapshot, max ~5000/call). Paginated by startTime."""
    end_ms = end_ms or _now_ms()
    out: list[dict] = []
    cur = start_ms
    while cur < end_ms:
        chunk = _post(
            HYPERLIQUID,
            {"type": "candleSnapshot",
             "req": {"coin": coin, "interval": interval, "startTime": cur, "endTime": end_ms}},
        )
        if not chunk:
            break
        out.extend(chunk)
        last = chunk[-1]["t"]
        if len(chunk) < 5000 or last <= cur:
            break
        cur = last + 1
        time.sleep(0.25)
    return out


# --------------------------------------------------------------------------- #
# Normalization → tidy DataFrames (UTC index, float types)
# --------------------------------------------------------------------------- #
def _utc(ms_series: pd.Series) -> pd.Series:
    return pd.to_datetime(ms_series, unit="ms", utc=True)


def norm_binance_funding(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["time", "funding_rate", "mark_price"])
    df = pd.DataFrame(rows)
    return pd.DataFrame({
        "time": _utc(df["fundingTime"]),
        "funding_rate": df["fundingRate"].astype(float),
        "mark_price": df["markPrice"].astype(float),
    }).drop_duplicates("time").sort_values("time").reset_index(drop=True)


def norm_binance_klines(rows: list[list]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume", "trades", "taker_buy_base"])
    df = pd.DataFrame(rows, columns=_KLINE_COLS)
    return pd.DataFrame({
        "time": _utc(df["open_time"]),
        "open": df["open"].astype(float),
        "high": df["high"].astype(float),
        "low": df["low"].astype(float),
        "close": df["close"].astype(float),
        "volume": df["volume"].astype(float),
        "trades": df["trades"].astype(int),
        "taker_buy_base": df["taker_buy_base"].astype(float),
    }).drop_duplicates("time").sort_values("time").reset_index(drop=True)


def norm_hl_funding(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["time", "funding_rate", "premium"])
    df = pd.DataFrame(rows)
    return pd.DataFrame({
        "time": _utc(df["time"]),
        "funding_rate": df["fundingRate"].astype(float),
        "premium": df["premium"].astype(float),
    }).drop_duplicates("time").sort_values("time").reset_index(drop=True)


def norm_hl_candles(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume", "trades"])
    df = pd.DataFrame(rows)
    return pd.DataFrame({
        "time": _utc(df["t"]),
        "open": df["o"].astype(float),
        "high": df["h"].astype(float),
        "low": df["l"].astype(float),
        "close": df["c"].astype(float),
        "volume": df["v"].astype(float),
        "trades": df["n"].astype(int),
    }).drop_duplicates("time").sort_values("time").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def fetch_symbol(coin: str, days: float, interval: str, out_dir: Path) -> dict:
    """Fetch all four datasets for one coin from both venues; write CSVs."""
    start = _days_ago_ms(days)
    binance_sym = f"{coin}USDT"
    datasets = {
        f"{coin}_binance_funding": norm_binance_funding(binance_funding(binance_sym, start)),
        f"{coin}_binance_klines_{interval}": norm_binance_klines(binance_klines(binance_sym, interval, start)),
        f"{coin}_hl_funding": norm_hl_funding(hl_funding(coin, start)),
        f"{coin}_hl_candles_{interval}": norm_hl_candles(hl_candles(coin, interval, start)),
    }
    counts = {}
    for name, df in datasets.items():
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        counts[name] = len(df)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch public crypto-perp funding + OHLCV data.")
    ap.add_argument("--symbols", nargs="+", default=["BTC", "ETH"], help="coins, e.g. BTC ETH SOL")
    ap.add_argument("--days", type=float, default=365, help="lookback window in days")
    ap.add_argument("--interval", default="1h", help="OHLCV interval (1h, 4h, 1d, ...)")
    ap.add_argument("--out", default="data", help="output directory")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "params": vars(args),
        "row_counts": {},
    }
    for coin in args.symbols:
        print(f"[fetch] {coin} ... ", end="", flush=True)
        counts = fetch_symbol(coin, args.days, args.interval, out_dir)
        manifest["row_counts"][coin] = counts
        print(", ".join(f"{k.split('_', 1)[1]}={v}" for k, v in counts.items()))

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[fetch] done -> {out_dir.resolve()} (see manifest.json)")


if __name__ == "__main__":
    main()
