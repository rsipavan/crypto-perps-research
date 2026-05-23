"""mechanism.py - reverse-engineer the structural-break reversion mechanism in crypto
perps, properly. NOT a strategy/backtest: an event study of what actually happens after
a structural break, to test the PREMISE before building anything.

Questions (per the discipline: right spots, don't pool, RE the mechanism, verify premise):
  1. TIMESCALE - the post-break fade-return PATH across horizons (15m -> 8h). Is there a
     window where reversion is real, and does it decay (resolve fast, or persist)?
  2. CONTEXT - does it depend on with-trend vs counter-trend breaks, and on break SIZE?
     Look at the clean/large spots.
  3. PER COIN, never pooled - is anything consistent across coins, or coin-by-coin noise?
  4. CONCRETE instances - actually look at a few large breaks bar-by-bar.

No lookahead: breaks from the streaming detector (prior-bar ATR threshold); forward paths
are the outcome being measured.

    python -m perps_research.mechanism --coins BTC ETH SOL DOGE AVAX
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .structure import build, detect

HORIZONS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]   # bars (15m): 15m .. 8h
TREND_SMA = 96                                   # ~24h trend reference


def study(coin: str, data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    k = build(coin, data_dir)
    if k.empty:
        return pd.DataFrame(), k
    k["sma"] = k["close"].rolling(TREND_SMA, min_periods=TREND_SMA // 2).mean()
    close = k["close"].to_numpy()
    sma = k["sma"].to_numpy()
    atrp = k["atr_px_prev"].to_numpy()
    n = len(k)
    rows = []
    for b in detect(k):
        i = b["i"]
        if i + max(HORIZONS) >= n or np.isnan(sma[i]) or not (atrp[i] > 0):
            continue
        bull = b["kind"] == "BULL_BREAK"
        trend_up = close[i] > sma[i]
        with_trend = (bull and trend_up) or ((not bull) and (not trend_up))
        extent = ((b["sig_high"] - b["anchor"]) if bull else (b["anchor"] - b["sig_low"])) / atrp[i]
        rec = dict(coin=coin, i=i, t=b["t"], bull=bull, with_trend=with_trend, extent_atr=extent)
        for h in HORIZONS:
            fl = np.log(close[i + h] / close[i])
            rec[f"f{h}"] = (-fl if bull else fl) * 1e4   # fade return, bps
        rows.append(rec)
    return pd.DataFrame(rows), k


def _path(df: pd.DataFrame, label: str):
    if df.empty or len(df) < 10:
        print(f"  {label:<22} n={len(df):>4}  (too few)")
        return
    means = [df[f"f{h}"].mean() for h in HORIZONS]
    print(f"  {label:<22} n={len(df):>4}  " + " ".join(f"{m:+5.0f}" for m in means))


def characterize(df: pd.DataFrame, coin: str):
    if df.empty:
        print(f"\n{coin}: no breaks"); return
    med = df["extent_atr"].median()
    print(f"\n{'='*100}\n{coin}: {len(df)} clean breaks   "
          f"(fade-return path in bps; horizons = {','.join(str(h) for h in HORIZONS)} bars / "
          f"{HORIZONS[0]*15}m..{HORIZONS[-1]*15//60}h)")
    _path(df, "ALL breaks")
    _path(df[df["with_trend"]], "with-trend")
    _path(df[~df["with_trend"]], "counter-trend")
    _path(df[df["extent_atr"] >= med], "large breaks")
    _path(df[(~df["with_trend"]) & (df["extent_atr"] >= med)], "counter-trend + large")
    _path(df[(df["with_trend"]) & (df["extent_atr"] >= med)], "with-trend + large")


def show_examples(df: pd.DataFrame, k: pd.DataFrame, coin: str, n=2):
    """Print a couple of the largest counter-trend breaks bar-by-bar, to actually see it."""
    cand = df[~df["with_trend"]].nlargest(n, "extent_atr")
    for _, b in cand.iterrows():
        i = int(b["i"])
        print(f"\n  {coin} {'BULL' if b['bull'] else 'BEAR'} counter-trend break @ {b['t']} "
              f"(extent {b['extent_atr']:.1f} ATR, fade@1h={b['f4']:+.0f}bps, @4h={b['f16']:+.0f}bps):")
        win = k.iloc[i - 2:i + 7][["time", "open", "high", "low", "close"]]
        for _, r in win.iterrows():
            mark = "  <-- break" if r["time"] == b["t"] else ""
            print(f"      {r['time']}  O{r['open']:.4g} H{r['high']:.4g} L{r['low']:.4g} C{r['close']:.4g}{mark}")


def main():
    ap = argparse.ArgumentParser(description="Structural-break reversion mechanism study.")
    ap.add_argument("--coins", nargs="+", default=["BTC", "ETH", "SOL", "DOGE", "AVAX"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--examples", action="store_true", help="print bar-by-bar example breaks")
    args = ap.parse_args()

    print("MECHANISM: post-break fade-return PATH (bps). >0 = breaks revert (fade works); "
          "<0 = breaks continue (momentum). Look for a horizon where it's positive AND "
          "consistent across coins.")
    for coin in args.coins:
        df, k = study(coin, args.data)
        characterize(df, coin)
        if args.examples and not df.empty:
            show_examples(df, k, coin)


if __name__ == "__main__":
    main()
