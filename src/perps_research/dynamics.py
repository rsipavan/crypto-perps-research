"""dynamics.py - OBSERVATIONAL study of liquidity-sweep (manipulation) dynamics.

No strategy, no fixed config, no assumed thresholds. We watch what actually happens when
price takes out a prior swing level (resting liquidity), and let the data describe the
mechanism:

  - PENETRATION: how far beyond the level (in ATR) did price reach?
  - RECLAIM: did it close back inside, and how fast (bars)?  (fast reclaim = the
    "manipulation"/stop-run signature; never reclaimed = genuine breakout = "distribution")
  - FORWARD PATH: the reversal return after the takeout, across horizons.

The question the data answers: does reclaim-speed and/or penetration SEPARATE reversals
(manipulation) from continuations (distribution)? If so, the adaptive rule emerges from the
buckets rather than being assumed.

No lookahead: swing levels come from the streaming zigzag (prior-bar ATR threshold),
takeouts are detected bar-by-bar, forward paths are the measured outcome.

    python -m perps_research.dynamics --coins BTC ETH SOL DOGE AVAX LINK ADA XRP
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .structure import ZigZag, build

ZZK = 3.0                     # swing-structure threshold (ATR units) - defines the liquidity levels
RECLAIM_K = 16                # bars (~4h) to look for a reclaim
HOR = [1, 2, 3, 4, 6, 8, 12, 16, 24]   # forward horizons (bars); 15m..6h


def collect(coin: str, data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    k = build(coin, data_dir)
    if k.empty:
        return pd.DataFrame(), k
    high = k["high"].to_numpy(); low = k["low"].to_numpy(); close = k["close"].to_numpy()
    atrp = k["atr_px_prev"].to_numpy(); t = k["time"]
    n = len(k)

    zz = ZigZag()
    active_res = active_sup = None
    seen = 0
    rows = []
    for i, b in enumerate(k.to_dict("records")):
        a = atrp[i]
        thr = ZZK * a if (a == a and a > 0) else np.inf   # a==a: not NaN
        zz.feed(b, thr)
        while seen < len(zz.confirmed):                   # newly confirmed pivots -> update liquidity
            p = zz.confirmed[seen]; seen += 1
            if p["side"] == "HIGH": active_res = p["price"]
            else: active_sup = p["price"]
        if not (a == a and a > 0) or i + max(HOR) >= n:
            continue
        for side, lvl, taken in (("HIGH", active_res, active_res is not None and high[i] > active_res),
                                 ("LOW", active_sup, active_sup is not None and low[i] < active_sup)):
            if not taken:
                continue
            pen = (high[i] - lvl) / a if side == "HIGH" else (lvl - low[i]) / a
            reclaim = np.nan
            for kk in range(1, RECLAIM_K + 1):
                inside = close[i + kk] < lvl if side == "HIGH" else close[i + kk] > lvl
                if inside:
                    reclaim = kk; break
            rec = dict(coin=coin, side=side, i=i, t=t.iloc[i], pen_atr=pen,
                       reclaim=reclaim, reclaimed=not np.isnan(reclaim))
            for h in HOR:
                fl = np.log(close[i + h] / close[i])
                rec[f"rev{h}"] = (-fl if side == "HIGH" else fl) * 1e4   # reversal return, bps
            rows.append(rec)
            if side == "HIGH": active_res = None
            else: active_sup = None
    return pd.DataFrame(rows), k


def _path(df: pd.DataFrame, label: str):
    if len(df) < 20:
        print(f"    {label:<24} n={len(df):>4}  (few)"); return
    means = [df[f"rev{h}"].mean() for h in HOR]
    print(f"    {label:<24} n={len(df):>4}  " + " ".join(f"{m:+5.0f}" for m in means))


def characterize(df: pd.DataFrame, coin: str):
    if df.empty:
        print(f"\n{coin}: no takeouts"); return
    rr = df["reclaimed"].mean()
    print(f"\n{'='*104}\n{coin}: {len(df)} liquidity takeouts | reclaim-rate(<= {RECLAIM_K}b)={rr:.0%} | "
          f"median penetration={df['pen_atr'].median():.2f} ATR | median reclaim={df['reclaim'].median():.0f} bars")
    print(f"    reversal-return path (bps), horizons {','.join(map(str,HOR))} bars (15m..6h):")
    _path(df, "ALL takeouts")
    print("  by RECLAIM speed:")
    _path(df[df["reclaim"] <= 2], "fast reclaim (<=2b)")
    _path(df[(df["reclaim"] >= 3) & (df["reclaim"] <= 6)], "med reclaim (3-6b)")
    _path(df[df["reclaim"] >= 7], "slow reclaim (7-16b)")
    _path(df[~df["reclaimed"]], "never reclaimed")
    print("  by PENETRATION depth:")
    med = df["pen_atr"].median()
    _path(df[df["pen_atr"] < med], "shallow (<median)")
    _path(df[df["pen_atr"] >= med], "deep (>=median)")
    print("  fast-reclaim x deep (the 'manipulation' candidate):")
    _path(df[(df["reclaim"] <= 2) & (df["pen_atr"] >= med)], "fast & deep")
    _path(df[(~df["reclaimed"]) & (df["pen_atr"] >= med)], "never-reclaim & deep")


def main():
    ap = argparse.ArgumentParser(description="Liquidity-sweep (manipulation) dynamics.")
    ap.add_argument("--coins", nargs="+",
                    default=["BTC", "ETH", "SOL", "DOGE", "AVAX", "LINK", "ADA", "XRP"])
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    print("DYNAMICS of liquidity takeouts. reversal-return > 0 => price reverses after the "
          "sweep (manipulation); < 0 => price continues through (breakout/distribution). "
          "Looking for what SEPARATES the two.")
    for coin in args.coins:
        df, _ = collect(coin, args.data)
        characterize(df, coin)


if __name__ == "__main__":
    main()
