"""swing_regime.py - the one real regularity in the swing structure is volatility
clustering (leg-size autocorr ~+0.12). Direction is a memoryless random walk; magnitude
is NOT. This characterizes the magnitude structure observationally, per coin:

  1. ACF        - autocorrelation of leg size (raw % and ATR-normalized) over lags: how
                  many swings does the clustering persist?
  2. REGIME RUNS- run-lengths of above/below-trailing-median legs vs the random (geometric)
                  baseline: are there real compression/expansion PHASES (AMD) or just noise?
  3. COMP->EXP  - prior-3-leg size -> next leg size: does compression persist, mean-revert,
                  or resolve into expansion?

Observational. Builds directly on swing_anatomy (same swings, same scale).

    python -m perps_research.swing_regime --coins BTC SOL DOGE --barmin 5 --zzk 3.0
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import swing_anatomy as sa


def acf(x: np.ndarray, lags) -> list[float]:
    x = np.asarray(x, float); x = x[~np.isnan(x)]; x = x - x.mean()
    out = []
    for L in lags:
        out.append(np.corrcoef(x[:-L], x[L:])[0, 1] if len(x) > L + 5 else np.nan)
    return out


def run_lengths(sign: np.ndarray) -> list[int]:
    rl = []; c = 1
    for k in range(1, len(sign)):
        if sign[k] == sign[k - 1]:
            c += 1
        else:
            rl.append(c); c = 1
    rl.append(c)
    return rl


def analyze(df: pd.DataFrame, coin: str):
    if df.empty or len(df) < 60:
        print(f"\n{coin}: too few swings"); return
    print(f"\n{'='*92}\n{coin}: {len(df)} swings")
    lags = [1, 2, 3, 5, 8]
    a_pct = acf(df["size_pct"].to_numpy(), lags)
    a_atr = acf(df["size_atr"].to_numpy(), lags)
    print("  1. ACF leg-size      lag:  " + "   ".join(f"{L}" for L in lags))
    print("       raw %move           " + "  ".join(f"{v:+.2f}" for v in a_pct))
    print("       ATR-normalized      " + "  ".join(f"{v:+.2f}" for v in a_atr))

    s = df["size_pct"].to_numpy()
    med = pd.Series(s).rolling(10, min_periods=5).median().to_numpy()
    ok = ~np.isnan(med)
    sign = np.where(s[ok] > med[ok], 1, -1)
    rl = run_lengths(sign)
    big_runs = run_lengths(np.where(s[ok] > med[ok], 1, 0))  # placeholder; use rl below
    print(f"  2. REGIME RUNS  mean run-length = {np.mean(rl):.2f}  p90 = {np.percentile(rl,90):.0f}  "
          f"(random/independent baseline = 2.0)  -> "
          f"{'real phases' if np.mean(rl) > 2.3 else 'near-random'}")

    trail = pd.Series(s).shift(1).rolling(3).median()
    cur = pd.Series(s)
    g = pd.DataFrame({"trail": trail, "cur": cur}).dropna()
    try:
        g["bin"] = pd.qcut(g["trail"], 3, labels=["compress", "mid", "expand"], duplicates="drop")
        print("  3. COMP->EXP  next-leg median %move by prior-3-leg size:  " + "  ".join(
            f"{k}={grp['cur'].median():.2f}%[{len(grp)}]" for k, grp in g.groupby("bin", observed=True)))
    except ValueError:
        print("  3. COMP->EXP  (insufficient spread)")


def main():
    ap = argparse.ArgumentParser(description="Swing magnitude / volatility-clustering structure.")
    ap.add_argument("--coins", nargs="+", default=["BTC", "SOL", "DOGE"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--barmin", type=int, default=5)
    ap.add_argument("--zzk", type=float, default=3.0)
    args = ap.parse_args()
    sa.BARMIN, sa.ZZK = args.barmin, args.zzk
    print(f"SWING MAGNITUDE STRUCTURE @ {args.barmin}min, zigzag {args.zzk}*ATR (per coin).")
    for coin in args.coins:
        b = sa.load_bars(coin, args.data)
        if b.empty:
            print(f"\n{coin}: no data"); continue
        analyze(sa.swings(b), coin)


if __name__ == "__main__":
    main()
