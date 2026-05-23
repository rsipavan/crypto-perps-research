"""sweep_anatomy.py - OBSERVE the core behaviour of a liquidity sweep. No hypothesis,
no win/lose Cohen's d, no filter. We detect real (no-lookahead) sweeps and then just
describe what the data does, per coin (never pooled):

  1. What IS a sweep here  - penetration depth (ATR), reclaim base-rates, dwell time.
  2. Forward-return SHAPE   - full quantile fan (not a 52% win-rate), revert-signed, by horizon.
  3. Decomposition          - of reverts vs continuations: are their magnitudes symmetric
                              (=> efficient coin-flip) or asymmetric (=> exploitable structure)?
  4. Conditional medians    - revert-signed median return binned by penetration / prior-trend /
                              vol. Just the numbers per bin - let structure emerge or not.
  5. Timing                 - mean revert path for eventual winners vs losers: decided early or late?

Forward windows here are for UNDERSTANDING (we look at what happened), distinct from a
tradeable feature; the conditioning variables (trend, vol, penetration) are all known at the
sweep bar, so any structure they reveal would be actionable - but first we just look.

    python -m perps_research.sweep_anatomy --coins BTC SOL DOGE
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .structure import ZigZag

BARMIN = 5
ATR_N = 96
ZZK = 3.0
PATH = [1, 2, 3, 4, 6, 8, 12, 18, 24]   # forward bars (5m..2h)
KREC = 24                                # reclaim search window
REF = 8                                  # reference horizon (bars) ~ 40 min


def load_bars(coin: str, data_dir: str) -> pd.DataFrame:
    p = Path(data_dir) / "flow" / f"{coin}_flow_1m.csv"
    if not p.exists():
        return pd.DataFrame()
    f = pd.read_csv(p, parse_dates=["time"]).set_index("time").sort_index()
    r = f.resample(f"{BARMIN}min")
    b = pd.DataFrame({"open": r["open"].first(), "high": r["high"].max(),
                      "low": r["low"].min(), "close": r["close"].last()}).dropna().reset_index()
    lr = np.log(b["close"]).diff()
    b["atr_px_prev"] = (b["close"] * lr.abs().rolling(ATR_N, min_periods=ATR_N // 2).mean()).shift(1)
    b["t"] = b["time"]
    return b


def collect(b: pd.DataFrame) -> pd.DataFrame:
    high = b["high"].to_numpy(); low = b["low"].to_numpy(); close = b["close"].to_numpy()
    atrp = b["atr_px_prev"].to_numpy(); n = len(b)
    zz = ZigZag(); active_res = active_sup = None; seen = 0
    rows = []
    for i, bar in enumerate(b.to_dict("records")):
        a = atrp[i]; thr = ZZK * a if (a == a and a > 0) else np.inf
        zz.feed(bar, thr)
        while seen < len(zz.confirmed):
            p = zz.confirmed[seen]; seen += 1
            if p["side"] == "HIGH": active_res = p["price"]
            else: active_sup = p["price"]
        if not (a == a and a > 0) or i < ATR_N or i + max(PATH) >= n:
            continue
        for side, lvl, hit in (("HIGH", active_res, active_res is not None and high[i] > active_res),
                               ("LOW", active_sup, active_sup is not None and low[i] < active_sup)):
            if not hit:
                continue
            sgn = -1.0 if side == "HIGH" else 1.0           # revert-signed (>0 = price reverted)
            pen = (high[i] - lvl) / a if side == "HIGH" else (lvl - low[i]) / a
            trend = np.sign(close[i] - close[i - 3])         # prior 15-min drift (known at i)
            # reclaim: first forward bar that closes back inside the swept level
            recl = 0
            for h in range(1, KREC + 1):
                inside = (close[i + h] < lvl) if side == "HIGH" else (close[i + h] > lvl)
                if inside:
                    recl = h; break
            rec = dict(side=side, pen=pen, atr=a, trend=trend, reclaim_bar=recl)
            for h in PATH:
                rec[f"r{h}"] = sgn * np.log(close[i + h] / close[i]) * 1e4
            rows.append(rec)
            if side == "HIGH": active_res = None
            else: active_sup = None
    return pd.DataFrame(rows)


def q(s, p):
    return np.nanpercentile(s, p)


def describe(df: pd.DataFrame, coin: str):
    if df.empty:
        print(f"\n{coin}: none"); return
    n = len(df)
    print(f"\n{'='*92}\n{coin}: {n} sweeps  (HIGH {int((df['side']=='HIGH').sum())} / LOW {int((df['side']=='LOW').sum())})")

    # 1. what is a sweep
    pen = df["pen"]
    rec = df["reclaim_bar"]
    never = (rec == 0).mean()
    recl_bars = rec[rec > 0]
    print("  1. ANATOMY  penetration(ATR) p25/50/75 = "
          f"{q(pen,25):.2f}/{q(pen,50):.2f}/{q(pen,75):.2f}  | "
          f"reclaim within 1/2/4/8 bars = {(rec.between(1,1)).mean():.0%}/"
          f"{(rec.between(1,2)&(rec>0)).mean():.0%}/{(rec.between(1,4)&(rec>0)).mean():.0%}/"
          f"{(rec.between(1,8)&(rec>0)).mean():.0%}  | never(24) = {never:.0%}  | "
          f"median bars-to-reclaim = {q(recl_bars,50):.0f}")

    # 2. forward-return shape (revert-signed), quantile fan
    fwd_hs = sorted({PATH[1], REF, PATH[-1]})
    print("  2. FWD SHAPE (revert-signed bps)   p10    p25    p50    p75    p90     mean")
    for h in fwd_hs:
        s = df[f"r{h}"]
        print(f"       h={h*BARMIN:>4}m           {q(s,10):>6.0f} {q(s,25):>6.0f} {q(s,50):>6.0f} "
              f"{q(s,75):>6.0f} {q(s,90):>6.0f}  {s.mean():>7.1f}")

    # 3. decomposition: revert vs continue magnitudes at the reference horizon
    r8 = df[f"r{REF}"]
    up = r8[r8 > 0]; dn = r8[r8 < 0]
    print(f"  3. DECOMP @{REF*BARMIN}m  reverted {len(up)/n:.0%} (median +{up.median():.0f}bps)  vs  "
          f"continued {len(dn)/n:.0%} (median {dn.median():.0f}bps)  -> "
          f"{'SYMMETRIC (coin-flip)' if abs(up.median()+dn.median())<6 else 'ASYMMETRIC'}")

    # 4. conditional median r8 by penetration tercile / trend / vol tercile
    df = df.copy()
    df["penT"] = pd.qcut(df["pen"], 3, labels=["shallow", "mid", "deep"], duplicates="drop")
    df["volT"] = pd.qcut(df["atr"], 3, labels=["lowvol", "midvol", "hivol"], duplicates="drop")
    rcol = f"r{REF}"
    print(f"  4. CONDITIONAL median {rcol} (bps) [n]")
    print("       penetration: " + "  ".join(
        f"{k}={g[rcol].median():+.0f}[{len(g)}]" for k, g in df.groupby("penT", observed=True)))
    print("       prior-trend: " + "  ".join(
        f"{'with' if k>0 else 'against' if k<0 else 'flat'}={g[rcol].median():+.0f}[{len(g)}]"
        for k, g in df.groupby("trend", observed=True)))
    print("       volatility : " + "  ".join(
        f"{k}={g[rcol].median():+.0f}[{len(g)}]" for k, g in df.groupby("volT", observed=True)))

    # 5. timing: mean revert path winners vs losers (split at the reference horizon)
    win = df[df[rcol] > 0]; los = df[df[rcol] <= 0]
    print("  5. TIMING mean revert-path (bps) by horizon:  " + " ".join(f"{h*BARMIN}m" for h in PATH))
    print("       eventual WIN : " + " ".join(f"{win[f'r{h}'].mean():+5.0f}" for h in PATH))
    print("       eventual LOSE: " + " ".join(f"{los[f'r{h}'].mean():+5.0f}" for h in PATH))


def main():
    ap = argparse.ArgumentParser(description="Observe the core behaviour of liquidity sweeps.")
    ap.add_argument("--coins", nargs="+", default=["BTC", "SOL", "DOGE"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--barmin", type=int, default=5, help="bar size in minutes")
    ap.add_argument("--atrn", type=int, default=96)
    ap.add_argument("--zzk", type=float, default=3.0)
    args = ap.parse_args()
    global BARMIN, ATR_N, ZZK, PATH, KREC, REF
    BARMIN, ATR_N, ZZK = args.barmin, args.atrn, args.zzk
    if BARMIN < 5:                                   # fine-grained: minutes
        PATH = [1, 2, 3, 5, 8, 12, 16, 24, 40]; KREC = 40; REF = 40
    else:
        PATH = [1, 2, 3, 4, 6, 8, 12, 18, 24]; KREC = 24; REF = 8
    print(f"SWEEP ANATOMY @ {BARMIN}min bars - describing what sweeps DO "
          "(per coin, no pooling, no hypothesis).")
    for coin in args.coins:
        b = load_bars(coin, args.data)
        if b.empty:
            print(f"\n{coin}: no data"); continue
        describe(collect(b), coin)


if __name__ == "__main__":
    main()
