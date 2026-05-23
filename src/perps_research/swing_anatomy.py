"""swing_anatomy.py - give the research a SHAPE: characterize the market's actual SWINGS
(the legs between confirmed ZigZag pivots), per coin, observationally. Before fading
structural breaks we need to know what the swing structure even looks like:

  A. SIZE      - how big are legs (ATR units & %), up vs down (asymmetry?).
  B. DURATION  - how long do legs run (minutes), and how fast (ATR/bar).
  C. RETRACE   - each leg / the prior opposite leg: does the market OVERSHOOT the prior
                 pivot (>1 = HH/LL extension) or FALL SHORT (<1 = LH/HL failure)? This is
                 the structural property the fade lives or dies on.
  D. STRUCTURE - HH/LH/HL/LL composition + trend persistence (does an HH beget an HH?).
  E. CLUSTERING- is leg size autocorrelated (vol clustering) or mean-reverting?
  F. LAG       - how many bars AFTER the pivot does the ZigZag confirm it (tradability).

Observational (we look at realized swings to understand structure). The ZigZag is causal;
confirmation lag is reported so we know what was knowable in real time.

    python -m perps_research.swing_anatomy --coins BTC SOL DOGE --barmin 5 --zzk 3.0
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


def load_bars(coin: str, data_dir: str) -> pd.DataFrame:
    p = Path(data_dir) / "flow" / f"{coin}_flow_1m.csv"
    if not p.exists():
        return pd.DataFrame()
    f = pd.read_csv(p, parse_dates=["time"]).set_index("time").sort_index()
    r = f.resample(f"{BARMIN}min")
    b = pd.DataFrame({"open": r["open"].first(), "high": r["high"].max(),
                      "low": r["low"].min(), "close": r["close"].last()}).dropna().reset_index()
    lr = np.log(b["close"]).diff()
    b["atr_px"] = b["close"] * lr.abs().rolling(ATR_N, min_periods=ATR_N // 2).mean()
    b["atr_px_prev"] = b["atr_px"].shift(1)
    b["t"] = b["time"]
    return b


def swings(b: pd.DataFrame) -> pd.DataFrame:
    idx = {t: i for i, t in enumerate(b["t"])}
    atrpx = b["atr_px"].to_numpy()
    zz = ZigZag()
    for i, bar in enumerate(b.to_dict("records")):
        a = b["atr_px_prev"].iat[i]
        zz.feed(bar, ZZK * a if (a == a and a > 0) else np.inf)
    piv = zz.confirmed
    rows = []
    prev_size = None
    for n in range(1, len(piv)):
        s, e = piv[n - 1], piv[n]
        i0, i1 = idx.get(s["t"]), idx.get(e["t"])
        if i0 is None or i1 is None or i1 <= i0:
            continue
        a = atrpx[i0]
        if not (a == a and a > 0):
            prev_size = None; continue
        size_px = abs(e["price"] - s["price"])
        size_atr = size_px / a
        up = e["side"] == "HIGH"
        conf_i = idx.get(e["confirmation_t"], i1)
        rows.append(dict(
            up=up, size_atr=size_atr, size_pct=100 * size_px / s["price"],
            dur_bars=i1 - i0, label=e["label"],
            retrace=(size_px_to(prev_size, size_px)),
            conf_lag=max(0, conf_i - i1)))
        prev_size = size_px
    return pd.DataFrame(rows)


def size_px_to(prev_size, size_px):
    return np.nan if not prev_size else size_px / prev_size


def q(s, p):
    return np.nanpercentile(s.dropna(), p) if len(s.dropna()) else np.nan


def describe(df: pd.DataFrame, coin: str):
    if df.empty or len(df) < 20:
        print(f"\n{coin}: too few swings"); return
    n = len(df); up = df[df["up"]]; dn = df[~df["up"]]
    print(f"\n{'='*92}\n{coin}: {n} swings ({len(up)} up / {len(dn)} down)")

    print("  A. SIZE (ATR)        p10  p25  p50  p75  p90   mean   |  median %move")
    for name, g in (("up  ", up), ("down", dn)):
        s = g["size_atr"]
        print(f"     {name}            {q(s,10):4.1f} {q(s,25):4.1f} {q(s,50):4.1f} {q(s,75):4.1f} "
              f"{q(s,90):4.1f} {s.mean():6.1f}   |  {q(g['size_pct'],50):.2f}%")

    d = df["dur_bars"]
    print(f"  B. DURATION (min)    p25/50/75 = {q(d,25)*BARMIN:.0f}/{q(d,50)*BARMIN:.0f}/"
          f"{q(d,75)*BARMIN:.0f}   | speed med = {q(df['size_atr']/df['dur_bars'],50):.2f} ATR/bar")

    r = df["retrace"].dropna()
    over = (r > 1).mean()
    print(f"  C. RETRACE (leg/prev) p25/50/75 = {q(r,25):.2f}/{q(r,50):.2f}/{q(r,75):.2f}  | "
          f"overshoot prior pivot (>1) = {over:.0%}  fall short (<1) = {1-over:.0%}")

    lab = df["label"].value_counts(normalize=True)
    upHH = (up["label"] == "HH").mean(); dnLL = (dn["label"] == "LL").mean()
    print(f"  D. STRUCTURE  HH {lab.get('HH',0):.0%} LH {lab.get('LH',0):.0%} "
          f"HL {lab.get('HL',0):.0%} LL {lab.get('LL',0):.0%}  | "
          f"up-leg makes HH {upHH:.0%}, down-leg makes LL {dnLL:.0%}")
    # trend persistence: P(next high is HH | this high was HH) vs base rate of HH among highs
    highs = df[df["up"]]["label"].to_numpy()
    if len(highs) > 10:
        base = (highs == "HH").mean()
        after_hh = [highs[k + 1] == "HH" for k in range(len(highs) - 1) if highs[k] == "HH"]
        pers = np.mean(after_hh) if after_hh else np.nan
        print(f"     trend persistence: P(HH)={base:.0%}  P(HH | prev HH)={pers:.0%}  "
              f"-> {'persists' if pers>base+0.05 else 'no memory' if abs(pers-base)<=0.05 else 'mean-reverts'}")

    s = df["size_atr"].to_numpy()
    ac = np.corrcoef(s[:-1], s[1:])[0, 1] if len(s) > 5 else np.nan
    print(f"  E. SIZE CLUSTERING  corr(size_n, size_n+1) = {ac:+.2f}  "
          f"-> {'clusters' if ac>0.1 else 'mean-reverts' if ac<-0.1 else 'independent'}")

    cl = df["conf_lag"]
    print(f"  F. CONFIRM LAG (bars after pivot) p50/p90 = {q(cl,50):.0f}/{q(cl,90):.0f}  "
          f"(= {q(cl,50)*BARMIN:.0f}/{q(cl,90)*BARMIN:.0f} min before the pivot is known)")


def main():
    ap = argparse.ArgumentParser(description="Characterize market swing structure (observational).")
    ap.add_argument("--coins", nargs="+", default=["BTC", "SOL", "DOGE"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--barmin", type=int, default=5)
    ap.add_argument("--zzk", type=float, default=3.0)
    args = ap.parse_args()
    global BARMIN, ZZK
    BARMIN, ZZK = args.barmin, args.zzk
    print(f"SWING ANATOMY @ {BARMIN}min, zigzag {ZZK}*ATR - the shape of market swings (per coin).")
    for coin in args.coins:
        b = load_bars(coin, args.data)
        if b.empty:
            print(f"\n{coin}: no data"); continue
        describe(swings(b), coin)


if __name__ == "__main__":
    main()
