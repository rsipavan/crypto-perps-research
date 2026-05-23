"""sweet_spot.py - the pooled sweep is symmetric, but pooling hides local edges. This
hunts the SWEET SPOT: a corner of (no-lookahead) condition-space where the reversal rate
deviates most from 50% - and, critically, checks whether that corner HOLDS out-of-sample.

Method (interpretable, not a black box):
  - features known AT the sweep: penetration, short/long trend, run-up, volatility level,
    aggressor imbalance, big-print imbalance, impulse-into-break, time-of-day.
  - split each coin by time (first 60% train / last 40% test). Discretize features on TRAIN
    edges only. Search 1-way and 2-way cells on pooled TRAIN for max |reversal_rate - base|.
  - re-evaluate the SAME cell on pooled TEST and per coin. A real sweet spot keeps its sign
    and deviation on unseen data; an overfit corner collapses to ~base. Also report mean
    revert-return (bps) per cell - asymmetry is what smart implementation would exploit.

    python -m perps_research.sweet_spot --coins BTC SOL DOGE
"""
from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import pandas as pd

from .flow_research import load_bars
from .structure import ZigZag

ZZK = 3.0
ATR_N = 96
REF = 8
HOR_MAX = 24
CONT = ["pen", "trend_l", "runup", "vol", "rel_vol", "sig_imb", "big_imb", "impulse"]
CAT = ["trend_s", "hourb"]
MIN_TR = 40
MIN_TE = 25


def collect(b: pd.DataFrame, coin: str) -> pd.DataFrame:
    high = b["high"].to_numpy(); low = b["low"].to_numpy(); close = b["close"].to_numpy()
    atrp = b["atr_px_prev"].to_numpy(); atrl = b["atr_logret"].to_numpy()
    imb = b["imb"].to_numpy(); bigimb = b["big_imb"].to_numpy(); relv = b["rel_vol"].to_numpy()
    t = b["t"].tolist(); n = len(b)
    zz = ZigZag(); active_res = active_sup = None; seen = 0
    rows = []
    for i, bar in enumerate(b.to_dict("records")):
        a = atrp[i]; thr = ZZK * a if (a == a and a > 0) else np.inf
        zz.feed(bar, thr)
        while seen < len(zz.confirmed):
            p = zz.confirmed[seen]; seen += 1
            if p["side"] == "HIGH": active_res = p["price"]
            else: active_sup = p["price"]
        if not (a == a and a > 0) or i < ATR_N or i + HOR_MAX >= n:
            continue
        for side, lvl, hit in (("HIGH", active_res, active_res is not None and high[i] > active_res),
                               ("LOW", active_sup, active_sup is not None and low[i] < active_sup)):
            if not hit:
                continue
            d = 1.0 if side == "HIGH" else -1.0
            sgn = -d
            if side == "HIGH":
                pen = (high[i] - lvl) / a
                impulse = (high[i] - active_sup) / a if active_sup is not None else np.nan
            else:
                pen = (lvl - low[i]) / a
                impulse = (active_res - low[i]) / a if active_res is not None else np.nan
            runup = (np.log(close[i] / close[i - 8]) / atrl[i]) * d if atrl[i] else np.nan
            rev = sgn * np.log(close[i + REF] / close[i]) * 1e4
            rows.append(dict(
                coin=coin, i=i,
                pen=pen, impulse=impulse, runup=runup,
                trend_l=(np.log(close[i] / close[i - 12]) * d * 1e4),     # signed 1h drift
                trend_s=("with" if (close[i] - close[i - 3]) * d > 0 else "against"),
                vol=a, rel_vol=relv[i],
                sig_imb=imb[i] * d, big_imb=bigimb[i] * d,
                hourb=str(int(t[i].hour) // 6),                            # 4 x 6h buckets
                rev=rev, win=rev > 0))
            if side == "HIGH": active_res = None
            else: active_sup = None
    return pd.DataFrame(rows)


def discretize(tr: pd.DataFrame, te: pd.DataFrame):
    binf = []
    for f in CONT:
        qs = tr[f].quantile([1 / 3, 2 / 3]).values
        if not (qs[0] < qs[1]):
            continue
        bins = [-np.inf, qs[0], qs[1], np.inf]
        for df in (tr, te):
            df[f + "_b"] = pd.cut(df[f], bins, labels=[f"{f}.lo", f"{f}.mid", f"{f}.hi"])
        binf.append(f + "_b")
    for f in CAT:
        for df in (tr, te):
            df[f + "_b"] = f + "." + df[f].astype(str)
        binf.append(f + "_b")
    return binf


def cells(tr, te, binf, base, twoway: bool):
    out = []
    combos = combinations(binf, 2) if twoway else [(f,) for f in binf]
    for cmb in combos:
        for key, g in tr.groupby(list(cmb), observed=True):
            if len(g) < MIN_TR:
                continue
            keyt = (key,) if not isinstance(key, tuple) else key
            mask = np.ones(len(te), bool)
            for f, k in zip(cmb, keyt):
                mask &= (te[f] == k).to_numpy()
            gt = te[mask]
            if len(gt) < MIN_TE:
                continue
            out.append(dict(
                cell=" & ".join(str(k) for k in keyt),
                ntr=len(g), tr_rate=g["win"].mean(),
                nte=len(gt), te_rate=gt["win"].mean(), te_rev=gt["rev"].mean(),
                dev=abs(g["win"].mean() - base)))
    return sorted(out, key=lambda r: r["dev"], reverse=True)


def show(rows, base, title):
    print(f"\n  {title} (base reversal-rate {base:.0%})")
    print(f"    {'cell':<34}{'tr n':>6}{'tr%':>6}{'te n':>6}{'te%':>6}{'te rev':>9}  holds?")
    for r in rows[:8]:
        sgn_tr = np.sign(r["tr_rate"] - base); sgn_te = np.sign(r["te_rate"] - base)
        holds = "yes" if (sgn_tr == sgn_te and abs(r["te_rate"] - base) >= 0.03) else "no"
        print(f"    {r['cell']:<34}{r['ntr']:>6}{r['tr_rate']:>6.0%}{r['nte']:>6}"
              f"{r['te_rate']:>6.0%}{r['te_rev']:>+8.0f}b  {holds}")


def main():
    ap = argparse.ArgumentParser(description="OOS-guarded sweet-spot hunt at sweeps.")
    ap.add_argument("--coins", nargs="+", default=["BTC", "SOL", "DOGE"])
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    print("SWEET-SPOT HUNT: find the condition-corner with reversal-rate furthest from 50% on "
          "TRAIN, then check it HOLDS on held-out TEST. Overfit corners collapse; real ones keep "
          "their sign+deviation. te rev = mean revert-return in the cell (asymmetry to exploit).")
    tr_all, te_all = [], []
    for coin in args.coins:
        b = load_bars(coin, args.data)
        if b.empty:
            print(f"{coin}: no data"); continue
        df = collect(b, coin)
        cut = int(len(df) * 0.6)
        tr_all.append(df.iloc[:cut]); te_all.append(df.iloc[cut:])
    if not tr_all:
        return
    tr = pd.concat(tr_all, ignore_index=True); te = pd.concat(te_all, ignore_index=True)
    base = tr["win"].mean()
    print(f"\nTRAIN sweeps {len(tr)} | TEST sweeps {len(te)} | pooled {args.coins}")
    binf = discretize(tr, te)
    show(cells(tr, te, binf, base, twoway=False), base, "TOP 1-WAY CELLS")
    show(cells(tr, te, binf, base, twoway=True), base, "TOP 2-WAY CELLS")


if __name__ == "__main__":
    main()
