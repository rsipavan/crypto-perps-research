"""book_anatomy.py - THE DECISIVE TEST. Every price/structure/trade-flow signal at a sweep
is symmetric (the event is an efficient random walk in direction). The passive BOOK is the
one orthogonal source left: resting bid/ask size is intent that has NOT yet printed as price
or trades. If the book is also symmetric, the event is fully efficient. If it is asymmetric,
that is the edge price could not see.

On the L1 top-of-book data (best bid/ask qty + spread), at each no-lookahead sweep we ask:
  1. SANITY    - is this coin/window the same symmetric event (win-rate, fwd shape)?
  2. SEPARATE  - does any book feature KNOWN AT the sweep (signed imbalance, passive size on the
                 swept side vs baseline, spread) separate eventual reverts from continues? (Cohen's d)
  3. PRECEDE   - the book PATH around the sweep, split by eventual outcome: does passive size /
                 imbalance diverge BEFORE price resolves (the absorption signature)?

No lookahead for the features (book at/strictly before the sweep bar); the path and outcome
look forward only to UNDERSTAND, not to trade.

    python -m perps_research.book_anatomy --coin SOL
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
VOL_N = 96
HOR = [1, 2, 4, 8, 12, 24]
REF = 8
OFF = [-3, -2, -1, 0, 1]      # book-path offsets around the sweep bar


def load_bars(coin: str, data_dir: str) -> pd.DataFrame:
    p = Path(data_dir) / "l1" / f"{coin}_l1_1m.csv"
    if not p.exists():
        return pd.DataFrame()
    f = pd.read_csv(p, parse_dates=["time"]).set_index("time").sort_index()
    r = f.resample(f"{BARMIN}min")
    b = pd.DataFrame({
        "open": r["open"].first(), "high": r["high"].max(), "low": r["low"].min(),
        "close": r["close"].last(), "bidq": r["bidq"].mean(), "askq": r["askq"].mean(),
        "spread": r["spread"].mean()}).dropna().reset_index()
    lr = np.log(b["close"]).diff()
    b["atr_px_prev"] = (b["close"] * lr.abs().rolling(ATR_N, min_periods=ATR_N // 2).mean()).shift(1)
    b["imb"] = (b["askq"] - b["bidq"]) / (b["askq"] + b["bidq"])      # + = ask-heavy
    b["ask_base"] = b["askq"].rolling(VOL_N, min_periods=VOL_N // 2).mean().shift(1)
    b["bid_base"] = b["bidq"].rolling(VOL_N, min_periods=VOL_N // 2).mean().shift(1)
    b["spr_base"] = b["spread"].rolling(VOL_N, min_periods=VOL_N // 2).mean().shift(1)
    b["t"] = b["time"]
    return b


def collect(b: pd.DataFrame) -> pd.DataFrame:
    high = b["high"].to_numpy(); low = b["low"].to_numpy(); close = b["close"].to_numpy()
    atrp = b["atr_px_prev"].to_numpy()
    imb = b["imb"].to_numpy(); askq = b["askq"].to_numpy(); bidq = b["bidq"].to_numpy()
    askb = b["ask_base"].to_numpy(); bidb = b["bid_base"].to_numpy()
    spread = b["spread"].to_numpy(); sprb = b["spr_base"].to_numpy()
    n = len(b)
    zz = ZigZag(); active_res = active_sup = None; seen = 0
    rows = []
    for i, bar in enumerate(b.to_dict("records")):
        a = atrp[i]; thr = ZZK * a if (a == a and a > 0) else np.inf
        zz.feed(bar, thr)
        while seen < len(zz.confirmed):
            p = zz.confirmed[seen]; seen += 1
            if p["side"] == "HIGH": active_res = p["price"]
            else: active_sup = p["price"]
        if not (a == a and a > 0) or i < VOL_N or i + max(HOR) >= n or i + min(OFF) < 0:
            continue
        for side, lvl, hit in (("HIGH", active_res, active_res is not None and high[i] > active_res),
                               ("LOW", active_sup, active_sup is not None and low[i] < active_sup)):
            if not hit:
                continue
            sgn = -1.0 if side == "HIGH" else 1.0
            sib = imb[i] if side == "HIGH" else -imb[i]               # + = supports reversal
            rel_pass = (askq[i] / askb[i]) if side == "HIGH" else (bidq[i] / bidb[i])
            rel_spr = spread[i] / sprb[i] if sprb[i] and sprb[i] > 0 else np.nan
            rec = dict(side=side, sig_imb=sib, rel_pass=rel_pass, rel_spr=rel_spr)
            for o in OFF:                                            # signed-imbalance path
                rec[f"imb{o}"] = (imb[i + o] if side == "HIGH" else -imb[i + o])
                rec[f"pass{o}"] = ((askq[i + o] / askb[i]) if side == "HIGH"
                                   else (bidq[i + o] / bidb[i]))
            for h in HOR:
                rec[f"r{h}"] = sgn * np.log(close[i + h] / close[i]) * 1e4
            rec["win"] = rec[f"r{REF}"] > 0
            rows.append(rec)
            if side == "HIGH": active_res = None
            else: active_sup = None
    return pd.DataFrame(rows)


FEATS = ["sig_imb", "rel_pass", "rel_spr"]


def cohen(w, l):
    w = w.dropna(); l = l.dropna()
    if len(w) < 20 or len(l) < 20:
        return np.nan
    pooled = np.sqrt((w.var() + l.var()) / 2)
    return (w.mean() - l.mean()) / pooled if pooled > 0 else np.nan


def describe(df: pd.DataFrame, coin: str):
    if df.empty:
        print(f"\n{coin}: no sweeps"); return
    n = len(df)
    print(f"\n{'='*90}\n{coin} (L1 book): {n} sweeps | reversal-win @ {REF*BARMIN}min = {df['win'].mean():.0%}")
    print("  1. SANITY fwd shape (revert bps)  p25/50/75:  " + "  ".join(
        f"{h*BARMIN}m {np.nanpercentile(df[f'r{h}'],25):.0f}/{np.nanpercentile(df[f'r{h}'],50):.0f}/"
        f"{np.nanpercentile(df[f'r{h}'],75):.0f}" for h in (2, 8, 24)))
    win = df[df["win"]]; los = df[~df["win"]]
    print("  2. SEPARATE (book known AT sweep)   win_mean  lose_mean   sep(d)")
    for f in FEATS:
        print(f"       {f:<10}{win[f].mean():>11.3f}{los[f].mean():>11.3f}{cohen(win[f], los[f]):>9.2f}")
    print(f"  3. PRECEDE  book path around sweep (offset -3..+1):  bars {OFF}")
    print("       signed-imbalance  WIN : " + " ".join(f"{win[f'imb{o}'].mean():+.3f}" for o in OFF))
    print("       signed-imbalance  LOSE: " + " ".join(f"{los[f'imb{o}'].mean():+.3f}" for o in OFF))
    print("       swept-side rel-pass WIN : " + " ".join(f"{win[f'pass{o}'].mean():.2f}" for o in OFF))
    print("       swept-side rel-pass LOSE: " + " ".join(f"{los[f'pass{o}'].mean():.2f}" for o in OFF))


def main():
    ap = argparse.ArgumentParser(description="Decisive L1-book anatomy at sweeps.")
    ap.add_argument("--coin", default="SOL")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    print("BOOK ANATOMY @ sweeps - does the PASSIVE book separate reverts from continues, "
          "and does it move BEFORE price? (|d|>=0.2 = signal)")
    b = load_bars(args.coin, args.data)
    if b.empty:
        print(f"{args.coin}: no L1 data"); return
    describe(collect(b), args.coin)


if __name__ == "__main__":
    main()
