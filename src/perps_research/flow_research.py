"""flow_research.py - does ORDER FLOW at a liquidity sweep separate manipulation
(reversal) from distribution (continuation) CONTEMPORANEOUSLY?

The S6 trap was that reclaim is only known after the fact. Order flow is visible AT the
sweep bar, so if a flow feature discriminates, it is actionable (enter at that bar's close,
no waiting). We test, per coin, whether any of these flow features (all known at the takeout
bar) separate reversal-wins from continuations:

  - imb        : aggressive buy-sell imbalance, signed by break direction (flow WITH the break)
  - big_imb    : large-print imbalance, signed by break direction (smart-money lean)
  - rel_vol    : volume burst vs trailing average (effort)
  - absorption : effort high but price rejected (rel_vol high AND close back inside the level)

No lookahead: swing levels + ATR threshold are prior-bar; flow features use only the takeout
bar; reversal returns are the measured outcome.

    python -m perps_research.flow_research --coins BTC SOL DOGE
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .structure import ZigZag

BARMIN = 5                 # resample flow to 5-min bars for sweep structure
ATR_N = 96                 # ~8h trailing ATR at 5-min
ZZK = 3.0                  # swing threshold (ATR units)
VOL_N = 96                 # trailing volume baseline
HOR = [1, 2, 4, 8, 12, 16, 24]   # forward horizons (5-min bars): 5m..2h
REF = 8                    # reference horizon (40min) for win/lose classification


def load_bars(coin: str, data_dir: str) -> pd.DataFrame:
    p = Path(data_dir) / "flow" / f"{coin}_flow_1m.csv"
    if not p.exists():
        return pd.DataFrame()
    f = pd.read_csv(p, parse_dates=["time"]).set_index("time").sort_index()
    r = f.resample(f"{BARMIN}min")
    b = pd.DataFrame({
        "open": r["open"].first(), "high": r["high"].max(), "low": r["low"].min(),
        "close": r["close"].last(), "buyvol": r["buyvol"].sum(), "sellvol": r["sellvol"].sum(),
        "bigbuy": r["bigbuy"].sum(), "bigsell": r["bigsell"].sum(), "ntr": r["ntr"].sum(),
    }).dropna().reset_index()
    lr = np.log(b["close"]).diff()
    b["atr_logret"] = lr.abs().rolling(ATR_N, min_periods=ATR_N // 2).mean()
    b["atr_px_prev"] = (b["close"] * b["atr_logret"]).shift(1)
    tot = b["buyvol"] + b["sellvol"]
    b["imb"] = (b["buyvol"] - b["sellvol"]) / tot.replace(0, np.nan)
    big = b["bigbuy"] + b["bigsell"]
    b["big_imb"] = (b["bigbuy"] - b["bigsell"]) / big.replace(0, np.nan)
    b["rel_vol"] = tot / tot.rolling(VOL_N, min_periods=VOL_N // 2).mean().shift(1)
    b["t"] = b["time"]; b["i"] = np.arange(len(b))
    return b


def takeouts(b: pd.DataFrame) -> pd.DataFrame:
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
        if not (a == a and a > 0) or i + max(HOR) >= n:
            continue
        for side, lvl, hit in (("HIGH", active_res, active_res is not None and high[i] > active_res),
                               ("LOW", active_sup, active_sup is not None and low[i] < active_sup)):
            if not hit:
                continue
            d = 1.0 if side == "HIGH" else -1.0
            rejected = (close[i] < lvl) if side == "HIGH" else (close[i] > lvl)
            rec = dict(coin=bar.get("coin"), side=side, i=i, t=bar["t"],
                       sig_imb=bar["imb"] * d,           # flow WITH the break (signed)
                       sig_bigimb=bar["big_imb"] * d,    # big-print flow WITH the break
                       rel_vol=bar["rel_vol"],
                       absorption=(bar["rel_vol"] if rejected else 0.0))  # effort + rejection
            for h in HOR:
                rec[f"rev{h}"] = (-1 if side == "HIGH" else 1) * np.log(close[i + h] / close[i]) * 1e4
            rec["win"] = rec[f"rev{REF}"] > 0
            rows.append(rec)
            if side == "HIGH": active_res = None
            else: active_sup = None
    return pd.DataFrame(rows)


FEATS = ["sig_imb", "sig_bigimb", "rel_vol", "absorption"]


def characterize(df: pd.DataFrame, coin: str):
    if df.empty:
        print(f"\n{coin}: no takeouts"); return
    print(f"\n{'='*88}\n{coin}: {len(df)} takeouts | reversal-win rate @ {REF*BARMIN}min = {df['win'].mean():.0%}")
    print(f"  reversal-return path (bps) by horizon {','.join(str(h*BARMIN)+'m' for h in HOR)}:")
    means = [df[f"rev{h}"].mean() for h in HOR]
    print("    ALL                 " + " ".join(f"{m:+5.0f}" for m in means))
    print(f"  do flow features (known AT the sweep) separate reversal-WINS from continuations?")
    print(f"    {'feature':<12}{'win_mean':>10}{'lose_mean':>11}{'sep(d)':>9}")
    win = df[df["win"]]; los = df[~df["win"]]
    for f in FEATS:
        w = win[f].dropna(); l = los[f].dropna()
        if len(w) < 20 or len(l) < 20:
            continue
        pooled = np.sqrt((w.var() + l.var()) / 2)
        sep = (w.mean() - l.mean()) / pooled if pooled > 0 else np.nan
        print(f"    {f:<12}{w.mean():>10.3f}{l.mean():>11.3f}{sep:>9.2f}")


def main():
    ap = argparse.ArgumentParser(description="Order-flow discrimination at liquidity sweeps.")
    ap.add_argument("--coins", nargs="+", default=["BTC", "SOL", "DOGE"])
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    print("FLOW @ SWEEP: reversal-return > 0 => manipulation (reverts). Testing whether flow "
          "KNOWN AT THE SWEEP BAR separates reversals from continuations (|d|>=0.2 = some "
          "separation). If yes, it's a contemporaneous, actionable signal (unlike the reclaim).")
    for coin in args.coins:
        b = load_bars(coin, args.data)
        if b.empty:
            print(f"\n{coin}: no flow data"); continue
        df = takeouts(b); df["coin"] = coin
        characterize(df, coin)


if __name__ == "__main__":
    main()
