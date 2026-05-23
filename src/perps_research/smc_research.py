"""smc_research.py - test SMC / ICT confirmation rules as sweep filters, on data we
already have (the aggTrades-derived price bars). The raw sweep is ~52% (coin flip); SMC
strategies claim these confirmations separate the real reversals. We DON'T trust their
backtests - we harvest the rules and measure them in our no-lookahead frame.

Confirmations tested (all known AT the sweep bar, price-only):
  - premdisc   : where the swept level sits in the prior dealing range (premium for highs /
                 discount for lows). ICT: reversals come from premium (highs) / discount (lows).
  - eq_cluster : how many prior swing pivots cluster within 15bps of the swept level
                 (equal highs/lows = a real liquidity pool, vs a lone pivot).
  - rej_wick   : rejection-wick fraction on the sweep bar (price poked through and pulled back).
  - reclaim_c  : how far (in ATR) the bar CLOSED back inside the level (same-bar reclaim).
  - killzone   : London (07-10 UTC) or NY (12-15 UTC) open window (reported as win-rate in/out).

No lookahead: swing levels + ATR threshold are prior-bar; the dealing range uses bars strictly
before the sweep; all features use only data through the sweep bar's close (the decision bar).

    python -m perps_research.smc_research --coins BTC SOL DOGE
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
RANGE_N = 96               # dealing-range lookback (~8h at 5-min)
TOL = 0.0015               # 15bps cluster tolerance for equal highs/lows
HOR = [1, 2, 4, 8, 12, 16, 24]
REF = 8                    # 40-min win/lose horizon
KZ_HOURS = {7, 8, 9, 12, 13, 14}   # London + NY open killzones (UTC)


def load_bars(coin: str, data_dir: str) -> pd.DataFrame:
    p = Path(data_dir) / "flow" / f"{coin}_flow_1m.csv"
    if not p.exists():
        return pd.DataFrame()
    f = pd.read_csv(p, parse_dates=["time"]).set_index("time").sort_index()
    r = f.resample(f"{BARMIN}min")
    b = pd.DataFrame({"open": r["open"].first(), "high": r["high"].max(),
                      "low": r["low"].min(), "close": r["close"].last()}).dropna().reset_index()
    lr = np.log(b["close"]).diff()
    b["atr_logret"] = lr.abs().rolling(ATR_N, min_periods=ATR_N // 2).mean()
    b["atr_px"] = b["close"] * b["atr_logret"]
    b["atr_px_prev"] = b["atr_px"].shift(1)
    b["t"] = b["time"]
    return b


def takeouts(b: pd.DataFrame) -> pd.DataFrame:
    high = b["high"].to_numpy(); low = b["low"].to_numpy()
    op = b["open"].to_numpy(); close = b["close"].to_numpy()
    atrp = b["atr_px_prev"].to_numpy(); n = len(b)
    zz = ZigZag(); active_res = active_sup = None; seen = 0
    pivots_hi: list[float] = []; pivots_lo: list[float] = []
    rows = []
    for i, bar in enumerate(b.to_dict("records")):
        a = atrp[i]; thr = ZZK * a if (a == a and a > 0) else np.inf
        zz.feed(bar, thr)
        while seen < len(zz.confirmed):
            p = zz.confirmed[seen]; seen += 1
            if p["side"] == "HIGH":
                active_res = p["price"]; pivots_hi.append(p["price"])
            else:
                active_sup = p["price"]; pivots_lo.append(p["price"])
        if not (a == a and a > 0) or i < RANGE_N or i + max(HOR) >= n:
            continue
        for side, lvl, hit in (("HIGH", active_res, active_res is not None and high[i] > active_res),
                               ("LOW", active_sup, active_sup is not None and low[i] < active_sup)):
            if not hit:
                continue
            d = 1.0 if side == "HIGH" else -1.0
            hi = high[i - RANGE_N:i].max(); lo = low[i - RANGE_N:i].min()
            rng = hi - lo if hi > lo else np.nan
            eq = (lvl - lo) / rng if rng == rng else np.nan         # 0=range low, 1=range high
            premdisc = eq if side == "HIGH" else (1.0 - eq)         # higher = better reversal locale
            pool = pivots_hi if side == "HIGH" else pivots_lo
            cluster = sum(1 for q in pool[:-1] if abs(q - lvl) <= TOL * lvl)  # prior equal levels
            bar_rng = high[i] - low[i]
            if side == "HIGH":
                rej = (high[i] - max(op[i], close[i])) / bar_rng if bar_rng > 0 else np.nan
                reclaim = (lvl - close[i]) / a                       # >0 = closed back below level
            else:
                rej = (min(op[i], close[i]) - low[i]) / bar_rng if bar_rng > 0 else np.nan
                reclaim = (close[i] - lvl) / a
            rec = dict(coin=bar.get("coin"), side=side, i=i, premdisc=premdisc,
                       eq_cluster=float(cluster), rej_wick=rej, reclaim_c=reclaim,
                       kz=1.0 if bar["t"].hour in KZ_HOURS else 0.0)
            for h in HOR:
                rec[f"rev{h}"] = (-1 if side == "HIGH" else 1) * np.log(close[i + h] / close[i]) * 1e4
            rec["win"] = rec[f"rev{REF}"] > 0
            rows.append(rec)
            if side == "HIGH": active_res = None
            else: active_sup = None
    return pd.DataFrame(rows)


FEATS = ["premdisc", "eq_cluster", "rej_wick", "reclaim_c"]


def characterize(df: pd.DataFrame, coin: str):
    if df.empty:
        print(f"\n{coin}: no takeouts"); return
    print(f"\n{'='*88}\n{coin}: {len(df)} takeouts | reversal-win @ {REF*BARMIN}min = {df['win'].mean():.0%}")
    win = df[df["win"]]; los = df[~df["win"]]
    print(f"  SMC confirmation -> does it separate reversal-WINS from continuations? (|d|>=0.2 = signal)")
    print(f"    {'feature':<12}{'win_mean':>10}{'lose_mean':>11}{'sep(d)':>9}")
    for f in FEATS:
        w = win[f].dropna(); l = los[f].dropna()
        if len(w) < 20 or len(l) < 20:
            continue
        pooled = np.sqrt((w.var() + l.var()) / 2)
        sep = (w.mean() - l.mean()) / pooled if pooled > 0 else np.nan
        print(f"    {f:<12}{w.mean():>10.3f}{l.mean():>11.3f}{sep:>9.2f}")
    inkz = df[df["kz"] == 1]; outkz = df[df["kz"] == 0]
    if len(inkz) >= 20 and len(outkz) >= 20:
        print(f"    killzone     in-KZ win {inkz['win'].mean():.0%} (n={len(inkz)})  "
              f"out-KZ win {outkz['win'].mean():.0%} (n={len(outkz)})")


def main():
    ap = argparse.ArgumentParser(description="SMC/ICT confirmation filters at sweeps (no-lookahead).")
    ap.add_argument("--coins", nargs="+", default=["BTC", "SOL", "DOGE"])
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    print("SMC CONFIRMATIONS @ SWEEP: testing premium/discount, equal-level cluster, rejection "
          "wick, same-bar reclaim, and killzone timing as filters that separate reversal from "
          "continuation. All known at the sweep bar (no lookahead).")
    for coin in args.coins:
        b = load_bars(coin, args.data)
        if b.empty:
            print(f"\n{coin}: no flow data"); continue
        df = takeouts(b); df["coin"] = coin
        characterize(df, coin)


if __name__ == "__main__":
    main()
