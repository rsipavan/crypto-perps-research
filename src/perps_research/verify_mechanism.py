"""verify_mechanism.py - clean OOS test of the counter-trend-fade mechanism found in
mechanism.py. Nothing is re-tuned here.

Pre-registered rule (frozen):
  - structural break (ATR-relative zigzag/break detector, prior-bar ATR -> no lookahead),
  - COUNTER-TREND only (break direction opposite to close-vs-SMA96),
  - LARGE only (extent_atr >= threshold FROZEN on the train split of discovery coins),
  - FADE, fixed HOLD_BARS hold, enter NEXT-bar OPEN, exit +HOLD bar OPEN (realistic fills),
  - funding carry over the hold; taker/maker fee bracket.

Two out-of-sample axes:
  1. TIME  - discovery coins, TEST = last 40% (threshold frozen on first 60%).
  2. COIN  - fresh coins never examined (LINK/ADA/XRP), full series.
A real edge survives both; selection evaporates. The with-trend cell is shown as a control
(should stay negative OOS - fading continuation breaks loses).

    python -m perps_research.verify_mechanism
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import backtest as bt
from .structure import _read, build, detect
from pathlib import Path

DISCOVERY = ["BTC", "ETH", "SOL", "DOGE", "AVAX"]
FRESH = ["LINK", "ADA", "XRP"]
HOLD = 8          # bars (~2h) - pre-registered fixed hold, not the per-coin in-sample peak
SMA = 96          # 24h trend reference (same as discovery)
SPLIT_FRAC = 0.60


def trades_for(coin: str, data_dir: str) -> pd.DataFrame:
    k = build(coin, data_dir)
    if k.empty:
        return pd.DataFrame()
    k["sma"] = k["close"].rolling(SMA, min_periods=SMA // 2).mean()
    op = k["open"].to_numpy()
    close = k["close"].to_numpy()
    sma = k["sma"].to_numpy()
    atrp = k["atr_px_prev"].to_numpy()
    t = k["time"]
    n = len(k)

    rows = []
    for b in detect(k):
        i = b["i"]
        if i + 1 + HOLD >= n or np.isnan(sma[i]) or not (atrp[i] > 0):
            continue
        bull = b["kind"] == "BULL_BREAK"
        trend_up = close[i] > sma[i]
        with_trend = (bull and trend_up) or ((not bull) and (not trend_up))
        extent = ((b["sig_high"] - b["anchor"]) if bull else (b["anchor"] - b["sig_low"])) / atrp[i]
        entry_px, exit_px = op[i + 1], op[i + 1 + HOLD]      # realistic: act on next bar's open
        lr = np.log(exit_px / entry_px)
        price_ret = -lr if bull else lr                      # fade: bull break -> short
        rows.append(dict(coin=coin, entry_t=t.iloc[i + 1], exit_t=t.iloc[i + 1 + HOLD],
                         bull=bull, with_trend=with_trend, extent_atr=extent, price_ret=price_ret))
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    fp = Path(data_dir) / f"{coin}_binance_funding.csv"
    if fp.exists():
        f = _read(fp)
        ft = f["time"].to_numpy()
        cum = np.concatenate([[0.0], np.cumsum(f["funding_rate"].to_numpy())])
        lo = np.searchsorted(ft, df["entry_t"].to_numpy(), side="right")
        hi = np.searchsorted(ft, df["exit_t"].to_numpy(), side="right")
        pos_sign = np.where(df["bull"].to_numpy(), -1.0, 1.0)   # bull break faded short
        df["carry"] = -pos_sign * (cum[hi] - cum[lo])
    else:
        df["carry"] = 0.0
    df["gross"] = df["price_ret"] + df["carry"]
    df["net_taker"] = df["gross"] - 2 * bt.TAKER_FEE
    df["net_maker"] = df["gross"] - 2 * bt.MAKER_FEE
    return df


def _years(df):
    return (df["exit_t"].max() - df["entry_t"].min()).total_seconds() / (365.25 * 86400) if len(df) else 0.0


def _fmt(d):
    if not d.get("n"):
        return "n=0"
    return (f"n={d['n']:>4}  mean={d['mean_bps']:+6.1f}bps  hit={d['hit']:.0%}  "
            f"Sharpe={d['sharpe']:+5.2f}  maxDD={d['maxdd_pct']:+6.1f}%  t={d['t']:+5.2f}")


def report(df, label):
    for fee in ("net_taker", "net_maker"):
        print(f"    [{fee[4:]:5}] {label:<16} {_fmt(bt.stats(df, fee, _years(df)))}")


def main():
    ap = argparse.ArgumentParser(description="OOS verification of counter-trend fade.")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    print(f"VERIFY: counter-trend LARGE break fade | hold {HOLD} bars (~{HOLD*15//60}h) | "
          f"enter/exit at bar OPEN | taker={bt.TAKER_FEE*1e4:.1f} maker={bt.MAKER_FEE*1e4:.1f}bps/side")

    disc = {c: trades_for(c, args.data) for c in DISCOVERY}
    disc = {c: d for c, d in disc.items() if not d.empty}
    all_disc = pd.concat(disc.values(), ignore_index=True)

    # freeze the "large" threshold on the TRAIN split (counter-trend breaks, discovery coins)
    t0, t1 = all_disc["entry_t"].min(), all_disc["entry_t"].max()
    split = t0 + (t1 - t0) * SPLIT_FRAC
    train_ct = all_disc[(all_disc["entry_t"] < split) & (~all_disc["with_trend"])]
    thr = float(train_ct["extent_atr"].median())
    print(f"\nFrozen on train: 'large' = extent_atr >= {thr:.2f} "
          f"(median of {len(train_ct)} counter-trend train breaks)")

    def pick(df, counter=True, test_only=False):
        m = (~df["with_trend"]) if counter else df["with_trend"]
        m &= df["extent_atr"] >= thr
        if test_only:
            m &= df["entry_t"] >= split
        return df[m]

    print(f"\n{'='*90}\n1) TIME OOS - discovery coins, TEST period only (rule frozen on train)")
    for c, d in disc.items():
        print(f"  {c}:")
        report(pick(d, counter=True, test_only=True), "counter-trend")
    print("  --- pooled ---")
    report(pick(all_disc, counter=True, test_only=True), "counter-trend")
    print("  control (should be <=0):")
    report(pick(all_disc, counter=False, test_only=True), "with-trend")

    print(f"\n{'='*90}\n2) COIN OOS - fresh coins never examined (full series)")
    fresh = {c: trades_for(c, args.data) for c in FRESH}
    fresh = {c: d for c, d in fresh.items() if not d.empty}
    if not fresh:
        print("  no fresh-coin data found")
    else:
        all_fresh = pd.concat(fresh.values(), ignore_index=True)
        for c, d in fresh.items():
            print(f"  {c}:")
            report(pick(d, counter=True), "counter-trend")
        print("  --- pooled ---")
        report(pick(all_fresh, counter=True), "counter-trend")
        print("  control (should be <=0):")
        report(pick(all_fresh, counter=False), "with-trend")

    print(f"\n{'-'*90}\nVerdict bar: counter-trend positive (esp. maker) on BOTH the time-OOS and the "
          "fresh coins, with the with-trend control negative. Otherwise it was selection.")


if __name__ == "__main__":
    main()
