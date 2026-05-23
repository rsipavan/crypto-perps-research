"""sweep_oos.py - implementation-FAITHFUL test of the liquidity-sweep reversion edge (S5).

The edge dies in implementation if we are not careful, so this test is built to be careful:

  - ENTRY TIMING (no lookahead): a sweep is only known to be a "fast reclaim" 1-2 bars after
    the takeout. We therefore enter at the DECISION BAR - the bar that first closes back inside
    the level - NOT at the takeout bar. We also compute the NAIVE (enter-at-takeout) number to
    show how much the look-ahead-tainted version overstates the edge.
  - FRICTION: taker (cross the book) vs maker (post a limit at the reclaimed level - the passive
    execution that recovers the spread), plus a per-side slippage stress.
  - SPEED: classification window is tight (reclaim <= 2 bars), matching the observed dynamics.

OOS: discovery coins time-split (rule frozen on train) + fresh coins never examined.

    python -m perps_research.sweep_oos
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import backtest as bt
from .dynamics import collect
from .structure import _read
from pathlib import Path

DISCOVERY = ["BTC", "ETH", "SOL", "DOGE", "AVAX"]
FRESH = ["LINK", "ADA", "XRP"]
RECLAIM_MAX = 2     # "manipulation" = sweep reclaimed within <=2 bars (from the data)
HOLD = 8            # bars (~2h) - path is flat, so the level is not sensitive; pre-registered
SPLIT_FRAC = 0.60


def trades_for(coin: str, data_dir: str) -> pd.DataFrame:
    df, k = collect(coin, data_dir)
    if df.empty:
        return pd.DataFrame()
    close = k["close"].to_numpy(); t = k["time"]; n = len(k)
    rows = []
    for _, e in df.iterrows():
        if not (e["reclaimed"] and e["reclaim"] <= RECLAIM_MAX):
            continue
        i = int(e["i"]); r = int(e["reclaim"])
        ent, ex = i + r, i + r + HOLD                       # CAREFUL: enter at the decision (reclaim) bar
        if ex >= n:
            continue
        short = e["side"] == "HIGH"                          # high sweep reclaimed -> fade short
        careful = (-1 if short else 1) * np.log(close[ex] / close[ent])
        naive_ex = i + HOLD                                  # NAIVE: enter at the takeout bar (tainted)
        naive = (-1 if short else 1) * np.log(close[naive_ex] / close[i]) if naive_ex < n else np.nan
        rows.append(dict(coin=coin, entry_t=t.iloc[ent], exit_t=t.iloc[ex], short=short,
                         price_ret=careful, naive_ret=naive))
    tr = pd.DataFrame(rows)
    if tr.empty:
        return tr
    fp = Path(data_dir) / f"{coin}_binance_funding.csv"
    if fp.exists():
        f = _read(fp); ft = f["time"].to_numpy()
        cum = np.concatenate([[0.0], np.cumsum(f["funding_rate"].to_numpy())])
        lo = np.searchsorted(ft, tr["entry_t"].to_numpy(), side="right")
        hi = np.searchsorted(ft, tr["exit_t"].to_numpy(), side="right")
        pos = np.where(tr["short"].to_numpy(), -1.0, 1.0)
        tr["carry"] = -pos * (cum[hi] - cum[lo])
    else:
        tr["carry"] = 0.0
    return tr


def net(tr, col, fee_side, slip_side=0.0):
    return tr[col] + tr["carry"] - 2 * (fee_side + slip_side)


def _years(tr):
    return (tr["exit_t"].max() - tr["entry_t"].min()).total_seconds() / (365.25 * 86400) if len(tr) else 0.0


def _line(tr, col, fee_side, slip=0.0, tag=""):
    s = net(tr, col, fee_side, slip)
    d = bt.stats(pd.DataFrame({"r": s, "entry": tr["entry_t"], "exit": tr["exit_t"]}), "r", _years(tr))
    if not d.get("n"):
        print(f"      {tag:<34} n=0"); return
    print(f"      {tag:<34} n={d['n']:>4}  mean={d['mean_bps']:+6.1f}bps  hit={d['hit']:.0%}  "
          f"Sharpe={d['sharpe']:+5.2f}  maxDD={d['maxdd_pct']:+6.1f}%  t={d['t']:+5.2f}")


def report(tr, label):
    print(f"  {label} (n={len(tr)}):")
    print("    NAIVE entry-at-takeout (look-ahead-tainted, for contrast):")
    _line(tr, "naive_ret", bt.TAKER_FEE, 0.0, "taker")
    print("    CAREFUL entry-at-decision-bar (honest):")
    _line(tr, "price_ret", bt.TAKER_FEE, 0.0, "taker")
    _line(tr, "price_ret", bt.MAKER_FEE, 0.0, "maker")
    _line(tr, "price_ret", bt.MAKER_FEE, 0.0002, "maker + 2bps/side slip")
    _line(tr, "price_ret", bt.TAKER_FEE, 0.0005, "taker + 5bps/side slip")


def main():
    ap = argparse.ArgumentParser(description="Implementation-faithful sweep-reversion OOS test.")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    print(f"SWEEP-REVERSION (manipulation fade) | reclaim<= {RECLAIM_MAX}b | hold {HOLD}b (~{HOLD*15//60}h) | "
          f"enter at DECISION bar | taker={bt.TAKER_FEE*1e4:.1f} maker={bt.MAKER_FEE*1e4:.1f}bps/side")

    disc = {c: trades_for(c, args.data) for c in DISCOVERY}
    disc = {c: d for c, d in disc.items() if not d.empty}
    all_disc = pd.concat(disc.values(), ignore_index=True)
    t0, t1 = all_disc["entry_t"].min(), all_disc["entry_t"].max()
    split = t0 + (t1 - t0) * SPLIT_FRAC

    print(f"\n{'='*92}\n1) DISCOVERY coins - TIME OOS (test = last {int((1-SPLIT_FRAC)*100)}%)")
    report(all_disc[all_disc["entry_t"] >= split], "pooled discovery TEST")

    print(f"\n{'='*92}\n2) FRESH coins never examined - full series")
    fresh = {c: trades_for(c, args.data) for c in FRESH}
    fresh = {c: d for c, d in fresh.items() if not d.empty}
    if fresh:
        all_fresh = pd.concat(fresh.values(), ignore_index=True)
        for c, d in fresh.items():
            report(d, c)
        report(all_fresh, "pooled FRESH")

    print(f"\n{'-'*92}\nWatch: how much the CAREFUL (decision-bar) entry gives up vs NAIVE, and whether "
          "it still clears maker/taker + slippage. If only naive survives, the edge is untradeable.")


if __name__ == "__main__":
    main()
