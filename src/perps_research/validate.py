"""M2 — pre-committed OOS + walk-forward validation of the funding-fade pocket.

Pre-registered rule (fixed from M1, NOT fitted here): venue=Hyperliquid,
|funding_z| >= 2, hold 24h, fade, non-overlapping trades, fees bracketed taker/maker.

This module fits nothing. It measures whether the fixed rule survives:
  1. a held-out chronological split (first 60% vs last 40% by time),
  2. a walk-forward (equal chronological blocks),
  3. cross-coin generalization to coins NOT used to form the hypothesis.

Honesty note: M1's hypothesis was formed by looking at the full BTC/ETH/SOL history, so
a chronological split on those coins is a temporal-stability test, not a clean OOS. The
clean out-of-sample evidence is (a) the generalization coins (DOGE/AVAX), never used in
discovery, and (b) the forward paper-test (future data) — see README M3.

    python -m perps_research.validate
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import backtest as bt
from .features import build_panel

POCKET_COINS = ["BTC", "SOL", "ETH"]       # discovery set (ETH was the M1 counterexample)
GENERALIZE_COINS = ["DOGE", "AVAX"]        # not used to form the hypothesis
VENUE = "hl"
PRICE_INTERVAL = "4h"
Z_THR = 2.0
HORIZON_H = 24
SPLIT_FRAC = 0.60
WF_FOLDS = 5


def _years(tr: pd.DataFrame) -> float:
    if tr.empty:
        return 0.0
    return (tr["exit"].max() - tr["entry"].min()).total_seconds() / (365.25 * 86400)


def _fmt(d: dict) -> str:
    if not d.get("n"):
        return "n=0"
    return (f"n={d['n']:>4}  mean={d['mean_bps']:+7.1f}bps  tot={d['total_pct']:+7.1f}%  "
            f"hit={d['hit']:.0%}  Sharpe={d['sharpe']:+5.2f}  maxDD={d['maxdd_pct']:+6.1f}%  "
            f"t={d['t']:+5.2f}")


def _split(tr: pd.DataFrame):
    if tr.empty:
        return tr, tr
    t0, t1 = tr["entry"].min(), tr["entry"].max()
    cut = t0 + (t1 - t0) * SPLIT_FRAC
    return tr[tr["entry"] < cut], tr[tr["entry"] >= cut]


def _report(label: str, tr: pd.DataFrame):
    if tr.empty:
        print(f"{label}: no trades")
        return
    is_tr, oos_tr = _split(tr)
    print(f"\n{label}   (total trades={len(tr)})")
    for fee, col in (("taker", "net_taker"), ("maker", "net_maker")):
        print(f"  [{fee:5}] IS : {_fmt(bt.stats(is_tr, col, _years(is_tr)))}")
        print(f"  [{fee:5}] OOS: {_fmt(bt.stats(oos_tr, col, _years(oos_tr)))}")
    # walk-forward blocks (maker shown; the optimistic bound's temporal stability)
    srt = tr.sort_values("entry").reset_index(drop=True)
    blocks = [srt.iloc[ix] for ix in np.array_split(np.arange(len(srt)), WF_FOLDS)]
    wf = [bt.stats(b, "net_maker", _years(b)) for b in blocks if not b.empty]
    pos = sum(1 for d in wf if d.get("n") and d["mean_bps"] > 0)
    seq = "  ".join(f"{d['mean_bps']:+.0f}" for d in wf)
    print(f"  walk-fwd (maker, {len(wf)} blocks, mean bps): {seq}   -> {pos}/{len(wf)} positive")


def main() -> None:
    ap = argparse.ArgumentParser(description="M2 OOS / walk-forward validation.")
    ap.add_argument("--data", default="data")
    ap.add_argument("--z-thr", type=float, default=Z_THR)
    ap.add_argument("--horizon", type=int, default=HORIZON_H)
    args = ap.parse_args()

    print(f"M2 rule: HL | |funding_z|>={args.z_thr} | hold {args.horizon}h | fade | "
          f"non-overlapping | taker={bt.TAKER_FEE*1e4:.1f}bps/side maker={bt.MAKER_FEE*1e4:.1f}bps/side")

    pocket_trades = {}
    for coin in POCKET_COINS:
        panel = build_panel(coin, VENUE, args.data, PRICE_INTERVAL)
        tr = bt.run_fade(panel, args.z_thr, args.horizon) if not panel.empty else pd.DataFrame()
        pocket_trades[coin] = tr
        _report(f"{coin}/{VENUE}", tr)

    # Pooled pocket = BTC + SOL (ETH was the counterexample; reported but excluded from pool).
    pool = pd.concat([pocket_trades.get(c, pd.DataFrame()) for c in ("BTC", "SOL")], ignore_index=True)
    _report("POOLED BTC+SOL", pool)

    print(f"\n{'#'*78}\nCROSS-COIN GENERALIZATION (coins not used to form the hypothesis)")
    gen_all = []
    for coin in GENERALIZE_COINS:
        panel = build_panel(coin, VENUE, args.data, PRICE_INTERVAL)
        tr = bt.run_fade(panel, args.z_thr, args.horizon) if not panel.empty else pd.DataFrame()
        gen_all.append(tr)
        if tr.empty:
            print(f"{coin}/{VENUE}: no data/trades")
            continue
        for fee, col in (("taker", "net_taker"), ("maker", "net_maker")):
            print(f"  {coin} [{fee:5}]: {_fmt(bt.stats(tr, col, _years(tr)))}")
    gen_pool = pd.concat([t for t in gen_all if not t.empty], ignore_index=True) if any(not t.empty for t in gen_all) else pd.DataFrame()
    if not gen_pool.empty:
        for fee, col in (("taker", "net_taker"), ("maker", "net_maker")):
            print(f"  POOLED gen [{fee:5}]: {_fmt(bt.stats(gen_pool, col, _years(gen_pool)))}")

    print(f"\n{'-'*78}\nVERDICT - does the fixed rule survive?")
    _, pool_oos = _split(pool)
    oos_taker = bt.stats(pool_oos, "net_taker", _years(pool_oos))
    oos_maker = bt.stats(pool_oos, "net_maker", _years(pool_oos))
    print(f"  Pooled BTC+SOL OOS: taker mean {oos_taker.get('mean_bps', float('nan')):+.1f}bps "
          f"(Sharpe {oos_taker.get('sharpe', float('nan')):+.2f}) | "
          f"maker mean {oos_maker.get('mean_bps', float('nan')):+.1f}bps "
          f"(Sharpe {oos_maker.get('sharpe', float('nan')):+.2f})")
    if not gen_pool.empty:
        g = bt.stats(gen_pool, "net_maker", _years(gen_pool))
        print(f"  Generalization (maker): mean {g['mean_bps']:+.1f}bps, Sharpe {g['sharpe']:+.2f}, hit {g['hit']:.0%}")
    print("  Read maker as the optimistic bound (no adverse selection); taker as pessimistic. "
          "A robust edge should be at least maker-positive OOS *and* generalize.")


if __name__ == "__main__":
    main()
