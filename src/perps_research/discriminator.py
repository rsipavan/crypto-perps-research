"""v2 — per-coin reversion-vs-momentum discriminator.

M2 showed the funding-extreme fade is coin-specific: some coins revert at funding extremes
(fade works), others trend (fade is the wrong sign). v2 asks whether a CAUSAL discriminator
can decide, per event, which regime a coin is in — and whether the resulting ADAPTIVE rule
beats the static fade out-of-sample AND generalizes to coins never used in discovery.

Pre-registered (NOT tuned on results):
  discriminator = sign of trailing lag-1 return autocorrelation over a 60-bar (4h) window.
  ret_ac < 0  -> mean-reverting regime -> FADE the funding extreme.
  ret_ac >= 0 -> trending regime       -> FOLLOW it.
Everything else identical to M2: HL, |funding_z|>=2, 24h hold, non-overlapping, fee bracket.

PRIOR CAUTION: a trailing-regime discriminator of this kind has, in other settings, flipped
sign in-sample vs out-of-sample and did NOT generalize. So this is a genuine test that is
expected to be hard to beat; a null is a real result.

    python -m perps_research.discriminator
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import backtest as bt
from .features import build_panel
from .validate import _fmt, _split, _years

DISCOVERY = ["BTC", "SOL", "ETH"]      # used to form the M1/M2 hypothesis -> IS/OOS split
GENERALIZE = ["DOGE", "AVAX"]          # never used in discovery -> whole series is out-of-sample
MODES = ["fade", "follow", "adaptive"]
VENUE = "hl"
PRICE_INTERVAL = "4h"
AC_WINDOW = 60
Z_THR = 2.0
HORIZON_H = 24


def _modes(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {m: bt.run(panel, Z_THR, HORIZON_H, mode=m) for m in MODES}


def main() -> None:
    ap = argparse.ArgumentParser(description="v2 reversion/momentum discriminator test.")
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    print(f"v2 rule: HL | |funding_z|>={Z_THR} | hold {HORIZON_H}h | non-overlapping | "
          f"discriminator = sign(trailing lag-1 ret-autocorr, {AC_WINDOW}-bar) | maker bound shown")

    disc_oos = {m: [] for m in MODES}      # pooled discovery OOS trades per mode
    gen_all = {m: [] for m in MODES}       # pooled generalization (full) trades per mode

    print(f"\n{'='*78}\nDISCOVERY COINS (IS/OOS split)")
    for coin in DISCOVERY:
        panel = build_panel(coin, VENUE, args.data, PRICE_INTERVAL, AC_WINDOW)
        if panel.empty:
            print(f"{coin}: no data"); continue
        trs = _modes(panel)
        ad = trs["adaptive"]
        pct_fade = float((ad["ret_ac"] < 0).mean()) if not ad.empty else float("nan")
        print(f"\n{coin}/{VENUE}   mean ret_ac={panel['ret_ac'].mean():+.3f}   "
              f"adaptive picks FADE {pct_fade:.0%} of events")
        for m in MODES:
            _, oos = _split(trs[m])
            disc_oos[m].append(oos)
            print(f"  {m:8} OOS: {_fmt(bt.stats(oos, 'net_maker', _years(oos)))}")

    print(f"\n{'='*78}\nGENERALIZATION COINS (full series = out-of-sample)")
    for coin in GENERALIZE:
        panel = build_panel(coin, VENUE, args.data, PRICE_INTERVAL, AC_WINDOW)
        if panel.empty:
            print(f"{coin}: no data"); continue
        trs = _modes(panel)
        ad = trs["adaptive"]
        pct_fade = float((ad["ret_ac"] < 0).mean()) if not ad.empty else float("nan")
        print(f"\n{coin}/{VENUE}   mean ret_ac={panel['ret_ac'].mean():+.3f}   "
              f"adaptive picks FADE {pct_fade:.0%} of events")
        for m in MODES:
            gen_all[m].append(trs[m])
            print(f"  {m:8}: {_fmt(bt.stats(trs[m], 'net_maker', _years(trs[m])))}")

    def pooled(d):
        return {m: pd.concat([t for t in d[m] if not t.empty], ignore_index=True)
                if any(not t.empty for t in d[m]) else pd.DataFrame() for m in MODES}

    pool_oos = pooled(disc_oos)
    pool_gen = pooled(gen_all)

    print(f"\n{'#'*78}\nPOOLED - maker bound")
    print("  discovery OOS:")
    for m in MODES:
        print(f"    {m:8}: {_fmt(bt.stats(pool_oos[m], 'net_maker', _years(pool_oos[m])))}")
    print("  generalization (full):")
    for m in MODES:
        print(f"    {m:8}: {_fmt(bt.stats(pool_gen[m], 'net_maker', _years(pool_gen[m])))}")

    print(f"\n{'-'*78}\nVERDICT - does the discriminator add OOS value and generalize?")
    for label, pool in (("discovery OOS", pool_oos), ("generalization", pool_gen)):
        f = bt.stats(pool["fade"], "net_maker", _years(pool["fade"]))
        a = bt.stats(pool["adaptive"], "net_maker", _years(pool["adaptive"]))
        if not f.get("n") or not a.get("n"):
            continue
        better = a["mean_bps"] > f["mean_bps"]
        print(f"  {label:16}: fade {f['mean_bps']:+.1f}bps (Sh {f['sharpe']:+.2f}) -> "
              f"adaptive {a['mean_bps']:+.1f}bps (Sh {a['sharpe']:+.2f})  "
              f"[{'adaptive better' if better else 'no improvement'}]")
    print("  Bar to clear: adaptive must beat static fade AND be positive on generalization "
          "coins. Anything less = the discriminator does not earn its place.")


if __name__ == "__main__":
    main()
