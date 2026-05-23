"""fill_real.py - fill-realism stress for the 'follow against-trend sweeps' lead. The
+7-9bps/trade assumed a maker fill at the next-bar open with no adverse selection. For a
MOMENTUM-follow entry that is the optimistic case: a passive order only fills when price
comes back to you (a pullback), so you systematically MISS the strongest continuations and
fill the weakest - adverse selection. This brackets the realistic edge.

Execution models (entry / exit), costs taker 3.5bps/side, maker 1.0bps/side:
  - TK_TK  : taker entry at next open, taker exit at +H open          (always fills)
  - TK_MK  : taker entry, passive exit                                (always fills)
  - MK_open: maker entry AT next open + maker exit  (the optimistic, prior number)
  - MK_pass: PASSIVE entry limit at the signal-bar close, filled only if next bar trades to
             it (HIGH->buy fills if low<=close; LOW->sell fills if high>=close), else SKIP;
             entry at the limit, maker both sides. Reports FILL RATE + net among filled.

Same no-lookahead sweep detection; run on any coin set (used for fresh-coin test too).

    python -m perps_research.fill_real --coins BTC SOL DOGE
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .flow_research import load_bars
from .structure import ZigZag

ZZK = 3.0
ATR_N = 96
HOR = [8, 12, 16]      # 40 / 60 / 80 min
TK, MK = 3.5, 1.0


def collect(b: pd.DataFrame, coin: str) -> pd.DataFrame:
    high = b["high"].to_numpy(); low = b["low"].to_numpy()
    close = b["close"].to_numpy(); op = b["open"].to_numpy()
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
        if not (a == a and a > 0) or i < ATR_N or i + 1 + max(HOR) >= n:
            continue
        for side, lvl, hit in (("HIGH", active_res, active_res is not None and high[i] > active_res),
                               ("LOW", active_sup, active_sup is not None and low[i] < active_sup)):
            if not hit:
                continue
            d = 1.0 if side == "HIGH" else -1.0
            if (close[i] - close[i - 3]) * d > 0:          # keep only AGAINST-trend
                if side == "HIGH": active_res = None
                else: active_sup = None
                continue
            filled = (low[i + 1] <= close[i]) if side == "HIGH" else (high[i + 1] >= close[i])
            rec = dict(coin=coin, filled=bool(filled))
            for h in HOR:
                rec[f"open{h}"] = d * np.log(op[i + 1 + h] / op[i + 1]) * 1e4   # entry@next open
                rec[f"pass{h}"] = d * np.log(op[i + 1 + h] / close[i]) * 1e4    # entry@signal close
            rows.append(rec)
            if side == "HIGH": active_res = None
            else: active_sup = None
    return pd.DataFrame(rows)


def report(df: pd.DataFrame, label: str):
    n = len(df)
    if n < 20:
        print(f"\n{label}: only {n} against-trend sweeps"); return
    fr = df["filled"].mean()
    print(f"\n{label}: {n} against-trend sweeps | passive fill-rate = {fr:.0%}")
    print(f"    {'hold':>5}  {'TK_TK':>7}{'TK_MK':>7}{'MK_open':>9}{'MK_pass':>9}   (net bps/trade)")
    for h in HOR:
        co = df[f"open{h}"]
        tk_tk = co.mean() - 2 * TK
        tk_mk = co.mean() - (TK + MK)
        mk_open = co.mean() - 2 * MK
        fdf = df[df["filled"]]
        mk_pass = fdf[f"pass{h}"].mean() - 2 * MK if len(fdf) >= 20 else np.nan
        print(f"    {h*5:>4}m  {tk_tk:>7.1f}{tk_mk:>7.1f}{mk_open:>9.1f}{mk_pass:>9.1f}")


def main():
    ap = argparse.ArgumentParser(description="Fill-realism stress for follow-against-trend.")
    ap.add_argument("--coins", nargs="+", default=["BTC", "SOL", "DOGE"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--label", default="POOLED")
    args = ap.parse_args()
    print("FILL-REALISM (follow against-trend). MK_open = optimistic maker-at-open (prior +7-9). "
          "MK_pass = passive limit at signal close, fill-or-skip (adverse selection). If MK_pass "
          "<< MK_open or fill-rate is low, the maker edge was a fill artifact.")
    parts = []
    for coin in args.coins:
        b = load_bars(coin, args.data)
        if b.empty:
            print(f"{coin}: no data"); continue
        df = collect(b, coin); parts.append(df)
        report(df, coin)
    if len(parts) > 1:
        report(pd.concat(parts, ignore_index=True), args.label)


if __name__ == "__main__":
    main()
