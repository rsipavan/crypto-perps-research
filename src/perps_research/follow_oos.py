"""follow_oos.py - implementation test of the one OOS-holding sweet spot: against-trend
sweeps CONTINUE (sweet_spot.py). Pooling hid it; here we test whether smart implementation
makes the simple 'follow against-trend sweeps' system net-positive out-of-sample.

Honest by construction:
  - Signal known at the sweep bar's close; ENTER at the next bar's OPEN (no lookahead).
  - EXIT at the open H bars later. Both fills at realistic opens, not signal-bar close.
  - Costs bracketed: taker 3.5bps/side (7 round-trip) vs maker 1bps/side (2 round-trip).
  - Pre-committed time split per coin (60% train / 40% test), pooled. Report net bps/trade,
    hit-rate, n, and a per-trade Sharpe proxy - TRAIN vs TEST. Controls: with-trend (should
    be the opposite sign) and the fade (negate) as a sanity mirror.

    python -m perps_research.follow_oos --coins BTC SOL DOGE
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .flow_research import load_bars
from .structure import ZigZag

ZZK = 3.0
ATR_N = 96
HOR = [4, 8, 12, 16, 24]
TAKER = 7.0      # round-trip bps
MAKER = 2.0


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
            grp = "with" if (close[i] - close[i - 3]) * d > 0 else "against"
            entry = op[i + 1]                                  # next-bar open
            rec = dict(coin=coin, i=i, grp=grp)
            for h in HOR:
                rec[f"cont{h}"] = d * np.log(op[i + 1 + h] / entry) * 1e4   # continuation bps
            rows.append(rec)
            if side == "HIGH": active_res = None
            else: active_sup = None
    return pd.DataFrame(rows)


def stats(s: np.ndarray, cost: float):
    net = s - cost
    sh = net.mean() / net.std() if net.std() > 0 else np.nan
    return net.mean(), (net > 0).mean(), sh, len(net)


def report(tr: pd.DataFrame, te: pd.DataFrame, grp: str, follow: bool):
    sign = 1.0 if follow else -1.0
    tag = ("FOLLOW" if follow else "FADE") + f" {grp}"
    print(f"\n  {tag}  (n train {len(tr[tr.grp==grp])} / test {len(te[te.grp==grp])})")
    print(f"    {'hold':>5}  {'TRAIN net(tk/mk)':>20} {'hit':>5}   {'TEST net(tk/mk)':>20} {'hit':>5} {'Sh_te':>7}")
    for h in HOR:
        gtr = sign * tr[tr.grp == grp][f"cont{h}"].to_numpy()
        gte = sign * te[te.grp == grp][f"cont{h}"].to_numpy()
        mtr_t, _, _, _ = stats(gtr, TAKER); mtr_m, _, _, _ = stats(gtr, MAKER)
        mte_t, hit_t, sh_t, _ = stats(gte, TAKER); mte_m, hit_m, sh_m, _ = stats(gte, MAKER)
        print(f"    {h*5:>4}m  {mtr_t:>9.0f}/{mtr_m:>8.0f}b {'':>1}      "
              f"{mte_t:>9.0f}/{mte_m:>8.0f}b  {hit_m:>4.0%} {sh_m:>7.2f}")


def main():
    ap = argparse.ArgumentParser(description="Implementation test: follow against-trend sweeps.")
    ap.add_argument("--coins", nargs="+", default=["BTC", "SOL", "DOGE"])
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    print("FOLLOW-AGAINST-TREND implementation test. Entry next-bar open, exit +H open, costs "
          "taker 7bps / maker 2bps round-trip. net = bps/trade after cost. TRAIN vs TEST (60/40 "
          "time split, pooled). Sh_te = per-trade Sharpe proxy on TEST (maker).")
    tr_all, te_all = [], []
    for coin in args.coins:
        b = load_bars(coin, args.data)
        if b.empty:
            print(f"{coin}: no data"); continue
        df = collect(b, coin)
        cut = int(len(df) * 0.6)
        tr_all.append(df.iloc[:cut]); te_all.append(df.iloc[cut:])
    tr = pd.concat(tr_all, ignore_index=True); te = pd.concat(te_all, ignore_index=True)
    print(f"\nTRAIN {len(tr)} sweeps | TEST {len(te)} | pooled {args.coins}")
    report(tr, te, "against", follow=True)     # the candidate edge
    report(tr, te, "with", follow=True)         # control: should be weaker / opposite
    report(tr, te, "against", follow=False)     # fade-against control (mirror)


if __name__ == "__main__":
    main()
