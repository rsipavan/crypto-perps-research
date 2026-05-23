"""cryptofade.py - hold-till-divergence structural-break fade on crypto perps.

Reuses the ATR-relative detector in structure.py:
  - bilateral-trigger fade entry (within `timeout` bars of a structural break, fade
    whichever side breaks first; skip narrow bars and same-bar whipsaw),
  - HOLD-TILL-DIVERGENCE dynamic exit: a same-direction break = convergence (ride), an
    opposite break = divergence (reverse). No fixed SL/TP.
Adapted for crypto: scale/regime-invariant thresholds (ATR), 24/7 (no session EOD - a
position is held until the opposite divergence signal), and full funding-carry + fee
accounting. Streaming = no lookahead.

This is the decisive test the fixed-horizon research could not do: does the hold-till-
divergence MECHANISM transmit to crypto perps? OOS split + cross-coin generalization, fee-bracketed.

    python -m perps_research.cryptofade
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt
from .structure import INTERVAL, BreakDetector, _read, build

ZZ_K = 4.0          # coarser than the research pass (fewer, more significant breaks)
SIG_RANGE_K = 1.0   # min signal-bar range, in ATR units
SLIP_K = 0.1        # entry/exit trigger buffer, in ATR units
TIMEOUT = 5         # bars to wait for an entry trigger after a break

DISCOVERY = ["BTC", "SOL", "ETH"]
GENERALIZE = ["DOGE", "AVAX"]


class CryptoFade:
    """Streaming hold-till-divergence fade (no lookahead). Records closed trades with
    entry/exit trigger prices; carry + fees are added afterward from the funding series."""
    def __init__(self, zz_k=ZZ_K, sig_range_k=SIG_RANGE_K, slip_k=SLIP_K, timeout=TIMEOUT):
        self.det = BreakDetector()
        self.zz_k, self.srk, self.slipk, self.timeout = zz_k, sig_range_k, slip_k, timeout
        self.pending: list[dict] = []
        self.pos = None
        self.trades: list[dict] = []
        self.i = -1

    def feed(self, bar):
        self.i += 1
        i = self.i
        atr = bar["atr_px_prev"]              # prior-bar ATR -> threshold never peeks at this bar's close
        if not (atr and atr > 0):
            return
        thr = self.zz_k * atr
        for _ in self.det.feed(bar, thr):
            if (bar["high"] - bar["low"]) < self.srk * atr:
                continue
            slip = self.slipk * atr
            self.pending.append({"h_trig": bar["high"] + slip, "l_trig": bar["low"] - slip,
                                 "exp": i + self.timeout})
        keep = []
        for p in self.pending:
            if i > p["exp"]:
                continue
            h_hit = bar["high"] >= p["h_trig"]
            l_hit = bar["low"] <= p["l_trig"]
            if h_hit and l_hit:
                continue                                  # same-bar whipsaw -> skip
            if h_hit:
                self._enter("SHORT", p["h_trig"], bar)    # fade the up-break
            elif l_hit:
                self._enter("LONG", p["l_trig"], bar)     # fade the down-break
            else:
                keep.append(p)
        self.pending = keep

    def _enter(self, new_dir, trig, bar):
        if self.pos is not None:
            if self.pos["dir"] == new_dir:
                return                                    # convergence -> ride
            self._close(trig, bar, "DIVERGENCE")
        self.pos = {"dir": new_dir, "entry_t": bar["t"], "entry_px": trig, "entry_i": bar["i"]}

    def _close(self, exit_px, bar, outcome):
        p = self.pos
        lr = np.log(exit_px / p["entry_px"])
        price_ret = lr if p["dir"] == "LONG" else -lr
        self.trades.append({**p, "exit_t": bar["t"], "exit_px": exit_px, "exit_i": bar["i"],
                            "price_ret": price_ret, "outcome": outcome})
        self.pos = None

    def finalize(self, last_bar):
        if self.pos is not None:
            self._close(last_bar["close"], last_bar, "FINAL")


def run_coin(coin: str, data_dir: str | Path, zz_k=ZZ_K) -> pd.DataFrame:
    k = build(coin, data_dir)
    if k.empty:
        return pd.DataFrame()
    eng = CryptoFade(zz_k=zz_k)
    for b in k.to_dict("records"):
        eng.feed(b)
    if len(k):
        eng.finalize(k.iloc[-1].to_dict())
    tr = pd.DataFrame(eng.trades)
    if tr.empty:
        return tr

    # funding carry over each hold, from the 8h Binance funding series
    fp = Path(data_dir) / f"{coin}_binance_funding.csv"
    if fp.exists():
        f = _read(fp)
        ft = f["time"].to_numpy()
        cum = np.concatenate([[0.0], np.cumsum(f["funding_rate"].to_numpy())])
        lo = np.searchsorted(ft, tr["entry_t"].to_numpy(), side="right")
        hi = np.searchsorted(ft, tr["exit_t"].to_numpy(), side="right")
        sum_fr = cum[hi] - cum[lo]
        pos_sign = np.where(tr["dir"].to_numpy() == "LONG", 1.0, -1.0)
        tr["carry"] = -pos_sign * sum_fr                  # long pays funding>0; short collects
    else:
        tr["carry"] = 0.0

    tr["gross"] = tr["price_ret"] + tr["carry"]
    tr["net_taker"] = tr["gross"] - 2 * bt.TAKER_FEE
    tr["net_maker"] = tr["gross"] - 2 * bt.MAKER_FEE
    tr["hold_h"] = (tr["exit_i"] - tr["entry_i"]) * 0.25  # 15m bars -> hours
    return tr


def _years(tr):
    return (tr["exit_t"].max() - tr["entry_t"].min()).total_seconds() / (365.25 * 86400) if len(tr) else 0.0


def _split(tr, frac=0.60):
    if tr.empty:
        return tr, tr
    t0, t1 = tr["entry_t"].min(), tr["entry_t"].max()
    cut = t0 + (t1 - t0) * frac
    return tr[tr["entry_t"] < cut], tr[tr["entry_t"] >= cut]


def _fmt(d):
    if not d.get("n"):
        return "n=0"
    return (f"n={d['n']:>4}  mean={d['mean_bps']:+7.1f}bps  tot={d['total_pct']:+8.1f}%  "
            f"hit={d['hit']:.0%}  Sharpe={d['sharpe']:+5.2f}  maxDD={d['maxdd_pct']:+7.1f}%  t={d['t']:+5.2f}")


def _decomp(tr, label):
    print(f"\n{label}: trades={len(tr)}  mean_hold={tr['hold_h'].mean():.1f}h  "
          f"price_leg={1e4*tr['price_ret'].mean():+.1f}bps  carry={1e4*tr['carry'].mean():+.1f}bps  "
          f"gross={1e4*tr['gross'].mean():+.1f}bps")


def main():
    ap = argparse.ArgumentParser(description="Faithful hold-till-divergence crypto fade + OOS.")
    ap.add_argument("--data", default="data")
    ap.add_argument("--zz-k", type=float, default=ZZ_K)
    args = ap.parse_args()

    print(f"cryptofade: {INTERVAL} bars | zigzag thr={args.zz_k}*ATR | bilateral-trigger fade | "
          f"HOLD-TILL-DIVERGENCE (no SL/TP, 24/7 no EOD) | taker={bt.TAKER_FEE*1e4:.1f} maker={bt.MAKER_FEE*1e4:.1f}bps/side")

    disc_oos = []
    print(f"\n{'='*82}\nDISCOVERY COINS (IS/OOS split)")
    for coin in DISCOVERY:
        tr = run_coin(coin, args.data, args.zz_k)
        if tr.empty:
            print(f"\n{coin}: no trades"); continue
        _decomp(tr, f"{coin}/binance")
        is_, oos = _split(tr)
        disc_oos.append(oos)
        for fee in ("net_taker", "net_maker"):
            print(f"  [{fee[4:]:5}] IS : {_fmt(bt.stats(is_, fee, _years(is_)))}")
            print(f"  [{fee[4:]:5}] OOS: {_fmt(bt.stats(oos, fee, _years(oos)))}")

    pool = pd.concat([t for t in disc_oos if not t.empty], ignore_index=True) if disc_oos else pd.DataFrame()

    print(f"\n{'='*82}\nGENERALIZATION COINS (full series = out-of-sample)")
    gen = []
    for coin in GENERALIZE:
        tr = run_coin(coin, args.data, args.zz_k)
        if tr.empty:
            print(f"\n{coin}: no trades"); continue
        _decomp(tr, f"{coin}/binance")
        gen.append(tr)
        for fee in ("net_taker", "net_maker"):
            print(f"  [{fee[4:]:5}] {_fmt(bt.stats(tr, fee, _years(tr)))}")
    gen_pool = pd.concat(gen, ignore_index=True) if gen else pd.DataFrame()

    print(f"\n{'-'*82}\nVERDICT - does the hold-till-divergence mechanism transmit?")
    if not pool.empty:
        for fee in ("net_taker", "net_maker"):
            print(f"  discovery OOS  [{fee[4:]:5}]: {_fmt(bt.stats(pool, fee, _years(pool)))}")
    if not gen_pool.empty:
        for fee in ("net_taker", "net_maker"):
            print(f"  generalization [{fee[4:]:5}]: {_fmt(bt.stats(gen_pool, fee, _years(gen_pool)))}")
    print("  Bar: maker-positive AND generalizing, with the price leg (not just carry) contributing.")


if __name__ == "__main__":
    main()
