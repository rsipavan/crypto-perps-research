"""Non-overlapping fade backtest with realized funding carry and a fee bracket.

Pre-registered rule (fixed from M1, not fitted): at a funding settlement where
|funding_z| >= z_thr, take a FADE position (short if funding is high, long if very
negative), hold `horizon_h` hours, exit. NON-OVERLAPPING: no new position opens until
the current one closes, so trades are independent — correct for statistics and faithful
to a single-unit-capital trader.

Costs are bracketed, since this dataset has no order book:
  - TAKER (pessimistic): cross the book, pay taker fee both sides.
  - MAKER (optimistic):  filled at mark, pay only maker fee — this captures the fee
    saving but NOT adverse selection / non-fill, which needs L2 data. The truth lies
    between the two; we report both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Hyperliquid fee tiers (fractions, per side).
TAKER_FEE = 0.00035   # 3.5 bps/side  -> 7 bps round-trip
MAKER_FEE = 0.00010   # 1.0 bps/side  -> 2 bps round-trip


def run(panel: pd.DataFrame, z_thr: float = 2.0, horizon_h: int = 24,
        mode: str = "fade", ac_thr: float = 0.0) -> pd.DataFrame:
    """Non-overlapping simulator. `mode` decides the position at each |z|>=z_thr event:
      - "fade":     short crowded longs / long crowded shorts  (pos = -sign(z))
      - "follow":   the opposite (momentum)                    (pos = +sign(z))
      - "adaptive": fade in a reverting regime (ret_ac < ac_thr), follow in a trending one.
    """
    col = f"r_fwd_{horizon_h}h"
    need = ["funding_z", col] + (["ret_ac"] if mode == "adaptive" else [])
    p = panel.dropna(subset=need).sort_values("time").reset_index(drop=True)
    if p.empty:
        return pd.DataFrame()

    t = p["time"]
    z = p["funding_z"].to_numpy()
    rfwd = p[col].to_numpy()           # log return entry -> exit (price leg)
    fr = p["funding_rate"].to_numpy()
    ac = p["ret_ac"].to_numpy() if "ret_ac" in p else None
    H = pd.Timedelta(hours=horizon_h)

    trades = []
    next_ok = None
    for i in range(len(p)):
        if abs(z[i]) < z_thr:
            continue
        ti = t.iloc[i]
        if next_ok is not None and ti < next_ok:
            continue
        s = 1.0 if z[i] > 0 else -1.0                        # sign of funding extreme
        if mode == "fade":
            pos = -s
        elif mode == "follow":
            pos = s
        elif mode == "adaptive":
            pos = -s if ac[i] < ac_thr else s                # revert->fade, trend->follow
        else:
            raise ValueError(f"unknown mode {mode!r}")
        exit_t = ti + H
        held = (t > ti) & (t <= exit_t)                      # funding settlements during hold
        carry = -pos * fr[held.to_numpy()].sum()             # collected when fading, paid when following
        price_ret = pos * rfwd[i]
        gross = price_ret + carry
        trades.append(dict(entry=ti, exit=exit_t, pos=pos, z=float(z[i]),
                           ret_ac=float(ac[i]) if ac is not None else np.nan,
                           price_ret=price_ret, carry=carry, gross=gross))
        next_ok = exit_t

    tr = pd.DataFrame(trades)
    if not tr.empty:
        tr["net_taker"] = tr["gross"] - 2 * TAKER_FEE
        tr["net_maker"] = tr["gross"] - 2 * MAKER_FEE
    return tr


def run_fade(panel: pd.DataFrame, z_thr: float = 2.0, horizon_h: int = 24) -> pd.DataFrame:
    """Back-compat wrapper used by M2 (validate.py)."""
    return run(panel, z_thr, horizon_h, mode="fade")


def stats(trades: pd.DataFrame, col: str, years: float) -> dict:
    """Risk/return summary for a trade-return column over a span of `years`."""
    if trades.empty or col not in trades:
        return dict(n=0)
    s = trades[col].to_numpy()
    n = len(s)
    if n == 0:
        return dict(n=0)
    mean, sd, tot = s.mean(), s.std(), s.sum()
    tpy = n / years if years and years > 0 else np.nan
    sharpe = (mean / sd * np.sqrt(tpy)) if sd > 0 and np.isfinite(tpy) else np.nan
    eq = np.cumprod(1 + s)
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    se = sd / np.sqrt(n) if n > 1 else np.nan
    tstat = mean / se if se and se > 0 else np.nan
    return dict(n=n, mean_bps=1e4 * mean, total_pct=100 * tot, hit=float((s > 0).mean()),
                sharpe=sharpe, maxdd_pct=100 * dd, t=tstat)
