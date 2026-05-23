"""M1 — funding-transmission study (the GATE).

Question: does funding extremity relate to the perp's FORWARD price move, with no
look-ahead? If high funding (crowded longs) precedes negative forward returns, the
"fade extreme funding + collect carry" thesis has a price tailwind. If returns are
flat or trend with funding, the only edge is mechanical carry — which must then clear
fees on its own.

This is exploratory (in-sample) stratification, NOT the validated backtest. The
pre-committed OOS / walk-forward test is M2. Output is a per-(coin,venue) table plus
a pooled read and a plain verdict.

    python -m perps_research.transmission --coins BTC ETH SOL --data data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .features import HORIZONS_H, Z_BINS, Z_LABELS, build_panel

VENUES = ["binance", "hl"]
TAKER_FEE = 0.0004  # 4 bps/side; round-trip = 8 bps


def stratify(panel: pd.DataFrame) -> pd.DataFrame:
    """Mean forward return + t-stat per funding-z bucket."""
    p = panel.dropna(subset=["funding_z"]).copy()
    p["bucket"] = pd.cut(p["funding_z"], Z_BINS, labels=Z_LABELS)
    rows = []
    for bucket in Z_LABELS:
        sub = p[p["bucket"] == bucket]
        row = {"bucket": bucket, "n": int(len(sub)),
               "ann_fund%": 100 * sub["ann_funding"].mean() if len(sub) else np.nan}
        for h in HORIZONS_H:
            s = sub[f"r_fwd_{h}h"].dropna()
            n = len(s)
            mean = s.mean() if n else np.nan
            se = s.std() / np.sqrt(n) if n > 1 else np.nan
            row[f"r{h}h_bps"] = 1e4 * mean if n else np.nan
            row[f"t{h}h"] = mean / se if (se and se > 0) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def spearman(panel: pd.DataFrame) -> dict[int, float]:
    """Rank corr(funding_z, forward return). Negative => reversion (fade works)."""
    p = panel.dropna(subset=["funding_z"])
    out = {}
    for h in HORIZONS_H:
        s = p.dropna(subset=[f"r_fwd_{h}h"])
        out[h] = s["funding_z"].corr(s[f"r_fwd_{h}h"], method="spearman") if len(s) > 30 else np.nan
    return out


def fade_preview(panel: pd.DataFrame, z_thr: float = 1.0, horizon: int = 24) -> dict:
    """In-sample net of a naive fade: short when funding_z high, long when low.
    net = price leg (+/- forward return) + carry collected over the horizon - fees."""
    p = panel.dropna(subset=["funding_z", f"r_fwd_{horizon}h"])
    sig = p[p["funding_z"].abs() >= z_thr]
    if sig.empty:
        return dict(n=0)
    pos = -np.sign(sig["funding_z"])                       # fade: short crowded longs
    frac = horizon / (24 * 365)
    price = pos * sig[f"r_fwd_{horizon}h"]
    carry = -pos * sig["ann_funding"] * frac               # collected when fading
    gross = price + carry
    net = gross - 2 * TAKER_FEE
    return dict(n=int(len(sig)), price_bps=1e4 * price.mean(), carry_bps=1e4 * carry.mean(),
                gross_bps=1e4 * gross.mean(), net_bps=1e4 * net.mean(),
                hit=float((net > 0).mean()))


def main() -> None:
    ap = argparse.ArgumentParser(description="M1 funding-transmission study.")
    ap.add_argument("--coins", nargs="+", default=["BTC", "ETH", "SOL"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--z-thr", type=float, default=1.0, help="|z| threshold for fade preview")
    args = ap.parse_args()

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:8.2f}")

    panels: dict[str, pd.DataFrame] = {}
    for coin in args.coins:
        for venue in VENUES:
            panel = build_panel(coin, venue, args.data)
            if panel.empty:
                print(f"[skip] {coin}/{venue}: data files missing")
                continue
            panels[f"{coin}/{venue}"] = panel

            tbl = stratify(panel)
            rho = spearman(panel)
            cov = f"{panel['time'].iloc[0].date()} -> {panel['time'].iloc[-1].date()}"
            print(f"\n{'='*78}\n{coin}/{venue}   events={len(panel)}   {cov}")
            print(tbl.to_string(index=False))
            print("  spearman(funding_z, fwd_ret):  " +
                  "  ".join(f"{h}h={rho[h]:+.3f}" for h in HORIZONS_H) +
                  "   (negative = reversion / fade tailwind)")
            for h in HORIZONS_H:
                fp = fade_preview(panel, args.z_thr, h)
                if fp.get("n"):
                    print(f"  fade |z|>={args.z_thr} @ {h:>2}h: n={fp['n']:>5}  "
                          f"price={fp['price_bps']:+7.1f}  carry={fp['carry_bps']:+6.1f}  "
                          f"gross={fp['gross_bps']:+7.1f}  net(after 8bps)={fp['net_bps']:+7.1f} bps  "
                          f"hit={fp['hit']:.0%}")
            tbl.to_csv(Path(args.data) / f"transmission_{coin}_{venue}.csv", index=False)

    if not panels:
        print("\nNo panels built — run the fetch first.")
        return

    # Pooled read per venue (z-scores are comparable across coins).
    print(f"\n{'#'*78}\nPOOLED READ")
    summary_rows = []
    for venue in VENUES:
        ps = [p for k, p in panels.items() if k.endswith(f"/{venue}")]
        if not ps:
            continue
        pooled = pd.concat(ps, ignore_index=True)
        rho = spearman(pooled)
        line = {"venue": venue, "events": len(pooled)}
        for h in HORIZONS_H:
            line[f"rho_{h}h"] = rho[h]
        for h in HORIZONS_H:
            fp = fade_preview(pooled, args.z_thr, h)
            line[f"net_{h}h_bps"] = fp.get("net_bps", np.nan)
        summary_rows.append(line)
    summary = pd.DataFrame(summary_rows)
    print(summary.to_string(index=False))
    summary.to_csv(Path(args.data) / "transmission_summary.csv", index=False)

    # Plain verdict from pooled 24h numbers.
    print(f"\n{'-'*78}\nVERDICT (pooled, 24h, exploratory in-sample):")
    for _, r in summary.iterrows():
        rho24 = r.get("rho_24h", np.nan)
        net24 = r.get("net_24h_bps", np.nan)
        direction = ("reversion (fade tailwind)" if rho24 < -0.02 else
                     "momentum (fade headwind)" if rho24 > 0.02 else "no price relationship")
        tradeable = "clears 8bps cost" if (pd.notna(net24) and net24 > 0) else "does NOT clear cost"
        print(f"  {r['venue']:>7}: price-funding link = {direction} (rho={rho24:+.3f}); "
              f"naive fade net@24h = {net24:+.1f}bps -> {tradeable}.")
    print("\nNote: in-sample. A positive read here only earns an M2 pre-committed OOS / "
          "walk-forward test; a null here is a documented result, not a failure.")


if __name__ == "__main__":
    main()
