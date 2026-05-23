"""No-lookahead feature panel for the funding-transmission study.

Builds, per (coin, venue), an event-indexed panel where each row is a funding
SETTLEMENT. The signal columns (funding rate, annualized funding, trailing
funding z-score) use only information available AT OR BEFORE the settlement.
The forward-return columns are the prediction *targets* (they look ahead by
construction — that is allowed; the no-lookahead rule applies to the signal).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Forward horizons (hours) over which we measure the perp's price move.
HORIZONS_H = [8, 24, 72]

# Trailing funding z-score buckets. Thresholds are fixed (not data-derived
# from the full sample), so the bucketing is causal.
Z_BINS = [-np.inf, -2, -1, -0.25, 0.25, 1, 2, np.inf]
Z_LABELS = ["z<-2", "-2..-1", "-1..-.25", "-.25..25", ".25..1", "1..2", "z>2"]

# (funding_file, price_file) templates, and funding settlements per day.
VENUE = {
    "binance": dict(
        funding="{coin}_binance_funding.csv",
        price="{coin}_binance_klines_{interval}.csv",
        per_day=3,        # funding every 8h
        z_window=90,      # ~30 days of settlements
    ),
    "hl": dict(
        funding="{coin}_hl_funding.csv",
        price="{coin}_hl_candles_{interval}.csv",
        per_day=24,       # funding hourly
        z_window=720,     # ~30 days of settlements
    ),
}


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], format="mixed", utc=True)
    return df.sort_values("time").reset_index(drop=True)


def build_panel(coin: str, venue: str, data_dir: str | Path,
                price_interval: str = "1h", ac_window: int = 60) -> pd.DataFrame:
    """Return the event panel for one (coin, venue), or empty if files missing.

    `ac_window` = lookback (in price bars) for the trailing lag-1 return-autocorrelation
    discriminator (`ret_ac`): >0 => trending regime, <0 => mean-reverting regime. Causal.
    """
    cfg = VENUE[venue]
    data_dir = Path(data_dir)
    fpath = data_dir / cfg["funding"].format(coin=coin)
    ppath = data_dir / cfg["price"].format(coin=coin, interval=price_interval)
    if not fpath.exists() or not ppath.exists():
        return pd.DataFrame()

    funding = _read_csv(fpath)
    price = _read_csv(ppath)[["time", "close"]].rename(columns={"close": "px"})
    if funding.empty or price.empty:
        return pd.DataFrame()

    # Trailing lag-1 autocorrelation of bar returns (causal: uses only past+current bars).
    lr = np.log(price["px"]).diff()
    price["ret_ac"] = lr.rolling(ac_window, min_periods=ac_window // 2).corr(lr.shift(1))

    ann = cfg["per_day"] * 365
    f = funding[["time", "funding_rate"]].copy()
    f["ann_funding"] = f["funding_rate"] * ann

    # Causal trailing z-score: rolling stats use only past + current settlements.
    win = cfg["z_window"]
    roll = f["funding_rate"].rolling(win, min_periods=max(20, win // 4))
    f["funding_z"] = (f["funding_rate"] - roll.mean()) / roll.std()

    # Perp close at the settlement instant t (last close at/before t).
    f = pd.merge_asof(f, price, on="time", direction="backward").rename(columns={"px": "px_t"})

    # Forward perp close at t+h for each horizon (the prediction target).
    for h in HORIZONS_H:
        tgt = pd.DataFrame({"time": f["time"] + pd.Timedelta(hours=h)}).sort_values("time")
        m = pd.merge_asof(tgt, price, on="time", direction="backward")
        with np.errstate(divide="ignore", invalid="ignore"):
            f[f"r_fwd_{h}h"] = np.log(m["px"].values / f["px_t"].values)
        # null out rows whose horizon runs past the end of the price series
        last_px_time = price["time"].iloc[-1]
        f.loc[f["time"] + pd.Timedelta(hours=h) > last_px_time, f"r_fwd_{h}h"] = np.nan

    f["coin"] = coin
    f["venue"] = venue
    return f
