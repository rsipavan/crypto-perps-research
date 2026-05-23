"""structure.py - a structural-break fade on crypto perps + the inductive
structural research it needs.

A streaming RealtimeZigZag + StructuralBreakDetector + bilateral fade,
with the one change crypto demands: thresholds are ATR-RELATIVE (k * trailing mean
|log-return|), not fixed points, so they self-scale across coins (BTC ~$75k vs
DOGE ~$0.2) and across volatility regimes.

The research question (NOT a strategy yet): when a structural break fires, does it
FADE (false break - price reverts below the broken level) or CONTINUE? And which
OBSERVABLE confirmations - funding crowding, volume burst, taker/aggressor imbalance,
break extent, run-up - structurally separate the two? Confirmations must EMERGE from
the data, they are not assumed.

Read-only Binance USD-M public data. No lookahead: every feature at a break uses only
bars at/strictly before the break bar.

    python -m perps_research.structure --coins BTC ETH SOL DOGE AVAX
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

INTERVAL = "15m"
ATR_N = 96          # trailing bars for ATR (~24h at 15m)
ZZ_K = 2.0          # zigzag threshold = ZZ_K * trailing mean |log-return| (in price units)
SIG_RANGE_K = 0.5   # min break-bar range, in ATR units, to count the break
FWD_BARS = 16       # outcome horizon after a break (~4h at 15m)
VOL_WIN = 96        # trailing window for volume / taker baselines
FUND_Z_WIN = 90     # trailing settlements for funding z-score (~30d at 8h)


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], format="mixed", utc=True)
    return df.sort_values("time").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# zigzag + break detector, adapted for a per-bar (ATR) threshold
# --------------------------------------------------------------------------- #
class ZigZag:
    def __init__(self):
        self.confirmed: list[dict] = []
        self.cur = None
        self.direction = 0
        self.bhi = None
        self.blo = None

    def _classify(self, side, price):
        prior = None
        for p in reversed(self.confirmed):
            if p["side"] == side:
                prior = p; break
        if prior is None:
            return "H" if side == "HIGH" else "L"
        if side == "HIGH":
            return "HH" if price > prior["price"] else "LH"
        return "LL" if price < prior["price"] else "HL"

    def feed(self, bar, thr):
        t, h, l = bar["t"], bar["high"], bar["low"]
        if self.direction == 0:
            if self.bhi is None or h > self.bhi["price"]:
                self.bhi = {"t": t, "price": h, "side": "HIGH"}
            if self.blo is None or l < self.blo["price"]:
                self.blo = {"t": t, "price": l, "side": "LOW"}
            if self.bhi["price"] - self.blo["price"] >= thr:
                if self.bhi["t"] < self.blo["t"]:
                    first = self.bhi; self.cur = {"t": t, "price": l, "side": "LOW", "bar_t": t}; self.direction = -1
                else:
                    first = self.blo; self.cur = {"t": t, "price": h, "side": "HIGH", "bar_t": t}; self.direction = +1
                self.confirmed.append({**first, "label": self._classify(first["side"], first["price"]), "confirmation_t": t})
            return
        if self.direction > 0:
            if h > self.cur["price"]:
                self.cur = {"t": t, "price": h, "side": "HIGH", "bar_t": t}
            if t > self.cur["bar_t"] and self.cur["price"] - l >= thr:
                self.confirmed.append({"t": self.cur["t"], "price": self.cur["price"], "side": "HIGH",
                                       "label": self._classify("HIGH", self.cur["price"]), "confirmation_t": t})
                self.cur = {"t": t, "price": l, "side": "LOW", "bar_t": t}; self.direction = -1
        else:
            if l < self.cur["price"]:
                self.cur = {"t": t, "price": l, "side": "LOW", "bar_t": t}
            if t > self.cur["bar_t"] and h - self.cur["price"] >= thr:
                self.confirmed.append({"t": self.cur["t"], "price": self.cur["price"], "side": "LOW",
                                       "label": self._classify("LOW", self.cur["price"]), "confirmation_t": t})
                self.cur = {"t": t, "price": h, "side": "HIGH", "bar_t": t}; self.direction = +1


class BreakDetector:
    """BULL_BREAK when high > last LH; BEAR_BREAK when low < last HL. Once per regime.
    Anchors use only pivots confirmed strictly before the current bar (no lookahead)."""
    def __init__(self):
        self.zz = ZigZag()
        self.fired_bull = False
        self.fired_bear = False

    def feed(self, bar, thr):
        sigs = []
        self.zz.feed(bar, thr)
        new_LH = new_HL = None
        piv = self.zz.confirmed
        for p in reversed(piv):
            if p["confirmation_t"] >= bar["t"]:
                continue
            if p["label"] == "LH" and new_LH is None: new_LH = p
            if p["label"] == "HL" and new_HL is None: new_HL = p
            if p["label"] == "HH": new_LH = None
            if p["label"] == "LL": new_HL = None
            if (new_LH or new_HL) and len(piv) - piv.index(p) > 5:
                break
        if new_LH and bar["high"] > new_LH["price"] and not self.fired_bull:
            sigs.append(dict(kind="BULL_BREAK", i=bar["i"], t=bar["t"],
                             anchor=new_LH["price"], sig_high=bar["high"], sig_low=bar["low"]))
            self.fired_bull = True; self.fired_bear = False
        if new_HL and bar["low"] < new_HL["price"] and not self.fired_bear:
            sigs.append(dict(kind="BEAR_BREAK", i=bar["i"], t=bar["t"],
                             anchor=new_HL["price"], sig_high=bar["high"], sig_low=bar["low"]))
            self.fired_bear = True; self.fired_bull = False
        return sigs


# --------------------------------------------------------------------------- #
# panel + features
# --------------------------------------------------------------------------- #
def build(coin: str, data_dir: str | Path) -> pd.DataFrame:
    data_dir = Path(data_dir)
    kp = data_dir / f"{coin}_binance_klines_{INTERVAL}.csv"
    fp = data_dir / f"{coin}_binance_funding.csv"
    if not kp.exists():
        return pd.DataFrame()
    k = _read(kp)
    logret = np.log(k["close"]).diff()
    # ATR proxy in PRICE units = price * trailing mean |log-return| (scale/regime invariant).
    k["atr_logret"] = logret.abs().rolling(ATR_N, min_periods=ATR_N // 2).mean()
    k["atr_px"] = k["close"] * k["atr_logret"]
    # Threshold/decision ATR uses the PRIOR bar only (no peek at the deciding bar's close).
    k["atr_px_prev"] = k["atr_px"].shift(1)
    k["bar_range"] = k["high"] - k["low"]
    k["vol_burst"] = k["volume"] / k["volume"].rolling(VOL_WIN, min_periods=VOL_WIN // 2).mean()
    k["taker_frac"] = k["taker_buy_base"] / k["volume"].replace(0, np.nan)
    k["runup"] = np.log(k["close"]).diff(8)            # ~2h momentum into the bar
    # funding z (causal), asof-merged onto bars
    if fp.exists():
        f = _read(fp)[["time", "funding_rate"]]
        roll = f["funding_rate"].rolling(FUND_Z_WIN, min_periods=20)
        f["funding_z"] = (f["funding_rate"] - roll.mean()) / roll.std()
        k = pd.merge_asof(k, f[["time", "funding_z"]], on="time", direction="backward")
    else:
        k["funding_z"] = np.nan
    k["i"] = np.arange(len(k))
    k["t"] = k["time"]          # detector expects 't' (bar-time key)
    return k


def detect(k: pd.DataFrame) -> list[dict]:
    det = BreakDetector()
    out = []
    rows = k.to_dict("records")
    for b in rows:
        a = b["atr_px_prev"]
        thr = ZZ_K * a if pd.notna(a) and a > 0 else np.inf
        out.extend(det.feed(b, thr))
    return out


def label_and_feature(breaks: list[dict], k: pd.DataFrame) -> pd.DataFrame:
    """For each break: the fade outcome over FWD_BARS + the confirmation features
    known AT the break bar (no lookahead)."""
    close = k["close"].to_numpy()
    high = k["high"].to_numpy()
    low = k["low"].to_numpy()
    rows = []
    n = len(k)
    for b in breaks:
        i = b["i"]
        if i + FWD_BARS >= n:
            continue
        bull = b["kind"] == "BULL_BREAK"
        # fade direction: bull break -> SHORT, bear break -> LONG
        fwd_logret = np.log(close[i + FWD_BARS] / close[i])
        fade_ret = -fwd_logret if bull else fwd_logret
        # failed-break flag: did price return through the broken anchor within the horizon?
        if bull:
            reverted = bool(low[i + 1:i + 1 + FWD_BARS].min() < b["anchor"])
            extent = (b["sig_high"] - b["anchor"]) / b["anchor"]
        else:
            reverted = bool(high[i + 1:i + 1 + FWD_BARS].max() > b["anchor"])
            extent = (b["anchor"] - b["sig_low"]) / b["anchor"]
        r = k.iloc[i]
        atr = r["atr_px"] if r["atr_px"] and r["atr_px"] > 0 else np.nan
        rows.append(dict(
            kind=b["kind"], t=b["t"], i=i,
            fade_ret=fade_ret, fade_win=fade_ret > 0, reverted=reverted,
            funding_z=r["funding_z"],
            vol_burst=r["vol_burst"],
            taker_frac=r["taker_frac"],
            range_atr=r["bar_range"] / atr if atr else np.nan,
            extent_atr=(extent * r["close"]) / atr if atr else np.nan,
            runup_atr=r["runup"] / r["atr_logret"] if r["atr_logret"] else np.nan,
        ))
    return pd.DataFrame(rows)


FEATURES = ["funding_z", "vol_burst", "taker_frac", "range_atr", "extent_atr", "runup_atr"]


def characterize(df: pd.DataFrame, label: str):
    if df.empty:
        print(f"{label}: no breaks"); return
    n = len(df)
    rev = df["reverted"].mean()
    fw = df["fade_win"].mean()
    fr = df["fade_ret"].mean()
    print(f"\n{label}: breaks={n}  reverted={rev:.0%}  fade_win={fw:.0%}  "
          f"mean_fade_ret={1e4*fr:+.0f}bps")
    # Which features separate fade-WINS (reverted) from fade-LOSSES (continued)?
    win = df[df["fade_win"]]
    los = df[~df["fade_win"]]
    print(f"  {'feature':<11}{'win_mean':>10}{'lose_mean':>11}{'sep(d)':>9}")
    for f in FEATURES:
        w = win[f].dropna(); l = los[f].dropna()
        if len(w) < 5 or len(l) < 5:
            continue
        pooled = np.sqrt((w.var() + l.var()) / 2)
        d = (w.mean() - l.mean()) / pooled if pooled > 0 else np.nan   # Cohen's d
        print(f"  {f:<11}{w.mean():>10.3f}{l.mean():>11.3f}{d:>9.2f}")


def main():
    ap = argparse.ArgumentParser(description="Structural-break + confirmation research.")
    ap.add_argument("--coins", nargs="+", default=["BTC", "ETH", "SOL", "DOGE", "AVAX"])
    ap.add_argument("--data", default="data")
    args = ap.parse_args()

    print(f"structure: {INTERVAL} bars | zigzag thr = {ZZ_K}*ATR | break = BULL/BEAR | "
          f"fade outcome over {FWD_BARS} bars | sep(d)=Cohen's d (win vs lose)")
    alld = []
    for coin in args.coins:
        k = build(coin, args.data)
        if k.empty:
            print(f"\n{coin}: no data"); continue
        breaks = detect(k)
        df = label_and_feature(breaks, k)
        df["coin"] = coin
        alld.append(df)
        cov = f"{k['time'].iloc[0].date()}->{k['time'].iloc[-1].date()}"
        characterize(df, f"{coin} ({cov}, {len(k)} bars)")
    if alld:
        characterize(pd.concat(alld, ignore_index=True), "POOLED (all coins)")
        print("\nRead: |d|>=0.2 small, >=0.5 medium separation. A confirmation earns its place "
              "only if it separates fade-wins from losses CONSISTENTLY across coins, not just pooled.")


if __name__ == "__main__":
    main()
