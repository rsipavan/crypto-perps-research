# crypto-perps-research

## TL;DR (for a reviewer with 30 seconds)

A disciplined, **public-data** search for a tradeable edge in crypto perpetual futures —
across **funding/basis**, **structural breaks**, and **order-flow microstructure** (down to
the L1 passive book). Every apparent edge is put through three pre-committed kill-tests:

> **① don't-pool** &nbsp;·&nbsp; **② fresh-coin / time-OOS** &nbsp;·&nbsp; **③ no-lookahead, cost-aware execution**

**Verdict:** at the 1m–4h horizon these perps are **directionally near-efficient**. The one
asymmetry that survives the first two tests — *against-trend sweeps continue* — generalizes in
sign to never-trained coins but shrinks to **breakeven net of maker cost**. No null was buried;
no in-sample number was promoted to a "strategy."

**Why a reviewer should care:** this is exactly the screening signal builder-first crypto-quant
JDs ask for — slippage/funding-aware backtests, walk-forward + fresh-coin OOS, microstructure
reasoning, clean reproducible Python — applied with the judgment to **kill its own ideas**. The
repo is the kill-process, not a pitch. → jump to [**Project bottom line**](#project-bottom-line).

---

A research artifact: does a **funding-rate / basis edge** exist on crypto perpetual
futures, and does it survive honest, look-ahead-free, cost-aware validation?

This is a *research* project on **public market data only** — no live trading, no
capital deployed, no exchange account. The deliverable is a clean repo + a short
writeup that answers the edge question with out-of-sample evidence, whether the
answer is a validated edge or a documented null.

---

## Why this exists (what it's for)

This artifact is built to match the three things that recur in nearly every
builder-first crypto-quant job description (2026):

1. **A slippage-and-funding-aware backtest with realistic fills + walk-forward / OOS
   validation.** Cited in almost every JD, usually with explicit skepticism toward
   suspiciously high backtested returns.
2. **Market-microstructure / order-flow reasoning.**
3. **Funding-rate arbitrage / basis trading on perps** — repeatedly named as *the*
   legitimate institutional crypto edge.

The methodology here (pre-committed train/test, no-lookahead accounting, honest
fills, and a willingness to publish a null) is the screening signal those firms
are looking for.

---

## Non-goals (explicit)

- No live trading. No capital. No exchange/wallet account. Public REST data only.
- Not financial advice. Not a signal service.
- No leverage modeling beyond what's needed to account for funding cashflows.

---

## Data sources (verified live, public, no auth — 2026-05)

| Source | Endpoint | What we pull | Cadence |
|--------|----------|--------------|---------|
| Binance USD-M | `GET /fapi/v1/fundingRate` | funding rate + mark price history | every 8h |
| Binance USD-M | `GET /fapi/v1/klines` | perp OHLCV + trades + taker-buy volume | 1h (configurable) |
| Hyperliquid | `POST /info {"type":"fundingHistory"}` | funding rate + premium | 1h |
| Hyperliquid | `POST /info {"type":"candleSnapshot"}` | perp OHLCV + trades | 1h (configurable) |
| Hyperliquid | `POST /info {"type":"metaAndAssetCtxs"}` | live universe, OI, mark/oracle px | snapshot |

Two venues with **different funding cadences (8h vs 1h)** is deliberate — it enables
the cross-venue dispersion test (H3) and guards against single-venue artifacts.

Fetch layer: `src/perps_research/fetch.py` (working). Run:

```bash
pip install -e .
python -m perps_research.fetch --symbols BTC ETH --days 365 --out data
```

Writes normalized, UTC-stamped CSVs to `data/` plus a `manifest.json` recording
exactly what was fetched, when, and row counts (provenance hygiene).

---

## Hypotheses to test (NOT assertions — each gets an honest verdict)

- **H1 — Funding carry / mean-reversion.** When funding is extreme-positive (crowded
  longs paying shorts), short the perp to (a) *collect* funding and (b) capture
  mean-reversion of the premium. Symmetric on extreme-negative. The core "funding
  edge" the JDs name.
- **H2 — Basis carry.** Perp mark vs spot/oracle index; persistent basis = harvestable
  carry. Tests whether the premium is a tradeable signal vs. just compensation for risk.
- **H3 — Cross-venue funding dispersion.** Binance-vs-Hyperliquid funding divergence as
  a signal (and a sanity check that any H1/H2 result isn't a venue artifact).
- **H4 — Funding as a positioning feature** for short-horizon directional returns
  (the momentum/fade lens): does extreme funding *lead* price, or only confirm it?

---

## Validation protocol (the part that matters)

The point of this repo is not a strategy — it's that the strategy is validated the
way a serious desk validates. Rules, pre-committed:

1. **Pre-committed train/test split.** Decide the split (e.g. first 60% in-sample to
   fix parameters, last 40% out-of-sample held out) *before* looking at OOS results.
   Walk-forward as the robustness check.
2. **No look-ahead.** A signal computed from a funding print that settles at time `t`
   may only act on bars at `t+1` or later. Funding is known *at settlement*, not before.
   Every feature is timestamped to when it was actually observable.
3. **Honest fills.** Entries/exits at the next-bar open (or a conservative posted level),
   never at the signal bar's close.
4. **Cost-aware PnL.** Per-trade PnL = price PnL **+ funding cashflows over the holding
   period** − taker fees (model ~0.04% Binance / ~0.045% HL, configurable) − slippage
   (configurable, stress-tested). For a funding-carry strategy, funding is the *whole
   point* — model it explicitly, settlement by settlement.
5. **Report risk-adjusted, not headline.** Sharpe, max drawdown, hit-rate, trade count,
   funding-vs-price PnL decomposition. A high return on 6 trades is not a result.
6. **Publish the null.** If the edge dies under honest fills or OOS, that gets documented
   with the mechanism (theta/funding-drag analog, regime dependence, cost collapse).
   A clean, well-reasoned null is a portfolio asset, not a failure.

---

## Repo structure

```
crypto-perps-research/
├── README.md
├── requirements.txt
├── data/                     # fetched CSVs + aggregated bars (gitignored; regenerated)
└── src/perps_research/
    ├── fetch.py              # public-data fetch (Binance + Hyperliquid funding/OHLCV)
    ├── features.py           # funding/basis/dispersion features (no-lookahead)
    │
    │   # Part I — funding / basis
    ├── transmission.py       # M1  funding→price transmission study
    ├── backtest.py           # M2  cost + funding-aware, next-bar-fill simulator
    ├── validate.py           # M2  pre-committed split + walk-forward harness
    ├── discriminator.py      # v2  reversion-vs-momentum discriminator (falsified)
    │
    │   # Part II — structural-break / AMD
    ├── structure.py          # S1  ATR-relative zigzag + break detector + confirmations
    ├── mechanism.py          # S2  trend-conditioned reversion mechanism
    ├── cryptofade.py         # S3  faithful hold-till-divergence port
    ├── verify_mechanism.py   # S4  pre-registered OOS + fresh-coin test
    ├── dynamics.py           # S5  liquidity-sweep reclaim-speed study
    ├── sweep_oos.py          # S6  implementation-faithful test (look-ahead kill)
    │
    │   # Part III — order flow, swing structure, L1 book
    ├── flow_fetch.py         # S7  aggTrades dumps → 1-min flow bars
    ├── flow_research.py      # S7  order-flow discrimination at sweeps
    ├── smc_research.py       # S8  SMC/ICT confirmation filters
    ├── sweep_anatomy.py      # S9  sweep forward-behaviour (observational)
    ├── swing_anatomy.py      # S9  swing-leg structure (size/retrace/memory)
    ├── swing_regime.py       # S9  swing magnitude / volatility clustering
    ├── l1_fetch.py           # S10 bookTicker dumps → 1-min top-of-book bars
    ├── book_anatomy.py       # S10 passive-book discrimination at sweeps
    │
    │   # S11 — the one local asymmetry (don't-pool + OOS)
    ├── sweet_spot.py         # S11 OOS-guarded sweet-spot hunt over sweep conditions
    ├── follow_oos.py         # S11 follow-against-trend implementation test (train/test + controls)
    ├── fill_real.py          # S11 passive-fill realism stress
    └── depth_fetch.py        # (parked) multi-level bookDepth fetcher — untested tier
```

---

## Milestones

1. **M0 — Data (done once fetch runs at scale).** Pull 1–2y of BTC/ETH (+ a few alts)
   funding + OHLCV from both venues. Sanity-check coverage, gaps, timestamp alignment.
2. **M1 — Edge-transmission study.** Before building any strategy: does extreme funding
   actually relate to forward returns / premium reversion? Plot, stratify, quantify. This
   is the *gate* — if nothing transmits, the artifact becomes an honest microstructure null.
3. **M2 — Backtest + OOS.** Implement the cleanest surviving hypothesis with the full
   honest-fills + funding accounting, run the pre-committed split + walk-forward.
4. **M3 — Writeup.** Repo README result section + a 3-sentence signal summary (template
   below). Verdict stated plainly; risks and what would break it stated plainly.

---

## Definition of done

- The edge-transmission question is answered with OOS evidence.
- Funding + fees + slippage modeled explicitly; results are robust to a slippage stress.
- A **3-sentence signal summary** a hiring quant can read in 20 seconds:
  > *Signal:* [what is observed]. *Action:* [what you do, at what fill]. *Edge:* [the
  > risk-adjusted result OOS, and the one condition under which it breaks].
- Either a validated edge **or** a documented null with mechanism — both ship.

---

---

## M1 results — funding-transmission study (exploratory, in-sample)

Data: BTC/ETH/SOL, both venues, fetched 2026-05-23. Binance = full 365d; Hyperliquid
price = ~209d (2025-10-27 → 2026-05-23; HL retains ~5000 hourly candles). Run:
`python -m perps_research.transmission --coins BTC ETH SOL`.

**Verdict: AMBER.** A funding→price reversion signal exists but is *weak, cost-gated,
and not universal*. It does not earn a broad green light; it earns a *scoped* M2 OOS test.

What the data says:
- **Sign is consistently reversion.** Pooled Spearman(funding_z, forward return) at 24h is
  negative on both venues (Binance −0.026, HL −0.039): high funding → modestly lower forward
  returns, as the "crowded longs" thesis predicts. But the magnitude is tiny.
- **Friction is the gate.** A naive fade across all |z|≥1 events does **not** clear an 8bps
  round-trip taker cost (Binance −3.6bps, HL +1.5bps net @24h). The mechanical carry is small
  (a few bps over 24h); the price leg is where the money would be, and taker fees eat it.
- **One real pocket: BTC on Hyperliquid, extreme funding (|z|≥2), short horizon.**
  net ≈ **+15bps @8h / +30bps @24h** (n=289, hit 46–52%) after the 8bps cost. SOL/HL is
  marginally positive (+8bps @8h). **ETH/HL goes the *other* way** (momentum, large negative) —
  so this is not a universal funding law; it's coin/venue/regime-specific.

Honest caveats (why this is M1, not a result to trade):
- **In-sample / discovery.** The extreme-bucket pocket was *found* by looking at the whole
  window. That is exactly what M2's pre-committed OOS / walk-forward must test.
- **Overlapping forward windows** (events 1h apart, 24h look-forward) inflate t-stats and
  hit-rates. M2 must use non-overlapping samples or a block bootstrap.
- **HL price = ~209d only.** HL bucket counts include funding events outside the price window;
  return stats use the overlap. M2 should fetch HL 4h candles for full-year coverage.

The takeaway that *is* a finding: **the edge, if real, lives in the extreme-funding tail and is
decided by execution cost** — a taker can't capture it, a maker/passive fill plausibly can. That
mirrors the well-known result that funding/basis carry is thin and execution-sensitive, and points
M2 at: BTC (+SOL) on HL, |z|≥2, ≤24h, **maker-fill** assumption, non-overlapping OOS.

Per-bucket tables: `data/transmission_*.csv`. Pooled summary: `data/transmission_summary.csv`.

---

## M2 results — pre-committed OOS / walk-forward (the validated test)

Pre-registered rule, fitted on nothing: **HL, |funding_z|≥2, hold 24h, fade,
non-overlapping trades**, costs bracketed taker (3.5bps/side) vs maker (1bps/side; the
optimistic bound — fill at mark, ignores adverse selection). Full-year 4h HL price.
Run: `python -m perps_research.validate`.

**Verdict: the naive universal rule is NOT a validated edge — but the OOS test isolated a
narrow, robust residual and produced a clean kill.**

| Coin | IS (taker) | OOS (taker) | OOS Sharpe | Walk-fwd |
|------|-----------|-------------|-----------|----------|
| **BTC/hl** | +31bps, Sh 1.56 | **+31bps, hit 55%** | **+1.12** | 4/5 positive |
| SOL/hl | +87bps, Sh 1.91 | **−34bps** (collapses) | −0.90 | 2/5 |
| ETH/hl | −117bps | −32bps | −0.88 | 0/5 |
| Pooled BTC+SOL | +57bps, Sh 2.33 | **+1.0bps (≈flat)** | +0.04 | 5/5 |
| **Generalization** DOGE | — | +22bps, hit 52% | +0.50 | — |
| **Generalization** AVAX | — | −47bps | −1.28 | — |
| Pooled generalization | — | **−14bps (negative)** | −0.50 | — |

What the OOS test established:
- **It killed the most attractive in-sample result.** SOL looked best in-sample (+87bps/trade,
  Sharpe 1.9) and *collapsed* out-of-sample (−34bps, Sharpe −0.9). That is exactly what a
  pre-committed split is for — without it, SOL would have been "discovered" as the edge.
- **The edge is coin-specific, not universal.** At funding extremes some perps mean-revert
  (BTC robustly, OOS Sharpe ~1.1; DOGE moderately, +22bps on never-seen data) and others
  *trend* (ETH and AVAX both large-negative — the fade is the wrong sign for them). The naive
  rule has no way to tell which, so pooled it washes to ~flat after costs and **fails to
  generalize** (pooled generalization −14bps).
- **Taker vs maker barely matters at this z-threshold.** Trades are infrequent (non-overlapping,
  ~30–50/coin/yr), so the per-trade fee saving is small relative to the price move — the result
  is dominated by signal, not execution. (The taker/maker gap was the live question at |z|≥1;
  at |z|≥2 it's second-order.)

**Bottom line (3-sentence summary):**
> *Signal:* Hyperliquid funding pushed ≥2 trailing-σ from its own mean. *Action:* fade it
> (short crowded longs / long crowded shorts), 24h hold, non-overlapping. *Edge:* it is **not a
> universal edge** — pooled OOS is flat after costs and it does not generalize; only some coins
> (BTC, DOGE) mean-revert at funding extremes while others (ETH, AVAX) trend, so the result
> survives only as a per-coin phenomenon, with BTC the one robust OOS case (Sharpe ~1.1).

The honest residual + the real next question: the heterogeneity *is* the finding. A naive
"funding is crowding, so fade" rule is too blunt; the missing ingredient is a **per-coin (or
per-regime) reversion-vs-momentum discriminator**. That — not more parameter tuning on this
rule — is the next hypothesis. The cleanest true-OOS remains a forward paper-test on data no
part of this study has seen.

---

## v2 results — reversion-vs-momentum discriminator (FALSIFIED)

If the edge is coin-specific, can a *causal* feature predict which coins revert vs trend at
funding extremes? Pre-registered rule (not tuned): discriminator = sign of trailing lag-1
return autocorrelation (60-bar, 4h). `ret_ac < 0` → reverting → fade; `ret_ac ≥ 0` → trending →
follow; switch per event ("adaptive"). Everything else as M2. Run:
`python -m perps_research.discriminator`.

**Verdict: FALSIFIED — the discriminator does not generalize.**

| Pool (maker) | fade | follow | **adaptive** |
|---|---|---|---|
| Discovery OOS (BTC/SOL/ETH) | −8bps, Sh −0.36 | +4bps | **+16bps, Sh +0.74** |
| **Generalization (DOGE/AVAX, never seen)** | −9bps | +5bps | **−41bps, Sh −1.44** |

The adaptive rule looked *better* on discovery-OOS (+16 vs −8bps) but **collapsed on fresh
coins (−41bps, worse than the static fade)**. A gain that appears near the discovery set and
reverses on never-seen data is the textbook signature of an artifact, not an edge.

Why it fails (mechanism, not just a number): trailing return autocorrelation is ≈0 for *every*
coin (BTC −0.001, SOL +0.031, ETH +0.032, DOGE +0.051, AVAX +0.015) — there is no real regime
signal to read, so the discriminator is classifying on noise. It misclassified DOGE outright:
DOGE *reverts* (fade +27bps) but the rule mostly *followed* it (−81bps). This reproduces a prior
result in another market (a trailing-regime discriminator that also flipped sign and
failed to generalize) — the same lesson in a new asset class.

---

# Part II — structural-break / AMD research

A second thread: a structural-break / false-break fade on crypto perps — and, instead of
assuming a break-fade works, research the data structurally to find what actually drives
reversion. This became an Accumulation–Manipulation–Distribution (AMD)
study. Each step is no-lookahead (streaming detector, prior-bar ATR threshold) and tested per
coin, never pooled.

### S1 — structural breaks: premise holds, naive confirmations dead (`structure.py`)
ATR-relative zigzag break detector, ~2,800 breaks/coin/yr. **83–88% of breaks "revert"** (price
tags back through the broken level within 4h) — the false-break premise is present in crypto.
But a fixed-horizon fade has **~0 directional edge** (50–52% win), and **none** of the obvious
confirmations (funding crowding, volume burst, taker/aggressor imbalance, break extent, run-up)
separate winning from losing fades (all |Cohen's d| ≤ 0.07). Premise yes; naive confirmations no.

### S2 — mechanism: counter-trend reverts, with-trend continues (`mechanism.py`)
Conditioning on trend context (not pooling) surfaced the edge the pooled view hid: **counter-trend
large breaks revert** (peak fade ≈ +12 to +17bps at ~2–4h on ETH/SOL/DOGE/AVAX) while **with-trend
breaks continue** (negative). BTC (most efficient) shows nothing. Pooling washes it to ~0 — the
edge lived in one cell.

### S3 — faithful hold-till-divergence port does NOT transmit (`cryptofade.py`)
Porting the real mechanism (bilateral-trigger entry + hold-till-divergence) gave **negative
discovery OOS** (−12bps taker pooled), **sign-flips across coins**, maxDD 40–77%, and a **19h mean
hold** — in a 24/7 market with no session reset, hold-till-divergence becomes a slow directional
bet, not a tight fade. Ported the code, not the character.

### S4 — OOS verification of the counter-trend fade: real, but doesn't generalize (`verify_mechanism.py`)
Pre-registered rule (fade counter-trend large breaks, 2h hold, open-to-open fills), "large"
threshold frozen on the train split. **Discovery time-OOS:** counter-trend +7.5bps maker
(t = +2.78); with-trend control −4.2 (t = −1.81) — sign separation is real (ETH/SOL strong).
**Fresh coins (LINK/ADA/XRP), never examined:** +0.4bps maker / −4.6 taker — **does not
generalize, maker-only, not taker-tradeable.** The fresh-coin test caught the degradation.

### S5 — liquidity-sweep dynamics: RECLAIM SPEED is the discriminator (`dynamics.py`) ⭐
Pure observational study (no fixed config — let the data define the rule). Watching every
liquidity takeout (price exceeds a prior swing level), conditioned on how the sweep resolves:

| takeout type | h=1 | h=2 | h=8 | h=24 | reads as |
|---|---|---|---|---|---|
| **fast reclaim (≤2 bars)** | +15→+20 | +21→+27 | +24→+29 | +20→+24 | **manipulation → reverts, immediate + persistent** |
| **never reclaimed** | −35→−46 | −55→−73 | −105→−139 | −140→−165 | **distribution → continues, runs** |
| penetration alone | ~0 | ~0 | ~0 | ~0 | depth alone = noise |

- **Reclaim speed**, not penetration or trend, is the separator. A sweep that closes back inside
  within ~2 bars reverses immediately (+15–29bps at h=1) and **holds flat for hours**; a sweep
  that never reclaims runs (the AMD "distribution" leg).
- **Universal across all 8 coins**, including the 3 fresh ones — strong evidence of a real
  mechanism, not selection. This is the operationalization of AMD: *manipulation = sweep
  reclaimed ≤2 bars; distribution = sweep that holds.*
- **Caveat (decides tradeability):** reclaim is only known 1–2 bars *after* the takeout, so an
  actionable rule must enter at the **decision bar**, not the takeout — verified in S6 ↓.

### S6 — implementation-faithful verification: the sweep edge is a LOOK-AHEAD ARTIFACT (`sweep_oos.py`) ⛔
The decisive test, built carefully (decision-bar entry, honest fills, slippage stress, time-OOS +
fresh coins):

| entry | discovery TEST | fresh coins | reads as |
|---|---|---|---|
| **NAIVE** (at takeout — tainted) | +16bps, Sharpe +15, hit 58% | +19bps, Sharpe +12 | a fantasy |
| **CAREFUL** (decision bar), maker | −0.4bps (t −0.23) | −1.8bps | dead |
| **CAREFUL**, taker | −5.4bps (t −3.31) | −6.8bps | dead |
| **CAREFUL** + slippage | −4 to −16bps | −6 to −17bps | dead |

The entire +20–30bps lived in the **1–2 bar reclaim move itself** — unreachable, because you only
know it's a reclaim *after* it happens. Enter when you actually can (gross ≈ +1.6bps discovery /
+0.2bps fresh) and there is **nothing left** after any cost. The "flat persistent path" that
looked encouraging was front-loaded into the snap; after it, flat = no capturable residual.
**Verdict: look-ahead artifact, not a tradeable edge** — the exact trap that flatters most retail
"liquidity-sweep" backtests, caught by entering only once the signal is actually known.

---

# Part III — order flow, the swing-structure mechanism, and the L1 book

Parts I–II ended pointing at "data this study did not use (true L2 / order-flow)." Part III
goes there — and, more importantly, stops the test-a-feature treadmill to ask the prior
question inductively: *what is the core behaviour of a sweep, and does the market's swing
structure even contain directional information?* All steps no-lookahead, per coin, never pooled.

### S7 — order flow at the sweep does not separate reversal from continuation (`flow_fetch.py`, `flow_research.py`)
Trade-level order flow (Binance futures `aggTrades` daily dumps → 1-min flow bars: aggressive
buy/sell volume, large-print volume, trade count), BTC/SOL/DOGE, 61 days. At each sweep,
signed-by-direction flow features known at the sweep bar:

| flow feature (at sweep) | BTC d | SOL d | DOGE d |
|---|---|---|---|
| aggressive imbalance | +0.06 | +0.06 | +0.09 |
| large-print imbalance | +0.06 | +0.09 | +0.05 |
| volume burst | +0.04 | −0.01 | +0.02 |
| absorption proxy | −0.06 | −0.07 | −0.07 |

All |d| ≤ 0.09, far below the 0.2 "some separation" bar; reversal-win ~52–54%. Executed
aggression carries no contemporaneous signal.

### S8 — SMC / ICT confirmations don't survive either (`smc_research.py`)
Harvested the confirmation rules popular TradingView SMC/ICT strategies layer onto a raw sweep
and tested them as no-lookahead filters (not trusting their backtests): premium/discount
location, equal-high/low cluster, rejection wick, same-bar reclaim, killzone timing. All flat or
slightly *contrary* (best was BTC premium/discount d=0.19 — sub-threshold and not holding on
SOL/DOGE). Killzone win-rate was identical in vs out: crypto is 24/7, so ICT's FX/equity session
windows have no reason to transmit, and don't.

### S9 — the core behaviour, inductively: a sweep is an efficient, symmetric event (`sweep_anatomy.py`, `swing_anatomy.py`, `swing_regime.py`)
Instead of testing more features, *described* what the data does — per coin, ~20k sweeps across
5-min and 1-min bars:

- **Sweep behaviour.** Price overshoots a level by ~0.9 ATR; ~50% reclaim within one bar, ~78%
  within 40 min. The forward-return distribution is **symmetric and zero-centred** (40-min
  quantiles ≈ −40 / +1 / +40 bps). Reverts and continuations are equal-magnitude (~52% revert at
  +22bps vs ~46% continue at −23bps). Eventual winners and losers are **mirror images that
  diverge from the first minute** — no early tell, no reachable window.
- **Swing structure = a directionally memoryless random walk.** Legs between pivots: up legs ≈
  down legs (~5.6 ATR median), each retraces ~100% of the prior, overshoot-vs-fall-short is
  48/52, HH/LH/HL/LL are uniform (~25% each), and **P(HH | previous high was HH) = P(HH) = 47%** —
  a higher-high gives no information about the next high.
- **The only regularity is volatility clustering, and it's just ATR.** Raw %-swing
  autocorrelation is +0.3, but after normalising by trailing ATR it's +0.12 at lag 1 and ~0 by
  lag 2; regime run-lengths (2.1) match the random baseline (2.0); compression does not resolve
  into expansion. No AMD-style accumulation/distribution *phases* beyond noise — volatility is
  simply sticky, which ATR already encodes.

This is *why* every directional test nulled: the structure a break/fade needs — directional
memory — is not present.

### S10 — the decisive layer: the L1 passive book is symmetric too (`l1_fetch.py`, `book_anatomy.py`)
The one orthogonal source left: resting bid/ask size is intent that has not yet printed as price
or trades. Binance futures `bookTicker` top-of-book (best bid/ask price + size, every update →
1-min features), SOL, Feb 2024 (~42k minutes, 775 sweeps; daily `bookTicker` dumps cover
2023-05 → 2024-03). Same event (51% reversal-win, symmetric fan). At the sweep:

| book feature (at sweep) | win | lose | d |
|---|---|---|---|
| signed imbalance | −0.029 | −0.016 | −0.07 |
| swept-side passive size vs baseline | 1.027 | 0.953 | +0.08 |
| spread vs baseline | 1.114 | 1.114 | 0.00 |

And the book **does not move before price**: signed-imbalance and swept-side-size paths from 3
bars before to 1 bar after the sweep show no divergence between eventual winners and losers. The
faintest hint (swept-side passive +0.08 — a whisper of absorption) is a quarter of the threshold
and single-coin. The passive book carries no actionable asymmetry.

*Scope: L1 = top-of-book, one venue, one month. Full multi-level depth (`bookDepth`, available
2023-01 → 2024-05) is the only untested tier; given top-of-book and every other layer are
efficient, the prior that it holds a clean tradeable asymmetry is low.*

### S11 — the one local asymmetry: against-trend sweeps continue (real, but un-bankable) (`sweet_spot.py`, `follow_oos.py`, `fill_real.py`)
S7–S10 all read the *pooled* sweep — and pooling can wash out a local edge to zero. So before
concluding "efficient," I ran the harder version of the question: an **OOS-guarded sweet-spot
hunt** (`sweet_spot.py`) — discretise no-lookahead sweep conditions (penetration, short/long
trend, run-up, volatility, flow imbalance, time-of-day) on a TRAIN time-slice, find the corner
whose reversal-rate is furthest from the 50% base, then re-check it on a held-out TEST slice.
Overfit corners collapse to base; one corner kept its sign: sweeps **against the short-term
trend continue** (reversal ~43% in-cell vs ~53% base, holding train→test). The label "fade" was
backwards — the only surviving tilt is **momentum / continuation**, not reversal.

Then the honest part — does *implementation* make that simple tilt tradeable? `follow_oos.py`
enters at the next bar's open, exits H bars later, costs bracketed taker 7 bps vs maker 2 bps
round-trip, 60/40 time split, with a with-trend arm and a fade arm as controls. `fill_real.py`
stresses the maker assumption with a passive limit at the signal price, fill-or-skip.

| held-out TEST, 60-min hold | hit | maker net | taker net |
|---|---|---|---|
| FOLLOW against-trend — fresh coins (ETH/XRP/AVAX, never trained) | 51% | ≈ 0 (+1 bp) | −4 bp |
| FOLLOW against-trend — all 6 coins pooled | 50% | +4 bp | −1 bp |
| FOLLOW *with*-trend (control) | 44% | −3 bp | −8 bp |
| FADE against-trend (mirror control) | 43% | −5 bp | −10 bp |

Two clean reads. (1) **The asymmetry generalizes in *sign* on never-trained coins**: follow-against
beats with-trend beats fade, with both controls negative — the continuation tilt is a real,
reproducible structural fact, not a discovery-coin fluke. (2) **It is not a tradeable edge.** The
held-out net is ~0 on fresh coins and only +3–4 bps maker pooled (per-trade Sharpe ~0.10, n=228);
taker wipes it out everywhere, and AVAX goes negative (coin-dependent, like DOGE). Fill-realism
*passes* and is not the bottleneck — because an against-trend entry is a pullback *toward* your
limit, the passive fill rate is ~98% and `MK_pass ≈ MK_open`, so the maker number is not a
fill artifact. The edge is simply too small: a ~52%-vs-50% tilt that maker fees and OOS shrink to
breakeven. A faint continuation tilt that survives *don't-pool* and *fresh-coin* in sign but dies
on *cost* — exactly the boundary where a disciplined researcher stops, rather than curve-fitting
the in-sample +6–11 bps into a "strategy."

---

## Project bottom line

Three research threads, every mechanism tested honestly — **no tradeable edge survived, and the
inductive read of Part III explains why.**

**Funding/basis (Part I):** M1 funding-reversion weak + cost-gated; M2 static fade not universal
(SOL in-sample luck killed by the split; pooled OOS ≈ flat); v2 regime discriminator falsified
(great on discovery, −41bps on fresh coins).

**Structural/AMD (Part II):** false-break premise holds but naive confirmations don't discriminate
(S1); counter-trend reverts / with-trend continues yet the faithful port doesn't transmit (S2–S3)
and the fade doesn't generalize past the discovery coins (S4); the sweep-reclaim mechanism looked
universal and huge (Sharpe 15) but was a **look-ahead artifact** that died at realistic entry
timing (S5–S6).

**Order flow + structure + book (Part III):** trade-flow at the sweep doesn't separate
reversal from continuation (S7, |d|≤0.09); SMC/ICT confirmations don't either (S8); an inductive
read of the core behaviour shows the swing structure is a **directionally memoryless random
walk** with only ATR-level volatility clustering (S9); and the orthogonal **L1 passive book** is
symmetric too, with no pre-print divergence (S10, |d|≤0.08). The one local asymmetry that
survives an OOS-guarded, don't-pool search — **against-trend sweeps continue** — generalizes in
*sign* to never-trained coins yet shrinks to breakeven net of maker cost (S11), so it refines the
verdict from "efficient" to "near-efficient with a tilt too faint to bank."

The real product is the **discipline**: every apparent edge was killed by one of three tests —
**don't pool** (S1/S2/M2), **the fresh-coin / time-OOS test** (M2/v2/S4), or **no-lookahead,
implementation-faithful entry + costs** (S6/S7) — and Part III went further, replacing the
test-a-feature treadmill with an inductive read of the core behaviour, then applying all three
tests at once to the single asymmetry that survived a don't-pool search (S11): against-trend
sweeps continue, it generalizes in *sign* to fresh coins, and it still dies on cost. That arc is
the deepest finding: at 1m–4h these perps are **directionally near-efficient** — the swing
structure is a memoryless random walk (no trend memory, symmetric mirror-image outcomes), so a
structural-break fade has no information to act on, and the symmetry holds across *every*
observable layer: price, swings, trade-flow (S7), SMC confirmations (S8), and the passive L1 book
(S10). The lone directional residue is a ~52%-vs-50% continuation tilt too faint to clear maker
cost (S11); the lone volatility regularity is clustering, which is just ATR. The single untested
tier is full multi-level order-book depth; given top-of-book and all else are efficient, the prior
on it is low. A genuine edge here would need that depth layer or a forward paper-test on unseen
data — but the structural evidence says this market does not carry the directional memory the fade
requires.

---

*Built on public data. Read-only. Not a trading system.*
