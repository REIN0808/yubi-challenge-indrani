# SUBMISSION — mmx: A–S quoting with a learned PPO overlay

**Candidate:** Indrani Yadav · **Roll:** 23BRS1371 · **Repo:** https://github.com/REIN0808/yubi-challenge-indrani · **Commit:** cb64ccabff1d1eab73be0db1a782749be1655a56 (code freeze; the commit after it fills this line in)

## Problem

Build a deterministic market-making agent whose quotes come from
Avellaneda–Stoikov theory and whose overlay is learned by PPO, without tuning
to a fixed historical tape. Volatility, horizon and hidden value must all be
derived per run. The system must be safety-bounded and honest about failure.

## Approach (A–S + PPO overlay)

The base quoter uses

```
r = s − q·γ·σ²·(T−t)
δ = ½·γ·σ²·(T−t) + (1/γ)·ln(1 + γ/κ)
bid = floor(r − δ),  ask = ceil(r + δ)
```

with γ=0.1, κ=1.5, and σ an online EWMA of squared mid returns. PPO never
replaces the formula. It observes nine normalised features — inventory, σ/median,
imbalance, momentum, spread, time left, fill ratio, PnL slope, toxicity — and
picks one of 27 buckets: half-spread multiplier {0.6, 1.2, 2.4}, skew
multiplier {0, 1, 2}, size {1, 2, 3}. It samples in training and is greedy in
evaluation. The learner is written from scratch: 2×64 tanh MLP with separate
policy/value heads, manual f32 backprop, Adam, GAE(0.95), clip 0.2, entropy
0.01, four epochs over 512-step rollouts. All randomness is ChaCha8, so runs
are reproducible. Reward is

```
ΔPnL − 0.5·inventory²·1e-3 − 0.05·0.01·half_spread
```

## Architecture

Three crates. `mmx-engine` is a 1 ms discrete-time simulator (3,000 steps):
integer-tick `Vec<VecDeque<Rest>>` ladders indexed by offset from a moving mid
window, match-before-rest ordering, and a debug assertion that the book never
crosses. Informed flow is a genuine Hawkes process,
λ_t = μ + Σ α·exp(−β(t−t_i)), not independent coin flips; hidden value jumps
with triangular tails. Noise, momentum and fixed-width rival makers supply the
rest. `mmx-policy` holds A–S, the estimator, PPO and the hybrid agent.
`mmx-cli` provides `train`, `eval`, `sim` and a small TOML loader. The engine
does not depend on the policy; participant kinds are traits in the engine.

## Safety (the risk envelope)

Every agent quote passes through `RiskEnvelope`, which clips quantity against a
hard position limit with within-batch reservation, runs a loss-budget token
bucket that deposits each step and blocks quoting while empty, and permanently
disarms on peak-to-trough drawdown. The book accepts only `Cleared`, whose
field is private; a compile-fail doctest proves it cannot be forged. This is a
structural boundary, not an advisory rule check.

## Experiments

200 PPO iterations, 5 fixed seeds per cell, 3,000 steps, release build. Cells are
informed rate {0.0, 0.1, 0.3} × jump scale {1, 2, 4} × rivals {0, 2}. PnL in
ticks. Full table in `reports/eval.md`.

| cell | A–S | PPO | Δ | cell | A–S | PPO | Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 59.6 | 169.4 | +109.8 | 9 | 8.4 | 12.4 | +4.0 |
| 1 | 8.6 | 33.0 | +24.4 | 10 | 34.8 | -53.0 | -87.8 |
| 2 | 55.8 | 105.0 | +49.2 | 11 | 7.4 | 16.0 | +8.6 |
| 3 | 6.4 | 27.2 | +20.8 | 12 | 63.0 | 123.0 | +60.0 |
| 4 | 48.8 | 147.0 | +98.2 | 13 | 7.6 | 24.4 | +16.8 |
| 5 | 8.0 | 38.8 | +30.8 | 14 | 49.8 | 47.0 | -2.8 |
| 6 | 51.6 | 115.2 | +63.6 | 15 | 8.2 | 32.8 | +24.6 |
| 7 | 11.2 | 35.8 | +24.6 | 16 | 40.8 | -24.2 | -65.0 |
| 8 | 58.4 | 107.8 | +49.4 | 17 | 8.0 | 9.6 | +1.6 |

**Mean A–S 29.80; mean A–S+PPO 53.73 (Δ +23.93). The tail is worse: worst cell
10 (informed 0.1, jump 4, no rivals) A–S +34.8, PPO −53.0.** The overlay wins 15
of 18 cells and every cell with rival makers, and loses the largest-jump
thin-book cells. It is a mean-PnL improvement with a worse tail, not a
replacement for the envelope.

## Limitations

The simulator is stylised: one agent, Poisson noise, fixed-width rivals,
bounded-speed price discovery, no queue position, latency or fees. The Hawkes
process is a cluster model, not a calibration. PPO can overfit five seeds, and
its edge in some cells may not generalise. The envelope bounds position and
budget, not profitability; mark-to-market losses can continue on inventory
already held. A–S assumes exponential fills and constant risk aversion, both
false here. No claim is made beyond the measured grid.

## How to run

```sh
cargo run --release -p mmx-cli -- train --iters 200 --out target/ppo.json
cargo run --release -p mmx-cli -- eval --seeds 5
cargo run --release -p mmx-cli -- eval --no-rl
cargo test
```

Train ≈6 s and eval ≈4 s in release on Apple silicon.
