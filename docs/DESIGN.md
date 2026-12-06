# DESIGN

## Architecture

```
                    config/default.toml
                            │ tiny TOML loader
                            ▼
                       ┌─────────┐        train/eval/sim
                       │ mmx-cli │────────────────────────────┐
                       └─────────┘                            │
                            │                                 │
              ┌─────────────▼─────────────┐        ┌──────────▼──────────┐
              │        mmx-engine         │        │      mmx-policy     │
              │                           │ Maker  │                     │
              │ Vec<VecDeque<Rest>> book  │◀───────│ HybridMaker         │
              │ match-before-rest         │ Obs    │  A–S + σ EWMA       │
              │ Hawkes informed flow      │        │  PPO overlay        │
              │ RiskEnvelope ── Cleared ──┼───────▶│  PPO trainer        │
              └───────────────────────────┘ Quote  └─────────────────────┘
                   ▲                  │      Intent
                   │ Taker trait      ▼
              noise / informed / momentum / rival makers
```

The engine is independent of the policy. Agent quotes are `QuoteIntent`s; they
become book orders only after `RiskEnvelope::clear` returns `Cleared`. The
`Cleared` field is private and a compile-fail doctest proves external crates
cannot construct one. Takers use a separate crate-internal IOC path and never
rest; the risk envelope governs the agent, not background flow.

## Simulator

* Discrete time, 1 ms per step, 3,000 steps per evaluation run.
* Integer-tick prices. The book is `Vec<VecDeque<Rest>>` for bids and asks,
  indexed by price offset from a moving mid window (never a `BTreeMap`).
* Every order is matched against the opposite side before any remainder rests.
  Debug builds assert `best_bid < best_ask` after every event.
* Hidden fundamental: rare jumps whose size is the rounded sum of three
  uniforms, multiplied by `jump_scale`. Reference mid follows the fundamental
  at no more than one tick per step (price discovery lag); it is deliberately
  not the midpoint of the agent's own quotes, which would create feedback.
* Informed arrivals: a Hawkes cluster process,

  ```
  λ_t = μ + Σ_i α·exp(−β·(t − t_i))
  excite ← excite·exp(−β); λ = μ + excite; excite += α on arrival
  ```

  sampled per step (capped at 0.8). This is a real self-exciting arrival model,
  not independent Bernoulli draws. Informed takers trade toward the fundamental
  when the edge exceeds a threshold.
* Noise traders: Poisson arrivals with random side and IOC limit distance.
* Momentum traders: buy after k consecutive up-mid steps, sell after k down.
* Rival makers: one fixed-width quoting participant per configured count,
  cancelled and reposted each step.
* Determinism: all randomness comes from seeded ChaCha8 streams; identical
  seeds produce byte-identical `RunReport`s (tested).

## Avellaneda–Stoikov base

With mid `s`, inventory `q`, risk aversion `γ`, volatility `σ` (ticks per
√step), remaining horizon `T − t` in steps, and fill-intensity `κ`:

```
r     = s − q·γ·σ²·(T−t)
δ     = ½·γ·σ²·(T−t) + (1/γ)·ln(1 + γ/κ)
bid   = r − δ
ask   = r + δ
```

The implementation quotes `floor(r−δ)` / `ceil(r+δ)` and forces a minimum
one-tick spread. `σ` is estimated online as the square root of an EWMA of
squared mid returns (`alpha = 0.05`), floored at 0.5 ticks, with a rolling
median for normalisation. The unit test uses γ=0.1, σ=2, T−t=100, κ=1.5, q=1:
variance term 40, r=960, δ=20+10·ln(1.0666667)=20.645385, bid 939, ask 981.

## PPO overlay

**State (9, all roughly normalised):**

1. inventory / max_position
2. (σ_est / σ_median − 1) / 3, clipped
3. book imbalance = (bid_depth − ask_depth) / total
4. momentum = tanh(Σ last 8 mid returns / 4)
5. observed spread / 10
6. time left / total steps
7. fills in the last 32 steps / 8, clipped to 1
8. PnL slope over the last 64 steps / 2, clipped
9. toxicity estimate: EWMA of 5-step adverse markouts after our fills

**Action (27 discrete):** 3 × 3 × 3 buckets

* half-spread multiplier ∈ {0.6, 1.2, 2.4} (allowed range 0.6–3.0)
* inventory skew multiplier ∈ {0, 1, 2}
* size ∈ {1, 2, 3}

The reservation price is recomputed with the chosen skew multiplier; the
half-spread is `max(A–S δ × spread multiplier, 1 tick)`. A pure A–S run is the
same code path with multipliers 1, 1 and size 1.

**Reward (per transition):**

```
reward = ΔPnL
       − λ_inv · inventory² · 1e-3          (λ_inv = 0.5)
       − λ_budget · spread_cost             (λ_budget = 0.05)
spread_cost = 0.01 · half_spread_ticks
```

ΔPnL is mark-to-market ticks since the previous step. The inventory term
penalises carrying risk; the spread term charges a small fraction of the quoted
half-spread so the learner does not treat infinitely wide quotes as free. The
terminal transition is finalised after the run; there is no bootstrap beyond
the episode.

**Learner:** 2×64 tanh MLP with separate 27-way policy and scalar value heads.
Manual f32 forward/backward, Adam (lr 1e-3), GAE(0.95), discount 0.99, clip 0.2,
entropy bonus 0.01, 4 epochs over 512-step rollouts, 200 iterations. Training
also uses ChaCha8 for weight init, action sampling and minibatch shuffling.
Tests cover a finite-difference gradient check and a fixed-batch surrogate
improvement.

## Risk envelope

1. **Hard position envelope.** Each batch is clipped with a running projected
   position, so even if every cleared order fills, `|position| ≤ max_position`.
2. **Loss-budget token bucket.** Each step deposits
   `loss_budget / steps` (at least one token); realised losses spend tokens.
   While the bucket is empty the agent quotes nothing. It refills only through
   deposits.
3. **Drawdown kill switch.** If peak-to-trough PnL reaches `drawdown_limit`, the
   envelope is permanently disarmed for that run.

All three are in the engine, upstream of the `Cleared` constructor. The property
test feeds 20,000 random command sequences and asserts the position bound is
never breached and that a dry bucket or a kill yields no cleared orders.

## Evaluation

18 cells = informed rate {0.0, 0.1, 0.3} × jump scale {1, 2, 4} × rival makers
{0, 2}; five fixed seeds per cell; 3,000 steps. Each cell is run for pure A–S
and for A–S+PPO from the same seed, so the comparison is paired. The report
prints per-cell PnL, overall means, the worst cell and the delta, and writes
`reports/eval.md`. `eval --no-rl` runs only the analytic baseline.

## What this cannot do

* **Simulator fidelity.** One agent, Poisson noise, fixed-width rivals, no
  queue position, no latency, no exchange fees, no borrowing costs, and a
  stylised Hawkes intensity. The reference mid's bounded price discovery is a
  modelling shortcut. PnL is therefore not evidence of live profitability.
* **PPO overfitting.** Forty iterations of a small MLP on five seeds can fit
  seed-specific noise. Cells with two rival makers improve consistently, but
  the mean and worst cell regress; the learned overlay is not trustworthy yet.
* **No guarantee beyond the envelope.** The envelope bounds position and budget
  and can halt trading. It does not prevent mark-to-market losses on inventory
  already held, cannot make a bad quote profitable, and a drawdown kill can
  trigger after the loss has happened.
* **Theory assumptions are false.** A–S assumes exponential fill intensity,
  constant volatility and risk aversion; the simulator has jumps, clustering
  and finite depth.
* **Runtime.** Training and eval are fast because the model is tiny; that speed
  is not evidence of statistical power.
