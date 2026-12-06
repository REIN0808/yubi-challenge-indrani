# mmx — Avellaneda–Stoikov + PPO overlay market maker

A from-scratch Rust market-making research system. Quoting comes from the
Avellaneda–Stoikov (A–S) closed form; a small PPO network learns three
multipliers on top of it. The simulator is deterministic given a ChaCha8 seed,
uses integer ticks everywhere in the engine, and routes every agent order
through a risk envelope that is the only producer of `Cleared` book commands.

## Quick start

```sh
cargo run --release -p mmx-cli -- train --iters 200 --out target/ppo.json
cargo run --release -p mmx-cli -- eval --seeds 5
cargo run --release -p mmx-cli -- eval --no-rl
cargo run --release -p mmx-cli -- sim --cell 16 --seed 1013
```

`train` prints iteration, reward (episode PnL in ticks), final inventory and PPO
loss, then writes weights + config JSON. `eval` runs the exhaustive 18-cell
grid (informed rate × jump scale × rival makers), 5 fixed seeds per cell, for
pure A–S and A–S+PPO, writes `reports/eval.md`, and prints per-cell PnL, means,
worst cell and delta. `--no-rl` skips the network entirely.

## Measured results

200 PPO iterations, 512-step rollouts, 5 seeds per cell, 3,000 steps per run. Full table: [`reports/eval.md`](reports/eval.md).

| cell | informed | jump | rivals | A–S | A–S+PPO | delta |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0 | 1 | 0 | 59.6 | 169.4 | +109.8 |
| 1 | 0.0 | 1 | 2 | 8.6 | 33.0 | +24.4 |
| 2 | 0.0 | 2 | 0 | 55.8 | 105.0 | +49.2 |
| 3 | 0.0 | 2 | 2 | 6.4 | 27.2 | +20.8 |
| 4 | 0.0 | 4 | 0 | 48.8 | 147.0 | +98.2 |
| 5 | 0.0 | 4 | 2 | 8.0 | 38.8 | +30.8 |
| 6 | 0.1 | 1 | 0 | 51.6 | 115.2 | +63.6 |
| 7 | 0.1 | 1 | 2 | 11.2 | 35.8 | +24.6 |
| 8 | 0.1 | 2 | 0 | 58.4 | 107.8 | +49.4 |
| 9 | 0.1 | 2 | 2 | 8.4 | 12.4 | +4.0 |
| 10 | 0.1 | 4 | 0 | 34.8 | -53.0 | -87.8 |
| 11 | 0.1 | 4 | 2 | 7.4 | 16.0 | +8.6 |
| 12 | 0.3 | 1 | 0 | 63.0 | 123.0 | +60.0 |
| 13 | 0.3 | 1 | 2 | 7.6 | 24.4 | +16.8 |
| 14 | 0.3 | 2 | 0 | 49.8 | 47.0 | -2.8 |
| 15 | 0.3 | 2 | 2 | 8.2 | 32.8 | +24.6 |
| 16 | 0.3 | 4 | 0 | 40.8 | -24.2 | -65.0 |
| 17 | 0.3 | 4 | 2 | 8.0 | 9.6 | +1.6 |

**Mean A–S: 29.80 ticks. Mean A–S+PPO: 53.73 ticks (delta +23.93). The tail
gets worse: worst cell 10 (informed 0.1, jump 4, no rivals) is A–S +34.80,
A–S+PPO −53.00; cell 16 (informed 0.3, jump 4) is +40.80 vs −24.20.** The
overlay wins 15 of 18 cells and every cell with rival makers, and loses the
largest-jump thin-book cells. It is a mean-PnL improvement with a worse tail,
not a replacement for the envelope. Weights: [`reports/ppo.json`](reports/ppo.json).

## Architecture

```
config/default.toml
      │ tiny TOML loader (mmx-cli)
      ▼
┌───────────────────────────────┐      trait Maker      ┌──────────────────────────┐
│ mmx-engine                    │◀──────────────────────│ mmx-policy               │
│ Book: Vec<VecDeque<Rest>>     │  MakerObs / Fill      │ A–S quoter + σ EWMA      │
│ match-before-rest, no crosses │                       │ PPO overlay (2×64 tanh)  │
│ Hawkes informed flow          │──── QuoteIntent ─────▶│ 9-dim state → 27 actions │
│ RiskEnvelope ──▶ Cleared      │                       │ RiskEnvelope client      │
└───────────────────────────────┘                       └──────────────────────────┘
```

The engine has no dependency on the policy. Participants implement `Maker` or
`Taker`. Agent orders can only reach the book as `Cleared`, whose field is
private; the compile-fail doctest in `mmx-engine` proves external code cannot
forge one.

## How this differs from a rule-based A–S-only quoter

1. **Quoting is learned on top of theory.** A–S supplies the reservation price
   and half-spread; PPO chooses a spread multiplier in [0.6, 3.0], an inventory
   skew multiplier in [0, 2], and size in {1,2,3} from a 9-dimensional state.
   A pure A–S quoter has no state-dependent adaptation beyond inventory.
2. **Explicit safety is structural, not advisory.** Position clipping, a
   loss-budget token bucket and a drawdown kill switch are enforced in the
   engine by a type the policy cannot construct. A rule-based quoter would need
   an external check.
3. **Evidence is an exhaustive grid.** 18 cells × fixed seeds, reporting the
   worst cell as well as the mean, instead of reporting one favourable tape.
4. **Everything is per-run derived.** σ is an online EWMA, time-to-horizon is
   the actual episode length, and no parameter is calibrated to a fixed price
   series.

## Tests

```sh
cargo test          # book invariants, cash/position conservation, determinism,
                    # envelope property test, hand-computed A–S, MLP gradient check,
                    # finite PPO loss + surrogate improvement
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

## Layout

```
crates/mmx-engine   simulator, book, risk envelope
crates/mmx-policy   A–S, PPO, MLP, hybrid agent
crates/mmx-cli      `mmx` binary (train / eval / sim)
config/default.toml engine + policy + training settings
docs/DESIGN.md      formulas, state/action/reward, limitations
reports/eval.md     generated evaluation table
```
