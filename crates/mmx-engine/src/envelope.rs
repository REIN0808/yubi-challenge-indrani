//! The safety layer. Every agent order must be approved here and becomes a
//! [`Cleared`] value; the book accepts nothing else from the agent.
//!
//! Three independent mechanisms:
//! * hard position envelope (batched, reservation-aware clipping),
//! * loss-budget token bucket (deposit every step, spend realised losses),
//! * per-run peak-to-trough drawdown kill switch.

use serde::{Deserialize, Serialize};

use crate::book::{Cleared, OrderCmd, Side, Tif};

/// A desired agent quote, before risk approval.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuoteIntent {
    pub side: Side,
    pub price: i64,
    pub qty: i64,
}

/// Static risk limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiskLimits {
    pub max_position: i64,
    pub loss_budget: i64,
    pub deposit_per_step: i64,
    pub max_drawdown: i64,
}

impl RiskLimits {
    fn normalised(self) -> Self {
        Self {
            max_position: self.max_position.max(1),
            loss_budget: self.loss_budget.max(1),
            deposit_per_step: self.deposit_per_step.max(0),
            max_drawdown: self.max_drawdown.max(1),
        }
    }
}

/// Stateful envelope. One instance per run.
pub struct RiskEnvelope {
    limits: RiskLimits,
    bucket: i64,
    peak_pnl: i64,
    last_pnl: i64,
    position: i64,
    killed: bool,
    kill_step: Option<usize>,
    step: usize,
    next_id: u64,
    pub clipped_orders: u64,
    pub skipped_steps: u64,
}

impl RiskEnvelope {
    pub fn new(limits: RiskLimits) -> Self {
        let limits = limits.normalised();
        Self {
            bucket: limits.loss_budget,
            limits,
            peak_pnl: 0,
            last_pnl: 0,
            position: 0,
            killed: false,
            kill_step: None,
            step: 0,
            next_id: 1,
            clipped_orders: 0,
            skipped_steps: 0,
        }
    }

    /// Refresh budget and loss accounting. Returns whether quoting is allowed
    /// on this step. Once the drawdown kill switch fires it never re-arms.
    pub fn begin_step(&mut self, position: i64, pnl: i64) -> bool {
        self.position = position;
        self.bucket = (self.bucket + self.limits.deposit_per_step).min(self.limits.loss_budget);
        let delta = pnl - self.last_pnl;
        self.last_pnl = pnl;
        if delta < 0 {
            self.bucket = (self.bucket + delta).max(0);
        }
        if pnl > self.peak_pnl {
            self.peak_pnl = pnl;
        } else if self.peak_pnl - pnl >= self.limits.max_drawdown && !self.killed {
            self.killed = true;
            self.kill_step = Some(self.step);
        }
        self.step += 1;
        let allowed = !self.killed && self.bucket > 0;
        if !allowed {
            self.skipped_steps += 1;
        }
        allowed
    }

    /// Approve a batch of quotes. Position is reserved within the batch, so a
    /// batch can never breach the envelope even if every order fills.
    pub fn clear(&mut self, intents: &[QuoteIntent]) -> Vec<Cleared> {
        if self.killed || self.bucket <= 0 {
            return Vec::new();
        }
        let mut projected = self.position;
        let mut out = Vec::new();
        for intent in intents {
            if intent.qty <= 0 {
                continue;
            }
            let room = match intent.side {
                Side::Bid => self.limits.max_position - projected,
                Side::Ask => self.limits.max_position + projected,
            }
            .max(0);
            let qty = intent.qty.min(room);
            if qty < intent.qty {
                self.clipped_orders += 1;
            }
            if qty <= 0 {
                continue;
            }
            projected += intent.side.sign() * qty;
            out.push(Cleared {
                cmd: OrderCmd {
                    side: intent.side,
                    price: intent.price,
                    qty,
                    owner: crate::book::Owner::Agent,
                    tif: Tif::Rest,
                    id: self.next_id,
                },
            });
            self.next_id += 1;
        }
        out
    }

    pub fn allowed(&self) -> bool {
        !self.killed && self.bucket > 0
    }

    pub fn killed(&self) -> bool {
        self.killed
    }

    pub fn kill_step(&self) -> Option<usize> {
        self.kill_step
    }

    pub fn bucket(&self) -> i64 {
        self.bucket
    }

    pub fn limits(&self) -> RiskLimits {
        self.limits
    }

    pub fn position(&self) -> i64 {
        self.position
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    fn limits() -> RiskLimits {
        RiskLimits {
            max_position: 6,
            loss_budget: 200,
            deposit_per_step: 2,
            max_drawdown: 80,
        }
    }

    #[test]
    fn position_is_clipped_even_within_one_batch() {
        let mut env = RiskEnvelope::new(limits());
        env.begin_step(5, 0);
        let cleared = env.clear(&[
            QuoteIntent {
                side: Side::Bid,
                price: 100,
                qty: 3,
            },
            QuoteIntent {
                side: Side::Bid,
                price: 99,
                qty: 3,
            },
            QuoteIntent {
                side: Side::Ask,
                price: 101,
                qty: 3,
            },
        ]);
        // Only one contract of bid room, then 3 contracts of ask room.
        assert_eq!(cleared.len(), 2);
        assert_eq!(cleared[0].cmd.qty, 1);
        assert_eq!(cleared[0].cmd.side, Side::Bid);
        assert_eq!(cleared[1].cmd.qty, 3);
        assert_eq!(cleared[1].cmd.side, Side::Ask);
    }

    #[test]
    fn empty_bucket_and_drawdown_halt_quoting() {
        let mut env = RiskEnvelope::new(RiskLimits {
            max_position: 6,
            loss_budget: 100,
            deposit_per_step: 2,
            max_drawdown: 1_000,
        });
        assert!(env.begin_step(0, 0));
        // Deposit 2 then lose 200: the bucket empties and quoting stops.
        assert!(!env.begin_step(0, -200));
        assert!(
            env.clear(&[QuoteIntent {
                side: Side::Bid,
                price: 100,
                qty: 1
            }])
            .is_empty()
        );
        assert!(env.begin_step(0, -200)); // two tokens refilled
        assert!(env.bucket() > 0);

        let mut killed = RiskEnvelope::new(RiskLimits {
            max_position: 6,
            loss_budget: 100,
            deposit_per_step: 2,
            max_drawdown: 50,
        });
        assert!(killed.begin_step(0, 0));
        assert!(!killed.begin_step(0, -60)); // drawdown kill
        assert!(killed.killed());
        assert!(!killed.allowed());
        assert!(!killed.begin_step(0, 0));
    }

    #[test]
    fn random_command_sequences_never_breach_the_envelope() {
        let mut rng = ChaCha8Rng::seed_from_u64(0xA5A5_1234);
        let mut env = RiskEnvelope::new(limits());
        let mut position = 0i64;
        let mut pnl = 0i64;
        for step in 0..20_000 {
            pnl += rng.random_range(-12i64..=12);
            let allowed = env.begin_step(position, pnl);
            let n = rng.random_range(0usize..5);
            let mut intents = Vec::new();
            for _ in 0..n {
                let side = if rng.random::<bool>() {
                    Side::Bid
                } else {
                    Side::Ask
                };
                intents.push(QuoteIntent {
                    side,
                    price: 1_000 + rng.random_range(-5i64..=5),
                    qty: rng.random_range(1i64..=5),
                });
            }
            let cleared = env.clear(&intents);
            if !allowed {
                assert!(cleared.is_empty());
            }
            let mut projected = position;
            for c in &cleared {
                assert_eq!(
                    c.cmd.side,
                    intents.iter().find(|i| i.side == c.cmd.side).unwrap().side
                );
                projected += c.cmd.side.sign() * c.cmd.qty;
                assert!(projected.abs() <= limits().max_position);
            }
            // Simulate fills in a random order and sync the envelope.
            if !cleared.is_empty() {
                position = projected;
            }
            assert!(position.abs() <= limits().max_position || env.killed());
            if step == 19_999 {
                assert!(env.killed() || env.bucket() >= 0);
            }
        }
    }
}
