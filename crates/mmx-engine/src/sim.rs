//! Discrete-time 1 ms simulator.
//!
//! Hidden fundamental is an integer random walk with jump sizes drawn as the
//! rounded sum of three uniforms (triangular-ish tails), scaled by
//! `jump_scale`. Informed arrivals are a genuine Hawkes cluster process, not
//! independent Bernoulli draws:
//!
//! ```text
//! lambda_t = mu + sum_i alpha * exp(-beta * (t - t_i))
//! ```
//!
//! which is maintained by the recursion `excite <- excite * exp(-beta)`,
//! `lambda = mu + excite`, and `excite += alpha` on every informed arrival.
//! Each step an informed trader arrives with probability `min(lambda, 0.8)`.

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::book::{Book, Cleared, Fill, Ledger, OrderCmd, Owner, Side, Tif};
pub use crate::envelope::QuoteIntent;

/// Engine faults.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error("invalid simulator configuration: {0}")]
    InvalidConfig(String),
}

/// What the agent may observe. Hidden fundamental is deliberately absent.
#[derive(Clone, Copy, Debug)]
pub struct MakerObs {
    pub step: usize,
    pub total_steps: usize,
    pub mid: i64,
    pub best_bid: i64,
    pub best_ask: i64,
    pub position: i64,
    pub pnl: i64,
    pub bid_depth: i64,
    pub ask_depth: i64,
    pub informed_intensity: f64,
}

/// Agent interface implemented by the policy crate.
pub trait Maker {
    fn on_step(&mut self, obs: &MakerObs) -> Vec<QuoteIntent>;
    fn on_fill(&mut self, _fill: &Fill) {}
    fn on_episode_end(&mut self, _final_pnl: i64) {}
}

/// An IOC order produced by a background taker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TakerOrder {
    pub side: Side,
    pub price: i64,
    pub qty: i64,
}

/// Market state visible to takers.
#[derive(Clone, Copy, Debug)]
pub struct MarketView {
    pub step: usize,
    pub mid: i64,
    pub best_bid: Option<i64>,
    pub best_ask: Option<i64>,
    pub fundamental: i64,
    pub informed_arrival: bool,
    pub informed_intensity: f64,
}

/// Background-flow interface. Noise, informed, and momentum traders implement
/// this trait; the engine holds no strategy logic of its own.
pub trait Taker {
    fn orders(&mut self, view: &MarketView) -> Vec<TakerOrder>;
}

/// Simulation parameters. All prices are integer ticks.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SimConfig {
    pub steps: usize,
    pub initial_mid: i64,
    pub book_half_window: usize,
    pub noise_rate: f64,
    pub noise_max_distance: i64,
    pub noise_qty: i64,
    pub informed_mu: f64,
    pub informed_alpha: f64,
    pub informed_beta: f64,
    pub informed_min_edge: i64,
    pub informed_qty: i64,
    pub jump_prob: f64,
    pub jump_scale: i64,
    pub momentum_k: usize,
    pub momentum_rate: f64,
    pub momentum_qty: i64,
    pub rival_makers: usize,
    pub rival_half_width: i64,
    pub rival_qty: i64,
    pub max_position: i64,
    pub loss_budget: i64,
    pub drawdown_limit: i64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            steps: 3_000,
            initial_mid: 10_000,
            book_half_window: 256,
            noise_rate: 0.7,
            noise_max_distance: 3,
            noise_qty: 1,
            informed_mu: 0.02,
            informed_alpha: 0.03,
            informed_beta: 0.02,
            informed_min_edge: 1,
            informed_qty: 2,
            jump_prob: 0.03,
            jump_scale: 1,
            momentum_k: 3,
            momentum_rate: 0.5,
            momentum_qty: 1,
            rival_makers: 2,
            rival_half_width: 2,
            rival_qty: 3,
            max_position: 8,
            loss_budget: 4_000,
            drawdown_limit: 200,
        }
    }
}

impl SimConfig {
    pub fn validate(&self) -> Result<(), EngineError> {
        let mut bad = Vec::new();
        if self.steps == 0 {
            bad.push("steps must be positive");
        }
        if self.book_half_window < 16 {
            bad.push("book_half_window must be at least 16");
        }
        if self.jump_scale < 1 {
            bad.push("jump_scale must be at least 1");
        }
        if self.momentum_k == 0 {
            bad.push("momentum_k must be positive");
        }
        if self.max_position < 1 {
            bad.push("max_position must be positive");
        }
        if self.loss_budget < 1 || self.drawdown_limit < 1 {
            bad.push("risk budgets must be positive");
        }
        for (name, v) in [
            ("noise_rate", self.noise_rate),
            ("informed_mu", self.informed_mu),
            ("informed_alpha", self.informed_alpha),
            ("informed_beta", self.informed_beta),
            ("jump_prob", self.jump_prob),
            ("momentum_rate", self.momentum_rate),
        ] {
            if !v.is_finite() || v < 0.0 {
                bad.push(name);
            }
        }
        if self.informed_beta <= 0.0 {
            bad.push("informed_beta must be positive");
        }
        if bad.is_empty() {
            Ok(())
        } else {
            Err(EngineError::InvalidConfig(bad.join(", ")))
        }
    }
}

/// Deterministic summary of one run.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunReport {
    pub steps: usize,
    pub final_mid: i64,
    pub cash: i64,
    pub position: i64,
    pub pnl: i64,
    pub fills: Vec<Fill>,
    pub inventory_path: Vec<i64>,
    pub max_abs_inventory: i64,
    pub max_drawdown: i64,
    pub killed: bool,
    pub kill_step: Option<usize>,
    pub quotes_placed: u64,
    pub quotes_clipped: u64,
    pub quoting_skips: u64,
    pub informed_arrivals: u64,
    pub noise_orders: u64,
    pub momentum_orders: u64,
}

impl RunReport {
    pub fn num_fills(&self) -> usize {
        self.fills.len()
    }

    pub fn mean_abs_inventory(&self) -> f64 {
        if self.inventory_path.is_empty() {
            return 0.0;
        }
        self.inventory_path
            .iter()
            .map(|q| q.unsigned_abs())
            .sum::<u64>() as f64
            / self.inventory_path.len() as f64
    }
}

struct NoiseTaker {
    rng: ChaCha8Rng,
    rate: f64,
    max_distance: i64,
    qty: i64,
}

impl NoiseTaker {
    fn new(seed: u64, cfg: &SimConfig) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
            rate: cfg.noise_rate,
            max_distance: cfg.noise_max_distance.max(1),
            qty: cfg.noise_qty.max(1),
        }
    }
}

fn poisson(lambda: f64, rng: &mut ChaCha8Rng) -> u64 {
    if lambda <= 0.0 {
        return 0;
    }
    let limit = (-lambda).exp();
    let mut k = 0u64;
    let mut p = 1.0f64;
    loop {
        p *= rng.random::<f64>();
        if p <= limit || k >= 32 {
            return k;
        }
        k += 1;
    }
}

impl Taker for NoiseTaker {
    fn orders(&mut self, view: &MarketView) -> Vec<TakerOrder> {
        let n = poisson(self.rate, &mut self.rng);
        let mut out = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let side = if self.rng.random::<bool>() {
                Side::Bid
            } else {
                Side::Ask
            };
            let offset = self.rng.random_range(-1..=self.max_distance);
            let price = match side {
                Side::Bid => view.mid + offset,
                Side::Ask => view.mid - offset,
            };
            out.push(TakerOrder {
                side,
                price,
                qty: self.qty,
            });
        }
        out
    }
}

struct InformedTaker {
    rng: ChaCha8Rng,
    min_edge: i64,
    qty: i64,
}

impl InformedTaker {
    fn new(seed: u64, cfg: &SimConfig) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
            min_edge: cfg.informed_min_edge.max(1),
            qty: cfg.informed_qty.max(1),
        }
    }
}

impl Taker for InformedTaker {
    fn orders(&mut self, view: &MarketView) -> Vec<TakerOrder> {
        if !view.informed_arrival {
            return Vec::new();
        }
        let edge = view.fundamental - view.mid;
        if edge.abs() < self.min_edge {
            return Vec::new();
        }
        let side = if edge > 0 { Side::Bid } else { Side::Ask };
        let qty = self.rng.random_range(1..=self.qty);
        let price = match side {
            Side::Bid => view.mid + 4,
            Side::Ask => view.mid - 4,
        };
        vec![TakerOrder { side, price, qty }]
    }
}

struct MomentumTaker {
    rng: ChaCha8Rng,
    k: usize,
    rate: f64,
    qty: i64,
    last_mid: Option<i64>,
    streak: i64,
}

impl MomentumTaker {
    fn new(seed: u64, cfg: &SimConfig) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
            k: cfg.momentum_k,
            rate: cfg.momentum_rate,
            qty: cfg.momentum_qty.max(1),
            last_mid: None,
            streak: 0,
        }
    }
}

impl Taker for MomentumTaker {
    fn orders(&mut self, view: &MarketView) -> Vec<TakerOrder> {
        if let Some(prev) = self.last_mid {
            if view.mid > prev {
                self.streak = (self.streak + 1).max(1);
            } else if view.mid < prev {
                self.streak = (self.streak - 1).min(-1);
            } else {
                self.streak = 0;
            }
        }
        self.last_mid = Some(view.mid);
        if self.streak >= self.k as i64 && self.rng.random::<f64>() < self.rate {
            self.streak = 0;
            vec![TakerOrder {
                side: Side::Bid,
                price: view.mid + 1,
                qty: self.qty,
            }]
        } else if -self.streak >= self.k as i64 && self.rng.random::<f64>() < self.rate {
            self.streak = 0;
            vec![TakerOrder {
                side: Side::Ask,
                price: view.mid - 1,
                qty: self.qty,
            }]
        } else {
            Vec::new()
        }
    }
}

fn resting(owner: Owner, side: Side, price: i64, qty: i64, id: u64) -> Cleared {
    Cleared {
        cmd: OrderCmd {
            side,
            price,
            qty,
            owner,
            tif: Tif::Rest,
            id,
        },
    }
}

/// Run one deterministic episode.
pub fn run(cfg: &SimConfig, seed: u64, maker: &mut dyn Maker) -> Result<RunReport, EngineError> {
    cfg.validate()?;

    let mut master = ChaCha8Rng::seed_from_u64(seed);
    let mut book = Book::new(cfg.initial_mid, cfg.book_half_window);
    let mut ledger = Ledger::default();
    let mut env = crate::RiskEnvelope::new(crate::RiskLimits {
        max_position: cfg.max_position,
        loss_budget: cfg.loss_budget,
        deposit_per_step: (cfg.loss_budget / cfg.steps as i64).max(1),
        max_drawdown: cfg.drawdown_limit,
    });
    let mut noise = NoiseTaker::new(seed ^ 0x00CE_4E01, cfg);
    let mut informed = InformedTaker::new(seed ^ 0x00CE_4E02, cfg);
    let mut momentum = MomentumTaker::new(seed ^ 0x00CE_4E03, cfg);

    let mut fundamental = cfg.initial_mid;
    let mut last_mid = cfg.initial_mid;
    let mut excite = 0.0f64;
    let decay = (-cfg.informed_beta).exp();

    let mut fills: Vec<Fill> = Vec::new();
    let mut inventory_path = Vec::with_capacity(cfg.steps);
    let mut max_abs_inventory = 0i64;
    let mut peak_pnl = 0i64;
    let mut max_drawdown = 0i64;
    let mut quotes_placed = 0u64;
    let mut informed_arrivals = 0u64;
    let mut noise_orders = 0u64;
    let mut momentum_orders = 0u64;
    let mut external_id = 1_000_000u64;

    for step in 0..cfg.steps {
        // Hidden fundamental: rare jumps with triangular tails.
        if master.random::<f64>() < cfg.jump_prob {
            let sum = (0..3)
                .map(|_| master.random_range(-1.0f64..1.0f64))
                .sum::<f64>();
            fundamental += (sum.round() as i64) * cfg.jump_scale;
        }

        // Hawkes cluster intensity, sampled per 1 ms step.
        excite *= decay;
        let lambda = cfg.informed_mu + excite;
        let arrival = master.random::<f64>() < lambda.min(0.8);
        if arrival {
            excite += cfg.informed_alpha;
            informed_arrivals += 1;
        }

        // Discrete-time requoting: everyone cancels, then reposts.
        book.clear();
        book.maybe_recenter(last_mid);

        for i in 0..cfg.rival_makers {
            let owner = Owner::Rival(i.min(u8::MAX as usize) as u8);
            let bid = last_mid - cfg.rival_half_width;
            let ask = last_mid + cfg.rival_half_width;
            let bid_id = external_id;
            external_id += 1;
            let ask_id = external_id;
            external_id += 1;
            book.apply(
                resting(owner, Side::Bid, bid, cfg.rival_qty, bid_id),
                step,
                &mut ledger,
                &mut fills,
            );
            book.apply(
                resting(owner, Side::Ask, ask, cfg.rival_qty, ask_id),
                step,
                &mut ledger,
                &mut fills,
            );
        }

        let pnl = ledger.mark_to_market(last_mid);
        let allowed = env.begin_step(ledger.position, pnl);
        let obs = MakerObs {
            step,
            total_steps: cfg.steps,
            mid: last_mid,
            best_bid: book.best_bid().unwrap_or(last_mid),
            best_ask: book.best_ask().unwrap_or(last_mid),
            position: ledger.position,
            pnl,
            bid_depth: book.depth(Side::Bid),
            ask_depth: book.depth(Side::Ask),
            informed_intensity: lambda,
        };
        let intents = maker.on_step(&obs);
        let fill_mark = fills.len();
        if allowed {
            for cleared in env.clear(&intents) {
                quotes_placed += 1;
                book.apply(cleared, step, &mut ledger, &mut fills);
            }
        }

        let view = MarketView {
            step,
            mid: last_mid,
            best_bid: book.best_bid(),
            best_ask: book.best_ask(),
            fundamental,
            informed_arrival: arrival,
            informed_intensity: lambda,
        };

        for order in noise.orders(&view) {
            noise_orders += 1;
            external_id += 1;
            book.apply(
                crate::book::taker_cleared(order.side, order.price, order.qty, external_id),
                step,
                &mut ledger,
                &mut fills,
            );
        }
        for order in informed.orders(&view) {
            external_id += 1;
            book.apply(
                crate::book::taker_cleared(order.side, order.price, order.qty, external_id),
                step,
                &mut ledger,
                &mut fills,
            );
        }
        for order in momentum.orders(&view) {
            momentum_orders += 1;
            external_id += 1;
            book.apply(
                crate::book::taker_cleared(order.side, order.price, order.qty, external_id),
                step,
                &mut ledger,
                &mut fills,
            );
        }

        for fill in &fills[fill_mark..] {
            maker.on_fill(fill);
        }

        // Reference mid performs bounded-speed price discovery toward the
        // hidden fundamental. It is deliberately not the midpoint of the
        // agent's own quotes: that would create a self-referential feedback
        // loop in cells with no rival makers.
        last_mid += (fundamental - last_mid).clamp(-1, 1);
        let marked = ledger.mark_to_market(last_mid);
        inventory_path.push(ledger.position);
        max_abs_inventory = max_abs_inventory.max(ledger.position.abs());
        peak_pnl = peak_pnl.max(marked);
        max_drawdown = max_drawdown.max(peak_pnl - marked);
    }

    let final_pnl = ledger.mark_to_market(last_mid);
    maker.on_episode_end(final_pnl);

    Ok(RunReport {
        steps: cfg.steps,
        final_mid: last_mid,
        cash: ledger.cash,
        position: ledger.position,
        pnl: final_pnl,
        fills,
        inventory_path,
        max_abs_inventory,
        max_drawdown,
        killed: env.killed(),
        kill_step: env.kill_step(),
        quotes_placed,
        quotes_clipped: env.clipped_orders,
        quoting_skips: env.skipped_steps,
        informed_arrivals,
        noise_orders,
        momentum_orders,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    struct Passive;

    impl Maker for Passive {
        fn on_step(&mut self, obs: &MakerObs) -> Vec<QuoteIntent> {
            vec![
                QuoteIntent {
                    side: Side::Bid,
                    price: obs.mid - 3,
                    qty: 1,
                },
                QuoteIntent {
                    side: Side::Ask,
                    price: obs.mid + 3,
                    qty: 1,
                },
            ]
        }
    }

    fn cfg() -> SimConfig {
        SimConfig {
            steps: 600,
            informed_mu: 0.05,
            ..SimConfig::default()
        }
    }

    #[test]
    fn identical_seed_gives_identical_run_log() {
        let a = run(&cfg(), 42, &mut Passive).unwrap();
        let b = run(&cfg(), 42, &mut Passive).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.steps, 600);
        assert_eq!(a.inventory_path.len(), 600);
        assert!(a.fills.len() < 100_000);
    }

    #[test]
    fn different_seeds_diverge_but_leave_valid_book() {
        let a = run(&cfg(), 7, &mut Passive).unwrap();
        let b = run(&cfg(), 8, &mut Passive).unwrap();
        assert_ne!(a.informed_arrivals, b.informed_arrivals);
        assert!(a.final_mid > 0 && b.final_mid > 0);
        assert!(a.max_drawdown >= 0);
    }
}
