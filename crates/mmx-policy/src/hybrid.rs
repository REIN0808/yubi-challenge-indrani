//! The agent: A–S base quotes with an optional PPO overlay.

use std::collections::VecDeque;

use mmx_engine::{Fill, Maker, MakerObs, QuoteIntent, Side};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

use crate::PolicyConfig;
use crate::as_quote::as_quote;
use crate::mlp::{ACT_DIM, OBS_DIM};
use crate::ppo::{PpoNet, StepRecord};

struct OnlineSigma {
    var: f64,
    alpha: f64,
    floor: f64,
    window: usize,
    recent: VecDeque<f64>,
    last_mid: Option<i64>,
}

impl OnlineSigma {
    fn new(cfg: &PolicyConfig) -> Self {
        Self {
            var: cfg.sigma_floor * cfg.sigma_floor,
            alpha: cfg.sigma_ewma.clamp(0.001, 1.0),
            floor: cfg.sigma_floor.max(1e-6),
            window: cfg.sigma_window.max(2),
            recent: VecDeque::new(),
            last_mid: None,
        }
    }

    fn update(&mut self, mid: i64) -> (f64, f64) {
        if let Some(last) = self.last_mid {
            let ret = (mid - last) as f64;
            self.var = (1.0 - self.alpha) * self.var + self.alpha * ret * ret;
        }
        self.last_mid = Some(mid);
        self.var = self.var.max(self.floor * self.floor);
        let sigma = self.var.sqrt();
        self.recent.push_back(sigma);
        while self.recent.len() > self.window {
            self.recent.pop_front();
        }
        let mut sorted: Vec<f64> = self.recent.iter().copied().collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let median = sorted.get(sorted.len() / 2).copied().unwrap_or(sigma);
        (sigma, median)
    }
}

struct Pending {
    state: [f32; OBS_DIM],
    action: usize,
    logp: f32,
    value: f32,
    q: i64,
    half_spread: f64,
}

/// Stateful market-making agent. `net == None` is pure A–S; otherwise the
/// network chooses (spread multiplier, skew multiplier, size).
pub struct HybridMaker {
    cfg: PolicyConfig,
    net: Option<PpoNet>,
    explore: bool,
    rng: ChaCha8Rng,
    sigma: OnlineSigma,
    last_mid: Option<i64>,
    pnl_last: i64,
    pnl_hist: VecDeque<i64>,
    returns: VecDeque<i64>,
    fill_steps: VecDeque<usize>,
    markouts: VecDeque<(usize, i64, Side)>,
    toxicity: f32,
    pending: Option<Pending>,
    records: Vec<StepRecord>,
    pub actions_taken: [u64; ACT_DIM],
}

impl HybridMaker {
    pub fn pure(cfg: PolicyConfig, seed: u64) -> Self {
        Self::new(cfg, None, false, seed)
    }

    pub fn eval(cfg: PolicyConfig, net: PpoNet, seed: u64) -> Self {
        Self::new(cfg, Some(net), false, seed)
    }

    pub fn training(cfg: PolicyConfig, net: PpoNet, seed: u64) -> Self {
        Self::new(cfg, Some(net), true, seed)
    }

    fn new(cfg: PolicyConfig, net: Option<PpoNet>, explore: bool, seed: u64) -> Self {
        Self {
            sigma: OnlineSigma::new(&cfg),
            cfg,
            net,
            explore,
            rng: ChaCha8Rng::seed_from_u64(seed ^ 0x4D4D),
            last_mid: None,
            pnl_last: 0,
            pnl_hist: VecDeque::new(),
            returns: VecDeque::new(),
            fill_steps: VecDeque::new(),
            markouts: VecDeque::new(),
            toxicity: 0.0,
            pending: None,
            records: Vec::new(),
            actions_taken: [0; ACT_DIM],
        }
    }

    fn state(&self, obs: &MakerObs, sigma: f64, median: f64) -> [f32; OBS_DIM] {
        let max = self.cfg.max_position.max(1) as f32;
        let imbalance = {
            let total = obs.bid_depth + obs.ask_depth;
            if total > 0 {
                (obs.bid_depth - obs.ask_depth) as f32 / total as f32
            } else {
                0.0
            }
        };
        let momentum = {
            let sum: i64 = self.returns.iter().sum();
            (sum as f32 / 4.0).tanh()
        };
        let spread = (obs.best_ask - obs.best_bid).max(0) as f32;
        let fill_ratio = (self.fill_steps.len() as f32 / 8.0).clamp(0.0, 1.0);
        let pnl_slope = if self.pnl_hist.len() > 1 {
            let front = *self.pnl_hist.front().unwrap_or(&obs.pnl);
            ((obs.pnl - front) as f32 / self.pnl_hist.len() as f32 / 2.0).clamp(-3.0, 3.0) / 3.0
        } else {
            0.0
        };
        [
            (obs.position as f32 / max).clamp(-1.0, 1.0),
            if median > 1e-9 {
                ((sigma / median - 1.0) as f32).clamp(-1.0, 3.0) / 3.0
            } else {
                0.0
            },
            imbalance,
            momentum,
            (spread / 10.0).clamp(0.0, 3.0),
            ((obs.total_steps.saturating_sub(obs.step)) as f32 / obs.total_steps.max(1) as f32)
                .clamp(0.0, 1.0),
            fill_ratio,
            pnl_slope,
            self.toxicity.clamp(0.0, 1.0),
        ]
    }

    fn reward(&self, dp: f32, q: i64, half_spread: f64) -> f32 {
        let inv = self.cfg.inventory_penalty * (q * q) as f32 * 1e-3;
        let spread_cost = self.cfg.spread_penalty * half_spread.max(0.0) as f32 * 0.01;
        dp - inv - spread_cost
    }

    fn finish_pending(&mut self, pnl: i64) {
        if let Some(p) = self.pending.take() {
            let reward = self.reward((pnl - self.pnl_last) as f32, p.q, p.half_spread);
            self.records.push(StepRecord {
                state: p.state,
                action: p.action,
                logp: p.logp,
                value: p.value,
                reward,
            });
        }
    }

    /// Finalise the trailing transition after a run and hand back the rollout.
    pub fn end_episode(&mut self, final_pnl: i64) -> Vec<StepRecord> {
        self.finish_pending(final_pnl);
        self.pnl_last = final_pnl;
        std::mem::take(&mut self.records)
    }

    pub fn action_counts(&self) -> [u64; ACT_DIM] {
        self.actions_taken
    }
}

impl Maker for HybridMaker {
    fn on_step(&mut self, obs: &MakerObs) -> Vec<QuoteIntent> {
        let (sigma, median) = self.sigma.update(obs.mid);

        if let Some(prev) = self.last_mid {
            self.returns.push_back(obs.mid - prev);
            while self.returns.len() > 8 {
                self.returns.pop_front();
            }
        }
        self.last_mid = Some(obs.mid);

        while self.fill_steps.front().is_some_and(|s| *s + 32 < obs.step) {
            self.fill_steps.pop_front();
        }
        while self.markouts.front().is_some_and(|m| m.0 <= obs.step) {
            if let Some((_, price, side)) = self.markouts.pop_front() {
                let adverse = match side {
                    Side::Bid => obs.mid < price,
                    Side::Ask => obs.mid > price,
                };
                self.toxicity = 0.95 * self.toxicity + 0.05 * if adverse { 1.0 } else { 0.0 };
            }
        }

        self.finish_pending(obs.pnl);
        self.pnl_hist.push_back(obs.pnl);
        while self.pnl_hist.len() > 64 {
            self.pnl_hist.pop_front();
        }

        let state = self.state(obs, sigma, median);
        let tau = (obs.total_steps.saturating_sub(obs.step)).max(1);
        let sigma_eff = sigma.max(self.cfg.sigma_floor).max(1e-6);
        let base = as_quote(
            obs.mid as f64,
            obs.position as f64,
            self.cfg.gamma,
            sigma_eff,
            tau as f64,
            self.cfg.kappa,
        );

        let (spread_mult, skew_mult, size, action, logp, value) = match &self.net {
            Some(net) => {
                let eval = net.act(&state, self.explore, &mut self.rng);
                let action = eval.action.min(ACT_DIM - 1);
                self.actions_taken[action] += 1;
                let sp = action / 9;
                let sk = (action % 9) / 3;
                let sz = action % 3;
                (
                    self.cfg.spread_multipliers[sp],
                    self.cfg.skew_multipliers[sk],
                    self.cfg.sizes[sz].max(1),
                    action,
                    eval.logp,
                    eval.value,
                )
            }
            None => (1.0, 1.0, self.cfg.base_size.max(1), ACT_DIM / 2, 0.0, 0.0),
        };

        let variance_term = self.cfg.gamma * sigma_eff * sigma_eff * tau as f64;
        let reservation = obs.mid as f64 - skew_mult * obs.position as f64 * variance_term;
        let half = (base.half_spread * spread_mult).max(self.cfg.min_half_spread.max(1) as f64);
        let mut bid = (reservation - half).floor() as i64;
        let mut ask = (reservation + half).ceil() as i64;
        if bid >= ask {
            bid = obs.mid - 1;
            ask = obs.mid + 1;
        }

        if self.net.is_some() {
            self.pending = Some(Pending {
                state,
                action,
                logp,
                value,
                q: obs.position,
                half_spread: half,
            });
        }

        vec![
            QuoteIntent {
                side: Side::Bid,
                price: bid,
                qty: size,
            },
            QuoteIntent {
                side: Side::Ask,
                price: ask,
                qty: size,
            },
        ]
    }

    fn on_fill(&mut self, fill: &Fill) {
        self.fill_steps.push_back(fill.step);
        self.markouts
            .push_back((fill.step + 5, fill.price, fill.side));
    }

    fn on_episode_end(&mut self, _final_pnl: i64) {
        // The training driver calls `end_episode` explicitly so it can consume
        // the rollout. Do not touch `pnl_last` here: the trailing reward is
        // computed from it in `end_episode`.
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn obs(step: usize, mid: i64, position: i64) -> MakerObs {
        MakerObs {
            step,
            total_steps: 100,
            mid,
            best_bid: mid - 2,
            best_ask: mid + 2,
            position,
            pnl: 0,
            bid_depth: 3,
            ask_depth: 3,
            informed_intensity: 0.02,
        }
    }

    #[test]
    fn pure_policy_quotes_a_positive_spread_and_goes_inventory_flat() {
        let mut maker = HybridMaker::pure(PolicyConfig::default(), 1);
        let quotes = maker.on_step(&obs(0, 10_000, 0));
        assert_eq!(quotes.len(), 2);
        assert!(quotes[0].price < quotes[1].price);
        assert_eq!(quotes[0].qty, 1);
        let long = maker.on_step(&obs(1, 10_000, 8));
        assert!(long[1].price < 10_000 + 5);
    }
}
