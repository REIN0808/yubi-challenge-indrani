//! PPO with hand-written forward/backward passes.

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::mlp::{ACT_DIM, Mlp, MlpGrads, MlpWeights, OBS_DIM, softmax, unit_interval};

/// One on-policy transition.
#[derive(Clone, Debug)]
pub struct StepRecord {
    pub state: [f32; OBS_DIM],
    pub action: usize,
    pub logp: f32,
    pub value: f32,
    pub reward: f32,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct TrainStats {
    pub total_loss: f32,
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    pub approx_kl: f32,
    pub clip_fraction: f32,
}

/// A frozen policy snapshot used for acting.
#[derive(Clone, Debug)]
pub struct PpoNet {
    mlp: Mlp,
}

#[derive(Clone, Copy, Debug)]
pub struct ActionEval {
    pub action: usize,
    pub logp: f32,
    pub value: f32,
}

impl PpoNet {
    pub fn new(seed: u64) -> Self {
        Self {
            mlp: Mlp::new(seed),
        }
    }

    pub fn from_weights(weights: &MlpWeights) -> Option<Self> {
        Mlp::from_weights(weights).map(|mlp| Self { mlp })
    }

    pub fn weights(&self) -> MlpWeights {
        self.mlp.weights()
    }

    pub fn act(&self, state: &[f32; OBS_DIM], explore: bool, rng: &mut ChaCha8Rng) -> ActionEval {
        let cache = self.mlp.forward(state);
        let probs = softmax(&cache.logits);
        let action = if explore {
            let u = unit_interval(rng);
            let mut acc = 0.0f32;
            let mut chosen = ACT_DIM - 1;
            for (i, p) in probs.iter().enumerate() {
                acc += p;
                if u <= acc {
                    chosen = i;
                    break;
                }
            }
            chosen
        } else {
            let mut best = 0usize;
            for i in 1..ACT_DIM {
                if probs[i] > probs[best] {
                    best = i;
                }
            }
            best
        };
        ActionEval {
            action,
            logp: probs[action].max(1e-12).ln(),
            value: cache.value,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TrainingConfig {
    pub iters: usize,
    pub rollout_steps: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip: f32,
    pub entropy_coef: f32,
    pub value_coef: f32,
    pub lr: f32,
    pub seed: u64,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            iters: 40,
            rollout_steps: 512,
            epochs: 4,
            batch_size: 64,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip: 0.2,
            entropy_coef: 0.01,
            value_coef: 0.5,
            lr: 1e-3,
            seed: 7,
        }
    }
}

#[derive(Clone, Debug)]
struct AdamLayer {
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

impl AdamLayer {
    fn zeros(inp: usize, out: usize) -> Self {
        Self {
            mw: vec![0.0; inp * out],
            vw: vec![0.0; inp * out],
            mb: vec![0.0; out],
            vb: vec![0.0; out],
        }
    }
}

#[derive(Clone, Debug)]
struct Adam {
    l1: AdamLayer,
    l2: AdamLayer,
    pi: AdamLayer,
    v: AdamLayer,
    t: u32,
}

impl Adam {
    fn new() -> Self {
        Self {
            l1: AdamLayer::zeros(OBS_DIM, crate::mlp::HIDDEN),
            l2: AdamLayer::zeros(crate::mlp::HIDDEN, crate::mlp::HIDDEN),
            pi: AdamLayer::zeros(crate::mlp::HIDDEN, ACT_DIM),
            v: AdamLayer::zeros(crate::mlp::HIDDEN, 1),
            t: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn update(
        t: u32,
        w: &mut [f32],
        b: &mut [f32],
        gw: &[f32],
        gb: &[f32],
        mw: &mut [f32],
        vw: &mut [f32],
        mb: &mut [f32],
        vb: &mut [f32],
        lr: f32,
    ) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let t = t as f32;
        let bc1 = 1.0 - b1.powf(t);
        let bc2 = 1.0 - b2.powf(t);
        for i in 0..w.len() {
            mw[i] = b1 * mw[i] + (1.0 - b1) * gw[i];
            vw[i] = b2 * vw[i] + (1.0 - b2) * gw[i] * gw[i];
            w[i] -= lr * (mw[i] / bc1) / ((vw[i] / bc2).sqrt() + eps);
        }
        for i in 0..b.len() {
            mb[i] = b1 * mb[i] + (1.0 - b1) * gb[i];
            vb[i] = b2 * vb[i] + (1.0 - b2) * gb[i] * gb[i];
            b[i] -= lr * (mb[i] / bc1) / ((vb[i] / bc2).sqrt() + eps);
        }
    }
}

/// PPO trainer owning the canonical parameters.
pub struct PpoTrainer {
    mlp: Mlp,
    grads: MlpGrads,
    adam: Adam,
    cfg: TrainingConfig,
}

impl PpoTrainer {
    pub fn new(cfg: &TrainingConfig) -> Self {
        Self {
            mlp: Mlp::new(cfg.seed),
            grads: MlpGrads::zeros(),
            adam: Adam::new(),
            cfg: cfg.clone(),
        }
    }

    pub fn from_weights(cfg: &TrainingConfig, weights: &MlpWeights) -> Option<Self> {
        Some(Self {
            mlp: Mlp::from_weights(weights)?,
            grads: MlpGrads::zeros(),
            adam: Adam::new(),
            cfg: cfg.clone(),
        })
    }

    pub fn net(&self) -> PpoNet {
        PpoNet {
            mlp: self.mlp.clone(),
        }
    }

    pub fn weights(&self) -> MlpWeights {
        self.mlp.weights()
    }

    fn gae(&self, records: &[StepRecord], last_value: f32) -> (Vec<f32>, Vec<f32>) {
        let n = records.len();
        let mut advantages = vec![0.0f32; n];
        let mut gae = 0.0f32;
        for i in (0..n).rev() {
            let (next_value, mask) = if i + 1 < n {
                (records[i + 1].value, 1.0)
            } else {
                (last_value, 0.0)
            };
            let delta = records[i].reward + self.cfg.gamma * next_value * mask - records[i].value;
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * mask * gae;
            advantages[i] = gae;
        }
        let returns: Vec<f32> = advantages
            .iter()
            .zip(records)
            .map(|(a, r)| a + r.value)
            .collect();
        (advantages, returns)
    }

    fn normalise(adv: &mut [f32]) {
        let n = adv.len() as f32;
        let mean = adv.iter().sum::<f32>() / n;
        let var = adv.iter().map(|a| (a - mean) * (a - mean)).sum::<f32>() / n;
        let std = var.sqrt().max(1e-6);
        for a in adv {
            *a = (*a - mean) / std;
        }
    }

    /// Mean clipped surrogate objective for a fixed batch, used by tests and
    /// diagnostics.
    pub fn mean_surrogate(&self, records: &[StepRecord], last_value: f32) -> f32 {
        if records.is_empty() {
            return 0.0;
        }
        let (mut adv, _) = self.gae(records, last_value);
        Self::normalise(&mut adv);
        let mut sum = 0.0;
        for (r, a) in records.iter().zip(&adv) {
            let cache = self.mlp.forward(&r.state);
            let probs = softmax(&cache.logits);
            let logp = probs[r.action.min(ACT_DIM - 1)].max(1e-12).ln();
            let ratio = (logp - r.logp).exp();
            let clipped = ratio.clamp(1.0 - self.cfg.clip, 1.0 + self.cfg.clip);
            sum += (ratio * a).min(clipped * a);
        }
        sum / records.len() as f32
    }

    /// Train on one rollout. Returns averaged diagnostics.
    pub fn train(&mut self, records: &[StepRecord], last_value: f32, seed: u64) -> TrainStats {
        if records.is_empty() {
            return TrainStats::default();
        }
        let (mut adv, returns) = self.gae(records, last_value);
        Self::normalise(&mut adv);

        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x0050_504F);
        let mut indices: Vec<usize> = (0..records.len()).collect();
        for i in (1..indices.len()).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            indices.swap(i, j);
        }

        let mut stats = TrainStats::default();
        let mut batches = 0usize;
        for _epoch in 0..self.cfg.epochs.max(1) {
            for batch in indices.chunks(self.cfg.batch_size.max(1)) {
                self.grads.zero();
                let n = batch.len() as f32;
                for &idx in batch {
                    let r = &records[idx];
                    let a = adv[idx];
                    let ret = returns[idx];
                    let cache = self.mlp.forward(&r.state);
                    let probs = softmax(&cache.logits);
                    let action = r.action.min(ACT_DIM - 1);
                    let logp = probs[action].max(1e-12).ln();
                    let ratio = (logp - r.logp).exp();
                    let clipped = ratio.clamp(1.0 - self.cfg.clip, 1.0 + self.cfg.clip);
                    let surrogate = (ratio * a).min(clipped * a);
                    let entropy: f32 = -probs
                        .iter()
                        .map(|p| p.max(1e-12) * p.max(1e-12).ln())
                        .sum::<f32>();
                    stats.total_loss += -surrogate - self.cfg.entropy_coef * entropy;
                    stats.policy_loss += -surrogate;
                    stats.value_loss += 0.5 * (cache.value - ret) * (cache.value - ret);
                    stats.entropy += entropy;
                    stats.approx_kl += (ratio - 1.0) - ratio.ln();
                    if (ratio - 1.0).abs() > self.cfg.clip {
                        stats.clip_fraction += 1.0;
                    }

                    let unclipped_selected = ratio * a <= clipped * a;
                    let dlogp = if unclipped_selected { -a * ratio } else { 0.0 };
                    let mut dlogits = vec![0.0f32; ACT_DIM];
                    for i in 0..ACT_DIM {
                        let indicator = if i == action { 1.0 } else { 0.0 };
                        dlogits[i] = dlogp * (indicator - probs[i]);
                        dlogits[i] +=
                            self.cfg.entropy_coef * probs[i] * (probs[i].max(1e-12).ln() + entropy);
                    }
                    let dvalue = self.cfg.value_coef * (cache.value - ret);
                    self.mlp.backward(&cache, &dlogits, dvalue, &mut self.grads);
                }
                for g in [
                    &mut self.grads.l1.w,
                    &mut self.grads.l1.b,
                    &mut self.grads.l2.w,
                    &mut self.grads.l2.b,
                    &mut self.grads.pi.w,
                    &mut self.grads.pi.b,
                    &mut self.grads.v.w,
                    &mut self.grads.v.b,
                ] {
                    for x in g.iter_mut() {
                        *x /= n;
                    }
                }
                self.adam.t += 1;
                let lr = self.cfg.lr;
                let t = self.adam.t;
                Adam::update(
                    t,
                    &mut self.mlp.l1.w,
                    &mut self.mlp.l1.b,
                    &self.grads.l1.w,
                    &self.grads.l1.b,
                    &mut self.adam.l1.mw,
                    &mut self.adam.l1.vw,
                    &mut self.adam.l1.mb,
                    &mut self.adam.l1.vb,
                    lr,
                );
                Adam::update(
                    t,
                    &mut self.mlp.l2.w,
                    &mut self.mlp.l2.b,
                    &self.grads.l2.w,
                    &self.grads.l2.b,
                    &mut self.adam.l2.mw,
                    &mut self.adam.l2.vw,
                    &mut self.adam.l2.mb,
                    &mut self.adam.l2.vb,
                    lr,
                );
                Adam::update(
                    t,
                    &mut self.mlp.pi.w,
                    &mut self.mlp.pi.b,
                    &self.grads.pi.w,
                    &self.grads.pi.b,
                    &mut self.adam.pi.mw,
                    &mut self.adam.pi.vw,
                    &mut self.adam.pi.mb,
                    &mut self.adam.pi.vb,
                    lr,
                );
                Adam::update(
                    t,
                    &mut self.mlp.v.w,
                    &mut self.mlp.v.b,
                    &self.grads.v.w,
                    &self.grads.v.b,
                    &mut self.adam.v.mw,
                    &mut self.adam.v.vw,
                    &mut self.adam.v.mb,
                    &mut self.adam.v.vb,
                    lr,
                );
                batches += 1;
            }
        }
        let denom = batches.max(1) as f32 * self.cfg.batch_size.max(1) as f32;
        stats.total_loss /= denom;
        stats.policy_loss /= denom;
        stats.value_loss /= denom;
        stats.entropy /= denom;
        stats.approx_kl /= denom;
        stats.clip_fraction /= denom;
        stats
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn fixed_batch(trainer: &PpoTrainer) -> Vec<StepRecord> {
        let net = trainer.net();
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        (0..256)
            .map(|i| {
                let state: [f32; OBS_DIM] =
                    std::array::from_fn(|j| ((i * 13 + j * 7) % 17) as f32 / 17.0 - 0.5);
                let eval = net.act(&state, false, &mut rng);
                StepRecord {
                    state,
                    action: (i % ACT_DIM),
                    logp: {
                        let cache = net.mlp.forward(&state);
                        let probs = softmax(&cache.logits);
                        probs[i % ACT_DIM].max(1e-12).ln()
                    },
                    value: eval.value,
                    reward: 1.0 + (i % 5) as f32 * 0.1,
                }
            })
            .collect()
    }

    #[test]
    fn ppo_loss_is_finite_and_surrogate_improves() {
        let cfg = TrainingConfig {
            epochs: 4,
            lr: 3e-3,
            ..TrainingConfig::default()
        };
        let mut trainer = PpoTrainer::new(&cfg);
        let batch = fixed_batch(&trainer);
        let before = trainer.mean_surrogate(&batch, 0.0);
        let stats = trainer.train(&batch, 0.0, 5);
        let after = trainer.mean_surrogate(&batch, 0.0);
        assert!(stats.total_loss.is_finite(), "{stats:?}");
        assert!(stats.policy_loss.is_finite());
        assert!(stats.value_loss.is_finite());
        assert!(stats.entropy.is_finite());
        assert!(before.is_finite() && after.is_finite());
        assert!(
            after > before,
            "surrogate did not improve: {before} -> {after}"
        );
    }

    #[test]
    fn deterministic_training_from_same_seed() {
        let cfg = TrainingConfig {
            epochs: 2,
            ..TrainingConfig::default()
        };
        let batch = fixed_batch(&PpoTrainer::new(&cfg));
        let mut a = PpoTrainer::new(&cfg);
        let mut b = PpoTrainer::new(&cfg);
        let sa = a.train(&batch, 0.0, 11);
        let sb = b.train(&batch, 0.0, 11);
        assert_eq!(sa.total_loss.to_bits(), sb.total_loss.to_bits());
        assert_eq!(a.weights().pi_w, b.weights().pi_w);
    }
}
