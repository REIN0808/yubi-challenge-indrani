//! `mmx-policy`: Avellaneda–Stoikov quoting plus a PPO overlay and PPO learner.

pub mod as_quote;
pub mod hybrid;
pub mod mlp;
pub mod ppo;

use serde::{Deserialize, Serialize};

pub use as_quote::{AsQuote, as_quote};
pub use hybrid::HybridMaker;
pub use mlp::MlpWeights;
pub use ppo::{PpoNet, PpoTrainer, StepRecord, TrainStats, TrainingConfig};

/// A–S and overlay parameters.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PolicyConfig {
    pub gamma: f64,
    pub kappa: f64,
    pub sigma_ewma: f64,
    pub sigma_floor: f64,
    pub sigma_window: usize,
    pub max_position: i64,
    pub base_size: i64,
    pub min_half_spread: i64,
    pub spread_multipliers: [f64; 3],
    pub skew_multipliers: [f64; 3],
    pub sizes: [i64; 3],
    pub inventory_penalty: f32,
    pub spread_penalty: f32,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            gamma: 0.1,
            kappa: 1.5,
            sigma_ewma: 0.05,
            sigma_floor: 0.5,
            sigma_window: 64,
            max_position: 8,
            base_size: 1,
            min_half_spread: 1,
            spread_multipliers: [0.6, 1.2, 2.4],
            skew_multipliers: [0.0, 1.0, 2.0],
            sizes: [1, 2, 3],
            inventory_penalty: 0.5,
            spread_penalty: 0.05,
        }
    }
}

impl PolicyConfig {
    pub fn validate(&self) -> Result<(), String> {
        let mut bad = Vec::new();
        if !self.gamma.is_finite() || self.gamma <= 0.0 {
            bad.push("gamma must be positive");
        }
        if !self.kappa.is_finite() || self.kappa <= 0.0 {
            bad.push("kappa must be positive");
        }
        if self.sigma_window == 0 {
            bad.push("sigma_window must be positive");
        }
        if self.max_position < 1 {
            bad.push("max_position must be positive");
        }
        if self
            .spread_multipliers
            .iter()
            .any(|m| !m.is_finite() || *m <= 0.0)
        {
            bad.push("spread multipliers must be positive");
        }
        if bad.is_empty() {
            Ok(())
        } else {
            Err(bad.join(", "))
        }
    }
}

/// A trained checkpoint written by `mmx train`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedAgent {
    pub policy: PolicyConfig,
    pub training: TrainingConfig,
    pub weights: MlpWeights,
    pub meta: AgentMeta,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AgentMeta {
    pub iterations: usize,
    pub seed: u64,
    pub final_reward: i64,
    pub note: String,
}
