//! A 2x64 tanh MLP with separate policy and value heads, written by hand.
//! No ML crates: forward, backward, and Adam are all plain f32 vectors.

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

pub const OBS_DIM: usize = 9;

/// Uniform in [0, 1) without pulling in the full `rand` crate.
pub fn unit_interval(rng: &mut ChaCha8Rng) -> f32 {
    (rng.next_u32() >> 8) as f32 / (1u32 << 24) as f32
}
pub const HIDDEN: usize = 64;
pub const ACT_DIM: usize = 27;

/// One dense layer, row-major `[out][in]` weights.
#[derive(Clone, Debug)]
pub struct Layer {
    pub inp: usize,
    pub out: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Layer {
    fn random(inp: usize, out: usize, rng: &mut ChaCha8Rng) -> Self {
        let gain = (6.0f32 / (inp + out) as f32).sqrt();
        let w = (0..out * inp)
            .map(|_| (2.0 * unit_interval(rng) - 1.0) * gain)
            .collect();
        Self {
            inp,
            out,
            w,
            b: vec![0.0; out],
        }
    }

    fn zeros(inp: usize, out: usize) -> Self {
        Self {
            inp,
            out,
            w: vec![0.0; out * inp],
            b: vec![0.0; out],
        }
    }

    fn forward_into(&self, x: &[f32], out: &mut [f32]) {
        for o in 0..self.out {
            let row = &self.w[o * self.inp..(o + 1) * self.inp];
            let mut z = self.b[o];
            for i in 0..self.inp {
                z += row[i] * x[i];
            }
            out[o] = z;
        }
    }

    /// Adds parameter gradients and, when requested, input gradients.
    #[allow(clippy::needless_range_loop)]
    fn backward(
        &self,
        x: &[f32],
        dout: &[f32],
        dw: &mut [f32],
        db: &mut [f32],
        mut dx: Option<&mut [f32]>,
    ) {
        for o in 0..self.out {
            let g = dout[o];
            db[o] += g;
            if let Some(dx) = dx.as_deref_mut() {
                for i in 0..self.inp {
                    dx[i] += g * self.w[o * self.inp + i];
                }
            }
            for i in 0..self.inp {
                dw[o * self.inp + i] += g * x[i];
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Mlp {
    pub l1: Layer,
    pub l2: Layer,
    pub pi: Layer,
    pub v: Layer,
}

#[derive(Clone, Debug)]
pub struct Cache {
    pub input: Vec<f32>,
    pub h1: Vec<f32>,
    pub h2: Vec<f32>,
    pub logits: Vec<f32>,
    pub value: f32,
}

#[derive(Clone, Debug)]
pub struct MlpGrads {
    pub l1: Layer,
    pub l2: Layer,
    pub pi: Layer,
    pub v: Layer,
}

impl MlpGrads {
    pub fn zeros() -> Self {
        Self {
            l1: Layer::zeros(OBS_DIM, HIDDEN),
            l2: Layer::zeros(HIDDEN, HIDDEN),
            pi: Layer::zeros(HIDDEN, ACT_DIM),
            v: Layer::zeros(HIDDEN, 1),
        }
    }

    pub fn zero(&mut self) {
        self.l1.w.fill(0.0);
        self.l1.b.fill(0.0);
        self.l2.w.fill(0.0);
        self.l2.b.fill(0.0);
        self.pi.w.fill(0.0);
        self.pi.b.fill(0.0);
        self.v.w.fill(0.0);
        self.v.b.fill(0.0);
    }
}

impl Mlp {
    pub fn new(seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        Self {
            l1: Layer::random(OBS_DIM, HIDDEN, &mut rng),
            l2: Layer::random(HIDDEN, HIDDEN, &mut rng),
            pi: Layer::random(HIDDEN, ACT_DIM, &mut rng),
            v: Layer::random(HIDDEN, 1, &mut rng),
        }
    }

    pub fn forward(&self, x: &[f32]) -> Cache {
        let mut z1 = vec![0.0; HIDDEN];
        self.l1.forward_into(x, &mut z1);
        let h1: Vec<f32> = z1.iter().map(|z| z.tanh()).collect();
        let mut z2 = vec![0.0; HIDDEN];
        self.l2.forward_into(&h1, &mut z2);
        let h2: Vec<f32> = z2.iter().map(|z| z.tanh()).collect();
        let mut logits = vec![0.0; ACT_DIM];
        self.pi.forward_into(&h2, &mut logits);
        let mut value = [0.0f32];
        self.v.forward_into(&h2, &mut value);
        Cache {
            input: x.to_vec(),
            h1,
            h2,
            logits,
            value: value[0],
        }
    }

    /// Backpropagate from policy-logit and value sensitivities.
    pub fn backward(&self, cache: &Cache, dlogits: &[f32], dvalue: f32, grads: &mut MlpGrads) {
        let mut dh2 = vec![0.0f32; HIDDEN];
        self.pi.backward(
            &cache.h2,
            dlogits,
            &mut grads.pi.w,
            &mut grads.pi.b,
            Some(&mut dh2),
        );
        self.v.backward(
            &cache.h2,
            &[dvalue],
            &mut grads.v.w,
            &mut grads.v.b,
            Some(&mut dh2),
        );

        let dz2: Vec<f32> = dh2
            .iter()
            .zip(&cache.h2)
            .map(|(g, h)| g * (1.0 - h * h))
            .collect();
        let mut dh1 = vec![0.0f32; HIDDEN];
        self.l2.backward(
            &cache.h1,
            &dz2,
            &mut grads.l2.w,
            &mut grads.l2.b,
            Some(&mut dh1),
        );

        let dz1: Vec<f32> = dh1
            .iter()
            .zip(&cache.h1)
            .map(|(g, h)| g * (1.0 - h * h))
            .collect();
        self.l1
            .backward(&cache.input, &dz1, &mut grads.l1.w, &mut grads.l1.b, None);
    }

    pub fn weights(&self) -> MlpWeights {
        MlpWeights {
            l1_w: self.l1.w.clone(),
            l1_b: self.l1.b.clone(),
            l2_w: self.l2.w.clone(),
            l2_b: self.l2.b.clone(),
            pi_w: self.pi.w.clone(),
            pi_b: self.pi.b.clone(),
            v_w: self.v.w.clone(),
            v_b: self.v.b.clone(),
        }
    }

    pub fn from_weights(weights: &MlpWeights) -> Option<Self> {
        let expected = [
            (OBS_DIM * HIDDEN, weights.l1_w.len()),
            (HIDDEN, weights.l1_b.len()),
            (HIDDEN * HIDDEN, weights.l2_w.len()),
            (HIDDEN, weights.l2_b.len()),
            (HIDDEN * ACT_DIM, weights.pi_w.len()),
            (ACT_DIM, weights.pi_b.len()),
            (HIDDEN, weights.v_w.len()),
            (1, weights.v_b.len()),
        ];
        if expected.iter().any(|(a, b)| a != b) {
            return None;
        }
        Some(Self {
            l1: Layer {
                inp: OBS_DIM,
                out: HIDDEN,
                w: weights.l1_w.clone(),
                b: weights.l1_b.clone(),
            },
            l2: Layer {
                inp: HIDDEN,
                out: HIDDEN,
                w: weights.l2_w.clone(),
                b: weights.l2_b.clone(),
            },
            pi: Layer {
                inp: HIDDEN,
                out: ACT_DIM,
                w: weights.pi_w.clone(),
                b: weights.pi_b.clone(),
            },
            v: Layer {
                inp: HIDDEN,
                out: 1,
                w: weights.v_w.clone(),
                b: weights.v_b.clone(),
            },
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MlpWeights {
    pub l1_w: Vec<f32>,
    pub l1_b: Vec<f32>,
    pub l2_w: Vec<f32>,
    pub l2_b: Vec<f32>,
    pub pi_w: Vec<f32>,
    pub pi_b: Vec<f32>,
    pub v_w: Vec<f32>,
    pub v_b: Vec<f32>,
}

pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|z| (z - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    for p in &mut exps {
        *p /= sum;
    }
    exps
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn scalar_loss(mlp: &Mlp, x: &[f32], dlogits: &[f32], dvalue: f32) -> f32 {
        let cache = mlp.forward(x);
        cache
            .logits
            .iter()
            .zip(dlogits)
            .map(|(a, b)| a * b)
            .sum::<f32>()
            + cache.value * dvalue
    }

    fn check_layer(
        name: &str,
        get: impl Fn(&Mlp) -> &Layer,
        idx: usize,
        x: &[f32],
        dlogits: &[f32],
        dvalue: f32,
    ) {
        let mut mlp = Mlp::new(1234);
        let cache = mlp.forward(x);
        let mut grads = MlpGrads::zeros();
        mlp.backward(&cache, dlogits, dvalue, &mut grads);
        let analytic = match name {
            "l1" => grads.l1.w[idx],
            "l2" => grads.l2.w[idx],
            "pi" => grads.pi.w[idx],
            _ => grads.v.w[idx],
        };
        let eps = 1e-2f32;
        let base = get(&mlp).w[idx];
        get_mut(&mut mlp, name).w[idx] = base + eps;
        let up = scalar_loss(&mlp, x, dlogits, dvalue);
        get_mut(&mut mlp, name).w[idx] = base - eps;
        let down = scalar_loss(&mlp, x, dlogits, dvalue);
        get_mut(&mut mlp, name).w[idx] = base;
        let numeric = (up - down) / (2.0 * eps);
        let rel = (analytic - numeric).abs() / (analytic.abs() + numeric.abs() + 1e-6);
        assert!(
            rel < 1e-2,
            "{name}[{idx}] analytic={analytic} numeric={numeric} rel={rel}"
        );
    }

    fn get_mut<'a>(mlp: &'a mut Mlp, name: &str) -> &'a mut Layer {
        match name {
            "l1" => &mut mlp.l1,
            "l2" => &mut mlp.l2,
            "pi" => &mut mlp.pi,
            _ => &mut mlp.v,
        }
    }

    #[test]
    fn finite_difference_gradient_check() {
        let x: Vec<f32> = (0..OBS_DIM).map(|i| (i as f32 - 4.0) * 0.13).collect();
        let dlogits: Vec<f32> = (0..ACT_DIM)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.05)
            .collect();
        let dvalue = 0.7f32;
        for i in [0usize, 7, 19, 41] {
            check_layer("l1", |m| &m.l1, i, &x, &dlogits, dvalue);
            check_layer("l2", |m| &m.l2, i, &x, &dlogits, dvalue);
            check_layer("pi", |m| &m.pi, i, &x, &dlogits, dvalue);
            check_layer("v", |m| &m.v, i, &x, &dlogits, dvalue);
        }
    }
}
