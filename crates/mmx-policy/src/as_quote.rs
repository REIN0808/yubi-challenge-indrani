//! Avellaneda–Stoikov closed form, in tick units.
//!
//! Reservation price and optimal half-spread:
//!
//! ```text
//! r = s - q * gamma * sigma^2 * (T - t)
//! delta = 0.5 * gamma * sigma^2 * (T - t) + (1/gamma) * ln(1 + gamma/kappa)
//! bid = r - delta,  ask = r + delta
//! ```
//!
//! `sigma` is in ticks per sqrt(step), `T - t` is in steps, `kappa` is the
//! fill-intensity decay in the exponential intensity model.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AsQuote {
    pub reservation: f64,
    pub half_spread: f64,
    pub bid: f64,
    pub ask: f64,
}

/// Raw A–S quotes. Inputs are sanitised so the formula cannot produce NaN.
pub fn as_quote(mid: f64, inventory: f64, gamma: f64, sigma: f64, tau: f64, kappa: f64) -> AsQuote {
    let gamma = gamma.max(1e-6);
    let kappa = kappa.max(1e-6);
    let sigma = sigma.abs().max(1e-6);
    let tau = tau.max(0.0);
    let variance_term = gamma * sigma * sigma * tau;
    let reservation = mid - inventory * variance_term;
    let half_spread = 0.5 * variance_term + (1.0 / gamma) * (1.0 + gamma / kappa).ln();
    AsQuote {
        reservation,
        half_spread,
        bid: reservation - half_spread,
        ask: reservation + half_spread,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn hand_computed_example_matches_avellaneda_stoikov() {
        // mid = 1000, q = 1, gamma = 0.1, sigma = 2, T-t = 100, kappa = 1.5.
        // variance term  = gamma * sigma^2 * tau = 0.1 * 4 * 100 = 40
        // reservation    = 1000 - 1 * 40 = 960
        // spread term    = 0.5 * 40 = 20
        // inventory term = (1/0.1) * ln(1 + 0.1/1.5) = 10 * ln(1.0666667)
        //                = 10 * 0.064538521 = 0.64538521
        // delta          = 20.64538521
        // bid = 960 - 20.64538521 = 939.35461479  -> floor 939
        // ask = 960 + 20.64538521 = 980.64538521  -> ceil  981
        let q = as_quote(1_000.0, 1.0, 0.1, 2.0, 100.0, 1.5);
        assert!((q.reservation - 960.0).abs() < 1e-9);
        assert!((q.half_spread - 20.645_385_211_375_71).abs() < 1e-9);
        assert!((q.bid - 939.354_614_788_624_3).abs() < 1e-9);
        assert!((q.ask - 980.645_385_211_375_7).abs() < 1e-9);
        assert_eq!(q.bid.floor() as i64, 939);
        assert_eq!(q.ask.ceil() as i64, 981);
    }

    #[test]
    fn inventory_shifts_reservation_without_changing_spread() {
        let flat = as_quote(1_000.0, 0.0, 0.1, 2.0, 100.0, 1.5);
        let long = as_quote(1_000.0, 6.0, 0.1, 2.0, 100.0, 1.5);
        assert!((flat.half_spread - long.half_spread).abs() < 1e-12);
        assert!(long.reservation < flat.reservation);
        assert!(long.ask < flat.ask);
    }
}
