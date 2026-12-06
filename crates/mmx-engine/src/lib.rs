//! `mmx-engine`: deterministic integer-tick market simulator with a
//! Hawkes-clustered informed flow and an engine-enforced risk envelope.
//!
//! The engine knows nothing about Avellaneda–Stoikov or PPO. Participants are
//! driven by the [`Maker`] and [`Taker`] traits.

pub mod book;
pub mod envelope;
pub mod sim;

pub use book::{Book, Cleared, Fill, Ledger, Owner, Side};
pub use envelope::{QuoteIntent, RiskEnvelope, RiskLimits};
pub use sim::{
    EngineError, Maker, MakerObs, MarketView, RunReport, SimConfig, Taker, TakerOrder, run,
};
