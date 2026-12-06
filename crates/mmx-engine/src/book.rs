//! Integer-tick limit order book.
//!
//! Prices are absolute `i64` ticks. Ladders are `Vec<VecDeque<Rest>>` indexed
//! by `price - (anchor - half)`, i.e. by offset from a moving mid window.
//! There is no `BTreeMap` anywhere in the book.
//!
//! Every incoming order is matched against the opposite ladder *before* any
//! remainder is rested. In debug builds the book asserts `best_bid < best_ask`
//! after every event, so a crossed book is a programming error, not a market
//! state.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Side of an order or a fill (the agent's side for fills).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Side {
    Bid,
    Ask,
}

impl Side {
    pub fn opposite(self) -> Self {
        match self {
            Side::Bid => Side::Ask,
            Side::Ask => Side::Bid,
        }
    }

    pub fn sign(self) -> i64 {
        match self {
            Side::Bid => 1,
            Side::Ask => -1,
        }
    }
}

/// Who owns a resting order. Takers never rest, but are tagged while matching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    Agent,
    Rival(u8),
    Taker,
}

#[derive(Clone, Copy, Debug)]
pub struct Rest {
    pub id: u64,
    pub qty: i64,
    pub owner: Owner,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tif {
    Ioc,
    Rest,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OrderCmd {
    pub side: Side,
    pub price: i64,
    pub qty: i64,
    pub owner: Owner,
    pub tif: Tif,
    pub id: u64,
}

/// A risk-cleared order command.
///
/// The inner field is private crate state, so external code cannot fabricate a
/// command. The only public producer is [`crate::RiskEnvelope::clear`]:
///
/// ```compile_fail
/// use mmx_engine::{Cleared, Side};
/// let _forged = Cleared { cmd: todo!() };
/// ```
#[derive(Debug)]
pub struct Cleared {
    pub(crate) cmd: OrderCmd,
}

/// A fill against the agent's resting order, from the agent's point of view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fill {
    pub step: usize,
    pub side: Side,
    pub price: i64,
    pub qty: i64,
}

/// Agent cash and inventory. Cash is in ticks, position in contracts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    pub cash: i64,
    pub position: i64,
}

impl Ledger {
    pub fn mark_to_market(&self, mid: i64) -> i64 {
        self.cash + self.position * mid
    }

    fn execute(&mut self, side: Side, price: i64, qty: i64) {
        match side {
            Side::Bid => {
                self.position += qty;
                self.cash -= price * qty;
            }
            Side::Ask => {
                self.position -= qty;
                self.cash += price * qty;
            }
        }
    }
}

/// Ladder book with a moving price window.
pub struct Book {
    anchor: i64,
    half: usize,
    bids: Vec<VecDeque<Rest>>,
    asks: Vec<VecDeque<Rest>>,
}

impl Book {
    pub fn new(anchor: i64, half: usize) -> Self {
        let half = half.max(16);
        let len = 2 * half + 1;
        Self {
            anchor,
            half,
            bids: vec![VecDeque::new(); len],
            asks: vec![VecDeque::new(); len],
        }
    }

    fn base(&self) -> i64 {
        self.anchor - self.half as i64
    }

    fn index(&self, price: i64) -> Option<usize> {
        let off = price - self.base();
        if off >= 0 && (off as usize) < self.bids.len() {
            Some(off as usize)
        } else {
            None
        }
    }

    pub fn best_bid(&self) -> Option<i64> {
        self.bids
            .iter()
            .rposition(|q| !q.is_empty())
            .map(|i| self.base() + i as i64)
    }

    pub fn best_ask(&self) -> Option<i64> {
        self.asks
            .iter()
            .position(|q| !q.is_empty())
            .map(|i| self.base() + i as i64)
    }

    pub fn mid(&self) -> Option<i64> {
        match (self.best_bid(), self.best_ask()) {
            (Some(b), Some(a)) => Some((a + b) / 2),
            (Some(b), None) => Some(b),
            (None, Some(a)) => Some(a),
            (None, None) => None,
        }
    }

    pub fn depth(&self, side: Side) -> i64 {
        let ladders = match side {
            Side::Bid => &self.bids,
            Side::Ask => &self.asks,
        };
        ladders.iter().flat_map(|q| q.iter()).map(|r| r.qty).sum()
    }

    pub fn resting_orders(&self) -> usize {
        self.bids.iter().map(VecDeque::len).sum::<usize>()
            + self.asks.iter().map(VecDeque::len).sum::<usize>()
    }

    /// Rebuild the ladders around a new anchor when the mid drifts outside the
    /// middle half of the window. Orders outside the new window are cancelled.
    pub fn maybe_recenter(&mut self, mid: i64) {
        let drift = (mid - self.anchor).unsigned_abs() as usize;
        if drift <= self.half / 2 {
            return;
        }
        let old_base = self.base();
        let new_base = mid - self.half as i64;
        let len = self.bids.len();
        let mut bids = vec![VecDeque::new(); len];
        let mut asks = vec![VecDeque::new(); len];
        for (i, q) in std::mem::take(&mut self.bids).into_iter().enumerate() {
            let price = old_base + i as i64;
            let ni = price - new_base;
            if ni >= 0 && (ni as usize) < len {
                bids[ni as usize] = q;
            }
        }
        for (i, q) in std::mem::take(&mut self.asks).into_iter().enumerate() {
            let price = old_base + i as i64;
            let ni = price - new_base;
            if ni >= 0 && (ni as usize) < len {
                asks[ni as usize] = q;
            }
        }
        self.anchor = mid;
        self.bids = bids;
        self.asks = asks;
        self.assert_uncrossed();
    }

    pub fn clear(&mut self) {
        for q in &mut self.bids {
            q.clear();
        }
        for q in &mut self.asks {
            q.clear();
        }
    }

    pub fn cancel_owner(&mut self, owner: Owner) {
        for q in &mut self.bids {
            q.retain(|r| r.owner != owner);
        }
        for q in &mut self.asks {
            q.retain(|r| r.owner != owner);
        }
    }

    /// The only way to reach the book with an order.
    pub fn apply(
        &mut self,
        cleared: Cleared,
        step: usize,
        ledger: &mut Ledger,
        fills: &mut Vec<Fill>,
    ) {
        let cmd = cleared.cmd;
        debug_assert!(cmd.qty > 0, "non-positive order quantity");
        let mut remaining = cmd.qty;
        if cmd.side == Side::Bid {
            while remaining > 0 {
                let Some((idx, _)) = self.asks.iter().enumerate().find(|(_, q)| !q.is_empty())
                else {
                    break;
                };
                let ask_price = self.base() + idx as i64;
                if ask_price > cmd.price {
                    break;
                }
                let (rest, traded) = {
                    let q = self.asks[idx].front_mut().expect("non-empty ladder");
                    let traded = remaining.min(q.qty);
                    q.qty -= traded;
                    let rest = *q;
                    (rest, traded)
                };
                self.trade(
                    cmd.owner,
                    rest.owner,
                    Side::Bid,
                    ask_price,
                    traded,
                    ledger,
                    fills,
                    step,
                );
                if self.asks[idx].front().is_some_and(|q| q.qty == 0) {
                    self.asks[idx].pop_front();
                }
                remaining -= traded;
            }
            if remaining > 0
                && cmd.tif == Tif::Rest
                && let Some(idx) = self.index(cmd.price)
            {
                self.bids[idx].push_back(Rest {
                    id: cmd.id,
                    qty: remaining,
                    owner: cmd.owner,
                });
            }
        } else {
            while remaining > 0 {
                let Some((idx, _)) = self
                    .bids
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, q)| !q.is_empty())
                else {
                    break;
                };
                let bid_price = self.base() + idx as i64;
                if bid_price < cmd.price {
                    break;
                }
                let (rest, traded) = {
                    let q = self.bids[idx].front_mut().expect("non-empty ladder");
                    let traded = remaining.min(q.qty);
                    q.qty -= traded;
                    let rest = *q;
                    (rest, traded)
                };
                self.trade(
                    cmd.owner,
                    rest.owner,
                    Side::Ask,
                    bid_price,
                    traded,
                    ledger,
                    fills,
                    step,
                );
                if self.bids[idx].front().is_some_and(|q| q.qty == 0) {
                    self.bids[idx].pop_front();
                }
                remaining -= traded;
            }
            if remaining > 0
                && cmd.tif == Tif::Rest
                && let Some(idx) = self.index(cmd.price)
            {
                self.asks[idx].push_back(Rest {
                    id: cmd.id,
                    qty: remaining,
                    owner: cmd.owner,
                });
            }
        }
        debug_assert!(
            match (self.best_bid(), self.best_ask()) {
                (Some(b), Some(a)) => b < a,
                _ => true,
            },
            "crossed book after event"
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn trade(
        &mut self,
        aggressor: Owner,
        resting: Owner,
        aggressor_side: Side,
        price: i64,
        qty: i64,
        ledger: &mut Ledger,
        fills: &mut Vec<Fill>,
        step: usize,
    ) {
        debug_assert!(qty > 0);
        debug_assert!(
            !(aggressor == Owner::Agent && resting == Owner::Agent),
            "self-trade"
        );
        // The taker is `aggressor`; the maker is `resting`. The side of the
        // agent's fill depends on which side of the trade the agent is on.
        if aggressor == Owner::Agent {
            let side = aggressor_side;
            ledger.execute(side, price, qty);
            fills.push(Fill {
                step,
                side,
                price,
                qty,
            });
        }
        if resting == Owner::Agent {
            let side = aggressor_side.opposite();
            ledger.execute(side, price, qty);
            fills.push(Fill {
                step,
                side,
                price,
                qty,
            });
        }
    }

    fn assert_uncrossed(&self) {
        debug_assert!(match (self.best_bid(), self.best_ask()) {
            (Some(b), Some(a)) => b < a,
            _ => true,
        });
    }
}

/// Engine-internal constructor for taker orders, which never pass through the
/// agent's risk envelope. It is deliberately not reachable from other crates.
pub(crate) fn taker_cleared(side: Side, price: i64, qty: i64, id: u64) -> Cleared {
    Cleared {
        cmd: OrderCmd {
            side,
            price,
            qty,
            owner: Owner::Taker,
            tif: Tif::Ioc,
            id,
        },
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::{QuoteIntent, RiskEnvelope, RiskLimits};

    fn place(
        book: &mut Book,
        env: &mut RiskEnvelope,
        ledger: &mut Ledger,
        intents: &[QuoteIntent],
    ) {
        let cleared = env.clear(intents);
        for c in cleared {
            book.apply(c, 0, ledger, &mut Vec::new());
        }
    }

    #[test]
    fn book_never_crosses_and_respects_fifo() {
        let mut book = Book::new(1_000, 128);
        let mut env = RiskEnvelope::new(RiskLimits {
            max_position: 10,
            loss_budget: 1_000,
            deposit_per_step: 1,
            max_drawdown: 500,
        });
        let mut ledger = Ledger::default();
        env.begin_step(0, 0);
        place(
            &mut book,
            &mut env,
            &mut ledger,
            &[
                QuoteIntent {
                    side: Side::Bid,
                    price: 999,
                    qty: 2,
                },
                QuoteIntent {
                    side: Side::Bid,
                    price: 999,
                    qty: 3,
                },
                QuoteIntent {
                    side: Side::Ask,
                    price: 1_001,
                    qty: 4,
                },
            ],
        );
        assert_eq!(book.best_bid(), Some(999));
        assert_eq!(book.best_ask(), Some(1_001));
        assert_eq!(book.depth(Side::Bid), 5);
        let first_id = book.bids[book.index(999).unwrap()].front().unwrap().id;

        // A taker sell at 999 must consume the oldest resting order first.
        let mut fills = Vec::new();
        book.apply(
            taker_cleared(Side::Ask, 999, 1, 99),
            1,
            &mut Ledger::default(),
            &mut fills,
        );
        assert_eq!(
            book.bids[book.index(999).unwrap()].front().unwrap().id,
            first_id
        );
        assert_eq!(book.depth(Side::Bid), 4);
        assert!(book.best_bid().unwrap() < book.best_ask().unwrap());
    }

    #[test]
    fn cash_and_position_are_conserved_across_a_round_trip() {
        let mut book = Book::new(100, 64);
        let mut env = RiskEnvelope::new(RiskLimits {
            max_position: 5,
            loss_budget: 100,
            deposit_per_step: 1,
            max_drawdown: 50,
        });
        let mut ledger = Ledger::default();
        env.begin_step(0, 0);
        place(
            &mut book,
            &mut env,
            &mut ledger,
            &[
                QuoteIntent {
                    side: Side::Bid,
                    price: 100,
                    qty: 1,
                },
                QuoteIntent {
                    side: Side::Ask,
                    price: 101,
                    qty: 1,
                },
            ],
        );
        let mut fills = Vec::new();
        // Taker sells into our bid, then buys our ask.
        book.apply(
            taker_cleared(Side::Ask, 100, 1, 1),
            1,
            &mut ledger,
            &mut fills,
        );
        assert_eq!(
            ledger,
            Ledger {
                cash: -100,
                position: 1
            }
        );
        book.apply(
            taker_cleared(Side::Bid, 101, 1, 2),
            2,
            &mut ledger,
            &mut fills,
        );
        assert_eq!(
            ledger,
            Ledger {
                cash: 1,
                position: 0
            }
        );
        assert_eq!(fills.len(), 2);
        assert_eq!(
            ledger.cash,
            -fills
                .iter()
                .map(|f| f.price * f.qty * f.side.sign())
                .sum::<i64>()
        );
        assert_eq!(ledger.mark_to_market(100), 1);
        assert_eq!(book.resting_orders(), 0);
    }
}
