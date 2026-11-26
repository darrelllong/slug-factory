//! Splitting the word-sized composite cofactors the sieves leave behind.
//!
//! With two large primes allowed on a side, a relation can leave a cofactor
//! `c = p·q` with both factors above the factor base (Lenstra & Manasse,
//! *Factoring with two large primes*, Math. Comp. 63 (1994), 785–798). At
//! one word the split is a few curves of ECM with a stage two
//! ([`crate::ecm::Ecm`]), then Pollard's rho with Brent's cycle finding
//! (Pollard, BIT 15 (1975), 331–334; Brent, BIT 20 (1980), 176–184) in
//! fixed-width Montgomery arithmetic for what the curves miss, expecting
//! `O(√p)` steps for the smaller factor `p`; at two words rho alone.

use std::sync::OnceLock;

use rump::modular::{Montgomery128, Montgomery64};
use rump::number_theory::{is_prime_u64, is_probable_prime, is_strong_probable_prime_u64};
use rump::BigUint;

use crate::ecm::Ecm;

/// The ECM a word-sized cofactor gets before rho: stage one to 150, stage
/// two to 6 000, eight curves. Chosen on a sample of a 120-digit sieve's
/// cofactors, 43 to 54 bits, where these curves split nearly all and a
/// larger stage one or a longer stage two bought fewer finds for the time
/// than more curves did. Not measured on
/// other sizes of cofactor.
const ECM_B1: u64 = 150;
const ECM_B2: u64 = 6_000;
const ECM_CURVES: usize = 8;

/// The plan, made once: its tables are the same for every cofactor.
fn ecm() -> &'static Ecm {
    static PLAN: OnceLock<Ecm> = OnceLock::new();
    PLAN.get_or_init(|| Ecm::new(ECM_B1, ECM_B2).expect("tables of six thousand bytes"))
}

/// A cofactor of up to two words that passed the cheap screen: odd, and
/// not a probable prime. Made by [`screen`] and split by [`split_screened`],
/// apart, so that a relation's two sides can both be screened before
/// either is split: the screen is one probable-prime round, the split is
/// ECM or rho, and a side the screen refuses costs no split of the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Screened(u128);

impl Screened {
    /// The cofactor.
    #[must_use]
    pub(crate) fn value(self) -> u128 {
        self.0
    }
}

/// `c` screened: `None` for an even cofactor, one under four, or a
/// probable prime.
///
/// A prime is refused on one strong probable-prime round to base 2 for a
/// word, not proved: a proof repeats the round over more bases. A composite
/// that passes base 2 is refused with the primes: below 2⁶⁴ there are
/// 31 894 014 such, one odd integer in 2.9×10¹¹, which is their density
/// among integers; how many sieve cofactors it costs is not measured. The
/// two parts of a split are still proved prime. Past a word, rump's
/// probable-prime test.
#[must_use]
pub(crate) fn screen(c: u128) -> Option<Screened> {
    let passes = match u64::try_from(c) {
        Ok(word) => word >= 4 && word & 1 == 1 && !is_strong_probable_prime_u64(word, 2),
        Err(_) => c & 1 == 1 && !is_probable_prime(&BigUint::from_u128(c)),
    };
    passes.then_some(Screened(c))
}

/// The two prime factors of a screened semiprime, smaller first.
///
/// `None` when `c` is not a semiprime this module can split, or a part does
/// not fit a word; the caller discards the relation. A word's cofactor goes
/// to ECM, then rho; a wider one to rho. The curves and walks are drawn
/// from the cofactor, so a cofactor splits the same way every run.
#[must_use]
pub(crate) fn split_screened(c: Screened) -> Option<(u64, u64)> {
    let c = c.0;
    let divisor = match u64::try_from(c) {
        Ok(word) => {
            let mut rng = crate::rng::seeded_rng(word ^ 0xecc0_ffee_dead_beef);
            u128::from(
                ecm()
                    .split64(word, ECM_CURVES, &mut rng)
                    .or_else(|| rho_word(word))?,
            )
        }
        Err(_) => rho_wide(c)?,
    };
    let (small, large) = if divisor <= c / divisor {
        (divisor, c / divisor)
    } else {
        (c / divisor, divisor)
    };
    let (small, large) = (u64::try_from(small).ok()?, u64::try_from(large).ok()?);
    // Check the contract: exactly two primes.
    (u128::from(small) * u128::from(large) == c && is_prime_u64(small) && is_prime_u64(large))
        .then_some((small, large))
}

/// [`screen`] and [`split_screened`] in one, for a cofactor screened and
/// split together: the tests' form.
#[cfg(test)]
fn split_semiprime(c: u128) -> Option<(u64, u64)> {
    split_screened(screen(c)?)
}

/// Where every walk starts.
const START: u64 = 2;

/// Multiples of `c^{1/4}` the walks of one cofactor may evaluate, all
/// offsets together.
///
/// The least prime `p` of a two-prime cofactor `c` is at most `√c`. The walk
/// mod `p` enters its cycle after `μ` steps and repeats with period `λ`, and
/// `λ + μ` exceeds `k·√p` with probability about `e^{−k²/2}` (Brent, *An
/// improved Monte Carlo factorization algorithm*, BIT 20 (1980), 176–184);
/// `k = 6` leaves `e^{−18}`. Brent's search detects the repeat once its
/// stretch `r` reaches `λ + μ`, so `r < 2(λ + μ)`, and a stretch of `r` has
/// cost `2r` evaluations after `2r` for the stretches before it: at most
/// `8(λ + μ)` in all. A budget of `8·6 = 48` multiples of `√p ≤ c^{1/4}`
/// therefore covers all but an `e^{−18}` share of walks of a map that
/// behaves as a random one; the maps here are the fixed `x² + c` for
/// successive `c`, so that is the model's share, not a measured rate of refusal. A
/// cofactor that exhausts the budget is refused.
const BUDGET_PER_QUARTER_POWER: u64 = 48;

/// The evaluation budget for a cofactor of `bits` bits: the multiple above
/// of `2^{⌈bits/4⌉} ≥ c^{1/4}`, with two gcd batches of slack so that a short
/// budget still reaches a gcd.
fn budget(bits: u32) -> u64 {
    let quarter = 1u64 << bits.div_ceil(4);
    BUDGET_PER_QUARTER_POWER
        .saturating_mul(quarter)
        .saturating_add(2 * crate::rho::GCD_BATCH as u64)
}

/// Successive nonzero offsets within the shared evaluation allowance.
/// A failed walk spends at least three evaluations: an advance, a
/// comparison, and a replay. Thus at most `budget / 3` failures fit, with
/// no separate restart limit. A stopped walk ends the search even when
/// some allowance remains; each offset is below the Montgomery modulus.
fn rho_wide(n: u128) -> Option<u128> {
    let domain = Montgomery128::new(n)?;
    let mut remaining = budget(128 - n.leading_zeros());
    for offset in 1..n {
        match crate::rho::word::attempt(&domain, offset, u128::from(START), &mut remaining) {
            crate::rho::WalkOutcome::Factor(divisor) => return Some(divisor),
            crate::rho::WalkOutcome::Failed => {}
            crate::rho::WalkOutcome::Stopped => return None,
        }
    }
    None
}

/// The one-word form of [`rho_wide`], with the same stopping rule.
fn rho_word(n: u64) -> Option<u64> {
    let domain = Montgomery64::new(n)?;
    let mut remaining = budget(64 - n.leading_zeros());
    for offset in 1..n {
        match crate::rho::word::attempt(&domain, offset, START, &mut remaining) {
            crate::rho::WalkOutcome::Factor(divisor) => return Some(divisor),
            crate::rho::WalkOutcome::Failed => {}
            crate::rho::WalkOutcome::Stopped => return None,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Modulo the prime eleven every walk fails, but all ten nonzero
    /// offsets fit in the allowance. The driver must reach every one of
    /// them, with no cap on the walks, and stop at the modulus. This
    /// tests the drivers directly; the production screen refuses primes.
    #[test]
    fn the_allowance_can_reach_every_nonzero_offset() {
        let check = |run: &dyn Fn() -> Option<u128>| {
            let before = crate::rho::REPLAYS.with(std::cell::Cell::get);
            assert_eq!(run(), None);
            let after = crate::rho::REPLAYS.with(std::cell::Cell::get);
            assert_eq!(after - before, 10);
        };
        check(&|| rho_word(11).map(u128::from));
        check(&|| rho_wide(11));
    }

    #[test]
    fn semiprimes_of_the_cofactor_shape_split() {
        for &(p, q) in &[
            (1_000_003u64, 1_000_033u64),
            (2_000_003, 2_000_029),
            (15_485_863, 15_485_867),
            (104_729, 224_737),
        ] {
            let (small, large) = split_semiprime(u128::from(p * q)).expect("a semiprime splits");
            assert_eq!((small, large), (p.min(q), p.max(q)));
        }
    }

    #[test]
    fn semiprimes_of_two_words_split() {
        // Parts of 33 to 60 bits, so the product needs two words.
        for &(p, q) in &[
            (4_294_967_311u64, 4_294_967_357u64),
            (1_099_511_627_791, 1_099_511_627_803),
            (1_152_921_504_606_847_009, 4_294_967_311),
        ] {
            let c = u128::from(p) * u128::from(q);
            let (small, large) = split_semiprime(c).expect("a semiprime splits");
            assert_eq!((small, large), (p.min(q), p.max(q)));
        }
        assert!(split_semiprime(u128::from(1_099_511_627_791u64) * 3).is_some());
        assert!(
            split_semiprime((1u128 << 89) - 1).is_none(),
            "a Mersenne prime is not a semiprime"
        );
    }

    #[test]
    fn squares_of_primes_split_into_the_pair() {
        let p = 1_299_709u64;
        assert_eq!(split_semiprime(u128::from(p * p)), Some((p, p)));
    }

    #[test]
    fn non_semiprimes_are_refused() {
        assert_eq!(split_semiprime(1_000_003), None, "a prime");
        assert_eq!(split_semiprime(8), None, "even");
        assert_eq!(split_semiprime(3), None, "too small");
        // Three factors: one part of the split is composite.
        let three = 1_009u128 * 2_003 * 3_001;
        assert_eq!(split_semiprime(three), None);
    }
}
