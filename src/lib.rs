//! Integer factorization on top of the [rump](https://github.com/darrelllong/rump)
//! multiprecision kernels.
//!
//! [rump](https://github.com/darrelllong/rump) supplies the multiprecision,
//! modular, polynomial, finite-field, lattice, and number-theory operations,
//! and [entropy](https://github.com/darrelllong/entropy) the random
//! generators; [`rng::RumpRngAdapter`] joins the two generator traits.
//!
//! - [`pollard_rho`]: Pollard's rho with Brent's cycle detection and batched
//!   gcd in the Montgomery domain. `O(√p)` for the least prime factor `p`, so
//!   best when one factor is small.
//! - [`Ecm`]: the elliptic-curve method for one-word composites, planned
//!   once with a stage two, which splits the cofactors the sieves leave.
//! - [`quadratic_sieve`]: the multiple-polynomial quadratic sieve, with the
//!   Knuth–Schroeppel multiplier, prime powers sieved, a sign column for
//!   `−1`, and a per-block threshold. Its cost depends on the size of `n`, not
//!   on its factors.
//! - [`number_field_sieve`]: the general number field sieve, with polynomial
//!   selection, rational and algebraic factor bases, a special-`q` lattice
//!   sieve, quadratic characters, and an algebraic square root.
//! - [`discrete_log`]: the discrete logarithm in a prime field by index
//!   calculus, for a safe prime and a primitive root.
//! - [`fn@factor`]: the complete driver. Trial division, Baillie–PSW, and
//!   perfect-power checks, then a forced or automatically selected method at
//!   every composite cofactor.
//!
//! Numbers go in and out as decimal through rump's `FromStr` and `Display`.
//!
//! ```
//! use factoring::factor;
//! use rump::BigUint;
//!
//! // 2^64 + 1 = 274177 · 67280421310721 (Landry, 1880).
//! let n: BigUint = "18446744073709551617".parse().expect("decimal digits");
//! let result = factor(&n);
//!
//! assert!(result.is_complete());
//! assert!(result.recomposes(&n));
//! let shown: Vec<String> = result.probable_prime_factors().iter().map(BigUint::to_string).collect();
//! assert_eq!(shown, ["274177", "67280421310721"]);
//! ```

#![deny(missing_docs)]
#![forbid(unsafe_code)]

/// Whether a sieve pair is coprime.
///
/// Magnitudes are taken with `unsigned_abs`, which, unlike `abs`, cannot
/// overflow at `i128::MIN`.
pub(crate) fn coprime(a: i128, b: i128) -> bool {
    rump::number_theory::gcd_u128(a.unsigned_abs(), b.unsigned_abs()) == 1
}

/// `⌊log₂ p⌉` as the byte a log sieve accumulates.
///
/// Shared by both sieves, whose thresholds assume one rounding convention.
/// Rounding to nearest keeps an accumulated sum centred on the true
/// logarithm.
pub(crate) fn log2_round(value: u64) -> u8 {
    (value as f64).log2().round() as u8
}

/// Divides `prime` out of the non-zero `value` as often as it goes: the
/// exponent. The word remainder is tested first, so a prime that does not
/// divide, which is nearly every one the confirmations ask, costs one word
/// division and no allocation; one that does is removed by rump's
/// `remove_factor`, the owner of valuations.
///
/// # Panics
///
/// `value` is zero, whose valuation is unbounded.
pub(crate) fn divide_out(value: &mut rump::BigUint, prime: u64) -> u32 {
    if value.rem_u64(prime) != 0 {
        return 0;
    }
    let (cofactor, exponent) =
        rump::number_theory::remove_factor(value, &rump::BigUint::from_u64(prime));
    *value = cofactor;
    u32::try_from(exponent).expect("an exponent is far within a word")
}

pub mod algorithms;
mod factor;
pub use gnfs::{
    number_field_sieve, number_field_sieve_collect, number_field_sieve_complete_plan,
    number_field_sieve_finalists, number_field_sieve_first_block, number_field_sieve_forecast,
    number_field_sieve_leading_max, number_field_sieve_plan, number_field_sieve_search,
    number_field_sieve_sieve_seconds, number_field_sieve_special_primes, number_field_sieve_with,
    Collector, HarvestForecast, SearchNext, SearchPool, SieveRanges,
};
mod cofactor;
mod dlog;
mod ecm;
mod gnfs;
mod parallelism;
pub mod progress;
mod qs;
mod rho;
pub mod rng;
pub mod run;

pub use parallelism::Parallelism;

pub use dlog::{discrete_log, DiscreteLogError, DiscreteLogOptions};
pub use ecm::Ecm;
pub use factor::{
    factor, factor_run_with, factor_run_with_rng, factor_with, factor_with_rng, FactorAttempt,
    FactorAttemptOutcome, FactorAttemptReason, FactorMethod, FactorOptions, FactorRun,
    Factorization, Refusal, RunOptions,
};
pub use qs::{quadratic_sieve, quadratic_sieve_with};
pub use rho::pollard_rho;
