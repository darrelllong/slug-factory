//! The general number field sieve.
//!
//! Pomerance, *A tale of two sieves* (Notices of the AMS 43 (1996),
//! 1473–1485): the quadratic sieve runs in `exp(√(ln n · ln ln n))`, the
//! number field sieve in `exp(c(ln n)^{1/3}(ln ln n)^{2/3})`, the power of
//! `ln n` in the exponent cut from 1/2 to 1/3.
//!
//! Choose an irreducible `f` of degree `d` and a linear `g` with a common
//! root `m` modulo `n`, let `α` be a complex root of `f`, and note that
//! `φ: ℤ[α] → ℤ/nℤ` sending `α ↦ m` is a ring homomorphism. For the monic
//! base-`m` pair (`g = x − m`) and a set `S` of coprime pairs with
//! `∏_S (a − bα)` a square `γ²` in `ℤ[α]` and `∏_S (a − bm)` a square `v²`
//! in `ℤ`:
//!
//! ```text
//! u² ≡ φ(γ)² = φ(γ²) = φ(∏(a − αb)) = ∏φ(a − αb) ≡ ∏(a − mb) = v² (mod n)
//! ```
//!
//! and `gcd(u − v, n)` splits `n`, as in Kraitchik's congruence of squares
//! (M. Kraitchik, *Théorie des nombres*, Gauthier-Villars, 1926). Finding
//! `S` is linear algebra over `GF(2)` on two factor bases plus quadratic
//! characters. A non-monic pair changes the bookkeeping, not the idea; see
//! [`polynomial_pair`].
//!
//! # The pieces
//!
//! | module | what it does |
//! |---|---|
//! | [`polynomial_pair`] | the pair `(f, g)` a run is built on: selected or imported |
//! | [`polynomial_selection`] | a monic base-`m` cubic below sixty digits; above, Kleinjung's search ranked by Murphy's `E`, base-`m` as the fallback |
//! | [`factor_bases`] | rational primes, algebraic prime ideals `(p, r)`, quadratic characters |
//! | [`relation_collection`] | special-`q` lattice sieve: the driver's relation supply |
//! | [`algebraic_square_root`] | the rational and algebraic square roots |
//! | [`rump::gf2`] | filtering and the `GF(2)` null space |
//!
//! # Method
//!
//! Relations come from a special-`q` lattice sieve ([`relation_collection`]):
//! a skew computed from the polynomial, a Gauss-reduced basis under it, and
//! each `q` above the base carried into the matrix as a column of its own;
//! [`confirmation`] is the exact division that decides each candidate. The
//! algebraic square root is taken by the direct `p`-adic lift at one inert
//! prime, at every degree (see [`algebraic_square_root`]; bench
//! "2026-10-15: the square root by the direct lift").

mod algebraic_square_root;
mod attempt;
mod collector;
pub(crate) mod config;
mod confirmation;
mod factor_bases;
mod finalists;
mod forecast;
mod harvest;
mod kleinjung;
mod lattice_geometry;
mod lattice_sieve;
mod norm_model;
mod parameters;
mod plan;
mod polynomial_pair;
mod polynomial_selection;
mod probe;
mod recount;
mod relation;
mod relation_collection;
mod relation_io;
mod relation_need;
mod skew;
mod smoothness;
mod special_q;
mod survivors;
use crate::algorithms::number_field_sieve::{
    NumberFieldSieveOptions, NumberFieldSieveRun, QRange, SieveOverrides, SievePlan,
};
use crate::progress;
use crate::run::memory::{Memory, Reservation};
use crate::Parallelism;
use attempt::{search, sieve_setup, Given};
pub use collector::{Collector, SieveRanges};
use forecast::forecast_harvest;
pub use forecast::HarvestForecast;
pub use plan::PlanRefused;
use plan::{choose, sieve_plan, Plan, SampleCap};
pub use polynomial_pair::{PairError, PolynomialPair};
pub use polynomial_selection::{Next as SearchNext, Pool as SearchPool};
use rump::BigUint;
use std::sync::Arc;

/// Automatic GNFS worker ceiling by input size.
///
/// More workers stop paying near 64 at 30 digits and 128 at 40; from 45
/// digits the ceiling is whatever the operating system reports. Boundaries
/// lie midway between the measured sizes; a heuristic of two measurements.
/// An explicit [`Parallelism::Fixed`] request is never narrowed by this
/// profile.
fn automatic_worker_limit(digits: usize) -> usize {
    match digits {
        0..=FEW_WORKERS_MOST_DIGITS => FEW_WORKERS,
        MORE_WORKERS_FEWEST_DIGITS..=MORE_WORKERS_MOST_DIGITS => MORE_WORKERS,
        _ => usize::MAX,
    }
}

/// The workers a run on `n` has of `parallelism`.
fn workers_for(n: &BigUint, parallelism: Parallelism) -> Parallelism {
    parallelism.resolve_available(automatic_worker_limit(n.digit_count(10)))
}

/// The sieve's workers admitted against the memory: as many of `workers`
/// as the allowance holds a scratch for ([`lattice_sieve::scratch_bytes`]),
/// their scratch reserved while the collector that holds it lives; refused
/// where the allowance holds none. Without an allowance every worker runs
/// and the stage is unadmitted; the observer hears which.
///
/// # Errors
///
/// The refusal, with its three figures.
fn sieve_workers(
    bases: &factor_bases::Bases,
    region: lattice_sieve::Region,
    workers: Parallelism,
    memory: Option<&Arc<Memory>>,
    observer: &dyn progress::Observer,
) -> Result<(Parallelism, Option<Reservation>), String> {
    let algorithm = progress::Algorithm::NumberFieldSieve;
    let a_worker = lattice_sieve::scratch_bytes(bases, region);
    let count = workers.count().max(1) as u64;
    let Some(memory) = memory else {
        observer.observe(
            algorithm,
            progress::Milestone::MemoryUnadmitted {
                stage: "sieve",
                stated: count.saturating_mul(a_worker),
            },
        );
        return Ok((workers, None));
    };
    let (allowance, charged) = memory.standing();
    let fit = (allowance.saturating_sub(charged) / a_worker.max(1)).min(count);
    let stated = fit * a_worker;
    let held = if fit == 0 {
        Err(crate::run::memory::Refused {
            needed: a_worker,
            charged,
            allowance,
        })
    } else {
        memory.reserve(stated)
    };
    match held {
        Ok(held) => {
            observer.observe(
                algorithm,
                progress::Milestone::MemoryAdmitted {
                    stage: "sieve",
                    stated,
                    allowance,
                    charged,
                },
            );
            let fit = std::num::NonZeroUsize::new(fit as usize).expect("at least one worker fits");
            Ok((Parallelism::Fixed(fit), Some(held)))
        }
        Err(refused) => {
            observer.observe(
                algorithm,
                progress::Milestone::MemoryRefused {
                    stage: "sieve",
                    refused: refused.to_string(),
                },
            );
            Err(format!("the sieve stage: {refused}"))
        }
    }
}

/// The worker ceiling through 34 digits, midway from 30 to 40: measured
/// at 30 digits.
const FEW_WORKERS_MOST_DIGITS: usize = 34;

const FEW_WORKERS: usize = 64;

/// The worker ceiling from 35 through 44 digits, measured at 40 digits;
/// from 45 digits, where more workers kept paying, none.
const MORE_WORKERS_FEWEST_DIGITS: usize = FEW_WORKERS_MOST_DIGITS + 1;

const MORE_WORKERS_MOST_DIGITS: usize = 44;

const MORE_WORKERS: usize = 128;

/// Finds one proper divisor of `n` by the number field sieve, or `None`.
///
/// As with [`crate::quadratic_sieve`], the divisor need not be prime.
///
/// Returns `None` for `n` below four, for an odd non-square up to a million,
/// for a probable prime, when no polynomial pair is found, when a special-`q`
/// lattice is refused, and when the attempts run out.
///
/// ```
/// use factoring::number_field_sieve;
/// use rump::BigUint;
///
/// // 2587415111 · 2990324509.
/// let n: BigUint = "7737210821380255499".parse().unwrap();
/// let d = number_field_sieve(&n).expect("n is composite");
/// assert!(d > BigUint::one() && d < n);
/// assert!(n.rem(&d).is_zero());
/// ```
#[must_use]
pub fn number_field_sieve(n: &BigUint) -> Option<BigUint> {
    number_field_sieve_with(n, &NumberFieldSieveOptions::default(), &progress::Silent).divisor
}

/// What every machine of a distributed collection must be told: the pair to
/// sieve and the parameters to sieve it at.
///
/// The selection, its race and the count of the first special `q` happen
/// here, once. A share that made these choices for itself could reach its
/// own answer, and shares that disagree do not describe one matrix.
///
/// The bounds and region come back as they were chosen, so a coordinator can
/// hand them to [`number_field_sieve_collect`] through [`SieveOverrides`],
/// and `q_lower` is where the first share begins.
///
/// The search is priced against this machine's own sieve, timed under its
/// own load, so two calls need not return the same plan. That is not a
/// defect: it is why the plan is taken once and told to the shares.
#[must_use]
pub fn number_field_sieve_plan(
    n: &BigUint,
    options: &NumberFieldSieveOptions,
    observer: &dyn progress::Observer,
) -> Option<SievePlan> {
    if *n < BigUint::from_u64(4) || !n.is_odd() || n.is_square() {
        return None;
    }
    if !polynomial_selection::is_worth_sieving(n) {
        return None;
    }
    let workers = workers_for(n, options.parallelism);
    let plan = rump::parallelism::with_budget(workers.count(), || {
        choose(
            n,
            workers,
            observer,
            SampleCap(options.sample_q),
            options.overrides,
            options.polynomial.as_ref(),
            &options.candidates,
        )
    })?;
    Some(sieve_plan(plan.pair, &plan.parameters))
}

/// The complete plan for `pair` under `overrides`: each value an override
/// names, and the schedule's for `n` for each it does not. A run resolves an
/// expert's partial settings by this once, before it publishes them, so that
/// every worker reads chosen values and none derives its own.
///
/// # Errors
///
/// [`PlanRefused`]: the pair is not for `n`, or its skew is not
/// representable.
pub fn number_field_sieve_complete_plan(
    n: &BigUint,
    pair: PolynomialPair,
    overrides: SieveOverrides,
) -> Result<SievePlan, PlanRefused> {
    let plan = Plan::given(n, pair, overrides)?;
    Ok(sieve_plan(plan.pair, &plan.parameters))
}

/// One machine's slice of a search split across machines: the finalists
/// its search finds under the overrides (the slice of leading coefficients
/// among them), neither raced nor planned for. The coordinator gathers the
/// slices' finalists and takes [`number_field_sieve_plan`] with them as
/// [`NumberFieldSieveOptions::candidates`]: one race, where a race a slice
/// would cost as much again a machine and leave the choice between the
/// slices' winners to the score the race exists to replace.
///
/// Empty when the search certifies nothing, so that the fallback families
/// are the coordinator's to take once, when no slice found a pair.
///
/// # Errors
///
/// The search settings describe no search the arithmetic can run
/// (`SearchParameters::check`).
pub fn number_field_sieve_finalists(
    n: &BigUint,
    options: &NumberFieldSieveOptions,
    observer: &dyn progress::Observer,
) -> Result<Vec<PolynomialPair>, String> {
    number_field_sieve_search(n, options, observer).map(|(finalists, _)| finalists)
}

/// [`number_field_sieve_finalists`] with what the slice made as a sample:
/// its raw candidates and the `E` of those root-sieved, from which the
/// coordinator's pricing reads whether more of the search would pay
/// ([`SearchPool::priced`], against [`number_field_sieve_sieve_seconds`]).
/// The pool's seconds are left at nought for the caller, who has the clock.
///
/// # Errors
///
/// As [`number_field_sieve_finalists`].
pub fn number_field_sieve_search(
    n: &BigUint,
    options: &NumberFieldSieveOptions,
    observer: &dyn progress::Observer,
) -> Result<(Vec<PolynomialPair>, SearchPool), String> {
    let nothing = || Ok((Vec::new(), SearchPool::default()));
    if *n < BigUint::from_u64(4) || !n.is_odd() || n.is_square() {
        return nothing();
    }
    if !polynomial_selection::is_worth_sieving(n) {
        return nothing();
    }
    // Asked before anything of the search is built.
    if observer.called_off() {
        return nothing();
    }
    let workers = workers_for(n, options.parallelism);
    let overrides = options.overrides;
    rump::parallelism::with_budget(workers.count(), || {
        let yardstick = plan::expected_parameters(n, overrides).yardstick();
        let Some(mut selection) =
            polynomial_selection::Selection::start(n, workers, &overrides, yardstick, &|| {
                observer.called_off()
            })?
        else {
            return nothing();
        };
        let finalists = selection
            .finalists(workers, &|| observer.called_off())
            .into_iter()
            .map(|(_, pair)| pair)
            .collect();
        Ok((finalists, selection.pool()))
    })
}

/// The sieve of `n` under the best of
/// [`NumberFieldSieveOptions::candidates`] by `E′`, projected by one probe
/// at the parameters a run of this size is expected to take, in seconds
/// of CPU, as the probe counts them.
/// It is what a search's pool is priced against
/// ([`SearchPool::priced`]): the stages after the sieve are not in it,
/// since a better pair does not shorten them. `None` where there is no
/// candidate for `n` or its sieve cannot be projected.
#[must_use]
pub fn number_field_sieve_sieve_seconds(
    n: &BigUint,
    options: &NumberFieldSieveOptions,
    observer: &dyn progress::Observer,
) -> Option<f64> {
    let workers = workers_for(n, options.parallelism);
    rump::parallelism::with_budget(workers.count(), || {
        let yardstick = plan::expected_parameters(n, options.overrides).yardstick();
        let best = options
            .candidates
            .iter()
            .filter(|pair| pair.holds_for(n))
            .map(|pair| {
                (
                    polynomial_selection::murphy_e_prime(
                        pair.algebraic(),
                        pair.rational(),
                        yardstick,
                    ),
                    pair,
                )
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))?
            .1;
        let skew = lattice_geometry::exact_skew(best).ok()?;
        let seconds = probe::projected_sieve(
            best,
            &skew,
            plan::priced_parameters(n, options.overrides, best),
            workers,
            observer,
        );
        (seconds.is_finite() && seconds > 0.0).then_some(seconds)
    })
}

/// One machine's share of a collection: the special `q` of `range`, sieved
/// under the pair and parameters the options name, as the lines
/// [`NumberFieldSieveOptions::relation_lines`] reads. [`Collector`] once.
#[must_use]
pub fn number_field_sieve_collect(
    n: &BigUint,
    options: &NumberFieldSieveOptions,
    range: QRange,
    observer: &dyn progress::Observer,
) -> Vec<String> {
    Collector::new(n, options).map_or_else(
        |_| Vec::new(),
        |mut collector| collector.collect(range, observer),
    )
}

/// [`number_field_sieve`], with the caller choosing how much of the machine to
/// spend, and watching the run through `observer`.
///
/// Special-`q` lattices are independent and vary widely in cost, so workers
/// pay well here. Collection merges in `q` order, but rounds are sized by the
/// worker count and a harvest with leftovers stops at a round's end, so the
/// worker count can change which relations are kept.
///
/// The observer is a capability and rides in the signature, like caller-owned
/// randomness elsewhere; see [`crate::progress`]. Pass
/// [`crate::progress::Silent`] when not watching.
#[must_use]
pub fn number_field_sieve_with(
    n: &BigUint,
    options: &NumberFieldSieveOptions,
    observer: &dyn progress::Observer,
) -> NumberFieldSieveRun {
    let workers = workers_for(n, options.parallelism);
    let harvest = match harvest::Harvest::new(&options.relation_lines, &options.relation_files) {
        Ok(harvest) => harvest,
        Err(error) => {
            observer.observe(
                progress::Algorithm::NumberFieldSieve,
                progress::Milestone::HarvestUnreadable {
                    reason: error.to_string(),
                },
            );
            return NumberFieldSieveRun { divisor: None };
        }
    };
    // The ceiling is rump's too: what it fans out outside any fan-out of
    // this crate would otherwise take the machine.
    let divisor = rump::parallelism::with_budget(workers.count(), || {
        search(
            n,
            workers,
            SampleCap(options.sample_q),
            options.overrides,
            options.polynomial.as_ref(),
            &options.candidates,
            Given {
                carried: &harvest,
                kept: &options.dependencies,
                gather_only: options.gather_only,
                forecast_seed: options.forecast_seed.unwrap_or(crate::factor::DEFAULT_SEED),
                roots_only: options.roots_only,
                observer,
                memory: options.memory.as_ref(),
            },
        )
    });
    NumberFieldSieveRun { divisor }
}

/// The largest leading coefficient the schedule searches for `n`: a run
/// over hosts divides this one range among them.
#[must_use]
pub fn number_field_sieve_leading_max(n: &BigUint) -> u64 {
    kleinjung::SearchParameters::for_digits(n.digit_count(10)).leading_max
}

/// The special primes of the first block of the schedule's search for
/// `n`, over every leading coefficient: the fewest expected to make the
/// least pool a tail is read from. The slices of a run over hosts are
/// parts of that one search, and each takes this block.
#[must_use]
pub fn number_field_sieve_first_block(n: &BigUint) -> usize {
    kleinjung::SearchParameters::for_digits(n.digit_count(10)).first_block()
}

/// The special primes the schedule's search for `n` can take in all:
/// those whose squares its arithmetic, which is in words, holds. A
/// pricing asks for no block past them.
#[must_use]
pub fn number_field_sieve_special_primes(n: &BigUint) -> usize {
    kleinjung::SearchParameters::for_digits(n.digit_count(10)).special_primes_in_all()
}

/// The ask's estimate over the relation files `options` name, under the
/// pair and parameters it names, as the gather would make. A streaming
/// pass counts occurrences of the sampled pairs; `None` where the pair does not hold for `n` or the
/// harvest cannot be read.
#[must_use]
pub fn number_field_sieve_forecast(
    n: &BigUint,
    options: &NumberFieldSieveOptions,
    observer: &dyn progress::Observer,
) -> Option<HarvestForecast> {
    let workers = workers_for(n, options.parallelism);
    let harvest = harvest::Harvest::new(&options.relation_lines, &options.relation_files).ok()?;
    // A forecast is of a plan the run has: the pair given and the parameters
    // named. Nothing is searched, raced or sieved for it; with no pair there
    // is no plan to forecast for.
    let refused = |reason: String| {
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::RunFailed { reason },
        );
    };
    let Some(pair) = options.polynomial.as_ref() else {
        refused("a forecast wants the run's pair, and none was given".to_owned());
        return None;
    };
    let plan = match Plan::given(n, pair.clone(), options.overrides) {
        Ok(plan) => plan,
        Err(why) => {
            refused(why.to_string());
            return None;
        }
    };
    let (bases, _) = sieve_setup(&plan.pair, &plan.skew, plan.parameters, workers);
    rump::parallelism::with_budget(workers.count(), || {
        forecast_harvest(
            &harvest,
            &bases,
            &plan.pair,
            plan.parameters,
            workers,
            observer,
            options.forecast_seed.unwrap_or(crate::factor::DEFAULT_SEED),
        )
        .ok()
    })
}

#[cfg(test)]
mod tests;
