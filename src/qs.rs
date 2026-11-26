//! The quadratic sieve.
//!
//! Kraitchik's idea, as Pomerance tells it in *A Tale of Two Sieves* (Notices
//! of the AMS 43 (1996) 1473–1485): rather than hunt for `u² − v² = n`
//! outright, settle for `u² ≡ v² (mod n)`. Such a congruence is *interesting*
//! when `u ≢ ±v`, and then `gcd(u − v, n)` is a proper factor, because `n`
//! divides `(u − v)(u + v)` while dividing neither factor. For an odd
//! modulus with at least two distinct prime factors and uniformly sampled
//! unit square roots, at least half give a split. Sieve dependencies need
//! not follow that distribution, so this does not bound retry counts.
//!
//! The congruences come from `Q(x) = (x + s)² − kn` with `s = ⌈√(kn)⌉`, since
//! `(x + s)² ≡ Q(x) (mod n)`. A subset of `x` whose `Q` values multiply to a
//! square `y²` gives `(∏(xᵢ + s))² ≡ y²`. Finding the subset is Brillhart and
//! Morrison's contribution (*A method of factoring and the factorization of
//! F₇*, Math. Comp. 29 (1975), 183–205): factor each `Q(x)` over a fixed base
//! of small primes, reduce the exponent vectors modulo two, and take a linear
//! dependency over `GF(2)`, which must exist once there are more relations
//! than columns.
//!
//! Pomerance's contribution (*Analysis and comparison of some integer
//! factoring algorithms*, Math. Centre Tracts 154 (1982), 89–139; *The
//! quadratic sieve factoring algorithm*, EUROCRYPT '84, LNCS 209, 169–182),
//! and the reason for the name, is how the smooth values are found: sieving
//! costs `log log B` per candidate against trial division's `π(B)`. See
//! [`relation_sieve`].
//!
//! Also here: the Knuth–Schroeppel multiplier `k`
//! ([`factor_base::choose_multiplier`]), sieving prime powers, a sign column
//! for the "prime" `−1`, a per-block threshold, and the single large-prime
//! variation ([`large_prime`]).
//!
//! # Scope
//!
//! This is the self-initialising multiple-polynomial quadratic sieve: Davis's
//! switching of polynomials (Davis & Holdridge, CRYPTO '83), in Contini's
//! form, where each leading coefficient is a product of base primes and its
//! `2^(s−1)` polynomials follow by Gray code. See [`polynomial_family`].

pub(crate) mod confirmation;
mod factor_base;
mod large_prime;
mod polynomial_family;
pub(crate) mod relation;
pub(crate) mod relation_sieve;

use rump::BigUint;

use rump::modular::MontgomeryContext;

use crate::algorithms::quadratic_sieve::{QuadraticSieveOptions, QuadraticSieveRun};
use crate::progress;
use rump::gf2::{
    block_lanczos_dependencies_sparse, dense_null_space_sparse, filter_merge, SparseMatrix,
};

use crate::Parallelism;
use rump::number_theory::gcd;

use factor_base::FactorBaseBuild;
use polynomial_family::{Families, Shape, Unit};

/// Relations gathered beyond the columns.
///
/// One more relation than columns guarantees a dependency, and a
/// dependency splits `n` with about even odds on the model that the
/// congruent square roots are as random signs; the dependencies the solver
/// returns are what the matrix has, not independent draws, so the margin
/// buys several tries, not a bound on their failing together. Not
/// measured; set by hand.
const EXTRA_RELATIONS: usize = 24;

/// The large-prime cap as a multiple of the base bound: a partial relation
/// may leave over one prime up to `LARGE_PRIME_MULTIPLE · bound`.
///
/// Measured: caps of 16, 64 and 256 times the bound ran alike at 55 to 70
/// digits.
const LARGE_PRIME_MULTIPLE: u64 = 64;

/// How many times to widen the parameters before giving up. Not measured;
/// set by hand.
const ATTEMPTS: usize = 4;

/// The largest input, in decimal digits, given [`SMALL_INPUT_WORKERS`].
///
/// The midpoint of the measured 40- and 49-digit buckets, rounded down.
const SMALL_INPUT_THROUGH_DIGITS: usize = 44;

/// Automatic worker ceiling through [`SMALL_INPUT_THROUGH_DIGITS`].
///
/// Run time was lowest at 32 workers at 40 digits in the measured sample.
const SMALL_INPUT_WORKERS: usize = 32;

/// Automatic worker ceiling above [`SMALL_INPUT_THROUGH_DIGITS`].
///
/// Run time was lowest at 64 workers at 49 digits in the measured sample.
const LARGE_INPUT_WORKERS: usize = 64;

/// Automatic QS worker ceiling by input size.
///
/// Measured run time is lowest at 32 workers near 40 digits and at 64 near 49;
/// the boundary lies between. Explicit [`Parallelism::Fixed`] requests bypass
/// it.
fn automatic_worker_limit(digits: usize) -> usize {
    match digits {
        0..=SMALL_INPUT_THROUGH_DIGITS => SMALL_INPUT_WORKERS,
        _ => LARGE_INPUT_WORKERS,
    }
}

/// Base bound and half-width below [`MEASURED_FROM_DIGITS`], each row
/// serving the digit counts up to and including its first field.
///
/// Set by hand, and not measured under the self-initialising sieve.
const SMALL_ROWS: [(usize, u64, i64); 5] = [
    (19, 1_500, 60_000),
    (24, 2_500, 90_000),
    (29, 4_000, 120_000),
    (34, 7_000, 160_000),
    (39, 12_000, 200_000),
];

/// The smallest input, in decimal digits, that follows [`measured_row`].
///
/// The first size past the last row of [`SMALL_ROWS`]; the fit's smallest
/// measured size is 44 digits, so 40 to 43 extrapolate it.
const MEASURED_FROM_DIGITS: usize = 40;

/// The largest input, in decimal digits, that follows [`measured_row`];
/// larger inputs scale from it ([`scaled_row`]).
///
/// The race behind the fit reached 70 digits; 71 and 72 extrapolate it.
const MEASURED_THROUGH_DIGITS: usize = 72;

/// The smallest input, in decimal digits, sieved at [`WIDE_TOLERANCE`].
///
/// Measured: tolerance 30 beat 22 in every pair from 58 to 70 digits and lost
/// every pair at 55; 56 and 57 are unmeasured.
const WIDE_TOLERANCE_FROM_DIGITS: usize = 58;

/// The tolerance from [`WIDE_TOLERANCE_FROM_DIGITS`]: a wider bar reports
/// more partials, and there they repay their confirmation.
///
/// Measured against 22 and 28 at 55 to 70 digits.
const WIDE_TOLERANCE: u8 = 30;

/// The tolerance below [`WIDE_TOLERANCE_FROM_DIGITS`], the full-relation bar.
///
/// Measured faster than 28 and 30 at 55 digits; below 55 a wider bar was
/// not tried.
const NARROW_TOLERANCE: u8 = 22;

/// How much each widening multiplies the base bound. Not measured; set by hand.
const WIDENED_BOUND_FACTOR: u64 = 2;

/// Each widening multiplies the half-width by
/// `WIDENED_HALF_WIDTH_NUMERATOR / WIDENED_HALF_WIDTH_DENOMINATOR`, a gentle
/// growth since more relations come from more polynomials. Not measured; set
/// by hand.
const WIDENED_HALF_WIDTH_NUMERATOR: i64 = 3;

/// See [`WIDENED_HALF_WIDTH_NUMERATOR`].
const WIDENED_HALF_WIDTH_DENOMINATOR: i64 = 2;

/// How many bits each widening adds to the tolerance. Not measured; set by
/// hand.
const WIDENED_TOLERANCE_STEP: u8 = 2;

/// Tuning for one run of the sieve.
#[derive(Clone, Copy, Debug)]
struct Parameters {
    /// Factor base primes are taken below this.
    bound: u64,
    /// The interval is `x ∈ [−half_width, half_width]`.
    half_width: i64,
    /// How far below `log₂|g(x)|` a position may fall and still be worth
    /// confirming.
    tolerance: u8,
}

impl Parameters {
    /// Opening parameters for a number of this decimal length.
    ///
    /// Theory puts the smoothness bound near `exp(½√(ln n · ln ln n))` and
    /// says little about the interval; both are empirical. From 40 to 72
    /// digits they follow [`measured_row`]; below, a table; above, the
    /// L-exponent from the measured row at 72 ([`scaled_row`]).
    /// [`Self::widened`] covers a row that is wrong.
    fn for_digits(digits: usize) -> Self {
        let (bound, half_width) = match digits {
            0..MEASURED_FROM_DIGITS => small_row(digits),
            MEASURED_FROM_DIGITS..=MEASURED_THROUGH_DIGITS => measured_row(digits),
            _ => scaled_row(digits),
        };
        Self {
            bound,
            half_width,
            tolerance: if digits >= WIDE_TOLERANCE_FROM_DIGITS {
                WIDE_TOLERANCE
            } else {
                NARROW_TOLERANCE
            },
        }
    }

    /// The next attempt: a larger base and a wider interval.
    ///
    /// The interval grows gently: more relations come from more polynomials,
    /// and widening only gives each polynomial longer to pay for its setup.
    /// Saturating, so that a schedule run off its end is refused by
    /// [`Self::admitted`] rather than wrapped.
    fn widened(self) -> Self {
        Self {
            bound: self.bound.saturating_mul(WIDENED_BOUND_FACTOR),
            half_width: self.half_width.saturating_mul(WIDENED_HALF_WIDTH_NUMERATOR)
                / WIDENED_HALF_WIDTH_DENOMINATOR,
            tolerance: self.tolerance.saturating_add(WIDENED_TOLERANCE_STEP),
        }
    }

    /// Whether the parameters describe a sieve the representation holds:
    /// the base is indexed in thirty-two bits, so the bound is at most
    /// `2³²`, below which the primes are fewer than that; and the interval
    /// `[−half_width, half_width]` must have a half-width at all and lie
    /// within the width the polynomials' zeros are located in
    /// ([`polynomial_family::LOCATED_HALF_WIDTH`]), which keeps its width
    /// `2·half_width + 1` in `i64` besides. A schedule past these, from a
    /// size the fit was never measured at or from widening, is refused
    /// before a base or an interval is built.
    fn admitted(self) -> bool {
        self.bound <= u64::from(u32::MAX)
            && (1..=polynomial_family::LOCATED_HALF_WIDTH).contains(&self.half_width)
    }
}

/// Finds one proper divisor of `n` by the quadratic sieve, or `None`.
///
/// The divisor need not be prime; [`fn@crate::factor`] recurses for primes.
///
/// Returns `None` for `n < 4`, for prime `n` (the sieve cannot detect
/// primality and spends a full run finding every congruence dull, so test
/// primality first), and when the parameters run out before a dependency
/// turns interesting. Even `n` gives two and a square gives its root.
///
/// # Cost
///
/// Heuristically `exp(√(ln n · ln ln n))`, from the smoothness count of
/// Canfield, Erdős & Pomerance (J. Number Theory 17 (1983), 1–28), against
/// Pollard rho's `n^¼` in the least prime factor. The sieve depends only on
/// the size of `n`, not on how its factors are arranged, which makes it the
/// tool for a balanced semiprime.
///
/// ```
/// use factoring::quadratic_sieve;
/// use rump::BigUint;
///
/// // A balanced 19-digit semiprime: 2587415111 · 2990324509.
/// let n: BigUint = "7737210821380255499".parse().unwrap();
/// let d = quadratic_sieve(&n).expect("n is composite");
/// assert!(d > BigUint::one() && d < n);
/// assert!(n.rem(&d).is_zero());
/// ```
#[must_use]
pub fn quadratic_sieve(n: &BigUint) -> Option<BigUint> {
    quadratic_sieve_with(n, &QuadraticSieveOptions::default(), &progress::Silent).divisor
}

/// [`quadratic_sieve`], with the caller choosing the policy.
///
/// Returns the divisor and the statistics. `options.collect_timings` decides
/// whether the two timing fields of
/// [`crate::algorithms::quadratic_sieve::QuadraticSieveStats`] are filled; the
/// counters are gathered either way.
///
/// # Parallelism
///
/// The resolved ceiling covers the whole attempt, including rump's filter
/// and the dense or Block Lanczos solve. [`Parallelism::Available`] applies
/// the input-size cap to that ceiling; [`Parallelism::Fixed`] bypasses the
/// size cap. Each sieve worker has an arithmetic budget of one.
/// `quadratic_sieve_with` restores its calling thread's budget on return.
///
/// The worker count also seeds the polynomial batch width, so it changes how
/// much work the run does before it stops: a wider last batch overshoots
/// more. Above one worker the counters are not reproducible either, because
/// how many polynomials a run reaches depends on scheduling; compare medians.
///
/// The relations do not change: they are the shortest prefix in
/// (polynomial, x) order that makes the rows wanted, at any count.
#[must_use]
pub fn quadratic_sieve_with(
    n: &BigUint,
    options: &QuadraticSieveOptions,
    observer: &dyn progress::Observer,
) -> QuadraticSieveRun {
    let clock = if options.collect_timings {
        relation::Clock::On
    } else {
        relation::Clock::Off
    };
    let workers = options
        .parallelism
        .resolve_available(automatic_worker_limit(n.digit_count(10)));
    // Rump's filter and arithmetic use the calling thread's budget. Give
    // them the same ceiling as the sieve, and restore the caller's on exit.
    let (divisor, statistics) =
        rump::parallelism::with_budget(workers.count(), || search(n, clock, workers, observer));
    QuadraticSieveRun {
        divisor,
        statistics,
    }
}

/// The run itself, with the clock either read or not.
fn search(
    n: &BigUint,
    clock: relation::Clock,
    workers: Parallelism,
    observer: &dyn progress::Observer,
) -> (Option<BigUint>, relation::QuadraticSieveStats) {
    let mut census = relation::QuadraticSieveStats::default();
    if *n < BigUint::from_u64(4) {
        return (None, census);
    }
    if !n.is_odd() {
        return (Some(BigUint::from_u64(2)), census);
    }
    // A square splits by its root.
    if n.is_square() {
        return (Some(n.sqrt_floor()), census);
    }

    let mut parameters = Parameters::for_digits(n.digit_count(10));
    if !parameters.admitted() {
        return (None, census);
    }
    let multiplier = factor_base::choose_multiplier(n, parameters.bound);
    let kn = n.mul(&BigUint::from_u64(multiplier));
    let shift = ceil_sqrt(&kn);

    for round in 0..ATTEMPTS {
        observer.observe(
            progress::Algorithm::QuadraticSieve,
            progress::Milestone::AttemptStarted {
                attempt: round + 1,
                of: ATTEMPTS,
            },
        );
        let (found, spent) = attempt(
            n, &kn, &shift, multiplier, parameters, clock, workers, observer,
        );
        census.absorb(spent);
        if found.is_some() {
            return (found, census);
        }
        parameters = parameters.widened();
        if !parameters.admitted() {
            break;
        }
    }
    (None, census)
}

/// The row of [`SMALL_ROWS`] serving `digits`, which is below
/// [`MEASURED_FROM_DIGITS`].
fn small_row(digits: usize) -> (u64, i64) {
    let &(_, bound, half_width) = SMALL_ROWS
        .iter()
        .find(|&&(through, _, _)| digits <= through)
        .expect("the last row covers every size below the fitted range");
    (bound, half_width)
}

/// The digit count `d₀` at which [`measured_row`]'s exponentials equal their
/// coefficients: the smallest size in the race it was fitted to.
const FIT_ANCHOR_DIGITS: f64 = 44.0;

/// The fitted base bound at [`FIT_ANCHOR_DIGITS`].
const FIT_BOUND_AT_ANCHOR: f64 = 20_000.0;

/// The fitted growth rate of the base bound, per decimal digit, in nats.
const FIT_BOUND_GROWTH: f64 = 0.107;

/// The fitted half-width at [`FIT_ANCHOR_DIGITS`].
const FIT_HALF_WIDTH_AT_ANCHOR: f64 = 130_000.0;

/// The fitted growth rate of the half-width, per decimal digit, in nats.
const FIT_HALF_WIDTH_GROWTH: f64 = 0.045;

/// The base bound and half-width from [`MEASURED_FROM_DIGITS`] to
/// [`MEASURED_THROUGH_DIGITS`]: `20 000·e^(0.107·(d − 44))` and
/// `130 000·e^(0.045·(d − 44))`.
///
/// Fitted to the fastest cells of a race over bound and interval scales at 44,
/// 49, 52, 55, 58, 60, 62, 64, 66, 68 and 70 digits; the fit
/// is within a few per cent of the best cell at each.
fn measured_row(digits: usize) -> (u64, i64) {
    let d = digits as f64 - FIT_ANCHOR_DIGITS;
    (
        (FIT_BOUND_AT_ANCHOR * (FIT_BOUND_GROWTH * d).exp()) as u64,
        (FIT_HALF_WIDTH_AT_ANCHOR * (FIT_HALF_WIDTH_GROWTH * d).exp()) as i64,
    )
}

/// The schedule past 72 digits.
///
/// Pomerance's balancing argument (1982, cited in the module header) puts the
/// optimal base bound at `L_n[1/2, 1/2]`. Both parts scale from
/// [`measured_row`] at [`MEASURED_THROUGH_DIGITS`] by `exp(h(d) − h(72))`,
/// where `h(d) = ½·√(ln 10^d · ln ln 10^d)` is the L-exponent at `d` digits,
/// so the schedule is continuous there and keeps growing. It is not measured.
fn scaled_row(digits: usize) -> (u64, i64) {
    const ANCHOR_DIGITS: f64 = MEASURED_THROUGH_DIGITS as f64;
    let (anchor_bound, anchor_half_width) = measured_row(MEASURED_THROUGH_DIGITS);
    let exponent = |d: f64| {
        let ln_n = d * std::f64::consts::LN_10;
        0.5 * (ln_n * ln_n.ln()).sqrt()
    };
    let ratio = (exponent(digits as f64) - exponent(ANCHOR_DIGITS)).exp();
    (
        (anchor_bound as f64 * ratio) as u64,
        (anchor_half_width as f64 * ratio) as i64,
    )
}

/// Polynomials per matrix column in [`polynomial_limit`]: tolerates a yield
/// of a quarter-relation per polynomial. Not measured; set by hand.
const POLYNOMIALS_PER_COLUMN: usize = 4;

/// The floor of [`polynomial_limit`], so small runs are not cut off
/// mid-batch. Not measured; set by hand.
const POLYNOMIAL_LIMIT_FLOOR: usize = 8_192;

/// A backstop on how many polynomials one attempt may burn through.
///
/// Not a tuning parameter: it lets parameters far too weak for the number fail
/// and widen instead of grinding on. Scaled with the matrix, since a fixed
/// limit would wall off large inputs: four polynomials per column tolerates a
/// yield of a quarter-relation per polynomial, and the floor keeps small runs
/// from being cut off mid-batch.
fn polynomial_limit(columns: usize) -> usize {
    columns
        .saturating_mul(POLYNOMIALS_PER_COLUMN)
        .max(POLYNOMIAL_LIMIT_FLOOR)
}

/// The self-initialising family's shape for these parameters, or `None` when
/// only the classical polynomial is used.
///
/// `g(x) = a·(x + b/a)² − kn/a` has minimum `−kn/a` and, on the interval
/// `|x + b/a| ≤ M` centred at its vertex, maximum `a·M² − kn/a`. They balance
/// at `a = √(2·kn)/M` (Silverman, *The multiple polynomial quadratic sieve*,
/// Math. Comp. 48 (1987), 329–339), a leading-order rule for the sieve's
/// `[−M, M]`, which is shifted by `b/a < 1` from that interval. A base too
/// small to build that `a` from two or more primes leaves the classical
/// polynomial over the full interval.
fn shape_for(kn: &BigUint, half_width: i64, base: &factor_base::FactorBase) -> Option<Shape> {
    let ln_target =
        (std::f64::consts::LN_2 + kn.ln_approx()) / 2.0 - (half_width.max(1) as f64).ln();
    Shape::for_target(ln_target, base)
}

/// One pass at the given parameters.
// Every argument is read, and none belong together except as inputs here.
#[allow(clippy::too_many_arguments)]
fn attempt(
    n: &BigUint,
    kn: &BigUint,
    shift: &BigUint,
    multiplier: u64,
    parameters: Parameters,
    clock: relation::Clock,
    workers: Parallelism,
    observer: &dyn progress::Observer,
) -> (Option<BigUint>, relation::QuadraticSieveStats) {
    let base = match factor_base::build(n, multiplier, parameters.bound) {
        // A factor base prime divided n: the cheapest factorization there is.
        FactorBaseBuild::Factor(factor) => {
            return (Some(factor), relation::QuadraticSieveStats::default())
        }
        // n is a base prime: no divisor, and nothing to sieve for.
        FactorBaseBuild::Prime => return (None, relation::QuadraticSieveStats::default()),
        FactorBaseBuild::Base(base) => base,
    };

    // The classical polynomial first, since it is free, then the families,
    // drawn as the sieve asks for them, up to the budget in polynomials.
    let families =
        shape_for(kn, parameters.half_width, &base).map(|shape| Families::new(kn, &base, shape));
    // Column zero is the sign; the rest are the base primes.
    let columns = base.primes.len() + 1;
    let limit = polynomial_limit(columns);
    let supply = std::iter::once(Unit::Single(polynomial_family::first(kn, shift)))
        .chain(families.into_iter().flatten().flat_map(Unit::members))
        .take(limit);
    let half_width = parameters.half_width;
    let harvest = relation_sieve::collect(
        supply,
        &base,
        relation_sieve::SievePlan {
            half_width,
            confirmation: confirmation::ConfirmationOrder::default(),
            tolerance: parameters.tolerance,
            floor: relation_sieve::SIEVE_FLOOR,
            large_prime_cap: parameters.bound.saturating_mul(LARGE_PRIME_MULTIPLE),
            clock,
        },
        columns + EXTRA_RELATIONS,
        workers,
        observer,
    );
    let relation::RelationBatch {
        relations,
        polynomials,
        census,
    } = harvest;
    // A large prime dividing n is a factor outright.
    if let Some(factor) = large_prime_factor(n, &relations) {
        return (Some(factor), census);
    }
    let combined = large_prime::rows(&relations);
    let matrix = SparseMatrix::new(
        columns,
        combined
            .iter()
            .map(|row| row.odd_columns(&relations))
            .collect(),
    );
    // Singleton pruning, clique removal down to the kept excess, and
    // fill-ordered merges (Cavallar, *Strategies in filtering in the number
    // field sieve*, ANTS-IV, 2000). Each filtered row records the rows it sums.
    let merge_bound = if columns >= MERGE_FROM_COLUMNS {
        MERGE_BOUND
    } else {
        PRUNE_ONLY
    };
    let reduced = filter_merge(matrix, merge_bound, EXTRA_RELATIONS);
    observer.observe(
        progress::Algorithm::QuadraticSieve,
        progress::Milestone::MatrixBuilt {
            rows: reduced.rows().len(),
            columns: reduced.live_columns(),
            nonzeros: reduced.nonzeros(),
        },
    );
    if reduced.rows().len() <= reduced.live_columns() {
        return (None, census); // no dependency is guaranteed; widen and retry
    }

    // Each dependency is a try, about half of them interesting on the
    // random-signs model, and not independent of the others: they are the
    // matrix's. `extract` verifies every one, so a Block Lanczos (Montgomery, EUROCRYPT
    // '95, LNCS 921, 106–120) self-orthogonality miss costs a dull
    // dependency, never a wrong factor.
    let resolve = |dependencies: Vec<Vec<usize>>| {
        observer.observe(
            progress::Algorithm::QuadraticSieve,
            progress::Milestone::DependenciesFound {
                count: dependencies.len(),
            },
        );
        if dependencies.is_empty() {
            return None;
        }
        // All these roots are taken modulo the same odd n. Build its
        // Montgomery constants once, not once per prime power in every
        // dependency. The context lives only through this resolution pass.
        let context = MontgomeryContext::new(n).expect("QS search admitted an odd n");
        dependencies
            .into_iter()
            .map(|dependency| {
                expand_dependency(&combined, relations.len(), &reduced.expand(&dependency))
            })
            .find_map(|dependency| extract(&context, &polynomials, &base, &relations, &dependency))
    };

    // Keep solver selection on the original width. The dense solve packs
    // only live columns, but its identity block still depends on the row
    // count; compaction alone does not justify admitting larger matrices.
    // Past DENSE_LIMIT use Block Lanczos with seeded restarts, so a run
    // reproduces, and answer a decline by widening.
    if reduced.columns() > DENSE_LIMIT {
        for restart in 0..LANCZOS_RESTARTS {
            let seed = LANCZOS_SEED.wrapping_add(restart);
            let Some(sets) = block_lanczos_dependencies_sparse(
                reduced.matrix(),
                &mut crate::rng::seeded_rng(seed),
                workers.count(),
            ) else {
                continue;
            };
            if let Some(factor) = resolve(sets) {
                return (Some(factor), census);
            }
            // Dependencies were found and none was interesting. Widening gives
            // new relations, which beats another basis of the same null space.
            break;
        }
        return (None, census);
    }
    let found = resolve(dense_null_space_sparse(reduced.matrix()));
    (found, census)
}

/// Original relations for distinct rows produced by `large_prime::rows`.
/// Filtering has already cancelled repeated row indices. Each selected row
/// has its own full relation or star leaf, so D rows touch at least D distinct
/// relations. Use a bitmap only when it needs at most D words; otherwise keep
/// sparse expansion. The dense path visits at most 2D members and D words,
/// emitting ascending indices without a hash table or a sort.
fn expand_dependency(
    rows: &[large_prime::Row],
    relation_count: usize,
    dependency: &[usize],
) -> Vec<usize> {
    const BITS: usize = u64::BITS as usize;
    let words = relation_count.div_ceil(BITS);
    if words > dependency.len() {
        return large_prime::expand(rows, dependency);
    }
    let mut odd = vec![0u64; words];
    for &index in dependency {
        let row = rows[index];
        for member in std::iter::once(row.first).chain(row.second) {
            odd[member / BITS] ^= 1u64 << (member % BITS);
        }
    }
    let mut members = Vec::new();
    for (word, &value) in odd.iter().enumerate() {
        let mut bits = value;
        while bits != 0 {
            members.push(BITS * word + bits.trailing_zeros() as usize);
            bits &= bits - 1;
        }
    }
    members
}

/// The first partial large-prime label that is a proper divisor of `n`.
///
/// Labels fit one word, so divisibility uses word remainders. Only a returned
/// factor needs multiprecision ownership.
/// If `n` does not fit a word, every label is strictly smaller than `n`.
/// Confirmation owns label primality; this pass checks proper divisibility.
fn large_prime_factor(n: &BigUint, relations: &[relation::Relation]) -> Option<BigUint> {
    let word = n.to_u64();
    relations
        .iter()
        .filter(|relation| !relation.is_full())
        .map(|relation| relation.large_prime)
        .find(|&prime| word.is_none_or(|n| prime < n) && n.rem_u64(prime) == 0)
        .map(BigUint::from_u64)
}

/// The heaviest column the filter plans to merge away, as in the number field
/// sieve; fill decides whether a planned merge happens.
///
/// Measured in the number field sieve: against 8, 32 and 64 at 105 digits and
/// 32 at 100; not raced in the quadratic sieve.
const MERGE_BOUND: usize = 16;

/// The merge bound that asks [`filter_merge`] for no merges: a weight cap of
/// one is pruning alone.
const PRUNE_ONLY: usize = 1;

/// Columns below which the filter only prunes. Planning merges cost more than
/// they saved at 44 and 49 digits (about 1 100 and 1 900 columns) and paid at
/// 60 to 68 (4 800 and up); the power of two between them was set by hand.
const MERGE_FROM_COLUMNS: usize = 4_096;

/// The widest matrix the dense solver is allowed, in the original column
/// count `C`. This does not bound its row count `r` or its memory. With `c`
/// live columns, the augmented workspace uses
/// `r·(ceil(c/64) + ceil(r/64))` u64s, beside the sparse input and returned
/// dependencies. Packing also holds a u64 mask and usize prefix per original
/// column word; it releases that map before elimination.
///
/// Wider matrices go to Block Lanczos. Set by hand; the crossover against
/// Block Lanczos is not measured.
const DENSE_LIMIT: usize = 16_384;

/// Starting blocks to try before giving up on the sparse solver; the number
/// field sieve uses the same value. Not measured; set by hand.
const LANCZOS_RESTARTS: u64 = 4;

/// Seed for the Block Lanczos starting block. Fixed, so a run that finds a
/// factor finds it the same way next time. The value is `⌊2⁶⁴/φ⌋`; any
/// fixed seed would serve.
const LANCZOS_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// Turns one dependency into a factor, if the congruence it gives is
/// interesting.
///
/// `x = ∏(aᵢxᵢ + bᵢ)` and `y = √|∏ aᵢ·g(xᵢ)|`: each relation factors
/// `a·g(x)`, and over a dependency every base exponent and large prime has an
/// even total, so the square root is halved exponents. Then `x² ≡ y² (mod n)`,
/// and `gcd(x ∓ y, n)` splits `n` unless `x ≡ ±y`. Returns `None` for an empty
/// dependency, an odd total or sign count, or a dull congruence.
/// The resolver supplies one context for its fixed odd `n`; extraction
/// borrows it so every exponentiation uses the same precomputed constants.
fn extract(
    context: &MontgomeryContext,
    polynomials: &[polynomial_family::Polynomial],
    base: &factor_base::FactorBase,
    relations: &[relation::Relation],
    dependency: &[usize],
) -> Option<BigUint> {
    if dependency.is_empty() {
        return None;
    }
    let n = context.modulus();
    let mut left = BigUint::one();
    // Exponents summed in a wider word than they are kept in: a total past
    // a word is refused by nothing here and is not wrapped.
    let mut totals = vec![0u64; base.primes.len()];
    let mut large = std::collections::BTreeMap::<u64, u32>::new();
    let mut negative = false;

    for &index in dependency {
        let relation = &relations[index];
        negative ^= relation.negative;
        let polynomial = &polynomials[relation.polynomial];
        // The congruence squares a·x + b, so its sign does not matter.
        let point = polynomial.point(relation.x).magnitude().rem(n);
        left = BigUint::mod_mul(&left, &point, n);
        for &(prime, exponent) in &relation.factors {
            totals[prime as usize] += u64::from(exponent);
        }
        if !relation.is_full() {
            *large.entry(relation.large_prime).or_insert(0) += 1;
        }
    }

    // The product of the g values must be a positive square: an odd count of
    // negatives means this is not a dependency of the original rows.
    if negative {
        return None;
    }
    let powers = totals
        .iter()
        .enumerate()
        .map(|(index, &total)| (base.primes[index].modulus, total))
        .chain(
            large
                .iter()
                .map(|(&factor, &total)| (factor, u64::from(total))),
        );
    let right = square_root_product(context, powers)?;

    // Either x − y or x + y can be the one that splits.
    let difference = if left >= right {
        left.sub(&right)
    } else {
        right.sub(&left)
    };
    let sum = left.add(&right).rem(n);

    [gcd(&difference, n), gcd(&sum, n)]
        .into_iter()
        .find(|candidate| *candidate > BigUint::one() && *candidate < *n)
}

/// Product of `factor^(total/2)` modulo the context's odd modulus n > 1.
/// QS admits an odd composite before constructing this context.
/// Factors are unsigned words; this arithmetic does not require primality.
/// Refuse odd totals instead of flooring a square root that does not exist.
///
/// `right * word` represents the processed product modulo n. Pack powers
/// that fit a word before reducing; flush only when their product overflows.
/// A power too large for a word still uses logarithmic exponentiation. It
/// can multiply `right` without flushing `word`, since the factors commute.
/// For K nonzero powers this uses at most K modular products, O(1) word
/// storage, and bounded checked word arithmetic per power.
fn square_root_product(
    context: &MontgomeryContext,
    powers: impl IntoIterator<Item = (u64, u64)>,
) -> Option<BigUint> {
    let n = context.modulus();
    let mut right = BigUint::one();
    let mut word = 1u64;
    for (factor, total) in powers {
        if total % 2 != 0 {
            return None;
        }
        if total == 0 {
            continue;
        }
        let exponent = total / 2;
        let power = u32::try_from(exponent)
            .ok()
            .and_then(|e| factor.checked_pow(e));
        if let Some(power) = power {
            if let Some(product) = word.checked_mul(power) {
                word = product;
            } else {
                right = BigUint::mod_mul(&right, &BigUint::from_u64(word), n);
                word = power;
            }
        } else {
            let power = context.pow(&BigUint::from_u64(factor), &BigUint::from_u64(exponent));
            right = BigUint::mod_mul(&right, &power, n);
        }
    }
    if word != 1 {
        right = BigUint::mod_mul(&right, &BigUint::from_u64(word), n);
    }
    Some(right)
}

/// `⌈√n⌉`: for `n = kn`, the shift `s` with `Q(0) = s² − kn ≥ 0`.
fn ceil_sqrt(n: &BigUint) -> BigUint {
    let (root, remainder) = n.sqrt_rem();
    if remainder.is_zero() {
        root
    } else {
        root.add(&BigUint::one())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rump::BigInt;

    #[test]
    fn square_root_products_match_repeated_multiplication() {
        for text in [
            "15",
            "18446744073709551629",
            "340282366920938463463374607431768211507",
        ] {
            let n: BigUint = text.parse().unwrap();
            let context = MontgomeryContext::new(&n).unwrap();
            for factor in [0, 1, 2, 61, 65537, u64::MAX] {
                for exponent in 0..=12 {
                    // A small packed prefix and suffix straddle both word
                    // overflow and the multiprecision-power fallback.
                    let powers = [(3, 4), (factor, 2 * exponent), (5, 6), (u64::MAX, 2)];
                    let mut expected = BigUint::one().rem(&n);
                    for (factor, total) in powers {
                        for _ in 0..total / 2 {
                            expected = expected.mul(&BigUint::from_u64(factor)).rem(&n);
                        }
                    }
                    assert_eq!(square_root_product(&context, powers), Some(expected));
                }
            }
            assert_eq!(
                square_root_product(&context, []),
                Some(BigUint::one().rem(&n))
            );
            // The maximum even total takes the logarithmic fallback, not a
            // loop proportional to the exponent or a narrowing conversion.
            let exponent = (u64::MAX - 1) / 2;
            assert_eq!(
                square_root_product(&context, [(2, u64::MAX - 1)]),
                Some(context.pow(&BigUint::from_u64(2), &BigUint::from_u64(exponent)))
            );
            assert_eq!(square_root_product(&context, [(2, 4), (3, u64::MAX)]), None);
            // Exactly one word followed by its first overflowing product.
            for powers in [vec![(2, 126)], vec![(2, 126), (2, 2)], vec![(2, 128)]] {
                let expected = context.pow(
                    &BigUint::from_u64(2),
                    &BigUint::from_u64(powers.iter().map(|&(_, total)| total / 2).sum()),
                );
                assert_eq!(square_root_product(&context, powers), Some(expected));
            }
        }
    }

    #[test]
    fn a_partial_large_prime_returns_only_the_first_proper_divisor() {
        let relation = |large_prime| relation::Relation {
            x: 0,
            polynomial: 0,
            negative: false,
            factors: Vec::new(),
            large_prime,
        };
        let labels = [1, 101, 97, 97, 31, 17, 13, 7, 5, 3, 2];
        let relations: Vec<_> = labels.into_iter().map(relation).collect();
        for n in 0..=512u64 {
            let expected = labels
                .into_iter()
                .find(|&p| p > 1 && p < n && n % p == 0)
                .map(BigUint::from_u64);
            assert_eq!(
                large_prime_factor(&BigUint::from_u64(n), &relations),
                expected
            );
        }

        // The word boundary, including a proper factor at the top of u64.
        let prime = u64::MAX - 58;
        let relations = [relation(1), relation(prime)];
        assert_eq!(
            large_prime_factor(&BigUint::from_u64(prime), &relations),
            None
        );
        assert_eq!(
            large_prime_factor(
                &BigUint::from_u64(prime).mul(&BigUint::from_u64(3)),
                &relations
            ),
            Some(BigUint::from_u64(prime))
        );
        let mut power = BigUint::one();
        power.shl_bits(192);
        let relations = [relation(1), relation(3), relation(2), relation(7)];
        assert_eq!(
            large_prime_factor(&power, &relations),
            Some(BigUint::from_u64(2))
        );
        assert_eq!(large_prime_factor(&power, &[]), None);
    }

    /// The public contract at the bottom: a proper divisor or `None`, a
    /// prime that is a base prime itself included.
    #[test]
    fn a_base_prime_that_is_n_is_no_divisor() {
        for prime in [5u64, 7, 11, 13, 19, 97] {
            assert_eq!(quadratic_sieve(&BigUint::from_u64(prime)), None, "{prime}");
        }
        for n in 0..4u64 {
            assert_eq!(quadratic_sieve(&BigUint::from_u64(n)), None, "{n}");
        }
        assert_eq!(
            quadratic_sieve(&BigUint::from_u64(4)),
            Some(BigUint::from_u64(2))
        );
        assert_eq!(
            quadratic_sieve(&BigUint::from_u64(15)),
            Some(BigUint::from_u64(3))
        );
        assert!(matches!(
            factor_base::build(&BigUint::from_u64(97), 1, 2_000),
            FactorBaseBuild::Prime
        ));
        assert!(matches!(
            factor_base::build(&BigUint::from_u64(97 * 101), 1, 2_000),
            FactorBaseBuild::Factor(p) if p == BigUint::from_u64(97)
        ));
    }

    /// The filter uses rump's calling-thread budget. A requested ceiling
    /// replaces the inherited budget during QS and leaves it intact after.
    #[test]
    fn the_worker_ceiling_reaches_the_filter_and_restores_the_caller() {
        struct Budgets(std::sync::Mutex<Vec<usize>>);
        impl progress::Observer for Budgets {
            fn observe(&self, _: progress::Algorithm, milestone: progress::Milestone) {
                if matches!(milestone, progress::Milestone::MatrixBuilt { .. }) {
                    self.0.lock().unwrap().push(rump::parallelism::budget());
                }
            }
        }

        // Both factors exceed the factor-base bound, so this reaches the
        // filter instead of returning through a preprocessing shortcut.
        let n = BigUint::from_u64(1_000_036_000_099);
        for (inherited, requested) in [(2, 1), (1, 2)] {
            rump::parallelism::with_budget(inherited, || {
                let before = rump::parallelism::budget();
                let parallelism =
                    Parallelism::Fixed(std::num::NonZeroUsize::new(requested).unwrap());
                let observer = Budgets(std::sync::Mutex::new(Vec::new()));
                let run = quadratic_sieve_with(
                    &n,
                    &QuadraticSieveOptions {
                        parallelism,
                        collect_timings: false,
                    },
                    &observer,
                );
                let divisor = run.divisor.expect("the small fixture splits");
                assert!(divisor > BigUint::one() && divisor < n && n.rem(&divisor).is_zero());
                let seen = observer.0.into_inner().unwrap();
                assert!(!seen.is_empty(), "the fixture must reach the filter");
                assert!(seen.iter().all(|&budget| budget == parallelism.count()));
                assert_eq!(rump::parallelism::budget(), before);
            });
        }
    }

    #[test]
    fn automatic_worker_profile_has_exact_boundaries() {
        assert_eq!(automatic_worker_limit(0), 32);
        assert_eq!(automatic_worker_limit(44), 32);
        assert_eq!(automatic_worker_limit(45), 64);
        assert_eq!(automatic_worker_limit(usize::MAX), 64);
    }

    #[test]
    fn an_odd_exponent_total_is_refused_rather_than_floored() {
        // If the parity rows and exponent vectors disagree, `extract` must
        // refuse rather than floor a square root that does not exist; here a
        // floored one would even produce a divisor of 3599.
        let n: BigUint = "3599".parse().expect("digits");
        let context = MontgomeryContext::new(&n).expect("odd n");
        let polynomials = vec![polynomial_family::Polynomial {
            a: BigUint::one(),
            b: BigUint::from_u64(60),
            c: BigInt::zero(),
            a_factors: Vec::new(),
        }];
        let base = factor_base::FactorBase {
            primes: vec![factor_base::Progression {
                modulus: 2,
                log: 1,
                roots: [0; factor_base::ROOT_LIMIT],
                root_count: 1,
            }],
            powers: Vec::new(),
        };
        // One relation with an odd exponent, as a "dependency" on its own.
        let relations = vec![relation::Relation {
            x: 0,
            polynomial: 0,
            negative: false,
            factors: vec![(0, 1)],
            large_prime: 1,
        }];
        assert_eq!(
            extract(&context, &polynomials, &base, &relations, &[0]),
            None,
            "an odd exponent total must be refused, not floored to a square \
             root that does not exist"
        );
    }

    #[test]
    fn an_odd_count_of_negative_values_is_refused() {
        // g(0) = 60² − 3599 = 1, so {x = 0} is a true dependency and splits
        // 3599 = 59·61; claiming g(0) < 0 must refuse it.
        let n: BigUint = "3599".parse().expect("digits");
        let context = MontgomeryContext::new(&n).expect("odd n");
        let polynomials = vec![polynomial_family::Polynomial {
            a: BigUint::one(),
            b: BigUint::from_u64(60),
            c: BigInt::from_i64(1),
            a_factors: Vec::new(),
        }];
        let base = factor_base::FactorBase {
            primes: Vec::new(),
            powers: Vec::new(),
        };
        let relation = |negative| relation::Relation {
            x: 0,
            polynomial: 0,
            negative,
            factors: Vec::new(),
            large_prime: 1,
        };
        let split = extract(&context, &polynomials, &base, &[relation(false)], &[0]);
        assert_eq!(split, Some(BigUint::from_u64(59)));
        assert_eq!(
            extract(&context, &polynomials, &base, &[relation(true)], &[0]),
            None
        );
        // Refusal and an empty dependency leave the borrowed context usable.
        assert_eq!(extract(&context, &polynomials, &base, &[], &[]), None);
        assert_eq!(
            extract(&context, &polynomials, &base, &[relation(false)], &[0]),
            split
        );
    }

    #[test]
    fn an_odd_large_prime_total_is_refused() {
        // A lone partial is square over the base but not in its large prime.
        let n: BigUint = "3599".parse().expect("digits");
        let context = MontgomeryContext::new(&n).expect("odd n");
        let polynomials = vec![polynomial_family::Polynomial {
            a: BigUint::one(),
            b: BigUint::from_u64(60),
            c: BigInt::zero(),
            a_factors: Vec::new(),
        }];
        let base = factor_base::FactorBase {
            primes: vec![factor_base::Progression {
                modulus: 2,
                log: 1,
                roots: [0; factor_base::ROOT_LIMIT],
                root_count: 1,
            }],
            powers: Vec::new(),
        };
        let relations = vec![relation::Relation {
            x: 0,
            polynomial: 0,
            negative: false,
            factors: vec![(0, 2)],
            large_prime: 61,
        }];
        assert_eq!(
            extract(&context, &polynomials, &base, &relations, &[0]),
            None
        );
    }

    #[test]
    fn dependency_expansion_bounds_dense_storage_and_cancels_star_centres() {
        for relation_count in [1, 64, 65, 262_145] {
            // Orphaned partials can leave gaps before a selected full row.
            let rows = [large_prime::Row {
                first: relation_count - 1,
                second: None,
            }];
            assert_eq!(
                expand_dependency(&rows, relation_count, &[0]),
                vec![relation_count - 1]
            );
            assert!(expand_dependency(&rows, relation_count, &[]).is_empty());
        }
        let rows = [
            large_prime::Row {
                first: 0,
                second: None,
            },
            large_prime::Row {
                first: 1,
                second: Some(2),
            },
            large_prime::Row {
                first: 1,
                second: Some(3),
            },
        ];
        assert_eq!(expand_dependency(&rows, 4, &[0, 1, 2]), vec![0, 2, 3]);
        assert!(expand_dependency(&[], 0, &[]).is_empty());
    }

    #[test]
    fn an_attempt_with_partials_reaches_the_solver_and_splits_n() {
        struct Seen(std::sync::Mutex<Vec<progress::Milestone>>);
        impl progress::Observer for Seen {
            fn observe(&self, _: progress::Algorithm, milestone: progress::Milestone) {
                self.0.lock().unwrap().push(milestone);
            }
        }
        let n: BigUint = "16460086406462558636263720979084051803025449"
            .parse()
            .unwrap();
        let parameters = Parameters {
            bound: 20_000,
            half_width: 260_000,
            tolerance: 22,
        };
        let multiplier = factor_base::choose_multiplier(&n, parameters.bound);
        let kn = n.mul(&BigUint::from_u64(multiplier));
        let observer = Seen(std::sync::Mutex::new(Vec::new()));
        // Call the production attempt, including its sufficiency refusal,
        // solver selection, both dependency expansions, and extraction.
        let (factor, census) = rump::parallelism::with_budget(1, || {
            attempt(
                &n,
                &kn,
                &ceil_sqrt(&kn),
                multiplier,
                parameters,
                relation::Clock::Off,
                Parallelism::Fixed(std::num::NonZeroUsize::new(1).unwrap()),
                &observer,
            )
        });
        let factor = factor.expect("this attempt splits");
        assert!(factor > BigUint::one() && factor < n && n.rem(&factor).is_zero());
        assert!(census.partials > 0, "the sieve must collect partials");
        let milestones = observer.0.into_inner().unwrap();
        assert!(milestones.iter().any(|m| matches!(m,
            progress::Milestone::MatrixBuilt { rows, columns, .. } if rows > columns)));
        assert!(milestones.iter().any(|m| matches!(m,
            progress::Milestone::DependenciesFound { count } if *count > 0)));
        // This fixture exercises the dense branch. It does not establish
        // Block Lanczos coverage or identify the winning dependency's members.
    }

    #[test]
    fn the_smallest_admissible_inputs_split_or_decline() {
        // Tiny inputs give a proper divisor or `None`, never a panic. For
        // 2301253 = 1511 · 1523 both factors exceed the opening base bound, so
        // the sieve runs with `s` far below the half-width; the others are
        // split by a base prime.
        for text in ["2301253", "15", "21", "35", "143"] {
            let n: BigUint = text.parse().expect("decimal digits");
            if let Some(divisor) = quadratic_sieve(&n) {
                assert!(
                    divisor > BigUint::one() && divisor < n,
                    "{n}: {divisor} is not a proper divisor"
                );
                assert!(n.rem(&divisor).is_zero(), "{n}: {divisor} does not divide");
            }
        }
    }

    fn split(text: &str) -> (BigUint, BigUint) {
        let n: BigUint = text.parse().expect("decimal digits");
        let divisor = quadratic_sieve(&n).unwrap_or_else(|| panic!("no factor found for {n}"));
        assert!(divisor > BigUint::one(), "{divisor} is trivial");
        assert!(divisor < n, "{divisor} is not proper");
        let (cofactor, remainder) = n.div_rem(&divisor);
        assert!(remainder.is_zero(), "{divisor} does not divide {n}");
        (divisor, cofactor)
    }

    #[test]
    fn splits_a_nineteen_digit_semiprime() {
        // 2587415111 · 2990324509, balanced — rho's worst case, the sieve's
        // natural one.
        let (a, b) = split("7737210821380255499");
        let mut pair = [a.to_string(), b.to_string()];
        pair.sort();
        assert_eq!(pair, ["2587415111", "2990324509"]);
    }

    #[test]
    fn splits_a_twenty_four_digit_semiprime() {
        // 598258795657 · 674843517581.
        let (a, b) = split("403731070084942565945717");
        let mut pair = [a.to_string(), b.to_string()];
        pair.sort();
        assert_eq!(pair, ["598258795657", "674843517581"]);
    }

    #[test]
    fn splits_a_twenty_nine_digit_semiprime() {
        // 193264221312719 · 256904365579877 — both factors past anything
        // rho would reach in reasonable time.
        let (a, b) = split("49650422165633017980590555563");
        let mut pair = [a.to_string(), b.to_string()];
        pair.sort();
        assert_eq!(pair, ["193264221312719", "256904365579877"]);
    }

    #[test]
    fn handles_the_degenerate_inputs() {
        // Even numbers hand back two; squares hand back the root.
        assert_eq!(
            quadratic_sieve(&BigUint::from_u64(100)),
            Some(BigUint::from_u64(2))
        );
        assert_eq!(
            quadratic_sieve(&BigUint::from_u64(1_000_003).square()),
            Some(BigUint::from_u64(1_000_003))
        );
    }

    #[test]
    fn splits_a_composite_with_three_factors() {
        // 157458461 · 734770807 · 2679714517. Not a semiprime: the sieve
        // returns *a* divisor, not necessarily a prime one, and the contract
        // promises only that it is proper.
        split("310031930420259935983407959");
    }

    #[test]
    fn splits_a_twenty_six_digit_semiprime() {
        // 9815157332173 · 10220022041297.
        let (a, b) = split("100311124273605920152748381");
        let mut pair = [a.to_string(), b.to_string()];
        pair.sort();
        assert_eq!(pair, ["10220022041297", "9815157332173"]);
    }

    #[test]
    fn parameters_grow_with_the_input() {
        let small = Parameters::for_digits(20);
        let large = Parameters::for_digits(45);
        assert!(large.bound > small.bound);
        assert!(large.half_width > small.half_width);
        assert!(small.widened().bound > small.bound);
    }

    #[test]
    fn the_schedule_never_stops_growing() {
        // The scaled continuation grows strictly from the last measured row,
        // so the base keeps pace with the values tested for smoothness.
        let mut previous = Parameters::for_digits(72);
        for digits in 73..=200 {
            let row = Parameters::for_digits(digits);
            assert!(
                row.bound > previous.bound && row.half_width > previous.half_width,
                "{digits} digits does not out-scale {} digits: \
                 bound {} vs {}, width {} vs {}",
                digits - 1,
                row.bound,
                previous.bound,
                row.half_width,
                previous.half_width
            );
            previous = row;
        }
        // The seam with the measured table is an ordinary step, not a cliff.
        let seam =
            Parameters::for_digits(73).bound as f64 / Parameters::for_digits(72).bound as f64;
        assert!(
            (1.0..1.5).contains(&seam),
            "the measured-to-scaled seam jumps by {seam}"
        );
    }

    #[test]
    fn the_polynomial_budget_scales_with_the_matrix() {
        // Four per column, floored so small runs are not cut off mid-batch.
        assert_eq!(polynomial_limit(10), 8_192);
        assert_eq!(polynomial_limit(2_048), 8_192);
        assert_eq!(polynomial_limit(11_000), 44_000);
    }

    /// A prime `n` just above `10^(digits − 1)`, so no base prime divides it.
    fn prime_of(digits: usize) -> BigUint {
        let mut n = BigUint::from_u64(10)
            .pow_u64(digits as u64 - 1)
            .add(&BigUint::one());
        while !rump::number_theory::is_probable_prime_bpsw(&n) {
            n = n.add(&BigUint::from_u64(2));
        }
        n
    }

    #[test]
    fn families_are_built_near_the_balanced_leading_coefficient() {
        // Each family's a against √(2·kn)/M: within a factor of two, which the
        // unbalanced (kn/2)^{1/4} target (a / a* near 0.41) would fail.
        for (text, half_width, bound) in [
            (
                "16460086406462558636263720979084051803025449",
                260_000,
                20_000,
            ),
            (
                "4717667566900257571873864135051292273115474120443",
                340_000,
                35_000,
            ),
            (
                "1037262512755260858287609287485936122149572265430449173372399565870523",
                1_200_000,
                120_000,
            ),
        ] {
            let n: BigUint = text.parse().expect("digits");
            let multiplier = factor_base::choose_multiplier(&n, bound);
            let kn = n.mul(&BigUint::from_u64(multiplier));
            let FactorBaseBuild::Base(base) = factor_base::build(&n, multiplier, bound) else {
                panic!("no small factor expected");
            };
            let shape = shape_for(&kn, half_width, &base).expect("families");
            for family in Families::new(&kn, &base, shape).take(20) {
                let (member, _) = Unit::members(family)
                    .next()
                    .and_then(|u| u.build(&base))
                    .expect("a member");
                assert!(
                    polynomial_family::within_twice_the_target(&member.a, &kn, half_width),
                    "{text}: a = {} against √(2·kn)/M",
                    member.a.to_str_radix(10)
                );
            }
        }
    }

    #[test]
    fn the_shape_crosses_over_once_and_stays_crossed() {
        // For a fixed base bound and interval, growing n switches to families
        // once and never back.
        let (bound, half_width) = (20_000u64, 260_000i64);
        let mut crossed_at = None;
        for digits in (10usize..=120).step_by(5) {
            let n = prime_of(digits);
            let FactorBaseBuild::Base(base) = factor_base::build(&n, 1, bound) else {
                panic!("a prime has no base factor");
            };
            match (shape_for(&n, half_width, &base), crossed_at) {
                (Some(_), None) => crossed_at = Some(digits),
                (None, Some(at)) => panic!("{digits} digits lost the families gained at {at}"),
                _ => {}
            }
        }
        let at = crossed_at.expect("families never took over");
        assert!((15..=30).contains(&at), "crossed at {at} digits");
    }
}
