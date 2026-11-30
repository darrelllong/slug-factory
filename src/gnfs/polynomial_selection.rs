//! Polynomial selection for GNFS.
//!
//! Below `CONFIG.search.quartic_digits`, use balanced base-`m` cubics. At larger sizes,
//! try Kleinjung's search, size optimization, and root sieving, then rank
//! finalists by Murphy E and E′. Base-`m` families remain the fallback.
//! Non-monic pairs are represented by [`super::polynomial_pair`].
//!
//! Balanced digits reduce coefficient magnitudes; cancellation means this
//! does not necessarily reduce the norm at every sieve point.
//!
//! A candidate must be certified irreducible. Irreducibility modulo a prime
//! suffices, but the converse fails: `x⁴ + 1` is irreducible over the rationals
//! and reducible modulo every prime. [`PolynomialPair::new`] rejects pairs
//! it cannot certify. See Pomerance, *A Tale of Two Sieves*, Notices of the
//! AMS 43 (1996), and the search and scoring routines' references below.

use super::config::CONFIG;
use super::polynomial_pair::PolynomialPair;
use rump::number_theory::is_probable_prime_bpsw;
use rump::polynomial::PolyZ;
use rump::{BigInt, BigUint};
mod alpha;
mod murphy;
mod pool;
pub(super) use alpha::alpha;
// The search's tests read it.
#[cfg(test)]
pub(super) use alpha::expected_valuation;
pub use murphy::murphy_e;
pub use murphy::murphy_e_prime;
pub use murphy::murphy_e_size_only;
pub use murphy::skew_for_e;
pub use murphy::Yardstick;
pub use pool::{Next, Pool, Tail};

/// Chooses a polynomial pair for `n`, or `None` when no candidate is
/// certified irreducible.
///
/// From `CONFIG.search.quartic_digits`, the search's best by `E` then `E′`
/// at the default overrides; otherwise, or when the search certifies
/// nothing, the first of [`fallback_pairs`].
#[must_use]
#[cfg(test)]
pub fn select(n: &BigUint, workers: crate::Parallelism) -> Option<PolynomialPair> {
    let overrides = crate::algorithms::number_field_sieve::SieveOverrides::default();
    let yardstick = crate::gnfs::parameters::Parameters::for_digits(n.digit_count(10)).yardstick();
    if let Some(mut selection) =
        Selection::start(n, workers, &overrides, yardstick, &|| false).expect("parameters admitted")
    {
        if let Some((_, pair)) = selection.finalists(workers, &|| false).into_iter().next() {
            return Some(pair);
        }
    }
    fallback_pairs(n, workers).into_iter().next()
}

/// The caps the overrides name on the search's later stages: the raw
/// candidates size-optimised and the optimised candidates root-sieved.
/// Unnamed, every raw is optimised, since a raw's size does not predict
/// its optimised size, and the root sieve
/// stops of itself ([`super::kleinjung::Search::deepen`]).
fn caps(overrides: &crate::algorithms::number_field_sieve::SieveOverrides) -> (usize, usize) {
    (
        overrides.search_keep.unwrap_or(usize::MAX),
        overrides.search_root_optimize.unwrap_or(usize::MAX),
    )
}

/// A selection held open: at each degree the size calls for, a search a
/// block of special primes, so that it can be raced, priced against the
/// run it serves and given another block if the run is long enough to pay
/// for it ([`Pool::next`]).
pub struct Selection {
    n: BigUint,
    /// Per degree: its parameters, the special primes of the last block
    /// among them, and its searches, one a block.
    degrees: Vec<(
        super::kleinjung::SearchParameters,
        Vec<super::kleinjung::Search>,
    )>,
    yardstick: Yardstick,
    caps: (usize, usize),
}

impl Selection {
    /// The raw stage of Kleinjung's search at every degree the size
    /// calls for, over the first block of special primes, or `None` below
    /// the quartic band.
    pub fn start(
        n: &BigUint,
        workers: crate::Parallelism,
        overrides: &crate::algorithms::number_field_sieve::SieveOverrides,
        yardstick: Yardstick,
        called_off: &(dyn Fn() -> bool + Sync),
    ) -> Result<Option<Self>, String> {
        let digits = n.digit_count(10);
        if digits < CONFIG.search.quartic_digits {
            return Ok(None);
        }
        // Kleinjung's search: a non-monic linear side and a tiny second
        // coefficient, size-optimised and root-sieved, the survivors ranked
        // by Murphy's `E` over the run's own geometry.
        let mut parameters = super::kleinjung::SearchParameters::for_digits(digits);
        if let Some(bound) = overrides.search_leading_max {
            parameters.leading_max = bound;
        }
        if let Some(bound) = overrides.search_leading_min {
            parameters.leading_min = bound;
        }
        if let Some(step) = overrides.search_leading_step {
            parameters.leading_step = step;
        }
        if let Some(bound) = overrides.search_prime_bound {
            parameters.prime_bound = bound;
        }
        parameters.degree = overrides.search_degree.unwrap_or(parameters.degree);
        if let Some(first) = overrides.search_special_first {
            parameters.special_first = first;
        }
        // Validate the overrides before enumerating primes for the default block.
        parameters.special_primes = overrides.search_special_primes.unwrap_or(1);
        parameters.check()?;
        if overrides.search_special_primes.is_none() {
            parameters.special_primes = parameters.first_block();
        }
        // The size's degree, or both neighbours where the size sits between
        // two, each searched in full. A caller's degree is searched alone.
        let degrees = match overrides.search_degree {
            Some(degree) => vec![degree],
            None => super::kleinjung::degrees_for(digits),
        };
        let degrees = degrees
            .into_iter()
            .map(|degree| {
                parameters.degree = degree;
                super::kleinjung::Search::new(n, parameters, yardstick, workers, called_off)
                    .map(|search| (parameters, vec![search]))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Some(Self {
            n: n.clone(),
            degrees,
            yardstick,
            caps: caps(overrides),
        }))
    }

    /// Another block at every degree: the raw stage over the `count`
    /// special primes past those taken.
    ///
    /// # Errors
    ///
    /// The block describes no search the arithmetic can run.
    pub fn extend(
        &mut self,
        count: usize,
        workers: crate::Parallelism,
        called_off: &(dyn Fn() -> bool + Sync),
    ) -> Result<(), String> {
        let added = self
            .degrees
            .iter()
            .map(|(parameters, _)| {
                let parameters = super::kleinjung::SearchParameters {
                    special_first: parameters.special_first + parameters.special_primes,
                    special_primes: count,
                    ..*parameters
                };
                super::kleinjung::Search::new(
                    &self.n,
                    parameters,
                    self.yardstick,
                    workers,
                    called_off,
                )
                .map(|search| (parameters, search))
            })
            .collect::<Result<Vec<_>, String>>()?;
        for ((parameters, searches), (next, search)) in self.degrees.iter_mut().zip(added) {
            *parameters = next;
            searches.push(search);
        }
        Ok(())
    }

    /// The special primes every degree's search can still take
    /// ([`super::kleinjung::SearchParameters::special_primes_in_all`]).
    #[must_use]
    pub fn room(&self) -> usize {
        self.degrees
            .iter()
            .map(|(parameters, _)| {
                parameters
                    .special_primes_in_all()
                    .saturating_sub(parameters.special_first + parameters.special_primes)
            })
            .min()
            .unwrap_or(0)
    }

    /// The selection as a sample: every search's pool as one, its cost
    /// left for the caller, who has the clock.
    #[must_use]
    pub fn pool(&self) -> Pool {
        Pool::merged(
            self.degrees
                .iter()
                .flat_map(|(_, searches)| searches.iter().map(super::kleinjung::Search::pool)),
        )
    }

    /// The finalists, each with its `E′`: every search taken through its
    /// later stages, then at each degree the first certified pairs by `E`
    /// over its blocks, as many as the pool's tail is read from
    /// ([`Pool::tail_count`] of the candidates the degree root-sieved),
    /// ranked by `E′`, which also sees the spread of the smooth part and
    /// follows a pair's rate in proportion; then taken
    /// from the degrees in turn, best first. How many of them are raced
    /// is the race's to say (`finalists::worth_racing`). Round-robin
    /// because `E` at two degrees is not one scale: ranked together, one
    /// degree can crowd the other out. Empty when nothing certifies.
    pub fn finalists(
        &mut self,
        workers: crate::Parallelism,
        called_off: &dyn Fn() -> bool,
    ) -> Vec<(f64, PolynomialPair)> {
        let (yardstick, (keep, sieve)) = (self.yardstick, self.caps);
        let mut by_degree: Vec<Vec<(f64, PolynomialPair)>> = Vec::with_capacity(self.degrees.len());
        for (_, searches) in &mut self.degrees {
            for search in searches.iter_mut() {
                // Asked before each search's stages and after them: called
                // off, no finalist is offered, and the searches keep what
                // they have.
                if called_off() {
                    return Vec::new();
                }
                search.deepen(keep, sieve, workers, called_off);
            }
            if called_off() {
                return Vec::new();
            }
            let mut candidates: Vec<&super::kleinjung::Candidate> = searches
                .iter()
                .flat_map(super::kleinjung::Search::ranked)
                .collect();
            candidates.sort_by(|a, b| b.murphy_e.total_cmp(&a.murphy_e));
            let sieved: usize = searches
                .iter()
                .map(|search| search.pool().sieved.len())
                .sum();
            let pairs =
                super::kleinjung::certified_pairs(&self.n, &candidates, Pool::tail_count(sieved));
            // Between the certification and the scoring, each a unit of work.
            if called_off() {
                return Vec::new();
            }
            let mut scored: Vec<(f64, PolynomialPair)> = workers.map_ordered(&pairs, |_, pair| {
                (
                    murphy_e_prime(pair.algebraic(), pair.rational(), yardstick),
                    pair.clone(),
                )
            });
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            by_degree.push(scored);
            // And after the scoring.
            if called_off() {
                return Vec::new();
            }
        }
        let mut finalists: Vec<(f64, PolynomialPair)> = Vec::new();
        let mut rank = 0usize;
        while by_degree.iter().any(|pairs| rank < pairs.len()) {
            for pairs in &by_degree {
                if let Some(scored) = pairs.get(rank) {
                    finalists.push(scored.clone());
                }
            }
            rank += 1;
        }
        finalists
    }
}

/// The base-`m` pairs used when the search does not run or certifies
/// nothing: below `CONFIG.search.quartic_digits` the monic cubic; above, the best by
/// [`quality`] over `CONFIG.search.fallback_leading_coefficients` at the size's degree, then the
/// monic family at that degree and its neighbours. Empty when none
/// certifies.
#[must_use]
pub fn fallback_pairs(n: &BigUint, workers: crate::Parallelism) -> Vec<PolynomialPair> {
    let digits = n.digit_count(10);
    if digits >= CONFIG.search.quartic_digits {
        let degree = super::kleinjung::degree_for(digits);
        let mut best: Option<(f64, PolynomialPair)> = None;
        for leading in CONFIG.search.fallback_leading_coefficients {
            let Some((score, pair)) = for_degree_with_leading(n, degree, leading, workers) else {
                continue;
            };
            if best.as_ref().is_none_or(|(previous, _)| score < *previous) {
                best = Some((score, pair));
            }
        }
        if let Some((_, pair)) = best {
            return vec![pair];
        }
    }
    let degrees: Vec<usize> = if digits < CONFIG.search.quartic_digits {
        vec![3]
    } else {
        let degree = super::kleinjung::degree_for(digits);
        vec![
            degree,
            degree.saturating_sub(1).max(super::kleinjung::MIN_DEGREE),
            degree + 1,
        ]
    };
    degrees
        .into_iter()
        .find_map(|degree| for_degree(n, degree, workers))
        .into_iter()
        .collect()
}

/// Polynomial selection at one degree and one leading coefficient: the
/// best-scoring pair of the family, with its score.
///
/// `f = c·x^d + c_{d−1}x^{d−1} + … + c_0` with `f(m) = n`, from
/// `m = ⌊(n/c)^{1/d}⌋` downward: `n − c·m^d` is written in balanced base
/// `m` to degree `d − 1`. Taking `m` a few below the root leaves the
/// remainder near `c·d·k·m^{d−1}` at the `k`-th base, so the sub-leading
/// coefficient stays small — of the order of `c·d·k` — and the rest are
/// balanced digits below `m/2`. This is the base-`m` construction with a
/// small composite leading coefficient as Murphy describes it (*Polynomial
/// selection for the number field sieve integer factorisation algorithm*,
/// PhD thesis, Australian National University, 1999, ch. 5). The linear side
/// is `x − m`; Kleinjung's non-monic linear side is in [`super::kleinjung`].
/// Candidates are ranked by [`quality`], lowest first.
///
/// Returns `None` when no base in the window certifies.
#[must_use]
pub fn for_degree_with_leading(
    n: &BigUint,
    degree: usize,
    leading: u64,
    workers: crate::Parallelism,
) -> Option<(f64, PolynomialPair)> {
    if degree < 2 || leading == 0 {
        return None;
    }
    let scaled = n.div_rem(&BigUint::from_u64(leading)).0;
    let top = scaled.nth_root_floor(degree as u64);
    if top < BigUint::from_u64(4) {
        return None;
    }
    let bases = bases_below(top, candidates(n.digit_count(10)));
    let big_leading = BigInt::from_biguint(BigUint::from_u64(leading));
    let big_n = BigInt::from_biguint(n.clone());
    let scored = workers.map_ordered(&bases, |_, m| {
        // n − c·m^d, in balanced base m up to degree d − 1.
        let power = BigInt::from_biguint(m.pow_u64(degree as u64));
        let remainder = big_n.sub(&big_leading.mul(&power));
        let lower = PolyZ::balanced_base_expansion(&remainder, m, degree - 1);
        let mut coefficients = lower.coefficients().to_vec();
        // The expansion to degree d − 1 has at most d coefficients (a zero
        // top digit is trimmed, never added), so only padding is needed.
        coefficients.resize(degree, BigInt::zero());
        coefficients.push(big_leading.clone());
        let polynomial = PolyZ::new(coefficients);
        if polynomial.degree() != Some(degree)
            || polynomial.evaluate(&BigInt::from_biguint(m.clone())) != big_n
        {
            return None;
        }
        let score = quality(&polynomial);
        let pair = PolynomialPair::base_m(polynomial, m, n).ok()?;
        Some((score, pair))
    });
    best_scored(scored)
}

/// The bases tried: `count` of them from `top` downward, none below four,
/// where the expansion would be degenerate.
fn bases_below(top: BigUint, count: usize) -> Vec<BigUint> {
    let one = BigUint::one();
    let mut bases = Vec::with_capacity(count);
    let mut m = top;
    for _ in 0..count {
        if m < BigUint::from_u64(4) {
            break;
        }
        bases.push(m.clone());
        m = m.sub(&one);
    }
    bases
}

/// The first strictly smallest score among the candidates that certified,
/// in their order: descending `m`.
fn best_scored(scored: Vec<Option<(f64, PolynomialPair)>>) -> Option<(f64, PolynomialPair)> {
    let mut best: Option<(f64, PolynomialPair)> = None;
    for candidate in scored.into_iter().flatten() {
        if best
            .as_ref()
            .is_none_or(|(previous, _)| candidate.0 < *previous)
        {
            best = Some(candidate);
        }
    }
    best
}

/// The monic base-`m` pair at one degree with the best [`quality`], or
/// `None` when no base certifies.
#[must_use]
pub fn for_degree(
    n: &BigUint,
    degree: usize,
    workers: crate::Parallelism,
) -> Option<PolynomialPair> {
    if degree < 2 {
        return None;
    }
    let top = n.nth_root_floor(degree as u64);
    if top < BigUint::from_u64(4) {
        // Too small for this degree: the expansion would be degenerate.
        return None;
    }

    // Search rather than take the top base: the balanced expansion stays
    // monic while `m` is within about `2^{-1/d}` of `n^{1/d}`, and the usable
    // bases are not equally good. The candidates are independent, so they
    // are scored in parallel; folding in index order keeps the winner the
    // first strictly-smallest score in descending-`m` order.
    let bases = bases_below(top, candidates(n.digit_count(10)));

    let scored = workers.map_ordered(&bases, |_, m| {
        let polynomial = balanced_expansion(n, m, degree)?;
        // f(m) = n exactly, checked in every build: every later congruence
        // rests on it, and the type does not encode it. A base that fails is
        // skipped, not fatal.
        if polynomial.evaluate(&BigInt::from_biguint(m.clone())) != BigInt::from_biguint(n.clone())
        {
            return None;
        }
        // The pair certifies irreducibility and the common root.
        let score = quality(&polynomial);
        let pair = PolynomialPair::base_m(polynomial, m, n).ok()?;
        Some((score, pair))
    });
    best_scored(scored).map(|(_, pair)| pair)
}

/// Bases tried from `n^{1/d}` downward, by decimal length.
///
/// Each candidate costs about a millisecond. At the smallest sizes two hundred
/// cost more than the whole factorization; above, more than two hundred
/// stopped paying, likely because `size + α` does not rank polynomials the
/// way the sieve does.
fn candidates(digits: usize) -> usize {
    match digits {
        0..=26 => 24,
        _ => 200,
    }
}

/// The size-plus-`α` proxy, in nats; lower is better.
///
/// Two polynomials of the same degree differ in the typical size of their
/// norms and in how generous they are with small primes. Murphy's `α`
/// (*Polynomial selection for the number field sieve integer factorisation
/// algorithm*, PhD thesis, Australian National University, 1999, ch. 3)
/// measures the second in the units of the first: a polynomial with `α < 0`
/// behaves like a number `e^{−α}` times smaller. This ignores the shape of
/// the sieve region, which Murphy's `E` ([`murphy_e`]) accounts for.
pub(super) fn quality(f: &PolyZ) -> f64 {
    super::lattice_geometry::typical_norm_bits(f) * std::f64::consts::LN_2 + alpha(f)
}

/// Writes `n` in base `m` with digits in `(−m/2, m/2]`, as a polynomial.
///
/// Returns `None` unless the result is monic of exactly the requested degree.
fn balanced_expansion(n: &BigUint, m: &BigUint, degree: usize) -> Option<PolyZ> {
    let polynomial = PolyZ::balanced_base_expansion(&BigInt::from_biguint(n.clone()), m, degree);
    if polynomial.degree() != Some(degree) || !polynomial.leading_coefficient().is_one() {
        return None;
    }
    Some(polynomial)
}

/// Whether `n` is worth handing to the number field sieve at all.
///
/// The sieve cannot detect primality and would spend a full run discovering
/// that a prime has no relations worth collecting.
#[must_use]
pub fn is_worth_sieving(n: &BigUint) -> bool {
    n.is_odd() && !n.is_square() && !is_probable_prime_bpsw(n) && *n > BigUint::from_u64(1_000_000)
}

/// The pair selection makes for a decimal `n`, or a panic if it declines;
/// the setup the GNFS modules' tests share.
#[cfg(test)]
pub(super) fn selected_pair(text: &str) -> PolynomialPair {
    let n: BigUint = text.parse().expect("decimal digits");
    select(&n, crate::Parallelism::Available).unwrap_or_else(|| panic!("no polynomial for {text}"))
}

#[cfg(test)]
mod tests {
    use super::alpha::{
        alpha, alpha_with_variance, evaluate_mod, expected_valuation, reduce_mod,
        valuation_moments, valuation_moments_at_affine_roots, valuation_moments_at_root,
    };
    use super::murphy::{
        murphy_e_at, shared_smooth_tables, skew_for_e, skew_for_e_about, smooth_tables,
        SharedTable, Singular, Yardstick,
    };
    use super::*;

    /// The directions `E` takes the boundary of `f` and `g` at.
    fn singular_of(f: &PolyZ, g: &PolyZ) -> Singular {
        let boundary = super::super::lattice_geometry::BoundaryMean::of(f).expect("roots");
        Singular::of(&boundary, g)
    }

    /// The valuation moments: a simple root's mean and second moment in
    /// closed form, the variance never negative, and `α` built from the mean.
    #[test]
    fn the_valuation_moments_are_consistent() {
        // x² + 1: simple roots at every p ≡ 1 (mod 4), none at p ≡ 3.
        let f = PolyZ::from_i64_slice(&[1, 0, 1]);
        for prime in [5u64, 13, 17] {
            let p = prime as f64;
            let (mean, second) = valuation_moments(&f, prime);
            let (expected_mean, expected_second) =
                (2.0 * p / (p * p - 1.0), 2.0 * p / ((p - 1.0) * (p - 1.0)));
            assert!(
                (mean - expected_mean).abs() < 1e-12,
                "p = {prime}: mean {mean}"
            );
            assert!(
                (second - expected_second).abs() < 1e-12,
                "p = {prime}: second {second}"
            );
            assert!(second >= mean * mean);
        }
        for prime in [3u64, 7, 11] {
            assert_eq!(valuation_moments(&f, prime), (0.0, 0.0));
        }
        // A multiple root: (x − 1)² · (x + 2) at p = 3 lifts, and the
        // moments come from the lift with the variance non-negative.
        let g = PolyZ::from_i64_slice(&[2, -3, 0, 1]);
        for prime in [2u64, 3, 5, 7, 11, 13] {
            let (mean, second) = valuation_moments(&g, prime);
            assert!(
                second + 1e-12 >= mean * mean,
                "p = {prime}: {mean} {second}"
            );
            assert!((expected_valuation(&g, prime) - mean).abs() < 1e-15);
        }
        let (a, variance) = alpha_with_variance(&g);
        assert!((a - alpha(&g)).abs() < 1e-12);
        assert!(variance > 0.0);
    }
    use std::num::NonZeroUsize;

    use super::selected_pair as setup;

    /// Two yardsticks that differ only in the product bound read two
    /// tables.
    #[test]
    fn the_tables_are_keyed_by_the_product_bound() {
        let narrow = Yardstick {
            area: 1e12,
            rational_bound: 16_537_944.0,
            algebraic_bound: 16_537_944.0,
            rational_base: 5_512_648.0,
            algebraic_base: 5_512_648.0,
            rational_large: 2,
            algebraic_large: 2,
            rational_product: 2f64.powi(45),
            algebraic_product: 2f64.powi(45),
            special_q: 1e6,
        };
        let wide = Yardstick {
            rational_product: 2f64.powi(46),
            algebraic_product: 2f64.powi(46),
            ..narrow
        };
        let (narrow_rational, _) = smooth_tables(narrow);
        let (wide_rational, _) = smooth_tables(wide);
        let ln_value = 200.0 * std::f64::consts::LN_2;
        assert!(narrow_rational.table().at(ln_value) < wide_rational.table().at(ln_value));
    }

    /// Requests at once for one key share one table, and a key whose last
    /// holder has dropped it is built again: one build per live generation.
    #[test]
    fn a_table_is_shared_while_held_and_built_again_after() {
        let mut yardstick = crate::gnfs::parameters::Parameters::for_digits(70).yardstick();
        // A key no other test uses, so their holders cannot keep it alive.
        yardstick.rational_base = 7_919.0;
        yardstick.algebraic_base = 7_907.0;
        let barrier = std::sync::Barrier::new(6);
        let tables: Vec<(SharedTable, SharedTable)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..6)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        shared_smooth_tables(yardstick)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().expect("a thread"))
                .collect()
        });
        for (rational, algebraic) in &tables[1..] {
            assert!(std::sync::Arc::ptr_eq(rational, &tables[0].0));
            assert!(std::sync::Arc::ptr_eq(algebraic, &tables[0].1));
        }
        let first = std::sync::Arc::downgrade(&tables[0].0);
        drop(tables);
        assert!(first.upgrade().is_none(), "no holder is left");
        let (again, _) = shared_smooth_tables(yardstick);
        assert!(again.0.get().is_some(), "a new generation is built");
        assert!(first.upgrade().is_none(), "and is not the old one");
    }

    /// The search returns the best skew it evaluated. On `x³ − 2` the
    /// starting centre scored above the point the golden section ended on,
    /// and was lost.
    #[test]
    fn the_skew_search_returns_the_best_skew_it_evaluated() {
        let f = PolyZ::from_i64_slice(&[-2, 0, 0, 1]);
        let g = PolyZ::from_i64_slice(&[-2, 1]);
        let yardstick = crate::gnfs::parameters::Parameters::for_digits(70).yardstick();
        let boundary = super::super::lattice_geometry::BoundaryMean::of(&f).expect("roots");
        let (centre, _) = boundary.ln_skew_and_scale();
        let singular = Singular::of(&boundary, &g);
        let at_centre = murphy_e_at(
            &f,
            &g,
            yardstick,
            centre.exp(),
            alpha(&f),
            alpha(&g),
            &singular,
        );
        let (_, returned) = skew_for_e(&f, &g, yardstick).expect("roots");
        assert!(
            returned >= at_centre,
            "returned {returned}, the centre scored {at_centre}"
        );
    }

    /// At a skew whose `area·s` overflows a double, `E` is not smooth: its
    /// scales are formed in logarithms, and an invalid value counts against
    /// smoothness rather than for it. At `s = area·e²`, a region `e⁻¹` tall,
    /// `E` is finite and below the search's maximum.
    #[test]
    fn e_at_extreme_skews_is_computed_not_mistaken_for_smooth() {
        let f = PolyZ::from_i64_slice(&[7, -3, 5, 2, 60]);
        let g = PolyZ::from_i64_slice(&[-11, 3]);
        let yardstick = crate::gnfs::parameters::Parameters::for_digits(70).yardstick();
        let (alpha_f, alpha_g) = (alpha(&f), alpha(&g));
        let singular = singular_of(&f, &g);
        let e_at = |skew: f64| murphy_e_at(&f, &g, yardstick, skew, alpha_f, alpha_g, &singular);
        assert_eq!(e_at(f64::MAX / 2.0), 0.0);
        let (_, best) = skew_for_e(&f, &g, yardstick).expect("a quartic with roots");
        let thin = e_at(yardstick.area * std::f64::consts::E.powi(2));
        assert!(
            thin.is_finite() && thin < best,
            "E {thin} at a thin region, {best} at best"
        );
    }

    /// The skew search reaches the same maximum from a centre a factor
    /// of e¹⁰ away on either side: the bracket, not the starting
    /// interval, decides where the golden section looks. And a scan of the
    /// whole domain `E` is searched over, at the search's own scale, finds
    /// nothing better.
    /// "The same" is to within how much `E` changes across the search's
    /// final width at the maximum.
    #[test]
    fn the_skew_search_does_not_depend_on_its_starting_interval() {
        use super::super::lattice_geometry::BoundaryMean;
        let f = PolyZ::from_i64_slice(&[7, -3, 5, 2, 60]);
        let g = PolyZ::from_i64_slice(&[-11, 3]);
        let yardstick = crate::gnfs::parameters::Parameters::for_digits(70).yardstick();
        let (alpha_f, alpha_g) = (alpha(&f), alpha(&g));
        let singular = singular_of(&f, &g);
        let e_at =
            |ln_s: f64| murphy_e_at(&f, &g, yardstick, ln_s.exp(), alpha_f, alpha_g, &singular);
        let (skew, e) = skew_for_e(&f, &g, yardstick).expect("a quartic with roots");
        let resolution = (e_at(skew.ln() + CONFIG.pair.skew_search_width) - e)
            .abs()
            .max((e_at(skew.ln() - CONFIG.pair.skew_search_width) - e).abs());
        let (centre, scale) = BoundaryMean::of(&f)
            .expect("a quartic with roots")
            .ln_skew_and_scale();
        for displaced in [centre - 10.0, centre + 10.0] {
            let (other_skew, other_e) =
                skew_for_e_about(&f, &g, yardstick, displaced, scale, &singular);
            assert!(
                (other_e - e).abs() <= 2.0 * resolution,
                "from {displaced:.1}: E {other_e:.4e} at {other_skew:.1}, against {e:.4e} at {skew:.1}"
            );
        }
        let (low, high) = super::super::lattice_geometry::ln_skew_domain();
        let steps = ((high - low) / scale).ceil() as usize;
        let scanned = (0..=steps)
            .map(|k| e_at((low + k as f64 * scale).min(high)))
            .fold(0.0f64, f64::max);
        assert!(
            e + resolution >= scanned,
            "search {e:.4e}, scan {scanned:.4e}"
        );
    }

    /// `E[v_p]` measured directly off the norm at coprime pairs, sharing no
    /// code with the root-counting model it checks.
    fn sampled_valuation(f: &PolyZ, prime: u64, samples: u64) -> f64 {
        let modulus = BigUint::from_u64(prime);
        let mut total = 0u64;
        let mut counted = 0u64;
        // A fixed pseudo-random walk over (a, b), so the test is
        // deterministic.
        let mut a: i64 = 1;
        let mut b: i64 = 1;
        for step in 0..samples {
            a = a.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            b = b
                .wrapping_mul(1_442_695_040_888_963_407)
                .wrapping_add(step as i64 | 1);
            let (x, y) = (a % 100_003, (b % 99_991).abs() + 1);
            if !crate::coprime(i128::from(x), i128::from(y)) {
                continue;
            }
            let norm =
                super::super::polynomial_pair::homogeneous_value(f, i128::from(x), i128::from(y));
            if norm.is_zero() {
                continue;
            }
            let (_, power) = rump::number_theory::remove_factor(norm.magnitude(), &modulus);
            total += power as u64;
            counted += 1;
        }
        total as f64 / counted as f64
    }

    #[test]
    fn the_selection_does_not_depend_on_the_worker_count() {
        // Compared by polynomial, not score: two polynomials can score alike.
        let n: BigUint = "2653376516633118474876000170573281"
            .parse()
            .expect("digits");
        let one = NonZeroUsize::new(1).expect("one");
        let eleven = NonZeroUsize::new(11).expect("eleven");
        let serial = for_degree(&n, 3, crate::Parallelism::Fixed(one));
        let fanned = for_degree(&n, 3, crate::Parallelism::Fixed(eleven));
        match (serial, fanned) {
            (Some(a), Some(b)) => {
                assert_eq!(a.root(), b.root(), "different base m");
                assert_eq!(a.degree(), b.degree());
                assert_eq!(a.algebraic(), b.algebraic(), "different polynomial");
            }
            _ => panic!("selection failed at one of the worker counts"),
        }
    }

    #[test]
    fn the_valuation_model_matches_the_norms_it_predicts() {
        // Including primes dividing `disc f`, where roots need not lift
        // uniquely and the closed form is off by up to half.
        for text in [
            "7737210821380255499",
            "2653376516633118474876000170573281",
            "49650422165633017980590555563",
        ] {
            let setup = setup(text);
            let f = setup.algebraic();
            let discriminant = f.discriminant().magnitude().clone();
            let mut checked_a_ramified_prime = false;

            for prime in rump::number_theory::primes_below(60) {
                let model = expected_valuation(f, prime);
                let sampled = sampled_valuation(f, prime, 400_000);
                assert!(
                    (model - sampled).abs() < 0.02 + 0.03 * sampled,
                    "{text}, p = {prime}: model {model:.4} against sampled {sampled:.4}"
                );
                if discriminant.rem(&BigUint::from_u64(prime)).is_zero() {
                    checked_a_ramified_prime = true;
                }
            }
            assert!(
                checked_a_ramified_prime,
                "{text}: no prime below 60 divides the discriminant, so the \
                 lifting this test exists for was never exercised"
            );
        }
    }

    #[test]
    fn the_valuation_model_counts_the_projective_root() {
        // 6x³ + 5x² + x + 7 has a projective root modulo 2 and 3; the
        // sampled norms include the pairs with p | b.
        let f = PolyZ::from_i64_slice(&[7, 1, 5, 6]);
        for prime in [2u64, 3, 5, 7, 11, 13] {
            let model = expected_valuation(&f, prime);
            let sampled = sampled_valuation(&f, prime, 400_000);
            assert!(
                (model - sampled).abs() < 0.02 + 0.03 * sampled,
                "p = {prime}: model {model:.4} against sampled {sampled:.4}"
            );
        }
        // The term is not vacuous: dropping it disagrees at 2 and 3.
        for prime in [2u64, 3] {
            let affine_only = valuation_moments_at_affine_roots(&f, prime).0;
            let sampled = sampled_valuation(&f, prime, 400_000);
            assert!(
                (affine_only - sampled).abs() > 0.05,
                "p = {prime}: the projective root contributes nothing?"
            );
        }
        // A repeated projective root (2 | f_d and 2 | f_{d−1}) takes the
        // lift. 8x³ + 4x² + 2x + 1 reversed is x³ + 2x² + 4x + 8, with one
        // root modulo 2, two modulo 4, four modulo 8 and 16, so the lift's
        // share is 1/3 + 1/3 + 1/3 + 1/6 + … against the closed form's 2/3.
        let repeated = PolyZ::from_i64_slice(&[1, 2, 4, 8]);
        let reversed = PolyZ::new(repeated.coefficients().iter().rev().cloned().collect());
        let closed_form = 2.0 / 3.0;
        let lifted = valuation_moments_at_root(&reversed, 2, 0).0;
        assert!(
            lifted > closed_form + 0.3,
            "the projective root of 8x³ + 4x² + 2x + 1 at 2 is repeated: its \
             share {lifted:.4} must come from the lift, not the closed form"
        );
        let model = expected_valuation(&repeated, 2);
        let sampled = sampled_valuation(&repeated, 2, 400_000);
        assert!(
            (model - sampled).abs() < 0.02 + 0.03 * sampled,
            "repeated projective root at 2: model {model:.4} against sampled {sampled:.4}"
        );
    }

    #[test]
    fn the_quartic_family_reproduces_n_with_small_upper_coefficients() {
        // A 68-digit n: f(m) = n, degree four, the requested leading
        // coefficient, a small sub-leading coefficient, balanced digits.
        let n = parse("22854485045378919445667670694470063864996373771398780168334948091937");
        for leading in [1u64, 6, 210, 5040] {
            let (_, pair) = for_degree_with_leading(&n, 4, leading, crate::Parallelism::Available)
                .unwrap_or_else(|| panic!("no quartic with leading coefficient {leading}"));
            let f = pair.algebraic();
            assert_eq!(pair.degree(), 4);
            assert_eq!(pair.leading_coefficient(), BigInt::from_i64(leading as i64));
            assert_eq!(
                f.evaluate(&BigInt::from_biguint(pair.root().clone())),
                BigInt::from_biguint(n.clone()),
                "f(m) ≠ n at leading {leading}"
            );
            let sub_leading = f.coefficients()[3].magnitude().clone();
            assert!(
                sub_leading < BigUint::from_u64(leading * 4 * 400),
                "leading {leading}: sub-leading coefficient {sub_leading} is not small"
            );
            let m = pair.root();
            for c in &f.coefficients()[..3] {
                assert!(
                    c.magnitude().mul(&BigUint::from_u64(2)) <= *m,
                    "digit above m/2"
                );
            }
        }
    }

    #[test]
    fn the_closed_form_disagrees_where_the_lifting_matters() {
        // Some prime must separate the lift from `n_p·p/(p²−1)`, or the
        // lifting is untested.
        let mut disagreements = 0;
        for text in [
            "7737210821380255499",
            "2653376516633118474876000170573281",
            "49650422165633017980590555563",
            "4717667566900257571873864135051292273115474120443",
        ] {
            let pair = setup(text);
            let f = pair.algebraic();
            for prime in rump::number_theory::primes_below(CONFIG.search.alpha_bound) {
                let modulus = i128::from(prime);
                let reduced = reduce_mod(f, modulus);
                let roots = (0..modulus)
                    .filter(|x| evaluate_mod(&reduced, *x, modulus) == 0)
                    .count() as f64;
                let p = prime as f64;
                let closed = roots * p / (p * p - 1.0);
                if (expected_valuation(f, prime) - closed).abs() > 1e-9 {
                    disagreements += 1;
                }
            }
        }
        assert!(
            disagreements > 0,
            "the lifted valuation never differs from the closed form on any of \
             these polynomials, so nothing here tests the lifting"
        );
    }

    fn parse(text: &str) -> BigUint {
        text.parse().expect("decimal digits")
    }

    #[test]
    fn selection_returns_a_monic_irreducible_setup() {
        for text in [
            "7737210821380255499",
            "49650422165633017980590555563",
            "2653376516633118474876000170573281",
        ] {
            let n = parse(text);
            let Some(setup) = select(&n, crate::Parallelism::Available) else {
                panic!("{text}: no polynomial selected");
            };
            assert!(setup.is_monic(), "{text}");
            assert_eq!(
                setup
                    .algebraic()
                    .evaluate(&BigInt::from_biguint(setup.root().clone())),
                BigInt::from_biguint(n.clone()),
                "{text}: f(m) ≠ n"
            );
            // Odd degree: the pairs chosen at these sizes are cubics and
            // quintics; the square root takes either parity.
            assert_eq!(setup.degree() % 2, 1, "{text}: even degree");
        }
    }

    #[test]
    fn tiny_inputs_are_declined_rather_than_mangled() {
        for small in [0u64, 1, 2, 3, 100, 999] {
            let n = BigUint::from_u64(small);
            if let Some(setup) = for_degree(&n, 3, crate::Parallelism::Available) {
                // Whatever is produced must still be correct.
                assert_eq!(
                    setup
                        .algebraic()
                        .evaluate(&BigInt::from_biguint(setup.root().clone())),
                    BigInt::from_biguint(n.clone())
                );
            }
        }
    }

    #[test]
    fn worth_sieving_rejects_what_the_sieve_cannot_handle() {
        assert!(!is_worth_sieving(&BigUint::from_u64(1_000_003)), "prime");
        assert!(!is_worth_sieving(&parse("1000006000009")), "square");
        assert!(!is_worth_sieving(&BigUint::from_u64(1_000_000)), "even");
        assert!(is_worth_sieving(&parse("7737210821380255499")), "semiprime");
    }
    #[test]
    fn invalid_leading_bounds_are_refused_without_enumerating_them() {
        let n = "4684936175968850309315468074969774863604035090451538518254680952491021"
            .parse()
            .unwrap();
        let overrides = crate::algorithms::number_field_sieve::SieveOverrides {
            search_leading_max: Some(u64::MAX),
            ..Default::default()
        };
        let result = Selection::start(
            &n,
            crate::Parallelism::Available,
            &overrides,
            crate::gnfs::parameters::Parameters::for_digits(70).yardstick(),
            &|| false,
        );
        assert!(matches!(result, Err(why) if why.contains("i64")));
    }

    #[test]
    fn invalid_prime_bounds_are_refused_before_computing_a_block() {
        let n = "4684936175968850309315468074969774863604035090451538518254680952491021"
            .parse()
            .unwrap();
        let overrides = crate::algorithms::number_field_sieve::SieveOverrides {
            search_prime_bound: Some(u64::MAX),
            ..Default::default()
        };
        let result = Selection::start(
            &n,
            crate::Parallelism::Available,
            &overrides,
            crate::gnfs::parameters::Parameters::for_digits(70).yardstick(),
            &|| false,
        );
        assert!(matches!(result, Err(why) if why.contains("2³¹")));
    }

    #[test]
    fn explicit_search_settings_are_checked_as_given() {
        let n = "4684936175968850309315468074969774863604035090451538518254680952491021"
            .parse()
            .unwrap();
        let overrides = crate::algorithms::number_field_sieve::SieveOverrides {
            search_degree: Some(3),
            search_leading_min: Some(0),
            search_leading_max: Some(0),
            search_leading_step: Some(1),
            search_prime_bound: Some(3),
            search_special_first: Some(1),
            search_special_primes: Some(1),
            ..Default::default()
        };
        let mut selection = Selection::start(
            &n,
            crate::Parallelism::Available,
            &overrides,
            crate::gnfs::parameters::Parameters::for_digits(70).yardstick(),
            &|| false,
        )
        .expect("explicit block replaces the empty default block")
        .expect("input reaches the search band");
        assert_eq!(selection.degrees.len(), 1);
        let parameters = selection.degrees[0].0;
        assert_eq!(parameters.degree, 3);
        assert_eq!(parameters.special_first, 1);
        assert_eq!(parameters.special_primes, 1);
        assert!(selection
            .extend(0, crate::Parallelism::Available, &|| false)
            .is_err());
        assert_eq!(selection.degrees[0].0.special_first, 1);
        assert_eq!(selection.degrees[0].0.special_primes, 1);
        assert_eq!(selection.degrees[0].1.len(), 1);
        selection
            .extend(1, crate::Parallelism::Available, &|| false)
            .expect("retry after refused block");
        assert_eq!(selection.degrees[0].0.special_first, 2);
        assert_eq!(selection.degrees[0].1.len(), 2);
    }
}
