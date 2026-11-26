//! What the quadratic sieve reports: relations, and the census of a run.
//!
//! These types carry the sieve's contract: the sweep in
//! [`super::relation_sieve`] may lose smooth values but never invent one, and
//! [`super::confirmation`] decides exactly which reports are relations.

use super::polynomial_family::Polynomial;

/// Whether a run reads the clock.
///
/// The counters are cheap and always on. The timers read the clock four
/// times a block, about 3% of a run, so [`crate::quadratic_sieve`] leaves
/// them off and `collect_timings` on
/// [`crate::algorithms::quadratic_sieve::QuadraticSieveOptions`] turns them on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clock {
    /// Read the clock per block; fill the two timing fields.
    On,
    /// Leave the timing fields zero.
    Off,
}

/// A value `a·g(x)` factored over the base, with at most one prime of `g(x)`
/// left over.
#[derive(Clone, Debug)]
pub struct Relation {
    /// Where it was found.
    pub x: i64,
    /// Which polynomial found it, as an index into the run's list: `x` alone
    /// determines neither side of the congruence.
    pub polynomial: usize,
    /// Whether `g(x)` was negative: the matrix's sign column, treating −1 as
    /// a prime in the base (Pomerance, *A Tale of Two Sieves*, Notices AMS 43
    /// (1996)).
    pub negative: bool,
    /// `(factor base index, exponent)` of `|a·g(x)|` apart from the large
    /// prime, ascending by index, exponents non-zero; the primes of `a` are
    /// included. Exact, not reduced modulo two: the square root at the end
    /// needs the true exponents.
    pub factors: Vec<(u32, u32)>,
    /// The prime left over once the base is divided out, or one when nothing
    /// is: `|a·g(x)| = large_prime · ∏ pᵢ^eᵢ`. Otherwise a prime above the base
    /// bound and at most the run's cap. Such a partial relation has no column;
    /// two with the same prime multiply to a relation in which it is a square
    /// (see [`super::large_prime`]).
    pub large_prime: u64,
}

impl Relation {
    /// Whether the value was smooth over the base with nothing left over.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.large_prime == 1
    }

    /// The matrix columns where the exponent vector is odd, ascending: column
    /// zero is the sign, column `j + 1` is factor base prime `j`.
    #[must_use]
    pub fn odd_columns(&self) -> Vec<u32> {
        let sign = self.negative.then_some(0);
        let primes = self
            .factors
            .iter()
            .filter(|&&(_, exponent)| exponent % 2 == 1)
            .map(|&(index, _)| index + 1);
        sign.into_iter().chain(primes).collect()
    }
}

/// What a run of the sieve spent and found, by gate.
///
/// Exact counts of one run, but not repeatable above one worker: the run stops
/// on a batch boundary that depends on scheduling, so compare medians.
///
/// Nothing here counts inside the sieve's write loop: writes are settled once
/// per residue class per block, and everything else per block, position,
/// polynomial, or report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuadraticSieveStats {
    /// Polynomials drawn from the supply and sieved.
    pub polynomials: u64,
    /// Members of a family drawn and not built: a `C` that was no integer
    /// or a root past its word, which a correct family never has, so a
    /// count above zero is a defect of the family's construction, not a
    /// supply that ran out.
    pub unbuildable: u64,
    /// Positions swept, summed over polynomials.
    pub positions: u64,
    /// Log additions performed.
    pub writes: u64,
    /// Log additions not performed, because the modulus was below the floor.
    pub writes_skipped: u64,
    /// Positions that cleared the bar and were handed to confirmation.
    pub reports: u64,
    /// Reports that turned out to be smooth.
    pub confirmed: u64,
    /// Reports that were smooth but for one prime above the base bound and
    /// within the large-prime cap: partial relations.
    pub partials: u64,
    /// Nanoseconds spent walking residue classes and adding logs, and nothing
    /// else. Zero unless `collect_timings` was set.
    pub sieving_nanos: u64,
    /// Nanoseconds spent selecting and confirming: comparing every position in
    /// the block against the bar, then evaluating and dividing the ones that
    /// cleared it. Timed per block and per polynomial, never per report.
    ///
    /// The scan is a cost per position and confirmation a cost per report, so
    /// a share computed from this charges some fixed cost to the variable one.
    /// Zero unless `collect_timings` was set.
    ///
    /// A second cutoff on the residue after the skipped small primes is not
    /// used: it discarded most doomed reports but bought no wall-clock time.
    pub confirming_nanos: u64,
}

impl QuadraticSieveStats {
    /// Folds another set of statistics into this one.
    pub(crate) fn absorb(&mut self, other: Self) {
        self.polynomials += other.polynomials;
        self.unbuildable += other.unbuildable;
        self.positions += other.positions;
        self.writes += other.writes;
        self.writes_skipped += other.writes_skipped;
        self.reports += other.reports;
        self.confirmed += other.confirmed;
        self.partials += other.partials;
        self.sieving_nanos += other.sieving_nanos;
        self.confirming_nanos += other.confirming_nanos;
    }
}

/// What one call to [`super::relation_sieve::collect`] produced.
#[derive(Debug)]
pub struct RelationBatch {
    /// The relations, in polynomial-then-`x` order.
    pub relations: Vec<Relation>,
    /// The polynomials drawn, indexed by [`Relation::polynomial`].
    pub polynomials: Vec<Polynomial>,
    /// What it cost.
    pub census: QuadraticSieveStats,
}
