//! Options, results, and statistics for the individual algorithms.
//!
//! The one-divisor entry points at the crate root choose every default. The
//! `_with` forms take an options struct from here and return a run struct, so
//! a new option is a new field rather than a new function.
//!
//! Options carry policy a caller owns, such as how much of the machine to use
//! and whether to collect timings. Randomness is passed directly to the
//! functions that consume it. Sieve tuning is the crate's decision; the
//! number field sieve exposes it only as overrides for measurement.

/// Tuning and results for [`crate::quadratic_sieve`].
pub mod quadratic_sieve {
    use crate::Parallelism;
    use rump::BigUint;

    pub use crate::qs::relation::QuadraticSieveStats;

    /// What a caller may choose about a quadratic sieve run.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct QuadraticSieveOptions {
        /// How much of the machine the run may use.
        pub parallelism: Parallelism,
        /// Whether the two timing fields of [`QuadraticSieveStats`] are filled.
        ///
        /// Off by default: reading the clock per block measurably slows a run.
        /// The structural counts are gathered either way.
        pub collect_timings: bool,
    }

    /// What a quadratic sieve run produced.
    #[derive(Clone, Debug, Default)]
    pub struct QuadraticSieveRun {
        /// A proper divisor of `n`, or `None` if the run found none.
        ///
        /// Not necessarily prime.
        pub divisor: Option<BigUint>,
        /// What the run spent and found, by gate.
        pub statistics: QuadraticSieveStats,
    }
}

/// Tuning and results for [`crate::number_field_sieve`].
pub mod number_field_sieve {
    use std::path::PathBuf;

    use crate::Parallelism;
    use rump::BigUint;

    pub use crate::gnfs::{PairError, PlanRefused, PolynomialPair};

    /// What a caller may choose about a number field sieve run.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct NumberFieldSieveOptions {
        /// How much of the machine the run may use.
        ///
        /// Collection consumes results in `q` order. Worker count can still
        /// affect batch sizes and measured parameter selection.
        pub parallelism: Parallelism,
        /// A sample-sieve cap on special `q`, for parameter measurement.
        ///
        /// `Some(k)` requests a bounded sample in one attempt. The supplier
        /// includes all roots of its final prime, so the lattice count can
        /// exceed `k`. `None` requests an ordinary complete run.
        pub sample_q: Option<usize>,
        /// Parameter overrides for measurement, each `None` by default.
        pub overrides: SieveOverrides,
        /// A polynomial pair to run on instead of selecting one, such as the
        /// pair another implementation chose. `None` selects.
        pub polynomial: Option<PolynomialPair>,
        /// Pairs to choose among in place of searching, when `polynomial` is
        /// `None`: the finalists of a search split across machines
        /// ([`crate::number_field_sieve_finalists`]), raced here once. More
        /// than the race takes are cut to the best by `E` first. Empty
        /// searches.
        pub candidates: Vec<PolynomialPair>,
        /// Stop and report a shortfall if the supplied relations are
        /// insufficient, rather than collecting more locally.
        pub gather_only: bool,
        /// With `dependencies` given, take their square roots and nothing
        /// after: a run whose roots all fail reports no divisor rather than
        /// solving a matrix of its own. For a machine given one lane of a
        /// batch another machine keeps.
        pub roots_only: bool,
        /// Relations already collected, one per line, in the text of
        /// [`crate::number_field_sieve_collect`].
        ///
        /// Imported relations are mapped to this run's bases; unmappable
        /// lines are counted and skipped. Unless `gather_only` is set, a
        /// shortfall can trigger further sieving.
        pub relation_lines: Vec<String>,
        /// The seed of the samples a forecast draws from a harvest
        /// ([`crate::number_field_sieve_forecast`], and the gather's own
        /// forecast before it reads the harvest whole). A run gives its
        /// identity and the attempt's number folded to a word, so that an
        /// attempt's forecast is made again as it was made. `None` where
        /// no run gives one: the library's fixed seed is then the seed, as
        /// it is rho's, so that the same input is forecast the same way.
        pub forecast_seed: Option<u64>,
        /// Files of such lines, read after `relation_lines` in the order
        /// given, a batch of files at a time and never held whole: shares
        /// named by their `q` ranges, in name order, keep the first of each
        /// pair by `q`.
        pub relation_files: Vec<std::path::PathBuf>,
        /// The memory allowance the filtering is admitted against, or
        /// `None` to run unadmitted and say so.
        pub memory: Option<std::sync::Arc<crate::run::memory::Memory>>,
        /// Dependencies an earlier run found, each the pairs `(a, b)` of its
        /// relations, as
        /// [`Observer::keep_dependency`](crate::progress::Observer::keep_dependency)
        /// hands them over, in hand or in a file read when its turn comes.
        ///
        /// They are tried, in order, before any matrix is built, and the
        /// matrix is built only if none splits `n`. The pairs are all a
        /// root needs; a set of pairs that is no dependency costs a square
        /// root at most and cannot give a wrong divisor: what is returned
        /// divides `n`.
        pub dependencies: Vec<KeptDependency>,
    }

    /// A kept dependency: its pairs, or the file that holds them, a pair a
    /// line as `a,b`, read when the dependency's turn comes rather than all
    /// of a batch before the first — a lane of roots stops at the first
    /// that splits the number, two on average.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum KeptDependency {
        /// The pairs themselves.
        Pairs(Vec<(i128, i128)>),
        /// A file of pairs.
        File(PathBuf),
    }

    impl KeptDependency {
        /// The dependency's pairs, read if they are in a file; the reason
        /// when the file cannot be read or is not pairs.
        pub fn pairs(&self) -> Result<Vec<(i128, i128)>, String> {
            match self {
                Self::Pairs(pairs) => Ok(pairs.clone()),
                Self::File(path) => {
                    let text = std::fs::read_to_string(path)
                        .map_err(|error| format!("could not read `{}`: {error}", path.display()))?;
                    text.lines()
                        .map(|line| {
                            let (a, b) = line.split_once(',')?;
                            Some((a.parse().ok()?, b.parse().ok()?))
                        })
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| format!("`{}` is not pairs `a,b`", path.display()))
                }
            }
        }
    }

    /// What every share of a distributed collection is told: the pair to
    /// sieve and the parameters to sieve it at, chosen once.
    #[derive(Clone, Debug, PartialEq)]
    pub struct SievePlan {
        /// The pair every share sieves.
        pub pair: PolynomialPair,
        /// The rational smoothness bound.
        pub rational_bound: u64,
        /// The algebraic smoothness bound.
        pub algebraic_bound: u64,
        /// The half-width of a lattice's region.
        pub region: i64,
        /// Its rows: `j` runs over `1..=rows`.
        pub rows: i64,
        /// The first special `q` worth sieving, where the first share begins.
        pub q_lower: u64,
        /// The rational large-prime cap; at or under the bound, no window.
        pub rational_cap: u64,
        /// The algebraic cap; at or under the bound, no window.
        pub algebraic_cap: u64,
        /// The leftover product admitted past one cap, in bits, on both
        /// sides: zero admits one large prime a side.
        pub pair_bits: u8,
        /// Bits of slack below each sieve threshold.
        pub tolerance: u8,
        /// Primes below this are not sieved with.
        pub floor: u64,
        /// The column weight up to which filtering plans an elimination.
        pub merge_bound: usize,
    }

    /// One machine's share of a distributed collection.
    ///
    /// The collection protocol expects each worker to use the polynomial
    /// and parameters selected by the coordinator's [`SievePlan`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct QRange {
        /// The first special `q` this share sieves.
        pub from: u64,
        /// The first special `q` it leaves to the next share.
        pub through: u64,
    }

    /// Sieve parameters an experiment may set in place of the size
    /// schedule's, each `None` meaning "take the schedule's value".
    ///
    /// Unspecified values use the normal selection policy, which can include
    /// measured parameter probes. Overrides support experiments without
    /// rebuilding.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct SieveOverrides {
        /// Rational factor-base bound.
        pub rational_bound: Option<u64>,
        /// Algebraic factor-base bound.
        pub algebraic_bound: Option<u64>,
        /// Half-width of the sieve region in `i`; `j` runs to the same
        /// bound unless [`Self::rows`] says otherwise.
        pub region_bound: Option<i64>,
        /// Rows of the sieve region: `j` runs over `1..=rows`.
        pub rows: Option<i64>,
        /// Lowest special `q` drawn. Lattice coordinates scale as `√q`, so a
        /// degree-`d` algebraic norm with `q` divided out scales as
        /// `q^(d/2−1)`, and the best start must be measured.
        pub q_lower: Option<u64>,
        /// Large-prime cap on the algebraic side; at or under the bound
        /// disables the variation.
        pub algebraic_cap: Option<u64>,
        /// Large-prime cap on the rational side; at or under the bound
        /// disables the variation.
        pub rational_cap: Option<u64>,
        /// Bits of leftover product past one cap admitted on each side: two
        /// leftover primes whose product is at most the cap times
        /// `2^pair_bits` are kept.
        pub pair_bits: Option<u8>,
        /// Polynomial search breadth (from sixty digits): the largest
        /// leading coefficient tried.
        pub search_leading_max: Option<u64>,
        /// Polynomial search breadth: the smallest leading coefficient
        /// tried, for a study of the range in bins.
        pub search_leading_min: Option<u64>,
        /// Polynomial search breadth: the step between leading
        /// coefficients, in place of the schedule's.
        pub search_leading_step: Option<u64>,
        /// Polynomial search: how many raw candidates are size-optimised.
        pub search_keep: Option<usize>,
        /// Polynomial search: how many optimised candidates are root-sieved.
        pub search_root_optimize: Option<usize>,
        /// Polynomial search: the auxiliary primes lie in `[P, 2P]`.
        pub search_prime_bound: Option<u64>,
        /// Polynomial search: special primes for Kleinjung's second
        /// algorithm; nought is his first.
        pub search_special_primes: Option<usize>,
        /// Polynomial search: how many of the primes past the band are
        /// passed over before the special primes are taken, for a block
        /// of a search made in rounds.
        pub search_special_first: Option<usize>,
        /// Polynomial search: the algebraic degree, in place of the
        /// schedule's choice by size.
        pub search_degree: Option<usize>,
        /// Bits of slack below each sieve bar (both sides), in place of the
        /// schedule's.
        pub tolerance: Option<u8>,
        /// Primes below this are not sieved with, in place of the
        /// schedule's floor.
        pub floor: Option<u64>,
        /// The column weight up to which filtering will plan an
        /// elimination, in place of the schedule's. Whether a column is
        /// eliminated depends on the fill it would cause.
        pub merge_bound: Option<usize>,
        /// Square roots taken at once, in place of the schedule's by the
        /// workers. They share the workers between them.
        pub roots: Option<usize>,
        /// The solver for the filtered matrix, in place of Lanczos.
        pub solver: Option<Solver>,
    }

    /// How the dependencies of the filtered matrix are found.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Solver {
        /// Block Lanczos: the fewest products by the matrix, each made of
        /// the last, on one host.
        Lanczos,
        /// Block Wiedemann: half as many products again, in sequences that
        /// do not depend on one another. On one host, and holding more
        /// than Lanczos does, as yet.
        Wiedemann,
    }

    /// What a number field sieve run produced.
    ///
    /// A struct with `Default`: a caller that builds one by
    /// `..Default::default()` survives a field added, and one that writes
    /// every field does not.
    #[derive(Clone, Debug, Default)]
    pub struct NumberFieldSieveRun {
        /// A proper divisor of `n`, or `None` if the run found none.
        pub divisor: Option<BigUint>,
    }
}
