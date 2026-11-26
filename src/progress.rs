//! Watching a run while it works, keeping what it has made, and calling it
//! off.
//!
//! Both sieves spend nearly all their time in one loop over batches (of
//! special-`q` lattices or of polynomials). Milestones report a run's
//! progress while that loop is still going. The number field sieve also
//! hands over its matrix or its dependencies, and it asks between rounds
//! whether it is still wanted, so that a run no longer needed stops.
//!
//! The observer is a parameter, not a field of the options in
//! [`crate::algorithms`], which stay plain copyable data. It is taken by
//! [`crate::factor_run_with`], [`crate::factor_run_with_rng`], and the two
//! sieves' `_with` entry points; [`crate::factor()`] and the other plain
//! entry points observe nothing.
//!
//! A milestone is a small value (counts and sizes, no references into the
//! run), reported on the coordinating thread, so an observer adds no
//! synchronisation to the sieve workers.

/// Which algorithm is reporting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    /// The multiple-polynomial quadratic sieve.
    QuadraticSieve,
    /// The general number field sieve.
    NumberFieldSieve,
}

/// One fact about a run in flight.
///
/// The sieving variants report progress against the same targets their
/// stopping rules read.
#[derive(Clone, Debug, PartialEq)]
pub enum Milestone {
    /// The number field sieve committed to its polynomial.
    PolynomialChosen {
        /// The degree of the algebraic polynomial.
        degree: usize,
        /// The skew, as a float.
        skew: f64,
        /// The pair in CADO-NFS's polynomial file format, so a run can be
        /// reproduced on it.
        pair: String,
        /// The selector's quality proxy: mean log norm plus `α`, in nats,
        /// lower is better.
        score: f64,
        /// Murphy's `E` over the run's own geometry.
        murphy_e: f64,
    },
    /// A sieve attempt began at one rung of the widening ladder.
    AttemptStarted {
        /// This attempt, counted from one.
        attempt: usize,
        /// The rungs the ladder has in total.
        of: usize,
    },
    /// The configuration a sieve attempt runs under, in the terms a probe
    /// is reported in, so that a projection and the run it projects can be
    /// matched from a trace.
    ParametersTaken {
        /// `i` runs over `[−region, region)`.
        region: i64,
        /// `j` runs over `1..=rows`.
        rows: i64,
        /// The rational base bound.
        rational_bound: u64,
        /// The algebraic base bound.
        algebraic_bound: u64,
        /// The large-prime caps, rational and algebraic; zero for none.
        caps: (u64, u64),
        /// The leftover product admitted past one cap, in bits; zero for
        /// one large prime a side.
        pair_bits: u8,
        /// The first special `q`.
        first_q: u64,
        /// The workers the attempt sieves with.
        workers: usize,
        /// Where the plan came from: its pair given, raced or searched,
        /// and its parameters named, raced, sampled or widened.
        provenance: String,
    },
    /// One sieve configuration sampled on a few special `q`, with the
    /// sieving time to its relation target that the sample projects.
    ParametersProbed {
        /// `i` runs over `[−region, region)`.
        region: i64,
        /// `j` runs over `1..=rows`.
        rows: i64,
        /// The rational base bound.
        rational_bound: u64,
        /// The algebraic base bound.
        algebraic_bound: u64,
        /// The large-prime caps, rational and algebraic; zero for none.
        caps: (u64, u64),
        /// The leftover product admitted past one cap, in bits; zero for
        /// one large prime a side.
        pair_bits: u8,
        /// The first special `q`.
        first_q: u64,
        /// The relations the run is projected to need.
        target: f64,
        /// The columns their survivors cover: the bases', the shared large
        /// primes' and the special `q`'s, the matrix filtering starts from.
        columns: f64,
        /// Relations the last sample found that no earlier lattice had,
        /// or, with several places sampled, their mean a `q`.
        relations: usize,
        /// CPU seconds of that sample, the process's user seconds over it;
        /// or the mean a `q` likewise. The estimate rests on the ratio of
        /// the two.
        seconds: f64,
        /// CPU seconds of sieving projected to the configuration's
        /// relation target.
        estimate: f64,
    },
    /// The polynomial search was asked whether to go on: what its
    /// candidates' tail says a further block would save of the sieve.
    SearchPriced {
        /// CPU seconds the search has cost, the process's user seconds.
        spent: f64,
        /// CPU seconds of the sieve under the pool's best pair, where
        /// the answer turned on it.
        sieve: Option<f64>,
        /// The special primes of the block to take next, or none where
        /// no block is expected to save what it costs.
        block: Option<usize>,
    },
    /// One polynomial-pair finalist was sieved on a sample of special `q`
    /// before the pair was chosen.
    FinalistSieved {
        /// Which finalist, from one.
        finalist: usize,
        /// How many finalists there are.
        of: usize,
        /// The race's round this report completes, from one.
        round: usize,
        /// The finalist's proxy score, in nats.
        score: f64,
        /// The finalist's Murphy `E`.
        murphy_e: f64,
        /// Relations the finalist's samples have found so far.
        relations: usize,
        /// CPU seconds the finalist's samples have taken so far, its bases
        /// excluded: its part of the process's user seconds over each round.
        seconds: f64,
        /// Distinct relations the run would need by the finalist's own last
        /// round: its mix of large primes, its yield a `q`, its base's
        /// columns. Projected by the round's raw yield, a relation found
        /// again counted as found.
        need: f64,
        /// The columns that need covers: the base's and the large primes'.
        columns: f64,
        /// CPU seconds of sieving to that need, at the last round's a
        /// lattice.
        sieve_seconds: f64,
    },
    /// The number field sieve merged a batch of special-`q` lattices.
    LatticesSieved {
        /// Relations held so far.
        relations: usize,
        /// Relations that would over-determine the matrix now; it grows as
        /// lattices add columns.
        target: usize,
        /// Special `q` drawn so far.
        spent: usize,
        /// The most special `q` this attempt may draw.
        budget: usize,
    },
    /// The quadratic sieve finished a batch of polynomials.
    PolynomialsSieved {
        /// Relations held so far.
        relations: usize,
        /// Relations that over-determine the matrix.
        target: usize,
        /// Polynomials sieved so far.
        polynomials: usize,
    },
    /// Relations collected elsewhere were read in place of sieving.
    RelationsImported {
        /// Relations the bases placed.
        relations: usize,
        /// Lines that would not read, which are dropped.
        unreadable: usize,
    },
    /// Of the relations read, those placed for the matrix. The rest each
    /// hold a column no other relation holds, or are surplus removed in
    /// whole cliques, and are not placed.
    RelationsSurviving {
        /// Relations that survive.
        relations: usize,
        /// Relations read.
        of: usize,
    },
    /// The filtered matrix came up short, and the run is gathering the
    /// difference at the same parameters rather than widening.
    ShortfallTopUp {
        /// Rows the filtered matrix held.
        rows: usize,
        /// Columns it still touched — the number the rows must exceed.
        columns: usize,
    },
    /// A harvest given to gather, against the relations a matrix needs by
    /// the forecast from a block of its own middle; see `NEED_SAMPLE_LINES`.
    HarvestForecast {
        /// Relations given.
        relations: usize,
        /// The distinct relations among them, estimated.
        distinct: f64,
        /// The relations the forecast says a matrix needs.
        forecast: f64,
    },
    /// Special `q` finished past the round the harvest stopped at, sieved
    /// or refused, their time counted and their relations dropped.
    SpecialQDropped {
        /// How many.
        special_q: usize,
    },
    /// A file of the harvest could not be read, and the run gathers nothing.
    HarvestUnreadable {
        /// What the reading reported.
        reason: String,
    },
    /// A stage's stated peak in bytes was admitted against the memory
    /// allowance, with what was charged already, before its work.
    MemoryAdmitted {
        /// The stage.
        stage: &'static str,
        /// The bytes it stated.
        stated: u64,
        /// The allowance.
        allowance: u64,
        /// The bytes charged before it.
        charged: u64,
    },
    /// A stage stated its peak and ran unadmitted, there being no
    /// allowance: neither an expert's nor the system's figure.
    MemoryUnadmitted {
        /// The stage.
        stage: &'static str,
        /// The bytes it stated.
        stated: u64,
    },
    /// A stage's stated peak passed the memory allowance, and the run
    /// stops before the work.
    MemoryRefused {
        /// The stage.
        stage: &'static str,
        /// The refusal: the bytes needed, charged and allowed.
        refused: String,
    },
    /// The run on this number could not go on, and the number stays
    /// unresolved.
    RunFailed {
        /// What stopped it.
        reason: String,
    },
    /// The work directory refused this number before any method saw it:
    /// it holds a run the protocol does not take up for it, or a record it
    /// cannot read. The number stays unresolved.
    WorkRefused {
        /// Why.
        reason: String,
    },
    /// A kept dependency's file could not be read as pairs when its turn
    /// came, and it is passed over.
    DependencyUnreadable {
        /// Which, counted from one.
        dependency: usize,
        /// What the reading reported.
        reason: String,
    },
    /// A dependency gave no congruence, and is passed over: not a square,
    /// or what the square root could not settle.
    DependencyDeclined {
        /// Which, counted from one.
        dependency: usize,
        /// Why, as the square root says it.
        reason: String,
    },
    /// The parity matrix is assembled and pruned.
    MatrixBuilt {
        /// Rows: relations that survived pruning.
        rows: usize,
        /// Columns: primes and per-`q` columns still in play.
        columns: usize,
        /// Set entries.
        nonzeros: usize,
    },
    /// Linear algebra produced dependencies worth trying.
    DependenciesFound {
        /// How many independent dependencies came back.
        count: usize,
    },
    /// Dependencies kept from an earlier run were read, to be tried before
    /// any matrix is built.
    DependenciesImported {
        /// How many.
        dependencies: usize,
    },
    /// A batch of algebraic square roots began.
    SquareRootStarted {
        /// The first dependency of the batch, counted from one.
        dependency: usize,
        /// Dependencies available in total.
        of: usize,
    },
}

/// Where milestones are sent, and work worth keeping.
///
/// Implemented by any `Fn(Algorithm, Milestone) + Sync` closure, so a caller
/// writes `|algorithm, milestone| …` and never names the trait; a closure
/// keeps nothing. [`Silent`] is the observer for callers who are not
/// watching.
pub trait Observer: Sync {
    /// Receive one milestone. Called on the run's coordinating thread, so a
    /// slow body slows the run.
    fn observe(&self, algorithm: Algorithm, milestone: Milestone);

    /// The run coordinator's current journal state, or a saved answer being
    /// reused. Called after a poll; observers may throttle reports before
    /// formatting them. The default does nothing.
    fn observe_run(&self, _run: &crate::run::state::Run) {}

    /// Receive one dependency the number field sieve's linear algebra found,
    /// as the pairs `(a, b)` of its relations; `index` counts from zero in
    /// the order the run tries them. A later run given the relations and
    /// [`NumberFieldSieveOptions::dependencies`](crate::algorithms::number_field_sieve::NumberFieldSieveOptions::dependencies)
    /// goes to the square root without building a matrix.
    ///
    /// Called on the coordinating thread, once for each dependency, before
    /// the first square root. The pairs are of the dependency the square
    /// root takes. Expansion for this call begins only when the observer
    /// reads the first pair; ignoring the iterator does no expansion. It is
    /// expanded again for the square root when its turn comes, so that no
    /// more expansions are held than roots are taken at once; the default
    /// takes none.
    fn keep_dependency(&self, _index: usize, _pairs: &mut dyn Iterator<Item = (i128, i128)>) {}

    /// Every dependency of the batch has been given to [`Self::keep_dependency`]:
    /// `count` of them, in order from zero. Called once, after the last and
    /// before the first square root, so that a keeper can publish the batch
    /// as whole; a batch without this call was cut short. The default does
    /// nothing.
    fn dependencies_kept(&self, _count: usize) {}

    /// The filtered matrix handed over for a solve elsewhere: `rows` gives
    /// each row's original relations, `pairs` each relation's pair, in the
    /// order of those indices, so that the dependencies expand later with
    /// no filtering and no relations read again. `true`: this run's part
    /// is done, and it stops here; `false`, the default, and it goes on.
    fn hand_off(
        &self,
        _matrix: &rump::gf2::SparseMatrix,
        _rows: &mut dyn Iterator<Item = &[usize]>,
        _pairs: &mut dyn Iterator<Item = (i128, i128)>,
    ) -> bool {
        false
    }

    /// Whether the run is no longer wanted: its answer has been found
    /// elsewhere, or nobody waits for it. A run called off stops and reports
    /// no divisor.
    ///
    /// Asked from the run's threads between rounds of sieving, between the
    /// stages that follow and inside the square root, so a run stops within
    /// a round of being called off; the linear algebra is not interrupted.
    /// The default never calls a run off.
    fn called_off(&self) -> bool {
        false
    }
}

/// Only the call-off of the run an observer watches: for work done on
/// the run's behalf whose milestones are not the run's, a sample sieved
/// to choose the plan, which still stops when the run is called off.
#[derive(Clone, Copy)]
pub struct CallOff<'a>(pub &'a dyn Observer);

impl Observer for CallOff<'_> {
    fn observe(&self, _: Algorithm, _: Milestone) {}

    fn called_off(&self) -> bool {
        self.0.called_off()
    }
}

/// Discards every milestone.
#[derive(Clone, Copy, Debug, Default)]
pub struct Silent;

impl Observer for Silent {
    fn observe(&self, _: Algorithm, _: Milestone) {}
}

impl<F: Fn(Algorithm, Milestone) + Sync> Observer for F {
    fn observe(&self, algorithm: Algorithm, milestone: Milestone) {
        self(algorithm, milestone);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn a_closure_is_an_observer_without_naming_the_trait() {
        let seen = Mutex::new(Vec::new());
        let observer = |algorithm, milestone| {
            seen.lock()
                .expect("no panics hold this lock")
                .push((algorithm, milestone));
        };
        observer.observe(
            Algorithm::NumberFieldSieve,
            Milestone::AttemptStarted { attempt: 1, of: 5 },
        );
        assert_eq!(
            seen.into_inner().expect("no panics held this lock"),
            vec![(
                Algorithm::NumberFieldSieve,
                Milestone::AttemptStarted { attempt: 1, of: 5 }
            )]
        );
    }
}
