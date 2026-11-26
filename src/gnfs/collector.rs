//! A machine's sieve for the ranges of a distributed collection.

use super::attempt::sieve_setup;
use super::config::CONFIG;
use super::parameters::Parameters;
use super::polynomial_pair::PolynomialPair;
use super::{
    factor_bases, lattice_geometry, lattice_sieve, relation_collection, relation_io, special_q,
};
use super::{sieve_workers, workers_for};
use crate::algorithms::number_field_sieve::{NumberFieldSieveOptions, QRange};
use crate::progress;
use crate::run::memory::Reservation;
use crate::Parallelism;
use rump::BigUint;

/// A machine's sieve for the shares of a collection, kept from one range to
/// the next: the bases and the workers' scratches are built once, since
/// built and freed for each range the scratches are faulted in and
/// unmapped each time, a large part of a short range.
///
/// The collector selects no pair and chooses no parameters. Both must be
/// the same on every machine or the shares will not describe one matrix,
/// so the coordinator chooses them once and names them to each share with
/// `polynomial` and the overrides.
pub struct Collector {
    pair: PolynomialPair,
    bases: factor_bases::Bases,
    plan: relation_collection::LatticeSievePlan,
    /// The workers the memory admits a scratch for, and their charge,
    /// held for as long as the scratches are.
    workers: Parallelism,
    scratches: Vec<lattice_sieve::Scratch>,
    // Fields drop in declaration order: free the scratches before their charge.
    #[allow(dead_code)]
    held: Option<Reservation>,
}

impl Collector {
    /// The collector for the pair and parameters `options` name, its
    /// workers admitted against the memory the options carry.
    ///
    /// # Errors
    ///
    /// The options name no pair that holds for `n`, or one whose skew
    /// cannot be represented, so there is nothing to sieve; or the memory
    /// holds no worker's scratch.
    pub fn new(n: &BigUint, options: &NumberFieldSieveOptions) -> Result<Self, String> {
        let pair = options
            .polynomial
            .clone()
            .filter(|pair| pair.holds_for(n))
            .ok_or("the pair does not hold for the number")?;
        let workers = workers_for(n, options.parallelism);
        let skew = lattice_geometry::exact_skew(&pair)
            .map_err(|_| "the pair's skew cannot be represented")?;
        let (bases, plan) =
            sieve_setup(&pair, &skew, Parameters::of(n, options.overrides), workers);
        let (workers, held) = sieve_workers(
            &bases,
            plan.region,
            workers,
            options.memory.as_ref(),
            &progress::Silent,
        )?;
        Ok(Self {
            pair,
            bases,
            plan,
            workers,
            scratches: Vec::new(),
            held,
        })
    }

    /// The special `q` of `range`, every one however many relations they
    /// make: the share's size is its range, and the coordinator decides
    /// when enough shares are in. The `q` are drawn from `range.from` and
    /// stop below `range.through`, so shares that partition a range cover
    /// each special `q` once. A relation can recur across shares, under
    /// another special `q` among its leftovers; the gather removes those.
    pub fn collect(&mut self, range: QRange, observer: &dyn progress::Observer) -> Vec<String> {
        let mut lines = Vec::new();
        self.collect_with(range, observer, |line| {
            lines.push(line.to_owned());
            true
        });
        lines
    }

    /// As [`Self::collect`], each line given to `sink` as it is made and
    /// held no longer. `sink` says whether to go on; the lines given are
    /// counted.
    pub fn collect_with(
        &mut self,
        range: QRange,
        observer: &dyn progress::Observer,
        sink: impl FnMut(&str) -> bool,
    ) -> usize {
        let mut one = One {
            range: Some(range),
            sink,
            given: 0,
        };
        self.collect_shares(&mut one, observer);
        one.given
    }

    /// The shares `shares` gives, one after another without the sieving
    /// threads stopping between them (`relation_collection::sweep_shares`):
    /// each share's lines are given, and the share said finished, as soon
    /// as its last special `q` is sieved, while the threads are already in
    /// the next. The lines of a chunk of relations are made across the
    /// workers (made one after another they are one thread's work) and
    /// given in order, the chunk's lines being all that stand beside the
    /// share's relations.
    pub fn collect_shares(
        &mut self,
        shares: &mut dyn SieveRanges,
        observer: &dyn progress::Observer,
    ) {
        let (pair, bases) = (&self.pair, &self.bases);
        let mut supply = Lines {
            shares,
            bases,
            workers: self.workers,
        };
        relation_collection::sweep_shares(
            pair,
            bases,
            &self.plan,
            self.workers,
            &mut supply,
            |lower, through, wanted| {
                special_q::special_qs_below(pair.algebraic(), bases, lower, through, wanted)
            },
            observer,
            &mut self.scratches,
        );
    }
}

/// The ranges a machine sieves one after another, and where their lines go.
pub trait SieveRanges {
    /// The next range, if one is in hand to go on to; asked as the range
    /// before it runs out of special `q`, and not again after `None`. It
    /// must begin at or above the end of the one before.
    fn next(&mut self) -> Option<QRange>;

    /// A line of the earliest range not yet finished; whether to go on
    /// with that range's lines.
    fn line(&mut self, line: &str) -> bool;

    /// The earliest range not yet finished is: every line of it was given,
    /// or [`Self::line`] said to stop.
    fn finished(&mut self);
}

/// One range, its lines to a sink.
struct One<F> {
    range: Option<QRange>,
    sink: F,
    given: usize,
}

impl<F: FnMut(&str) -> bool> SieveRanges for One<F> {
    fn next(&mut self) -> Option<QRange> {
        self.range.take()
    }

    fn line(&mut self, line: &str) -> bool {
        let more = (self.sink)(line);
        self.given += usize::from(more);
        more
    }

    fn finished(&mut self) {}
}

/// A share's relations made into lines for its [`SieveRanges`].
struct Lines<'a> {
    shares: &'a mut dyn SieveRanges,
    bases: &'a factor_bases::Bases,
    workers: Parallelism,
}

impl relation_collection::Supply for Lines<'_> {
    fn next(&mut self) -> Option<(u64, u64)> {
        self.shares.next().map(|range| (range.from, range.through))
    }

    fn done(&mut self, run: relation_collection::LatticeSieveRun) {
        let chunk = self.workers.count().max(1) * CONFIG.collection.lines_a_worker_a_chunk;
        'lines: for relations in run.relations.chunks(chunk) {
            let lines = self.workers.map_ordered(relations, |_, relation| {
                relation_io::to_line(relation, self.bases)
            });
            for line in &lines {
                if !self.shares.line(line) {
                    break 'lines;
                }
            }
        }
        self.shares.finished();
    }
}
