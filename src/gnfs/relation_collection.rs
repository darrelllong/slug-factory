//! Collecting relations across many `q`-lattices: batching, parallelism, and
//! when to stop.
//!
//! [`rounds`] carries special `q` through the sieving threads a round at a
//! time. [`sweep`] takes every `q` a supply holds; [`collect`] goes until the
//! matrix is over-determined, the budget is spent or more sieving cannot pay.
//! The lattice geometry and the choice of special `q` live elsewhere.

use super::config::CONFIG;
use super::confirmation::{self, Leftovers};
use super::factor_bases::{AlgebraicPrime, Bases};
use super::lattice_geometry::{build, QLatticeError};
use super::lattice_sieve::{sieve_lattices, Candidate, Region, Scratch, STEP_BATCH};
use super::polynomial_pair::PolynomialPair;
use super::relation::Relation;
use super::skew::Skew;
use crate::progress::{Algorithm, Milestone, Observer};
use crate::Parallelism;
use std::collections::{HashSet, VecDeque};
use std::ops::ControlFlow;
mod crew;
mod singleton_count;
use crew::{Crew, Dismissal, Earliest};
use singleton_count::SingletonCount;

/// How a whole lattice-sieve run is parameterised.
#[derive(Clone, Debug)]
pub struct LatticeSievePlan {
    /// The `(i, j)` rectangle sieved for each special `q`.
    ///
    /// Fixed, not derived from a target `(a, b)` box. A reduced basis of a
    /// typical `q`-lattice has both vectors of skewed length about `√q`, so
    /// a point of the rectangle lands at `|a| ≲ (I + J)·√(q·s)` and
    /// `|b| ≲ (I + J)·√(q/s)`: the `(a, b)` extent is a consequence of `q`
    /// and the skew, and solving for it instead overshoots, because the
    /// `j·v` term is not in the target. Not every lattice is typical: a root
    /// of zero at skew one has the basis `(0, 1)`, `(q, 0)`, of lengths `1`
    /// and `q`, and its rectangle reaches `|a| ≲ J·q` and `|b| ≲ I`.
    pub region: Region,
    /// The exact `|a| : |b|` ratio the basis is reduced under.
    ///
    /// Exact, not the `f64` [`super::lattice_geometry::skew_for`] returns:
    /// the caller approximates the float once, before any special `q` is
    /// drawn (see [`super::lattice_geometry::exact_skew`]), so a failed
    /// conversion surfaces there rather than once per lattice.
    pub skew: Skew,
    /// How large a leftover each side may keep — see [`Leftovers`].
    pub leftovers: Leftovers,
}

/// What became of one special `q`.
///
/// A built lattice may find nothing; a refused one carries the reason. The
/// two must not be confused, or refusals read as unproductive lattices.
#[derive(Debug)]
enum LatticeOutcome {
    /// The lattice was built and sieved, and its candidates confirmed by
    /// the thread that swept them. The relations may be empty.
    Built(Vec<Relation>),
    /// The lattice was refused, for this reason.
    Refused(QLatticeError),
}

/// What one call to [`sweep`] or [`collect`] did.
///
/// `attempted` is every special `q` of the rounds merged, and it equals
/// `built + refusals.len()`; the identity is checked in every build before
/// this is returned. [`Milestone::SpecialQDropped`] counts completed special-`q`
/// outcomes in discarded rounds; they are not included in `attempted`.
#[derive(Debug)]
pub struct LatticeSieveRun {
    /// The relations found, merged in special-`q` order.
    pub relations: Vec<Relation>,
    /// Special `q` of the rounds merged.
    pub attempted: usize,
    /// Of those, the ones a lattice was built for.
    pub built: usize,
    /// Of those, the ones refused, with the `q`, its root, and the cause.
    pub refusals: Vec<(u64, u64, QLatticeError)>,
    /// The largest special `q` this run drew.
    ///
    /// A caller that comes up short after filtering resumes above this:
    /// re-sieving the same `q` finds only pairs it already has.
    pub highest_q: u64,
}

impl LatticeSieveRun {
    /// Every attempted special `q` is either built or named.
    ///
    /// Asserted in every build: a violation means a lattice went missing.
    ///
    /// # Panics
    ///
    /// When the identity does not hold.
    fn accounted(self) -> Self {
        assert_eq!(
            self.attempted,
            self.built + self.refusals.len(),
            "a special q was neither built nor named: {} attempted, {} built, {} refused",
            self.attempted,
            self.built,
            self.refusals.len()
        );
        self
    }
}

/// The most special `q` in a round, which is the first round's size: one
/// prepared inversion group (`STEP_BATCH`) per worker, as the crew takes. The
/// worker count is the caller's and unbounded, hence the saturating multiply.
fn round_ceiling(workers: usize) -> usize {
    workers.saturating_mul(STEP_BATCH)
}

/// A harvest or sample's accounting, merged a `q` at a time in `q`
/// order, so what is kept does not depend on scheduling.
pub(super) struct Tally {
    pub(super) relations: Vec<Relation>,
    /// A relation is determined by its pair, so the output is a set. A pair
    /// whose norm two in-base special `q` divide lies on both sublattices,
    /// and a duplicate row would determine nothing.
    seen: HashSet<(i128, i128)>,
    pub(super) attempted: usize,
    built: usize,
    refusals: Vec<(u64, u64, QLatticeError)>,
    pub(super) highest_q: u64,
}

impl Tally {
    /// The harvest `prior` continued: a pair given twice is kept once, the
    /// first, so that what is retained is a set as what is found is, and
    /// nothing is counted twice.
    pub(super) fn starting(prior: Vec<Relation>, q_lower: u64) -> Self {
        let mut seen = HashSet::new();
        let relations: Vec<Relation> = prior
            .into_iter()
            .filter(|relation| seen.insert((relation.a, relation.b)))
            .collect();
        Self {
            seen,
            relations,
            attempted: 0,
            built: 0,
            refusals: Vec::new(),
            highest_q: q_lower,
        }
    }

    /// One `q` accounted, and its new relations kept if `wanted`; those it
    /// added. The supply is ascending in `q`, which is what makes the
    /// retained relations a prefix of it and `highest_q` the frontier of
    /// what was attempted; a `q` below the last is refused here.
    fn take(&mut self, q: &AlgebraicPrime, outcome: LatticeOutcome, wanted: bool) -> &[Relation] {
        assert!(
            q.prime >= self.highest_q,
            "the special q supply went back from {} to {}",
            self.highest_q,
            q.prime
        );
        self.attempted += 1;
        self.highest_q = q.prime;
        let held = self.relations.len();
        match outcome {
            LatticeOutcome::Built(found) => {
                self.built += 1;
                if wanted {
                    let seen = &mut self.seen;
                    self.relations.extend(
                        found
                            .into_iter()
                            .filter(|relation| seen.insert((relation.a, relation.b))),
                    );
                }
            }
            LatticeOutcome::Refused(error) => self.refusals.push((q.prime, q.root, error)),
        }
        &self.relations[held..]
    }

    /// Sweep more special `q` into the same exact-pair tally.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sweep(
        &mut self,
        pair: &PolynomialPair,
        bases: &Bases,
        plan: &LatticeSievePlan,
        q_lower: u64,
        workers: Parallelism,
        draw: impl FnMut(u64, usize) -> Vec<AlgebraicPrime>,
        observer: &dyn Observer,
        scratches: &mut Vec<Scratch>,
    ) {
        let ceiling = round_ceiling(workers.count());
        rounds(
            pair,
            bases,
            plan,
            q_lower,
            workers,
            draw,
            observer,
            scratches,
            |batch, outcomes| {
                for (q, outcome) in batch.iter().zip(outcomes) {
                    self.take(q, outcome, true);
                }
                ControlFlow::Continue(ceiling)
            },
        );
    }

    pub(super) fn run(self) -> LatticeSieveRun {
        LatticeSieveRun {
            relations: self.relations,
            attempted: self.attempted,
            built: self.built,
            refusals: self.refusals,
            highest_q: self.highest_q,
        }
        .accounted()
    }
}

/// `draw`'s special `q` through the sieving threads a round at a time, from
/// past `q_lower` until it is dry, `merge` stops it or the observer calls the
/// run off.
///
/// `merge` is given each round whole, in order, and answers with the size of
/// the next. Every `q` of a drawn round is sieved, and rounds are sized by
/// the worker count: a sweep's relations do not depend on it, and where
/// `merge` stops a harvest, the stop falls at a round's end they do.
///
/// The crew sieves for the whole call and always has a round on its board
/// that it has not begun: a round ends with its slowest lattice, which takes
/// several times the mean, and a thread with no round to go on to would stand
/// idle until it did, through the merge and the wait alike. The next round is
/// drawn when the crew begins the last one it has, not on a count of rounds,
/// so the board holds the round being finished, the one begun and the one
/// unbegun, whatever the lattices' spread, and at most `CONFIG.collection.most_rounds` rounds
/// behind a straggler: past that the harvest waits for it, without drawing,
/// and threads with nothing to take wait with it. What the crew has sieved
/// past the round `merge` stopped at is dropped, two rounds' work at most,
/// and said in [`Milestone::SpecialQDropped`].
///
/// A call-off is asked of the observer by the harvest before each round
/// and by each thread before it takes a share, a thread that waited for
/// one asking again when it wakes. The thread that sees it dismisses the
/// crew: every thread finishes the share it holds, at most [`super::lattice_sieve::STEP_BATCH`]
/// lattices, and takes no more. A round whole when the harvest asks for
/// it is merged, called off or not: its lattices are sieved, and the merge
/// is bookkeeping; a round not whole is dropped, what its shares built
/// with it. So a call-off costs at most a share a thread past the lattice
/// each was in, and the run keeps and resumes from the merged rounds
/// alone.
#[allow(clippy::too_many_arguments)]
fn rounds(
    pair: &PolynomialPair,
    bases: &Bases,
    plan: &LatticeSievePlan,
    q_lower: u64,
    workers: Parallelism,
    mut draw: impl FnMut(u64, usize) -> Vec<AlgebraicPrime>,
    observer: &dyn Observer,
    scratches: &mut Vec<Scratch>,
    mut merge: impl FnMut(&[AlgebraicPrime], Vec<LatticeOutcome>) -> ControlFlow<(), usize>,
) {
    let workers = workers.count();
    let mut next_round = round_ceiling(workers);
    // One scratch a worker, lent to each call's threads and kept across
    // calls, so buffers are not sized and faulted in again for every
    // short-lived thread.
    if scratches.len() < workers.max(1) {
        scratches.resize_with(workers.max(1), Scratch::default);
    }
    let crew = Crew::default();
    std::thread::scope(|scope| {
        let _dismissal = Dismissal(&crew);
        for scratch in scratches.iter_mut().take(workers.max(1)) {
            let crew = &crew;
            scope.spawn(move || crew.sieve(pair, bases, plan, scratch, observer));
        }
        // The rounds drawn and not yet merged, earliest first.
        let mut ahead: VecDeque<Vec<AlgebraicPrime>> = VecDeque::new();
        let mut drawn_through = q_lower;
        let mut dry = false;
        let mut frontier = Frontier::at(q_lower);
        while !observer.called_off() {
            let outcomes = loop {
                while crew.wants_round(ahead.len(), dry) {
                    let batch = draw(drawn_through, next_round);
                    frontier.admit(drawn_through, &batch);
                    let Some(last) = batch.last() else {
                        dry = true;
                        break;
                    };
                    // The next round starts strictly above this prime; the
                    // supply returns whole primes, so no ideal of it is
                    // skipped.
                    drawn_through = last.prime;
                    crew.take_on(batch.clone(), workers);
                    ahead.push_back(batch);
                }
                if ahead.is_empty() {
                    break None;
                }
                match crew.round(!dry && ahead.len() < CONFIG.collection.most_rounds) {
                    Earliest::Whole(outcomes) => break Some(outcomes),
                    Earliest::Begun => {}
                    Earliest::Off => break None,
                }
            };
            let Some(outcomes) = outcomes else {
                break;
            };
            let batch = ahead.pop_front().expect("a round was taken on");
            match merge(&batch, outcomes) {
                ControlFlow::Continue(size) => next_round = size,
                ControlFlow::Break(()) => break,
            }
        }
    });
    // Every thread has finished: the unmerged rounds' outcomes are on the
    // board. The run keeps and resumes from the merged rounds alone.
    let board = crew.board();
    let special_q = board
        .rounds
        .iter()
        .map(|round| round.outcomes.iter().flatten().count())
        .sum();
    if special_q > 0 {
        observer.observe(
            Algorithm::NumberFieldSieve,
            Milestone::SpecialQDropped { special_q },
        );
    }
}

/// Every special `q` `draw` supplies above `q_lower`, in order, whatever
/// they yield: the supply is the instruction, and nothing here decides to
/// stop short of it.
///
/// A share of a distributed collection is one, since the coordinator decides
/// when enough shares are in and two shares of one range must leave none of
/// it unsieved. A sample is one, of a few `q` ([`first_qs`]).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn sweep(
    pair: &PolynomialPair,
    bases: &Bases,
    plan: &LatticeSievePlan,
    q_lower: u64,
    workers: Parallelism,
    draw: impl FnMut(u64, usize) -> Vec<AlgebraicPrime>,
    observer: &dyn Observer,
    scratches: &mut Vec<Scratch>,
) -> LatticeSieveRun {
    let mut tally = Tally::starting(Vec::new(), q_lower);
    tally.sweep(
        pair, bases, plan, q_lower, workers, draw, observer, scratches,
    );
    tally.run()
}

/// Where a crew's shares come from and go: the ranges of special `q` a
/// machine sieves one after another, each a sweep of its own.
pub trait Supply {
    /// The next share's range, `[from, through)`, if there is one to go on
    /// to: asked when the share before it has no `q` left to draw, and not
    /// again once it has said `None`. A share begins at or above the end
    /// of the one before it.
    fn next(&mut self) -> Option<(u64, u64)>;

    /// A share swept, every `q` of it: the shares in the order they were
    /// given.
    fn done(&mut self, run: LatticeSieveRun);
}

/// A share of a [`sweep_shares`]: its tally, and how far it is drawn.
struct Share {
    through: u64,
    /// The supply is asked for `q` past this.
    cursor: u64,
    tally: Tally,
    /// Rounds drawn and not yet merged.
    out: usize,
    /// No `q` is left to draw.
    dry: bool,
}

/// The shares being swept, earliest first: each is drawn dry before the
/// next is asked for, so the rounds, merged in the order drawn, are the
/// shares' in order, and the round being merged is the first share's.
struct Shares<'a> {
    supply: &'a mut dyn Supply,
    open: VecDeque<Share>,
}

impl Shares<'_> {
    /// Each share that is whole given back, in order.
    fn settle(&mut self) {
        while self
            .open
            .front()
            .is_some_and(|share| share.dry && share.out == 0)
        {
            let share = self.open.pop_front().expect("a share is open");
            self.supply.done(share.tally.run());
        }
    }

    /// The next round: of the share being drawn, else of the next one the
    /// supply has; empty when it has none.
    fn draw(
        &mut self,
        wanted: usize,
        qs: &impl Fn(u64, u64, usize) -> Vec<AlgebraicPrime>,
    ) -> Vec<AlgebraicPrime> {
        loop {
            if let Some(share) = self.open.back_mut().filter(|share| !share.dry) {
                let batch = qs(share.cursor, share.through, wanted);
                if let Some(last) = batch.last() {
                    share.cursor = last.prime;
                    share.out += 1;
                    return batch;
                }
                share.dry = true;
                self.settle();
            }
            let Some((from, through)) = self.supply.next() else {
                return Vec::new();
            };
            // A range starts at `from` and the supply past its cursor, so
            // a prime on the boundary stays in this share.
            let cursor = from.saturating_sub(1);
            self.open.push_back(Share {
                through,
                cursor,
                tally: Tally::starting(Vec::new(), cursor),
                out: 0,
                dry: false,
            });
        }
    }

    fn merge(&mut self, batch: &[AlgebraicPrime], outcomes: Vec<LatticeOutcome>) {
        let share = self.open.front_mut().expect("a round is a share's");
        for (q, outcome) in batch.iter().zip(outcomes) {
            share.tally.take(q, outcome, true);
        }
        share.out -= 1;
        self.settle();
    }
}

/// Every special `q` of the shares `supply` gives, one share after another
/// on one crew: `qs(lower, through, wanted)` is the `q` of a share past
/// `lower`. A share is a sweep of its own, its relations what [`sweep`]
/// finds over its range, and is given back as soon as its last round is
/// merged; the threads meanwhile go on to the next share's rounds, which
/// are on the board before the last of this one's are done. Sieved a
/// share a call, every share ends with its threads waiting for its
/// slowest lattice and then for its relations to be written.
///
/// Called off, the shares not yet given back are dropped.
#[allow(clippy::too_many_arguments)]
pub fn sweep_shares(
    pair: &PolynomialPair,
    bases: &Bases,
    plan: &LatticeSievePlan,
    workers: Parallelism,
    supply: &mut dyn Supply,
    qs: impl Fn(u64, u64, usize) -> Vec<AlgebraicPrime>,
    observer: &dyn Observer,
    scratches: &mut Vec<Scratch>,
) {
    let ceiling = round_ceiling(workers.count());
    let shares = std::cell::RefCell::new(Shares {
        supply,
        open: VecDeque::new(),
    });
    rounds(
        pair,
        bases,
        plan,
        0,
        workers,
        |_, wanted| shares.borrow_mut().draw(wanted, &qs),
        observer,
        scratches,
        |batch, outcomes| {
            shares.borrow_mut().merge(batch, outcomes);
            ControlFlow::Continue(ceiling)
        },
    );
}

/// The first `budget` special `q` of `draw`, which can pass it by a prime's
/// remaining roots.
pub fn first_qs(
    budget: usize,
    mut draw: impl FnMut(u64, usize) -> Vec<AlgebraicPrime>,
) -> impl FnMut(u64, usize) -> Vec<AlgebraicPrime> {
    let mut drawn = 0usize;
    move |lower, wanted| {
        if drawn >= budget {
            return Vec::new();
        }
        let batch = draw(lower, wanted.min(budget - drawn));
        drawn += batch.len();
        batch
    }
}

/// Sieves special `q` upward until the matrix is over-determined, or the
/// budget runs out.
///
/// The stopping rule cannot be a fixed relation count, because the width is
/// not fixed: every distinct `q` above the base and every leftover prime adds
/// a column. Each `q` must contribute more relations than the column it
/// costs. `q` is taken from the bottom up because yield falls as `q` grows,
/// since the norms along the lattice scale with it.
///
/// `draw(lower, wanted)` supplies the next batch of special `q` above `lower`;
/// production passes [`super::special_q::special_qs`]. Taking the supply as an
/// argument lets a test reach the refusal path without finding roots of `f`
/// past the range rail near `q = 2⁴²`.
///
/// `prior` is a harvest to continue, empty for a fresh one. Its pairs count
/// as already seen and the columns it paid for as paid, and the run stops
/// once the singleton-filtered excess of the combined relations is `surplus`
/// past what `prior` alone had.
///
/// The observer is asked before each round whether the run is still wanted,
/// and the harvest so far comes back if it is not.
///
/// `scratches` holds one sieve scratch per worker, kept across calls.
// The arguments are independent of one another: no subset of them is a thing
// with a name.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn collect(
    pair: &PolynomialPair,
    bases: &Bases,
    plan: &LatticeSievePlan,
    q_lower: u64,
    q_budget: usize,
    prior: Vec<Relation>,
    surplus: usize,
    workers: Parallelism,
    draw: impl FnMut(u64, usize) -> Vec<AlgebraicPrime>,
    observer: &dyn Observer,
    scratches: &mut Vec<Scratch>,
) -> LatticeSieveRun {
    let worker_count = workers.count();
    let ceiling = round_ceiling(worker_count);
    let q_budget_f = q_budget as f64;
    let mut harvest = Harvest::starting(bases, prior, q_lower, surplus);
    rounds(
        pair,
        bases,
        plan,
        q_lower,
        workers,
        first_qs(q_budget, draw),
        observer,
        scratches,
        |batch, outcomes| {
            let mut target_reached = harvest.merge(batch, outcomes);
            harvest.count();
            target_reached |= harvest.excess() >= harvest.target;
            // One milestone per batch, carrying the quantities the stopping
            // rules read.
            observer.observe(
                Algorithm::NumberFieldSieve,
                Milestone::LatticesSieved {
                    relations: harvest.tally.relations.len(),
                    target: harvest.wanted_rows(),
                    spent: harvest.tally.attempted,
                    budget: q_budget,
                },
            );
            if target_reached {
                return ControlFlow::Break(());
            }
            harvest.next_round(q_budget_f, worker_count, ceiling)
        },
    );
    harvest.tally.run()
}

/// A harvest's state across its rounds: what is kept ([`Tally`]), what it
/// has cost in matrix columns, the exact count of what survives the
/// singleton filter, and the stopping rule's target. One owner: the merge
/// of a round, the count, and the next round's size or the stop are its
/// methods, and nothing else moves its counts.
///
/// What is counted: `used` counts `q`-ideals, `(prime, root)` above the
/// algebraic base, a column each; `large_rationals` and
/// `large_algebraics` count leftover primes and ideals, a column each;
/// `tally.highest_q` is the frontier of what was attempted, which runs
/// past the retained prefix once the target is met within a round.
struct Harvest<'a> {
    bases: &'a Bases,
    algebraic_ceiling: u64,
    tally: Tally,
    /// Productive lattices whose `q` lies above the algebraic base, the
    /// prior's among them: each a matrix column. An in-base `q` already
    /// has a column.
    used: usize,
    prior_used: usize,
    prior_len: usize,
    /// Productive lattices of any kind, for the nothing-at-all stop.
    productive: usize,
    /// Distinct leftover primes among the retained relations, a side each:
    /// a matrix column each (`super::relation::Layout`).
    large_rationals: HashSet<u64>,
    large_algebraics: HashSet<(u64, u64)>,
    singletons: SingletonCount,
    /// The last exact count: the relations that survive singleton removal
    /// and the columns left among them.
    survivors: usize,
    live_columns: usize,
    /// The excess the prior harvest had, and the target: `surplus` past
    /// it.
    prior_excess: usize,
    surplus: usize,
    target: usize,
}

impl<'a> Harvest<'a> {
    /// The harvest `prior` continued, empty for a fresh one: its pairs
    /// count as seen, the columns it paid for as paid, and the target is
    /// `surplus` past the excess it alone has.
    fn starting(bases: &'a Bases, prior: Vec<Relation>, q_lower: u64, surplus: usize) -> Self {
        let algebraic_ceiling = bases.algebraic.last().map_or(0, |entry| entry.prime);
        // The prior as the tally admits it, a pair once; every count below
        // is of that.
        let tally = Tally::starting(prior, q_lower);
        let prior = &tally.relations;
        let prior_used = prior
            .iter()
            .filter_map(|relation| relation.special_q.as_ref())
            .filter(|q| q.prime > algebraic_ceiling)
            .map(|q| (q.prime, q.root))
            .collect::<HashSet<_>>()
            .len();
        let mut large_rationals: HashSet<u64> = HashSet::new();
        let mut large_algebraics: HashSet<(u64, u64)> = HashSet::new();
        for relation in prior {
            large_rationals.extend(relation.large_rationals.iter().copied());
            large_algebraics.extend(
                relation
                    .large_algebraics
                    .iter()
                    .map(|ideal| (ideal.prime, ideal.root)),
            );
        }
        let mut singletons = SingletonCount::matrix();
        singletons.extend(prior);
        let (survivors, live_columns) = singletons.count();
        let prior_excess = survivors.saturating_sub(bases.columns() + live_columns);
        let prior_len = prior.len();
        Self {
            bases,
            algebraic_ceiling,
            prior_len,
            tally,
            used: prior_used,
            prior_used,
            productive: 0,
            large_rationals,
            large_algebraics,
            singletons,
            survivors,
            live_columns,
            prior_excess,
            surplus,
            target: prior_excess.saturating_add(surplus),
        }
    }

    /// A round merged, a `q` at a time in order, cut at the first
    /// `q`-prefix that meets the raw target, so the retained relations do
    /// not depend on scheduling; every attempted `q` is still accounted,
    /// including those past the cut, only their relations excluded.
    /// Whether the raw target was reached: rows past every column by the
    /// surplus, which the raw excess never overstates.
    fn merge(&mut self, batch: &[AlgebraicPrime], outcomes: Vec<LatticeOutcome>) -> bool {
        let mut target_reached = false;
        for (q, outcome) in batch.iter().zip(outcomes) {
            let fresh = self.tally.take(q, outcome, !target_reached);
            if !fresh.is_empty() {
                self.productive += 1;
                if q.prime > self.algebraic_ceiling {
                    self.used += 1;
                }
                for relation in fresh {
                    self.large_rationals
                        .extend(relation.large_rationals.iter().copied());
                    self.large_algebraics.extend(
                        relation
                            .large_algebraics
                            .iter()
                            .map(|ideal| (ideal.prime, ideal.root)),
                    );
                }
            }
            target_reached |= self.tally.relations.len() >= self.wanted_rows();
        }
        target_reached
    }

    /// The rows the matrix wants now: every column, the bases', the
    /// `q`-ideals' and the leftovers', and the surplus.
    fn wanted_rows(&self) -> usize {
        wanted_rows(
            self.bases,
            self.used,
            &self.large_rationals,
            &self.large_algebraics,
            self.target,
        )
    }

    /// The exact count taken: what the matrix will hold, the relations that
    /// survive singleton removal and the columns left among them. A
    /// relation with several leftovers is dropped until each is shared, so
    /// the raw `relations − columns` understates progress; the target and
    /// the batch sizing read the filtered excess.
    ///
    /// Taken at every round's end, so the harvest stops at the first round
    /// whose count meets the target. A count reads the relations new
    /// since the last and what they reach, which at worst is every
    /// relation of the harvest at every count: no bound linear in the
    /// harvest holds over its rounds. What one count does is bounded: a
    /// column's carriers are gone through at most once in the reach and
    /// once in the removal, and a relation of `c` columns beyond the
    /// bases' has its columns read under `c² + 4c` times.
    fn count(&mut self) {
        self.singletons.extend(&self.tally.relations);
        (self.survivors, self.live_columns) = self.singletons.count();
    }

    /// The filtered excess as of the last count: survivors past every
    /// column.
    fn excess(&self) -> usize {
        self.survivors
            .saturating_sub(self.bases.columns() + self.live_columns)
    }

    /// The next round's size, or the stop: nothing at all found, which has
    /// no yield to project from; or, without leftovers, a run that cannot
    /// converge within the budget, so the driver can widen the region.
    ///
    /// Without leftovers the run is linear: with `y` relations and `c`
    /// columns per `q` tried (not per productive `q`, which overstates
    /// yield), `N` lattices close the gap when `y·N > columns + c·N +
    /// surplus`. With leftovers it is not: collisions between leftovers
    /// grow with the square of the harvest, so a linear projection from
    /// the first batches would give up on a run that converges. That case
    /// is not projected.
    ///
    /// The next batch, from how the excess has grown so far. With
    /// leftovers the excess is a birthday count: `R` relations with
    /// leftovers from `S` admissible primes collide in about `R²/2S` pairs
    /// (Lenstra and Manasse, *Factoring with two large primes*, Math.
    /// Comp. 63 (1994), 785–798), so the `q` that reaches the target is
    /// about `spent · √(wanted / gained)`. The batch draws the rest of that,
    /// in whole workers, within the ceiling; a projection that falls short
    /// costs one more batch.
    fn next_round(
        &self,
        q_budget: f64,
        worker_count: usize,
        ceiling: usize,
    ) -> ControlFlow<(), usize> {
        if self.productive == 0 {
            return ControlFlow::Break(());
        }
        let excess = self.excess();
        let wanted = self.bases.columns().saturating_add(self.surplus) as f64;
        let spent = self.tally.attempted;
        let gained = excess.saturating_sub(self.prior_excess);
        let next_round = if gained > 0 && (gained as f64) < wanted {
            let needed_total = spent as f64 * (wanted / gained as f64).sqrt();
            let lattices = (needed_total - spent as f64).ceil().max(1.0) as usize;
            lattices.div_ceil(worker_count.max(1)) * worker_count.max(1)
        } else {
            ceiling
        }
        .clamp(worker_count.max(1), ceiling);
        let leftover_columns = self.large_rationals.len() + self.large_algebraics.len();
        if leftover_columns == 0 {
            let tried = spent as f64;
            let relation_rate = (self.tally.relations.len() - self.prior_len) as f64 / tried;
            let column_rate = (self.used - self.prior_used) as f64 / tried;
            if relation_rate <= column_rate {
                return ControlFlow::Break(());
            }
            // A fresh harvest has every column still to cover; a resumed
            // one only what its target still lacks.
            let remaining = if self.prior_len == 0 {
                self.bases.columns().saturating_add(self.surplus) as f64
            } else {
                self.target.saturating_sub(excess) as f64
            };
            let needed = remaining / (relation_rate - column_rate);
            if needed > q_budget {
                return ControlFlow::Break(());
            }
        }
        ControlFlow::Continue(next_round)
    }
}

/// Where the supply stands: the prime last drawn and the roots drawn at
/// it. `draw(lower, wanted)` promises primes strictly above `lower`, whole,
/// ascending, each ideal once: a batch's first prime is above the `lower`
/// it was asked past, so no prime is split across batches; within a batch
/// the primes do not go back and a prime's roots are distinct. That is
/// what makes the retained relations a prefix of the supply and the
/// frontier a resume point. A batch that breaks it is refused before any
/// of it is sieved.
struct Frontier {
    prime: u64,
    roots: HashSet<u64>,
}

impl Frontier {
    /// Below any `q` past `q_lower`, nothing drawn.
    fn at(q_lower: u64) -> Self {
        Self {
            prime: q_lower,
            roots: HashSet::new(),
        }
    }

    /// `batch`, drawn past `lower`, taken into the supply's order.
    ///
    /// # Panics
    ///
    /// The batch's first prime is not above `lower`, a prime of it is
    /// below an earlier one, or an ideal of it was drawn already.
    fn admit(&mut self, lower: u64, batch: &[AlgebraicPrime]) {
        if let Some(first) = batch.first() {
            assert!(
                first.prime > lower,
                "the special q supply asked past {lower} began at {}",
                first.prime
            );
        }
        for q in batch {
            assert!(
                q.prime >= self.prime,
                "the special q supply went back from {} to {}",
                self.prime,
                q.prime
            );
            if q.prime > self.prime {
                self.prime = q.prime;
                self.roots.clear();
            }
            assert!(
                self.roots.insert(q.root),
                "the special q supply gave the ideal ({}, {}) twice",
                q.prime,
                q.root
            );
        }
    }
}

/// Exact confirmation of one lattice's candidates, by the thread that swept
/// them: each through [`confirmation::examine`] with the primes the sieve
/// named as its hints, in the sweep's order. On the sieving thread, where
/// it is a few per cent of the thread's time: fanned over a second crew
/// from the main thread, the main thread is the long pole and the machine
/// oversubscribed.
///
/// Remainder-tree screens (Bernstein, *How to find smooth parts of
/// integers*, 2004) are not used: with hints, the division costs less than
/// a screen would save.
fn confirm(
    pair: &PolynomialPair,
    bases: &Bases,
    candidates: &[Candidate],
    leftovers: Leftovers,
    floor: u64,
) -> Vec<Relation> {
    candidates
        .iter()
        .filter_map(|candidate| {
            confirmation::examine(
                pair,
                bases,
                candidate.a,
                candidate.b,
                candidate.special,
                leftovers,
                Some(confirmation::Hints {
                    rational: &candidate.rational_hints,
                    algebraic: &candidate.algebraic_hints,
                    floor,
                }),
            )
        })
        .collect()
}

/// Relations the matrix needs: a column for every base entry, for every
/// special `q` above the base that paid for one, and for every leftover seen,
/// plus the caller's surplus.
///
/// Saturating: a caller asking for more than any harvest holds names a
/// target rather than overflowing one.
fn wanted_rows(
    bases: &Bases,
    used: usize,
    large_rationals: &HashSet<u64>,
    large_algebraics: &HashSet<(u64, u64)>,
    surplus: usize,
) -> usize {
    bases
        .columns()
        .saturating_add(used)
        .saturating_add(large_rationals.len())
        .saturating_add(large_algebraics.len())
        .saturating_add(surplus)
}

/// A group of special `q`: build each one's lattice and sieve those built,
/// or say why not, in the order of the `q`.
fn attempt_lattices(
    pair: &PolynomialPair,
    bases: &Bases,
    group: &[AlgebraicPrime],
    plan: &LatticeSievePlan,
    scratch: &mut Scratch,
) -> Vec<LatticeOutcome> {
    let attempts: Vec<_> = group
        .iter()
        .map(|q| build(q.prime, q.root, &plan.skew))
        .collect();
    let lattices: Vec<_> = attempts
        .iter()
        .filter_map(|attempt| attempt.as_ref().ok().copied())
        .collect();
    let mut found = sieve_lattices(
        pair,
        bases,
        &lattices,
        plan.region,
        &plan.skew,
        plan.leftovers,
        scratch,
    )
    .into_iter();
    attempts
        .into_iter()
        .map(|attempt| match attempt {
            Ok(_) => {
                let candidates = found.next().expect("one harvest a built lattice");
                LatticeOutcome::Built(confirm(
                    pair,
                    bases,
                    &candidates,
                    plan.leftovers,
                    plan.region.floor,
                ))
            }
            Err(error) => LatticeOutcome::Refused(error),
        })
        .collect()
}

#[cfg(test)]
mod tests;
