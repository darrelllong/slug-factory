//! One attempt at the parameters given: the relations, the matrix, the
//! dependencies and the square roots.

use super::forecast::forecast_harvest;
use super::parameters::{leftovers, Parameters};
use super::plan::{choose, Plan, SampleCap};
use super::polynomial_pair::PolynomialPair;
use super::sieve_workers;
use super::skew::Skew;
use super::{
    algebraic_square_root, factor_bases, harvest, lattice_geometry, polynomial_selection, relation,
    relation_collection, special_q, survivors,
};
use crate::algorithms::number_field_sieve::{KeptDependency, SieveOverrides, Solver};
use crate::progress;
use crate::run::memory::{Memory, Reservation};
use crate::Parallelism;
use rump::gf2::{
    block_lanczos_dependencies_sparse, block_wiedemann_dependencies_sparse, dense_null_space,
    filter_floor, filter_merge, filter_merge_within, FilteredMatrix, SparseMatrix,
};
use rump::number_theory::gcd;
use rump::BigUint;
use std::sync::Arc;

/// Relations gathered beyond the matrix width, as a fraction of it.
///
/// One more than the width guarantees a dependency; a margin buys several,
/// and a dependency has only about even odds of splitting `n`. The margin is
/// a fraction because filtering removes rows and columns in proportion to
/// the matrix: a flat thirty-two left a 76-digit matrix 399 rows short after
/// filtering. The floor keeps small matrices at thirty-two.
pub(super) fn extra_relations(columns: usize) -> usize {
    (columns / COLUMNS_PER_EXTRA_RELATION).max(EXTRA_RELATIONS_FLOOR)
}

/// Columns per relation of margin: one per cent.
///
/// Chosen by measurement at 44 and 76 digits, where it covered the rows a
/// matrix fell short by and a larger margin cost more sieving; not measured
/// above.
const COLUMNS_PER_EXTRA_RELATION: usize = 100;

/// The least margin, for matrices too small for one per cent to be several
/// dependencies. Not derived; set by hand.
const EXTRA_RELATIONS_FLOOR: usize = 32;

/// Quadratic characters appended to the matrix.
///
/// Each halves the chance that a dependency makes the ideal a square without
/// making the element one. Thirty-two is far past the point of diminishing
/// returns and costs thirty-two columns.
pub(super) const CHARACTERS: usize = 32;

/// How many times an attempt will gather a filtered shortfall before
/// widening instead.
///
/// Each top-up resumes above the last special `q` and asks for the
/// shortfall plus the full proportional margin, so one is expected to
/// suffice; the second exists for the run whose filtering shrinks unusually
/// hard. After that, the driver widens the parameters and retries.
const TOP_UPS: usize = 2;

/// Rows beyond the live columns that filtering keeps.
///
/// Rows minus columns is a lower bound on nullity, not a designation of
/// individual rows as dependencies. Filtering discards surplus rows through
/// Cavallar's clique removal to limit the subsequent solver work.
/// Two blocks of sixty-four: about one dependency in two splits `n`, the
/// square root runs up to eight at a time, and another batch is cheap
/// beside a wider sieve.
pub(super) const KEPT_EXCESS: usize = 128;

/// Widest matrix the cubic solver is handed when Block Lanczos declines.
///
/// [`rump::gf2::dense_null_space`] on `r` rows of `c` columns performs `r·c`
/// pivots touching `(r + c)/64` words each: a second at a few thousand
/// columns, minutes past ten thousand.
pub(super) const DENSE_SOLVER_LIMIT: usize = 4_000;

/// Starting blocks to try before giving up on the sparse solver.
const SOLVER_RESTARTS: u64 = 4;

/// Seed for the Block Lanczos starting block.
///
/// Fixed, so a run that finds a factor finds it the same way next time. The
/// iteration can decline for an unlucky start; the restarts and the exact
/// solver behind them cover that.
const SOLVER_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// How many times to widen the parameters before giving up.
///
/// Headroom for a polynomial less generous than the ones the schedule was
/// measured on; each attempt runs only after the previous one falls short.
const ATTEMPTS: usize = 5;

/// What a run is given beyond its number, its pair and its parameters,
/// fixed for the run: the inputs it takes up and what it is asked to do
/// with them.
#[derive(Clone, Copy)]
pub(super) struct Given<'a> {
    /// Relations collected elsewhere, placed against the first attempt's
    /// bases; a widened attempt is given none.
    pub(super) carried: &'a harvest::Harvest,
    /// Dependencies kept from an earlier run, for the square root alone.
    pub(super) kept: &'a [KeptDependency],
    /// Whether the run is to gather what it was given and say whether it
    /// suffices, sieving nothing.
    pub(super) gather_only: bool,
    /// The seed of the samples the gather's forecast draws from the
    /// harvest (`NumberFieldSieveOptions::forecast_seed`).
    pub(super) forecast_seed: u64,
    /// Whether the run is to take the kept dependencies' roots and nothing
    /// else.
    pub(super) roots_only: bool,
    /// Who hears the run's milestones and can call it off.
    pub(super) observer: &'a dyn progress::Observer,
    /// The memory allowance the filtering is admitted against, or `None`
    /// to run unadmitted and say so.
    pub(super) memory: Option<&'a Arc<Memory>>,
}

/// Why an attempt stopped short of its answer.
#[derive(Debug)]
pub(super) enum AttemptError {
    /// A special `q` could not be made a lattice.
    Lattice(lattice_geometry::QLatticeError),
    /// A stage's stated peak passed the memory allowance, said to the
    /// observer when it was refused; not a reason to widen.
    Memory,
}

/// The run itself, reporting only the divisor.
pub(super) fn search(
    n: &BigUint,
    parallelism: Parallelism,
    sample: SampleCap,
    overrides: SieveOverrides,
    imported: Option<&PolynomialPair>,
    candidates: &[PolynomialPair],
    given: Given<'_>,
) -> Option<BigUint> {
    let Given {
        gather_only,
        roots_only,
        observer,
        ..
    } = given;
    // Below four nothing proper exists: 0 and 1 have no divisors to speak of,
    // 2 and 3 are prime. Ahead of the shortcuts below, because 1 is odd and a
    // perfect square and would otherwise come back as its own divisor.
    if *n < BigUint::from_u64(4) {
        return None;
    }
    if !n.is_odd() {
        return Some(BigUint::from_u64(2));
    }
    if n.is_square() {
        return Some(n.sqrt_floor());
    }
    if !polynomial_selection::is_worth_sieving(n) {
        return None;
    }

    // A supplied pair in a gather or root lane belongs to work already
    // collected. Resolve its settings as the collector does, without
    // rebalancing the schedule's parameters or counting another first q.
    // A caller still asking us to select its pair takes the usual planning
    // path.
    let mut plan = if let (true, Some(pair)) = (gather_only || roots_only, imported) {
        match Plan::given(n, pair.clone(), overrides) {
            Ok(plan) => plan,
            Err(refused) => {
                observer.observe(
                    progress::Algorithm::NumberFieldSieve,
                    progress::Milestone::RunFailed {
                        reason: refused.to_string(),
                    },
                );
                return None;
            }
        }
    } else {
        choose(
            n,
            parallelism,
            observer,
            sample,
            overrides,
            imported,
            candidates,
        )?
    };

    // A sample caps the q budget and takes one attempt: enough to read the
    // yield of a bounded slice from the batch milestones, as parameters were
    // compared for RSA-240 (ePrint 2020/697).
    if let SampleCap(Some(cap)) = sample {
        plan = plan.sampled(cap);
    }
    let attempts = if sample.0.is_some() { 1 } else { ATTEMPTS };
    let nothing = harvest::Harvest::of_lines(&[]);
    for round in 0..attempts {
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::AttemptStarted {
                attempt: round + 1,
                of: attempts,
            },
        );
        let parameters = plan.parameters;
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::ParametersTaken {
                region: parameters.i_bound,
                rows: parameters.j_bound,
                rational_bound: parameters.rational_bound,
                algebraic_bound: parameters.algebraic_bound,
                caps: {
                    let caps = leftovers(parameters);
                    (caps.rational, caps.algebraic)
                },
                pair_bits: parameters.pair_bits,
                first_q: parameters.q_lower(),
                workers: parallelism.count(),
                provenance: plan.provenance(),
            },
        );
        // Only the first attempt takes what was carried in and kept: a
        // widened attempt has other bounds, and relations placed against
        // the old bases would be counted twice under the new ones.
        let this_round = if round == 0 {
            given
        } else {
            Given {
                carried: &nothing,
                kept: &[],
                ..given
            }
        };
        match attempt(n, &plan, parallelism, sample.0.is_some(), this_round) {
            Ok(Some(factor)) => return Some(factor),
            // Nothing was found because nothing is wanted.
            Ok(None) if observer.called_off() => return None,
            // Widening would sieve from nothing at other bounds, which is
            // the work the caller asked not to be done for it; and a lane
            // of roots that found nothing has nothing after it.
            Ok(None) if gather_only || roots_only => return None,
            Ok(None) => plan = plan.widened(round + 1),
            // A refusal is not a reason to widen: widening raises every special
            // q, and every cause of a refusal grows with it. A memory refusal
            // was said when it was refused; a lattice's is said here.
            Err(AttemptError::Memory) => return None,
            Err(AttemptError::Lattice(error)) => {
                observer.observe(
                    progress::Algorithm::NumberFieldSieve,
                    progress::Milestone::RunFailed {
                        reason: error.to_string(),
                    },
                );
                return None;
            }
        }
    }
    None
}

/// The bases and the lattice sieve's plan for a pair under its parameters:
/// what an attempt sieves with, and what a forecast places a harvest against.
pub(super) fn sieve_setup(
    pair: &PolynomialPair,
    skew: &Skew,
    parameters: Parameters,
    workers: Parallelism,
) -> (factor_bases::Bases, relation_collection::LatticeSievePlan) {
    let bases = factor_bases::build(
        pair,
        parameters.rational_bound,
        parameters.algebraic_bound,
        CHARACTERS,
        workers,
    );
    let plan = parameters.lattice_plan(skew.clone());
    (bases, plan)
}

/// The relations `lines` hold, placed against `bases`, one a pair and in
/// special-`q` order, and how many lines could not be read: the harvest of
/// [`harvest::distinct_relations`], for lines in hand.
pub(super) fn read_relations(
    lines: &[String],
    bases: &factor_bases::Bases,
    pair: &PolynomialPair,
    workers: Parallelism,
) -> std::io::Result<(Vec<relation::Relation>, usize)> {
    harvest::distinct_relations(
        &harvest::Harvest::of_lines(lines),
        bases,
        pair,
        workers,
        lines.len(),
        None,
        None,
        |relation| relation,
    )
}

/// The matrix filtered, admitted against the memory: all the allowance
/// leaves is reserved before the work, refused where that is below the
/// filter's floor, stated by rump from the matrix; the merge keeps within
/// what was reserved; and the charge comes down to the floor, within which
/// the filtered matrix's rows and compositions lie, and stays while the
/// matrix is held. The admission is said to the observer: the floor and
/// what was reserved against what, unadmitted for want of an allowance,
/// or refused, which ends the attempt before the work.
///
/// # Errors
///
/// [`AttemptError::Memory`] with the refusal.
fn filtered_within(
    matrix: SparseMatrix,
    merge_bound: usize,
    workers: Parallelism,
    memory: Option<&Arc<Memory>>,
    observer: &dyn progress::Observer,
) -> Result<(FilteredMatrix, Option<Reservation>), AttemptError> {
    let threads = workers.count();
    let algorithm = progress::Algorithm::NumberFieldSieve;
    let Some(floor) = filter_floor(&matrix, merge_bound, KEPT_EXCESS, threads) else {
        observer.observe(
            algorithm,
            progress::Milestone::MemoryRefused {
                stage: "filter",
                refused: "its floor passes u64".to_owned(),
            },
        );
        return Err(AttemptError::Memory);
    };
    let Some(memory) = memory else {
        observer.observe(
            algorithm,
            progress::Milestone::MemoryUnadmitted {
                stage: "filter",
                stated: floor,
            },
        );
        return Ok((filter_merge(matrix, merge_bound, KEPT_EXCESS), None));
    };
    // What the allowance leaves, all of it, reserved for the filter as one
    // step; below the floor it is the refusal, with the floor as the need.
    let (allowance, charged) = memory.standing();
    let mut held = match memory.reserve_rest(floor) {
        Ok(held) => held,
        Err(refused) => {
            observer.observe(
                algorithm,
                progress::Milestone::MemoryRefused {
                    stage: "filter",
                    refused: refused.to_string(),
                },
            );
            return Err(AttemptError::Memory);
        }
    };
    observer.observe(
        algorithm,
        progress::Milestone::MemoryAdmitted {
            stage: "filter",
            stated: floor,
            allowance,
            charged,
        },
    );
    let reduced = filter_merge_within(matrix, merge_bound, KEPT_EXCESS, held.bytes())
        .unwrap_or_else(|floor| unreachable!("the floor of {floor} was admitted"));
    held.shrink_to(floor);
    Ok((reduced, Some(held)))
}

/// `stated` bytes reserved for `stage` against the memory and said to the
/// observer: admitted, unadmitted where there is no allowance, or refused,
/// which ends the attempt before the work.
/// Reuse a prior charge across stages; a refused increase leaves it intact.
fn admitted(
    stage: &'static str,
    stated: u64,
    memory: Option<&Arc<Memory>>,
    observer: &dyn progress::Observer,
    held: &mut Option<Reservation>,
) -> Result<(), AttemptError> {
    let algorithm = progress::Algorithm::NumberFieldSieve;
    let Some(memory) = memory else {
        observer.observe(
            algorithm,
            progress::Milestone::MemoryUnadmitted { stage, stated },
        );
        return Ok(());
    };
    let (allowance, charged) = memory.standing();
    let admission = if let Some(held) = held {
        held.grow_to(stated).map(|()| held.shrink_to(stated))
    } else {
        memory
            .reserve(stated)
            .map(|reservation| *held = Some(reservation))
    };
    match admission {
        Ok(()) => {
            observer.observe(
                algorithm,
                progress::Milestone::MemoryAdmitted {
                    stage,
                    stated,
                    allowance,
                    charged,
                },
            );
            Ok(())
        }
        Err(refused) => {
            observer.observe(
                algorithm,
                progress::Milestone::MemoryRefused {
                    stage,
                    refused: refused.to_string(),
                },
            );
            Err(AttemptError::Memory)
        }
    }
}

/// Recheck the imported vectors and the existing workspace estimate before
/// filtering. This does not bound allocations made while reading the harvest.
fn gathered_survivors(
    sparse: Vec<survivors::Sparse>,
    left_out: Vec<u64>,
    workers: Parallelism,
    held: Option<&mut Reservation>,
    observer: &dyn progress::Observer,
) -> Result<survivors::Survivors, AttemptError> {
    if let Some(held) = held {
        let stated = (sparse.capacity() as u64)
            .saturating_mul(std::mem::size_of::<survivors::Sparse>() as u64)
            .saturating_add(
                (left_out.capacity() as u64).saturating_mul(std::mem::size_of::<u64>() as u64),
            )
            .saturating_add(survivors::sorting_bytes(sparse.len()));
        if let Err(refused) = held.grow_to(stated) {
            observer.observe(
                progress::Algorithm::NumberFieldSieve,
                progress::Milestone::MemoryRefused {
                    stage: "survivors",
                    refused: refused.to_string(),
                },
            );
            return Err(AttemptError::Memory);
        }
    }
    Ok(survivors::survivors(sparse, &left_out, workers))
}

/// The relations an attempt has in hand: parsed whole where they were
/// sieved here, so a top-up continues the collection from them; placed
/// for the matrix where they were read from a harvest, which holds them
/// whole on disk, so the gather holds their pairs and rows and nothing
/// else of them (`relation::Placed`).
enum InHand {
    Relations(Vec<relation::Relation>),
    Placed(Vec<relation::Placed>),
}

impl InHand {
    /// The layout, the pairs and the parity rows of what is in hand, a row
    /// a relation in order. Placed relations give up their names for
    /// their rows, which the matrix takes, and are then nothing: a top-up
    /// after them reads the harvest again.
    fn rows(
        &mut self,
        bases: &factor_bases::Bases,
        workers: Parallelism,
    ) -> (relation::Layout, Vec<(i128, i128)>, Vec<Vec<u32>>) {
        match self {
            Self::Relations(relations) => {
                // The width is known only once the relations are in hand:
                // each special q above the base adds a column.
                let layout = relation::Layout::of(bases, relations, workers);
                // A row per relation, fanned out: each is an independent
                // walk over the bases. Ordered, so the matrix is the same
                // matrix.
                let rows = workers
                    .map_ordered(relations, |_, relation| relation.parity_row(bases, &layout));
                let pairs = relations
                    .iter()
                    .map(|relation| (relation.a, relation.b))
                    .collect();
                (layout, pairs, rows)
            }
            Self::Placed(placed) => {
                let layout = relation::Layout::of_placed(bases, placed, workers);
                workers.for_each_mut(placed, |item| item.finish(&layout));
                let pairs = placed.iter().map(|item| (item.a, item.b)).collect();
                let rows = std::mem::take(placed)
                    .into_iter()
                    .map(relation::Placed::into_row)
                    .collect();
                (layout, pairs, rows)
            }
        }
    }
}

/// A refused buffer is a memory stop, not a short harvest to sieve again.
fn harvest_error(
    error: std::io::Error,
    observer: &dyn progress::Observer,
) -> Result<Option<BigUint>, AttemptError> {
    if error.kind() == std::io::ErrorKind::OutOfMemory {
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::MemoryRefused {
                stage: "harvest buffers",
                refused: error.to_string(),
            },
        );
        Err(AttemptError::Memory)
    } else {
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::HarvestUnreadable {
                reason: error.to_string(),
            },
        );
        Ok(None)
    }
}

/// One pass at the given parameters: `Ok(None)` when they found no factor,
/// and always for a sample.
///
/// # Errors
///
/// An [`AttemptError`]: a [`lattice_geometry::QLatticeError`] if any special `q` in the run could
/// not be turned into a lattice. That is not folded into `Ok(None)`: a
/// refused lattice is a fact about the arithmetic, not an unproductive one.
pub(super) fn attempt(
    n: &BigUint,
    plan: &Plan,
    workers: Parallelism,
    sample: bool,
    given: Given<'_>,
) -> Result<Option<BigUint>, AttemptError> {
    let (pair, skew, parameters) = (&plan.pair, &plan.skew, plan.parameters);
    let Given {
        carried,
        kept,
        gather_only,
        forecast_seed,
        roots_only,
        observer,
        memory,
    } = given;
    // A lane of roots needs its dependencies' pairs and nothing of the
    // sieve: neither the bases nor the harvest.
    if roots_only {
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::DependenciesImported {
                dependencies: kept.len(),
            },
        );
        return Ok(first_split(
            n,
            pair,
            kept,
            KeptDependency::pairs,
            workers,
            parameters.roots_override,
            observer,
        ));
    }
    // Nothing given to gather is a harvest that falls short of everything.
    if gather_only && carried.is_empty() {
        return Ok(None);
    }
    let (bases, plan) = sieve_setup(pair, skew, parameters, workers);
    // From inside the algebraic base; see `special_q::special_qs` for why.
    let mut q_lower = parameters.q_lower();
    // One scratch a worker for the harvest and its top-ups, the workers
    // as many as the memory holds a scratch for, charged while they are.
    let (mut sieve_workers, mut _sieve_held) = if carried.is_empty() {
        sieve_workers(&bases, plan.region, workers, memory, observer)
            .map_err(|_| AttemptError::Memory)?
    } else {
        (workers, None)
    };
    // Locals drop in reverse declaration order: free scratches before the charge.
    let mut scratches = Vec::new();
    // What the gather holds, charged while it does; the pairs alone once
    // the rows are the matrix's.
    let mut gather_held: Option<Reservation> = None;
    // Relations another machine collected stand in for sieving here. They are
    // placed against these bases, so a share sieved under a wider bound reads
    // correctly; the top-up loop below still runs if they fall short.
    // The harvest and the highest q it reaches: sieved here, or imported.
    let (mut in_hand, mut highest_q) = if carried.is_empty() {
        let run = relation_collection::collect(
            pair,
            &bases,
            &plan,
            q_lower,
            parameters.q_budget,
            Vec::new(),
            extra_relations(bases.columns()),
            sieve_workers,
            |lower, wanted| special_q::special_qs(pair.algebraic(), &bases, lower, wanted),
            observer,
            &mut scratches,
        );
        // Dispositioned here: `collect` cannot know whether the caller has
        // other parameters to try, so it reports refusals and this decides.
        // Every refusal in a run comes from the same skew and bound, so the
        // first stands for all.
        if let Some(&(_, _, error)) = run.refusals.first() {
            return Err(error.into());
        }
        (InHand::Relations(run.relations), run.highest_q)
    } else {
        // An explicit gather reads and filters the supplied harvest. The
        // coordinator's forecast decides when to ask for that work; another
        // sample here must not veto it. The gather still samples for its
        // capacity estimates and memory admission. Those estimates are not
        // enforced storage bounds; the actual filtered matrix below decides
        // whether more relations are needed.
        let mut expected = 0;
        // The bytes that one placed relation and its share of the layout
        // hold, from the forecast's sample.
        let mut row_bytes = None;
        if gather_only {
            match forecast_harvest(
                carried,
                &bases,
                pair,
                parameters,
                workers,
                observer,
                forecast_seed,
            ) {
                Ok(forecast) => {
                    expected = forecast.expected();
                    row_bytes = Some((forecast.placed_bytes + forecast.layout_bytes) as u64);
                    // The first pass holds every relation as a `Sparse`,
                    // and beside them either the reader's tables or the
                    // survivors' sort, whichever is larger.
                    let sparse = std::mem::size_of::<survivors::Sparse>() as u64;
                    let stated = (expected as u64).saturating_mul(sparse).saturating_add(
                        harvest::reading_bytes(workers, expected, None)
                            .max(survivors::sorting_bytes(expected)),
                    );
                    admitted("survivors", stated, memory, observer, &mut gather_held)?;
                }
                Err(error) => {
                    return harvest_error(error, observer);
                }
            }
        }
        // The harvest is read twice. The first pass keeps of each relation
        // its pair's fingerprint and its columns beyond the bases, and from
        // those finds the relations that can be rows at all
        // ([`survivors`]): most of a harvest holds a column that nothing
        // else holds, and is in no dependency. The surplus among them is
        // then removed in whole cliques. The second pass places what is
        // left, so the rows, the layout and the filter are of a part of
        // the harvest and not the whole.
        let highest = std::sync::atomic::AtomicU64::new(0);
        // Columns that some relation has no room for: they are left out of
        // every relation.
        let left_out = std::sync::Mutex::new(Vec::new());
        let first = harvest::distinct_relations(
            carried,
            &bases,
            pair,
            workers,
            expected,
            None,
            memory,
            |relation| {
                if let Some(q) = &relation.special_q {
                    highest.fetch_max(q.prime, std::sync::atomic::Ordering::Relaxed);
                }
                let mut over = Vec::new();
                let sparse = survivors::Sparse::of(&relation, &mut over);
                if !over.is_empty() {
                    left_out
                        .lock()
                        .expect("no placing panics while holding this lock")
                        .extend(over);
                }
                sparse
            },
        );
        let (sparse, unreadable) = match first {
            Ok(read) => read,
            Err(error) => {
                return harvest_error(error, observer);
            }
        };
        let relations = sparse.len();
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::RelationsImported {
                relations,
                unreadable,
            },
        );
        let left_out = left_out
            .into_inner()
            .expect("no placing panics while holding this lock");
        let without_singletons =
            gathered_survivors(sparse, left_out, workers, gather_held.as_mut(), observer)?;
        // The surplus goes before anything is placed, in whole cliques. The
        // matrix needs its excess beyond every column, and a column of the
        // bases is counted as live, which it may not be.
        let needed = KEPT_EXCESS + bases.columns();
        if row_bytes.is_some() {
            let Some(cliques) = without_singletons.clique_bytes(needed, workers.count()) else {
                observer.observe(
                    progress::Algorithm::NumberFieldSieve,
                    progress::Milestone::MemoryRefused {
                        stage: "cliques",
                        refused: "its floor passes u64".to_owned(),
                    },
                );
                return Err(AttemptError::Memory);
            };
            let key = std::mem::size_of::<u64>() as u64;
            let stated = cliques.saturating_add(key * without_singletons.len() as u64);
            admitted("cliques", stated, memory, observer, &mut gather_held)?;
        }
        let surviving = without_singletons.without_cliques(needed);
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::RelationsSurviving {
                relations: surviving.len(),
                of: relations,
            },
        );
        // The second pass holds the survivors' fingerprints, their rows
        // and the reader's tables of them, and nothing of the first.
        if let Some(row_bytes) = row_bytes {
            let key = std::mem::size_of::<u64>() as u64;
            let stated = (surviving.len() as u64)
                .saturating_mul(key + row_bytes)
                .saturating_add(harvest::reading_bytes(
                    workers,
                    surviving.len(),
                    Some(&surviving),
                ));
            admitted("gather", stated, memory, observer, &mut gather_held)?;
        }
        let second = harvest::distinct_relations(
            carried,
            &bases,
            pair,
            workers,
            surviving.len(),
            Some(&surviving),
            memory,
            |relation| relation::Placed::of(relation, &bases),
        );
        let placed = match second {
            Ok((placed, _)) => placed,
            Err(error) => {
                return harvest_error(error, observer);
            }
        };
        // The highest special q of a relation read, or the last below
        // `q_lower` if that is higher: a relation names its special q only
        // above the base, and a run resumed is told where to start.
        let highest_q = highest.into_inner().max(q_lower.saturating_sub(1));
        (InHand::Placed(placed), highest_q)
    };
    // A sample measures collection and stops: its harvest is a bounded slice,
    // never a matrix.
    if sample {
        return Ok(None);
    }
    // Dependencies kept are of these relations, whatever is sieved after, and
    // a square root is cheaper than the matrix that would find another.
    if !kept.is_empty() {
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::DependenciesImported {
                dependencies: kept.len(),
            },
        );
        let factor = first_split(
            n,
            pair,
            kept,
            KeptDependency::pairs,
            workers,
            parameters.roots_override,
            observer,
        );
        if factor.is_some() {
            return Ok(factor);
        }
    }
    // Filtering decides whether the harvest is enough: singleton pruning and
    // merges take rows and columns away together, so the excess that survives
    // is not the excess collection counted. A shortfall is gathered at these
    // parameters, resuming above the last q drawn, rather than by widening,
    // which doubles every bound and discards the harvest.
    let mut top_ups = 0;
    // Relations given and found short are a harvest cut short, and going on
    // with it is the harvest itself, not a top-up of it.
    let mut cut_short = !carried.is_empty();
    // The layout, the rows and the filtering are made again after every
    // top-up, since a top-up adds columns as well as rows: at most
    // `TOP_UPS + 1` times, and once more for a harvest cut short, each over
    // every relation in hand.
    // The filtered matrix and the memory charged for it, held together as
    // long as the matrix is.
    let (reduced, _filter_held, pairs) = loop {
        if observer.called_off() {
            return Ok(None);
        }
        let (layout, pairs, rows) = in_hand.rows(&bases, workers);
        let width = layout.width();
        drop(layout);
        // The rows are the matrix's now and the filter states them; the
        // gather's charge comes down to the pairs.
        if let Some(held) = gather_held.as_mut() {
            held.shrink_to((pairs.len() * std::mem::size_of::<(i128, i128)>()) as u64);
        }
        // Singleton pruning, clique removal and fill-ordered merges. Each
        // surviving row carries the original relations it sums, so a dependency
        // expands by symmetric difference. The matrix that decided the harvest
        // is enough is the one solved.
        let matrix = SparseMatrix::new(width, rows);
        let (reduced, held) =
            filtered_within(matrix, parameters.merge_bound, workers, memory, observer)?;
        let shortfall = (reduced.live_columns() + 1).saturating_sub(reduced.rows().len());
        if shortfall == 0 || (top_ups == TOP_UPS && !cut_short) {
            break (reduced, held, pairs);
        }
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::ShortfallTopUp {
                rows: reduced.rows().len(),
                columns: reduced.live_columns(),
            },
        );
        // The caller asked to be told rather than served: sieving the
        // difference here is one machine doing what the others were for.
        if gather_only {
            return Ok(None);
        }
        if cut_short {
            (sieve_workers, _sieve_held) =
                super::sieve_workers(&bases, plan.region, workers, memory, observer)
                    .map_err(|_| AttemptError::Memory)?;
            cut_short = false;
        } else {
            top_ups += 1;
        }
        // Ask for the shortfall with the same proportional margin again, so
        // a second miss is unlikely rather than merely possible.
        let wanted = shortfall + extra_relations(bases.columns());
        q_lower = highest_q.saturating_add(1);
        // The collector continues this harvest, its pairs and its graph: a
        // fresh one would keep again a pair found under another in-base q.
        // Only a harvest's survivors were placed, and they gave their names
        // to the rows, so a harvest read from files is read again, whole.
        let prior = match &mut in_hand {
            InHand::Relations(relations) => std::mem::take(relations),
            InHand::Placed(_) => {
                match harvest::distinct_relations(
                    carried,
                    &bases,
                    pair,
                    workers,
                    pairs.len(),
                    None,
                    memory,
                    |relation| relation,
                ) {
                    Ok((relations, _)) => relations,
                    Err(error) => {
                        return harvest_error(error, observer);
                    }
                }
            }
        };
        // The count of relations in hand before more are sieved.
        let harvested = prior.len();
        let more = relation_collection::collect(
            pair,
            &bases,
            &plan,
            q_lower,
            parameters.q_budget,
            prior,
            wanted,
            sieve_workers,
            |lower, wanted| special_q::special_qs(pair.algebraic(), &bases, lower, wanted),
            observer,
            &mut scratches,
        );
        if let Some(&(_, _, error)) = more.refusals.first() {
            return Err(error.into());
        }
        // Nothing more at these parameters, the supply above this q dry or
        // the q budget spent: either way the answer is widening.
        let dry = more.relations.len() == harvested;
        in_hand = InHand::Relations(more.relations);
        // A collection called off found nothing more for that reason, and
        // its supply is not dry.
        if observer.called_off() {
            return Ok(None);
        }
        if dry {
            break (reduced, held, pairs);
        }
        highest_q = more.highest_q;
    };
    drop(in_hand);
    drop(bases);
    drop(scratches);
    drop(_sieve_held);
    observer.observe(
        progress::Algorithm::NumberFieldSieve,
        progress::Milestone::MatrixBuilt {
            rows: reduced.rows().len(),
            columns: reduced.live_columns(),
            nonzeros: reduced.nonzeros(),
        },
    );
    // Live columns, not the packed width: filtering leaves each eliminated
    // column empty in place.
    if reduced.rows().len() <= reduced.live_columns() {
        return Ok(None); // no dependency guaranteed; widen and retry
    }
    // The sparse solver first, Block Lanczos (Montgomery, *A block Lanczos
    // algorithm for finding dependencies over GF(2)*, EUROCRYPT '95, LNCS
    // 921, 106–120) or block Wiedemann where named, the exact solver behind
    // it: a sparse method scales, but it can decline, and its dependencies
    // can all be dull. The square root checks the congruence exactly.
    let resolve = |sets: Vec<Vec<usize>>| -> Option<BigUint> {
        // Reported where both solvers' dependencies funnel through.
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::DependenciesFound { count: sets.len() },
        );
        // Hold sets over filtered rows; expand an offer only if the observer
        // reads it. The square root expands separately when its turn comes.
        // For N original relations, C composition entries and E emitted
        // indices, expansion initializes and scans ceil(N/64) scratch words,
        // toggles C bits and emits E row indices. Ignoring the offer does
        // none of that work. A consuming keeper reads pairs off the indices;
        // a root collects its pairs. Neither retains this offer's expansion
        // across the batch. Check cancellation before each offer and before
        // publishing the batch as complete.
        for (index, set) in sets.iter().enumerate() {
            if observer.called_off() {
                return None;
            }
            offer_dependency(index, || reduced.expand(set), &pairs, observer);
        }
        if observer.called_off() {
            return None;
        }
        observer.dependencies_kept(sets.len());
        first_split(
            n,
            pair,
            &sets,
            |set| Ok(reduced.expand(set).iter().map(|&row| pairs[row]).collect()),
            workers,
            parameters.roots_override,
            observer,
        )
    };

    if observer.called_off() {
        return Ok(None);
    }
    // A row with no entries left is already a dependency, of the relations
    // filtering merged into it, and when every row is one no solver has
    // anything to do.
    if reduced.nonzeros() == 0 {
        return Ok(resolve(
            (0..reduced.rows().len()).map(|row| vec![row]).collect(),
        ));
    }
    // A solve in stages takes the matrix from here, with what its
    // dependencies will need.
    if observer.hand_off(
        reduced.matrix(),
        &mut (0..reduced.rows().len()).map(|row| reduced.composition(row)),
        &mut pairs.iter().copied(),
    ) {
        return Ok(None);
    }
    // A decline is a property of the starting block, not of the matrix, so
    // try a few: past `DENSE_SOLVER_LIMIT` columns the alternative is
    // widening, which redoes the whole sieve.
    //
    // Lanczos unless the caller names Wiedemann: it is the fewer products,
    // and Wiedemann as it stands holds more, not less.
    let solver = parameters.solver_override.unwrap_or(Solver::Lanczos);
    for restart in 0..SOLVER_RESTARTS {
        let seed = SOLVER_SEED.wrapping_add(restart);
        let mut rng = crate::rng::seeded_rng(seed);
        // The applies are memory-bound XOR gathers; rump fans them out
        // only when each thread gets thousands of folds, so the ceiling
        // is safe to pass whole.
        let sets = match solver {
            Solver::Lanczos => {
                block_lanczos_dependencies_sparse(reduced.matrix(), &mut rng, workers.count())
            }
            Solver::Wiedemann => {
                block_wiedemann_dependencies_sparse(reduced.matrix(), &mut rng, workers.count())
            }
        };
        let Some(sets) = sets else {
            continue;
        };
        if let Some(factor) = resolve(sets) {
            return Ok(Some(factor));
        }
        // It produced dependencies and none was interesting. Another block
        // would produce a different basis of the same space, which is a
        // weaker hand than widening.
        break;
    }
    // Called off meanwhile, as a batch kept for another's roots calls the
    // run off: no other solver on this matrix.
    if observer.called_off() {
        return Ok(None);
    }
    // The cubic solver only on a narrow matrix; past the limit, `None` widens
    // and retries.
    if reduced.live_columns() > DENSE_SOLVER_LIMIT {
        return Ok(None);
    }
    Ok(resolve(dense_dependencies(&reduced)))
}

/// The null space of a filtered matrix by the dense solver, over its live
/// columns alone. Filtering leaves each eliminated column empty at its
/// place in the width it was given, so rows packed over that width are
/// `rows × columns` bits, the base's whole width whatever the live count;
/// here the live columns are renumbered in order and the rows packed over
/// them, `rows × live` bits. [`DENSE_SOLVER_LIMIT`] bounds the live width
/// alone: the rows are the filtered matrix's, which the excess does not
/// bound, since the surplus is purged before the merges shrink the live
/// columns, and the solver's work is its `rows × live` pivots over
/// `(rows + live)/64` words each, with a workspace of `rows × (live + rows)`
/// bits beside the packed input. The dependencies are over the filtered
/// rows, as the sparse solvers' are.
pub(super) fn dense_dependencies(reduced: &rump::gf2::FilteredMatrix) -> Vec<Vec<usize>> {
    let width = reduced.columns();
    let mut renumbered = vec![u32::MAX; width];
    for row in reduced.rows() {
        for &column in row {
            renumbered[column as usize] = 0;
        }
    }
    let mut next = 0u32;
    for column in &mut renumbered {
        if *column != u32::MAX {
            *column = next;
            next += 1;
        }
    }
    let live_columns = next as usize;
    debug_assert_eq!(live_columns, reduced.live_columns());
    let words = live_columns.div_ceil(64);
    let packed: Vec<Vec<u64>> = reduced
        .rows()
        .iter()
        .map(|row| {
            let mut bits = vec![0u64; words];
            for &column in row {
                let at = renumbered[column as usize] as usize;
                bits[at / 64] |= 1u64 << (at % 64);
            }
            bits
        })
        .collect();
    dense_null_space(&packed, live_columns)
}

/// Offer one dependency without expanding it until its first pair is read.
/// Observers that keep nothing, or decline this index, pay no expansion.
/// Once requested, the full symmetric difference is still needed, exactly
/// once for this offer; pair mapping then follows the consumer's reads.
fn offer_dependency(
    index: usize,
    expand: impl FnOnce() -> Vec<usize>,
    pairs: &[(i128, i128)],
    observer: &dyn progress::Observer,
) {
    let mut expanded = std::iter::once_with(expand).flatten().map(|row| pairs[row]);
    observer.keep_dependency(index, &mut expanded);
}

/// The divisor from the first of `dependencies`, in order, whose square
/// roots split `n`; `expand` makes of each its pairs `(a, b)`.
///
/// [`ROOTS_AT_ONCE`] dependencies at a time, the workers divided between
/// them where there are several (a caller may ask for several, `roots`).
/// The winner is the first in order that yields a factor, so concurrency
/// never changes the answer, and the dependencies after it are called off,
/// as all are once the observer calls the run off.
pub(super) fn first_split<T: Sync>(
    n: &BigUint,
    pair: &PolynomialPair,
    dependencies: &[T],
    expand: impl Fn(&T) -> Result<Vec<(i128, i128)>, String> + Sync,
    workers: Parallelism,
    roots: Option<usize>,
    observer: &dyn progress::Observer,
) -> Option<BigUint> {
    let concurrent_roots = roots.unwrap_or(ROOTS_AT_ONCE).max(1);
    for (chunk, batch) in dependencies.chunks(concurrent_roots).enumerate() {
        if observer.called_off() {
            return None;
        }
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::SquareRootStarted {
                dependency: chunk * concurrent_roots + 1,
                of: dependencies.len(),
            },
        );
        let concurrent = workers.count().min(batch.len()).max(1);
        let lane = crate::Parallelism::Fixed(
            std::num::NonZeroUsize::new(concurrent).expect("at least one"),
        );
        // The outer worker occupies a thread while its inner square-root
        // jobs run, so it is subtracted to keep nested pools within the
        // caller's ceiling. With one lane `find_ordered` runs inline and
        // nests no thread.
        let per_root = if concurrent == 1 {
            workers.count()
        } else {
            (workers.count() / concurrent).saturating_sub(1).max(1)
        };
        let root_workers =
            crate::Parallelism::Fixed(std::num::NonZeroUsize::new(per_root).expect("at least one"));
        let numbered: Vec<(usize, &T)> = batch
            .iter()
            .enumerate()
            .map(|(offset, candidate)| (chunk * concurrent_roots + offset + 1, candidate))
            .collect();
        let factor = lane.find_ordered(&numbered, |&(number, candidate), beaten| {
            let called_off = || beaten() || observer.called_off();
            if called_off() {
                return None;
            }
            // A dependency that will not read is passed over, as one that
            // is no square is.
            let pairs = match expand(candidate) {
                Ok(pairs) => pairs,
                Err(reason) => {
                    observer.observe(
                        progress::Algorithm::NumberFieldSieve,
                        progress::Milestone::DependencyUnreadable {
                            dependency: number,
                            reason,
                        },
                    );
                    return None;
                }
            };
            // The lane's threads are the root's, rump's fan-outs with them.
            let outcome = rump::parallelism::with_budget(root_workers.count(), || {
                algebraic_square_root::congruence(pair, n, &pairs, root_workers, &called_off)
            });
            use algebraic_square_root::{Declined, Outcome};
            match outcome {
                // f'(m) shared a factor with n: an answer, not an
                // obstacle.
                Outcome::Factor(factor) => Some(factor),
                Outcome::Congruence(congruence) => split(n, &congruence),
                Outcome::Declined(Declined::CalledOff) => None,
                Outcome::Declined(why) => {
                    observer.observe(
                        progress::Algorithm::NumberFieldSieve,
                        progress::Milestone::DependencyDeclined {
                            dependency: number,
                            reason: why.to_string(),
                        },
                    );
                    None
                }
            }
        });
        if factor.is_some() {
            return factor;
        }
    }
    None
}

/// Square roots run at once on a host: one.
///
/// Each dependency splits `n` with about even odds, so the roots taken in
/// order cost two on average and `L` at once cost `L` always; and a root's
/// own products fill the host (each is one packed product, rump's
/// `poly::kronecker`), so several at once cost their CPU for little wall. A
/// default, not a bound: the caller may name another count.
const ROOTS_AT_ONCE: usize = 1;

/// `gcd(u ∓ v, n)`, if either is proper.
fn split(n: &BigUint, congruence: &algebraic_square_root::Congruence) -> Option<BigUint> {
    let (u, v) = (&congruence.algebraic, &congruence.rational);
    let difference = if u >= v { u.sub(v) } else { v.sub(u) };
    let sum = u.add(v).rem(n);

    [gcd(&difference, n), gcd(&sum, n)]
        .into_iter()
        .find(|candidate| *candidate > BigUint::one() && *candidate < *n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::Mutex;

    #[test]
    fn gather_admission_retains_its_charge_across_stage_changes() {
        let memory = Memory::of(100);
        let other = memory.reserve(20).unwrap();
        let mut held = None;
        admitted("survivors", 40, Some(&memory), &progress::Silent, &mut held).unwrap();
        // Only the increase is needed: reserving a second 80-byte charge
        // before releasing the first would refuse this exact fit.
        admitted("cliques", 80, Some(&memory), &progress::Silent, &mut held).unwrap();
        assert_eq!(memory.standing().1, 100);
        assert!(matches!(
            admitted("gather", 81, Some(&memory), &progress::Silent, &mut held),
            Err(AttemptError::Memory)
        ));
        assert_eq!(held.as_ref().unwrap().bytes(), 80);
        assert!(
            memory.reserve(1).is_err(),
            "refusal retains the live charge"
        );
        admitted("gather", 30, Some(&memory), &progress::Silent, &mut held).unwrap();
        assert_eq!(memory.standing().1, 50);
        drop(held);
        assert_eq!(memory.standing().1, other.bytes());
    }

    #[test]
    fn gathered_survivors_rechecks_an_underestimated_reservation() {
        #[derive(Default)]
        struct Watching(Mutex<Vec<progress::Milestone>>);
        impl progress::Observer for Watching {
            fn observe(&self, _: progress::Algorithm, milestone: progress::Milestone) {
                self.0.lock().unwrap().push(milestone);
            }
        }

        let workers = Parallelism::Fixed(std::num::NonZeroUsize::new(1).unwrap());
        for fits in [false, true] {
            // Two imported rows, with spare capacity in both input vectors.
            // No beyond-base columns: both rows survive if filtering runs.
            let mut sparse = Vec::with_capacity(4);
            let mut left_out = Vec::with_capacity(4);
            for a in [1, 2] {
                sparse.push(survivors::Sparse::of(
                    &relation::Relation {
                        a,
                        b: 1,
                        rational_negative: false,
                        norm_negative: false,
                        rational: Vec::new(),
                        algebraic: Vec::new(),
                        large_rationals: Vec::new(),
                        large_algebraics: Vec::new(),
                        special_q: None,
                    },
                    &mut left_out,
                ));
            }
            left_out.push(0);
            let required = (sparse.capacity() * std::mem::size_of::<survivors::Sparse>()
                + left_out.capacity() * std::mem::size_of::<u64>())
                as u64
                + survivors::sorting_bytes(sparse.len());
            // The earlier admission allowed only one row and its workspace.
            let initial =
                std::mem::size_of::<survivors::Sparse>() as u64 + survivors::sorting_bytes(1);
            let memory = Memory::of(required - u64::from(!fits));
            let mut held = memory.reserve(initial).unwrap();
            let observer = Watching::default();
            let result = gathered_survivors(sparse, left_out, workers, Some(&mut held), &observer);
            if fits {
                assert_eq!(result.unwrap().len(), 2);
                assert_eq!(held.bytes(), required);
                assert!(observer.0.lock().unwrap().is_empty());
            } else {
                assert!(matches!(result, Err(AttemptError::Memory)));
                assert_eq!(held.bytes(), initial, "refusal keeps the prior charge");
                assert!(matches!(
                    observer.0.lock().unwrap().as_slice(),
                    [progress::Milestone::MemoryRefused {
                        stage: "survivors",
                        ..
                    }]
                ));
            }
            assert_eq!(memory.standing().1, held.bytes());
            drop(held);
            assert_eq!(memory.standing().1, 0);
        }
    }

    /// Ignored offers do no expansion; partial and full consumers expand
    /// once and receive the same ordered pairs. Silent uses the actual
    /// default callback, while Taking can discard or consume the offer.
    #[test]
    fn dependency_expansion_waits_for_the_observer_to_read() {
        struct Taking {
            count: usize,
            kept: Mutex<Vec<(i128, i128)>>,
        }
        impl progress::Observer for Taking {
            fn observe(&self, _: progress::Algorithm, _: progress::Milestone) {}

            fn keep_dependency(&self, index: usize, pairs: &mut dyn Iterator<Item = (i128, i128)>) {
                assert_eq!(index, 7);
                self.kept.lock().unwrap().extend(pairs.take(self.count));
            }
        }

        let pairs = [(10, 20), (30, 40), (50, 60)];
        let expansions = Cell::new(0);
        let expand = || {
            expansions.set(expansions.get() + 1);
            vec![2, 0, 1]
        };
        offer_dependency(7, expand, &pairs, &progress::Silent);
        assert_eq!(expansions.get(), 0, "the default observer keeps nothing");
        for count in [0, 1, usize::MAX] {
            expansions.set(0);
            let observer = Taking {
                count,
                kept: Mutex::new(Vec::new()),
            };
            offer_dependency(7, expand, &pairs, &observer);
            assert_eq!(expansions.get(), usize::from(count != 0));
            let expected: Vec<_> = [(50, 60), (10, 20), (30, 40)]
                .into_iter()
                .take(count)
                .collect();
            assert_eq!(*observer.kept.lock().unwrap(), expected);
        }
    }
}
