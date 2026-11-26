//! Sieving each polynomial's `g(x)` for smooth values.
//!
//! Trial division costs about `π(Y)` operations per candidate; the sieve costs
//! `log log Y`, because the factor base's roots name in advance the positions
//! where each `p` divides (Pomerance, *A Tale of Two Sieves*, Notices AMS 43
//! (1996)).
//!
//! - **Logarithms, not division.** Each hit adds `⌊log₂ p⌉` to a byte, and a
//!   position whose total comes within `tolerance` of `log₂|g(x)|` is
//!   reported. Reports are then confirmed by division; the sieve is a filter.
//! - **Blocks.** Each polynomial's interval is swept in cache-sized pieces,
//!   and the bar is recomputed per block because `|g|` varies across the
//!   interval: it is smallest where `g` crosses zero.
//! - **Workers.** Polynomials are the unit of parallelism: they share only the
//!   read-only base, so [`collect`] hands them to a pool and merges the
//!   results back into polynomial order.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::progress::{Algorithm, Milestone, Observer};
use crate::Parallelism;

#[cfg(test)]
use super::confirmation::examine;
use super::confirmation::{confirm_progression_outer, ConfirmationOrder};
use super::factor_base::FactorBase;
use super::large_prime::Tally;
use super::polynomial_family::{Polynomial, Positions, Unit};
use super::relation::{Clock, QuadraticSieveStats, Relation, RelationBatch};

/// Positions swept between threshold recomputations: 32 KiB of `u8`, sized
/// for L1.
pub(super) const BLOCK: usize = 1 << 15;

/// One hit of a modulus at least a block long: where it lands in its block,
/// the log it credits, and which progression it is.
#[derive(Clone, Copy)]
struct Hit {
    offset: u16,
    log: u8,
    progression: u32,
}

/// One worker's buffers, reused for every polynomial it sweeps.
struct Scratch {
    /// The block's log credit.
    accumulator: Vec<u8>,
    /// Per block, the hits of moduli at least a block long.
    buckets: Vec<Vec<Hit>>,
    /// Per root of a smaller modulus, its next hit.
    next: Vec<i64>,
    /// Per position of the block, the report it belongs to, or
    /// `NOT_REPORTED`. Grown to a block the first time a base has a prime
    /// that long, and empty until then.
    reported: Vec<u32>,
}

/// Where a block's sweep records which of its reports a block-long prime
/// hit. The sweep is handed one only when the base has such a prime, so a
/// base without them pays nothing for the record.
struct Recorder<'a> {
    /// Per position of the block, the report it belongs to, or
    /// `NOT_REPORTED`; `NOT_REPORTED` everywhere between blocks.
    reported: &'a mut [u32],
    /// Per report so far, the primes recorded hitting it.
    lists: &'a mut Vec<Vec<u32>>,
}

/// What one polynomial's sweep found: the positions that cleared the bar, in
/// ascending order, and per position the base primes the sieve recorded
/// hitting it, ascending. Only primes at least a block long are recorded;
/// the smaller ones are cheaper to look for than to carry. `hints` is empty
/// when the base has no prime that long and holds one list per position
/// otherwise.
pub(super) struct Reports {
    pub(super) positions: Vec<i64>,
    pub(super) hints: Vec<Vec<u32>>,
}

/// A position that cleared no bar, in [`Scratch::reported`].
const NOT_REPORTED: u32 = u32::MAX;

impl Scratch {
    fn new() -> Self {
        Self {
            accumulator: vec![0u8; BLOCK],
            buckets: Vec::new(),
            next: Vec::new(),
            reported: Vec::new(),
        }
    }
}

/// How one interval is swept: the extent, the bar, the floor, the large-prime
/// cap, and whether the run is timed.
#[derive(Clone, Copy, Debug)]
pub struct SievePlan {
    /// `x` runs over `[−half_width, half_width]`, for every polynomial.
    pub half_width: i64,
    /// Which way round confirmation walks — see [`ConfirmationOrder`].
    pub confirmation: ConfirmationOrder,
    /// How far below `log₂|g(x)|` a position may fall and still be worth
    /// confirming: rounded logarithms, unsieved high prime powers, and moduli
    /// below the floor.
    pub tolerance: u8,
    /// Moduli below this are not sieved with; see [`SIEVE_FLOOR`].
    pub floor: u64,
    /// The largest prime a partial relation may leave over; one admits none.
    /// See [`super::large_prime`].
    pub large_prime_cap: u64,
    /// Whether the two timing fields are gathered — see [`Clock`].
    pub clock: Clock,
}

/// Moduli below this, primes or prime powers, are not sieved with.
///
/// A modulus `m` with `r` roots costs `r/m` writes per position, so the
/// smallest moduli are a large share of the writes for few bits. No credit is
/// restored for them: the tolerance absorbs it, and a position that leaned on
/// them for more is lost. `the_floor_costs_a_bounded_share_of_the_yield` holds
/// that loss under a twentieth.
pub const SIEVE_FLOOR: u64 = 30;

/// Sieves `x ∈ [−half_width, half_width]` and returns the relations, full and
/// partial, stopping once they make `wanted` matrix rows.
///
/// Units are drawn a batch at a time from `supply` and sieved in parallel; the
/// run stops on the first batch that carries the row count to `wanted`, or
/// when the supply runs dry. Batches start at the worker count and double, so
/// a run that needs few units does not draw many.
///
/// Polynomials are numbered in supply order, a family's members in its own
/// order. The result is the shortest prefix of the relations in
/// polynomial-then-`x` order that makes `wanted` rows
/// ([`super::large_prime::Tally`]), whatever the scheduling, with each
/// congruence once: a report of one already found is dropped, so the
/// earliest in that order is the one kept.
#[must_use]
pub fn collect(
    supply: impl Iterator<Item = Unit>,
    base: &FactorBase,
    plan: SievePlan,
    wanted: usize,
    workers: Parallelism,
    observer: &dyn Observer,
) -> RelationBatch {
    let mut batch_size = workers.count();

    let mut relations = Vec::new();
    let mut polynomials: Vec<Polynomial> = Vec::new();
    let mut census = QuadraticSieveStats::default();
    let mut supply = supply;
    let mut tally = Tally::default();

    while tally.rows() < wanted {
        let drawn: Vec<Unit> = supply.by_ref().take(batch_size).collect();
        batch_size = batch_size.saturating_mul(2);
        if drawn.is_empty() {
            break;
        }
        let (swept, spent) = sweep_batch(&drawn, base, plan, &tally, wanted, workers);
        census.absorb(spent);
        // Cut at the relation that makes the row count reach `wanted`. The
        // workers stopped once their tally, every report of every unit they
        // completed, reached it; those units are the prefix returned. This
        // pass counts the same set over the same prefix, in order, and the
        // count never falls as reports are added, so it reaches `wanted`
        // inside the prefix.
        'units: for (polynomial, found) in swept {
            let offset = polynomials.len();
            polynomials.push(polynomial);
            for mut relation in found {
                relation.polynomial += offset;
                if tally.add(&relation) {
                    relations.push(relation);
                }
                if tally.rows() >= wanted {
                    break 'units;
                }
            }
        }
        // One milestone per batch, from the coordinating thread.
        observer.observe(
            Algorithm::QuadraticSieve,
            Milestone::PolynomialsSieved {
                relations: tally.rows(),
                target: wanted,
                polynomials: polynomials.len(),
            },
        );
    }
    RelationBatch {
        relations,
        polynomials,
        census,
    }
}

/// What sweeping one unit produced: its polynomial, and its relations
/// numbered zero.
type Swept = (Polynomial, Vec<Relation>);

/// Sieves one batch of units across the machine, returning a prefix of them
/// in order.
fn sweep_batch(
    units: &[Unit],
    base: &FactorBase,
    plan: SievePlan,
    carried: &Tally,
    wanted: usize,
    workers: Parallelism,
) -> (Vec<Swept>, QuadraticSieveStats) {
    let cursor = AtomicUsize::new(0);
    // Count the union with earlier batches, so cross-batch partial pairs
    // count too. Borrow their immutable identities; only this batch's new
    // congruences need owned copies. Completion order does not change the
    // union, and the batch-owned sets die before the ordered coordinator pass.
    let tally = std::sync::Mutex::new(carried.batch());
    let gathered = AtomicUsize::new(carried.rows());
    let workers = workers.count().min(units.len().max(1));

    /// One worker's haul: its units tagged by index, and what it spent.
    type Haul = (Vec<(usize, Swept)>, QuadraticSieveStats);

    let hauls: Vec<Haul> = sieve_workers(workers, || {
        // One accumulator per worker, reused for every block it
        // sweeps; the base is read only.
        let mut scratch = Scratch::new();
        let mut mine = Vec::new();
        let mut census = QuadraticSieveStats::default();
        loop {
            if gathered.load(Ordering::Relaxed) >= wanted {
                break;
            }
            let index = cursor.fetch_add(1, Ordering::Relaxed);
            let Some(unit) = units.get(index) else {
                break;
            };
            let Some((polynomial, positions)) = unit.build(base) else {
                census.unbuildable += 1;
                continue;
            };
            let found = run(
                &polynomial,
                base,
                &positions,
                plan,
                &mut scratch,
                &mut census,
            );
            // One lock a unit, so that the stop sees the rows the
            // partials really make rather than the fulls alone.
            // Inside it each report is hashed; those absent
            // from the prior tally have their exponent vectors
            // copied into the batch's set.
            let mut counted = tally.lock().expect("no worker panics holding it");
            for relation in &found {
                counted.add(relation);
            }
            gathered.store(counted.rows(), Ordering::Relaxed);
            drop(counted);
            mine.push((index, (polynomial, found)));
        }
        (mine, census)
    });

    // Merge in unit order. A worker checks the count before it takes an index,
    // so the indices handed out are `0..m` for some `m`, and each is swept to
    // completion before the workers join. The merged list is therefore a
    // prefix of the batch, in order, however the threads were scheduled.
    let mut census = QuadraticSieveStats::default();
    let mut ordered: Vec<(usize, Swept)> = Vec::new();
    for (mine, spent) in hauls {
        ordered.extend(mine);
        census.absorb(spent);
    }
    ordered.sort_unstable_by_key(|(index, _)| *index);
    (
        ordered.into_iter().map(|(_, swept)| swept).collect(),
        census,
    )
}

/// Each sieve worker owns one thread of the ceiling. Nested arithmetic
/// runs inline in that worker instead of claiming the whole machine.
fn sieve_workers<R: Send>(count: usize, work: impl Fn() -> R + Sync) -> Vec<R> {
    std::thread::scope(|scope| {
        let work = &work;
        let handles: Vec<_> = (0..count)
            .map(|_| scope.spawn(move || rump::parallelism::with_budget(1, work)))
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a sieving worker panicked"))
            .collect()
    })
}

/// Sieves one polynomial across the whole interval and confirms its reports.
///
/// Every relation it holds, numbered zero: cutting to `wanted` is
/// [`collect`]'s job once the results are back in order.
fn run(
    polynomial: &Polynomial,
    base: &FactorBase,
    positions: &[Positions],
    plan: SievePlan,
    scratch: &mut Scratch,
    census: &mut QuadraticSieveStats,
) -> Vec<Relation> {
    census.polynomials += 1;
    let reports = sweep_reports(polynomial, base, positions, plan, scratch, census);
    if reports.positions.is_empty() {
        return Vec::new();
    }
    let started = (plan.clock == Clock::On).then(std::time::Instant::now);
    let found = match plan.confirmation {
        ConfirmationOrder::ProgressionOuter => confirm_progression_outer(
            polynomial,
            base,
            positions,
            &reports,
            plan.large_prime_cap,
            census,
        ),
        // The oracle: one full base walk per report, absent from a release
        // build with its variant. Reports ascend across the blocks and each
        // is decided independently, so the output order is the same.
        #[cfg(test)]
        ConfirmationOrder::ReportOuter => reports
            .positions
            .iter()
            .filter_map(|&x| examine(polynomial, base, positions, x, plan.large_prime_cap))
            .inspect(|relation| {
                if relation.is_full() {
                    census.confirmed += 1;
                } else {
                    census.partials += 1;
                }
            })
            .collect(),
    };
    if let Some(started) = started {
        census.confirming_nanos += started.elapsed().as_nanos() as u64;
    }
    found
}

/// Every report of one polynomial's interval, in ascending `x`: the sweep
/// alone, with confirmation left to the caller's chosen order.
fn sweep_reports(
    polynomial: &Polynomial,
    base: &FactorBase,
    positions: &[Positions],
    plan: SievePlan,
    scratch: &mut Scratch,
    census: &mut QuadraticSieveStats,
) -> Reports {
    let mut reports = Vec::new();
    // Per report, the base primes whose hits the sieve recorded there,
    // ascending: confirmation divides by those instead of looking for them.
    let mut hints: Vec<Vec<u32>> = Vec::new();
    let start = -plan.half_width;
    let blocks = (2 * plan.half_width as usize + 1).div_ceil(BLOCK);
    // A modulus at least a block long lands at most once a block, so its
    // hits are placed in per-block buckets once per polynomial rather than
    // looked for in every block. Every other root carries its next hit from
    // block to block: one reduction per root per polynomial.
    let filled = (plan.clock == Clock::On).then(std::time::Instant::now);
    let Scratch {
        accumulator,
        buckets,
        next,
        reported,
    } = scratch;
    if buckets.len() < blocks {
        buckets.resize_with(blocks, Vec::new);
    }
    for bucket in buckets.iter_mut() {
        bucket.clear();
    }
    next.clear();
    for (index, (progression, places)) in base.progressions().zip(positions).enumerate() {
        let modulus = progression.modulus as i64;
        for &root in places.offsets() {
            let mut position = start + (root as i64 - start).rem_euclid(modulus);
            if progression.modulus < BLOCK as u64 {
                next.push(position);
                continue;
            }
            while position <= plan.half_width {
                let offset = (position - start) as usize;
                buckets[offset / BLOCK].push(Hit {
                    offset: (offset % BLOCK) as u16,
                    log: progression.log,
                    progression: index as u32,
                });
                census.writes += 1;
                position += modulus;
            }
        }
    }
    if let Some(filled) = filled {
        census.sieving_nanos += filled.elapsed().as_nanos() as u64;
    }
    // Only a prime's hit becomes a hint, so a base whose primes all fall
    // short of a block records nothing, however its powers fall.
    let block_long_prime = base
        .primes
        .last()
        .is_some_and(|prime| prime.modulus >= BLOCK as u64);
    if block_long_prime && reported.len() < BLOCK {
        reported.resize(BLOCK, NOT_REPORTED);
    }
    let mut recorder = block_long_prime.then_some(Recorder {
        reported: reported.as_mut_slice(),
        lists: &mut hints,
    });
    let mut low = start;
    for bucket in &buckets[..blocks] {
        let span = BLOCK.min((plan.half_width - low + 1) as usize);
        sweep(
            base,
            positions,
            low,
            span,
            plan,
            accumulator,
            next,
            bucket,
            recorder.as_mut(),
            polynomial,
            &mut reports,
            census,
        );
        low += span as i64;
    }
    Reports {
        positions: reports,
        hints,
    }
}

/// How many of a block's `span` positions a residue class lands on, given
/// `position`, where the class first lands in that block.
///
/// Exact, not `span / modulus`. The division is skipped when the class misses
/// the block or the modulus is at least the span, so it costs at most one
/// division per root per block and nothing per hit.
fn hits_in_block(position: usize, span: usize, modulus: u64) -> u64 {
    if position >= span {
        0
    } else if modulus >= span as u64 {
        1
    } else {
        1 + (span as u64 - 1 - position as u64) / modulus
    }
}

// A batched smoothness pre-filter (Bernstein's remainder tree over the base's
// prime product) is not used: survivors are too sparse per block for a batch
// to amortize it.

/// Sieves one block of one polynomial and appends the positions that clear the
/// bar to `reports`.
#[allow(clippy::too_many_arguments)]
fn sweep(
    base: &FactorBase,
    positions: &[Positions],
    low: i64,
    span: usize,
    plan: SievePlan,
    accumulator: &mut [u8],
    next: &mut [i64],
    bucket: &[Hit],
    mut recorder: Option<&mut Recorder<'_>>,
    polynomial: &Polynomial,
    reports: &mut Vec<i64>,
    census: &mut QuadraticSieveStats,
) {
    accumulator[..span].fill(0);
    census.positions += span as u64;
    let timed = plan.clock == Clock::On;
    // Outside both timed regions: the bar is neither sieving nor confirming.
    let threshold = block_threshold(polynomial, low, span as i64, plan.tolerance);
    let sieve_started = timed.then(std::time::Instant::now);

    let mut roots = next.iter_mut();
    for (progression, places) in base.progressions().zip(positions) {
        if progression.modulus >= BLOCK as u64 {
            continue;
        }
        let skipped = progression.modulus < plan.floor;
        let modulus = progression.modulus as i64;
        let log = progression.log;
        for (_, next) in places.offsets().iter().zip(roots.by_ref()) {
            // This root's first position in the block.
            let mut position = *next - low;
            let hits = hits_in_block(position as usize, span, progression.modulus);
            *next += hits as i64 * modulus;
            if skipped {
                census.writes_skipped += hits;
                continue;
            }
            census.writes += hits;
            while (position as usize) < span {
                let slot = &mut accumulator[position as usize];
                *slot = slot.saturating_add(log);
                position += modulus;
            }
        }
    }
    // The large moduli's hits in this block. Saturating additions of
    // nonnegative logs commute, so the order the credit arrives in does not
    // change a total.
    for hit in bucket {
        let slot = &mut accumulator[hit.offset as usize];
        *slot = slot.saturating_add(hit.log);
    }

    if let Some(started) = sieve_started {
        census.sieving_nanos += started.elapsed().as_nanos() as u64;
    }

    let confirm_started = timed.then(std::time::Instant::now);
    let first = reports.len();
    for (offset, &total) in accumulator[..span].iter().enumerate() {
        if total < threshold {
            continue;
        }
        census.reports += 1;
        // Confirmed later, once per polynomial, by the caller.
        if let Some(recorder) = recorder.as_mut() {
            recorder.reported[offset] = (reports.len() - first) as u32;
            recorder.lists.push(Vec::new());
        }
        reports.push(low + offset as i64);
    }
    if let Some(recorder) = recorder.as_mut().filter(|_| reports.len() > first) {
        // The block's bucket again, now that the reports are known: a hit on
        // a reported position names a prime dividing its value, which
        // confirmation takes instead of looking for it. Primes are a prefix
        // of the progressions, so a power's hit is left out.
        for hit in bucket {
            let report = recorder.reported[hit.offset as usize];
            if report != NOT_REPORTED && (hit.progression as usize) < base.primes.len() {
                recorder.lists[first + report as usize].push(hit.progression);
            }
        }
        for &x in &reports[first..] {
            recorder.reported[(x - low) as usize] = NOT_REPORTED;
        }
    }
    if let Some(started) = confirm_started {
        census.confirming_nanos += started.elapsed().as_nanos() as u64;
    }
}

/// The bar a position must clear in this block.
///
/// `g` is an upward parabola, so `|g|` on a block is smallest at an end or
/// next to a zero of `g`. The zeros are found in `f64`, which only selects the
/// integer positions evaluated exactly. Taking the minimum puts the bar at
/// or under the block's smallest magnitude, so the bar's placement bars no
/// smooth value; what can still leave one under the bar is the credit's
/// side: logs rounded to bits, prime powers above the base's unsieved, and
/// the primes below the floor never credited, which the tolerance is sized
/// against and does not prove away. A bar too low only costs confirmations.
fn block_threshold(polynomial: &Polynomial, low: i64, span: i64, tolerance: u8) -> u8 {
    let high = low + span - 1;
    let mut smallest = magnitude_bits(polynomial, low).min(magnitude_bits(polynomial, high));
    for interior in polynomial.interior_minima() {
        // The zero itself and the integers either side of it.
        for candidate in [interior - 1, interior, interior + 1] {
            if low <= candidate && candidate <= high {
                smallest = smallest.min(magnitude_bits(polynomial, candidate));
            }
        }
    }
    smallest.saturating_sub(tolerance)
}

/// The bit length of `|g(x)|`, `⌊log₂|g|⌋ + 1`, saturating into the byte
/// the sieve accumulates into: `⌈log₂|g|⌉` except at a power of two, where
/// it is one more, and 0 at zero.
///
/// Past 255 bits (`M·√(kn/2)` there means about 140 digits at the scheduled
/// intervals) the bar saturates at `255 − tolerance` while a smooth value's
/// credit saturates at 255: no smooth value is barred, but every position
/// whose credit passes the saturated bar is reported, so confirmation work
/// grows without bound. The sieve is not scaled for that regime.
fn magnitude_bits(polynomial: &Polynomial, x: i64) -> u8 {
    let (magnitude, _) = polynomial.evaluate(x);
    u8::try_from(magnitude.bits()).unwrap_or(u8::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qs::factor_base::{self, FactorBaseBuild};
    use crate::qs::polynomial_family;
    use rump::BigUint;
    /// A fixed worker count, without the `NonZeroUsize` ceremony at each site.
    fn fixed(count: usize) -> Parallelism {
        Parallelism::Fixed(
            std::num::NonZeroUsize::new(count).expect("test worker counts are not zero"),
        )
    }

    /// A [`SievePlan`] from its three numbers, with no partials and the clock
    /// on. Most tests pass a floor of zero, so that they need not account for
    /// the relations the floor loses.
    fn plan(half_width: i64, tolerance: u8, floor: u64) -> SievePlan {
        SievePlan {
            half_width,
            confirmation: ConfirmationOrder::default(),
            tolerance,
            floor,
            large_prime_cap: 1,
            clock: Clock::On,
        }
    }

    struct Setup {
        base: Box<factor_base::FactorBase>,
        units: Vec<Unit>,
        /// The units' polynomials in the order `collect` numbers them.
        polynomials: Vec<Polynomial>,
    }

    /// Enough units to cross several batch boundaries at small worker counts:
    /// each unit's polynomials are numbered from where its batch began, and a
    /// single batch would leave that offset untested.
    const UNITS: usize = 61;

    /// The classical polynomial and the families, their primes near half the
    /// bound. A family of one prime would have a single member and leave the
    /// member indexing untested, so the shape must have at least two.
    fn setup(text: &str, bound: u64) -> Setup {
        let n: BigUint = text.parse().expect("decimal digits");
        let multiplier = factor_base::choose_multiplier(&n, bound);
        let kn = n.mul(&BigUint::from_u64(multiplier));
        let shift = crate::qs::ceil_sqrt(&kn);
        let FactorBaseBuild::Base(base) = factor_base::build(&n, multiplier, bound) else {
            panic!("no small factor expected");
        };
        let shape = polynomial_family::Shape::for_target(2.0 * (bound as f64 / 2.0).ln(), &base)
            .expect("a shape");
        assert!(shape.s >= 2, "a one-prime family tests no member indexing");
        let mut units = vec![Unit::Single(polynomial_family::first(&kn, &shift))];
        units.extend(
            polynomial_family::Families::new(&kn, &base, shape)
                .take(UNITS - 1)
                .flat_map(Unit::members),
        );
        let mut polynomials = Vec::new();
        for unit in &units {
            polynomials.extend(unit.build(&base).map(|(polynomial, _)| polynomial));
        }
        Setup {
            base,
            units,
            polynomials,
        }
    }

    #[test]
    fn sieve_workers_keep_nested_arithmetic_on_their_own_thread() {
        let count = fixed(3).count();
        let workers = sieve_workers(count, || {
            let worker = std::thread::current().id();
            // Observe the actual fan-out, not the caller's thread-local
            // budget. This same launch boundary is used by sweep_batch.
            let nested =
                rump::parallelism::map_ordered(&[0; 8], 8, |_, _| std::thread::current().id());
            assert!(nested.iter().all(|&thread| thread == worker));
            worker
        });
        assert_eq!(workers.len(), count);
        assert_eq!(
            workers
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            count
        );
    }

    #[test]
    fn the_two_confirmation_orders_agree() {
        // Identical relations, factors, and order, not merely the same count.
        // Several sizes and both caps, because the two orders stop walking the
        // base at different points. The last row's bound is past a block, so
        // the progression-outer order divides by the sieve's recorded hits
        // there and the report-outer order looks for every prime itself.
        let mut crossed_a_block = false;
        for (text, bound, half_width) in [
            ("2301253", 1_500, 20_000i64),
            ("7737210821380255499", 2_000, 60_000),
            ("403731070084942565945717", 4_000, 120_000),
            ("49650422165633017980590555563", 8_000, 200_000),
            ("49650422165633017980590555563", 40_000, 200_000),
        ] {
            let setup = setup(text, bound);
            crossed_a_block |= setup
                .base
                .primes
                .last()
                .is_some_and(|prime| prime.modulus >= BLOCK as u64);
            for cap in [1, bound * 64] {
                let both: Vec<Vec<Relation>> = [
                    ConfirmationOrder::ProgressionOuter,
                    ConfirmationOrder::ReportOuter,
                ]
                .into_iter()
                .map(|order| {
                    collect(
                        setup.units.iter().cloned(),
                        &setup.base,
                        SievePlan {
                            confirmation: order,
                            large_prime_cap: cap,
                            ..plan(half_width, 10, 0)
                        },
                        usize::MAX,
                        fixed(1),
                        &crate::progress::Silent,
                    )
                    .relations
                })
                .collect();
                let (progression, report) = (&both[0], &both[1]);
                assert!(
                    !report.is_empty(),
                    "{text}: no relations at all, so the comparison proves nothing"
                );
                if cap > 1 {
                    assert!(
                        report.iter().any(|r| !r.is_full()),
                        "{text}: no partials, so the partial path is untested"
                    );
                }
                assert_eq!(
                    progression.len(),
                    report.len(),
                    "{text}: {} relations progression-outer against {} report-outer",
                    progression.len(),
                    report.len()
                );
                for (a, b) in progression.iter().zip(report) {
                    assert_eq!(
                        (a.x, a.polynomial, a.negative, &a.factors, a.large_prime),
                        (b.x, b.polynomial, b.negative, &b.factors, b.large_prime),
                        "{text}: the two orders built different relations"
                    );
                }
            }
        }
        assert!(
            crossed_a_block,
            "no base reached a block, so the recorded hits went untested"
        );
    }

    /// Every unit drawn twice, the copies in later batches and finishing in
    /// any order across workers: each congruence is kept once, from its
    /// earliest unit, so the relations are exactly the single supply's,
    /// partials included.
    #[test]
    fn a_congruence_found_twice_is_kept_once_from_its_earliest_unit() {
        let setup = setup("49650422165633017980590555563", 2_000);
        let plan = SievePlan {
            large_prime_cap: 2_000 * 64,
            ..plan(400_000, 10, 0)
        };
        let key = |r: &Relation| {
            (
                r.polynomial,
                r.x,
                r.negative,
                r.factors.clone(),
                r.large_prime,
            )
        };
        let once = collect(
            setup.units.iter().cloned(),
            &setup.base,
            plan,
            usize::MAX,
            fixed(1),
            &crate::progress::Silent,
        )
        .relations;
        assert!(
            once.iter().any(|r| !r.is_full()),
            "no partials, so their duplicates go untested"
        );
        for count in [1usize, 3, 8] {
            let twice = collect(
                setup.units.iter().chain(setup.units.iter()).cloned(),
                &setup.base,
                plan,
                usize::MAX,
                fixed(count),
                &crate::progress::Silent,
            )
            .relations;
            assert_eq!(
                twice.iter().map(key).collect::<Vec<_>>(),
                once.iter().map(key).collect::<Vec<_>>(),
                "{count} workers: a repeated congruence was kept, or the later copy"
            );
        }
    }

    #[test]
    fn threading_the_work_returns_what_a_sequential_sweep_would() {
        // `collect` returns the first `wanted` relations in (polynomial, x)
        // order at any worker count. The unbounded sweep must be sorted, and
        // every bounded request must be a prefix of it.
        let setup = setup("49650422165633017980590555563", 2_000);
        let all = collect(
            setup.units.iter().cloned(),
            &setup.base,
            plan(400_000, 10, 0),
            usize::MAX,
            Parallelism::Available,
            &crate::progress::Silent,
        );
        let all = all.relations;
        assert!(
            all.len() > 40,
            "only {} relations — too few to distinguish an ordered merge from \
             a lucky one",
            all.len()
        );
        assert!(
            all.windows(2)
                .all(|pair| (pair[0].polynomial, pair[0].x) < (pair[1].polynomial, pair[1].x)),
            "the merged sweep is not in (polynomial, x) order"
        );
        assert!(
            all.iter().map(|r| r.polynomial).max() > Some(0),
            "every relation came from the first polynomial — the merge across \
             polynomials is untested"
        );

        // Bounded requests at several worker counts: only the early stop can
        // let scheduling reach the answer. A worker abandoning a claimed index
        // is too narrow a race to provoke here; the contiguous prefix rests on
        // the argument at the merge in `sweep_batch`.
        let reference: Vec<(usize, i64)> = all.iter().map(|r| (r.polynomial, r.x)).collect();
        for wanted in [1usize, 2, 3, 7, 30, all.len() - 1, all.len()] {
            for count in [1usize, 2, 3, 5, 12, 16] {
                let bounded = collect(
                    setup.units.iter().cloned(),
                    &setup.base,
                    plan(400_000, 10, 0),
                    wanted,
                    fixed(count),
                    &crate::progress::Silent,
                );
                let bounded = bounded.relations;
                assert_eq!(
                    bounded.len(),
                    wanted,
                    "asked for {wanted} on {count} workers"
                );
                let got: Vec<(usize, i64)> = bounded.iter().map(|r| (r.polynomial, r.x)).collect();
                assert_eq!(
                    got,
                    reference[..wanted],
                    "{count} workers did not give the first {wanted}"
                );
            }
        }
    }

    #[test]
    fn the_threshold_never_rises_above_the_smallest_value_in_its_block() {
        // `g` crosses zero twice inside the sweep, and near the crossings `|g|`
        // is far below its value at the block's ends. Blocks are placed at
        // each polynomial's own zeros, since blocks far from them would pass
        // with `interior_minima` returning nothing.
        let setup = setup("49650422165633017980590555563", 1_000);
        let tolerance = 20u8;
        let span = 1_024i64;
        let mut blocks_over_a_zero = 0;

        for polynomial in &setup.polynomials {
            let zeros = polynomial.interior_minima();
            assert!(
                !zeros.is_empty(),
                "g always has two real roots: its discriminant is kn"
            );
            // Blocks straddling each zero, and a few well away from them.
            let mut lows: Vec<i64> = zeros
                .iter()
                .flat_map(|zero| [zero - span / 2, zero - span + 1, *zero, zero - span * 3])
                .collect();
            lows.extend([-400_000i64, -32_768, 0, 367_232]);

            for low in lows {
                let bar = block_threshold(polynomial, low, span, tolerance);
                let truth = (low..low + span)
                    .map(|x| magnitude_bits(polynomial, x))
                    .min()
                    .expect("non-empty block");
                assert!(
                    bar <= truth,
                    "bar {bar} exceeds the block's smallest value {truth} at \
                     low = {low}"
                );
                let ends =
                    magnitude_bits(polynomial, low).min(magnitude_bits(polynomial, low + span - 1));
                if ends.saturating_sub(tolerance) > bar {
                    // Consulting the interior lowered the bar here.
                    blocks_over_a_zero += 1;
                }
            }
        }
        assert!(
            blocks_over_a_zero > 10,
            "the interior lowered the bar in only {blocks_over_a_zero} blocks — \
             the case this test exists for is barely exercised, and it would \
             pass with `interior_minima` returning nothing"
        );
    }

    /// The classical polynomial of `kn = (b − 1)² + 1` with `b` of 55 bits
    /// has `g(−1) = −1`, which no prime credits: in the block holding it,
    /// at the schedule's narrow tolerance, the bar must be zero, from the
    /// zero in `(−1, 0]` that `−b + √(kn)` in `f64` loses once `b` passes
    /// `2⁵²` (the bar from the ends and `−4`'s neighbours was 35).
    #[test]
    fn the_classical_zero_sets_the_bar_when_b_passes_the_mantissa() {
        let b = BigUint::from_u64(24_462_182_607_311_697);
        let kn = b.sub(&BigUint::one()).square().add(&BigUint::one());
        let polynomial = polynomial_family::first(&kn, &crate::qs::ceil_sqrt(&kn));
        assert!(polynomial.b == b);
        assert!(polynomial.evaluate(-1) == (BigUint::one(), true));
        let (low, span, tolerance) = (-28_928i64, 32_768i64, 22u8);
        let truth = (low..low + span)
            .map(|x| magnitude_bits(&polynomial, x))
            .min()
            .expect("a block");
        assert_eq!(truth, 1, "|g(−1)| = 1 is the block's least");
        assert_eq!(
            block_threshold(&polynomial, low, span, tolerance),
            truth.saturating_sub(tolerance)
        );
    }

    #[test]
    fn every_relation_factors_exactly() {
        // The exponents multiply back to |a·g(x)| for the relation's own
        // polynomial, and the sign matches.
        let setup = setup("49650422165633017980590555563", 5_000);
        let relations = collect(
            setup.units.iter().cloned(),
            &setup.base,
            plan(200_000, 20, 0),
            40,
            Parallelism::Available,
            &crate::progress::Silent,
        );
        let relations = relations.relations;
        assert!(!relations.is_empty(), "the sieve found nothing");

        for relation in &relations {
            let product = relation
                .factors
                .iter()
                .fold(BigUint::one(), |acc, &(i, e)| {
                    acc.mul(
                        &BigUint::from_u64(setup.base.primes[i as usize].modulus).pow_u64(e.into()),
                    )
                });
            let polynomial = &setup.polynomials[relation.polynomial];
            let (magnitude, negative) = polynomial.evaluate(relation.x);
            let magnitude = magnitude.mul(&polynomial.a);
            assert_eq!(
                product, magnitude,
                "polynomial {}, x = {} does not factor back",
                relation.polynomial, relation.x
            );
            assert_eq!(negative, relation.negative, "x = {} sign", relation.x);
        }
    }

    #[test]
    fn every_relation_is_a_congruence_on_n() {
        // (a·x + b)² ≡ a·g(x) (mod n), with the right side rebuilt from the
        // recorded exponents of a·g and the sign, not from evaluating g:
        // evaluating g would make the check an identity in x, true for any
        // polynomial at any position.
        let n: BigUint = "49650422165633017980590555563".parse().expect("digits");
        let setup = setup("49650422165633017980590555563", 5_000);
        let relations = collect(
            setup.units.iter().cloned(),
            &setup.base,
            plan(200_000, 20, 0),
            usize::MAX,
            Parallelism::Available,
            &crate::progress::Silent,
        );
        let relations = relations.relations;
        assert!(!relations.is_empty(), "the sieve found nothing");
        // Reaching the last polynomial tests the batch offset in the index.
        assert!(
            relations.iter().map(|r| r.polynomial).max() >= Some(setup.polynomials.len() - 8),
            "the relations do not reach the last polynomial, so the batch \
             offset is untested here"
        );

        for relation in &relations {
            let polynomial = &setup.polynomials[relation.polynomial];
            let point = polynomial.point(relation.x).magnitude().rem(&n);
            let left = BigUint::mod_mul(&point, &point, &n);

            // a·g from the exponents and sign, mod n.
            let magnitude =
                relation
                    .factors
                    .iter()
                    .fold(BigUint::one(), |acc, &(index, exponent)| {
                        BigUint::mod_mul(
                            &acc,
                            &BigUint::from_u64(setup.base.primes[index as usize].modulus)
                                .pow_u64(exponent.into())
                                .rem(&n),
                            &n,
                        )
                    });
            let right = if relation.negative {
                n.sub(&magnitude)
            } else {
                magnitude
            };

            assert_eq!(
                left, right,
                "polynomial {}, x = {}: (ax+b)² is not a·g(x) mod n",
                relation.polynomial, relation.x
            );
        }
    }

    /// Moduli above a block go to buckets: with a base past the block, the
    /// reports equal those of credit totalled position by position from the
    /// positions themselves, across several blocks and a short last block.
    #[test]
    fn bucketed_moduli_report_what_direct_totals_do() {
        let n: BigUint = "49650422165633017980590555563".parse().expect("digits");
        let bound = 40_000;
        let multiplier = factor_base::choose_multiplier(&n, bound);
        let kn = n.mul(&BigUint::from_u64(multiplier));
        let FactorBaseBuild::Base(base) = factor_base::build(&n, multiplier, bound) else {
            panic!("no small factor expected");
        };
        assert!(base.progressions().any(|p| p.modulus >= BLOCK as u64));
        let shape =
            polynomial_family::Shape::for_target(2.0 * 1_000f64.ln(), &base).expect("a shape");
        let mut polynomials = vec![polynomial_family::first(&kn, &crate::qs::ceil_sqrt(&kn))];
        polynomials.extend(
            polynomial_family::Families::new(&kn, &base, shape)
                .take(1)
                .flat_map(Unit::members)
                .filter_map(|unit| unit.build(&base))
                .map(|(polynomial, _)| polynomial),
        );
        let half_width = 50_000i64;
        let plan = plan(half_width, 20, 0);
        let mut scratch = Scratch::new();
        for polynomial in &polynomials {
            let positions = polynomial.positions(&base);
            let mut census = QuadraticSieveStats::default();
            let sieved = sweep_reports(
                polynomial,
                &base,
                &positions,
                plan,
                &mut scratch,
                &mut census,
            );
            let mut expected = Vec::new();
            let mut low = -half_width;
            while low <= half_width {
                let span = BLOCK.min((half_width - low + 1) as usize);
                let bar = block_threshold(polynomial, low, span as i64, plan.tolerance);
                for x in low..low + span as i64 {
                    let total = base
                        .progressions()
                        .zip(&positions)
                        .filter(|(p, places)| {
                            places
                                .offsets()
                                .contains(&(x.rem_euclid(p.modulus as i64) as u64))
                        })
                        .fold(0u8, |total, (p, _)| total.saturating_add(p.log));
                    if total >= bar {
                        expected.push(x);
                    }
                }
                low += span as i64;
            }
            assert!(!expected.is_empty());
            assert_eq!(sieved.positions, expected);
            // Every recorded hit names a prime at least a block long that
            // divides the value there, and every such prime is recorded.
            for (x, hints) in sieved.positions.iter().zip(&sieved.hints) {
                let divides: Vec<u32> = base
                    .primes
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| {
                        p.modulus >= BLOCK as u64
                            && polynomial.evaluate(*x).0.rem_u64(p.modulus) == 0
                    })
                    .map(|(index, _)| index as u32)
                    .collect();
                assert_eq!(*hints, divides, "hints at x = {x}");
            }
        }
    }

    #[test]
    fn the_sieve_misses_nothing_a_brute_force_scan_finds() {
        // Sieving finds every smooth value an exhaustive division scan finds,
        // for every polynomial over a small interval.
        let setup = setup("49650422165633017980590555563", 2_000);
        let width = 30_000i64;

        let sieved = collect(
            setup.units.iter().cloned(),
            &setup.base,
            plan(width, 20, 0),
            usize::MAX,
            Parallelism::Available,
            &crate::progress::Silent,
        );
        let sieved = sieved.relations;
        let found: std::collections::HashSet<(usize, i64)> =
            sieved.iter().map(|r| (r.polynomial, r.x)).collect();

        let mut brute = Vec::new();
        for (index, polynomial) in setup.polynomials.iter().enumerate() {
            for x in -width..=width {
                let (mut magnitude, _) = polynomial.evaluate(x);
                if magnitude.is_zero() {
                    continue;
                }
                for progression in &setup.base.primes {
                    loop {
                        let (quotient, remainder) = magnitude.div_rem_u64(progression.modulus);
                        if remainder != 0 {
                            break;
                        }
                        magnitude = quotient;
                    }
                }
                if magnitude.is_one() {
                    brute.push((index, x));
                }
            }
        }

        assert!(
            !brute.is_empty(),
            "the scan found no smooth values to compare"
        );
        let missed: Vec<(usize, i64)> = brute
            .iter()
            .copied()
            .filter(|place| !found.contains(place))
            .collect();
        assert!(
            missed.is_empty(),
            "sieve missed {} of {} smooth values: {missed:?}",
            missed.len(),
            brute.len()
        );
    }

    #[test]
    fn the_census_counts_writes_and_not_an_estimate_of_them() {
        // `hits_in_block` against a counted walk, over every small shape.
        for span in 0..48usize {
            for modulus in 1..48u64 {
                for position in 0..48usize {
                    let mut counted = 0u64;
                    let mut walk = position;
                    while walk < span {
                        counted += 1;
                        walk += modulus as usize;
                    }
                    assert_eq!(
                        hits_in_block(position, span, modulus),
                        counted,
                        "span {span}, modulus {modulus}, first landing {position}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_floor_costs_a_bounded_share_of_the_yield() {
        // What `SIEVE_FLOOR` costs: the brute-force test above holds the
        // floorless sieve to finding everything, so whatever is missed here is
        // the floor's doing. Nothing is random, so the bound can be tight.
        let setup = setup("49650422165633017980590555563", 5_000);
        let width = 3_000_000i64;

        let loose = collect(
            setup.units.iter().cloned(),
            &setup.base,
            plan(width, 20, 0),
            usize::MAX,
            Parallelism::Available,
            &crate::progress::Silent,
        );
        let loose = loose.relations;
        let floored = collect(
            setup.units.iter().cloned(),
            &setup.base,
            plan(width, 20, SIEVE_FLOOR),
            usize::MAX,
            Parallelism::Available,
            &crate::progress::Silent,
        );
        let floored = floored.relations;

        let kept: std::collections::HashSet<(usize, i64)> =
            floored.iter().map(|r| (r.polynomial, r.x)).collect();
        let missed = loose
            .iter()
            .filter(|r| !kept.contains(&(r.polynomial, r.x)))
            .count();
        assert!(
            loose.len() > 40,
            "only {} relations to compare against",
            loose.len()
        );
        assert!(
            missed * 20 < loose.len(),
            "the floor cost {missed} of {} relations, over a twentieth",
            loose.len()
        );
    }

    /// A plan that admits partials up to `cap`.
    fn partial_plan(half_width: i64, cap: u64) -> SievePlan {
        SievePlan {
            large_prime_cap: cap,
            ..plan(half_width, 20, 0)
        }
    }

    #[test]
    fn every_partial_factors_exactly_with_one_prime_left_over() {
        let bound = 5_000;
        let cap = bound * 64;
        let setup = setup("49650422165633017980590555563", bound);
        let relations = collect(
            setup.units.iter().cloned(),
            &setup.base,
            partial_plan(200_000, cap),
            usize::MAX,
            Parallelism::Available,
            &crate::progress::Silent,
        )
        .relations;
        let partials: Vec<&Relation> = relations.iter().filter(|r| !r.is_full()).collect();
        assert!(partials.len() > 40, "only {} partials", partials.len());
        for relation in partials {
            let q = relation.large_prime;
            assert!(bound < q && q <= cap, "{q} is outside ({bound}, {cap}]");
            assert!(rump::number_theory::is_prime_u64(q), "{q} is not prime");
            let product = relation
                .factors
                .iter()
                .fold(BigUint::from_u64(q), |acc, &(i, e)| {
                    acc.mul(
                        &BigUint::from_u64(setup.base.primes[i as usize].modulus).pow_u64(e.into()),
                    )
                });
            let polynomial = &setup.polynomials[relation.polynomial];
            let (magnitude, negative) = polynomial.evaluate(relation.x);
            let magnitude = magnitude.mul(&polynomial.a);
            assert_eq!(
                product, magnitude,
                "x = {} does not factor back",
                relation.x
            );
            assert_eq!(negative, relation.negative);
        }
    }

    #[test]
    fn every_row_is_a_congruence_on_n() {
        // Over each row's members, (∏ (a·x + b))² ≡ ∏ a·g(x) (mod n), with the
        // right side rebuilt from the recorded exponents, signs and large
        // primes. A pair's prime enters squared.
        let text = "49650422165633017980590555563";
        let n: BigUint = text.parse().expect("digits");
        let bound = 2_000;
        let setup = setup(text, bound);
        let relations = collect(
            setup.units.iter().cloned(),
            &setup.base,
            partial_plan(200_000, bound * 64),
            usize::MAX,
            Parallelism::Available,
            &crate::progress::Silent,
        )
        .relations;
        let rows = crate::qs::large_prime::rows(&relations);
        let pairs = rows.iter().filter(|row| row.second.is_some()).count();
        assert!(pairs > 20, "only {pairs} pairs");
        let reduce = |value: BigUint| value.rem(&n);
        for row in &rows {
            let (mut left, mut right) = (BigUint::one(), BigUint::one());
            for member in std::iter::once(row.first).chain(row.second) {
                let relation = &relations[member];
                let polynomial = &setup.polynomials[relation.polynomial];
                let point = reduce(polynomial.point(relation.x).magnitude().clone());
                left = BigUint::mod_mul(&left, &BigUint::mod_mul(&point, &point, &n), &n);
                let mut g = reduce(BigUint::from_u64(relation.large_prime));
                for &(index, exponent) in &relation.factors {
                    let prime = BigUint::from_u64(setup.base.primes[index as usize].modulus);
                    g = BigUint::mod_mul(&g, &reduce(prime.pow_u64(exponent.into())), &n);
                }
                if relation.negative {
                    g = n.sub(&g);
                }
                right = BigUint::mod_mul(&right, &g, &n);
            }
            assert_eq!(left, right, "row {row:?} is not a congruence");
            if let Some(second) = row.second {
                assert_eq!(
                    relations[row.first].large_prime, relations[second].large_prime,
                    "a pair must share its large prime"
                );
            }
        }
    }

    #[test]
    fn with_partials_threading_still_returns_the_sequential_prefix() {
        // With partials: the shortest prefix in (polynomial, x) order that
        // makes `wanted` rows, at any worker count.
        let setup = setup("49650422165633017980590555563", 2_000);
        let plan = partial_plan(400_000, 2_000 * 64);
        let all = collect(
            setup.units.iter().cloned(),
            &setup.base,
            plan,
            usize::MAX,
            Parallelism::Available,
            &crate::progress::Silent,
        )
        .relations;
        let total = crate::qs::large_prime::rows(&all).len();
        assert!(all.iter().any(|r| !r.is_full()) && total > 40);
        for wanted in [1usize, 5, 30, total / 2, total - 1, total] {
            let mut tally = crate::qs::large_prime::Tally::default();
            let cut = all
                .iter()
                .position(|relation| {
                    tally.add(relation);
                    tally.rows() >= wanted
                })
                .expect("the full sweep makes every count up to its own");
            let reference: Vec<(usize, i64)> =
                all[..=cut].iter().map(|r| (r.polynomial, r.x)).collect();
            for count in [1usize, 2, 5, 16] {
                let got: Vec<(usize, i64)> = collect(
                    setup.units.iter().cloned(),
                    &setup.base,
                    plan,
                    wanted,
                    fixed(count),
                    &crate::progress::Silent,
                )
                .relations
                .iter()
                .map(|r| (r.polynomial, r.x))
                .collect();
                assert_eq!(got, reference, "{count} workers, {wanted} rows");
            }
        }
    }

    #[test]
    fn odd_columns_reduce_the_exponents() {
        let setup = setup("49650422165633017980590555563", 2_000);
        let relations = collect(
            setup.units.iter().cloned(),
            &setup.base,
            plan(100_000, 20, 0),
            5,
            Parallelism::Available,
            &crate::progress::Silent,
        );
        for relation in &relations.relations {
            let row = relation.odd_columns();
            assert!(row.windows(2).all(|pair| pair[0] < pair[1]), "ascending");
            assert_eq!(row.first() == Some(&0), relation.negative, "sign column");
            for &(index, exponent) in &relation.factors {
                let column = index + 1;
                assert_eq!(row.contains(&column), exponent % 2 == 1, "column {column}");
            }
        }
    }
}
