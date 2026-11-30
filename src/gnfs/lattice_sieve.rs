//! Sweeping one `q`-lattice: strides, rows, thresholds, and the hits they leave.
//!
//! A lattice arrives built and chosen. Here each prime becomes the arithmetic
//! progression it occupies on a row, each row gets the threshold its positions must
//! clear, and what clears it is collected. Which lattice to sieve and when to
//! stop are [`super::special_q`] and [`super::relation_collection`].
//!
//! The method is Pollard's: J. M. Pollard, *The lattice sieve*, in A. K.
//! Lenstra and H. W. Lenstra, Jr. (eds.), *The Development of the Number Field
//! Sieve*, Lecture Notes in Mathematics 1554, Springer, 1993, pp. 43–49.
//!
//! The terms used here:
//! - a point's **score** is the sum of the rounded logarithms `⌊log₂ p⌉` the
//!   sieve adds for each prime it sieves that divides the point's norm;
//! - a side's **threshold** at a point is, in the score's units,
//!   `Q(log₂|norm| − allowance − tolerance)` on the rational side and
//!   `Q(log₂|norm| − q_bits − CONFIG.region.model_slack − allowance − tolerance)` on the
//!   algebraic side, where `q_bits` is `log₂ q` for a special `q` above the
//!   base (the sieve never adds it) and zero otherwise, the allowance is
//!   `log₂ max(product limit, cap)` where the side allows a large prime and
//!   zero where not, and `Q` multiplies by the unit's scores per bit,
//!   truncates and clamps to a byte, a non-finite or non-positive argument
//!   giving zero. The norm's logarithm is estimated, and a row's or span's
//!   threshold is a lower bound of its points';
//! - a **stride** is the arithmetic progression a prime's points form on one
//!   row of the lattice;
//! - a **hit** is one point of a stride, where the sieve adds the prime's
//!   logarithm;
//! - a **strip** is a few rows sieved together, so that a strip's scores fit
//!   in cache, and a **block** a run of strips;
//! - a prime too large to have a point in most rows is not walked row by row
//!   but **walked** across the region once, its hits sorted into
//!   **buckets**, one a strip, and added when the strip is sieved (the
//!   bucket sieve of Aoki and Ueda, *Sieving using bucket sort*, ASIACRYPT
//!   2004, LNCS 3329, 92–102);
//! - a **pattern** is the small primes' strides laid once over a few of
//!   their periods and added along a row, a vector at a time;
//! - **resieving** walks the strides again over the candidates alone, to
//!   collect which primes hit each, so that confirmation divides by those
//!   and not by every prime of the base;
//! - a **candidate** is a point whose scores reach both thresholds, and a
//!   **relation** is a candidate whose norms the confirmation factors
//!   completely over the bases and the allowed large primes. The scores are
//!   an estimate; the confirmation is exact.
//!
//! The sweep is here, with the scale it shares with its parts: the
//! logarithms a stride writes and the threshold a position must clear are
//! both whole `log₂` bits with the same slack (`CONFIG.region.tolerance`,
//! `CONFIG.region.sieve_floor`), so a change to one is read beside the other.
//!
//! | module | what it holds |
//! |---|---|
//! | [`stride`] | a prime's progression on the rows, and its step for a group of lattices |
//! | [`walk`] | a large prime's hits across the region, by Franke and Kleinjung's enumeration |
//! | [`buckets`] | the walked hits sorted by strip, and read back a strip at a time |
//! | [`patterns`] | the smallest primes laid once over their common period |
//! | [`threshold`] | the score a position must reach on each side |

#[cfg(test)]
use super::config::CONFIG;
use super::confirmation::Leftovers;
use super::factor_bases::{self, AlgebraicPrime, Bases};
use super::lattice_geometry::{transformed_norm, QLattice};
use super::norm_model;
use super::polynomial_pair::PolynomialPair;
use super::skew::Skew;
mod buckets;
mod patterns;
mod stride;
mod threshold;
mod walk;
use buckets::{block_rows, Buckets, Hit};
use patterns::{lay_patterns, lead_with_patterned};
use stride::{prepare_steps, RowStarts, Stride};
use threshold::{algebraic_bits_at, AlgebraicThreshold, RationalForm, Unit};
use walk::{narrow_walks, StripWalk};

/// A pair the sweep could not rule out.
///
/// The thresholds are heuristic; the division that makes a candidate a
/// [`super::relation::Relation`] is exact. A candidate carries the sieve's
/// hints and the collection confirms it.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// The pair `(a, b)`: the position's point `a − bα` on the lattice,
    /// `b` positive and `a`, `b` coprime.
    pub a: i128,
    pub b: i128,
    /// The lattice's special `q`, when it lies above the base and so owes
    /// the matrix a column; `None` for an in-base `q`.
    pub special: Option<AlgebraicPrime>,
    /// The rational base entries whose strides hit this position: the
    /// primes that divide the rational value, read off the sieve instead
    /// of found by trial division. Complete for every prime the sieve
    /// swept; the primes below the floor are the confirmation's to test.
    pub rational_hints: Vec<u32>,
    /// The same for the algebraic side, as entries `(p, r)` of the base.
    pub algebraic_hints: Vec<u32>,
}

/// The hint a stride carries when it names no base entry — a prime power's,
/// whose prime's own stride carries the hint.
const NO_HINT: u32 = u32::MAX;

/// Rows the sweep works at a time, at most; see [`sweep`].
const STRIP_ROWS: i64 = 8;

/// Positions the scan takes at once: a chunk's positions are tested
/// against both thresholds as byte lanes, in one vector register, and only a
/// chunk with a lane set is looked at a byte at a time. Sixteen: the
/// rational threshold, with the large primes' allowance under it, lets some one
/// position in twenty through, so a chunk of 64 nearly always holds one;
/// at sixteen, half the chunks are skipped whole.
const SCAN_CHUNK: usize = 16;

/// Positions that share one floor of the algebraic threshold; see
/// [`AlgebraicThreshold::floor`]. A floor costs what a threshold does, so a row of
/// 17 833 pays 70 of them at 256 to spare some 1 300 thresholds, and the floor
/// is slack only within a span or two of a root. Not tuned further: at 64
/// the floors are a fifth of what they spare, at 1 024 they are free and
/// looser.
const THRESHOLD_SPAN: usize = 256;

/// Special `q` whose strides are prepared together; see [`stride::prepare_side`].
/// Eight: the shared inverse is then an eighth of one to a stride, and
/// preparing in eights takes under half the time of preparing alone at
/// 120 digits, with little left for larger groups to save. A step is four
/// bytes a stride a lattice. Eight is also a worker's share of a round,
/// and the round after it is already on the board when the share is done.
pub const STEP_BATCH: usize = 8;

/// The bytes one worker's scratch holds sieving `region` over `bases`, by
/// the sweep's own sizing: a side's strides, one a base entry and one a
/// power, and the base's steps on a group of lattices; the walked strides'
/// walks, places and nexts; the block's bucket store at the capacity the
/// sweep gives it, the expected hits a strip from the walked moduli with
/// six standard deviations of room; the strip's logs; and the row
/// strides' starts, standings, reciprocals and checks, at most one a
/// stride. The candidates, the survivors and their hints are not counted,
/// being a few kilobytes a strip. A worker holds this from its first
/// lattice to the collector's end; a bucket's overflow grows the store for
/// the lattice and the next gives it back.
#[must_use]
pub(super) fn scratch_bytes(bases: &Bases, region: Region) -> u64 {
    let width = 2 * region.i_bound;
    let strip_rows = {
        let most = STRIP_ROWS
            .min(region.j_bound.max(1))
            .min(((WIDEST_ROW - 1) / width).max(1));
        1i64 << (63 - most.leading_zeros())
    };
    let positions = (strip_rows * width) as u64;
    let strips = (block_rows(region.j_bound, strip_rows, 0) / strip_rows) as u64;
    let walk = if narrow_walks(width, region.j_bound) {
        std::mem::size_of::<StripWalk<u32>>()
    } else {
        std::mem::size_of::<StripWalk<u64>>()
    } as u64;
    let side = |primes: &[u64], moduli: &[u64]| -> u64 {
        let walked = primes
            .iter()
            .chain(moduli)
            .filter(|&&modulus| modulus as i64 > width);
        let expected: f64 = walked
            .clone()
            .map(|&modulus| positions as f64 / modulus as f64)
            .sum();
        let walked = walked.count() as u64;
        let capacity = (expected + 6.0 * expected.sqrt()).ceil() as u64 + 1;
        // The strides and the steps are pushed, so their vectors hold the
        // power of two above their counts.
        let row = (primes.len() + moduli.len()) as u64 - walked;
        let strides = (row.next_power_of_two() + walked.next_power_of_two())
            * std::mem::size_of::<Stride>() as u64;
        let steps = (primes.len() as u64).next_power_of_two()
            * STEP_BATCH as u64
            * std::mem::size_of::<u32>() as u64;
        let walks =
            walked * (walk + std::mem::size_of::<u32>() as u64 + std::mem::size_of::<u64>() as u64);
        let store = strips * capacity * std::mem::size_of::<Hit>() as u64;
        let rows = (primes.len() + moduli.len()) as u64
            * (strip_rows as u64 * std::mem::size_of::<u32>() as u64
                + std::mem::size_of::<u32>() as u64
                + std::mem::size_of::<u64>() as u64
                + std::mem::size_of::<u32>() as u64);
        strides + steps + walks + store + positions + rows
    };
    let rational: Vec<u64> = bases.rational.iter().map(|entry| entry.prime).collect();
    let rational_powers: Vec<u64> = bases
        .rational_powers
        .iter()
        .map(|power| power.modulus)
        .collect();
    let algebraic: Vec<u64> = bases.algebraic.iter().map(|entry| entry.prime).collect();
    let algebraic_powers: Vec<u64> = bases
        .algebraic_powers
        .iter()
        .map(|power| power.modulus)
        .collect();
    side(&rational, &rational_powers) + side(&algebraic, &algebraic_powers)
}

/// Whether a region is one the sweep addresses, every width the sweep's
/// words hold established here, once: a row width a power of two within
/// [`WIDEST_ROW`]; a row count that fits the walks' word with one to spare,
/// `j_bound + 1` within `u32`, which the strides' row limit and the
/// walks' clamps are formed in; a floor and base primes that fit `i64`,
/// the strides' modulus.
///
/// Checked once per lattice because a wrapped row offset would not panic: it
/// would add to the wrong positions and silently lose relations.
fn sweep_in_range(bases: &Bases, region: Region) -> bool {
    let widest = bases
        .rational
        .last()
        .map_or(0, |entry| entry.prime)
        .max(bases.algebraic.last().map_or(0, |entry| entry.prime));
    if i64::try_from(widest).is_err() || i64::try_from(region.floor).is_err() {
        return false;
    }
    region.i_bound >= 1
        && (region.i_bound as u64).is_power_of_two()
        && region.j_bound >= 0
        && region
            .j_bound
            .checked_add(1)
            .is_some_and(|rows| u32::try_from(rows).is_ok())
        && region
            .i_bound
            .checked_mul(2)
            .is_some_and(|width| width < WIDEST_ROW)
}

/// The widest row the sweep addresses: a bucket entry names its position
/// within a strip and its place within a slice in one word (`Hit`), a strip
/// is at least one row, and a strip's positions stay under this so the
/// offset takes at most 23 bits and the place at least nine. A wider
/// region should be reshaped into more rows.
pub const WIDEST_ROW: i64 = 1 << HIT_OFFSET_BITS_MOST;

/// The strides the sieve walks: those whose modulus, a power's being the
/// power, is at or above the floor. Nothing is added back for the strides
/// below it; see `CONFIG.region.sieve_floor`.
fn sieved_strides(
    strides: impl Iterator<Item = Stride>,
    floor: u64,
) -> impl Iterator<Item = Stride> {
    strides.filter(move |stride| stride.modulus >= floor as i64)
}

/// A worker's state kept across lattices: the strides of the lattice in
/// hand, the steps of its group, and the sweep that works them.
///
/// A lattice at a hundred digits allocates tens of megabytes; freeing them
/// would make every lattice fault its pages in again, and a worker's
/// lattices all have buffers of the same shape.
#[derive(Default)]
pub struct Scratch {
    rational: SideStrides,
    algebraic: SideStrides,
    /// The sweep that works the lattices this worker prepares.
    sweep: HostSweep,
}

/// One side's strides of the lattice in hand, split by reach, and its base
/// primes' steps on each lattice of the group in hand ([`stride::prepare_side`]).
#[derive(Default)]
struct SideStrides {
    row: Vec<Stride>,
    walked: Vec<Stride>,
    steps: Vec<Vec<u32>>,
}

impl Scratch {
    /// The bytes this scratch's buffers hold, by their capacities: what
    /// [`scratch_bytes`] states, read for the tests.
    #[cfg(test)]
    fn bytes_held(&self) -> u64 {
        use std::mem::size_of;
        let strides = |side: &SideStrides| {
            (side.row.capacity() + side.walked.capacity()) * size_of::<Stride>()
                + side
                    .steps
                    .iter()
                    .map(|steps| steps.capacity() * size_of::<u32>())
                    .sum::<usize>()
        };
        let sweep = |side: &SideSweep| {
            let buckets = match &side.buckets {
                Some(Buckets::Narrow(buckets)) => {
                    buckets.walks.capacity() * size_of::<StripWalk<u32>>()
                        + buckets.places.capacity() * size_of::<u32>()
                        + buckets.store.capacity() * size_of::<Hit>()
                        + buckets.next.capacity() * size_of::<u64>()
                }
                Some(Buckets::Wide(buckets)) => {
                    buckets.walks.capacity() * size_of::<StripWalk<u64>>()
                        + buckets.places.capacity() * size_of::<u32>()
                        + buckets.store.capacity() * size_of::<Hit>()
                        + buckets.next.capacity() * size_of::<u64>()
                }
                None => 0,
            };
            side.logs.capacity()
                + buckets
                + side.starts.capacity() * size_of::<u32>()
                + side.standing.capacity() * size_of::<u32>()
                + side.reciprocals.capacity() * size_of::<u64>()
                + side.checked.capacity() * size_of::<u32>()
        };
        (strides(&self.rational)
            + strides(&self.algebraic)
            + sweep(&self.sweep.rational)
            + sweep(&self.sweep.algebraic)) as u64
    }
}

/// A lattice prepared for sweeping: what every sweep reads of it, and
/// nothing of how one sweeps.
///
/// Preparing a lattice is the host's: the strides from the bases, with the
/// steps of [`prepare_steps`], split by reach, and the thresholds from the norms.
/// Sweeping it — laying the strides over its positions and keeping the
/// positions that clear both thresholds, each with the base entries that hit it —
/// is [`HostSweep`]'s; confirming what it keeps is the preparation's side
/// again. The cut is where CUDA-MPQS (arXiv 2610.07126, §IV) cuts between
/// the factor base set up on the host and the sieve kernels
/// described in that paper. No GPU sweep is implemented.
struct Prepared<'a> {
    lattice: &'a QLattice,
    region: Region,
    /// Positions on a row, `2·i_bound`, a power of two.
    width: usize,
    /// Rows a strip, a power of two, and rows a block, a multiple of the
    /// strip's up to `BLOCK_ROWS_MOST` of [`buckets`] and so not a power of two itself;
    /// see [`STRIP_ROWS`] and [`block_rows`].
    strip_rows: i64,
    block_rows: i64,
    rational: Side<'a>,
    algebraic: Side<'a>,
    /// The rational threshold, a few runs a row; see [`RationalForm::row_thresholds`].
    rational_form: &'a RationalForm,
    rational_slack: f64,
    unit: Unit,
    /// The algebraic threshold, a floor a span and a value a position.
    algebraic_threshold: AlgebraicThreshold<'a>,
}

/// One side's strides, split by reach; see [`split_by_reach`].
struct Side<'a> {
    /// The strides applied row by row, the first `patterned` of them laid
    /// by pattern; see [`lay_patterns`].
    row: &'a [Stride],
    patterned: usize,
    /// The strides whose hits are enumerated by walk and bucketed.
    walked: &'a [Stride],
}

/// A position that cleared both thresholds: its pair, and on each side the base
/// entries whose strides hit it, sorted, without repeats, complete for
/// every stride swept.
#[derive(Default)]
struct Survivor {
    a: i128,
    b: i128,
    rational_hints: Vec<u32>,
    algebraic_hints: Vec<u32>,
}

/// A block swept: its survivors.
struct Swept<'a> {
    survivors: &'a mut [Survivor],
}

/// Sieves one lattice alone, appending every candidate it finds.
#[cfg(test)]
pub fn sieve_lattice(
    pair: &PolynomialPair,
    bases: &Bases,
    lattice: &QLattice,
    region: Region,
    leftovers: Leftovers,
    out: &mut Vec<Candidate>,
    scratch: &mut Scratch,
) {
    prepare_steps(bases, std::slice::from_ref(lattice), scratch);
    let exactly = Shaped {
        region,
        doublings: 0,
    };
    sweep(pair, bases, lattice, 0, exactly, leftovers, out, scratch);
}

/// Sieves each lattice over `region` as shaped to it ([`Region::shaped`]
/// under `skew`, the skew the lattices were reduced under), returning the
/// candidates each one yields, each a position that cleared both
/// thresholds with the entries that hit it, for the caller's confirmation;
/// the strides' setup is shared [`STEP_BATCH`] lattices at a time.
///
/// `scratch` is the calling worker's own, reused from group to group.
///
/// # Panics
///
/// If the region is out of range (see [`WIDEST_ROW`]) or its corners leave
/// two words.
pub fn sieve_lattices(
    pair: &PolynomialPair,
    bases: &Bases,
    lattices: &[QLattice],
    region: Region,
    skew: &Skew,
    leftovers: Leftovers,
    scratch: &mut Scratch,
) -> Vec<Vec<Candidate>> {
    let mut found = Vec::with_capacity(lattices.len());
    for group in lattices.chunks(STEP_BATCH) {
        prepare_steps(bases, group, scratch);
        for (which, lattice) in group.iter().enumerate() {
            let mut out = Vec::new();
            let shaped = region.shaped(lattice, skew);
            sweep(
                pair, bases, lattice, which, shaped, leftovers, &mut out, scratch,
            );
            found.push(out);
        }
    }
    found
}

/// Prepares and sweeps one lattice, the `which`-th of the group
/// [`prepare_steps`] last prepared, appending each block's survivors to
/// `out` as candidates before the next block is swept.
///
/// Two log arrays and two thresholds, because the two sides are independent
/// conditions: a position must clear both, and a value inflated by one side
/// must not be able to satisfy the other.
#[allow(clippy::too_many_arguments)]
fn sweep(
    pair: &PolynomialPair,
    bases: &Bases,
    lattice: &QLattice,
    which: usize,
    shaped: Shaped,
    leftovers: Leftovers,
    out: &mut Vec<Candidate>,
    scratch: &mut Scratch,
) {
    let Shaped { region, doublings } = shaped;
    let Scratch {
        rational,
        algebraic,
        sweep,
    } = scratch;
    // Once per lattice, in every build, so `Stride::apply_strip` needs no
    // guard in the hot loop.
    assert!(
        sweep_in_range(bases, region),
        "lattice region out of range: i_bound {}, j_bound {}",
        region.i_bound,
        region.j_bound
    );
    let width = (2 * region.i_bound) as usize;
    // The sweep works a strip of rows at a time: the log buffers cover the
    // strip, walked primes' hits are bucketed per strip, and the scan runs
    // over it. A small strip keeps the bucket write streams few — a block
    // holds `block_rows / strip_rows` of them. It does not bound the buffers,
    // which are `width · strip_rows` of `u8` a side and so follow the
    // region. Fewer rows when a wide row would put a strip's positions
    // past a bucket entry's offset (`WIDEST_ROW`); a power of two so a hit's
    // strip and row are a shift and a mask. A lattice whose row was doubled
    // has as many fewer rows a strip, so a strip's positions are the run's.
    let strip_rows = {
        let most = (STRIP_ROWS >> doublings)
            .max(1)
            .min(region.j_bound.max(1))
            .min(((WIDEST_ROW - 1) / width as i64).max(1));
        1i64 << (63 - most.leading_zeros())
    };
    assert!(
        lattice.corners_fit(region.i_bound, region.j_bound),
        "the region's corners leave two words: i_bound {}, j_bound {}, basis {:?} {:?}",
        region.i_bound,
        region.j_bound,
        lattice.u,
        lattice.v
    );

    // The algebraic threshold comes from the transformed norm, factored
    // numerically. G is not monic, so its leading coefficient — which
    // log2_norm divides out — is added back.
    let g = transformed_norm(pair.algebraic(), lattice);
    // The precise logarithm, not `bits()`: that is ⌊log₂⌋ + 1, which would
    // set the threshold up to a bit high and cost relations at the margin.
    let leading_bits = g.leading_coefficient().magnitude().ln_approx() / std::f64::consts::LN_2;
    let factored = norm_model::build(&g, region.j_bound, region.i_bound);
    let rational_form = RationalForm::new(lattice, pair.rational());
    // q divides the norm at every point. Above the algebraic base nothing
    // adds it, so the threshold drops by one power of q (the valuation is not
    // known before division; where q² divides, the relation is missed, a
    // loss of order 1/q). Inside the base its own stride adds it, so the
    // threshold stays put rather than count q twice.
    let algebraic_ceiling = bases.algebraic.last().map_or(0, |entry| entry.prime);
    let q_in_base = lattice.q <= algebraic_ceiling;
    let q_bits = if q_in_base {
        0.0
    } else {
        (lattice.q as f64).log2()
    };

    // A permitted leftover is a factor the base does not supply, so the threshold
    // comes down by its size on each side; without this, positions carrying
    // a large prime never reach confirmation. A cap at or below the largest
    // base prime admits nothing, so its allowance is zero.
    let allowance = |cap: u64, product: u128, ceiling: u64| {
        if cap > ceiling {
            (product.max(u128::from(cap)) as f64).log2()
        } else {
            0.0
        }
    };
    let special = AlgebraicPrime {
        prime: lattice.q,
        root: lattice.root,
    };
    // The unit from the thresholds at the region's corners, where the values
    // are largest; a threshold that is larger still is clamped, which admits a
    // candidate and loses nothing.
    let most_bits = [1, region.j_bound.max(1)]
        .into_iter()
        .flat_map(|j| [(-region.i_bound, j), (region.i_bound, j)])
        .map(|(i, j)| {
            let algebraic = algebraic_bits_at(&factored, &g, leading_bits, i, j) - q_bits;
            rational_form.bits_at(i, j).max(algebraic)
        })
        .filter(|bits| bits.is_finite())
        .fold(0.0, f64::max);
    let unit = Unit::for_thresholds(most_bits);

    // Strides split by reach. A prime wider than the row hits it at most
    // once, and most rows not at all, so visiting it per row is waste. Its
    // hits are enumerated by the Franke–Kleinjung walk and bucketed by strip
    // (bucket sieving: Aoki & Ueda, *Sieving using bucket sort*, ASIACRYPT
    // 2004, LNCS 3329, 92–102). Small and degenerate strides stay per row.
    // Prime powers are strides of their own modulus adding their prime's
    // log, so a value `p^e` divides collects `e·log p` in all.
    let power_strides = |powers: &[factor_bases::PrimePower], logs: &[u16]| {
        powers
            .iter()
            .zip(logs)
            .map(|(e, &log)| {
                if e.reversed {
                    Stride::reversed(lattice, e.modulus, e.root, unit.in_units(log))
                } else {
                    Stride::with_weight(lattice, e.modulus, e.root, unit.in_units(log), NO_HINT)
                }
            })
            .collect::<Vec<_>>()
    };
    // One base's entries, logs and steps, established once a lattice: the
    // zips below would stop silently at the shortest.
    for (name, entries, logs, steps, powers, power_logs) in [
        (
            "rational",
            bases.rational.len(),
            bases.rational_logs.len(),
            rational.steps[which].len(),
            bases.rational_powers.len(),
            bases.rational_power_logs.len(),
        ),
        (
            "algebraic",
            bases.algebraic.len(),
            bases.algebraic_logs.len(),
            algebraic.steps[which].len(),
            bases.algebraic_powers.len(),
            bases.algebraic_power_logs.len(),
        ),
    ] {
        assert!(
            entries == logs && entries == steps && powers == power_logs,
            "the {name} base's {entries} entries, {logs} logs and {steps} steps, {powers} powers and {power_logs} power logs, are not one base's"
        );
    }
    split_by_reach(
        sieved_strides(
            bases
                .rational
                .iter()
                .zip(&bases.rational_logs)
                .zip(&rational.steps[which])
                .enumerate()
                .map(|(index, ((e, &log), &step))| {
                    let weight = unit.in_units(log);
                    Stride::prepared(lattice, e.prime, e.root, weight, index as u32, step)
                })
                .chain(power_strides(
                    &bases.rational_powers,
                    &bases.rational_power_logs,
                )),
            region.floor,
        ),
        width as i64,
        &mut rational.row,
        &mut rational.walked,
    );
    split_by_reach(
        sieved_strides(
            bases
                .algebraic
                .iter()
                .zip(&bases.algebraic_logs)
                .zip(&algebraic.steps[which])
                .enumerate()
                .map(|(index, ((e, &log), &step))| {
                    let weight = unit.in_units(log);
                    Stride::prepared(lattice, e.prime, e.root, weight, index as u32, step)
                })
                .chain(power_strides(
                    &bases.algebraic_powers,
                    &bases.algebraic_power_logs,
                )),
            region.floor,
        ),
        width as i64,
        &mut algebraic.row,
        &mut algebraic.walked,
    );
    let rational_patterned = lead_with_patterned(&mut rational.row);
    let algebraic_patterned = lead_with_patterned(&mut algebraic.row);
    let block_rows = block_rows(region.j_bound, strip_rows, doublings);

    let rational_ceiling = bases.rational.last().map_or(0, |entry| entry.prime);

    // The threshold opens by the product bound where it passes the cap, which
    // admits a pair of leftovers; every opened bit roughly doubles the
    // survivors, so it opens no wider than the bound. Confirmation keeps
    // exactly the pairs the bound admits.
    let algebraic_slack = f64::from(region.tolerance)
        + allowance(
            leftovers.algebraic,
            leftovers.algebraic_product,
            algebraic_ceiling,
        );
    let rational_slack = f64::from(region.tolerance)
        + allowance(
            leftovers.rational,
            leftovers.rational_product,
            rational_ceiling,
        );

    let prepared = Prepared {
        lattice,
        region,
        width,
        strip_rows,
        block_rows,
        rational: Side {
            row: &rational.row,
            patterned: rational_patterned,
            walked: &rational.walked,
        },
        algebraic: Side {
            row: &algebraic.row,
            patterned: algebraic_patterned,
            walked: &algebraic.walked,
        },
        rational_form: &rational_form,
        rational_slack,
        unit,
        algebraic_threshold: AlgebraicThreshold {
            factored: &factored,
            g: &g,
            leading_bits,
            q_bits,
            slack: algebraic_slack,
            unit,
        },
    };

    // The whole region, a block at a time. Stopping a lattice where a
    // block's yield falls under the lattice's average saves nothing a
    // relation and sends the run further into q, where a relation costs
    // most.
    // An in-base q carries no tag: its base column holds the whole exponent.
    let tag = if q_in_base { None } else { Some(special) };
    let mut block_start = 1i64;
    while block_start <= region.j_bound {
        let block_end = (block_start + block_rows - 1).min(region.j_bound);
        let swept = sweep.block(&prepared, block_start, block_end);
        for survivor in swept.survivors.iter_mut() {
            out.push(Candidate {
                a: survivor.a,
                b: survivor.b,
                special: tag,
                rational_hints: std::mem::take(&mut survivor.rational_hints),
                algebraic_hints: std::mem::take(&mut survivor.algebraic_hints),
            });
        }
        block_start = block_end + 1;
    }
}

/// The sweep on the host's cores: a strip of rows at a time, each side's
/// row strides laid into its byte logs and its walked strides' hits
/// bucketed a block at a time and applied, the two logs scanned together
/// against the thresholds, and the entries that hit each survivor read
/// back from each side's recorded starts and buckets.
#[derive(Default)]
struct HostSweep {
    rational: SideSweep,
    algebraic: SideSweep,
    /// The strip's candidate positions, one bit each.
    candidate_bits: Vec<u64>,
    /// Candidates of the strip, ascending by offset.
    strip_candidates: Vec<StripCandidate>,
    /// The row's algebraic floors, one to a span of `THRESHOLD_SPAN` positions.
    algebraic_floors: Vec<u8>,
    /// The block's survivors, the first `survivor_count`; the rest are kept
    /// for their buffers.
    survivors: Vec<Survivor>,
    survivor_count: usize,
}

/// A position of the strip that cleared both thresholds, before its hints
/// are gathered.
#[derive(Clone, Copy, Debug)]
struct StripCandidate {
    /// Its offset in the strip's logs, `(j − strip_start) · width +
    /// position`.
    offset: usize,
    /// Its row `j` of the region, not of the strip.
    row: i64,
    a: i128,
    b: i128,
}

/// One side's state over a lattice's strips: what its strides add to its
/// logs and record of where they stood, and what its hits and starts say
/// of the strip's candidates. The two sides are the same state, held
/// twice by [`HostSweep`]; nothing of one reads the other.
#[derive(Default)]
struct SideSweep {
    /// The strip's logs, a byte a position.
    logs: Vec<u8>,
    /// The walked strides' buckets of the lattice in hand; between lattices
    /// they keep their buffers for the next.
    buckets: Option<Buckets>,
    /// Each row stride's start on each row of the strip, recorded as the
    /// strip is applied: a candidate's row hints are read from these
    /// rather than recomputed.
    starts: Vec<u32>,
    /// Where each row stride stands, carried from strip to strip.
    standing: Vec<u32>,
    /// Each row stride's divisibility multiplier.
    reciprocals: Vec<u64>,
    /// The row strides a strip tests at each candidate rather than walks;
    /// see [`RowStarts::resieve`].
    checked: Vec<u32>,
    /// Each strip candidate's hint list, swapped into its survivor's once
    /// whole and so recycled with them.
    hint_lists: Vec<Vec<u32>>,
}

impl SideSweep {
    /// Takes up a lattice's side: the logs sized to the strip, the row
    /// strides' reciprocals, starts and standings at row 1; the buckets
    /// are [`Self::walk`]'s.
    fn begin(&mut self, side: &Side<'_>, region: Region, width: usize, strip_rows: i64) {
        self.logs.clear();
        self.logs.resize(width * strip_rows as usize, 0);
        self.reciprocals.clear();
        self.reciprocals
            .extend(side.row.iter().map(Stride::divisibility_reciprocal));
        self.starts.clear();
        self.starts
            .resize(side.row.len() * strip_rows as usize, u32::MAX);
        self.standing.clear();
        self.standing
            .extend(side.row.iter().map(|s| s.standing_at(region.i_bound, 1)));
    }

    /// The buckets built over the walked strides.
    fn walk(
        &mut self,
        side: &Side<'_>,
        region: Region,
        width: usize,
        strip_rows: i64,
        block_rows: i64,
    ) {
        let kept = self
            .buckets
            .take()
            .map_or_else(Default::default, Buckets::into_kept);
        self.buckets = Some(Buckets::new(
            side.walked,
            width as i64,
            region,
            strip_rows,
            block_rows,
            kept,
        ));
    }

    /// The side's row strides laid over the strip of `strip_len` rows from
    /// `strip_start`, the first `patterned` of them by pattern, each start
    /// recorded; the logs cleared first.
    fn apply(
        &mut self,
        side: &Side<'_>,
        region: Region,
        width: usize,
        strip_rows: usize,
        strip_start: i64,
        strip_len: i64,
    ) {
        self.logs.fill(0);
        lay_patterns(
            &side.row[..side.patterned],
            &mut self.logs,
            width,
            strip_start..strip_start + strip_len,
            &mut self.starts,
            strip_rows,
            &mut self.standing,
        );
        for ((stride, starts), standing) in side
            .row
            .iter()
            .zip(self.starts.chunks_exact_mut(strip_rows))
            .zip(self.standing.iter_mut())
            .skip(side.patterned)
        {
            stride.apply_strip(
                &mut self.logs,
                region.i_bound,
                strip_start,
                strip_len,
                starts,
                standing,
            );
        }
    }

    /// The walked strides' hits on the strip added to the logs, a slice's
    /// run at a time under the slice's weight. Saturating adds commute, so
    /// order within a run does not matter.
    fn add_walked(&mut self, strip_start: i64) {
        // The logs as a slice of their own, so that the loop holds their
        // place and length in registers: through `self` a store into them
        // had both loaded again every hit.
        let logs = &mut self.logs[..];
        let hits = self
            .buckets
            .as_mut()
            .expect("a block of a lattice begun at row 1")
            .strip(strip_start);
        let shape = hits.shape;
        for (slice, run) in hits.by_slice() {
            for &hit in run {
                let slot = &mut logs[shape.offset(hit)];
                *slot = slot.saturating_add(slice.weight);
            }
        }
    }

    /// The hints of the strip's `candidates` on this side, a list each in
    /// the candidates' order, sorted without repeats and complete for
    /// every stride swept: the walked strides' entries from the buckets'
    /// hits at candidate positions, read against the candidates' bitmap
    /// (small enough for L1) so only a hit at a candidate is looked up by
    /// offset; and the row strides' from their recorded starts, walked or
    /// tested at each candidate as [`RowStarts::resieve`] chooses.
    #[allow(clippy::too_many_arguments)]
    fn hints(
        &mut self,
        side: &Side<'_>,
        width: usize,
        strip_rows: usize,
        strip_start: i64,
        strip_len: usize,
        candidates: &[StripCandidate],
        candidate_bits: &[u64],
    ) -> &mut [Vec<u32>] {
        let count = candidates.len();
        if self.hint_lists.len() < count {
            self.hint_lists.resize_with(count, Vec::new);
        }
        let hints = &mut self.hint_lists[..count];
        for list in hints.iter_mut() {
            list.clear();
        }
        let hits = self
            .buckets
            .as_mut()
            .expect("a block of a lattice begun at row 1")
            .strip(strip_start);
        let shape = hits.shape;
        for (slice, run) in hits.by_slice() {
            if slice.base == NO_HINT {
                continue;
            }
            for &hit in run {
                let offset = shape.offset(hit);
                if (candidate_bits[offset >> 6] >> (offset & 63)) & 1 == 0 {
                    continue;
                }
                if let Ok(which) = candidates.binary_search_by_key(&offset, |c| c.offset) {
                    hints[which].push(slice.base + shape.place(hit));
                }
            }
        }
        let row_starts = RowStarts {
            strides: side.row,
            starts: &self.starts,
            reciprocals: &self.reciprocals,
            recorded_rows: strip_rows,
        };
        row_starts.resieve(
            strip_len,
            width,
            candidates,
            candidate_bits,
            hints,
            &mut self.checked,
        );
        for (which, candidate) in candidates.iter().enumerate() {
            let offset = (candidate.offset % width) as u32;
            let row_in_strip = (candidate.row - strip_start) as usize;
            row_starts.check(&self.checked, row_in_strip, offset, &mut hints[which]);
        }
        hints
    }
}

impl HostSweep {
    /// Sweeps rows `first..=last` of `prepared`.
    ///
    /// A lattice's blocks come in order from row 1, each
    /// [`Prepared::block_rows`] long but the last, and the block from row 1
    /// begins the lattice. A sweep of a lattice leaves the same survivors in
    /// the same order: row by row, along a row from `−i_bound`, every
    /// position whose rational log reaches its row's threshold and whose
    /// algebraic log reaches the threshold at the position, apart from
    /// those with `b = 0` or `a` and `b` not coprime; the row rule the
    /// tests hold it to.
    fn block(&mut self, prepared: &Prepared<'_>, first: i64, last: i64) -> Swept<'_> {
        if first == 1 {
            self.begin(prepared);
        }
        self.strips(prepared, first, last);
        Swept {
            survivors: &mut self.survivors[..self.survivor_count],
        }
    }

    /// Takes up a lattice: each side begun over its strides.
    fn begin(&mut self, prepared: &Prepared<'_>) {
        let Prepared {
            region,
            width,
            strip_rows,
            block_rows,
            ..
        } = *prepared;
        self.rational
            .begin(&prepared.rational, region, width, strip_rows);
        self.algebraic
            .begin(&prepared.algebraic, region, width, strip_rows);
        self.rational
            .walk(&prepared.rational, region, width, strip_rows, block_rows);
        self.algebraic
            .walk(&prepared.algebraic, region, width, strip_rows, block_rows);
    }

    /// Sweeps the strips of rows `first..=last`, leaving their survivors.
    fn strips(&mut self, prepared: &Prepared<'_>, first: i64, last: i64) {
        let Prepared {
            lattice,
            region,
            width,
            strip_rows,
            ref rational,
            ref algebraic,
            rational_form,
            rational_slack,
            unit,
            ref algebraic_threshold,
            ..
        } = *prepared;
        let strip_row_count = strip_rows as usize;
        self.survivor_count = 0;
        let mut strip_start = first;
        while strip_start <= last {
            let strip_end = (strip_start + strip_rows - 1).min(last);
            let strip_len = strip_end - strip_start + 1;
            self.rational.apply(
                rational,
                region,
                width,
                strip_row_count,
                strip_start,
                strip_len,
            );
            self.algebraic.apply(
                algebraic,
                region,
                width,
                strip_row_count,
                strip_start,
                strip_len,
            );
            self.rational.add_walked(strip_start);
            self.algebraic.add_walked(strip_start);

            let rational_logs = &self.rational.logs;
            let algebraic_logs = &self.algebraic.logs;
            let strip_candidates = &mut self.strip_candidates;
            let algebraic_floors = &mut self.algebraic_floors;
            for j in strip_start..=strip_end {
                let row = ((j - strip_start) as usize) * width;
                algebraic_floors.clear();
                algebraic_floors.extend((0..width).step_by(THRESHOLD_SPAN).map(|first| {
                    let last = (first + THRESHOLD_SPAN).min(width) - 1;
                    algebraic_threshold.floor(
                        first as i64 - region.i_bound,
                        last as i64 - region.i_bound,
                        j,
                    )
                }));
                for (start, end, rational_threshold) in
                    rational_form.row_thresholds(region.i_bound, j, rational_slack, unit)
                {
                    let run = &rational_logs[row + start..row + end];
                    let algebraic_run = &algebraic_logs[row + start..row + end];
                    let chunks = run.chunks(SCAN_CHUNK).zip(algebraic_run.chunks(SCAN_CHUNK));
                    for (chunk, (logs, algebraic_chunk)) in chunks.enumerate() {
                        // The algebraic floor first: the rational threshold lets one
                        // position in twenty through, the floor far fewer, so
                        // a chunk whose largest algebraic log is under the
                        // floor of its spans is skipped whole, and most are.
                        let first = start + chunk * SCAN_CHUNK;
                        let floor = algebraic_floors[first / THRESHOLD_SPAN]
                            .min(algebraic_floors[(first + logs.len() - 1) / THRESHOLD_SPAN]);
                        // Each position's two tests as a byte lane, which
                        // the compiler takes sixteen at a time; a chunk with
                        // no lane set is skipped whole, and most are.
                        let mut passes = [0u8; SCAN_CHUNK];
                        for ((pass, &log), &algebraic_log) in
                            passes.iter_mut().zip(logs).zip(algebraic_chunk)
                        {
                            *pass = u8::from(log >= rational_threshold)
                                & u8::from(algebraic_log >= floor);
                        }
                        if passes.iter().fold(0u8, |any, &pass| any | pass) == 0 {
                            continue;
                        }
                        for (place, &pass) in passes.iter().enumerate().take(logs.len()) {
                            if pass == 0 {
                                continue;
                            }
                            let algebraic_log = algebraic_chunk[place];
                            let offset = first + place;
                            let i = offset as i64 - region.i_bound;
                            if algebraic_log < algebraic_threshold.at(i, j) {
                                continue;
                            }
                            let (a, b) = lattice
                                .point(i, j)
                                .expect("the region's corners fit, so every point does");
                            if b == 0 || !crate::coprime(a, b) {
                                continue;
                            }
                            strip_candidates.push(StripCandidate {
                                offset: row + offset,
                                row: j,
                                a,
                                b,
                            });
                        }
                    }
                }
            }
            // Each candidate gets the entries whose strides hit its position,
            // on each side from its recorded starts and its buckets.
            if !strip_candidates.is_empty() {
                strip_candidates.sort_unstable_by_key(|candidate| candidate.offset);
                let candidate_count = strip_candidates.len();
                let candidate_bits = &mut self.candidate_bits;
                candidate_bits.clear();
                candidate_bits.resize((width * strip_row_count).div_ceil(64), 0);
                for candidate in strip_candidates.iter() {
                    candidate_bits[candidate.offset >> 6] |= 1u64 << (candidate.offset & 63);
                }
                let rational_hints = self.rational.hints(
                    rational,
                    width,
                    strip_row_count,
                    strip_start,
                    strip_len as usize,
                    strip_candidates,
                    candidate_bits,
                );
                let algebraic_hints = self.algebraic.hints(
                    algebraic,
                    width,
                    strip_row_count,
                    strip_start,
                    strip_len as usize,
                    strip_candidates,
                    candidate_bits,
                );
                let base = self.survivor_count;
                let survivors = &mut self.survivors;
                if survivors.len() < base + candidate_count {
                    survivors.resize_with(base + candidate_count, Survivor::default);
                }
                for (which, candidate) in strip_candidates.iter().enumerate() {
                    let survivor = &mut survivors[base + which];
                    survivor.a = candidate.a;
                    survivor.b = candidate.b;
                    std::mem::swap(&mut survivor.rational_hints, &mut rational_hints[which]);
                    std::mem::swap(&mut survivor.algebraic_hints, &mut algebraic_hints[which]);
                }
                self.survivor_count = base + candidate_count;
                strip_candidates.clear();
            }
            strip_start = strip_end + 1;
        }
    }
}

/// Splits strides into (per-row, walked): a stride is walked when its
/// modulus is past the row width and it is neither degenerate nor a
/// restricted power, whose rows a walk does not count. A power whose step
/// shares a factor at least as wide as the row also has no walk and stays
/// in the row list.
fn split_by_reach(
    strides: impl Iterator<Item = Stride>,
    width: i64,
    row: &mut Vec<Stride>,
    walked: &mut Vec<Stride>,
) {
    row.clear();
    walked.clear();
    for stride in strides {
        if stride.degenerate
            || stride.row_period > 1
            || stride.modulus <= width
            || stride.step == 0
            // Base primes have a nonzero step coprime to their modulus.
            // Only powers, which carry no base-entry hint, need the gcd.
            || (stride.index == NO_HINT
                && stride.step >= width
                && rump::number_theory::gcd_u64(stride.step as u64, stride.modulus as u64)
                    >= width as u64)
        {
            assert!(
                u32::try_from(stride.modulus - 1).is_ok(),
                "row stride residue exceeds u32"
            );
            row.push(stride);
        } else {
            walked.push(stride);
        }
    }
}

/// One more than the most bits a [`Hit`]'s offset takes: a strip's
/// positions are a power of two under [`WIDEST_ROW`], `2^24`, so a strip
/// has at most `2^23` of them.
const HIT_OFFSET_BITS_MOST: u32 = 24;

/// How a lattice-sieve run is parameterised.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// `i` runs over `[−i_bound, i_bound)`: a row of `2·i_bound` positions,
    /// a power of two, so that a strip of rows is one too and a bucketed hit's
    /// strip and place are a shift and a mask; see `StripWalk`.
    pub i_bound: i64,
    /// `j` runs over `1..=j_bound`.
    pub j_bound: i64,
    /// Log slack below each threshold, absorbing rounded logarithms and unsieved
    /// primes; see `CONFIG.region.tolerance`.
    pub tolerance: u8,
    /// Strides whose modulus is below this, a power's being the power, are
    /// not sieved with; see `CONFIG.region.sieve_floor`. Zero sieves the whole base, the
    /// only setting under which the tests' rectangles lose nothing against
    /// an exhaustive scan; above zero the tolerance stands in for the
    /// strides below, as far as it reaches.
    pub floor: u64,
}

/// A lattice's own region: a run's, as [`Region::shaped`] fits it to the
/// lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shaped {
    region: Region,
    /// How often the run's row was doubled and its rows halved.
    doublings: u32,
}

impl Shaped {
    /// The region the lattice is swept over.
    #[must_use]
    pub fn region(&self) -> Region {
        self.region
    }
}

impl Region {
    /// The region `lattice` is swept over: this one's area, its row doubled
    /// and its rows halved as often as brings the region nearest the
    /// origin, `skew` being the skew the lattice was reduced under.
    ///
    /// The region `|i| < I`, `1 ≤ j ≤ J` on the basis `u`, `v` is, with its
    /// mirror image, `(a, b)` and `(−a, −b)` being one pair, the
    /// parallelogram `|i| ≤ I`, `|j| ≤ J`, whose mean square distance from
    /// the origin under the skew's metric is `(I²|u|² + J²|v|²)/3`, the
    /// cross term vanishing as `i` is symmetric. Both norms grow with that
    /// distance, the algebraic one as its `d`-th power, and the acceptance
    /// falls as they grow, so of the regions of one area the nearest in
    /// that mean yields the most. At a fixed `I·J` the mean square is
    /// least where `ρ = J|v|/(I|u|)` is one, and is the same at `ρ` and at
    /// `1/ρ`; doubling `I` and halving `J` divides `ρ` by four, so the
    /// best count of doublings is the integer nearest `log₄ ρ`, which is
    /// the greatest `k` with `16ᵏ ≤ 4ρ²`. A reduced basis has `|u| ≤ |v|`,
    /// so a region of as many rows as half its row is never narrowed.
    ///
    /// No more doublings than leave a strip a row ([`STRIP_ROWS`]), the
    /// region a row, and the row within [`WIDEST_ROW`]; then a strip and a
    /// bucket block have the run's positions whatever the lattice, and the
    /// scratch a worker holds is as [`scratch_bytes`] states it for the
    /// run's region.
    ///
    /// The lengths are the skew's own doubles ([`Skew::length_squared`]),
    /// the powers of sixteen are exact and the rest is one product and one
    /// quotient of doubles, so every host shapes a lattice alike.
    #[must_use]
    pub fn shaped(self, lattice: &QLattice, skew: &Skew) -> Shaped {
        let side = |bound: i64, vector: (i128, i128)| {
            let bound = bound as f64;
            bound * bound * skew.length_squared(vector)
        };
        let four_rho_squared = 4.0 * side(self.j_bound, lattice.v) / side(self.i_bound, lattice.u);
        let fits = |doublings: u32| {
            doublings <= STRIP_ROWS.trailing_zeros()
                && self.j_bound >> doublings >= 1
                && (self.i_bound << doublings)
                    .checked_mul(2)
                    .is_some_and(|width| width < WIDEST_ROW)
        };
        let (mut doublings, mut power) = (0u32, 16.0f64);
        while power <= four_rho_squared && fits(doublings + 1) {
            doublings += 1;
            power *= 16.0;
        }
        Shaped {
            region: Self {
                i_bound: self.i_bound << doublings,
                j_bound: self.j_bound >> doublings,
                ..self
            },
            doublings,
        }
    }

    /// The region `|i| < i_bound`, `1 ≤ j ≤ j_bound` at the tolerance and
    /// floor of the schedule: the tests' shape.
    #[cfg(test)]
    pub(super) fn of(i_bound: i64, j_bound: i64) -> Self {
        Self {
            i_bound,
            j_bound,
            tolerance: CONFIG.region.tolerance,
            floor: CONFIG.region.sieve_floor,
        }
    }
}

/// Relations from `lattices` special `q` drawn from the middle of the
/// algebraic base, every candidate confirmed exactly: for tests that need
/// relations of a pair and are not about the sieve. In-base `q`, so the
/// relations carry no special column and factor entirely over the bases.
#[cfg(test)]
pub(super) fn sample_relations(
    pair: &PolynomialPair,
    bases: &Bases,
    lattices: usize,
) -> Vec<super::relation::Relation> {
    use super::lattice_geometry::{build, exact_skew};
    use super::special_q::special_qs;
    let skew = exact_skew(pair).expect("a selected pair has a skew");
    let lower = bases.algebraic[bases.algebraic.len() / 2].prime;
    let region = Region::of(256, 256);
    let leftovers = Leftovers::default();
    let mut relations = Vec::new();
    let mut scratch = Scratch::default();
    for q in special_qs(pair.algebraic(), bases, lower, lattices) {
        let lattice = build(q.prime, q.root, &skew).expect("a base prime is a valid q");
        let mut candidates = Vec::new();
        sieve_lattice(
            pair,
            bases,
            &lattice,
            region,
            leftovers,
            &mut candidates,
            &mut scratch,
        );
        relations.extend(candidates.into_iter().filter_map(|c| {
            super::confirmation::examine(pair, bases, c.a, c.b, c.special, leftovers, None)
        }));
    }
    relations
}

#[cfg(test)]
mod tests;
