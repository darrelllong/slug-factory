//! The buckets hold the walked primes' hits. A hit is put in its strip's
//! bucket as the walk finds it, and a strip's bucket is read back when the
//! strip is sieved.

use super::stride::Stride;
use super::walk::{narrow_walks, Linear, StripWalk};
use super::{Region, NO_HINT, WIDEST_ROW};

/// The rows a bucket block holds: the region's, in whole strips, up to
/// [`BLOCK_ROWS_MOST`] of the run's rows, which is as many fewer as the
/// lattice's row is wider, `doublings` halvings, so that a block has the
/// run's positions at the most whatever the lattice's shape. A block's fill
/// visits every walk, hit or not, and a visit costs about what two hits
/// do, so the fewest blocks is the cheapest fill; the most bounds the
/// buckets' memory.
pub(super) fn block_rows(j_bound: i64, strip_rows: i64, doublings: u32) -> i64 {
    ((j_bound + strip_rows - 1) / strip_rows)
        .max(1)
        .saturating_mul(strip_rows)
        .min((BLOCK_ROWS_MOST >> doublings).max(strip_rows))
}

/// The most rows of a bucket block, which bounds the buckets: they hold
/// every walked hit of the block's rows, four bytes each.
const BLOCK_ROWS_MOST: i64 = 4096;

/// A side's buckets in the word its region allows; see [`narrow_walks`].
pub(super) enum Buckets {
    Narrow(BlockBuckets<u32>),
    Wide(BlockBuckets<u64>),
}

/// The buffers a side's buckets keep from lattice to lattice.
#[derive(Default)]
pub(super) struct Kept {
    narrow: Vec<StripWalk<u32>>,
    wide: Vec<StripWalk<u64>>,
    places: Vec<u32>,
    store: Vec<Hit>,
    next: Vec<u64>,
}

impl Buckets {
    /// Buckets for `walked` over a region, as [`BlockBuckets::new`], in the
    /// narrow word where the region allows it.
    pub(super) fn new(
        walked: &[Stride],
        width: i64,
        region: Region,
        strip_rows: i64,
        block_rows: i64,
        kept: Kept,
    ) -> Self {
        let Kept {
            narrow,
            wide,
            places,
            store,
            next,
        } = kept;
        if narrow_walks(width, region.j_bound) {
            Self::Narrow(BlockBuckets::new(
                walked, width, region, strip_rows, block_rows, narrow, places, store, next,
            ))
        } else {
            Self::Wide(BlockBuckets::new(
                walked, width, region, strip_rows, block_rows, wide, places, store, next,
            ))
        }
    }

    pub(super) fn into_kept(self) -> Kept {
        match self {
            Self::Narrow(buckets) => {
                let (narrow, places, store, next) = buckets.into_parts();
                Kept {
                    narrow,
                    places,
                    store,
                    next,
                    ..Kept::default()
                }
            }
            Self::Wide(buckets) => {
                let (wide, places, store, next) = buckets.into_parts();
                Kept {
                    wide,
                    places,
                    store,
                    next,
                    ..Kept::default()
                }
            }
        }
    }

    /// See [`BlockBuckets::strip`].
    pub(super) fn strip(&mut self, strip_start: i64) -> StripHits<'_> {
        match self {
            Self::Narrow(buckets) => buckets.strip(strip_start),
            Self::Wide(buckets) => buckets.strip(strip_start),
        }
    }
}

/// The walked strides' hits, streamed a block of rows at a time.
///
/// Buckets for a whole region would hold every hit at once, hundreds of
/// megabytes per lattice at larger sizes. The walks are row-ordered, so each
/// block drains every walk up to its boundary and no hit is buffered longer
/// than one block.
pub(super) struct BlockBuckets<L: Linear> {
    /// The walked strides' walks, and beside each its place within its
    /// slice: what the fill reads of a stride, and nothing else.
    pub(super) walks: Vec<StripWalk<L>>,
    pub(super) places: Vec<u32>,
    /// The walks in runs that share a weight and a reach of base entries.
    pub(super) slices: Vec<Slice>,
    /// Where each slice's hits end in each strip's bucket, a strip's slices
    /// together.
    ends: Vec<u32>,
    /// Rows per block: a trade between bucket memory and drain overhead.
    block_rows: i64,
    /// The first row of the block currently in `store`.
    block_start: i64,
    /// Rows per strip, and the row width: a hit's offset within its strip
    /// is `(row − strip start)·width + offset`.
    strip_rows: i64,
    width: i64,
    /// The last row walked, the region's.
    limit: u32,
    /// The block's buckets, one a strip, each `capacity` hits of room in
    /// one store, the walks writing through a cursor a strip: the largest
    /// stream in the sieve, and a write through a `Vec` a bucket loaded and
    /// stored that bucket's length and compared its room every hit.
    /// A cursor is the store index of the bucket's next free hit in its
    /// low word and the bucket's end in its high word: a hit's write reads
    /// one word, compares in registers, and adds one to it, and a strip's
    /// place in the store is not multiplied out a hit.
    pub(super) store: Vec<Hit>,
    cursors: Vec<u64>,
    pub(super) capacity: usize,
    pub(super) shape: HitShape,
    /// Where each walk stands after the block being filled, committed once
    /// the block fits: a block that overflows a bucket is filled again with
    /// twice the room, from where the walks stood.
    pub(super) next: Vec<u64>,
    filled: bool,
}

/// A bucket entry in four bytes: the offset within the strip in the low
/// bits, as many as the strip's positions take, and the base entry's place
/// within its [`Slice`] in the rest; [`HitShape`] says where the split is.
/// The weight is the slice's. Four bytes rather than eight because the fill
/// that writes them is memory-bound.
#[derive(Clone, Copy, Debug)]
pub(super) struct Hit(u32);

/// How a [`Hit`] splits its word between the strip offset and the place:
/// the offset takes the bits the strip's positions need and the place the
/// rest, so a slice reaches as many entries as the word allows. A slice's
/// hits are one run of each strip's bucket with an end recorded a strip,
/// and the sweep's two passes over a strip's hits go slice by slice, so
/// the fewest slices is the cheapest.
#[derive(Clone, Copy, Debug)]
pub(super) struct HitShape {
    offset_bits: u32,
}

impl HitShape {
    /// For a strip of `positions`, a power of two below [`WIDEST_ROW`].
    pub(super) fn new(positions: u64) -> Self {
        debug_assert!(positions.is_power_of_two() && positions < WIDEST_ROW as u64);
        Self {
            offset_bits: positions.trailing_zeros(),
        }
    }

    /// The most a slice's entry lies past its base.
    pub(super) fn reach(self) -> u32 {
        (1u32 << (u32::BITS - self.offset_bits)) - 1
    }

    fn pack(self, offset: u32, place: u32) -> Hit {
        debug_assert!(offset < 1 << self.offset_bits && place <= self.reach());
        Hit(offset | (place << self.offset_bits))
    }

    pub(super) fn offset(self, hit: Hit) -> usize {
        (hit.0 & ((1 << self.offset_bits) - 1)) as usize
    }

    pub(super) fn place(self, hit: Hit) -> u32 {
        hit.0 >> self.offset_bits
    }
}

/// A run of consecutive walks with one weight whose base entries lie within
/// the slice's reach of the first's, the places a [`Hit`] has bits for past
/// its strip offset ([`HitShape::reach`]), so that a hit carries its entry
/// as that place and its weight not at all. `base` is the first walk's
/// entry, or [`NO_HINT`] for a run of walks that add to no entry.
#[derive(Clone, Copy, Debug)]
pub(super) struct Slice {
    first: usize,
    end: usize,
    pub(super) weight: u8,
    pub(super) base: u32,
}

/// One strip's hits, slice by slice. Every walk's hits land in its strip's
/// bucket in walk order, so a slice's hits are one run of the bucket, ending
/// where `ends` says.
pub(super) struct StripHits<'a> {
    hits: &'a [Hit],
    pub(super) shape: HitShape,
    slices: &'a [Slice],
    /// Where each slice's hits end in this strip's bucket, one to a slice.
    ends: &'a [u32],
}

impl StripHits<'_> {
    /// Each slice with its run of this strip's hits.
    pub(super) fn by_slice(&self) -> impl Iterator<Item = (Slice, &[Hit])> + '_ {
        let mut start = 0;
        self.slices.iter().zip(self.ends).map(move |(slice, &end)| {
            let run = &self.hits[start..end as usize];
            start = end as usize;
            (*slice, run)
        })
    }
}

impl<L: Linear> BlockBuckets<L> {
    /// Buckets for `walked` over a region, `block_rows` rows a block (see
    /// [`block_rows`]), in whole strips of `strip_rows`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        walked: &[Stride],
        width: i64,
        region: Region,
        strip_rows: i64,
        block_rows: i64,
        mut walks: Vec<StripWalk<L>>,
        mut places: Vec<u32>,
        store: Vec<Hit>,
        next: Vec<u64>,
    ) -> Self {
        walks.clear();
        walks.reserve(walked.len());
        places.clear();
        places.reserve(walked.len());
        let mut slices: Vec<Slice> = Vec::new();
        // The open slice: a walk joins it where it keeps the weight and
        // lies within the reach, else closes it and opens its own.
        let (mut weight, mut base) = (0u8, NO_HINT);
        let mut first = 0;
        // A walk of modulus p lands on one position in p, so a block puts
        // `positions / p` hits in a strip for each walk, summed. The room
        // past that mean is six times its square root: the count is a sum
        // over the walks of counts bounded by the strip's rows, so for the
        // means of hundreds and up the sieve runs at the sum is rarely
        // exceeded, and when it is the block is filled again with twice the
        // room, the same hits either way.
        let mut expected = 0.0f64;
        let shape = HitShape::new((strip_rows * width) as u64);
        let reach = shape.reach();
        for stride in walked {
            let walk = StripWalk::new(
                stride.modulus,
                stride.step,
                region.i_bound,
                width,
                region.j_bound,
            )
            .expect("split_by_reach leaves only strides that admit a walk");
            expected += (strip_rows * width) as f64 / stride.modulus as f64;
            let index = stride.index;
            let reaches = if base == NO_HINT {
                index == NO_HINT
            } else {
                index != NO_HINT && index >= base && index - base <= reach
            };
            if walks.len() == first || stride.weight != weight || !reaches {
                if walks.len() > first {
                    slices.push(Slice {
                        first,
                        end: walks.len(),
                        weight,
                        base,
                    });
                }
                (weight, base, first) = (stride.weight, index, walks.len());
            }
            places.push(if base == NO_HINT { 0 } else { index - base });
            walks.push(walk);
        }
        if walks.len() > first {
            slices.push(Slice {
                first,
                end: walks.len(),
                weight,
                base,
            });
        }
        // The block is whole strips.
        let block_rows = (block_rows / strip_rows).max(1) * strip_rows;
        assert!(
            strip_rows * width < WIDEST_ROW,
            "a strip's positions leave a bucket entry its place"
        );
        assert!(
            ((strip_rows * width) as u64).is_power_of_two(),
            "a strip's positions are a power of two, so a hit's strip is a shift"
        );
        let strips = (block_rows / strip_rows) as usize;
        let capacity = (expected + 6.0 * expected.sqrt()).ceil() as usize + 1;
        let mut buckets = Self {
            walks,
            places,
            slices,
            ends: Vec::new(),
            block_rows,
            block_start: 0,
            strip_rows,
            width,
            limit: u32::try_from(region.j_bound).expect("a walked region fits thirty-two bits"),
            store,
            cursors: vec![0; strips],
            capacity,
            shape,
            next,
            filled: false,
        };
        buckets.make_room();
        buckets
    }

    /// The store sized to the strips' capacity; what it held is never read
    /// past a cursor, so it is not cleared. Room a lattice's overflow grew
    /// is given back here, at the next lattice's size: a worker's scratch
    /// stays what [`super::scratch_bytes`] states.
    pub(super) fn make_room(&mut self) {
        // A cursor packs its end in the high 32 bits of a u64. The total
        // capacity must fit there, on construction and after growth.
        let room = self
            .cursors
            .len()
            .checked_mul(self.capacity)
            .filter(|&room| room <= u32::MAX as usize)
            .expect("bucket offsets: a strip cursor packs the strips' capacity in thirty-two bits");
        if self.store.len() != room {
            self.store.resize(room, Hit(0));
            self.store.shrink_to(room);
        }
    }

    /// The buffers back, for the next lattice.
    fn into_parts(self) -> (Vec<StripWalk<L>>, Vec<u32>, Vec<Hit>, Vec<u64>) {
        (self.walks, self.places, self.store, self.next)
    }

    /// The hits of the strip starting at row `strip_start`, as offsets
    /// within the strip, filling the block that holds it on first touch.
    /// Strips must be requested in ascending order and aligned as the
    /// sweep aligns them.
    pub(super) fn strip(&mut self, strip_start: i64) -> StripHits<'_> {
        if !self.filled || strip_start >= self.block_start + self.block_rows {
            self.fill_block(strip_start);
        }
        let strip = ((strip_start - self.block_start) / self.strip_rows) as usize;
        let count = self.slices.len();
        let from = strip * self.capacity;
        StripHits {
            hits: &self.store[from..self.cursors[strip] as u32 as usize],
            shape: self.shape,
            slices: &self.slices,
            ends: &self.ends[strip * count..(strip + 1) * count],
        }
    }

    fn fill_block(&mut self, block_start: i64) {
        self.block_start = block_start;
        self.filled = true;
        while !self.fill_block_once(block_start) {
            self.capacity *= 2;
            self.make_room();
        }
    }

    /// One attempt at the block: every walk's hits up to the block's end
    /// into its strips' buckets, false when a bucket overflows. The walks
    /// are read and not moved; where each stands after the block goes to
    /// `next`, and is committed only when the block fits.
    ///
    /// The loop keeps to registers: positions are relative to the block,
    /// so the block's base is not subtracted a hit; a hit's strip is its
    /// position shifted and its offset the rest; the strip's cursor is one
    /// word, the store index and the bucket's end, read, compared and
    /// written back plus one; and the walk's stepper is by value. The
    /// store's own bounds check is the one compare left a hit.
    fn fill_block_once(&mut self, block_start: i64) -> bool {
        let width = self.width as u64;
        let block_base = block_start as u64 * width;
        let end = (u64::from(self.limit) + 1) * width;
        let block_end = (block_base + self.block_rows as u64 * width).min(end);
        let span = block_end - block_base;
        let shape = self.shape;
        let shift = shape.offset_bits;
        // A hit with `i` and `j` both even is no relation (see
        // `Stride::apply_strip`): the row's parity is the position's bit
        // above the row width, with the block's first row added, and `i`'s
        // is the offset's against `i_bound`'s. The entry is written either
        // way and kept, the cursor moved, only for a hit off that
        // sublattice: no branch a hit, and a quarter fewer entries.
        let row_bits = width.trailing_zeros();
        let first_row = block_start as u64;
        let skipped = (width / 2) & 1;
        let count = self.slices.len();
        let strips = self.cursors.len();
        let capacity = self.capacity as u64;
        self.ends.clear();
        self.ends.resize(strips * count, 0);
        for (strip, cursor) in self.cursors.iter_mut().enumerate() {
            let base = strip as u64 * capacity;
            *cursor = base | ((base + capacity) << 32);
        }
        self.next.clear();
        self.next.resize(self.walks.len(), 0);
        let (store, cursors, next) = (
            &mut self.store[..],
            &mut self.cursors[..],
            &mut self.next[..],
        );
        for (s, slice) in self.slices.iter().enumerate() {
            let walks = &self.walks[slice.first..slice.end];
            let places = &self.places[slice.first..slice.end];
            let next = &mut next[slice.first..slice.end];
            for ((walk, &place), next) in walks.iter().zip(places).zip(next) {
                let stepper = walk.stepper();
                let mut position = walk.position.widen().saturating_sub(block_base);
                while position < span {
                    let strip = (position >> shift) as usize;
                    let cursor = cursors[strip];
                    let at = cursor as u32;
                    if at == (cursor >> 32) as u32 {
                        return false;
                    }
                    store[at as usize] = shape.pack(position as u32 & ((1 << shift) - 1), place);
                    let row_odd = ((position >> row_bits) ^ first_row) & 1;
                    let i_odd = (position ^ skipped) & 1;
                    cursors[strip] = cursor + (row_odd | i_odd);
                    position = stepper.step(position, width);
                }
                *next = (position + block_base).min(end);
            }
            for (strip, &cursor) in cursors.iter().enumerate() {
                self.ends[strip * count + s] = cursor as u32 - (strip as u64 * capacity) as u32;
            }
        }
        for (walk, &position) in self.walks.iter_mut().zip(self.next.iter()) {
            walk.position = L::linear(position);
        }
        true
    }
}
