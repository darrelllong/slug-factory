//! A walk enumerates a large prime's hits across the region in row order,
//! by the method of Franke and Kleinjung.

/// Enumerates the positions where a large stride lands inside its strip, in
/// row order, in amortised constant time per hit after an entry scan.
///
/// Franke & Kleinjung, *Continued fractions and lattice sieving*, SHARCS
/// 2005. Extended Euclid on `(p, s)` yields remainders `r_k ≡ (−1)^k x_k s
/// (mod p)`; descending until both parities carry a remainder below the
/// strip width gives two increments — advancing `x_rise` rows raises the
/// offset by `r_rise`, advancing `x_fall` rows lowers it by `r_fall`, both
/// below `W` — and from any in-strip offset the next hit is the valid
/// candidate of smallest row advance among the fall, the rise, and their
/// sum, the last of which is always in-strip when both singles are not.
/// Entry — the first in-strip row — is an incremental scan, one add and
/// compare per row, expected `p/W` rows; every hit after it costs a
/// constant.
///
/// The walk stands at one number, the position `row · W + offset` over the
/// region, and each increment is one number too, `x · W ± r`: a step is two
/// compares on the offset, which is the position's low bits since `W` is a
/// power of two, and one add, and the fill reads a hit's strip and its place
/// within it off the position by a shift and a mask. The fill streams the
/// walk list once a block, and at a worker a core waits on memory for it, so a walk
/// is as few bytes as its region
/// allows: the position and the increments in the region's [`Linear`] word,
/// the two offsets that gate them in its offset word. Sixteen bytes in the
/// narrow word, thirty-two in the wide. A walk past the region stands at
/// the region's end, `(limit + 1) · W`.
#[derive(Clone)]
pub(super) struct StripWalk<L: Linear> {
    pub(super) position: L,
    /// `x_rise · W + r_rise` and `x_fall · W − r_fall`.
    rise: L,
    fall: L,
    /// The gates: the walk falls where the offset is at or past
    /// `W − r_rise` and rises where it is under `r_fall`.
    rise_offset: L::Offset,
    fall_offset: L::Offset,
}

/// A walk's word: the position and the increments, and the offsets that
/// gate them. A row increment can be nearly the modulus, but one past the
/// region's end ends the walk whatever its size, so an increment is stored
/// clamped to `limit + 1` rows, and the word need hold the region's end and
/// two such; see [`narrow_walks`].
pub(super) trait Linear: Copy {
    /// The offset word, holding every offset below the strip.
    type Offset: Copy + Into<u32>;
    fn linear(value: u64) -> Self;
    fn widen(self) -> u64;
    fn offset(value: u32) -> Self::Offset;
}

impl Linear for u64 {
    type Offset = u32;

    fn linear(value: u64) -> Self {
        value
    }

    fn widen(self) -> u64 {
        self
    }

    fn offset(value: u32) -> u32 {
        value
    }
}

impl Linear for u32 {
    type Offset = u16;

    // Truncations, not conversions: [`narrow_walks`] holds for every walk
    // built in this word.
    fn linear(value: u64) -> Self {
        debug_assert!(value <= u64::from(Self::MAX), "a narrow walk's region fits");
        value as Self
    }

    fn widen(self) -> u64 {
        u64::from(self)
    }

    fn offset(value: u32) -> u16 {
        debug_assert!(value <= u32::from(u16::MAX), "a narrow walk's strip fits");
        value as u16
    }
}

/// Whether walks over `strip` positions and `limit` rows fit the narrow
/// word: every offset is below a strip of at most `2¹⁶`, and the position
/// after a step is below the region's end plus two clamped increments,
/// `3 · (limit + 2) · strip`, which must fit thirty-two bits; a product
/// past `i64` is past that.
pub(super) fn narrow_walks(strip: i64, limit: i64) -> bool {
    strip <= 1 << 16
        && limit
            .checked_add(2)
            .and_then(|rows| rows.checked_mul(3))
            .and_then(|rows| rows.checked_mul(strip))
            .is_some_and(|reach| reach <= 1 << 32)
}

impl<L: Linear> StripWalk<L> {
    /// The walk over rows `1..=limit` of a strip `strip` positions wide, a
    /// power of two, or `None` when the shape does not profit: `s = 0`,
    /// `p` not past the strip, an empty strip, or `gcd(p, s)` at least the
    /// strip width. Such strides are sieved by row.
    pub(super) fn new(
        modulus: i64,
        step: i64,
        origin: i64,
        strip: i64,
        limit: i64,
    ) -> Option<Self> {
        if step == 0 || modulus <= strip || strip < 1 {
            return None;
        }
        debug_assert!(
            (strip as u64).is_power_of_two(),
            "a strip is a power of two"
        );
        // Euclid until both parities sit below the strip. After the loop,
        // r_cur < strip; one more division brings the other parity down,
        // since r_next = r_prev mod r_cur < r_cur < strip. In the word: the
        // remainders are below the modulus and the coefficients at most it.
        let word = |value: i64| {
            u32::try_from(value).expect("a walked stride's shape fits thirty-two bits")
        };
        let (modulus, step, strip) = (word(modulus), word(step), word(strip));
        let (mut r_prev, mut r_cur) = (modulus, step);
        let (mut x_prev, mut x_cur) = (0u32, 1u32);
        let mut cur_is_even = true; // r_cur = s at k = 0: sign +, so k is even
        while r_cur >= strip {
            let q = r_prev / r_cur;
            (r_prev, r_cur) = (r_cur, r_prev - q * r_cur);
            (x_prev, x_cur) = (x_cur, x_prev + q * x_cur);
            cur_is_even = !cur_is_even;
        }
        if r_cur == 0 {
            // Not reached for a prime p and 0 < s < p: the gcd is one, so the
            // loop exits with a positive remainder first. A prime power
            // whose step shares a factor at or past the strip with it does
            // reach this, and gets no walk.
            return None;
        }
        // The opposite parity's vector is r_prev reduced *partially*: the
        // fewest subtractions of r_cur that bring it below the strip. A full
        // quotient step would minimise the remainder, but the walk needs the
        // row count minimal among remainders below the strip, and would skip
        // hits otherwise.
        let k = (r_prev - (strip - 1)).div_ceil(r_cur);
        let partial_r = r_prev - k * r_cur;
        let partial_x = x_prev + k * x_cur;
        let (rise, rise_rows, fall, fall_rows) = if cur_is_even {
            // r_cur raises (+); the partial vector carries r_prev's parity.
            (r_cur, x_cur, partial_r, partial_x)
        } else {
            (partial_r, partial_x, r_cur, x_cur)
        };
        // The partial reduction's guarantee, which `step` relies on: one
        // more subtraction of `r_cur` would have kept the partial vector at
        // or above the strip, so the two increments sum to at least the
        // strip width and no offset admits both moves.
        debug_assert!(
            rise + fall >= strip,
            "increments {rise} + {fall} below the strip {strip}"
        );
        let limit = word(limit);
        let (width, end) = (u64::from(strip), (u64::from(limit) + 1) * u64::from(strip));
        // Both row counts are at least one, so the fall is positive; the
        // clamp is formed in the wide word, the limit being any of `u32`.
        let clamp = |rows: u32| u64::from(rows).min(u64::from(limit) + 1) * width;
        let mut walk = Self {
            position: L::linear(end),
            rise: L::linear(clamp(rise_rows) + u64::from(rise)),
            fall: L::linear(clamp(fall_rows) - u64::from(fall)),
            rise_offset: L::offset(rise),
            fall_offset: L::offset(fall),
        };
        let (modulus, step) = (i64::from(modulus), i64::from(step));
        let strip = i64::from(strip);
        // Entry. The origin is the offset at row zero. When it lies in the
        // strip, as the sweep's always does (it is the index of `i = 0`),
        // row zero is an in-strip point of the same affine lattice, and one
        // transition from it gives the first hit at a positive row, since
        // the transition lemma holds from any in-strip point.
        let mut offset = origin.rem_euclid(modulus);
        if offset < strip {
            walk.position = L::linear(walk.step(offset as u64, width).min(end));
            return Some(walk);
        }
        // A general origin: incremental scan from row one, one add and a
        // wrap per row, bounded by `limit`.
        let limit = i64::from(limit);
        let mut row = 0i64;
        loop {
            row += 1;
            if row > limit {
                return Some(walk);
            }
            offset += step;
            if offset >= modulus {
                offset -= modulus;
            }
            if offset < strip {
                break;
            }
        }
        walk.position = L::linear(row as u64 * width + offset as u64);
        Some(walk)
    }

    /// The next hit as `(row, offset)`, rows strictly increasing, over the
    /// walk's `strip` and `limit`.
    #[cfg(test)]
    pub(super) fn next_hit(&mut self, strip: u32, limit: u32) -> Option<(i64, i64)> {
        let width = u64::from(strip);
        let end = (u64::from(limit) + 1) * width;
        let position = self.position.widen();
        if position >= end {
            return None;
        }
        self.position = L::linear(self.step(position, width).min(end));
        Some(((position / width) as i64, (position % width) as i64))
    }

    /// The position of the lattice point in the strip after `position`, in
    /// a strip `width` wide; past the region it is some position at or past
    /// the end, which the caller clamps. See [`Stepper::step`].
    #[inline]
    fn step(&self, position: u64, width: u64) -> u64 {
        self.stepper().step(position, width)
    }

    /// The walk's increments and gates as plain words, to step from: held
    /// by value in the fill's loop, they live in registers whatever the loop
    /// stores, where through `&self` every bucket write, which the compiler
    /// cannot tell from a write to the walk, had them loaded again.
    #[inline]
    pub(super) fn stepper(&self) -> Stepper {
        Stepper {
            rise: self.rise.widen(),
            fall: self.fall.widen(),
            rise_offset: u64::from(self.rise_offset.into()),
            fall_offset: u64::from(self.fall_offset.into()),
        }
    }
}

/// A walk's increments and gates, by value: what [`Stepper::step`] reads.
#[derive(Clone, Copy)]
pub(super) struct Stepper {
    rise: u64,
    fall: u64,
    rise_offset: u64,
    fall_offset: u64,
}

impl Stepper {
    /// The position after `position` in a strip `width` wide, the
    /// Franke–Kleinjung transition: fall where the rise would leave the
    /// strip, rise where the fall would, both where neither fits. The
    /// increments sum to at least the strip width (the partial reduction in
    /// [`StripWalk::new`]), so no offset admits both, and the two
    /// conditions are independent: two conditional adds, no branch.
    #[inline]
    pub(super) fn step(self, position: u64, width: u64) -> u64 {
        let offset = position & (width - 1);
        let fall = if offset >= width - self.rise_offset {
            self.fall
        } else {
            0
        };
        let rise = if offset < self.fall_offset {
            self.rise
        } else {
            0
        };
        position + fall + rise
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_strip_walk_agrees_with_a_row_scan() {
        // Both words over the same shapes: the narrow one's clamped row
        // increments must end a walk exactly where the wide one's do.
        strip_walk_agrees_with_a_row_scan::<u32>();
        strip_walk_agrees_with_a_row_scan::<u64>();
    }

    fn strip_walk_agrees_with_a_row_scan<L: Linear>() {
        // Random shapes of every parity: the same rows and offsets, in order.
        let mut state = 0x5eed_cafe_1234_5678u64;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state
        };
        let mut exercised = 0usize;
        for _ in 0..4_000 {
            let modulus = ((next() % 1_000_000) + 17) as i64 | 1;
            let strip = 1i64 << (next() % 13);
            if modulus <= strip {
                continue;
            }
            let step = (next() % (modulus as u64 - 1) + 1) as i64;
            let origin = (next() % modulus as u64) as i64;
            let limit = ((next() % 2_000) + 1) as i64;
            let Some(mut walk) = StripWalk::<L>::new(modulus, step, origin, strip, limit) else {
                continue;
            };
            let mut expected = Vec::new();
            for j in 1..=limit {
                let offset = (j * step + origin).rem_euclid(modulus);
                if offset < strip {
                    expected.push((j, offset));
                }
            }
            let mut got = Vec::new();
            while let Some(hit) = walk.next_hit(strip as u32, limit as u32) {
                got.push(hit);
                assert!(got.len() <= expected.len() + 1, "walk overruns");
            }
            assert_eq!(
                got, expected,
                "p={modulus} s={step} o={origin} W={strip} limit={limit}"
            );
            exercised += 1;
        }
        assert!(exercised > 3_000, "too few shapes exercised: {exercised}");
    }

    /// The fill streams a walk a block; the words are what [`StripWalk`]
    /// says they are.
    #[test]
    fn a_walk_is_sixteen_bytes_narrow_and_thirty_two_wide() {
        assert_eq!(std::mem::size_of::<StripWalk<u32>>(), 16);
        assert_eq!(std::mem::size_of::<StripWalk<u64>>(), 32);
        assert!(narrow_walks(1 << 13, 4_096), "RSA-140's region is narrow");
        assert!(!narrow_walks(1 << 17, 1_000), "a row of 2^17 is not");
        assert!(
            !narrow_walks(1 << 16, 1 << 15),
            "nor a region of 2^31 positions"
        );
        assert!(
            !narrow_walks(1 << 16, i64::MAX),
            "a row count past the word is refused, not wrapped"
        );
    }
}
