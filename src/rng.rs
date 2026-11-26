//! Bridging `entropy`'s generators to rump's samplers.
//!
//! `entropy` generators are word-oriented (`next_u64`); rump's samplers take
//! bytes (`fill_bytes`). [`RumpRngAdapter`] joins the two.
//!
//! Factoring uses randomness to choose polynomials, starting points, and
//! curves. Nothing about those is secret, so the generator need not be a
//! CSPRNG, but it should be reproducible, so timings compare and failures can
//! be replayed: [`seeded_rng`] gives that, and [`os_seeded_rng`] a fresh
//! start. The default generator is Jenkins' small fast generator (`Jsf64`).

use entropy::rng::{Jsf64, Rng as Generator, Seedable};
use rump::random::RandomSource as Sampler;
/// A byte-oriented view of any `entropy` generator.
///
/// Bytes come from `next_u64` in little-endian order, eight at a time; a
/// short tail takes the low bytes of one more word and discards the rest.
pub struct RumpRngAdapter<R: Generator> {
    generator: R,
}

impl<R: Generator> RumpRngAdapter<R> {
    /// Wraps a generator.
    pub fn new(generator: R) -> Self {
        Self { generator }
    }
}

impl<R: Generator> Sampler for RumpRngAdapter<R> {
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        for chunk in dest.chunks_mut(8) {
            let word = self.generator.next_u64().to_le_bytes();
            chunk.copy_from_slice(&word[..chunk.len()]);
        }
    }
}

/// The default generator, seeded reproducibly: equal seeds give equal
/// streams of draws. A search over them is reproducible where it draws in
/// the same order, which a choice made on a timing does not promise.
#[must_use]
pub fn seeded_rng(seed: u64) -> RumpRngAdapter<Jsf64> {
    RumpRngAdapter::new(Jsf64::new(seed))
}

/// The default generator, seeded from the operating system.
///
/// For retrying a composite a fixed seed failed on. Runs are not
/// reproducible.
///
/// # Panics
///
/// Panics when the operating system will not supply entropy, which is
/// [`Seedable::from_os_rng`]'s contract. The fallible form is
/// `try_from_os_rng`; this one is used because a caller reaching for a fresh
/// seed has no second choice to fall back to.
#[must_use]
pub fn os_seeded_rng() -> RumpRngAdapter<Jsf64> {
    RumpRngAdapter::new(Jsf64::from_os_rng())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn equal_seeds_give_equal_streams() {
        let draw = |seed| {
            let mut source = seeded_rng(seed);
            let mut bytes = [0u8; 32];
            source.fill_bytes(&mut bytes);
            bytes
        };
        assert_eq!(draw(12_345), draw(12_345));
        assert_ne!(draw(12_345), draw(12_346));
    }

    /// Words `1, 2, 3, ...`, so that every byte the adapter writes is
    /// known.
    struct Counting(u64);

    impl Generator for Counting {
        fn next_u32(&mut self) -> u32 {
            self.next_u64() as u32
        }
        fn next_u64(&mut self) -> u64 {
            self.0 += 1;
            self.0
        }
    }

    #[test]
    fn every_byte_is_written_including_a_short_tail() {
        // Thirteen bytes: the word 1, then the low five bytes of the word
        // 2, the rest of it discarded; the next call starts at the word 3.
        let mut source = RumpRngAdapter::new(Counting(0));
        let mut buffer = [0xffu8; 13];
        source.fill_bytes(&mut buffer);
        assert_eq!(buffer, [1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0]);
        let mut empty = [0xffu8; 0];
        source.fill_bytes(&mut empty);
        let mut next = [0xffu8; 3];
        source.fill_bytes(&mut next);
        assert_eq!(next, [3, 0, 0]);
    }
}
