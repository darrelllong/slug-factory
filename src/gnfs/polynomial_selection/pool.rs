//! A search's candidates as a sample, from which whether to go on
//! searching is decided.
//!
//! The search is a search with recall at a cost a draw. Each special prime
//! makes candidates, every one a fresh draw from one distribution
//! (`kleinjung::raw::Band`); the best so far is kept; and the sieve that
//! follows costs in inverse proportion to the best pair's Murphy `E`,
//! which is by its definition the yield expected of the pair. The stages
//! after the sieve are no part of it: the relations they need are the
//! parameters', whatever the pair. For such a search the expected gain is
//! greatest when it goes on exactly while the expected improvement of a
//! further draw over the best in hand is worth more than the draw costs
//! (Weitzman, *Optimal search for the best alternative*, Econometrica 47,
//! 1979).
//!
//! The inverse proportion holds for a pair's relations a lattice at one
//! special `q`. A sieve projected for one pair and carried to a better one
//! in that proportion has been measured too long, in five readings of
//! five and by a ninth to a third, for a cause not settled. So a projection carried
//! is used only where its
//! error is bounded: for the largest block. Too long, it costs about
//! that one block; too short, it gives another answer, and every other
//! answer is asked again on a projection made for the pair in hand
//! ([`Pool::priced`]).
//!
//! The improvement is read from the pool's own upper tail. The excesses
//! of a sample over a high threshold are in the limit exponential for a
//! distribution with a light tail (Balkema & de Haan, *Residual life time
//! at great age*, Annals of Probability 2, 1974; Pickands, *Statistical
//! inference using extreme order statistics*, Annals of Statistics 3,
//! 1975), and the maximum-likelihood scale `b` of an exponential is the
//! mean excess. A further candidate exceeds the best of the `n` in hand
//! with probability `1/(n + 1)`: they are draws from one distribution,
//! and each of the `n + 1` is as likely the best as another. It exceeds
//! it by `b` on average, an exponential's excess over any level being of
//! its scale. So the best of `n′` candidates is expected `b·ln(n′/n)`
//! past the best of `n`, and the candidates growing with the special
//! primes, a search taken from `m` special primes to `m′` saves
//! `S·(b/M)·ln(m′/m)` of a sieve that costs `S` under the best pair
//! `M`, to the first order in `b/M`, for `(m′ − m)·c` at a cost `c` a
//! special prime. The gain is greatest at `m′ = S·b/(M·c)`, where the
//! last special prime saves what it costs, which is Weitzman's
//! condition. A search that has taken as many has had enough, and a
//! shorter one takes the block that brings it there ([`Pool::next`]).
//!
//! That is for a best of `n` not looked at. The best in hand may be a
//! lucky one, far above the tail, and then a further candidate exceeds
//! it less often than one in `n + 1`. With `k` of the `n` above the
//! threshold `t`, the exponential fitted there gives the chance as
//! `p = (k/n)·e^{−(M−t)/b}`. For a tail whose hazard does not fall, as a
//! normal's does not, the chance of an excess over the threshold crosses
//! an exponential's of the same mean once, from above, and is the
//! smaller past the crossing (Barlow & Proschan, *Mathematical Theory of
//! Reliability*, Wiley, 1965, ch. 2); and the mean excess further out is
//! no more than `b`. A pool's best is past the crossing but in a pool of
//! a few candidates, where the two chances differ little. So `p` is too
//! large, and `S·(b/M)·ρ·p`, with `ρ` candidates a special prime, is
//! more than a special prime is expected to save. Where even that is no
//! more than `c` the search has had enough, short of its length or not.
//! The fit is used for nothing else: it expects too many past the best,
//! and a search that went on while it said so ran several times its
//! length.
//!
//! The scale is the threshold's, and the candidates that count are at
//! the best. In a normal population the mean excess there is the
//! threshold's over `√2`, with the tail read from the best `√n`; the
//! search is then `√2` longer than its best length, which costs it
//! `0.07·S·b/M`, under a hundredth of the sieve.
//!
//! Two things here are not derived. The tail is read from the best `√n`
//! of `n` candidates, which meets the theorem's conditions (`k` grows
//! without bound and `k/n` falls to nothing) as other choices would; read
//! lower in a pool the scale is larger. And a
//! block is at most the special primes the pool has taken: `n` candidates
//! show exceedances down to a probability of about `1/n`, and the fit is
//! used to decide about as many again and not further.

/// What a pool says of going on with its search ([`Pool::next`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    /// The special primes of the block to take next.
    Block(usize),
    /// No block is expected to save the sieve what it costs.
    Enough,
}

impl Next {
    /// The answer for a search that can take `room` special primes more
    /// and none past them: a block within the room, and enough where
    /// there is none.
    #[must_use]
    pub fn within(self, room: usize) -> Self {
        match self {
            Self::Block(block) if room > 0 => Self::Block(block.min(room)),
            Self::Block(_) | Self::Enough => Self::Enough,
        }
    }
}

/// A pool priced ([`Pool::priced`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Priced {
    /// What the pool says of going on.
    pub next: Next,
    /// The sieve it was asked before, in seconds, where the answer
    /// turned on one.
    pub sieve: Option<f64>,
    /// The projection to keep for the next pricing: a sieve's seconds,
    /// and the best `E` the pool had when it was made.
    pub kept: Option<(f64, f64)>,
}

/// The upper tail of a sample, read by its excesses over a threshold
/// (see the module): `count` of the sample's values lie above
/// `threshold`, by `scale` in the mean, which is the maximum-likelihood
/// scale of an exponential fitted to them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tail {
    /// The value the tail is taken above.
    pub threshold: f64,
    /// The mean excess over the threshold of the values above it.
    pub scale: f64,
    /// How many values are above the threshold.
    pub count: usize,
}

impl Tail {
    /// The tail of `descending` above the value after its best `count`.
    /// `None` where there is no such value or no value above it, or where
    /// the excess is not a positive number.
    #[must_use]
    pub fn above(descending: &[f64], count: usize) -> Option<Self> {
        let threshold = *descending.get(count)?;
        let scale = descending[..count]
            .iter()
            .map(|value| value - threshold)
            .sum::<f64>()
            / count as f64;
        (scale.is_finite() && scale > 0.0).then_some(Self {
            threshold,
            scale,
            count,
        })
    }

    /// The chance that a further value of a sample of `sample` exceeds
    /// `level`, for a level at or past the threshold:
    /// `(count/sample)·e^{−(level − threshold)/scale}`.
    #[must_use]
    fn exceeds(&self, level: f64, sample: usize) -> f64 {
        self.count as f64 / sample as f64 * (-(level - self.threshold) / self.scale).exp()
    }

    /// What a further value is expected to exceed `level` by: its chance
    /// of exceeding it ([`Self::exceeds`]) times the scale, which it
    /// exceeds it by in the mean when it does.
    #[must_use]
    pub fn mean_excess(&self, level: f64, sample: usize) -> f64 {
        self.exceeds(level, sample) * self.scale
    }
}

/// What a search made: how many candidates, at what cost, and the `E` of
/// those it root-sieved.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Pool {
    /// The raw candidates made.
    pub raws: usize,
    /// The special primes past the band the search has taken, every block
    /// of them: where its next block begins.
    pub specials: usize,
    /// What making, optimising and root-sieving them cost, in seconds:
    /// of whatever clock the sieve it is priced against is projected on.
    pub seconds: f64,
    /// The `E` of every candidate root-sieved, descending.
    pub sieved: Vec<f64>,
}

impl Pool {
    /// The candidates a tail is read from among `raws`: `⌊√raws⌋`, at
    /// least one: more of them as `raws` grows and a smaller part of it,
    /// which the tail's limit asks, and one choice among those that do
    /// (see the module).
    #[must_use]
    pub fn tail_count(raws: usize) -> usize {
        raws.isqrt().max(1)
    }

    /// Several pools as one: their candidates and costs summed, their `E`
    /// merged, and the special primes the furthest of them reached.
    #[must_use]
    pub fn merged(pools: impl IntoIterator<Item = Self>) -> Self {
        let mut whole = Self::default();
        for pool in pools {
            whole.raws += pool.raws;
            whole.specials = whole.specials.max(pool.specials);
            whole.seconds += pool.seconds;
            whole.sieved.extend(pool.sieved);
        }
        whole.sieved.sort_by(|a, b| b.total_cmp(a));
        whole
    }

    /// The best `E`, if any candidate was root-sieved.
    #[must_use]
    fn best(&self) -> Option<f64> {
        self.sieved.first().copied()
    }

    /// The scale of the tail: the mean excess of the best
    /// [`Self::tail_count`] values over the next one, which is the
    /// maximum-likelihood scale of an exponential fitted to the values
    /// above it. `None` with fewer than two values, or where the excess is
    /// not a positive number.
    #[must_use]
    fn scale(&self) -> Option<f64> {
        self.read().map(|tail| tail.scale)
    }

    /// The pool's upper tail.
    fn read(&self) -> Option<Tail> {
        Tail::above(&self.sieved, self.tail()?)
    }

    /// The candidates the tail is read from: [`Self::tail_count`] of
    /// them, or all but the last of those root-sieved where they are
    /// fewer. `None` with fewer than two root-sieved.
    fn tail(&self) -> Option<usize> {
        let count = Self::tail_count(self.raws).min(self.sieved.len().checked_sub(1)?);
        (count > 0).then_some(count)
    }

    /// The least candidates a pool reads a tail from: the first count
    /// whose tail is two candidates, since one excess says nothing of how
    /// the excesses vary.
    #[must_use]
    pub fn least_with_a_tail() -> usize {
        (1..)
            .find(|&raws| Self::tail_count(raws) >= 2)
            .expect("the square root grows")
    }

    /// Whether the pool has a tail to read: two candidates or more above
    /// a threshold, their excesses not all nought.
    #[must_use]
    fn reads_a_tail(&self) -> bool {
        self.scale().is_some() && self.tail().is_some_and(|count| count >= 2)
    }

    /// What the pool says of going on, before a sieve that costs
    /// `sieve_seconds` under its best pair: the block of special primes
    /// that brings the search to its best length, at most as many as the
    /// pool has taken, or that it has had enough, at that length or with
    /// a best in hand too far above the tail to be worth exceeding (see
    /// the module). A pool with no tail to read
    /// (`reads_a_tail`) says nothing of its distribution, and is
    /// grown by as many special primes as it has taken, which are expected
    /// to make as many candidates again; `sieve_seconds` is not looked at.
    /// A pool that cost nothing is grown as far. One that has taken no
    /// special prime has nothing to grow.
    #[must_use]
    pub fn next(&self, sieve_seconds: f64) -> Next {
        if self.specials == 0 {
            return Next::Enough;
        }
        if !self.reads_a_tail() {
            return Next::Block(self.specials);
        }
        let (Some(scale), Some(best)) = (self.scale(), self.best()) else {
            return Next::Block(self.specials);
        };
        // The special primes at which one more saves what it costs, and
        // how many the search is short of them. A search that cost
        // nothing is short of them without end; one priced at nothing
        // for nothing is not short.
        let a_special = self.seconds / self.specials as f64;
        let saved = sieve_seconds * (scale / best);
        let short = saved / a_special - self.specials as f64;
        if short.is_nan() || short <= 0.0 {
            return Next::Enough;
        }
        // The most a special prime can be expected to save past the best
        // in hand: its candidates, each exceeding it with the chance the
        // fitted tail gives, which is too large.
        let candidates_a_special = self.raws as f64 / self.specials as f64;
        let most = self.read().map_or(f64::INFINITY, |tail| {
            saved * candidates_a_special * tail.exceeds(best, self.raws)
        });
        if most <= a_special {
            return Next::Enough;
        }
        // Float to integer saturates.
        Next::Block((short.ceil() as usize).clamp(1, self.specials))
    }

    /// The pool asked what to do next ([`Self::next`]), the sieve
    /// projected as it is needed. `kept` is the last projection of the
    /// sieve, with the best `E` the pool had when it was made, and
    /// `project` makes one for the best pair now, or cannot.
    ///
    /// A pool with no tail to read is grown without a projection.
    /// Otherwise the sieve is the kept one in inverse proportion to the
    /// best `E` since, a pair's yield being its `E`, or a first projection
    /// where none is kept. A sieve so carried can be off by some tens
    /// of per cent (see the module), and the one answer taken on it is
    /// the largest block, as many special primes as the pool has taken.
    /// A smaller block, or enough, is asked again on a projection made
    /// for the best the pool has now. Where no projection can be had the
    /// pool cannot be priced, and that is enough.
    #[must_use]
    pub fn priced(
        &self,
        kept: Option<(f64, f64)>,
        mut project: impl FnMut() -> Option<f64>,
    ) -> Priced {
        let Some(best) = self.best().filter(|_| self.reads_a_tail()) else {
            return Priced {
                next: self.next(0.0),
                sieve: None,
                kept,
            };
        };
        let unpriced = Priced {
            next: Next::Enough,
            sieve: None,
            kept,
        };
        let Some((made, at)) = kept.or_else(|| project().map(|sieve| (sieve, best))) else {
            return unpriced;
        };
        let sieve = made * at / best;
        let next = self.next(sieve);
        if next != Next::Block(self.specials) && at != best {
            let Some(fresh) = project() else {
                return unpriced;
            };
            return Priced {
                next: self.next(fresh),
                sieve: Some(fresh),
                kept: Some((fresh, best)),
            };
        }
        Priced {
            next,
            sieve: Some(sieve),
            kept: Some((made, at)),
        }
    }

    /// The pool as text: the candidates, the special primes and the
    /// seconds on a line, then an `E` a line.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut text = format!("{} {} {:e}\n", self.raws, self.specials, self.seconds);
        for value in &self.sieved {
            text.push_str(&format!("{value:e}\n"));
        }
        text
    }

    /// The pool [`Self::to_text`] wrote, or `None` where `text` is not
    /// one: a line that is not its numbers, a number that is not finite or
    /// is negative, or values that do not descend.
    #[must_use]
    pub fn from_text(text: &str) -> Option<Self> {
        let mut lines = text.lines();
        let mut first = lines.next()?.split(' ');
        let raws = first.next()?.parse().ok()?;
        let specials = first.next()?.parse().ok()?;
        let seconds: f64 = first.next()?.parse().ok()?;
        if first.next().is_some() || !seconds.is_finite() || seconds < 0.0 {
            return None;
        }
        let sieved = lines
            .map(|line| {
                line.parse::<f64>()
                    .ok()
                    .filter(|e| e.is_finite() && *e >= 0.0)
            })
            .collect::<Option<Vec<f64>>>()?;
        sieved
            .windows(2)
            .all(|pair| pair[0] >= pair[1])
            .then_some(Self {
                raws,
                specials,
                seconds,
                sieved,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::{Next, Pool};

    /// `count` draws from an exponential of scale `scale`, descending, by
    /// a fixed generator.
    fn exponential(count: usize, scale: f64, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let mut values: Vec<f64> = (0..count)
            .map(|_| {
                // SplitMix64.
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                let uniform = ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64;
                -scale * (1.0 - uniform).ln()
            })
            .collect();
        values.sort_by(|a, b| b.total_cmp(a));
        values
    }

    /// The scale read from the best `√n` of an exponential sample is the
    /// sample's, within what a hundred values allow, wherever the values
    /// sit.
    #[test]
    fn the_scale_of_an_exponential_tail_is_read_from_its_best() {
        for seed in 0..8 {
            let mut pool = Pool {
                raws: 10_000,
                specials: 0,
                seconds: 100.0,
                sieved: exponential(10_000, 0.35, seed)
                    .into_iter()
                    .map(|value| 4.0 + value)
                    .collect(),
            };
            let scale = pool.scale().expect("a tail");
            assert!((scale - 0.35).abs() < 0.35 * 0.3, "seed {seed}: {scale}");
            // Only the candidates root-sieved are known: the best fifth
            // of them gives the same reading.
            pool.sieved.truncate(2_000);
            assert_eq!(pool.scale(), Some(scale));
        }
    }

    /// A pool with no candidate, or one, has no tail; two have the excess
    /// of the first over the second.
    #[test]
    fn a_pool_too_small_has_no_tail() {
        let pool = |sieved: &[f64]| Pool {
            raws: 100,
            specials: 0,
            seconds: 1.0,
            sieved: sieved.to_vec(),
        };
        assert_eq!(pool(&[]).scale(), None);
        assert_eq!(pool(&[]).best(), None);
        assert_eq!(pool(&[2.0]).scale(), None);
        assert_eq!(pool(&[2.0, 1.5]).scale(), Some(0.5));
        assert_eq!(pool(&[2.0, 2.0]).scale(), None, "no excess");
        // A tail of one candidate says nothing of how the excesses vary:
        // the pool is not read, and is grown by as much as it holds
        // whatever the run; with no special prime taken there is nothing
        // to grow.
        let one = Pool {
            specials: 7,
            ..pool(&[2.0, 1.5])
        };
        assert!(!one.reads_a_tail());
        assert_eq!(one.next(0.0), Next::Block(7));
        assert_eq!(pool(&[2.0, 1.5]).next(8.0), Next::Enough);
        assert_eq!(Pool::least_with_a_tail(), 4);
    }

    /// A pool of 512 candidates over 256 special primes, its tail the 22
    /// best over the 23rd: every one of them 2 over a threshold of 1.625,
    /// so the scale is 3/8, the best is 2, and a candidate exceeds it
    /// with the fitted chance `(22/512)·e^{−1}`, eight times the one in
    /// 513 of a best not looked at. The best is not a lucky one.
    fn eight(seconds: f64) -> Pool {
        let mut sieved = vec![2.0; 22];
        sieved.push(1.625);
        Pool {
            raws: 512,
            specials: 256,
            seconds,
            sieved,
        }
    }

    /// The search goes on while a further special prime is expected to
    /// save more of the sieve than it costs, and the block it takes brings
    /// it to the length at which one saves what it costs: the sieve times
    /// the scale over the best, over the cost of a special prime.
    #[test]
    fn a_pool_goes_on_while_a_special_prime_saves_more_than_it_costs() {
        let pool = eight(256.0);
        assert_eq!(pool.scale(), Some(0.375));
        // A special prime costs a second, so the best length before a
        // sieve of S is S·(3/8)/2 special primes, and 256 are the best
        // before a sieve of `even`.
        let even = 256.0 / (0.375 / 2.0);
        assert_eq!(pool.next(0.99 * even), Next::Enough);
        assert_eq!(pool.next(1.01 * even), Next::Block(3));
        assert_eq!(pool.next(1.25 * even), Next::Block(64));
        assert_eq!(pool.next(1.5 * even), Next::Block(128));
        // No block is larger than the pool.
        assert_eq!(pool.next(1.0e9 * even), Next::Block(256));
        // A search that cost nothing is grown by as much as it holds, and
        // one that cost twice as much has had enough before a sieve twice
        // as long.
        assert_eq!(eight(0.0).next(1.0), Next::Block(256));
        assert_eq!(eight(512.0).next(2.0 * even), Next::Enough);
        assert_eq!(eight(512.0).next(2.5 * even), Next::Block(64));
    }

    /// The best in hand counts where it is a lucky one. A pool short of
    /// its length takes a block; the same pool with its best three scales
    /// higher has had enough, since by the fitted tail, which is too
    /// generous, a special prime's candidates save less past that best
    /// than the special prime costs; and before a sieve long enough it
    /// goes on all the same.
    #[test]
    fn a_best_far_above_the_tail_ends_the_search() {
        let pool = eight(256.0);
        let even = 256.0 / (0.375 / 2.0);
        assert_eq!(pool.next(1.5 * even), Next::Block(128));
        // The best at 3.125: the scale is 0.375 + 1.125/22 and the fitted
        // chance `(22/512)·e^{−1.5/scale}`.
        let mut lucky = pool.clone();
        lucky.sieved[0] = 2.0 + 3.0 * 0.375;
        let scale = 0.375 + 1.125 / 22.0;
        assert!((lucky.scale().expect("a tail") - scale).abs() < 1e-12);
        let chance = 22.0 / 512.0 * (-1.5f64 / scale).exp();
        // What a special prime saves at the most of a sieve of S, in
        // seconds, against the second it costs.
        let most = |sieve: f64| sieve * (scale / 3.125) * 2.0 * chance;
        let length = |sieve: f64| sieve * (scale / 3.125);
        let sieve = 1.5 * even;
        assert!(length(sieve) > 256.0 && most(sieve) < 1.0);
        assert_eq!(lucky.next(sieve), Next::Enough);
        let long = 1.01 / (most(1.0));
        assert!(matches!(lucky.next(long), Next::Block(_)));
        assert_eq!(lucky.next(0.99 / most(1.0)), Next::Enough);
    }

    /// A pricing projects the sieve only where its answer turns on one:
    /// the largest block is taken on a projection carried, and a smaller
    /// one, or the search's end, only on a projection made for the best
    /// it has.
    #[test]
    fn a_pricing_projects_the_run_as_it_is_needed() {
        use std::cell::Cell;
        let asked = Cell::new(0usize);
        let project = |run: Option<f64>| {
            let asked = &asked;
            move || {
                asked.set(asked.get() + 1);
                run
            }
        };
        let pool = eight(256.0);
        let even = 256.0 / (0.375 / 2.0);
        // No tail: grown without a run, and nothing projected.
        let unread = Pool {
            sieved: vec![2.0, 1.5],
            ..eight(256.0)
        };
        let priced = unread.priced(None, project(Some(1.0)));
        assert_eq!(
            (priced.next, priced.sieve, asked.get()),
            (Next::Block(256), None, 0)
        );
        // A tail and nothing kept: projected once, and kept at the best.
        let priced = pool.priced(None, project(Some(2.0 * even)));
        assert!(matches!(priced.next, Next::Block(_)));
        assert_eq!((priced.kept, asked.get()), (Some((2.0 * even, 2.0)), 1));
        // A projection kept from a best of half: the run is half of it,
        // and where that still repays a block nothing is projected.
        let priced = pool.priced(Some((4.0 * even, 1.0)), project(None));
        assert_eq!(priced.sieve, Some(2.0 * even));
        assert!(matches!(priced.next, Next::Block(_)));
        assert_eq!((priced.kept, asked.get()), (Some((4.0 * even, 1.0)), 1));
        // A kept projection that says enough is not believed until the
        // sieve is projected for the best in hand, which here repays more.
        let priced = pool.priced(Some((1.0 * even, 1.0)), project(Some(2.0 * even)));
        assert!(matches!(priced.next, Next::Block(_)));
        assert_eq!((priced.kept, asked.get()), (Some((2.0 * even, 2.0)), 2));
        // Nor is one that gives a block smaller than the pool.
        let small = pool.next(1.2 * even);
        assert!(matches!(small, Next::Block(block) if block < 256));
        let priced = pool.priced(Some((2.4 * even, 1.0)), project(Some(1.2 * even)));
        assert_eq!(priced.next, small);
        assert_eq!((priced.kept, asked.get()), (Some((1.2 * even, 2.0)), 3));
        // Made for this best, it is believed without asking.
        let priced = pool.priced(Some((0.5 * even, 2.0)), project(Some(2.0 * even)));
        assert_eq!((priced.next, asked.get()), (Next::Enough, 3));
        // No projection to be had: enough.
        let priced = pool.priced(None, project(None));
        assert_eq!(
            (priced.next, priced.kept, asked.get()),
            (Next::Enough, None, 4)
        );
    }

    /// A block is cut to the special primes the search has room for,
    /// and a search with no room has had enough.
    #[test]
    fn a_block_is_within_the_searchs_room() {
        assert_eq!(Next::Block(256).within(1_000), Next::Block(256));
        assert_eq!(Next::Block(256).within(100), Next::Block(100));
        assert_eq!(Next::Block(256).within(0), Next::Enough);
        assert_eq!(Next::Enough.within(1_000), Next::Enough);
    }

    /// Pools merge into the pool of all their candidates, and a pool reads
    /// back from its text; text that is not a pool is refused.
    #[test]
    fn pools_merge_and_read_back() {
        let a = Pool {
            raws: 3,
            specials: 40,
            seconds: 1.5,
            sieved: vec![3.0e-7, 1.0e-7],
        };
        let b = Pool {
            raws: 5,
            specials: 256,
            seconds: 2.25,
            sieved: vec![2.0e-7],
        };
        let whole = Pool::merged([a.clone(), b]);
        assert_eq!(
            whole,
            Pool {
                raws: 8,
                specials: 256,
                seconds: 3.75,
                sieved: vec![3.0e-7, 2.0e-7, 1.0e-7],
            }
        );
        assert_eq!(Pool::from_text(&whole.to_text()), Some(whole));
        assert_eq!(Pool::from_text(&a.to_text()), Some(a));
        assert_eq!(
            Pool::from_text(&Pool::default().to_text()),
            Some(Pool::default())
        );
        for text in [
            "",
            "3\n",
            "3 40\n",
            "three 40 1.5\n",
            "3 forty 1.5\n",
            "3 40 1.5 7\n",
            "3 40 -1\n",
            "3 40 inf\n",
            "3 40 1.5\nx\n",
            "3 40 1.5\n1e-7\n3e-7\n",
            "3 40 1.5\n-1e-7\n",
        ] {
            assert_eq!(Pool::from_text(text), None, "{text:?}");
        }
    }
}
