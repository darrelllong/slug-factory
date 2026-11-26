//! Pollard's rho, with Brent's cycle detection.
//!
//! Pollard (*A Monte Carlo method for factorization*, BIT 15 (1975) 331–334):
//! iterate `f(x) = x² + c (mod n)` from a random start. Modulo an unknown
//! prime `p | n`, modelling the trajectory as a uniformly chosen map on `p`
//! points predicts a repeat after about `√p` steps. This is a heuristic
//! for the quadratic maps drawn here, not a proved distribution for them.
//! When two terms collide mod `p` but not mod `n`, `gcd(xᵢ − xⱼ, n)` is a
//! proper divisor. The heuristic expected map-evaluation count is `O(√p)`
//! for the least prime factor `p`. Modular arithmetic costs also depend on `n`,
//! and simultaneous collisions can require replay or another polynomial.
//!
//! Two refinements from Brent (*An improved Monte Carlo factorization
//! algorithm*, BIT 20 (1980) 176–184):
//!
//! 1. **Cycle detection by powers of two.** Floyd's method costs three map
//!    evaluations per step; Brent keeps `x` fixed while `y` runs a stretch of
//!    `r` steps, then doubles `r`, for one evaluation per step.
//!
//!    Each epoch sets `x = y`, advances `y` by `r` steps *without* comparing,
//!    then accumulates over the next `r`. The compared trajectory indices
//!    have gaps `{2}`, `{3, 4}`, `{5..8}`, …, covering every gap from two. A
//!    sequence modulo `p` with tail `μ` and cycle `λ` is caught in the first
//!    epoch that starts past the tail with `r ≥ λ`. The random-map model
//!    predicts order `√p` map evaluations, the transient included.
//! 2. **Batched gcd.** The product `∏(x − y) (mod n)` over a batch shares a
//!    factor with `n` exactly when some term does, so one gcd serves the
//!    batch. A batch whose gcd is `n` is replayed one step at a time to
//!    separate the factors.
//!
//! The walk is written once, [`walk`], over a [`Ring`]: rump's general
//! Montgomery domain for any modulus, and its one- and two-word domains
//! ([`word`]) for a modulus they hold. The iteration stays in the domain,
//! gcds included: `R` is a unit modulo the odd `n`, so
//! `gcd(R·d mod n, n) = gcd(d, n)`.

use rump::BigUint;

use rump::modular::{MontgomeryContext, MontgomeryResidue, MontgomeryScratch};

use rump::modular::{Montgomery128, Montgomery64};
use rump::random::{random_below, random_nonzero_below, RandomSource};

pub(crate) mod word;
/// Differences accumulated into one product before spending a gcd.
///
/// Brent's `m`. Larger batches amortize the gcd further but lengthen the
/// replay after a `gcd = n` collision.
pub(crate) const GCD_BATCH: usize = 128;

/// Finds one non-trivial divisor of `n`, or `None`.
///
/// The divisor is proper but *not necessarily prime*. Callers that want
/// primes recurse, as [`fn@crate::factor`] does. Even `n > 2` returns 2.
///
/// Returns `None` for `n < 4`, for a Baillie–PSW probable prime, or when
/// the shared evaluation allowance cannot reach another gcd. The
/// probable-prime check is the same one the complete factorization driver
/// uses; returning `None` does not prove primality.
///
/// # Termination
///
/// Each polynomial is walked until a divisor, a failed replay, or the
/// shared evaluation budget. Every failed polynomial spends evaluations
/// from that budget, so no separate restart limit is needed. Under the
/// random-map heuristic the expected evaluation count is `O(√p)` for a
/// composite's least prime factor `p`; this is not a worst-case work bound.
/// This entry uses `pollard_rho_bounded` with budget `u64::MAX`, the
/// counter's representable limit, after the probable-prime check.
///
/// ```
/// use factoring::{pollard_rho, rng};
/// use rump::BigUint;
///
/// let n = BigUint::from_u64(1_234_567_891_011);
/// let mut rng = rng::seeded_rng(0xfac7);
/// let d = pollard_rho(&n, &mut rng).expect("n is composite");
/// assert!(d > BigUint::one() && d < n);
/// assert!(n.rem(&d).is_zero());
/// ```
#[must_use]
pub fn pollard_rho(n: &BigUint, rng: &mut impl RandomSource) -> Option<BigUint> {
    if rump::number_theory::is_probable_prime_bpsw(n) {
        return None;
    }
    pollard_rho_bounded(n, rng, u64::MAX)
}

/// [`pollard_rho`], using at most `budget` evaluations of the map.
///
/// The random-map heuristic predicts order `√p` evaluations for the least
/// prime factor `p`. Thus `budget²` is a heuristic scale, not a largest
/// reachable factor or a success guarantee below that size.
/// [`fn@crate::factor`] uses it as a cheap first stage before a sieve.
///
/// The budget bounds the whole call, across every polynomial and the
/// `gcd = n` replay, each evaluation of the map charged once.
/// A failed polynomial restarts within this same budget. This finite-budget
/// entry does not run a probable-prime check; callers may have done it already.
/// Gcds are taken at the walk's usual batch boundaries: a budget that
/// ends inside a batch does not insert an extra gcd. Arithmetic that cannot
/// reach the next gcd is skipped, and its unused allowance does not start
/// another polynomial. With the same initial
/// random-source state, increasing the budget preserves a divisor already
/// found, including the evaluations spent to find it.
#[must_use]
pub(crate) fn pollard_rho_bounded(
    n: &BigUint,
    rng: &mut impl RandomSource,
    budget: u64,
) -> Option<BigUint> {
    let mut remaining = budget;
    bounded(n, rng, &mut remaining)
}

#[cfg(test)]
thread_local! {
    /// Map evaluations performed, counted independently of the budget.
    ///
    /// `spent ≤ budget` holds by construction, so the tests compare the
    /// budget's accounting against this count instead. Thread-local because
    /// tests run concurrently in one process.
    static EVALUATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };

    /// How many times [`walk`]'s `gcd = n` recovery has run.
    ///
    /// No fixed input reliably reaches the recovery, so the budget test
    /// searches for one and uses this to show it did.
    pub(crate) static REPLAYS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// [`pollard_rho_bounded`], also reporting how much of the budget was spent.
///
/// The count lets the tests check the budget's accounting.
#[cfg(test)]
fn search(n: &BigUint, rng: &mut impl RandomSource, budget: u64) -> (Option<BigUint>, u64) {
    let mut remaining = budget;
    let found = bounded(n, rng, &mut remaining);
    (found, budget - remaining)
}

/// The domain a modulus walks in: the fixed width that holds it, else the
/// general one.
enum Width {
    One(Montgomery64),
    Two(Montgomery128),
    Any(MontgomeryContext),
}

impl Width {
    /// The width of the odd `n`.
    fn of(n: &BigUint) -> Self {
        if let Some(domain) = n.to_u64().and_then(Montgomery64::new) {
            return Self::One(domain);
        }
        if let Some(domain) = (n.bits() <= 128)
            .then(|| n.low_u128())
            .and_then(Montgomery128::new)
        {
            return Self::Two(domain);
        }
        Self::Any(MontgomeryContext::new(n).expect("n is odd and non-zero"))
    }
}

fn bounded(n: &BigUint, rng: &mut impl RandomSource, remaining: &mut u64) -> Option<BigUint> {
    // 0 and 1 have no proper divisors, and 2 and 3 are prime.
    if *n < BigUint::from_u64(4) {
        return None;
    }
    if !n.is_odd() {
        // Two divides every even n > 2; Montgomery form needs an odd modulus.
        return Some(BigUint::from_u64(2));
    }
    // n is odd and at least 5; below 9 there is no odd composite.
    if *n < BigUint::from_u64(9) {
        return None;
    }

    // Exclude c = 0 and -2: squaring, and the map that sends z + 1/z
    // to z² + 1/z². Their special structure does not prove random-map
    // behavior for the remaining c (Brent 1980, sections 5–6).
    // The n−2 indices name those residues bijectively: zero stands for
    // n−1, and each other index stands for itself.
    let c_bound = n.sub(&BigUint::from_u64(2));
    // Every width draws the same c and start and takes the same steps.
    let width = Width::of(n);

    // A failed walk has performed an advance, a comparison and a replay,
    // all charged to remaining. Restarts cannot escape the shared budget.
    while *remaining != 0 {
        let c = random_below(rng, &c_bound)?;
        let c = if c.is_zero() {
            n.sub(&BigUint::one())
        } else {
            c
        };
        let start = random_nonzero_below(rng, n)?;
        let found = match &width {
            Width::One(domain) => word::attempt(domain, c.to_u64()?, start.to_u64()?, remaining)
                .map(BigUint::from_u64),
            Width::Two(domain) => word::attempt(domain, c.low_u128(), start.low_u128(), remaining)
                .map(BigUint::from_u128),
            Width::Any(ctx) => walk(
                &mut General::new(ctx),
                ctx.to_residue(&c),
                ctx.to_residue(&start),
                remaining,
            ),
        };
        match found {
            WalkOutcome::Factor(divisor) => return Some(divisor),
            WalkOutcome::Failed => {}
            WalkOutcome::Stopped => return None,
        }
    }

    None
}

/// What the walk asks of a Montgomery domain: the map and the batch product
/// on its residues, and the gcd of a residue's value with the modulus, the
/// walk's answer, in the modulus's own integers.
pub(crate) trait Ring {
    /// An encoded residue.
    type Residue: Clone;
    /// The modulus's integers.
    type Integer: PartialEq;

    /// One, encoded.
    fn one(&self) -> Self::Residue;
    /// `y² + c`.
    fn next(&mut self, y: &Self::Residue, c: &Self::Residue) -> Self::Residue;
    /// `product · (x − y)`.
    fn times_difference(
        &mut self,
        product: &Self::Residue,
        x: &Self::Residue,
        y: &Self::Residue,
    ) -> Self::Residue;
    /// `gcd(v, n)` for the value `v` a residue encodes.
    fn gcd_with_modulus(&self, a: &Self::Residue) -> Self::Integer;
    /// `n`.
    fn modulus(&self) -> Self::Integer;
    /// The integer one.
    fn unit(&self) -> Self::Integer;
}

/// The general domain with the scratch its squaring and multiplication
/// reuse, which would otherwise allocate at every evaluation.
struct General<'a> {
    ctx: &'a MontgomeryContext,
    scratch: MontgomeryScratch,
}

impl<'a> General<'a> {
    fn new(ctx: &'a MontgomeryContext) -> Self {
        Self {
            ctx,
            scratch: MontgomeryScratch::new(),
        }
    }
}

impl Ring for General<'_> {
    type Residue = MontgomeryResidue;
    type Integer = BigUint;

    fn one(&self) -> MontgomeryResidue {
        self.ctx.one()
    }
    fn next(&mut self, y: &MontgomeryResidue, c: &MontgomeryResidue) -> MontgomeryResidue {
        // The encoding is linear, so encoded residues add as plain ones.
        let squared = self
            .ctx
            .square_residue_with(y, &mut self.scratch)
            .expect("every residue here comes from `ctx`");
        self.ctx
            .add_residue(&squared, c)
            .expect("every residue here comes from `ctx`")
    }
    fn times_difference(
        &mut self,
        product: &MontgomeryResidue,
        x: &MontgomeryResidue,
        y: &MontgomeryResidue,
    ) -> MontgomeryResidue {
        let difference = self
            .ctx
            .sub_residue(x, y)
            .expect("every residue here comes from `ctx`");
        self.ctx
            .mul_residue_with(product, &difference, &mut self.scratch)
            .expect("every residue here comes from `ctx`")
    }
    fn gcd_with_modulus(&self, a: &MontgomeryResidue) -> BigUint {
        self.ctx
            .gcd_with_modulus(a)
            .expect("every residue here comes from `ctx`")
    }
    fn modulus(&self) -> BigUint {
        self.ctx.modulus().clone()
    }
    fn unit(&self) -> BigUint {
        BigUint::one()
    }
}

/// One evaluation of the map, counted for the tests.
fn step<R: Ring>(ring: &mut R, y: &R::Residue, c: &R::Residue) -> R::Residue {
    #[cfg(test)]
    EVALUATIONS.with(|count| count.set(count.get() + 1));
    ring.next(y, c)
}

/// Why a walk ended. Only a failed polynomial permits another attempt;
/// a budget stop ends the search even when some allowance was not spent.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum WalkOutcome<T> {
    Factor(T),
    Failed,
    Stopped,
}

impl<T> WalkOutcome<T> {
    fn map<U>(self, f: impl FnOnce(T) -> U) -> WalkOutcome<U> {
        match self {
            Self::Factor(divisor) => WalkOutcome::Factor(f(divisor)),
            Self::Failed => WalkOutcome::Failed,
            Self::Stopped => WalkOutcome::Stopped,
        }
    }
}

/// Brent's walk for `x² + c` from `start`, both encoded.
/// `remaining` pays one evaluation per map. Stop before an advance or
/// comparison batch that cannot reach its next natural gcd: that suffix
/// would be discarded without observing it. Replay still observes every
/// step. A failed polynomial and a budget stop are distinct so unused
/// allowance cannot start another polynomial after a stop.
pub(crate) fn walk<R: Ring>(
    ring: &mut R,
    c: R::Residue,
    start: R::Residue,
    remaining: &mut u64,
) -> WalkOutcome<R::Integer> {
    let (n, unit) = (ring.modulus(), ring.unit());
    let mut y = start;
    // The stretch anchor: held fixed while y runs r steps ahead of it.
    let mut x = y.clone();
    // The start of the batch accumulating, kept so that a gcd = n collision
    // can be replayed step by step.
    let mut batch_start = y.clone();
    let mut product = ring.one();
    let mut divisor = ring.unit();
    let mut stretch = 1usize;
    // The length of the batch `batch_start` opens; shorter than `GCD_BATCH`
    // at the end of a stretch. An unaffordable batch is not started.
    let mut batch_length = 0usize;

    while divisor == unit {
        if *remaining == 0 {
            return WalkOutcome::Stopped;
        }
        x = y.clone();

        // The next observation needs the advance and its first batch.
        // Subtract only after comparing, so their sum need not fit u64.
        let advance = stretch as u64;
        let first_batch = GCD_BATCH.min(stretch) as u64;
        if *remaining < advance || *remaining - advance < first_batch {
            return WalkOutcome::Stopped;
        }
        for _ in 0..stretch {
            y = step(ring, &y, &c);
        }
        *remaining -= advance;

        let mut done = 0usize;
        while done < stretch && divisor == unit {
            if *remaining == 0 {
                return WalkOutcome::Stopped;
            }
            batch_start = y.clone();
            batch_length = GCD_BATCH.min(stretch - done);
            if *remaining < batch_length as u64 {
                return WalkOutcome::Stopped;
            }
            for _ in 0..batch_length {
                y = step(ring, &y, &c);
                product = ring.times_difference(&product, &x, &y);
            }
            *remaining -= batch_length as u64;
            // Only natural batch boundaries observe a product. An extra
            // gcd could find a factor a longer batch combines into n.
            divisor = ring.gcd_with_modulus(&product);
            done += batch_length;
        }

        stretch = stretch.saturating_mul(2);
    }

    if divisor != n {
        return WalkOutcome::Factor(divisor);
    }

    // The batch product picked up every prime factor, so its gcd is n.
    // Replay the batch one difference at a time; the first step with a gcd
    // above one may isolate a factor. Replay evaluations are charged to the
    // budget like any others.
    #[cfg(test)]
    REPLAYS.with(|count| count.set(count.get() + 1));
    let (mut y, one) = (batch_start, ring.one());
    for _ in 0..batch_length {
        if *remaining == 0 {
            return WalkOutcome::Stopped;
        }
        *remaining -= 1;
        y = step(ring, &y, &c);
        let difference = ring.times_difference(&one, &x, &y);
        let divisor = ring.gcd_with_modulus(&difference);
        if divisor == unit {
            continue;
        }
        // gcd = n: this replay did not isolate a proper factor. Abandon this
        // walk and let the caller restart within the remaining allowance;
        // later comparisons of this polynomial could still expose a factor.
        return if divisor != n {
            WalkOutcome::Factor(divisor)
        } else {
            WalkOutcome::Failed
        };
    }

    WalkOutcome::Failed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng;

    /// Each accepted index names one of all residues except zero and -2.
    /// In particular, index zero names -1 rather than requesting a new draw.
    /// Two evaluations reach the first gcd but cannot restart a failed walk.
    #[test]
    fn polynomial_draws_include_minus_one_without_an_extra_rejection() {
        struct Draws(std::array::IntoIter<u8, 2>);
        impl RandomSource for Draws {
            fn fill_bytes(&mut self, dest: &mut [u8]) {
                assert_eq!(dest.len(), 1, "the modulus fits in one byte");
                dest[0] = self.0.next().expect("one index and one start suffice");
            }
        }
        for n in [9u64, 15, 21, 97, 255] {
            for c in (1..n).filter(|&c| c != n - 2) {
                for start in [1, 2, n - 1] {
                    let index = if c == n - 1 { 0 } else { c };
                    let mut draws = Draws([index as u8, start as u8].into_iter());
                    let y = (start * start + c) % n;
                    let y = (y * y + c) % n;
                    let divisor = rump::number_theory::gcd_u64(start.abs_diff(y), n);
                    let expected = (divisor > 1 && divisor < n).then(|| BigUint::from_u64(divisor));
                    let (found, spent) = search(&BigUint::from_u64(n), &mut draws, 2);
                    assert_eq!(found, expected, "n={n}, c={c}, start={start}");
                    assert_eq!(spent, 2);
                    assert_eq!(draws.0.len(), 0);
                }
            }
        }
    }

    /// Twenty-five fixed-point walks each cost three evaluations. The next
    /// polynomial separates 15 at its seventh evaluation: a restart count
    /// must not discard the caller's remaining allowance.
    #[test]
    fn failed_polynomials_spend_the_shared_budget_without_a_restart_cap() {
        struct Draws(std::vec::IntoIter<u8>);
        impl RandomSource for Draws {
            fn fill_bytes(&mut self, dest: &mut [u8]) {
                assert_eq!(dest.len(), 1, "the modulus fits in one byte");
                dest[0] = self.0.next().expect("only the supplied walks are drawn");
            }
        }
        for failures in [0, 24, 25, 40] {
            for last in [0, 6, 7] {
                // For n=15, c=9 makes start=3 a fixed point. c=4,
                // start=1 is the seven-evaluation split checked below.
                let mut draws = Draws(
                    (0..failures)
                        .flat_map(|_| [9, 3])
                        .chain([4, 1])
                        .collect::<Vec<_>>()
                        .into_iter(),
                );
                let budget = 3 * failures + last;
                let before = EVALUATIONS.with(std::cell::Cell::get);
                let (found, spent) = search(&BigUint::from_u64(15), &mut draws, budget);
                assert_eq!(found, (last == 7).then(|| BigUint::from_u64(3)));
                assert_eq!(spent, budget);
                assert_eq!(EVALUATIONS.with(std::cell::Cell::get) - before, budget);
                assert_eq!(draws.0.len(), if last == 0 { 2 } else { 0 });
            }
        }
    }

    /// A budget cannot insert an extra gcd in the middle of a batch.
    /// For this walk a gcd at budget 5 would find 3, while budget 6
    /// combines both primes and cannot afford the replay until 7.
    #[test]
    fn hard_budgets_do_not_insert_extra_gcd_boundaries() {
        let n = BigUint::from_u64(15);
        let general = MontgomeryContext::new(&n).expect("odd modulus");
        let word = Montgomery64::new(15).expect("odd modulus");
        let wide = Montgomery128::new(15).expect("odd modulus");
        for (budget, expected, left) in [(5, None, 3), (6, None, 0), (7, Some(3), 0)] {
            let (mut a, mut b, mut c) = (budget, budget, budget);
            let got = walk(
                &mut General::new(&general),
                general.to_residue(&BigUint::from_u64(4)),
                general.to_residue(&BigUint::one()),
                &mut a,
            );
            assert_eq!(
                got,
                expected
                    .map(BigUint::from_u64)
                    .map_or(WalkOutcome::Stopped, WalkOutcome::Factor)
            );
            assert_eq!(
                word::attempt(&word, 4, 1, &mut b),
                expected.map_or(WalkOutcome::Stopped, WalkOutcome::Factor)
            );
            assert_eq!(
                word::attempt(&wide, 4, 1, &mut c),
                expected
                    .map(u128::from)
                    .map_or(WalkOutcome::Stopped, WalkOutcome::Factor)
            );
            assert_eq!((a, b, c), (left, left, left));
        }
    }

    /// A no-hit walk stops at its last observation rather than executing
    /// an advance or partial comparison batch whose state will be discarded.
    #[test]
    fn a_terminal_suffix_performs_no_unobserved_arithmetic() {
        #[derive(Default)]
        struct NoHit {
            maps: u64,
            last_gcd: std::cell::Cell<u64>,
        }
        impl Ring for NoHit {
            type Residue = ();
            type Integer = u64;
            fn one(&self) {}
            fn next(&mut self, _: &(), _: &()) {
                self.maps += 1;
            }
            fn times_difference(&mut self, _: &(), _: &(), _: &()) {}
            fn gcd_with_modulus(&self, _: &()) -> u64 {
                self.last_gcd.set(self.maps);
                1
            }
            fn modulus(&self) -> u64 {
                91
            }
            fn unit(&self) -> u64 {
                1
            }
        }
        for budget in (0..=1_024).chain([1_500_000]) {
            let mut ring = NoHit::default();
            let mut remaining = budget;
            assert_eq!(
                walk(&mut ring, (), (), &mut remaining),
                WalkOutcome::Stopped
            );
            assert_eq!(ring.maps, ring.last_gcd.get(), "budget={budget}");
            assert_eq!(ring.maps, budget - remaining);
        }
    }

    /// A stopped polynomial does not spend its unused allowance on new
    /// draws. A single evaluation cannot reach even the first gcd.
    #[test]
    fn unused_allowance_after_a_stop_does_not_draw_another_polynomial() {
        for n in (9..128u64).step_by(2) {
            let n = BigUint::from_u64(n);
            for seed in 0..4 {
                let (mut actual, mut expected) = (rng::seeded_rng(seed), rng::seeded_rng(seed));
                let _ = random_below(&mut expected, &n.sub(&BigUint::from_u64(2)));
                let _ = random_nonzero_below(&mut expected, &n);
                assert_eq!(search(&n, &mut actual, 1), (None, 0));
                let (mut actual_bytes, mut expected_bytes) = ([0u8; 32], [0u8; 32]);
                actual.fill_bytes(&mut actual_bytes);
                expected.fill_bytes(&mut expected_bytes);
                assert_eq!(actual_bytes, expected_bytes);
            }
        }
    }

    /// The whole driver, including failed walks and fresh draws, is a
    /// prefix of the same search at every budget. A found answer and its
    /// cost survive every larger budget. Primes and repeated factors are
    /// included among the odd inputs.
    #[test]
    fn a_larger_budget_preserves_an_answer_and_its_cost() {
        for n in (9..128u64).step_by(2) {
            let n = BigUint::from_u64(n);
            for seed in 0..8 {
                let mut first = None;
                for budget in 0..=64 {
                    let result = search(&n, &mut rng::seeded_rng(seed), budget);
                    if let Some(ref expected) = first {
                        assert_eq!(&result, expected, "n={n}, seed={seed}, budget={budget}");
                    } else if result.0.is_some() {
                        first = Some(result);
                    }
                }
            }
        }
    }

    /// The walk over the fixed-width rings and over the general one takes
    /// the same steps: from the same `c` and start it returns the same
    /// divisor and spends the same budget, for one- and two-word moduli,
    /// composites and primes, so the three rings agree on the arithmetic. The
    /// largest budget, 2²¹ steps, is past `√p ≤ 2¹⁶` for the smallest prime
    /// `p` of every composite here, so most attempts split; primes can
    /// spend it only through the last affordable observation. The other
    /// two cut attempts short.
    #[test]
    fn the_word_walks_match_the_general_walk() {
        // The first two primes past 2³² and the first past 2⁶⁰. Every
        // product below is of the primes it names.
        const PAST_2_32: u128 = 4_294_967_311;
        const NEXT_PAST_2_32: u128 = 4_294_967_357;
        const PAST_2_60: u128 = 1_152_921_504_606_847_009;
        let moduli: [u128; 9] = [
            // Two primes near 10⁶: a one-word semiprime.
            1_000_003 * 1_000_033,
            // The millionth prime and the next.
            15_485_863 * 15_485_867,
            // Two primes near √(2⁶³), whose product just fits 63 bits.
            3_037_000_453 * 3_037_000_493,
            // The two largest primes below 2³², whose product sets bit 63:
            // the word walk at the top of its range.
            4_294_967_291 * 4_294_967_279,
            // A one-word prime, the Mersenne prime 2⁶¹ − 1.
            (1 << 61) - 1,
            // The first two primes past 2³²: a two-word semiprime.
            PAST_2_32 * NEXT_PAST_2_32,
            // Unbalanced, a 61-bit prime times a 33-bit one.
            PAST_2_60 * PAST_2_32,
            // 3(2⁸⁹ − 1) + 2 = 5 · 71 · 22851911 · 37867873 · 6044621059: a
            // two-word composite with a small factor.
            ((1u128 << 89) - 1) * 3 + 2,
            // A two-word prime, the Mersenne prime 2¹²⁷ − 1.
            (1 << 127) - 1,
        ];
        let mut rng = rng::seeded_rng(0x3a1c);
        let mut compared = 0;
        for &n in &moduli {
            let big = BigUint::from_u128(n);
            let ctx = MontgomeryContext::new(&big).expect("odd modulus");
            let c_bound = big.sub(&BigUint::from_u64(2));
            for budget in [1 << 21, 3_000, 200] {
                for _ in 0..4 {
                    let c = random_nonzero_below(&mut rng, &c_bound).expect("a c");
                    let start = random_nonzero_below(&mut rng, &big).expect("a start");
                    let (mut general_left, mut word_left) = (budget, budget);
                    let general = walk(
                        &mut General::new(&ctx),
                        ctx.to_residue(&c),
                        ctx.to_residue(&start),
                        &mut general_left,
                    );
                    let fixed = if let Ok(n64) = u64::try_from(n) {
                        let domain = Montgomery64::new(n64).expect("odd");
                        word::attempt(
                            &domain,
                            c.to_u64().unwrap(),
                            start.to_u64().unwrap(),
                            &mut word_left,
                        )
                        .map(BigUint::from_u64)
                    } else {
                        let domain = Montgomery128::new(n).expect("odd");
                        word::attempt(&domain, c.low_u128(), start.low_u128(), &mut word_left)
                            .map(BigUint::from_u128)
                    };
                    assert_eq!(fixed, general, "n = {n}, c = {c}, start = {start}");
                    assert_eq!(word_left, general_left, "n = {n}: spent differs");
                    compared += 1;
                }
            }
        }
        assert_eq!(compared, moduli.len() * 3 * 4);
    }

    fn split(n: &BigUint) -> BigUint {
        let mut rng = rng::seeded_rng(0x5eed);
        pollard_rho(n, &mut rng).expect("n is composite")
    }

    fn assert_proper_divisor(n: &BigUint, d: &BigUint) {
        assert!(*d > BigUint::one(), "divisor must exceed one");
        assert!(d < n, "divisor must be proper");
        assert!(n.rem(d).is_zero(), "divisor must divide n");
    }

    /// The budget bounds the whole call, including the `gcd = n` replay.
    /// Small semiprimes are swept because only they reliably reach the
    /// replay. `evaluations == spent` is the real check; `spent ≤ budget`
    /// holds by construction.
    #[test]
    fn the_budget_bounds_the_whole_call_including_the_recovery() {
        let before = REPLAYS.with(std::cell::Cell::get);
        let mut checked = 0;
        for factor in [3u64, 5, 7, 11, 13, 17, 19, 23, 29, 31] {
            for other in [3u64, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41] {
                let n = BigUint::from_u64(factor * other);
                if n < BigUint::from_u64(9) {
                    continue;
                }
                for budget in [1u64, 2, 3, 5, 8, 13, 64, 129, 400] {
                    let mut rng = rng::seeded_rng(0xb0_1d ^ budget ^ (factor << 8) ^ (other << 16));
                    let start = EVALUATIONS.with(std::cell::Cell::get);
                    let (found, spent) = search(&n, &mut rng, budget);
                    let evaluations = EVALUATIONS.with(std::cell::Cell::get) - start;
                    assert_eq!(
                        evaluations, spent,
                        "n = {n}, budget {budget}: the map ran {evaluations} times \
                         but the budget was charged {spent}"
                    );
                    assert!(
                        evaluations <= budget,
                        "n = {n}, budget {budget}: the map ran {evaluations} times"
                    );
                    if let Some(divisor) = found {
                        assert_proper_divisor(&n, &divisor);
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 500, "the sweep should be broad, not incidental");
        assert!(
            REPLAYS.with(std::cell::Cell::get) > before,
            "no call reached the gcd = n recovery, so its accounting went untested"
        );
    }

    #[test]
    fn splits_a_small_semiprime() {
        let n = BigUint::from_u64(8_051); // 83 · 97
        assert_proper_divisor(&n, &split(&n));
    }

    #[test]
    fn splits_a_balanced_64_bit_semiprime() {
        // 3_037_000_493 · 3_037_000_453, both prime.
        let n = BigUint::from_u64(3_037_000_493).mul(&BigUint::from_u64(3_037_000_453));
        assert_proper_divisor(&n, &split(&n));
    }

    #[test]
    fn splits_when_one_factor_is_huge() {
        // Rho's cost tracks the small factor, not the large one.
        let small = BigUint::from_u64(1_000_003);
        // 2^61 − 1, prime.
        let large: BigUint = "2305843009213693951".parse().expect("decimal digits");
        let n = small.mul(&large);
        let d = split(&n);
        assert_proper_divisor(&n, &d);
        assert!(d == small || d == large);
    }

    #[test]
    fn handles_a_repeated_factor() {
        // A product can accumulate both powers of p and have gcd = n;
        // replay can still isolate an individual difference with gcd p.
        let p = BigUint::from_u64(104_729);
        let n = p.square();
        assert_eq!(split(&n), p);
    }

    #[test]
    fn even_input_yields_two_immediately() {
        assert_eq!(
            pollard_rho(&BigUint::from_u64(4), &mut rng::seeded_rng(1)),
            Some(BigUint::from_u64(2))
        );
    }

    #[test]
    fn degenerate_inputs_return_none() {
        struct NoDraws;
        impl RandomSource for NoDraws {
            fn fill_bytes(&mut self, _: &mut [u8]) {
                panic!("a degenerate or prime input needs no rho draws");
            }
        }
        for n in [0u64, 1, 2, 3, 5, 7, 11, 97, 65_537, (1 << 61) - 1] {
            let before = EVALUATIONS.with(std::cell::Cell::get);
            assert_eq!(
                pollard_rho(&BigUint::from_u64(n), &mut NoDraws),
                None,
                "n = {n}"
            );
            assert_eq!(EVALUATIONS.with(std::cell::Cell::get), before);
        }
    }

    #[test]
    fn every_answer_is_a_proper_divisor() {
        let mut rng = rng::seeded_rng(0xc0ffee);
        for n in 4u64..3_000 {
            let value = BigUint::from_u64(n);
            let Some(divisor) = pollard_rho(&value, &mut rng) else {
                continue;
            };
            assert!(divisor > BigUint::one(), "{divisor} is trivial for {n}");
            assert!(divisor < value, "{divisor} is not proper for {n}");
            assert!(value.rem(&divisor).is_zero(), "{divisor} ∤ {n}");
        }
    }

    #[test]
    fn is_reproducible_across_runs() {
        let n = BigUint::from_u64(8_051);
        let once = split(&n);
        let twice = split(&n);
        assert_eq!(once, twice);
    }
}
