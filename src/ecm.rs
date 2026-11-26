//! The elliptic-curve method at machine width.
//!
//! Lenstra (*Factoring integers with elliptic curves*, Annals of Mathematics
//! 126 (1987), 649–673): multiply a point on a curve mod `n` by a scalar
//! containing every prime power up to a bound `B1`. If the group order modulo
//! some prime `p | n` divides the scalar, the point becomes the identity mod
//! `p` and a gcd exposes `p`. Each curve draws a fresh group order, so the
//! cost depends on the size of `p`, not of `n`. A stage two after it catches
//! an order with one prime past `B1`, up to `B2`; see [`Ecm`].
//!
//! The curves are twisted Edwards with `a = −1` in extended coordinates, after
//! Bernstein, Birkner, Lange & Peters, *ECM using Edwards curves* (Math. Comp.
//! 82 (2013), 1139–1179). The formulas are from
//! Hisil, Wong, Carter & Dawson, *Twisted Edwards curves revisited*
//! (ASIACRYPT 2008, LNCS 5350, 326–343), named by their entries in the
//! Explicit-Formulas Database (hyperelliptic.org/EFD). A curve is built from
//! a random point `(x, y)` by solving the curve equation for
//! `d = (y² − x² − 1)/(x²y²)`, so no square root is needed.
//!
//! The arithmetic runs at one word ([`rump::modular::Montgomery64`]), the
//! cofactors a sieve leaves. The two-word cofactor split is rho's
//! ([`crate::cofactor`]).

use rump::modular::{mod_inverse_u64, Montgomery64, Residue64};
use rump::number_theory::gcd_u64;
use rump::random::RandomSource;

/// A point in extended twisted Edwards coordinates `(X : Y : Z : T)` with
/// `T = XY/Z`.
#[derive(Clone, Copy)]
struct Point {
    x: Residue64,
    y: Residue64,
    z: Residue64,
    t: Residue64,
}

/// One word from the source.
fn draw_u64(rng: &mut dyn RandomSource) -> u64 {
    let mut bytes = [0u8; 8];
    rng.fill_bytes(&mut bytes);
    u64::from_le_bytes(bytes)
}

/// ECM on word-sized composites with a stage two, planned once for its
/// bounds and run on many.
///
/// Stage one multiplies the point by the largest power of each prime at
/// most `b1`, a prime at a time so that each scalar fits a word. Stage two
/// (Bernstein, Birkner, Lange & Peters, §5.2: baby steps and giant steps)
/// hopes the point's order modulo a prime of `n` is one prime `ℓ` in
/// `(b1, b2]`: every such `ℓ` is `i·d₁ ± j` for the stride `d₁` and some `j`
/// below `d₁/2` coprime to it, and `[ℓ]Q = O` modulo the prime means
/// `[i·d₁]Q = ∓[j]Q` there, two points of one `y`, so `Y_i·Z_j − Y_j·Z_i`
/// is divisible by the prime. The product of those differences over the
/// pairs `(i, j)` that make a prime in the range is taken with one gcd; the
/// pairs are planned once. On a sieve's cofactors stage two multiplies a
/// curve's finds several times over for less than its stage one costs.
pub struct Ecm {
    b1: u64,
    b2: u64,
    /// The largest power of each prime at most `b1`.
    powers: Vec<u64>,
    /// The baby steps `j`: coprime to the stride, below its half.
    babies: Vec<u64>,
    /// The first giant `i`, and for each giant from it the places in
    /// `babies` of the `j` with `i·d₁ − j` or `i·d₁ + j` a prime in
    /// `(b1, b2]`.
    first_giant: u64,
    giants: Vec<Vec<u8>>,
}

/// Each prime at most `bound` raised to its largest power at most `bound`,
/// the primes ascending: what stage one multiplies a point by.
fn stage_one_powers(bound: u64) -> Vec<u64> {
    rump::number_theory::primes_below(bound.max(1) + 1)
        .into_iter()
        .map(|p| {
            let mut power = p;
            while power <= bound / p {
                power *= p;
            }
            power
        })
        .collect()
}

/// The giant step's stride, the paper's `d₁`: `2·3·5·7`, so that the baby
/// steps are the 24 residues coprime to it below its half, and a stage two
/// to ten thousand is some fifty giant steps.
const STRIDE: u64 = 210;

impl Ecm {
    /// The plan for stage one to `b1` and stage two to `b2`, every prime in
    /// `(b1, b2]` once; `b2 ≤ b1` is stage one alone. The giant steps start
    /// at the stride, so they reach no prime below half of it: those of
    /// `(b1, b2]` are taken in stage one, once each, and the giant steps
    /// take the rest.
    ///
    /// The tables are a byte for every number to the larger bound and a
    /// stride past it, and the primes below it: `None` where that span is
    /// not addressable or its table cannot be allocated, refused before
    /// anything is built.
    #[must_use]
    pub fn new(b1: u64, b2: u64) -> Option<Self> {
        let top = b2.max(b1).max(2);
        let span = usize::try_from(top.checked_add(STRIDE)?.checked_add(1)?).ok()?;
        let mut is_prime = Vec::new();
        is_prime.try_reserve_exact(span).ok()?;
        is_prime.resize(span, false);
        let primes = rump::number_theory::primes_below(top + 1);
        let mut powers = stage_one_powers(b1);
        let reach = b2.min(STRIDE / 2);
        powers.extend(primes.iter().filter(|&&p| p > b1 && p <= reach));
        let b1 = b1.max(reach);
        let babies: Vec<u64> = (1..STRIDE / 2)
            .filter(|&j| rump::number_theory::gcd_u64(j, STRIDE) == 1)
            .collect();
        for &p in &primes {
            is_prime[p as usize] = true;
        }
        let in_range = |x: u64| x > b1 && x <= b2 && is_prime[x as usize];
        let first_giant = (b1 / STRIDE).max(1);
        let last_giant = if b2 > b1 { b2 / STRIDE + 1 } else { 0 };
        let giants = (first_giant..=last_giant)
            .map(|i| {
                babies
                    .iter()
                    .enumerate()
                    .filter(|&(_, &j)| in_range(i * STRIDE - j) || in_range(i * STRIDE + j))
                    .map(|(k, _)| k as u8)
                    .collect()
            })
            .collect();
        Some(Self {
            b1,
            b2,
            powers,
            babies,
            first_giant,
            giants,
        })
    }

    /// A proper divisor of `n` from the first of `curves` random curves that
    /// exposes one, through both stages. `None` when none does, which is
    /// certain for a prime, and for even `n` and `n ≤ 3`.
    #[must_use]
    pub fn split64(&self, n: u64, curves: usize, rng: &mut dyn RandomSource) -> Option<u64> {
        if n <= 3 || n & 1 == 0 {
            return None;
        }
        let domain = &Montgomery64::new(n)?;
        for _ in 0..curves {
            let (two_d, point) = match curve(domain, &self.powers, rng) {
                Curve::Divisor(divisor) => return Some(divisor),
                Curve::Nothing => continue,
                Curve::Standing(two_d, point) => (two_d, point),
            };
            if self.b2 <= self.b1 {
                continue;
            }
            if let Some(divisor) = self.stage_two(domain, two_d, point) {
                return Some(divisor);
            }
        }
        None
    }

    /// Stage two from the point stage one left.
    fn stage_two(&self, domain: &Montgomery64, two_d: Residue64, q: Point) -> Option<u64> {
        // The baby steps [j]Q, the odd multiples in turn, those with j
        // coprime to the stride kept.
        let two_q = double(domain, q);
        // STRIDE = 2·3·5·7 has φ(STRIDE)/2 = 24 baby steps.
        let mut baby = [q; 24];
        let mut odd = q;
        let mut j = 1;
        for (index, &wanted) in self.babies.iter().enumerate() {
            while j < wanted {
                odd = add(domain, two_d, odd, two_q);
                j += 2;
            }
            baby[index] = odd;
        }
        let stride = scalar_mul(domain, two_d, q, STRIDE);
        let mut giant = scalar_mul(domain, two_d, q, self.first_giant * STRIDE);
        let mut product = domain.one();
        for pairs in &self.giants {
            for &k in pairs {
                let b = baby[k as usize];
                let difference = domain.sub(domain.mul(giant.y, b.z), domain.mul(b.y, giant.z));
                product = domain.mul(product, difference);
            }
            giant = add(domain, two_d, giant, stride);
        }
        let divisor = gcd_u64(domain.exit(product), domain.modulus());
        (divisor != 1 && divisor < domain.modulus()).then_some(divisor)
    }
}

/// What a curve's stage one left: a divisor, nothing (a wasted draw, or
/// every prime of `n` at once), or the point standing for stage two with
/// the curve's `2d`.
enum Curve {
    Divisor(u64),
    Nothing,
    Standing(Residue64, Point),
}

/// One curve's stage one.
fn curve(domain: &Montgomery64, powers: &[u64], rng: &mut dyn RandomSource) -> Curve {
    let n = domain.modulus();
    // Draw (x, y) and solve −x² + y² = 1 + d·x²y² for d. A non-invertible
    // xy is either a divisor found outright or a draw to skip.
    let x = domain.enter(draw_u64(rng) % n);
    let y = domain.enter(draw_u64(rng) % n);
    let x_squared = domain.square(x);
    let y_squared = domain.square(y);
    let product = domain.mul(x, y);
    let divisor = gcd_u64(domain.exit(product), n);
    if divisor != 1 {
        return if divisor < n {
            Curve::Divisor(divisor)
        } else {
            Curve::Nothing // xy ≡ 0 (mod n): a wasted draw
        };
    }
    let Some(inverse_plain) = mod_inverse_u64(domain.exit(product), n) else {
        return Curve::Nothing; // cannot happen after the gcd, kept total
    };
    let inverse_squared = domain.square(domain.enter(inverse_plain));
    // d = (y² − x² − 1)·(x²y²)⁻¹.
    let numerator = domain.sub(domain.sub(y_squared, x_squared), domain.one());
    let d = domain.mul(numerator, inverse_squared);
    let two_d = domain.add(d, d);
    let mut point = Point {
        x,
        y,
        z: domain.one(),
        t: product,
    };
    for &power in powers {
        point = scalar_mul(domain, two_d, point, power);
    }
    // If the order mod p divides the scalar, the point is the identity
    // (0, 1) mod p, so p | X.
    let divisor = gcd_u64(domain.exit(point.x), n);
    if divisor != 1 && divisor < n {
        Curve::Divisor(divisor)
    } else if divisor == n {
        Curve::Nothing
    } else {
        Curve::Standing(two_d, point)
    }
}

/// `[k]P` by double-and-add, most significant bit first.
fn scalar_mul(domain: &Montgomery64, two_d: Residue64, point: Point, k: u64) -> Point {
    debug_assert!(k >= 1);
    let mut accumulator = point;
    for shift in (0..63 - k.leading_zeros() as u64).rev() {
        accumulator = double(domain, accumulator);
        if (k >> shift) & 1 == 1 {
            accumulator = add(domain, two_d, accumulator, point);
        }
    }
    accumulator
}

/// Doubling in extended coordinates (`dbl-2008-hwcd`, with `a = −1` folded
/// into `D = −A`).
fn double(domain: &Montgomery64, p: Point) -> Point {
    let a = domain.square(p.x);
    let b = domain.square(p.y);
    let c = {
        let z_squared = domain.square(p.z);
        domain.add(z_squared, z_squared)
    };
    let d = domain.sub(domain.zero(), a);
    let e = {
        let sum = domain.add(p.x, p.y);
        domain.sub(domain.sub(domain.square(sum), a), b)
    };
    let g = domain.add(d, b);
    let f = domain.sub(g, c);
    let h = domain.sub(d, b);
    Point {
        x: domain.mul(e, f),
        y: domain.mul(g, h),
        z: domain.mul(f, g),
        t: domain.mul(e, h),
    }
}

/// Unified addition in extended coordinates (`add-2008-hwcd-3` for
/// `a = −1`), taking `2d` precomputed.
fn add(domain: &Montgomery64, two_d: Residue64, p: Point, q: Point) -> Point {
    let a = domain.mul(domain.sub(p.y, p.x), domain.sub(q.y, q.x));
    let b = domain.mul(domain.add(p.y, p.x), domain.add(q.y, q.x));
    let c = domain.mul(domain.mul(p.t, two_d), q.t);
    let d = {
        let product = domain.mul(p.z, q.z);
        domain.add(product, product)
    };
    let e = domain.sub(b, a);
    let f = domain.sub(d, c);
    let g = domain.add(d, c);
    let h = domain.add(b, a);
    Point {
        x: domain.mul(e, f),
        y: domain.mul(g, h),
        z: domain.mul(f, g),
        t: domain.mul(e, h),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The primes a plan reaches: stage one's, and stage two's from its giant
    /// and baby steps.
    fn reached(plan: &Ecm) -> Vec<u64> {
        let mut primes: Vec<u64> = plan
            .powers
            .iter()
            .map(|&power| {
                rump::number_theory::primes_below(power + 1)
                    .into_iter()
                    .rev()
                    .find(|&p| power % p == 0)
                    .expect("a prime power has its prime")
            })
            .collect();
        for (offset, places) in plan.giants.iter().enumerate() {
            let i = plan.first_giant + offset as u64;
            for &place in places {
                let j = plan.babies[place as usize];
                for x in [i * STRIDE - j, i * STRIDE + j] {
                    if x > plan.b1 && x <= plan.b2 && rump::number_theory::is_prime_u64(x) {
                        primes.push(x);
                    }
                }
            }
        }
        primes.sort_unstable();
        primes.dedup();
        primes
    }

    #[test]
    fn every_prime_to_b2_is_reached() {
        for (b1, b2) in [
            (10, 100),
            (100, 150),
            (5, 5),
            (150, 6_000),
            (104, 106),
            (2, 300),
        ] {
            let expected = rump::number_theory::primes_below(b2.max(b1) + 1);
            let plan = Ecm::new(b1, b2).expect("small tables");
            assert_eq!(reached(&plan), expected, "B1 {b1}, B2 {b2}");
        }
    }

    #[test]
    fn a_bound_past_the_tables_is_refused_before_they_are_built() {
        assert!(Ecm::new(u64::MAX, 0).is_none());
        assert!(Ecm::new(0, u64::MAX - STRIDE).is_none());
        assert!(
            Ecm::new(0, u64::MAX / 2).is_none(),
            "a table of that many bytes"
        );
    }

    #[test]
    fn stage_one_takes_the_bound_itself() {
        assert_eq!(stage_one_powers(5), vec![4, 3, 5]);
        assert_eq!(stage_one_powers(1), Vec::<u64>::new());
        assert_eq!(stage_one_powers(16), vec![16, 9, 5, 7, 11, 13]);
    }

    fn rng() -> impl RandomSource {
        crate::rng::seeded_rng(0xec4d_2718_2818_2845)
    }

    #[test]
    fn a_word_semiprime_with_small_factors_splits() {
        let n = 1_000_003u64 * 1_000_033;
        let divisor = Ecm::new(5_000, 0)
            .expect("small tables")
            .split64(n, 40, &mut rng())
            .expect("a 7-digit factor at B1 = 5000");
        assert!(divisor > 1 && divisor < n && n.is_multiple_of(divisor));
    }

    #[test]
    fn a_balanced_word_semiprime_splits() {
        let n = 1_000_000_007u64 * 1_000_000_009;
        let divisor = Ecm::new(50_000, 0)
            .expect("small tables")
            .split64(n, 200, &mut rng())
            .expect("a 10-digit factor");
        assert!(divisor > 1 && divisor < n && n.is_multiple_of(divisor));
    }

    /// Stage two finds what stage one alone does not: the same curves, the
    /// same bound for stage one, and the order's one prime past it caught.
    /// Semiprimes of two 25-bit primes, the cofactors' shape.
    #[test]
    fn stage_two_finds_more_than_stage_one() {
        let primes = rump::number_theory::primes_below(1 << 25);
        let large: Vec<u64> = primes.iter().rev().take(40).copied().collect();
        let semiprimes: Vec<u64> = large.chunks(2).map(|pair| pair[0] * pair[1]).collect();
        let one = Ecm::new(150, 0).expect("small tables");
        let two = Ecm::new(150, 10_000).expect("small tables");
        let count = |plan: &Ecm| {
            semiprimes
                .iter()
                .filter(|&&n| {
                    let mut rng = crate::rng::seeded_rng(n);
                    plan.split64(n, 6, &mut rng)
                        .is_some_and(|d| d > 1 && d < n && n.is_multiple_of(d))
                })
                .count()
        };
        let (by_one, by_two) = (count(&one), count(&two));
        assert!(
            by_two > by_one && by_two >= semiprimes.len() / 2,
            "stage one alone {by_one} of {}, with stage two {by_two}",
            semiprimes.len()
        );
    }

    #[test]
    fn primes_and_degenerate_inputs_are_refused_or_survive() {
        let plan = Ecm::new(1_000, 20_000).expect("small tables");
        assert_eq!(plan.split64(2, 5, &mut rng()), None);
        assert_eq!(plan.split64(1, 5, &mut rng()), None);
        assert_eq!(
            plan.split64(1_000_000_007, 5, &mut rng()),
            None,
            "a prime has no divisor"
        );
    }
}
