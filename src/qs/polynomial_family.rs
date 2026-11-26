//! The polynomials the sieve runs, and where they come from.
//!
//! # Why more than one
//!
//! Kraitchik's single polynomial `Q(x) = (x + s)² − kn` has
//! `|Q(x)| ≈ 2x√(kn)`, growing linearly in `x`: a run that needs more
//! relations must reach further out, where values are larger and smooth ones
//! scarcer. Changing polynomial instead keeps the values small (Silverman,
//! *The multiple polynomial quadratic sieve*, Math. Comp. 48 (1987), 329–339).
//! Take
//!
//! ```text
//! (A·x + B)² − kn = A · g(x),    g(x) = A·x² + 2·B·x + C,    C = (B² − kn)/A
//! ```
//!
//! for any `B` with `B² ≡ kn (mod A)`. Since `g(x) = A·(x + B/A)² − kn/A`,
//! `A = √(2·kn)/M` gives `|g(x)| ≤ M·√(kn/2)` exactly on `|x + B/A| ≤ M`,
//! however many polynomials the run uses. The sieve's interval `[−M, M]` is
//! that one shifted by `B/A ∈ [0, 1)`, so the bound holds there only to
//! leading order; the threshold is computed from actual values.
//!
//! # Self-initialisation
//!
//! Contini's construction (*Factoring integers with the self-initializing
//! quadratic sieve*, M.Sc. thesis, University of Georgia, 1997) takes `A` as a
//! product of `s` factor base primes `q_j`. With `t_j² ≡ kn (mod q_j)` and
//!
//! ```text
//! H_j = (A/q_j) · (t_j · (A/q_j)⁻¹ mod q_j),    B = Σ ±H_j,
//! ```
//!
//! every choice of signs satisfies `B² ≡ kn (mod A)`, since `H_j ≡ t_j` modulo
//! `q_j` and `≡ 0` modulo the other primes. Fixing the last sign leaves
//! `2^(s−1)` polynomials per `A`. Walking them in Gray-code order changes one
//! sign at a time, `B' = B ± 2·H_v`, and for a modulus `m` coprime to `A` the
//! sieve positions `x ≡ A⁻¹·(±t − B)` move by `∓2·H_v·A⁻¹ (mod m)`. What the
//! walk saves is the modular inverse per progression: the `s` steps
//! `2·H_j·A⁻¹ mod m` are prepared once an `A`. Each member is then built on
//! its own, summing the steps of its set signs, `O(s)` a progression and
//! `O(P·s)` over `P` progressions, so that members can be made in any
//! order and by several workers; a strictly incremental walk, at one
//! addition a root, is not what is written.
//!
//! # The congruence
//!
//! `A` is not a square, so a relation records the factorization of `A·g(x)`:
//! the primes of `A` join the exponent vector with exponent one each, and a
//! dependency's right-hand side is the square root of `∏ A·g` read from the
//! halved exponents. For `q | A`, `g ≡ 2·B·x + C (mod q)` is linear and has
//! one root, which the sieve and confirmation use; powers of `q` are not
//! sieved.
//!
//! # The classical polynomial
//!
//! `A = 1`, `B = ⌈√(kn)⌉` reproduces `Q(x)` with no primes in `A`. [`first`]
//! builds it; small inputs use it alone.

use std::collections::HashSet;
use std::sync::{Arc, OnceLock};

use entropy::rng::{Jsf64, Rng};
use rump::{BigInt, BigUint};

use super::factor_base::{self, FactorBase};

/// One sieving polynomial: `g(x) = a·x² + 2·b·x + c`, with `(a·x + b)² − kn =
/// a·g(x)`.
#[derive(Clone, Debug)]
pub struct Polynomial {
    /// The leading coefficient: one, or a product of distinct base primes.
    pub a: BigUint,
    /// A square root of `kn` modulo `a`, in `[0, a)` for a family member;
    /// `⌈√(kn)⌉` for the classical polynomial.
    pub b: BigUint,
    /// `(b² − kn)/a`.
    pub c: BigInt,
    /// The base indices of the primes whose product is `a`, ascending.
    pub a_factors: Vec<u32>,
}

impl Polynomial {
    /// `g(x)`, as magnitude and sign.
    ///
    /// `g` is negative over most of the interval, where its values are small;
    /// the sign becomes the matrix's sign column.
    #[must_use]
    pub fn evaluate(&self, x: i64) -> (BigUint, bool) {
        let x_big = BigInt::from_i64(x);
        let value = x_big
            .mul_biguint(&self.a)
            .add(&BigInt::from_i64(2).mul_biguint(&self.b))
            .mul(&x_big)
            .add(&self.c);
        let negative = value.sign() == rump::Sign::Negative;
        (value.magnitude().clone(), negative)
    }

    /// `a·x + b`, the value whose square the congruence uses.
    #[must_use]
    pub fn point(&self, x: i64) -> BigInt {
        BigInt::from_i64(x)
            .mul_biguint(&self.a)
            .add(&BigInt::from_biguint(self.b.clone()))
    }

    /// The `x` where `|g|` is smallest, other than at the ends of an interval.
    ///
    /// `g` is an upward parabola with discriminant `b² − a·c = kn > 0`, so it
    /// crosses zero twice, and `|g|` is smallest at those crossings: the values
    /// the sieve most wants and a bar sampled at block ends would reject. With
    /// no real root (unreachable here) the vertex is returned instead.
    ///
    /// Computed in `f64` without cancellation. With `b ≥ 0`, `q = −(b + √D)`
    /// adds two magnitudes, and the crossings are `q/a` and `c/q`, the
    /// second by Vieta's `r₁·r₂ = c/a`; `−b + √D` would lose `b`'s low bits,
    /// and with them the classical polynomial's crossing `−b + √(kn)` in
    /// `(−1, 0]` once `b` passes `2⁵²`, that is `kn` past 32 digits. The
    /// discriminant does not cancel either: a family member has `b < a`,
    /// with `a` within a factor two of `√(2·kn)/M` to the logs' allowance
    /// of `2⁻²⁰` nats ([`Shape`]), so `b² < a² ≤ 8·e^{2⁻¹⁹}·kn/M² < kn` for
    /// any half width past two, `a·c = b² − kn` is negative and
    /// `D = b² − a·c` adds two magnitudes; the classical
    /// polynomial has `b = ⌈√(kn)⌉`, so `kn > (b − 1)²` and
    /// `c = b² − kn ≤ 2b − 2 ≤ b²/2` by `(b − 2)² ≥ 0`, so `D ≥ b²/2` for
    /// every `b`. Each coefficient converts
    /// within `2⁻⁵²` relative and each operation rounds within `2⁻⁵³`: `D`
    /// is within `2⁻⁴⁹`, the classical subtraction at most doubling its
    /// terms' errors; `√D` within half that and a rounding; `q` within its
    /// larger term's and a rounding; each crossing within `q`'s, a
    /// coefficient's and a rounding, below `2⁻⁴⁹` in all. So a crossing
    /// below `2⁴⁸` in magnitude is within a half of its computed value, and
    /// rounded to the nearest integer leaves the crossing strictly between
    /// that position's neighbours, where the caller evaluates exactly; a
    /// crossing at `2⁴⁸` or beyond is returned beyond `2⁴⁷`, past every
    /// interval the schedule admits ([`LOCATED_HALF_WIDTH`]), as is one
    /// dropped for not fitting `i64`. The test
    /// `every_zero_lies_between_its_positions_neighbours` checks the sign
    /// change exactly, `b` past `2⁵²` included.
    ///
    /// Coefficients past `f64`'s range yield no position, and the caller's
    /// bar then comes from the block's ends alone, which can lie far above
    /// an interior crossing and reject what it holds: nothing is promised
    /// there. No schedule reaches it, `a` being within a factor two of
    /// `√(2·kn)/M` and `b` below `a` or at `⌈√(kn)⌉`, far inside `f64`'s
    /// range at every admitted size.
    #[must_use]
    pub fn interior_minima(&self) -> Vec<i64> {
        let a = self.a.to_f64_lossy();
        let b = self.b.to_f64_lossy();
        let c = self.c.magnitude().to_f64_lossy()
            * if self.c.sign() == rump::Sign::Negative {
                -1.0
            } else {
                1.0
            };
        if !(a.is_finite() && b.is_finite() && c.is_finite()) || a <= 0.0 {
            return Vec::new();
        }
        // g(x) = a x² + 2b x + c, so the vertex sits at −b/a and the roots at
        // (−b ± √(b² − a·c))/a.
        let vertex = -b / a;
        let discriminant = b * b - a * c;
        if discriminant <= 0.0 {
            return as_positions(&[vertex]);
        }
        let q = -(b + discriminant.sqrt());
        as_positions(&[q / a, c / q])
    }

    /// Where this polynomial's `g` is divisible by each progression's modulus,
    /// computed directly.
    ///
    /// One entry per progression, in the base's order. For a modulus coprime
    /// to `a`, `x ≡ a⁻¹·(t − b)` for each stored root `t`. For a base prime
    /// dividing `a`, the one root of the linear `2·b·x + c`. A power of a prime
    /// dividing `a` gets none.
    #[must_use]
    pub fn positions(&self, base: &FactorBase) -> Vec<Positions> {
        let primes = base.primes.len();
        base.progressions()
            .enumerate()
            .map(|(index, progression)| {
                let modulus = progression.modulus;
                let a = self.a.rem_u64(modulus);
                match rump::modular::mod_inverse_u64(a, modulus) {
                    Some(inverse) => {
                        let b = self.b.rem_u64(modulus);
                        let mut positions = Positions::EMPTY;
                        for &t in progression.roots() {
                            let numerator = (t + modulus - b) % modulus;
                            positions.push(mul_mod(numerator, inverse, modulus));
                        }
                        positions
                    }
                    None if index < primes => self.linear_root(modulus),
                    None => Positions::EMPTY,
                }
            })
            .collect()
    }

    /// The root of `g ≡ 2·b·x + c (mod q)` for a prime `q` dividing `a`, or
    /// none if `2·b ≡ 0 (mod q)`.
    fn linear_root(&self, q: u64) -> Positions {
        let two_b = mul_mod(2 % q, self.b.rem_u64(q), q);
        let Some(inverse) = rump::modular::mod_inverse_u64(two_b, q) else {
            return Positions::EMPTY;
        };
        let c = self.c.magnitude().rem_u64(q);
        let minus_c = if self.c.sign() == rump::Sign::Negative || c == 0 {
            c
        } else {
            q - c
        };
        let mut positions = Positions::EMPTY;
        positions.push(mul_mod(minus_c, inverse, q));
        positions
    }
}

/// `a·b mod m` in words.
fn mul_mod(a: u64, b: u64, m: u64) -> u64 {
    ((u128::from(a) * u128::from(b)) % u128::from(m)) as u64
}

/// Where one progression hits, for one polynomial.
///
/// As wide as [`factor_base::ROOT_LIMIT`]: one position per stored root.
#[derive(Clone, Copy, Debug)]
pub struct Positions {
    offsets: [u64; factor_base::ROOT_LIMIT],
    count: u8,
}

impl Positions {
    const EMPTY: Self = Self {
        offsets: [0; factor_base::ROOT_LIMIT],
        count: 0,
    };

    fn push(&mut self, offset: u64) {
        self.offsets[self.count as usize] = offset;
        self.count += 1;
    }

    /// The live positions.
    #[must_use]
    pub fn offsets(&self) -> &[u64] {
        &self.offsets[..self.count as usize]
    }
}

/// The half width within which [`Polynomial::interior_minima`] locates
/// every zero of `g`: `2⁴⁷`, a zero below `2⁴⁸` being within a half of its
/// computed value, and one at or past `2⁴⁸` computed past `2⁴⁷`, beyond the
/// interval and the neighbours the bar consults. The schedule's admission
/// holds every half width to it.
pub const LOCATED_HALF_WIDTH: i64 = 1 << 47;

/// The classical polynomial: `a = 1`, `b = ⌈√(kn)⌉`.
#[must_use]
pub fn first(kn: &BigUint, shift: &BigUint) -> Polynomial {
    let square = shift.square();
    // c = b² − kn ≥ 0 since s = ⌈√(kn)⌉, kept signed like every member's.
    let c = BigInt::from_biguint(square).sub(&BigInt::from_biguint(kn.clone()));
    Polynomial {
        a: BigUint::one(),
        b: shift.clone(),
        c,
        a_factors: Vec::new(),
    }
}

/// What the sieve is handed: one polynomial, the classical one or a member of
/// a family.
#[derive(Clone, Debug)]
pub enum Unit {
    /// The classical polynomial, its positions computed directly.
    Single(Polynomial),
    /// Member `index` of a family, `0 ≤ index < 2^(s−1)`.
    Member {
        /// The family, shared by its members.
        family: Arc<Family>,
        /// Which member.
        index: usize,
    },
}

impl Unit {
    /// Every member of `family`, in order.
    pub fn members(family: Family) -> impl Iterator<Item = Self> {
        let family = Arc::new(family);
        (0..family.len()).map(move |index| Self::Member {
            family: Arc::clone(&family),
            index,
        })
    }

    /// The polynomial and its positions, or `None` for a member whose `C`
    /// would not be an integer, which a correct family never has.
    #[must_use]
    pub fn build(&self, base: &FactorBase) -> Option<(Polynomial, Vec<Positions>)> {
        match self {
            Self::Single(polynomial) => Some((polynomial.clone(), polynomial.positions(base))),
            Self::Member { family, index } => family.build(*index, base),
        }
    }
}

/// What tells one factor base from another in a family's preparation:
/// the counts of primes and powers and the last modulus of each, which
/// two bases of one bound and one `kn` share only by being the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BaseShape {
    primes: usize,
    powers: usize,
    last_prime: u64,
    last_power: u64,
}

impl BaseShape {
    fn of(base: &FactorBase) -> Self {
        Self {
            primes: base.primes.len(),
            powers: base.powers.len(),
            last_prime: base.primes.last().map_or(0, |p| p.modulus),
            last_power: base.powers.last().map_or(0, |p| p.modulus),
        }
    }
}

/// The polynomials of one leading coefficient `A = ∏ q_j`.
#[derive(Debug)]
pub struct Family {
    kn: BigUint,
    a: BigUint,
    a_factors: Vec<u32>,
    /// `H_j`; the last one's sign is fixed.
    h: Vec<BigUint>,
    /// What every member's positions are derived from, computed by the first
    /// member built.
    prepared: OnceLock<Prepared>,
}

/// A family's shared setup over one factor base.
#[derive(Debug)]
struct Prepared {
    /// The base it was prepared over, by its shape: every member built
    /// after is built over the same, or refused.
    base: BaseShape,
    /// `S = Σ H_j`, unreduced.
    sum: BigUint,
    /// For each progression coprime to `A`, the positions `A⁻¹·(t − S)`.
    starts: Vec<Positions>,
    /// For each progression coprime to `A`, `d_j = 2·H_j·A⁻¹ (mod m)` for
    /// every `j` but the last; `None` for a modulus sharing a prime with `A`.
    /// Each array has fixed length and is shared by all members.
    steps: Vec<Option<Box<[u64]>>>,
}

impl Family {
    /// `2^(s−1)`.
    #[must_use]
    pub fn len(&self) -> usize {
        1 << (self.h.len() - 1)
    }

    /// The member whose `b` is `b`, already in `[0, a)`, or `None` if `b²`
    /// is not congruent to `kn` modulo `a`.
    fn member(&self, b: BigUint) -> Option<Polynomial> {
        let square = b.square();
        let (magnitude, negative) = if square >= self.kn {
            (square.sub(&self.kn), false)
        } else {
            (self.kn.sub(&square), true)
        };
        let (quotient, remainder) = magnitude.div_rem(&self.a);
        if !remainder.is_zero() {
            return None;
        }
        let c = BigInt::from_biguint(quotient);
        Some(Polynomial {
            a: self.a.clone(),
            b,
            c: if negative { c.negated() } else { c },
            a_factors: self.a_factors.clone(),
        })
    }

    fn prepare(&self, base: &FactorBase) -> Prepared {
        let flips = self.h.len() - 1;
        let shape = BaseShape::of(base);
        let sum = self.h.iter().fold(BigUint::zero(), |sum, h| sum.add(h));
        let mut starts = Vec::with_capacity(base.primes.len() + base.powers.len());
        let mut steps = Vec::with_capacity(starts.capacity());
        for progression in base.progressions() {
            let modulus = progression.modulus;
            let Some(inverse) = rump::modular::mod_inverse_u64(self.a.rem_u64(modulus), modulus)
            else {
                starts.push(Positions::EMPTY);
                steps.push(None);
                continue;
            };
            let s = sum.rem_u64(modulus);
            let mut start = Positions::EMPTY;
            for &t in progression.roots() {
                start.push(mul_mod((t + modulus - s) % modulus, inverse, modulus));
            }
            starts.push(start);
            steps.push(Some(
                self.h[..flips]
                    .iter()
                    .map(|h| mul_mod(mul_mod(2, h.rem_u64(modulus), modulus), inverse, modulus))
                    .collect(),
            ));
        }
        Prepared {
            base: shape,
            sum,
            starts,
            steps,
        }
    }

    /// Member `index` and its positions.
    ///
    /// Its signs are the bits of the Gray code `g = index ⊕ (index ≫ 1)`: `H_j`
    /// is subtracted where bit `j` is set, so `B = S − 2·Σ H_j − k·A` with `k`
    /// the multiple of `A` that brings `B` into `[0, A)`. For a modulus coprime
    /// to `A` each position is then `A⁻¹·(t − B) = start + Σ d_j + k`, sums
    /// over the set bits; for a prime of `A`, the linear root is taken from
    /// the member itself. Consecutive members differ in one sign, and each
    /// is built from the prepared steps on its own, not from its
    /// predecessor. `None` where the member cannot be represented: a
    /// multiple `k` or a root past the words they are kept in, which the
    /// caller must tell from the supply running out.
    fn build(&self, index: usize, base: &FactorBase) -> Option<(Polynomial, Vec<Positions>)> {
        let prepared = self.prepared.get_or_init(|| self.prepare(base));
        // Checked in every build: the positions prepared are one base's,
        // and a member built over another would place its roots wrong.
        assert_eq!(
            prepared.base,
            BaseShape::of(base),
            "a family prepared over one base is built over another"
        );
        let gray = index ^ (index >> 1);
        let flipped: Vec<usize> = (0..self.h.len() - 1)
            .filter(|j| (gray >> j) & 1 == 1)
            .collect();
        let mut twice = flipped
            .iter()
            .fold(BigUint::zero(), |sum, &j| sum.add(&self.h[j]));
        twice.shl1();
        // B = S − 2·Σ H_j reduced into [0, A); k = (S − 2·Σ H_j − B) / A.
        let (b, k) = if prepared.sum >= twice {
            let (quotient, remainder) = prepared.sum.sub(&twice).div_rem(&self.a);
            (remainder, i64::try_from(quotient.to_u64()?).ok()?)
        } else {
            let (quotient, remainder) = twice.sub(&prepared.sum).div_rem(&self.a);
            let quotient = i64::try_from(quotient.to_u64()?).ok()?;
            if remainder.is_zero() {
                (remainder, -quotient)
            } else {
                (self.a.sub(&remainder), -quotient - 1)
            }
        };
        let polynomial = self.member(b)?;
        let mut positions = prepared.starts.clone();
        for ((progression, places), step) in base
            .progressions()
            .zip(positions.iter_mut())
            .zip(&prepared.steps)
        {
            let Some(step) = step else { continue };
            let modulus = progression.modulus;
            let shift = flipped
                .iter()
                .fold(k.rem_euclid(modulus as i64) as u64, |shift, &j| {
                    (shift + step[j]) % modulus
                });
            for offset in &mut places.offsets[..places.count as usize] {
                *offset = (*offset + shift) % modulus;
            }
        }
        for &factor in &self.a_factors {
            let index = factor as usize;
            positions[index] = polynomial.linear_root(base.primes[index].modulus);
        }
        Some((polynomial, positions))
    }
}

/// How leading coefficients are drawn for a target size.
///
/// The contract on every `a` drawn ([`Families`]), with `T = √(2·kn)/M`
/// the target the caller means and `ln_target` its `f64`:
/// `|ln a − ln T| ≤ ln 2 + 2⁻²⁰`. The draw admits the last prime within
/// `ln 2` of what `ln_target` leaves after the others, the logarithms
/// summed in `f64`, and the caller forms `ln_target` from `ln_approx` and
/// `ln M`. Assumed, not guaranteed by any library: each logarithm taken is
/// within `λ = 2⁻³⁰` of exact. Then, for `kn` under 1 700 digits, `M` from
/// 3 to `2⁴⁷` and base primes below `2³²`, in round-to-nearest: `ln_target`
/// is below 1 957, and `s` stops once `ln_target / s ≤ ln 50`, so `s ≤
/// 503`; the draw's sums are below `2¹⁴`, so each of its `s + 1` roundings
/// is within `2⁻³⁸`; `ln_target`'s own eight operations are on values
/// below `2¹³`, within `2⁻⁴⁰` each, with `ln_approx`'s truncation to 64
/// bits under `2⁻⁶³` and its casts under `2⁻⁵²`; and `LN_2` is within
/// `2⁻⁵³` of `ln 2`. In all, `(s + 2)·λ + (s + 2)·2⁻³⁸ + 8·2⁻⁴⁰ +
/// s·2⁻⁵² + 2⁻⁵³ < 4.9·10⁻⁷ < 2⁻²⁰`. The plain factor two is not kept: at
/// one drawn `a`, `a²·M²` passes `8·kn` by 56 in `1.3·10¹⁷`. The test
/// `leading_coefficients_are_within_twice_their_target` checks the
/// contract on the integers (`within_twice_the_target`), that `a` among
/// them.
#[derive(Clone, Debug)]
pub struct Shape {
    /// Primes in each `A`.
    pub s: usize,
    /// `ln` of the target `A`.
    pub ln_target: f64,
    /// Base indices the first `s − 1` primes are drawn from.
    band: Vec<u32>,
    /// Base indices the last prime may be, ascending by modulus.
    eligible: Vec<u32>,
}

/// The prime size each `A` is built from, when the target allows it.
///
/// Not raced; set by hand.
const PRIME_SIZE: f64 = 2_000.0;

/// Base primes below this are not used in `A`: they carry the most sieve
/// credit per prime, and a prime of `A` gives up its powers.
///
/// Not raced; set by hand.
const PRIME_FLOOR: u64 = 50;

/// Half-widths, in nats about the prime size, of the successive bands tried
/// for the first `s − 1` primes of `A`, narrowest first. Not measured; set by
/// hand.
const BAND_HALF_WIDTHS: [f64; 3] = [0.5, 1.0, 2.0];

/// A band stops widening once it holds this many primes per prime of `A`,
/// enough for many distinct draws. Not measured; set by hand.
const BAND_PRIMES_PER_FACTOR: usize = 4;

impl Shape {
    /// The shape for a target `A` of `e^ln_target`, or `None` if the base
    /// cannot build one of at least two primes.
    #[must_use]
    pub fn for_target(ln_target: f64, base: &FactorBase) -> Option<Self> {
        // A prime with one root divides kn; two is excluded by the floor.
        let eligible: Vec<u32> = base
            .primes
            .iter()
            .enumerate()
            .filter(|(_, p)| p.modulus >= PRIME_FLOOR && p.root_count == 2)
            .map(|(index, _)| index as u32)
            .collect();
        let largest = (base.primes[*eligible.last()? as usize].modulus as f64).ln();
        let mut s = ((ln_target / PRIME_SIZE.ln()).round() as usize).max(2);
        while ln_target / s as f64 > largest {
            s += 1;
        }
        let ln_prime = ln_target / s as f64;
        if ln_prime < (PRIME_FLOOR as f64).ln() {
            return None;
        }
        // The band around the prime size, widened until it can supply many
        // distinct choices of s − 1 primes.
        let mut band = Vec::new();
        for width in BAND_HALF_WIDTHS {
            band = eligible
                .iter()
                .copied()
                .filter(|&index| {
                    ((base.primes[index as usize].modulus as f64).ln() - ln_prime).abs() <= width
                })
                .collect();
            if band.len() >= BAND_PRIMES_PER_FACTOR * s {
                break;
            }
        }
        (band.len() > s).then_some(Self {
            s,
            ln_target,
            band,
            eligible,
        })
    }
}

/// Distinct leading coefficients of the shape, drawn reproducibly.
pub struct Families<'b> {
    kn: BigUint,
    base: &'b FactorBase,
    shape: Shape,
    rng: Jsf64,
    seen: HashSet<Vec<u32>>,
}

/// Draws [`Families::next`] makes before concluding the shape is exhausted.
/// Not measured; set by hand.
const DRAW_BUDGET: usize = 1_000;

/// Seed for the draws of `A`, fixed so a run reproduces. An arbitrary value;
/// any fixed seed would serve.
const FAMILY_SEED: u64 = 0x51_a5_c0_7e_1b_9d_42_33;

impl<'b> Families<'b> {
    /// Families for `kn` over `base`, from a fixed seed.
    #[must_use]
    pub fn new(kn: &BigUint, base: &'b FactorBase, shape: Shape) -> Self {
        Self {
            kn: kn.clone(),
            base,
            shape,
            rng: Jsf64::new(FAMILY_SEED),
            seen: HashSet::new(),
        }
    }

    fn modulus(&self, index: u32) -> u64 {
        self.base.primes[index as usize].modulus
    }

    /// One draw of `s` primes: `s − 1` from the band, and the last from the
    /// eligible primes closest to what the target leaves, admitted within
    /// `ln 2` of it in `f64` ([`Shape`]).
    fn draw(&mut self) -> Option<Vec<u32>> {
        let band = &self.shape.band;
        let mut chosen: Vec<u32> = Vec::with_capacity(self.shape.s);
        while chosen.len() < self.shape.s - 1 {
            let index = band[(self.rng.next_u64() % band.len() as u64) as usize];
            if !chosen.contains(&index) {
                chosen.push(index);
            }
        }
        let last = self.completing_prime(&chosen)?;
        chosen.push(last);
        chosen.sort_unstable();
        Some(chosen)
    }

    /// Nearest eligible prime not already chosen, within the existing
    /// logarithmic window. On either side of the target, distance grows
    /// monotonically, so only the first unused prime can win. Across both
    /// sides at most `chosen.len()` entries are skipped; membership checks
    /// still take linear time in that length.
    fn completing_prime(&self, chosen: &[u32]) -> Option<u32> {
        let left = self.shape.ln_target
            - chosen
                .iter()
                .map(|&index| (self.modulus(index) as f64).ln())
                .sum::<f64>();
        let eligible = &self.shape.eligible;
        let at = eligible.partition_point(|&index| (self.modulus(index) as f64).ln() < left);
        let below = eligible[..at]
            .iter()
            .rev()
            .copied()
            .find(|index| !chosen.contains(index));
        let above = eligible[at..]
            .iter()
            .copied()
            .find(|index| !chosen.contains(index));
        let last = [below, above].into_iter().flatten().min_by(|&x, &y| {
            let distance = |index| ((self.modulus(index) as f64).ln() - left).abs();
            distance(x).total_cmp(&distance(y))
        })?;
        if ((self.modulus(last) as f64).ln() - left).abs() > std::f64::consts::LN_2 {
            return None;
        }
        Some(last)
    }
}

impl Iterator for Families<'_> {
    type Item = Family;

    fn next(&mut self) -> Option<Family> {
        for _ in 0..DRAW_BUDGET {
            let Some(indices) = self.draw() else {
                continue;
            };
            if !self.seen.insert(indices.clone()) {
                continue;
            }
            let a = indices.iter().fold(BigUint::one(), |a, &index| {
                a.mul(&BigUint::from_u64(self.modulus(index)))
            });
            let mut h = Vec::with_capacity(indices.len());
            for &index in &indices {
                let progression = &self.base.primes[index as usize];
                let q = progression.modulus;
                let (cofactor, _) = a.div_rem_u64(q);
                let inverse = rump::modular::mod_inverse_u64(cofactor.rem_u64(q), q)?;
                let t = progression.roots()[0];
                h.push(cofactor.mul(&BigUint::from_u64(mul_mod(t, inverse, q))));
            }
            return Some(Family {
                kn: self.kn.clone(),
                a,
                a_factors: indices,
                h,
                prepared: OnceLock::new(),
            });
        }
        None
    }
}

/// Whether `a` is within a factor two of `√(2·kn)/M` to the logs' allowance
/// of [`Shape`], on the integers: `S = a²·M²` against `8·kn·e^{x}` above
/// and `kn·e^{−x}/2` below for `x = 2⁻¹⁹`, the exponentials taken outward
/// to their cubic terms, `1 + x + x²/2 + x³` and `1 − x + x²/2 − x³`, so
/// the check is outside the contract by under `2⁻⁵⁷` relative.
#[cfg(test)]
pub(crate) fn within_twice_the_target(a: &BigUint, kn: &BigUint, half_width: i64) -> bool {
    let power = |bits: usize| {
        let mut power = BigUint::one();
        power.shl_bits(bits);
        power
    };
    let product = a
        .square()
        .mul(&BigUint::from_u64(half_width as u64).square());
    // In units of 2⁻⁵⁷: e^{x} ≤ 2⁵⁷ + 2³⁸ + 2¹⁸ + 1, e^{−x} ≥ 2⁵⁷ − 2³⁸ + 2¹⁸ − 1.
    let upper = power(57)
        .add(&power(38))
        .add(&power(18))
        .add(&BigUint::one());
    let lower = power(57)
        .sub(&power(38))
        .add(&power(18))
        .sub(&BigUint::one());
    // 2⁵⁷·S ≤ 8·kn·e^{x}·2⁵⁷, and kn·e^{−x}·2⁵⁷ ≤ 2·S·2⁵⁷.
    let above = product.mul(&power(57)) <= kn.mul(&power(3)).mul(&upper);
    let below = kn.mul(&lower) <= product.mul(&power(58));
    above && below
}

/// Finite reals rounded to the nearest `i64`, dropping what does not fit.
fn as_positions(values: &[f64]) -> Vec<i64> {
    values
        .iter()
        .filter(|value| value.is_finite() && value.abs() < i64::MAX as f64)
        .map(|value| value.round() as i64)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qs::factor_base::{self, FactorBaseBuild};

    /// `kn` and its base, for a number with no factor in the base.
    fn setup(text: &str, bound: u64) -> (BigUint, Box<FactorBase>) {
        let n: BigUint = text.parse().expect("decimal digits");
        let multiplier = factor_base::choose_multiplier(&n, bound);
        let kn = n.mul(&BigUint::from_u64(multiplier));
        let FactorBaseBuild::Base(base) = factor_base::build(&n, multiplier, bound) else {
            panic!("no small factor expected in {text}");
        };
        (kn, base)
    }

    /// All five primes are eligible for kn = 1. Keeping the base small
    /// lets the reference scan every unused prime, without a search shortcut.
    fn nearest_prime_base() -> FactorBase {
        FactorBase {
            primes: [53, 59, 61, 67, 71]
                .into_iter()
                .map(|modulus| factor_base::Progression {
                    modulus,
                    log: crate::log2_round(modulus),
                    roots: [1, modulus - 1, 0, 0],
                    root_count: 2,
                })
                .collect(),
            powers: Vec::new(),
        }
    }

    /// Both neighbours of 56 are already in the prefix, but 61 still
    /// completes it within the allowed factor two. Rejecting the draw
    /// would miss that completion.
    #[test]
    fn selected_neighbours_do_not_hide_an_available_prime() {
        let base = nearest_prime_base();
        let shape = Shape {
            s: 3,
            ln_target: 53f64.ln() + 59f64.ln() + 56f64.ln(),
            band: (0..5).collect(),
            eligible: (0..5).collect(),
        };
        let families = Families::new(&BigUint::one(), &base, shape);
        assert_eq!(families.completing_prime(&[0, 1]), Some(2));
    }

    /// Compare every selected subset of five eligible primes with a full
    /// scan, including all-selected, either edge and targets outside the
    /// allowed logarithmic window. No random draw controls these cases.
    #[test]
    fn the_completing_prime_matches_a_full_scan() {
        let base = nearest_prime_base();
        for mask in 0u32..(1 << base.primes.len()) {
            let chosen: Vec<u32> = (0..base.primes.len() as u32)
                .filter(|index| mask & (1 << index) != 0)
                .collect();
            for target in [20f64, 53.0, 56.0, 60.0, 64.0, 71.0, 150.0] {
                let left = target.ln();
                let shape = Shape {
                    s: chosen.len() + 1,
                    ln_target: chosen
                        .iter()
                        .map(|&index| (base.primes[index as usize].modulus as f64).ln())
                        .sum::<f64>()
                        + left,
                    band: (0..5).collect(),
                    eligible: (0..5).collect(),
                };
                let distance =
                    |index: u32| ((base.primes[index as usize].modulus as f64).ln() - left).abs();
                let expected = (0..5)
                    .filter(|index| !chosen.contains(index))
                    .min_by(|&x, &y| distance(x).total_cmp(&distance(y)))
                    .filter(|&index| distance(index) <= std::f64::consts::LN_2);
                let families = Families::new(&BigUint::one(), &base, shape);
                assert_eq!(
                    families.completing_prime(&chosen),
                    expected,
                    "selected {chosen:?}, remaining target {target}"
                );
            }
        }
    }

    /// Every member of the first `count` families at the balanced target.
    fn members(kn: &BigUint, base: &FactorBase, half_width: i64, count: usize) -> Vec<Family> {
        let ln_target = (std::f64::consts::LN_2 + kn.ln_approx()) / 2.0 - (half_width as f64).ln();
        let shape = Shape::for_target(ln_target, base).expect("a shape");
        Families::new(kn, base, shape).take(count).collect()
    }

    /// The classical polynomial of `kn`.
    fn classical(kn: &BigUint) -> Polynomial {
        first(kn, &crate::qs::ceil_sqrt(kn))
    }

    /// Whether `g` has a zero in `[t − 1, t + 1]`: a sign change across the
    /// neighbours, or zero at one, exactly.
    fn zero_between_neighbours(polynomial: &Polynomial, t: i64) -> bool {
        let (left, left_negative) = polynomial.evaluate(t - 1);
        let (right, right_negative) = polynomial.evaluate(t + 1);
        left.is_zero() || right.is_zero() || left_negative != right_negative
    }

    /// Every position [`Polynomial::interior_minima`] returns below
    /// [`LOCATED_HALF_WIDTH`] has a zero of `g` between its neighbours, by
    /// the exact sign change: family members, whose zeros are near
    /// `±M/√2`, and classical polynomials with `b` either side of `2⁵²`,
    /// where `kn = (b − 1)² + j` puts the near zero in `(−1, 0]` and the
    /// far one near `−2b`, beyond the width or `i64` for the larger `b`.
    #[test]
    fn every_zero_lies_between_its_positions_neighbours() {
        let (kn, base) = setup("4717667566900257571873864135051292273115474120443", 35_000);
        let mut polynomials: Vec<Polynomial> = members(&kn, &base, 340_000, 3)
            .into_iter()
            .flat_map(Unit::members)
            .filter_map(|unit| unit.build(&base).map(|(polynomial, _)| polynomial))
            .collect();
        polynomials.push(classical(&kn));
        for (b, j) in [
            (24_462_182_607_311_697u64, 1u64),
            (24_462_182_607_311_697, 2),
            (24_462_182_607_311_697, 3),
            (17, 1),
            (72_057_594_037_927_937, 1),
        ] {
            let less = BigUint::from_u64(b - 1);
            polynomials.push(classical(&less.square().add(&BigUint::from_u64(j))));
        }
        assert!(polynomials.len() > 10, "{} polynomials", polynomials.len());
        for polynomial in &polynomials {
            let positions = polynomial.interior_minima();
            let classical = polynomial.a.is_one();
            if classical {
                assert!(
                    positions.iter().any(|t| (-1..=0).contains(t)),
                    "the near zero in (−1, 0] is not among {positions:?} for b = {}",
                    polynomial.b.to_str_radix(10)
                );
            } else {
                assert_eq!(positions.len(), 2, "two zeros near ±M/√2");
            }
            for &t in &positions {
                if t.abs() < LOCATED_HALF_WIDTH {
                    assert!(
                        zero_between_neighbours(polynomial, t),
                        "no zero between {} and {} for b = {}",
                        t - 1,
                        t + 1,
                        polynomial.b.to_str_radix(10)
                    );
                }
            }
        }
    }

    /// The positions a family prepares are one base's: a member built over
    /// a base of another shape is refused, not placed by the wrong roots.
    #[test]
    #[should_panic(expected = "a family prepared over one base is built over another")]
    fn a_family_prepared_over_one_base_is_not_built_over_another() {
        let text = "4717667566900257571873864135051292273115474120443";
        let (kn, base) = setup(text, 35_000);
        let (_, other) = setup(text, 20_000);
        let family = members(&kn, &base, 340_000, 1).remove(0);
        let mut units = Unit::members(family);
        let first = units.next().expect("a member");
        assert!(first.build(&base).is_some(), "built over its own base");
        let _ = first.build(&other);
    }

    #[test]
    fn polynomial_values_and_points_match_integer_arithmetic() {
        for (a, b, c) in [(0u64, 0u64, 0i64), (1, 1, -1), (17, 256, -1000)] {
            let polynomial = Polynomial {
                a: BigUint::from_u64(a),
                b: BigUint::from_u64(b),
                c: BigInt::from_i64(c),
                a_factors: Vec::new(),
            };
            let mut positions = vec![-65, -1, 0, 1, 65];
            if a <= 1 {
                positions.extend([i64::MIN, i64::MAX]);
            }
            for x in positions {
                let x = i128::from(x);
                let value = i128::from(a) * x * x + 2 * i128::from(b) * x + i128::from(c);
                assert_eq!(
                    polynomial.evaluate(x as i64),
                    (BigUint::from_u128(value.unsigned_abs()), value < 0)
                );
                let point = i128::from(a) * x + i128::from(b);
                let actual = polynomial.point(x as i64);
                assert_eq!(
                    actual.magnitude(),
                    &BigUint::from_u128(point.unsigned_abs())
                );
                assert_eq!(actual.sign() == rump::Sign::Negative, point < 0);
            }
        }
    }

    #[test]
    fn every_polynomial_satisfies_the_identity_it_is_built_on() {
        // (a·x + b)² − kn = a·g(x) exactly, a is the product of its primes, and
        // b is a square root of kn modulo a in [0, a).
        let (kn, base) = setup("4717667566900257571873864135051292273115474120443", 35_000);
        let shift = crate::qs::ceil_sqrt(&kn);
        let mut polynomials = vec![first(&kn, &shift)];
        for family in members(&kn, &base, 340_000, 6) {
            assert!(family.a_factors.len() >= 2);
            polynomials.extend(
                Unit::members(family)
                    .filter_map(|u| u.build(&base))
                    .map(|(p, _)| p),
            );
        }
        assert!(polynomials.len() > 6);
        for polynomial in &polynomials {
            let product = polynomial.a_factors.iter().fold(BigUint::one(), |a, &i| {
                a.mul(&BigUint::from_u64(base.primes[i as usize].modulus))
            });
            assert_eq!(product, polynomial.a);
            if !polynomial.a.is_one() {
                assert!(polynomial.b < polynomial.a);
                assert_eq!(
                    polynomial.b.square().rem(&polynomial.a),
                    kn.rem(&polynomial.a)
                );
            }
            for x in [-1_000_000i64, -7_919, -1, 0, 1, 7_919, 1_000_000] {
                let point = polynomial.point(x);
                let left = point.mul(&point).sub(&BigInt::from_biguint(kn.clone()));
                let (magnitude, negative) = polynomial.evaluate(x);
                let g = BigInt::from_biguint(magnitude);
                let g = if negative { g.negated() } else { g };
                let right = g.mul(&BigInt::from_biguint(polynomial.a.clone()));
                assert_eq!(left, right, "identity fails at x = {x}");
            }
        }
    }

    #[test]
    fn a_family_has_distinct_members_and_no_reflected_pair() {
        // 2^(s−1) members, no two with the same b, and none the reflection
        // −b (mod a) of another, which would sieve the same values.
        let (kn, base) = setup("4717667566900257571873864135051292273115474120443", 35_000);
        for family in members(&kn, &base, 340_000, 4) {
            let a = family.a.clone();
            let count = family.len();
            let mut bs = Vec::new();
            bs.extend(
                Unit::members(family)
                    .filter_map(|u| u.build(&base))
                    .map(|(p, _)| p.b),
            );
            assert_eq!(bs.len(), count);
            for (i, b) in bs.iter().enumerate() {
                let reflected = a.sub(b).rem(&a);
                for other in &bs[i + 1..] {
                    assert_ne!(b, other);
                    assert_ne!(&reflected, other);
                }
            }
        }
    }

    #[test]
    fn every_members_positions_are_the_direct_positions() {
        // Every updated root of every member against positions computed
        // directly, including primes dividing a and their powers.
        let (kn, base) = setup(
            "143131963258827271928190080418486591473214680597243287325999",
            20_000,
        );
        let mut members_checked = 0;
        for family in members(&kn, &base, 720_000, 5) {
            assert!(
                family.len() >= 4,
                "s = {} is too small to test updates",
                family.h.len()
            );
            for (polynomial, updated) in Unit::members(family).filter_map(|u| u.build(&base)) {
                let direct = polynomial.positions(&base);
                for (index, (u, d)) in updated.iter().zip(&direct).enumerate() {
                    let mut u = u.offsets().to_vec();
                    let mut d = d.offsets().to_vec();
                    u.sort_unstable();
                    d.sort_unstable();
                    assert_eq!(u, d, "progression {index}, b = {}", polynomial.b);
                }
                members_checked += 1;
            }
        }
        assert!(members_checked > 20);
    }

    #[test]
    fn the_positions_are_exactly_where_the_modulus_divides() {
        // A progression's positions name exactly the x where its modulus
        // divides g(x), over a full period, for the classical polynomial and
        // family members; a multiplier above one exercises the root t = 0, and
        // members exercise the linear root of a prime dividing a. Powers of a
        // prime dividing a are not sieved and are skipped.
        let cases = [
            "49650422165633017980590555563",
            "2653376516633118474876000170573281",
            "7737210821380255499",
        ];
        let (mut zero_roots, mut linear_roots) = (0, 0);
        for text in cases {
            let (kn, base) = setup(text, 1_000);
            let shift = crate::qs::ceil_sqrt(&kn);
            let mut polynomials = vec![first(&kn, &shift)];
            let shape = Shape::for_target(2.0 * 400f64.ln(), &base).expect("a shape");
            for family in Families::new(&kn, &base, shape).take(3) {
                polynomials.extend(
                    Unit::members(family)
                        .filter_map(|u| u.build(&base))
                        .map(|(p, _)| p),
                );
            }
            for polynomial in &polynomials {
                let positions = polynomial.positions(&base);
                for (index, (progression, places)) in
                    base.progressions().zip(&positions).enumerate()
                {
                    let modulus = progression.modulus;
                    let shares =
                        rump::number_theory::gcd_u64(polynomial.a.rem_u64(modulus), modulus) != 1;
                    if shares && index >= base.primes.len() {
                        continue;
                    }
                    if progression.roots() == [0] {
                        zero_roots += 1;
                    }
                    if shares {
                        linear_roots += 1;
                    }
                    let divisor = BigUint::from_u64(modulus);
                    for x in 0..modulus.min(4_096) as i64 {
                        let divides = polynomial.evaluate(x).0.rem(&divisor).is_zero();
                        let claimed = places.offsets().contains(&(x as u64 % modulus));
                        assert_eq!(divides, claimed, "{text}, modulus {modulus} at x = {x}");
                    }
                }
            }
        }
        assert!(zero_roots > 0, "no progression with t = 0 was checked");
        assert!(linear_roots > 0, "no prime dividing a was checked");
    }

    /// Every `a` drawn is within a factor two of `√(2·kn)/M` to the logs'
    /// allowance ([`Shape`]), on the integers, and none repeats. At the
    /// second number the draw reaches `a = 5989`, whose `a²·M²` passes
    /// `8·kn` by 56: the plain factor two fails there and the allowance
    /// holds.
    #[test]
    fn leading_coefficients_are_within_twice_their_target() {
        let boundary = BigUint::from_u64(5989);
        let mut boundary_reached = false;
        for (text, bound, half_width, count) in [
            (
                "143131963258827271928190080418486591473214680597243287325999",
                100_000u64,
                720_000i64,
                200usize,
            ),
            ("16140654449999993", 1_500, 60_000, 500),
        ] {
            let (kn, base) = setup(text, bound);
            let ln_target =
                (std::f64::consts::LN_2 + kn.ln_approx()) / 2.0 - (half_width as f64).ln();
            let shape = Shape::for_target(ln_target, &base).expect("a shape");
            let families: Vec<Family> = Families::new(&kn, &base, shape).take(count).collect();
            assert!(!families.is_empty(), "no families at {text}");
            let mut seen = HashSet::new();
            let mut eight_kn = kn.clone();
            eight_kn.shl_bits(3);
            for family in &families {
                assert!(
                    within_twice_the_target(&family.a, &kn, half_width),
                    "a = {} at {text}",
                    family.a.to_str_radix(10)
                );
                assert!(seen.insert(family.a_factors.clone()), "a repeated");
                if family.a == boundary {
                    let product = family
                        .a
                        .square()
                        .mul(&BigUint::from_u64(half_width as u64).square());
                    assert!(
                        product > eight_kn,
                        "a = 5989 is within the plain factor two"
                    );
                    boundary_reached = true;
                }
            }
        }
        assert!(boundary_reached, "the draw did not reach a = 5989");
    }

    #[test]
    fn the_family_keeps_the_values_small_where_one_polynomial_could_not() {
        // A member's worst value over [−M, M] against the classical
        // polynomial's over [−20M, 20M], the ground twenty polynomials cover.
        let (kn, base) = setup("4717667566900257571873864135051292273115474120443", 35_000);
        let shift = crate::qs::ceil_sqrt(&kn);
        let half_width = 1_000_000i64;
        let classical = first(&kn, &shift);
        let bits = |polynomial: &Polynomial, x: i64| polynomial.evaluate(x).0.bits();
        let classical_worst = bits(&classical, half_width * 20);
        for family in members(&kn, &base, half_width, 3) {
            for (member, _) in Unit::members(family).filter_map(|u| u.build(&base)) {
                let worst = [-half_width, -half_width / 2, 0, half_width / 2, half_width]
                    .into_iter()
                    .map(|x| bits(&member, x))
                    .max()
                    .expect("points");
                assert!(
                    worst + 4 < classical_worst,
                    "{worst} against {classical_worst}"
                );
            }
        }
    }
}
