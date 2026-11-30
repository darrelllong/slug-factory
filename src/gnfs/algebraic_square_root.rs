//! The two square roots, and the congruence they produce.
//!
//! A dependency gives a set `S` of pairs with `∏_S(a − bm)` a square in `ℤ`
//! and `∏_S(a − bα)` a square `γ²` in the number field. With `φ: α ↦ m`,
//!
//! ```text
//! u² = φ(γ)² = ∏ φ(a − bα) ≡ ∏(a − bm) = v²   (mod n)
//! ```
//!
//! and `gcd(u − v, n)` may split `n` (Pomerance, *A tale of two sieves*,
//! Notices of the AMS 43 (1996), 1473–1485). The rational root `v` is the
//! integer square root of `∏ G(a, b)`, the product by a tree and the root
//! by rump's recursion; a remainder says the dependency is no square. The
//! algebraic root `u` is the hard part.
//!
//! # Getting into `ℤ[α]`
//!
//! `γ` need not lie in `ℤ[α]`, but `f'(α)·O_K ⊆ ℤ[α]`, so
//!
//! ```text
//! δ = f'(α)² · ∏(a − bα)
//! ```
//!
//! is a square in `ℤ[α]` with root `β = f'(α)γ`, and
//! `φ(γ) = β(m) · f'(m)⁻¹ (mod n)` (Buhler, Lenstra & Pomerance, *Factoring
//! integers with the number field sieve*, in A. K. Lenstra & H. W. Lenstra
//! Jr. (eds.), *The development of the number field sieve*, LNM 1554,
//! Springer, 1993, 50–94).
//!
//! # Taking the root
//!
//! `δ` is computed exactly, but its coefficients run to millions of bits.
//! The root is taken modulo a prime `q` with `f` irreducible modulo `q`, so
//! that `𝔽_q[x]/(f) ≅ 𝔽_{q^d}` is a field, and lifted by Newton's iteration,
//! doubling the precision each step, `β ← β − (β² − δ)·u` with `u ≈ (2β)⁻¹`
//! ([`HenselSquareRoot`]), until the symmetric lift squares back to `δ`:
//! the direct approach of E. Thomé, *Square root algorithms for the number
//! field sieve*, WAIFI 2012, LNCS 7369, Springer, 2012, 208–224. His CRT
//! approach, after Couveignes (*Computing a square root for the number field
//! sieve*, LNM 1554, Springer, 1993, 95–102), costs more here, in the
//! norm's product tree, the remainder tree over the lanes' moduli and the
//! reconstruction.
//!
//! The field root is `δ^{(q^d+1)/4}` where `q^d ≡ 3 (mod 4)` (Cohen, GTM
//! 138, Algorithm 1.5.1), and otherwise Tonelli–Shanks (Tonelli, *Bemerkung
//! über die Auflösung quadratischer Congruenzen*, Göttinger Nachrichten,
//! 1891, 344–346; Shanks, *Five number-theoretic algorithms*, Proc. 2nd
//! Manitoba Conf. Numerical Math., 1972, 51–70), which is
//! [`rump::polynomial::PolyMod::sqrt_in_field`].
//!
//! Every candidate is accepted only if `β² = δ` exactly in `ℤ[α]`, so a
//! modulus still too small fails the check rather than giving a wrong `β`.
//! Past [`lift_target_bits`] a failing check is a verdict and the dependency
//! is declined. `β` and `−β` are both roots; either serves, since the
//! caller takes a gcd on both.
//!
//! # Non-monic pairs
//!
//! For `f` with leading coefficient `c = f_d` the root `α` is not an
//! algebraic integer; `ω = c·α` is, with minimal polynomial
//! `f̂ = c^{d−1} f(x/c)` ([`PolynomialPair::monic_algebraic`]), and every
//! `a − bα` is `(c·a − b·ω)/c`. So the square is formed in `ℤ[ω]`:
//!
//! ```text
//! δ = f̂'(ω)² · ∏_S (c·a − b·ω) = f̂'(ω)² · c^{|S|} · ∏_S (a − bα)
//! ```
//!
//! which is a square whenever `∏(a − bα)` is and `|S|` is even, as the
//! matrix's count column guarantees
//! ([`super::factor_bases::PREFIX_COLUMNS`]). Its root
//! `β = f̂'(ω)·c^{|S|/2}·γ` lies in `ℤ[ω]` by the same argument, and its norm
//! picks up `c^{(d−1)|S|/2}`, since `N(c·a − b·ω) = c^{d−1}·F(a, b)`.
//!
//! On the rational side `G(a, b) = g₁a + g₀b = g₁·(a − bm)`, so
//! `∏ G = g₁^{|S|} ∏(a − bm)`. Sending `ω ↦ c·m`:
//!
//! ```text
//! φ(β)² = f̂'(cm)² · c^{|S|} · ∏(a − bm) ≡ f̂'(cm)² · (c/g₁)^{|S|} · v²   (mod n)
//! ```
//!
//! with `v² = ∏ G(a, b)`, so the congruence pairs `β(cm)` with
//! `f̂'(cm) · (c/g₁)^{|S|/2} · v`. For a monic pair this is the classical
//! `u = β(m)·f'(m)⁻¹` against `v`.

use rump::{BigInt, BigUint, Sign};

use rump::modular::{mod_inverse, mod_pow};
use rump::number_theory::product;

use super::polynomial_pair::PolynomialPair;
use crate::Parallelism;
use rump::polynomial::{HenselSquareRoot, PolyMod, PolyZ};

/// Primes [`lifting_primes`] scans past its last find before it gives up:
/// candidates tested a gap, the count starting again at each find. Set by
/// hand.
const LIFTING_PRIME_SCAN: usize = 4_096;

/// [`lifting_primes`] tries the odd numbers past this one, well above the
/// factor bases so the lift converges in few steps. Set by hand; no
/// measurement is recorded.
const LIFTING_PRIME_START: u64 = 1_000_003;

/// The congruence a dependency produced, ready for a gcd.
pub struct Congruence {
    /// `u`, the image of the algebraic square root modulo `n`.
    pub algebraic: BigUint,
    /// `v`, the rational square root modulo `n`.
    pub rational: BigUint,
}

/// What a dependency came to.
pub enum Outcome {
    /// Its congruence, ready for a gcd.
    Congruence(Congruence),
    /// A factor of `n` found early, as the gcd of `n` with `f̂'(c·m)` or
    /// `g₁`.
    Factor(BigUint),
    /// No congruence, and why.
    Declined(Declined),
}

/// Why a dependency gave no congruence: what was proved and what was not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Declined {
    /// The caller has its answer from another dependency.
    CalledOff,
    /// An odd count of pairs, which the protocol's count column never
    /// gives; refused by the rule, square or not.
    OddCount,
    /// `f̂'(c·m)` or `g₁` is zero modulo `n` and shares no proper factor
    /// with it.
    NoInverse,
    /// Proved no square: the rational product has no integer square root,
    /// or `δ`'s image at a lifting prime is a non-residue, or the lift
    /// passed [`lift_target_bits`] with no level squaring back.
    NotASquare,
    /// No prime of the scan keeps `f` irreducible with `δ` not vanishing;
    /// nothing was proved.
    NoLiftingPrime,
}

impl std::fmt::Display for Declined {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::CalledOff => "called off",
            Self::OddCount => "an odd count of pairs",
            Self::NoInverse => "f'(c·m) or g₁ is zero modulo n",
            Self::NotASquare => "not a square",
            Self::NoLiftingPrime => "no lifting prime",
        })
    }
}

/// Builds the congruence for one dependency: its congruence, a factor of
/// `n` found early, or why it is declined, a proof told from a budget
/// ([`Declined`]).
///
/// `called_off` is asked on entry, between the costly steps, at each
/// candidate of the lifting-prime scan and before each lift level, and
/// once it answers yes the dependency is dropped: the caller has its
/// answer from another.
///
/// `n` is the number `pair` was built for, checked: the pair's root means
/// nothing modulo another number, and a congruence taken modulo one would
/// not hold. `pairs` are relations as the collector keeps them, `b`
/// positive, so `a − bα` is formed by negating `b`, and a negative `b`
/// would be a relation with the opposite sign.
///
/// # Panics
///
/// `pair` was not built for `n`.
pub fn congruence(
    pair: &PolynomialPair,
    n: &BigUint,
    pairs: &[(i128, i128)],
    workers: Parallelism,
    called_off: &dyn Fn() -> bool,
) -> Outcome {
    assert!(
        pair.holds_for(n),
        "the pair was built for another number than {n}"
    );
    if called_off() {
        return Outcome::Declined(Declined::CalledOff);
    }
    // The count column makes every dependency of the matrix even, a rule
    // the protocol imposes uniformly so that the rational side's sign and
    // the leading coefficient's power come out squared; it is sufficient
    // for what it is used for and not necessary for a square, which an odd
    // count from elsewhere could still be. Such a one is refused here, not
    // tested.
    if !pairs.len().is_multiple_of(2) {
        return Outcome::Declined(Declined::OddCount);
    }
    let f = pair.monic_algebraic();
    let derivative = f.derivative();
    let leading = pair.leading_coefficient();
    // ω ↦ c·m: the image of the scaled root.
    let scaled_root = BigInt::from_biguint(pair.root().clone())
        .mul(&leading)
        .rem_euclid(n);

    // f̂'(c·m) must be invertible modulo n; if not, its gcd may be a factor.
    let slope = derivative
        .evaluate(&BigInt::from_biguint(scaled_root.clone()))
        .rem_euclid(n);
    let shared = rump::number_theory::gcd(&slope, n);
    if !shared.is_one() {
        if shared < *n {
            return Outcome::Factor(shared);
        }
        return Outcome::Declined(Declined::NoInverse);
    }

    // The rational root first: it is the cheaper, and a dependency that is
    // no square fails here before the algebraic work.
    let Some(rational) = rational_root(pair, n, pairs) else {
        return Outcome::Declined(Declined::NotASquare);
    };
    // The rational half carries the corrections: f̂'(cm) · (c/g₁)^{|S|/2}.
    let g1 = pair.rational_leading_coefficient().rem_euclid(n);
    let Some(g1_inverse) = mod_inverse(&g1, n) else {
        let shared = rump::number_theory::gcd(&g1, n);
        if shared > BigUint::one() && shared < *n {
            return Outcome::Factor(shared);
        }
        return Outcome::Declined(Declined::NoInverse);
    };
    let ratio = BigUint::mod_mul(&leading.rem_euclid(n), &g1_inverse, n);
    let half = BigUint::from_u64((pairs.len() / 2) as u64);
    let correction = BigUint::mod_mul(&slope, &mod_pow(&ratio, &half, n), n);
    let rational = BigUint::mod_mul(&rational, &correction, n);

    if called_off() {
        return Outcome::Declined(Declined::CalledOff);
    }
    let delta = algebraic_product(f, &derivative, &leading, pairs);
    if called_off() {
        return Outcome::Declined(Declined::CalledOff);
    }
    let beta = match algebraic_root(f, &delta, workers.count(), called_off) {
        Ok(beta) => beta,
        Err(declined) => return Outcome::Declined(declined),
    };

    // u = β(c·m) (mod n).
    let algebraic = beta
        .evaluate(&BigInt::from_biguint(scaled_root))
        .rem_euclid(n);

    Outcome::Congruence(Congruence {
        algebraic,
        rational,
    })
}

/// `v = √(∏ G(a, b)) (mod n)`: the product of the rational values over the
/// pairs by a tree, its integer square root with remainder, and the root
/// reduced. `None` when the product is no square — a remainder, or an odd
/// count of negative values — which is no dependency.
///
/// The product is a gigabit at 155 digits and the root a few multiplications
/// of its width (rump, PERFORMANCE.md, "The square root by recursion");
/// the alternative, the halved exponent vector, needs every relation's
/// factorization, which is the harvest read again.
fn rational_root(pair: &PolynomialPair, n: &BigUint, pairs: &[(i128, i128)]) -> Option<BigUint> {
    let g = pair.rational().coefficients();
    let (g0, g1) = (&g[0], &g[1]);
    let mut negatives = 0usize;
    let magnitudes: Vec<BigUint> = pairs
        .iter()
        .map(|&(a, b)| {
            let value = BigInt::from_i128(a)
                .mul(g1)
                .add(&BigInt::from_i128(b).mul(g0));
            if value.sign() == Sign::Negative {
                negatives += 1;
            }
            value.magnitude().clone()
        })
        .collect();
    if !negatives.is_multiple_of(2) {
        return None;
    }
    let product = product(&magnitudes);
    drop(magnitudes);
    let (root, remainder) = product.sqrt_rem();
    drop(product);
    if !remainder.is_zero() {
        return None;
    }
    Some(root.rem(n))
}

/// The primes a candidate's square is first checked against `δ` modulo,
/// `2⁶¹ − 1` and `2⁶² − 57`, the largest primes under `2⁶¹` and `2⁶²`: in
/// time linear in its size, a candidate that is no root is rejected unless
/// both divide every coefficient of `β² − δ`. Two fixed primes certify
/// nothing, since a difference can be their multiple, so every candidate
/// they pass is also squared over `ℤ`: a candidate is returned only once its
/// square equals `δ` in `ℤ[x]/(f)`.
const CHECK_PRIMES: [u64; 2] = [(1 << 61) - 1, (1 << 62) - 57];

/// Whether `candidate² ≡ δ (mod f)` modulo each of [`CHECK_PRIMES`]; `f`
/// monic and `δ` reduced by it.
fn squares_to(f: &PolyZ, candidate: &PolyZ, delta: &PolyZ) -> bool {
    let degree = f.degree().expect("f is non-zero");
    CHECK_PRIMES.iter().all(|&prime| {
        let residue = |value: &BigInt| -> u64 {
            let (_, low) = value.magnitude().div_rem_u64(prime);
            if value.sign() == Sign::Negative && low != 0 {
                prime - low
            } else {
                low
            }
        };
        let reduce =
            |poly: &PolyZ| -> Vec<u64> { poly.coefficients().iter().map(residue).collect() };
        let times = |a: u64, b: u64| (u128::from(a) * u128::from(b) % u128::from(prime)) as u64;
        let (root, modulus) = (reduce(candidate), reduce(f));
        let mut square = vec![0u64; (2 * root.len()).max(degree)];
        for (i, &a) in root.iter().enumerate() {
            for (j, &b) in root.iter().enumerate() {
                square[i + j] = (square[i + j] + times(a, b)) % prime;
            }
        }
        // By the monic f, from the top: x^k = −(the rest of f)·x^(k−d).
        for top in (degree..square.len()).rev() {
            let lead = square[top];
            square[top] = 0;
            for (k, &c) in modulus[..degree].iter().enumerate() {
                let at = top - degree + k;
                square[at] = (square[at] + prime - times(lead, c)) % prime;
            }
        }
        let mut target = reduce(delta);
        target.resize(degree, 0);
        square[..degree] == target[..]
    })
}

/// `δ = f̂'(ω)² · ∏(c·a − b·ω)`, exactly, reduced modulo `f̂`.
fn algebraic_product(
    f: &PolyZ,
    derivative: &PolyZ,
    leading: &BigInt,
    pairs: &[(i128, i128)],
) -> PolyZ {
    // A product tree: a fold is quadratic in the number of terms, while
    // pairing keeps operands balanced for fast multiplication. `f` is monic,
    // so reducing at every level is a ring homomorphism and holds each
    // intermediate below degree `d`.
    let mut factors: Vec<PolyZ> = pairs
        .iter()
        .map(|&(a, b)| {
            // c·a − b·ω, as a polynomial in ω.
            PolyZ::new(vec![
                BigInt::from_i128(a).mul(leading),
                BigInt::from_parts(
                    if b > 0 {
                        Sign::Negative
                    } else {
                        Sign::Positive
                    },
                    BigUint::from_u128(b.unsigned_abs()),
                ),
            ])
        })
        .collect();
    factors.push(derivative.mul(derivative));
    PolyZ::product_mod_monic(&factors, f)
}

/// A `β ∈ ℤ[α]` with `β² = δ` by the direct lift, or why not. The first
/// usable prime gives a verdict, a square or none. `workers` is the thread
/// budget for the lift's coefficient products.
fn algebraic_root(
    f: &PolyZ,
    delta: &PolyZ,
    workers: usize,
    called_off: &dyn Fn() -> bool,
) -> Result<PolyZ, Declined> {
    let degree = f.degree().expect("f is non-zero");
    let reduced;
    let delta = if delta.degree().is_some_and(|height| height >= degree) {
        reduced = delta.rem_monic(f);
        &reduced
    } else {
        delta
    };
    if delta.is_zero() {
        return Ok(PolyZ::zero());
    }

    // A prime where δ vanishes says nothing and does not count as a try;
    // only the finitely many dividing δ's content can, at most the bits of
    // the content, each passed over with the scan's gap limit renewed.
    let prime = lifting_primes(f, degree, called_off).find(|prime| {
        !PolyMod::from_poly_z(delta, prime)
            .rem(&PolyMod::from_poly_z(f, prime))
            .is_zero()
    });
    if called_off() {
        return Err(Declined::CalledOff);
    }
    let prime = prime.ok_or(Declined::NoLiftingPrime)?;
    lift_root(f, delta, &prime, workers, called_off)
}

/// Primes `q` for which `f` stays irreducible, so that `𝔽_q[x]/(f)` is a
/// field and a square root can be taken in it, by rump's
/// `PolyMod::sqrt_in_field`: the exponent shortcut where `q^d ≡ 3 (mod 4)`
/// and Tonelli–Shanks otherwise.
///
/// Such primes have density `1/d` when `f`'s Galois group is the full
/// symmetric group (Chebotarev), and there are none when the group holds no
/// `d`-cycle: `x⁴ + 1` is reducible modulo every prime. So the search ends
/// after [`LIFTING_PRIME_SCAN`] primes without a find. Both residues mod 4
/// are admitted: at odd degree a discriminant that is minus a square puts
/// every usable prime at `1 (mod 4)`, since `f` irreducible modulo `p` makes
/// the discriminant's Legendre symbol `(−1)^{d−1}`, which at odd `d` is 1
/// and so asks `−1` to be a square; at even degree it does not, `x² + 1`
/// with discriminant `−4` being irreducible at every `p ≡ 3 (mod 4)`.
/// The limit is per gap: it is renewed at each prime found, so a scan
/// that keeps finding goes on. `called_off` is asked at each candidate,
/// and the scan ends with it; the caller tells that end from a dry one.
fn lifting_primes<'a>(
    f: &'a PolyZ,
    degree: usize,
    called_off: &'a dyn Fn() -> bool,
) -> impl Iterator<Item = BigUint> + 'a {
    let mut candidate = LIFTING_PRIME_START;
    let mut since_found = 0usize;
    std::iter::from_fn(move || {
        while since_found < LIFTING_PRIME_SCAN && !called_off() {
            candidate += 2;
            if !rump::number_theory::is_prime_u64(candidate) {
                continue;
            }
            since_found += 1;
            let modulus = BigUint::from_u64(candidate);
            let reduced = PolyMod::from_poly_z(f, &modulus);
            if reduced.degree() == Some(degree) && reduced.is_irreducible() {
                since_found = 0;
                return Some(modulus);
            }
        }
        None
    })
}

/// Newton-lifts a square root of `delta` from `𝔽_q[x]/(f)` until it checks out
/// over `ℤ`, or says why not.
///
/// The lift is rump's [`HenselSquareRoot`]; this decides when to stop. From
/// the expected height, half of `δ`'s, each level's symmetric lift is
/// squared back over `ℤ`, and the first that matches `δ` is the root. A
/// taller `β` is reached by further levels, until past [`lift_target_bits`]
/// a failing check is a verdict, [`Declined::NotASquare`], as a
/// non-residue in the field is. The modulus grows at every level, so the
/// finite target ends the lift. `called_off` is asked before each level.
///
/// What a check holds, beside the lift's own state (`δ`, the levels, the
/// root and its inverse, rump's `HenselSquareRoot`): the candidate, `d`
/// coefficients of the modulus's width `w`, doubled a level, and its square
/// before reduction, `2d − 1` coefficients of at most `2w + ⌈log₂ d⌉` bits
/// each, a sum of at most `d` products; at most
/// `d·w + (2d − 1)(2w + ⌈log₂ d⌉)` bits of payload for those two, with
/// limbs, headers, the reduction's and the comparison's storage and rump's
/// product workspace beside them. The check's cost is the squaring, one
/// polynomial product at width `w`; the level's lift is rump's and its own.
fn lift_root(
    f: &PolyZ,
    delta: &PolyZ,
    prime: &BigUint,
    workers: usize,
    called_off: &dyn Fn() -> bool,
) -> Result<PolyZ, Declined> {
    let field = PolyMod::from_poly_z(f, prime);
    let residue = PolyMod::from_poly_z(delta, prime).rem(&field);
    if residue.is_zero() {
        // The caller passes such primes over; nothing is proved here.
        return Err(Declined::NoLiftingPrime);
    }

    // Rump's root in the field, Euler's criterion first and the root
    // squared back: a non-residue proves δ no square, a square's image
    // being a square. The lift checks β² ≡ δ over ℤ again, which is its
    // own verdict.
    let degree = f.degree().expect("non-zero");
    let Some(beta) = residue.sqrt_in_field(&field, degree) else {
        return Err(Declined::NotASquare);
    };
    let expected = coefficient_height_bits(delta) / 2 + 1;
    // Rump refuses a start whose root does not square to δ in the field,
    // which the root just taken does, or whose 2β is zero, which a
    // non-zero residue's is not: neither happens, and would be a bug, not
    // a verdict on δ.
    let lift = HenselSquareRoot::in_field(f, delta, &beta)
        .expect("a nonzero root in an odd field starts a Hensel lift");
    let mut lift = lift.with_workers(workers).with_precision_hint(expected);

    let target = lift_target_bits(f, delta);
    loop {
        if called_off() {
            return Err(Declined::CalledOff);
        }
        // Levels below the expected height are not checked: squaring back is
        // costly, and a shorter root is still found at the first level
        // checked. The target exceeds the expected height, so no verdict is
        // given unchecked.
        if lift.modulus().bits() >= expected {
            #[cfg(test)]
            CHECKED_WIDTHS.with(|widths| widths.borrow_mut().push(lift.modulus().bits()));
            let candidate = lift.symmetric_lift();
            let exact = squares_to(f, &candidate, delta)
                && candidate.mul(&candidate).rem_monic(f) == *delta;
            if exact {
                return Ok(candidate);
            }
            if lift.modulus().bits() > target {
                return Err(Declined::NotASquare);
            }
        }

        let previous_bits = lift.modulus().bits();
        lift.double();
        assert!(lift.modulus().bits() > previous_bits, "the lift advances");
    }
}

#[cfg(test)]
thread_local! {
    /// The widths at which [`lift_root`] squared a lift back over `ℤ` on this
    /// thread, for tests.
    static CHECKED_WIDTHS: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// How wide the modulus must get before a failing check is a verdict.
///
/// Once the modulus passes `2·H(β)` the symmetric lift is `β`, so past a
/// bound on that width a failing check settles that `δ` has no square root.
/// The bound needs `f` as well as `δ`: with cancellation `H(δ)` stays small
/// while `H(β)` grows without limit, as a family in the tests shows.
///
/// For monic squarefree `f` of degree `d`, `β` and `δ` below degree `d`,
/// and `R = 1 + max_{i<d} |f_i|`:
///
/// - every root `αᵢ` of `f` has `|αᵢ| ≤ R` (Cauchy's bound; Knuth, *The Art
///   of Computer Programming* vol. 2, 3rd ed., §4.6.2);
/// - `β(αᵢ)² = δ(αᵢ)`, so `|β(αᵢ)| ≤ √(d·H(δ)·R^{d−1})`;
/// - `β`'s coefficients are the inverse Vandermonde matrix of the roots
///   applied to those values. Its determinant has magnitude `√|disc f|`,
///   at least one since the discriminant is a non-zero integer, and each
///   cofactor is at most `(d−1)!·R^{d(d−1)/2}`, so every coefficient is at
///   most `d!·R^{d(d−1)/2}` times the largest value.
///
/// Together, `H(β)² ≤ J = (d!)²·d·H(δ)·R^{d²−1}`. The target is computed
/// from bit lengths alone, `bits(xy) ≤ bits(x) + bits(y)`, and is the width
/// past which the modulus exceeds `2·√J`.
///
/// A successful lift stops at the first level that squares back to `δ`; the
/// target only marks where a failing check becomes a verdict.
fn lift_target_bits(f: &PolyZ, delta: &PolyZ) -> usize {
    let degree = f.degree().expect("f is non-zero");
    let bits_of = |value: usize| (usize::BITS - value.leading_zeros()) as usize;
    let root_bound_bits = f.coefficients()[..degree]
        .iter()
        .map(|coefficient| coefficient.magnitude().clone())
        .max()
        .unwrap_or_else(BigUint::zero)
        .add(&BigUint::one())
        .bits();
    // bits(d!) is at most the sum of bits(k), which cannot overflow where d!
    // itself would.
    let factorial_bits: usize = (2..=degree).map(bits_of).sum();
    let j_bits = 2 * factorial_bits
        + bits_of(degree)
        + coefficient_height_bits(delta)
        + (degree * degree).saturating_sub(1) * root_bound_bits;
    j_bits.div_ceil(2) + 1
}

fn coefficient_height_bits(value: &PolyZ) -> usize {
    value
        .coefficients()
        .iter()
        .map(|value| value.magnitude().clone())
        .max()
        .unwrap_or_else(BigUint::one)
        .bits()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rump::number_theory::legendre;

    #[test]
    fn the_square_is_checked_as_squaring_would() {
        assert!(CHECK_PRIMES
            .iter()
            .all(|&p| rump::number_theory::is_prime_u64(p)));
        // x^5 + 3x^2 − 7x + 11, monic, and a root of wide, signed coefficients.
        let f = PolyZ::new(
            [11i64, -7, 3, 0, 0, 1]
                .iter()
                .map(|&c| BigInt::from_i64(c))
                .collect(),
        );
        let wide = |seed: u64| {
            let mut value = BigInt::from_i64(1);
            for k in 0..40 {
                value = value.mul(&BigInt::from_i64((seed * 7_919 + k) as i64 - 99_991));
            }
            value
        };
        let root = PolyZ::new((0..5).map(|k| wide(k + 1)).collect());
        let delta = root.mul(&root).rem_monic(&f);
        assert!(squares_to(&f, &root, &delta));
        let negated = PolyZ::new(
            root.coefficients()
                .iter()
                .map(|c| BigInt::zero().sub(c))
                .collect(),
        );
        assert!(squares_to(&f, &negated, &delta), "−β squares to δ too");
        for k in 0..5 {
            let mut off = root.coefficients().to_vec();
            off[k] = off[k].add(&BigInt::from_i64(1));
            assert!(
                !squares_to(&f, &PolyZ::new(off), &delta),
                "coefficient {k} off by one"
            );
        }
    }
    /// Nobody calls these roots off.
    fn never() -> bool {
        false
    }

    fn poly(coefficients: &[i64]) -> PolyZ {
        PolyZ::from_i64_slice(coefficients)
    }

    #[test]
    fn the_product_negates_a_minimum_coordinate_exactly() {
        let f = poly(&[1, 0, 1]);
        let one = poly(&[1]);
        let expected = PolyZ::new(vec![
            BigInt::one(),
            BigInt::from_i128(i128::MAX).add(&BigInt::one()),
        ]);
        assert_eq!(
            algebraic_product(&f, &one, &BigInt::one(), &[(1, i128::MIN)]),
            expected
        );
    }

    #[test]
    fn a_noninvertible_derivative_yields_only_a_proper_factor() {
        let n = BigUint::from_u64(15);
        // x² + 5 at 5 has derivative 10; x² + 15 at 0 has derivative 0.
        for (constant, root, factor) in [(5, 5, Some(5)), (15, 0, None)] {
            let pair = PolynomialPair::new(poly(&[constant, 0, 1]), poly(&[-root, 1]), &n, None)
                .expect("the polynomials share a root modulo 15");
            match congruence(&pair, &n, &[], Parallelism::Available, &never) {
                Outcome::Factor(found) => assert_eq!(Some(found.to_u64().unwrap()), factor),
                Outcome::Declined(Declined::NoInverse) => assert_eq!(factor, None),
                _ => panic!("a noninvertible derivative must factor or decline"),
            }
        }
    }

    #[test]
    fn a_root_called_off_is_not_taken() {
        // Squares the lift finds when left alone, quartic and cubic.
        let always = || true;
        let quartic = poly(&[2, 2, 0, 0, 1]);
        let beta = poly(&[1, 2, 3, 4]);
        let delta = beta.mul(&beta).rem_monic(&quartic);
        assert!(algebraic_root(&quartic, &delta, 1, &never).is_ok());
        assert_eq!(
            algebraic_root(&quartic, &delta, 1, &always),
            Err(Declined::CalledOff)
        );

        let cubic = poly(&[-7, 3, 0, 1]);
        let beta = poly(&[1, 2, 3]);
        let delta = beta.mul(&beta).rem_monic(&cubic);
        assert!(algebraic_root(&cubic, &delta, 1, &never).is_ok());
        assert_eq!(
            algebraic_root(&cubic, &delta, 1, &always),
            Err(Declined::CalledOff)
        );
    }

    /// What is declined says what was proved: `α` over `x³ + 3x − 7` is no
    /// square, its norm 7 being none, and the lift says so at its first
    /// prime, by the non-residue or by the target; a field with no lifting
    /// prime, `x⁴ + 1`, says that and proves nothing.
    #[test]
    fn a_declined_root_says_what_was_proved() {
        let f = poly(&[-7, 3, 0, 1]);
        let alpha = poly(&[0, 1]);
        let (field, delta) = (f.clone(), alpha.clone());
        assert_eq!(
            within(120, move || algebraic_root(&field, &delta, 1, &never)),
            Err(Declined::NotASquare)
        );
        let g = poly(&[1, 0, 0, 0, 1]);
        let (field, delta) = (g.clone(), poly(&[2, 1]));
        assert_eq!(
            within(120, move || algebraic_root(&field, &delta, 1, &never)),
            Err(Declined::NoLiftingPrime)
        );
    }

    #[test]
    fn the_algebraic_root_inverts_squaring() {
        // δ = β² by construction; the recovered root must be ±β.
        let f = poly(&[-7, 3, 0, 1]); // x³ + 3x − 7, irreducible
        for coefficients in [
            &[1i64, 2, 3][..],
            &[-5, 11, 2],
            &[1_000, -7, 13],
            &[123_456, 789, -1_011],
        ] {
            let beta = poly(coefficients);
            let delta = beta.mul(&beta).rem_monic(&f);
            let (field, square) = (f.clone(), delta.clone());
            let root = within(120, move || algebraic_root(&field, &square, 1, &never))
                .expect("δ is a square by construction");
            assert_eq!(
                root.mul(&root).rem_monic(&f),
                delta,
                "recovered root does not square back for {coefficients:?}"
            );
            assert!(
                root == beta || root == beta.negated(),
                "recovered root is neither β nor −β for {coefficients:?}"
            );
        }
    }

    #[test]
    fn the_algebraic_root_survives_large_coefficients() {
        // Coefficients far wider than one prime, so the lift must run.
        let f = poly(&[-7, 3, 0, 1]);
        let huge: BigInt = "123456789012345678901234567890123456789"
            .parse()
            .expect("digits");
        let beta = PolyZ::new(vec![
            huge.clone(),
            huge.negated().add(&BigInt::from_i64(17)),
            BigInt::from_i64(-99),
        ]);
        let delta = beta.mul(&beta).rem_monic(&f);
        let (field, square) = (f.clone(), delta.clone());
        let root = within(120, move || algebraic_root(&field, &square, 1, &never))
            .expect("square by construction");
        assert_eq!(root.mul(&root).rem_monic(&f), delta);
        assert!(root == beta || root == beta.negated());
    }

    #[test]
    fn a_non_square_is_refused() {
        // δ = 2 has no root in this cubic number field, but is a square
        // in 𝔽_{q³} when it is one in 𝔽_q. Choose such a prime so the
        // refusal must come from the height bound, not the field gate.
        let f = poly(&[-7, 3, 0, 1]);
        let delta = poly(&[2, 0, 0]);
        let target = lift_target_bits(&f, &delta);
        let prime = lifting_primes(&f, 3, &never)
            .take(8)
            .find(|prime| legendre(&BigUint::from_u64(2), prime) == Some(1))
            .expect("a field in which 2 is a square");
        let (root, widths) = within(120, move || {
            CHECKED_WIDTHS.with(|widths| widths.borrow_mut().clear());
            let root = lift_root(&f, &delta, &prime, 1, &never);
            (root, CHECKED_WIDTHS.with(|widths| widths.borrow().clone()))
        });
        assert_eq!(root, Err(Declined::NotASquare));
        assert!(widths.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(
            widths.iter().filter(|&&bits| bits > target).count(),
            1,
            "one final check past the bound: {widths:?} against {target}"
        );
    }

    #[test]
    fn the_field_gate_rejects_a_non_residue_directly() {
        // At primes where δ is a non-residue in 𝔽_{q³}, lift_root declines.
        let f = poly(&[-7, 3, 0, 1]);
        let delta = poly(&[2, 0, 0]);
        let mut gate_rejections = 0;
        for prime in lifting_primes(&f, 3, &never).take(8) {
            if legendre(&BigUint::from_u64(2), &prime) == Some(-1) {
                assert_eq!(
                    lift_root(&f, &delta, &prime, 1, &never),
                    Err(Declined::NotASquare),
                    "a non-residue was accepted at {prime}"
                );
                gate_rejections += 1;
            }
        }
        assert!(gate_rejections > 0, "no non-residue prime found to test");
    }

    #[test]
    fn a_root_the_check_primes_pass_is_not_taken_without_squaring_it() {
        // t a multiple of both check primes: a wrong root agrees with `δ`
        // modulo both, and only squaring over ℤ tells it from `β`.
        let m = BigInt::from_biguint(BigUint::from_u64(CHECK_PRIMES[0]))
            .mul(&BigInt::from_biguint(BigUint::from_u64(CHECK_PRIMES[1])));
        let mut t = m;
        for _ in 0..8 {
            t = t.mul(&BigInt::from_i64(1_000_033));
        }
        let (one, two) = (BigInt::from_i64(1), BigInt::from_i64(2));
        let t2 = t.mul(&t);
        let f = PolyZ::new(vec![
            t2.add(&one),
            t2.add(&two.mul(&t)),
            two.mul(&t).add(&one),
            one.clone(),
        ]);
        let beta = PolyZ::new(vec![t.clone(), t.add(&one), one.clone()]);
        let delta = beta.mul(&beta).rem_monic(&f);
        assert_eq!(
            delta,
            PolyZ::new(vec![BigInt::from_i64(-1), BigInt::from_i64(-1)])
        );
        let root = algebraic_root(&f, &delta, 1, &|| false).expect("a root");
        assert_eq!(
            root.mul(&root).rem_monic(&f),
            delta,
            "a root that is not one"
        );
    }

    #[test]
    fn a_cancelling_square_is_still_recovered() {
        // With
        //   f = x³ + (2t+k)x² + (t²+2tk)x + (kt² + e)
        //   β = kt + (t+k)α + α²
        // the square reduces to δ = −ke − eα, so H(δ) is tiny while H(β) ≈ t:
        // a bound on H(β) from δ alone, with any fixed margin, loses the root.
        let mut two_200 = BigUint::one();
        two_200.shl_bits(200);
        let cases: Vec<(BigInt, BigInt, BigInt)> = vec![
            (
                BigInt::from_i64(1),
                BigInt::from_i64(1),
                BigInt::from_i64(1_000_000),
            ),
            (
                BigInt::from_i64(1),
                BigInt::from_i64(1_000),
                BigInt::from_i64(1_000_000_000_000),
            ),
            (
                BigInt::from_i64(1),
                BigInt::from_i64(1),
                BigInt::from_biguint(two_200),
            ),
        ];
        for (k, e, t) in cases {
            let mul = |x: &BigInt, y: &BigInt| x.mul(y);
            let two = BigInt::from_i64(2);
            let t2 = mul(&t, &t);
            let f = PolyZ::new(vec![
                mul(&k, &t2).add(&e),
                t2.add(&mul(&two, &mul(&t, &k))),
                mul(&two, &t).add(&k),
                BigInt::from_i64(1),
            ]);
            let beta = PolyZ::new(vec![mul(&k, &t), t.add(&k), BigInt::from_i64(1)]);
            let delta = beta.mul(&beta).rem_monic(&f);

            // Premise: β is at least 2^16 times taller than δ.
            let (delta_bits, beta_bits) = (
                coefficient_height_bits(&delta),
                coefficient_height_bits(&beta),
            );
            assert!(
                delta_bits + 16 < beta_bits,
                "t={t}: δ is {delta_bits} bits and β is {beta_bits} bits — too close to test anything"
            );

            let (field, square) = (f.clone(), delta.clone());
            let root = within(120, move || algebraic_root(&field, &square, 1, &never))
                .unwrap_or_else(|why| panic!("t={t}: lost a genuine square: {why}"));
            assert_eq!(root.mul(&root).rem_monic(&f), delta);
            assert!(root == beta || root == beta.negated());
        }
    }

    /// The target exceeds the height of a real square's root, and grows
    /// with `δ`.
    #[test]
    fn the_lift_target_bounds_every_root() {
        let f = poly(&[-7, 3, 0, 1]);
        let mut previous = 0;
        for bits in [64usize, 512, 4_096, 20_000] {
            let mut coefficient = BigUint::one();
            coefficient.shl_bits(bits - 1);
            let beta = PolyZ::new(vec![
                BigInt::from_biguint(coefficient.clone()),
                BigInt::from_i64(-3),
                BigInt::from_biguint(coefficient),
            ]);
            let delta = beta.mul(&beta).rem_monic(&f);
            let target = lift_target_bits(&f, &delta);
            assert!(
                coefficient_height_bits(&beta) < target,
                "H(β) = {} bits against a target of {target}",
                coefficient_height_bits(&beta)
            );
            assert!(target > previous, "the target did not grow at {bits} bits");
            previous = target;
        }
    }

    /// The cancellation family at `t = 2^20000`: `f` irreducible modulo 7,
    /// `δ = −x − 1` of height one, and a root of 20 001 bits, found by the
    /// lift.
    #[test]
    fn a_tall_root_of_a_short_square_is_found() {
        let t = BigInt::from_i64(2).pow_u64(20_000);
        let one = BigInt::one();
        let two = BigInt::from_i64(2);
        let t_squared = t.mul(&t);
        let f = PolyZ::new(vec![
            t_squared.add(&one),
            t_squared.add(&t.mul(&two)),
            t.mul(&two).add(&one),
            one.clone(),
        ]);
        let beta = PolyZ::new(vec![t.clone(), t.add(&one), one]);
        let delta = poly(&[-1, -1]);
        assert_eq!(beta.mul(&beta).rem_monic(&f), delta);
        assert_eq!(coefficient_height_bits(&beta), 20_001);
        let seven = BigUint::from_u64(7);
        assert!(PolyMod::from_poly_z(&f, &seven).is_irreducible());

        let root =
            lift_root(&f, &delta, &seven, 1, &never).expect("the direct lift finds the root");
        assert!(root == beta || root == beta.negated());
    }

    /// The target's formula on two fields, where each of `(d!)²`, `d`, and
    /// the power of `R` changes the answer.
    #[test]
    fn the_lift_target_follows_its_formula() {
        // x³ + 3x − 7: R = 8, four bits; d = 3. δ = x² + 5: three bits.
        // j = 2·(2 + 2) + 2 + 3 + 8·4 = 45, and the target is ⌈45/2⌉ + 1.
        assert_eq!(
            lift_target_bits(&poly(&[-7, 3, 0, 1]), &poly(&[5, 0, 1])),
            24
        );
        // x⁴ + 1000: R = 1001, ten bits; d = 4. δ = 1: one bit.
        // j = 2·(2 + 2 + 3) + 3 + 1 + 15·10 = 168, and the target is 84 + 1.
        assert_eq!(
            lift_target_bits(&poly(&[1000, 0, 0, 0, 1]), &poly(&[1])),
            85
        );
    }

    /// `δ = −x² + 2x = −α(α − 2)` over `x³ + 3x − 7` has square norm 49 but
    /// is no square: declined.
    #[test]
    fn a_non_square_with_a_square_norm_is_declined() {
        let f = poly(&[-7, 3, 0, 1]);
        let delta = poly(&[0, 2, -1]);
        assert_eq!(
            within(120, move || algebraic_root(&f, &delta, 1, &never)),
            Err(Declined::NotASquare)
        );
    }

    /// A multiple of `f` is zero in `ℤ[x]/(f)`, and the lift returns zero
    /// rather than search primes where it vanishes.
    #[test]
    fn a_multiple_of_f_is_reduced_to_zero() {
        let f = poly(&[-7, 3, 0, 1]);
        for delta in [f.clone(), f.mul(&poly(&[1, 1]))] {
            let (field, square) = (f.clone(), delta.clone());
            assert_eq!(
                within(60, move || algebraic_root(&field, &square, 1, &never)),
                Ok(PolyZ::zero())
            );
        }
    }

    /// The prime scan's limit outlasts the gaps between lifting primes at
    /// degree five and six.
    #[test]
    fn the_prime_scan_outlasts_the_gaps_at_degree_five_and_six() {
        let quintic = poly(&[-1, -1, 0, 0, 0, 1]);
        assert_eq!(lifting_primes(&quintic, 5, &never).take(400).count(), 400);
        let sextic = poly(&[-1, -1, 0, 0, 0, 0, 1]);
        assert_eq!(lifting_primes(&sextic, 6, &never).take(400).count(), 400);
    }

    /// A square vanishing at the first 65 lifting primes: the lift skips
    /// them and finds the root at the first usable prime.
    #[test]
    fn a_square_that_vanishes_at_many_lifting_primes_is_found() {
        let f = poly(&[-7, 3, 0, 1]);
        let content = lifting_primes(&f, 3, &never)
            .take(65)
            .fold(BigInt::one(), |product, prime| {
                product.mul(&BigInt::from_biguint(prime))
            });
        let beta = PolyZ::new(vec![content.clone(), content]);
        let delta = beta.mul(&beta).rem_monic(&f);
        let root = within(120, move || algebraic_root(&f, &delta, 1, &never))
            .expect("the lift goes past the vanishing primes");
        assert!(root == beta || root == beta.negated());
    }

    /// `x³ − 3x + 4` has discriminant −324, minus a square, so every lifting
    /// prime is `1 (mod 4)`, and the lift still finds one. `x⁴ + 1` is
    /// reducible modulo every prime: the search ends, and `PolynomialPair`
    /// refuses it anyway.
    #[test]
    fn lifting_primes_exist_or_the_search_ends() {
        let f = poly(&[4, -3, 0, 1]);
        let beta = poly(&[2, 3, -1]);
        let delta = beta.mul(&beta).rem_monic(&f);
        let (field, square) = (f.clone(), delta.clone());
        let root = within(120, move || algebraic_root(&field, &square, 1, &never))
            .expect("a prime 1 (mod 4) lifts it");
        assert!(root == beta || root == beta.negated());

        let g = poly(&[1, 0, 0, 0, 1]);
        let searched = g.clone();
        assert_eq!(
            within(60, move || lifting_primes(&searched, 4, &never).next()),
            None
        );
        // Called off, the scan ends at once and says so, not "no prime".
        let always = || true;
        assert_eq!(lifting_primes(&g, 4, &always).next(), None);
        assert_eq!(
            algebraic_root(&g, &poly(&[2, 1]), 1, &always),
            Err(Declined::CalledOff)
        );
        assert!(
            PolynomialPair::base_m(g, &BigUint::from_u64(2), &BigUint::from_u64(17)).is_err(),
            "x⁴ + 1 is outside what a pair admits"
        );
    }

    /// Runs `work` on its own thread and panics if it runs past `seconds`, so
    /// an endless loop fails the test instead of hanging it.
    fn within<T: Send + 'static>(seconds: u64, work: impl FnOnce() -> T + Send + 'static) -> T {
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(work());
        });
        match receiver.recv_timeout(std::time::Duration::from_secs(seconds)) {
            Ok(value) => value,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                panic!("still running after {seconds} s: an endless loop")
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => panic!("the work panicked"),
        }
    }

    /// A root far shorter than half of its square: over the Eisenstein cubic
    /// `x³ + Rx + R` with `R = 2·(2¹⁹⁹ + 1)`, `β = x² + 1` has one-bit
    /// coefficients and `δ` about two hundred bits. The lift checks once, at
    /// the first level past `δ`'s half height, and finds the root there.
    #[test]
    fn a_short_root_of_a_tall_square_is_found() {
        let mut r = BigUint::one();
        r.shl_bits(199);
        let r = BigInt::from_biguint(r.add(&BigUint::one()).mul(&BigUint::from_u64(2)));
        let f = PolyZ::new(vec![r.clone(), r, BigInt::zero(), BigInt::one()]);
        let beta = poly(&[1, 0, 1]);
        let delta = beta.mul(&beta).rem_monic(&f);
        assert!(
            coefficient_height_bits(&delta) / 2 > 4 * coefficient_height_bits(&beta),
            "premise: the square is far taller than twice its root"
        );
        let expected = coefficient_height_bits(&delta) / 2 + 1;
        let (root, widths) = within(120, move || {
            CHECKED_WIDTHS.with(|widths| widths.borrow_mut().clear());
            let root = algebraic_root(&f, &delta, 1, &never);
            (root, CHECKED_WIDTHS.with(|widths| widths.borrow().clone()))
        });
        let root = root.expect("the short root is found");
        assert!(root == beta || root == beta.negated());
        assert_eq!(
            widths.len(),
            1,
            "one check, at the first level past the expected height: {widths:?}"
        );
        assert!(
            widths[0] >= expected && widths[0] < 2 * expected,
            "checked at {} bits against an expected height of {expected}",
            widths[0]
        );
    }

    /// Through the congruence itself, on a non-monic cubic, where the square
    /// is formed in `ℤ[ω]` and its root carries a power of the leading
    /// coefficient.
    #[test]
    fn a_non_monic_cubic_is_rooted_through_the_congruence() {
        // 2x³ + 3x − 7 has no rational root, and n = f(1000).
        let n = BigUint::from_u64(2_000_002_993);
        let pair = PolynomialPair::new(poly(&[-7, 3, 0, 2]), poly(&[-1_000, 1]), &n, None)
            .expect("f(1000) = n");
        let one = Parallelism::Fixed(std::num::NonZeroUsize::new(1).expect("one"));
        // The pair (2, 1) twice: F(2, 1) = 15 and G(2, 1) = 2 − 1000, both
        // squared.
        let (pair_in, n_in) = (pair.clone(), n.clone());
        let found = within(120, move || {
            congruence(&pair_in, &n_in, &[(2, 1), (2, 1)], one, &never)
        });
        let Outcome::Congruence(found) = found else {
            panic!("the dependency is a square");
        };
        assert_eq!(
            found.algebraic.mul(&found.algebraic).rem(&n),
            found.rational.mul(&found.rational).rem(&n),
            "u² ≡ v² (mod n) is what the root is for"
        );
        // Three pairs are no square by count, and a pair once is none by
        // its rational product.
        assert!(matches!(
            congruence(&pair, &n, &[(2, 1), (2, 1), (2, 1)], one, &never),
            Outcome::Declined(Declined::OddCount)
        ));
        assert!(
            matches!(
                congruence(&pair, &n, &[(2, 1), (3, 1)], one, &never),
                Outcome::Declined(Declined::NotASquare)
            ),
            "G(2, 1)·G(3, 1) = (−998)(−997) is no square"
        );
    }

    /// Both sides non-monic: `f = 3x³ + 2x − 7` and `g = 2x − 1001`, which
    /// share the root `1001/2` modulo `n = F(1001, 2)`; the rational
    /// leading coefficient's power and the algebraic one's corrections are
    /// what the congruence must carry, and `u² ≡ v² (mod n)` is checked,
    /// not only that a root came back.
    #[test]
    fn a_pair_non_monic_on_both_sides_is_rooted_and_its_congruence_holds() {
        let n = BigUint::from_u64(3_009_016_955);
        let pair = PolynomialPair::new(poly(&[-7, 2, 0, 3]), poly(&[-1_001, 2]), &n, None)
            .expect("F(1001, 2) = n");
        assert_ne!(pair.rational_leading_coefficient(), BigInt::one());
        let one = Parallelism::Fixed(std::num::NonZeroUsize::new(1).expect("one"));
        let n_in = n.clone();
        let found = within(120, move || {
            congruence(&pair, &n_in, &[(2, 1), (2, 1)], one, &never)
        });
        let Outcome::Congruence(found) = found else {
            panic!("the dependency is a square");
        };
        assert_eq!(
            found.algebraic.mul(&found.algebraic).rem(&n),
            found.rational.mul(&found.rational).rem(&n),
            "u² ≡ v² (mod n)"
        );
    }

    /// A pair built for one number is refused a congruence modulo another:
    /// the squares would not agree, as a pair for 95 given 91 shows.
    #[test]
    #[should_panic(expected = "built for another number")]
    fn a_pair_for_another_number_is_refused() {
        let n = BigUint::from_u64(91);
        let pair =
            PolynomialPair::new(poly(&[-29, 2, 1]), poly(&[-10, 1]), &n, None).expect("f(10) = 91");
        let one = Parallelism::Fixed(std::num::NonZeroUsize::new(1).expect("one"));
        let _ = congruence(
            &pair,
            &BigUint::from_u64(95),
            &[(1, 1), (1, 1)],
            one,
            &never,
        );
    }

    #[test]
    fn lifting_primes_keep_f_irreducible() {
        let f = poly(&[-7, 3, 0, 1]);
        for prime in lifting_primes(&f, 3, &never).take(5) {
            assert!(rump::number_theory::is_probable_prime_bpsw(&prime));
            let reduced = PolyMod::from_poly_z(&f, &prime);
            assert!(reduced.is_irreducible(), "f is reducible mod {prime}");
        }
    }
}
