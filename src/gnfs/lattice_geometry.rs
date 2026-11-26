//! The `q`-lattice: its construction, its coordinates, and the norm seen
//! along it.
//!
//! The reduced basis, the skew it is reduced under, and the transformed norm
//! form a row is scored against. Nothing here sieves or schedules.

use super::config::CONFIG;
use rump::lattice::{gauss_reduce_weighted, ReductionError};
use rump::polynomial::PolyZ;
use rump::BigInt;

use super::polynomial_pair::PolynomialPair;
use super::skew::{Skew, MAX_DENOMINATOR, MAX_WEIGHTED_COORDINATE};

/// A short basis for the `q`-lattice, in `(a, b)` coordinates.
#[derive(Clone, Copy, Debug)]
pub struct QLattice {
    /// First basis vector `(a, b)`.
    pub u: (i128, i128),
    /// Second basis vector `(a, b)`.
    pub v: (i128, i128),
    /// The special prime this lattice is built from. It divides every
    /// point's algebraic norm, so the sieve hands it to
    /// [`super::confirmation::examine`] instead of rediscovering it.
    pub q: u64,
    /// The root of `f` modulo `q` that picks out this lattice.
    pub root: u64,
}

impl QLattice {
    /// The `(a, b)` at lattice coordinates `(i, j)`, normalised to `b ≥ 0`,
    /// or `None` if it leaves two words.
    ///
    /// Two words hold every point a sieve reaches: a reduced basis has
    /// entries of order `√(q·s)`, and a point is at most `i_bound + j_bound`
    /// of them, so leaving `i128` takes `q·s·(i_bound + j_bound)² > 2²⁵⁴`,
    /// far past any `q` under `2⁶⁰` and skew of order `n^{1/d²}`.
    /// [`Self::corners_fit`] checks this once per lattice rather than
    /// trusting it.
    #[must_use]
    pub fn point(&self, i: i64, j: i64) -> Option<(i128, i128)> {
        let combine = |x: i128, y: i128| {
            i128::from(i)
                .checked_mul(x)?
                .checked_add(i128::from(j).checked_mul(y)?)
        };
        let a = combine(self.u.0, self.v.0)?;
        let b = combine(self.u.1, self.v.1)?;
        // (a, b) and (−a, −b) are the same relation; relations have b ≥ 0.
        Some(if b < 0 {
            (a.checked_neg()?, b.checked_neg()?)
        } else {
            (a, b)
        })
    }

    /// Whether every point of the region `|i| ≤ i_bound`, `1 ≤ j ≤ j_bound`
    /// fits two words. Each coordinate is linear in `(i, j)`, so its
    /// extremes over the rectangle are at the corners, and the four
    /// corners decide for all of it.
    #[must_use]
    pub fn corners_fit(&self, i_bound: i64, j_bound: i64) -> bool {
        [
            (i_bound, j_bound),
            (-i_bound, j_bound),
            (i_bound, 1),
            (-i_bound, 1),
        ]
        .iter()
        .all(|&(i, j)| self.point(i, j).is_some())
    }
}

/// Why a `q`-lattice could not be built.
///
/// Every variant is a refusal, never "this lattice was unproductive", so a
/// caller cannot silently skip a lattice it failed to build.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QLatticeError {
    /// `q < 2`, so `{ a ≡ r·b (mod q) }` is not a proper sublattice and
    /// `[[q, 0], [r, 1]]` has determinant 0 or 1.
    ///
    /// Not reachable from [`super::special_q::special_qs`], which yields
    /// primes; it guards the function.
    InvalidSpecialQ { q: u64 },
    /// The chosen skew is not a positive finite number.
    ///
    /// Not reachable through [`skew_for`], which returns a finite value in
    /// `[1/2²⁰, f64::MAX]`; it guards a caller supplying its own skew.
    UnrepresentableSkew { skew: f64 },
    /// Rump refused the basis as linearly dependent.
    ///
    /// Unreachable for `q ≥ 2`: the determinant of `[[q, 0], [r, 1]]` is
    /// exactly `q`. Mapped so that a change to the basis or the reduction
    /// surfaces as a named error instead of a missing lattice.
    DependentBasis,
    /// An entry of the basis reduced in multiprecision integers does not fit
    /// two words. A word reduction that rump refuses for any cause but
    /// dependence is not this: [`build`] takes it again in multiprecision.
    ReductionOutOfRange,
}

impl core::fmt::Display for QLatticeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidSpecialQ { q } => write!(f, "{q} is not a usable special q"),
            Self::UnrepresentableSkew { skew } => {
                write!(f, "skew {skew} has no rational form in range")
            }
            Self::DependentBasis => f.write_str("the q-lattice basis is linearly dependent"),
            Self::ReductionOutOfRange => f.write_str("the reduced basis does not fit two words"),
        }
    }
}

/// The exact skew for a pair, or why there is not one.
///
/// The pair's skew is an `f64`; the reduction needs an exact rational.
/// Converting once per polynomial keeps the failure out of the per-lattice
/// path.
///
/// # Errors
///
/// [`QLatticeError::UnrepresentableSkew`] if the value is not a positive
/// finite number. A skew from [`skew_for`] never is; an imported one can be.
pub fn exact_skew(pair: &PolynomialPair) -> Result<Skew, QLatticeError> {
    let skew = pair.skew();
    Skew::approximating(skew).ok_or(QLatticeError::UnrepresentableSkew { skew })
}

/// The `q`-lattice for prime `q` with root `r`, reduced under `skew`.
///
/// `skew` is the ratio `|a| : |b|` the sieve wants its points to have. The
/// algebraic norm is strongly anisotropic (it carries a `c₀·b^d` term with
/// `c₀ ≈ m`), so a Euclidean-short but `b`-heavy vector is large where it
/// counts. Reducing under `(a/√s)² + (b·√s)²` keeps `b` small and lets `a`
/// run, the shape the norm rewards.
///
/// The reduction is Lagrange's reduction of binary quadratic forms
/// (Lagrange, *Recherches d'arithmétique*, 1773; Gauss, *Disquisitiones
/// Arithmeticae*, 1801, art. 171), as in Cohen, *A Course in Computational
/// Algebraic Number Theory*, GTM 138, 1993, ch. 1, done by rump under the
/// skewed form. The skew comes exact from [`exact_skew`].
///
/// # Errors
///
/// One [`QLatticeError`] per cause of refusal.
pub fn build(q: u64, r: u64, skew: &Skew) -> Result<QLattice, QLatticeError> {
    if q < 2 {
        return Err(QLatticeError::InvalidSpecialQ { q });
    }
    // (q, 0) and (r, 1) generate { a ≡ r·b (mod q) }: the first is b = 0 with
    // a a multiple of q, the second is b = 1 with a = r.
    //
    // Two-word reduction when it fits: the initial `a` coordinates are `q`
    // and `r < q`, the `a` weight is the skew's denominator, so
    // `denominator · q` is the largest weighted coordinate, and reduction
    // never visits a larger weighted norm than its input. Otherwise the same
    // reduction in multiprecision integers builds the same lattice.
    if let Some(weights) = skew.word_weights() {
        if u128::from(weights[0].get()) * u128::from(q) <= MAX_WEIGHTED_COORDINATE {
            match gauss_reduce_weighted([[q as i128, 0], [r as i128, 1]], weights) {
                Ok([[ua, ub], [va, vb]]) => {
                    return Ok(QLattice {
                        u: (ua, ub),
                        v: (va, vb),
                        q,
                        root: r,
                    });
                }
                Err(ReductionError::DependentBasis) => return Err(QLatticeError::DependentBasis),
                Err(_) => {}
            }
        }
    }
    let form = skew.form();
    let [u, v] = lagrange_reduce_wide(wide_basis(q, r), [&form[0][0], &form[1][1]]);
    let word_pair = |row: &[BigInt; 2]| -> Result<(i128, i128), QLatticeError> {
        Ok((two_words(&row[0])?, two_words(&row[1])?))
    };
    Ok(QLattice {
        u: word_pair(&u)?,
        v: word_pair(&v)?,
        q,
        root: r,
    })
}

/// The generators `(q, 0)` and `(r, 1)` of the `q`-lattice in multiprecision
/// integers; independent, their determinant being `q`.
fn wide_basis(q: u64, r: u64) -> [[BigInt; 2]; 2] {
    let wide = |x: u64| BigInt::from_biguint(rump::BigUint::from_u64(x));
    [[wide(q), BigInt::zero()], [wide(r), BigInt::one()]]
}

/// Lagrange's reduction of an independent pair under the diagonal form
/// `squares[0]·x² + squares[1]·y²`, in multiprecision integers:
/// [`gauss_reduce_weighted`] step for step, a tie going to the larger
/// quotient as it does there, so that the two return the same basis
/// wherever the word arithmetic reaches. The first vector returned is a
/// shortest of the lattice and the second a shortest independent of it.
///
/// Each step replaces the shorter vector by a strictly shorter one, so the
/// squared norms decrease in the positive integers and the loop ends.
fn lagrange_reduce_wide(basis: [[BigInt; 2]; 2], squares: [&BigInt; 2]) -> [[BigInt; 2]; 2] {
    let dot = |u: &[BigInt; 2], v: &[BigInt; 2]| {
        let along = |i: usize| u[i].mul(&v[i]).mul(squares[i]);
        along(0).add(&along(1))
    };
    let [mut u, mut v] = basis;
    let mut norm_u = dot(&u, &u);
    if norm_u > dot(&v, &v) {
        core::mem::swap(&mut u, &mut v);
        norm_u = dot(&u, &u);
    }
    loop {
        // The integer nearest ⟨u, v⟩/‖u‖² is ⌊(2⟨u, v⟩ + ‖u‖²)/2‖u‖²⌋. The
        // division rounds toward zero, which is one above the floor where
        // the remainder is negative.
        let across = dot(&u, &v);
        let (mut quotient, remainder) = across
            .add(&across)
            .add(&norm_u)
            .div_rem(&norm_u.add(&norm_u));
        if remainder.sign() == rump::Sign::Negative {
            quotient = quotient.sub(&BigInt::one());
        }
        let r = [
            v[0].sub(&quotient.mul(&u[0])),
            v[1].sub(&quotient.mul(&u[1])),
        ];
        let norm_r = dot(&r, &r);
        if norm_r >= norm_u {
            return [u, r];
        }
        v = u;
        u = r;
        norm_u = norm_r;
    }
}

/// A reduced basis entry as two words, or `ReductionOutOfRange`; see
/// [`QLattice::point`] for why every real entry fits.
fn two_words(value: &BigInt) -> Result<i128, QLatticeError> {
    if value.magnitude().bits() > 127 {
        return Err(QLatticeError::ReductionOutOfRange);
    }
    let magnitude = value.magnitude().low_u128() as i128;
    Ok(if value.sign() == rump::Sign::Negative {
        -magnitude
    } else {
        magnitude
    })
}

/// The `ln s` of every skew a `Skew` holds: down to one over its largest
/// denominator, up to the largest double.
pub(crate) fn ln_skew_domain() -> (f64, f64) {
    (-(MAX_DENOMINATOR as f64).ln(), f64::MAX.ln())
}

/// The skew that makes the algebraic norm smallest over a sieve region, or
/// `None` when the roots of `f` cannot be found.
///
/// The skew is the region's `|a| : |b|` ratio. The norm is homogeneous of
/// degree `d`, so at fixed area the shape changes the typical `|N|` by orders
/// of magnitude. Balancing the extreme coefficients (`|c_0| = |c_d|·s^d`) is
/// not the minimum and yields fewer relations, so this minimises the mean
/// directly: the mean of `log₂|F|` on the boundary `a = √s·cos θ`,
/// `b = sin θ/√s`, `0 ≤ θ < π`, of a half-ellipse of fixed area
/// ([`BoundaryMean`]). The mean over the area is less by the constant `d/2`
/// nats, so it has the same minimum.
///
/// That mean is convex in `ln s` ([`BoundaryMean`]), so a ternary search
/// finds its minimum.
#[must_use]
pub fn skew_for(f: &PolyZ) -> Option<f64> {
    if f.degree().unwrap_or(0) < 1 {
        return Some(1.0);
    }
    Some(BoundaryMean::of(f)?.best_ln_skew().exp())
}

/// The typical `log₂|N|` a sieve region of this polynomial will see.
///
/// The boundary mean of [`skew_for`] at the polynomial's own best skew, so
/// polynomials are compared on the shape each is sieved in. This is the size
/// half of polynomial selection's objective; the other half is `α`.
/// Infinite for a constant, or when the roots of `f` cannot be found.
#[must_use]
pub fn typical_norm_bits(f: &PolyZ) -> f64 {
    BoundaryMean::of(f).map_or(f64::INFINITY, |mean| mean.bits(mean.best_ln_skew()))
}

/// [`typical_norm_bits`] at a given skew rather than the optimal one, for
/// searches that evaluate it many times per candidate, where re-optimising
/// the skew each time would cost a full ternary search.
#[must_use]
pub fn norm_bits_at_skew(f: &PolyZ, skew: f64) -> f64 {
    BoundaryMean::of(f).map_or(f64::INFINITY, |mean| mean.bits(skew.ln()))
}

/// The mean of `log|F(a, b)|` on the boundary `a = √s·cos θ, b = sin θ/√s`,
/// `0 ≤ θ < π`, in closed form from the roots of `f`.
///
/// With `F(x, y) = c_d·∏(x − rᵢ·y)`, `F(√s·x, y/√s) = c_d·s^{d/2}·∏(x −
/// (rᵢ/s)·y)`. Writing `cos θ − z·sin θ = ½(e^{iθ}(1 + iz) + e^{−iθ}(1 −
/// iz))`, the mean of its logarithm over `θ` is that of `log|½((1 + iz)·w +
/// (1 − iz))|` over the unit circle `w = e^{2iθ}`, which by Jensen's formula is
/// `log(max(|1 + iz|, |1 − iz|)/2)`. For real `z` that is `½ log(1 + z²) −
/// log 2`, and for each root `p ± q·i` of a conjugate pair `½ log((1 +
/// |q|)² + p²) − log 2` with `p, q` divided by `s`. So, in nats,
///
/// ```text
/// mean = log|c_d| + (d/2)·t − d·log 2 + Σ_real ½·log(1 + r²e^{−2t})
///        + Σ_pairs log(1 + 2|q|e^{−t} + (p² + q²)e^{−2t}),   t = ln s,
/// ```
///
/// a sum of terms convex in `t`: a linear one, and logarithms of sums of
/// exponentials of `t` with positive weights. The roots are held as the
/// logarithms of their magnitudes and each term is evaluated as a
/// log-sum-exp, so neither a root nor its square need be a double: the
/// formula holds for any `f` whose coefficients have finite logarithms. The
/// integrable singularities at the real roots, which a sampled mean resolves
/// only as far as its grid, are in the formula exactly.
pub(crate) struct BoundaryMean {
    /// `log|c_d| − d·log 2`, nats.
    constant: f64,
    degree: f64,
    /// `log|r|` for each real root `r`; minus infinity for a root at zero.
    real_roots: Vec<f64>,
    /// `(log|q|, log|p + q·i|)` for each conjugate pair `p ± q·i`.
    pairs: Vec<(f64, f64)>,
    /// The real part of each root, a real root's own and a conjugate
    /// pair's `p`: the logarithm of its magnitude, minus infinity for
    /// zero, and whether it is negative.
    real_parts: Vec<(f64, bool)>,
}

impl BoundaryMean {
    /// `None` for a constant, or when rump's root finder does not converge.
    ///
    /// The roots are found for `f(2ᵏ·y)`, with `2ᵏ` the geometric mean of the
    /// magnitudes of the nonzero roots, `|c_j/c_d|^{1/(d−j)}` for the lowest
    /// nonzero `c_j`, so that they lie about the unit circle, and `k·log 2`
    /// is added back to their logarithms. Unscaled, rump's iteration, which
    /// starts on Cauchy's radius, does not converge for `7x⁸ − 12345x³ +
    /// 2²⁰⁰`, whose roots are near `2²⁵`.
    pub(crate) fn of(f: &PolyZ) -> Option<Self> {
        let degree = f.degree().filter(|&d| d >= 1)?;
        let coefficients = f.coefficients();
        let lowest = coefficients.iter().position(|c| !c.is_zero())?;
        let scale = if lowest == degree {
            0
        } else {
            let ln_ratio = coefficients[lowest].magnitude().ln_approx()
                - coefficients[degree].magnitude().ln_approx();
            (ln_ratio / ((degree - lowest) as f64 * std::f64::consts::LN_2)).round() as i64
        };
        // f(2ᵏy) = Σ cᵢ·2^{ki}·yⁱ, or for k < 0 that times 2^{−kd}: Σ cᵢ·2^{−k(d−i)}·yⁱ.
        let shifted = PolyZ::new(
            coefficients
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let bits = if scale >= 0 {
                        scale as usize * i
                    } else {
                        scale.unsigned_abs() as usize * (degree - i)
                    };
                    let mut magnitude = c.magnitude().clone();
                    magnitude.shl_bits(bits);
                    BigInt::from_parts(c.sign(), magnitude)
                })
                .collect(),
        );
        // Shifting every coefficient right by the same amount barely moves
        // the roots and brings any size within the root finder's doubles;
        // the leading coefficient is read from `f`.
        let factored = super::polynomial_pair::scaled_to_doubles(&shifted)
            .factor_real()
            .ok()?;
        if factored.degree() != degree {
            return None;
        }
        let ln_unit = scale as f64 * std::f64::consts::LN_2;
        let leading = f.leading_coefficient().magnitude().ln_approx();
        Some(Self {
            constant: leading - degree as f64 * std::f64::consts::LN_2,
            degree: degree as f64,
            real_roots: factored
                .real_roots
                .iter()
                .map(|root| root.real.abs().ln() + ln_unit)
                .collect(),
            pairs: factored
                .conjugate_pairs
                .iter()
                .map(|root| {
                    (
                        root.imaginary.abs().ln() + ln_unit,
                        root.real.hypot(root.imaginary).ln() + ln_unit,
                    )
                })
                .collect(),
            real_parts: factored
                .real_roots
                .iter()
                .chain(&factored.conjugate_pairs)
                .map(|root| (root.real.abs().ln() + ln_unit, root.real < 0.0))
                .collect(),
        })
    }

    /// The real part of each root: the logarithm of its magnitude, minus
    /// infinity for zero, and whether it is negative. Where on the
    /// boundary `|F|` vanishes, at a real root, or dips, under a pair.
    pub(crate) fn real_parts(&self) -> &[(f64, bool)] {
        &self.real_parts
    }

    /// The `ln s` of [`skew_for`] and a scale for searches near it: the
    /// least distance in `ln s`, among doublings of `CONFIG.pair.skew_search_width`,
    /// at which the mean `log₂|F|` has risen by a bit on either side, a
    /// bit being the norm's own unit.
    pub(crate) fn ln_skew_and_scale(&self) -> (f64, f64) {
        let (low, high) = ln_skew_domain();
        let best = self.best_ln_skew();
        let floor = self.bits(best) + 1.0;
        let mut scale = CONFIG.pair.skew_search_width;
        // The mean is convex with slopes ±d/2 far out, so the bit is
        // reached, or the domain's end, after finitely many doublings.
        while self.bits((best + scale).min(high)) < floor
            && self.bits((best - scale).max(low)) < floor
            && scale < high - low
        {
            scale *= 2.0;
        }
        (best, scale)
    }

    /// The mean of `log₂|F|` at skew `e^{ln_skew}`.
    fn bits(&self, ln_skew: f64) -> f64 {
        // log hypot(1, e^a) = max(a, 0) + ½·log(1 + e^{−2|a|}).
        let real: f64 = self
            .real_roots
            .iter()
            .map(|&ln_r| {
                let a = ln_r - ln_skew;
                a.max(0.0) + 0.5 * (-2.0 * a.abs()).exp().ln_1p()
            })
            .sum();
        // log(1 + 2|q|/s + |z|²/s²) as a log-sum-exp.
        let pairs: f64 = self
            .pairs
            .iter()
            .map(|&(ln_q, ln_z)| {
                let terms = [
                    0.0,
                    std::f64::consts::LN_2 + ln_q - ln_skew,
                    2.0 * (ln_z - ln_skew),
                ];
                let top = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                top + terms.iter().map(|&x| (x - top).exp()).sum::<f64>().ln()
            })
            .sum();
        (self.constant + self.degree / 2.0 * ln_skew + real + pairs) / std::f64::consts::LN_2
    }

    /// The `ln s` of least mean, by ternary search on the convex [`Self::bits`]
    /// over [`ln_skew_domain`].
    pub(crate) fn best_ln_skew(&self) -> f64 {
        let (mut low, mut high) = ln_skew_domain();
        while high - low > CONFIG.pair.skew_search_width {
            let first = low + (high - low) / 3.0;
            let second = high - (high - low) / 3.0;
            if self.bits(first) <= self.bits(second) {
                high = second;
            } else {
                low = first;
            }
        }
        (low + high) / 2.0
    }
}

/// `G(x) = Σ c_k A(x)^k B(x)^{d−k}` — the norm form seen along the lattice.
///
/// Its real roots are where the algebraic norm dips on a row, at `i = j·γ`,
/// which lets [`super::norm_model`] build a per-position threshold as it does on a
/// line.
#[must_use]
pub fn transformed_norm(f: &PolyZ, lattice: &QLattice) -> PolyZ {
    // A(x) = u_a·x + v_a, B(x) = u_b·x + v_b.
    let a_poly = PolyZ::new(vec![
        BigInt::from_i128(lattice.v.0),
        BigInt::from_i128(lattice.u.0),
    ]);
    let b_poly = PolyZ::new(vec![
        BigInt::from_i128(lattice.v.1),
        BigInt::from_i128(lattice.u.1),
    ]);

    f.homogeneous_substitution(&a_poly, &b_poly)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A moderate skew, exact.
    fn probe() -> Skew {
        Skew::approximating(150.0).expect("150 is representable")
    }

    /// A skew at the denominator cap, the tightest case for `denominator · q`.
    fn widest_denominator() -> Skew {
        let skew = Skew::approximating(1.0 + 1.0 / 1_048_576.0).expect("representable");
        assert_eq!(
            skew.word_weights().expect("a word skew")[0].get(),
            1 << 20,
            "the probe is meant to sit at the denominator cap"
        );
        skew
    }

    #[test]
    fn each_construction_failure_is_named() {
        for q in [0u64, 1] {
            assert_eq!(
                build(q, 0, &probe()).unwrap_err(),
                QLatticeError::InvalidSpecialQ { q },
                "q = {q} must be refused by name"
            );
        }

        // Past the word reduction's range (q ≤ 2^42 at the widest
        // denominator) the multiprecision reduction still builds the lattice.
        let skew = widest_denominator();
        for q in [(1u64 << 42) - 1, 1u64 << 43, u64::MAX - 58] {
            let lattice = build(q, 7, &skew).expect("built by one reduction or the other");
            assert_eq!(lattice.q, q);
            // Both basis vectors lie in { a ≡ 7·b (mod q) }.
            for (a, b) in [lattice.u, lattice.v] {
                assert_eq!(
                    (a - 7 * b).rem_euclid(i128::from(q)),
                    0,
                    "q = {q}: the basis must generate the q-lattice"
                );
            }
        }
    }

    #[test]
    fn the_skew_search_is_not_fooled_by_an_overflowing_norm() {
        // Constant term 2^200 at degree eight wants a skew near 2^25; at
        // e^700, `a^8` overflows a double and must not read as a minimum.
        let mut coefficients = vec![BigInt::zero(); 9];
        coefficients[0] = {
            let mut c = rump::BigUint::from_u64(1);
            c.shl_bits(200);
            BigInt::from_biguint(c)
        };
        coefficients[3] = BigInt::from_i64(-12_345);
        coefficients[8] = BigInt::from_i64(7);
        let poly = PolyZ::new(coefficients);
        let skew = skew_for(&poly).expect("roots");
        assert!(
            skew > 2f64.powi(18) && skew < 2f64.powi(32),
            "skew {skew:e} is not of the order the coefficients set"
        );
    }

    #[test]
    fn the_wide_reduction_agrees_with_the_word_one() {
        // The same vectors in the same order with the same signs: every
        // small lattice at skew one, where ties are common, and the large
        // special `q` at the ladder's skews.
        let wide = |q: u64, r: u64, skew: &Skew| {
            let form = skew.form();
            let [u, v] = lagrange_reduce_wide(wide_basis(q, r), [&form[0][0], &form[1][1]]);
            let words =
                |row: &[BigInt; 2]| (two_words(&row[0]).unwrap(), two_words(&row[1]).unwrap());
            (words(&u), words(&v))
        };
        let agree = |q: u64, r: u64, skew: &Skew| {
            let word = build(q, r, skew).expect("in range");
            assert_eq!((word.u, word.v), wide(q, r, skew), "q = {q}, r = {r}");
        };
        let one = Skew::approximating(1.0).expect("one is representable");
        for q in 2..=200u64 {
            for r in 0..q {
                agree(q, r, &one);
            }
        }
        for value in [150.0f64, 2_000.0, 300_000.0, 19_014_111.235_561_73] {
            let skew = Skew::approximating(value).expect("a ladder skew");
            for q in [101u64, 65_537, 1_000_003, 19_724_993] {
                for r in [0, 1, q / 3, q - 1] {
                    agree(q, r, &skew);
                }
            }
        }
    }

    #[test]
    fn a_lattice_past_the_word_arithmetic_is_reduced_all_the_same() {
        // `denominator · q` is past the word path's rail, so `build` takes
        // the multiprecision reduction. What it returns generates the
        // lattice (determinant `±q`) and is reduced by the definition:
        // `2|⟨u, v⟩| ≤ ‖u‖² ≤ ‖v‖²`.
        let skew = widest_denominator();
        let form = skew.form();
        let wide = |x: i128| BigInt::from_i128(x);
        let dot = |u: (i128, i128), v: (i128, i128)| {
            wide(u.0)
                .mul(&wide(v.0))
                .mul(&form[0][0])
                .add(&wide(u.1).mul(&wide(v.1)).mul(&form[1][1]))
        };
        for q in [(1u64 << 43) + 29, (1 << 52) + 21, (1 << 60) + 33] {
            assert!(
                u128::from(q) << 20 > MAX_WEIGHTED_COORDINATE,
                "q = {q} is meant to leave the word path"
            );
            for r in [1, q / 3, q - 1] {
                let lattice = build(q, r, &skew).expect("two words hold the basis");
                let (u, v) = (lattice.u, lattice.v);
                assert_eq!((u.0 * v.1 - u.1 * v.0).unsigned_abs(), u128::from(q));
                let (uu, vv, uv) = (dot(u, u), dot(v, v), dot(u, v));
                assert!(uu <= vv, "q = {q}, r = {r}: the shorter vector is first");
                let twice = BigInt::from_biguint(uv.add(&uv).abs());
                assert!(twice <= uu, "q = {q}, r = {r}: the pair is reduced");
            }
        }
    }

    #[test]
    fn a_two_term_cubic_is_balanced_on_either_side_of_one() {
        // For f = c·x³ + e, putting s = (e/c)^{1/3}·t turns the boundary's
        // norm into √(c·e)·(t^{3/2}·cos³θ + t^{−3/2}·sin³θ), whose mean is
        // symmetric under t → 1/t, θ → π/2 − θ. So the best s is (e/c)^{1/3}:
        // here 1/100 and 100. The search resolves it to its width or to where
        // its two probes, each rounded by up to ε|f|, can no longer be told
        // apart: ½f″δ² = 2ε|f|. The second difference that estimates f″ is at
        // the step ε^{1/4}, which balances its truncation and its rounding.
        for (coefficients, balance) in [
            ([1, 0, 0, 1_000_000], 0.01f64),
            ([1_000_000, 0, 0, 1], 100.0),
        ] {
            let f = PolyZ::from_i64_slice(&coefficients);
            let skew = skew_for(&f).expect("roots");
            let mean = BoundaryMean::of(&f).expect("roots");
            let (t, h) = (balance.ln(), f64::EPSILON.powf(0.25));
            let curvature = (mean.bits(t + h) - 2.0 * mean.bits(t) + mean.bits(t - h)) / (h * h);
            let resolution = (4.0 * f64::EPSILON * mean.bits(t).abs() / curvature).sqrt();
            assert!(
                (skew / balance).ln().abs() <= CONFIG.pair.skew_search_width.max(resolution),
                "the skew of {coefficients:?} is {skew}, not {balance} within {resolution:e}"
            );
        }
    }

    /// Roots and powers past the doubles. For `(x − 2¹¹⁰⁰)(x − 2⁵⁰⁰)` at
    /// `s = 2⁸⁰⁰` the mean is `−2 + 800 + 300` bits, the constant, `(d/2)·t`
    /// and the larger root's `log hypot`, the rest below `2⁻⁶⁰⁰`. For
    /// `x⁴ + 2²⁰⁰⁰` the two-term symmetry puts the best skew at `2⁵⁰⁰`, where
    /// each root is `2⁵⁰⁰·e^{iπ(2k+1)/4}` and each of the two pairs adds
    /// `log₂(1 + √2 + 1)`: `−4 + 1000 + 2·log₂(2 + √2)` bits. The values to
    /// one rounding a term summed; the skew to the search's resolution, as in
    /// [`a_two_term_cubic_is_balanced_on_either_side_of_one`].
    #[test]
    fn the_mean_holds_where_the_roots_leave_the_doubles() {
        let power = |bits: usize| {
            let mut c = rump::BigUint::from_u64(1);
            c.shl_bits(bits);
            BigInt::from_biguint(c)
        };
        let rounding = |value: f64, terms: usize| terms as f64 * f64::EPSILON * value.abs();
        // (x − 2¹¹⁰⁰)(x − 2⁵⁰⁰) = x² − (2¹¹⁰⁰ + 2⁵⁰⁰)x + 2¹⁶⁰⁰.
        let product = PolyZ::new(vec![
            power(1600),
            power(1100).add(&power(500)).negated(),
            BigInt::one(),
        ]);
        let mean = BoundaryMean::of(&product).expect("two real roots");
        let at = mean.bits(800.0 * std::f64::consts::LN_2);
        assert!(
            (at - 1098.0).abs() <= rounding(1098.0, 4),
            "mean {at}, not 1098"
        );

        let quartic = PolyZ::new(vec![
            power(2000),
            BigInt::zero(),
            BigInt::zero(),
            BigInt::zero(),
            BigInt::one(),
        ]);
        let mean = BoundaryMean::of(&quartic).expect("two pairs");
        let t = 500.0 * std::f64::consts::LN_2;
        let h = f64::EPSILON.powf(0.25);
        let curvature = (mean.bits(t + h) - 2.0 * mean.bits(t) + mean.bits(t - h)) / (h * h);
        let resolution = (4.0 * f64::EPSILON * mean.bits(t).abs() / curvature).sqrt();
        let skew = skew_for(&quartic).expect("two pairs");
        assert!(
            (skew.ln() - t).abs() <= CONFIG.pair.skew_search_width.max(resolution),
            "ln skew {} against {t} within {resolution:e}",
            skew.ln()
        );
        let expected = 996.0 + 2.0 * (2.0 + std::f64::consts::SQRT_2).log2();
        let typical = typical_norm_bits(&quartic);
        assert!(
            (typical - expected).abs() <= rounding(expected, 4),
            "{typical} against {expected}"
        );
    }

    /// The closed form against the midpoint rule on 2²⁰ angles. A real root
    /// is a logarithmic singularity, which costs the rule about `h·ln(1/h)`
    /// for a step `h`; the tolerance allows that for each of the degree's
    /// roots.
    #[test]
    fn the_boundary_mean_is_the_sampled_mean_in_the_limit() {
        const SAMPLES: usize = 1 << 20;
        let h = std::f64::consts::PI / SAMPLES as f64;
        for (coefficients, skew) in [
            (vec![-7i64, 3, 0, 1], 1.0f64),
            (vec![-7, 3, 0, 1], 3.7),
            (vec![1, 0, 0, 1_000_000], 0.01),
            (vec![60, 2, 5, -3, 7], 0.6),
        ] {
            let mean = BoundaryMean::of(&PolyZ::from_i64_slice(&coefficients)).expect("roots");
            let sampled = (0..SAMPLES)
                .map(|k| {
                    let theta = (k as f64 + 0.5) * h;
                    let (a, b) = (skew.sqrt() * theta.cos(), theta.sin() / skew.sqrt());
                    let value: f64 = coefficients
                        .iter()
                        .enumerate()
                        .map(|(i, &c)| {
                            c as f64
                                * a.powi(i as i32)
                                * b.powi((coefficients.len() - 1 - i) as i32)
                        })
                        .sum();
                    value.abs().log2()
                })
                .sum::<f64>()
                / SAMPLES as f64;
            let degree = (coefficients.len() - 1) as f64;
            let tolerance = degree * h * (1.0 / h).ln() / std::f64::consts::LN_2;
            let exact = mean.bits(skew.ln());
            assert!(
                (exact - sampled).abs() <= tolerance,
                "{coefficients:?} at {skew}: closed form {exact}, sampled {sampled}"
            );
        }
    }

    #[test]
    fn every_skew_the_optimiser_can_produce_is_representable() {
        // `skew_for` returns a value in [1/2^20, f64::MAX]; both ends must
        // convert.
        for value in [1.0 / MAX_DENOMINATOR as f64, f64::MAX.ln().exp()] {
            assert!(
                Skew::approximating(value).is_some(),
                "skew {value} is inside skew_for's range and must be representable"
            );
        }
        // And a pair converts end to end.
        let f = PolyZ::from_i64_slice(&[-7, 3, 0, 1]);
        let pair =
            PolynomialPair::base_m(f, &rump::BigUint::from_u64(2), &rump::BigUint::from_u64(7))
                .expect("f(2) = 7");
        assert!(
            exact_skew(&pair).is_ok(),
            "an ordinary cubic must have a skew"
        );
    }

    #[test]
    fn the_dependent_basis_case_cannot_arise_for_a_real_special_q() {
        // `[[q, 0], [r, 1]]` has determinant `q`, so rump's dependence check
        // cannot fire for `q ≥ 2`.
        for q in [2u64, 3, 101, 65_537, 1_000_003, 19_724_993] {
            for r in [0u64, 1, q / 3, q - 1] {
                assert!(
                    build(q, r, &probe()).is_ok(),
                    "q = {q}, r = {r} should build"
                );
            }
        }
    }

    #[test]
    fn the_reduction_never_visits_a_larger_weighted_norm_than_it_started_with() {
        // The step the bound proof in `super::skew` rests on: checking the
        // initial basis bounds the whole reduction.
        for value in [150.0f64, 2_000.0, 300_000.0, 19_014_111.235_561_73] {
            let skew = Skew::approximating(value).expect("a ladder skew");
            let [wa, wb] = skew.word_weights().expect("a word skew");
            let (wa, wb) = (i128::from(wa.get()), i128::from(wb.get()));
            let norm = |v: (i128, i128)| {
                let (x, y) = (wa * v.0, wb * v.1);
                x * x + y * y
            };
            for q in [101u64, 65_537, 1_000_003, 19_724_993] {
                let r = q / 3;
                let start = norm((q as i128, 0)).max(norm((r as i128, 1)));
                let lattice = build(q, r, &skew).expect("in range");
                let after = norm(lattice.u).max(norm(lattice.v));
                assert!(
                    after <= start,
                    "reduction grew the weighted norm at skew {value}, q {q}: \
                     {after} > {start}"
                );
                // The rounding step's intermediate 3S must fit i128.
                assert!(
                    start <= i128::MAX / 3,
                    "3S must fit: S = {start} at skew {value}, q {q}"
                );
            }
        }
    }
}
