//! The sieve's `|a| : |b|` ratio, as an exact rational.
//!
//! [`super::lattice_geometry::skew_for`] finds the skew as an `f64`, but
//! [`rump::lattice::gauss_reduce_weighted`] takes integer weights, and
//! rounding at the call site would silently change which lattice comes back.
//! So the rounding happens once, here, and the metric is defined by the
//! rational. The reduction is Lagrange's reduction of binary quadratic forms
//! (Gauss, *Disquisitiones Arithmeticae*, 1801, art. 171; Cohen, *A Course in
//! Computational Algebraic Number Theory*, GTM 138, 1993, ch. 1).
//!
//! # Why a rational loses nothing
//!
//! The skewed squared length is `a²/s + b²·s`. With `s = p/q`, multiplying by
//! the positive `p·q` gives `a²·q² + b²·p²`. Every use of the metric is a
//! comparison or the ratio `round(⟨u,v⟩/⟨u,u⟩)`, and a positive scale changes
//! neither. Rump's metric is `(w₀·x)² + (w₁·y)²`, weighting before squaring,
//! so the weights are `[q, p]`, not `[q², p²]`.
//!
//! The only cost is minimising the norm at a nearby `s'` instead of `s`; the
//! mean log-norm is flat near its minimum, so that changes no lattice.

use rump::{BigInt, BigUint};
use std::num::NonZeroU64;

/// Largest denominator a [`Skew`] will use.
///
/// The denominator carries the fraction, so this bounds precision and nothing
/// else. The numerator carries the magnitude, which can be enormous, and is
/// bounded separately by [`MAX_NUMERATOR`]; one bound for both would refuse
/// real skews (19 014 111 at 49 digits).
///
/// Not derived; set by hand.
pub(crate) const MAX_DENOMINATOR: u64 = 1 << 20;

/// Largest weighted coordinate the reduction may see, per coordinate.
///
/// # Derivation
///
/// The binding operation is the rounding step, which forms
/// `2·⟨u,v⟩ + ‖u‖²`. With `S` the largest weighted squared norm the reduction
/// visits, Cauchy–Schwarz gives `|⟨u,v⟩| ≤ S`, so the requirement is
/// `3·S ≤ i128::MAX`. If each weighted coordinate is at most `M` then
/// `S ≤ 2M²`, so `6M² < 2¹²⁷` and `M ≤ 2^62.2`. `2⁶³` would overflow; rump's
/// `OutOfRange` bound on the norm alone is too generous to rely on.
///
/// # Why checking the initial basis is enough
///
/// Each step replaces `v` by `v − k·u` with `k` the nearest integer to
/// `⟨u,v⟩/‖u‖²`, which minimises the convex `‖v − t·u‖²` over ℤ, including
/// `t = 0`. Norms never grow, so [`super::lattice_geometry::build`] checks
/// the basis once before reducing.
///
/// # What is bounded
///
/// A `q`-lattice's initial basis has `a` coordinates `q` and `r < q`, weighted
/// by the denominator, and `b` coordinates 0 and 1, weighted by the numerator.
/// So `denominator · q` and `numerator` must each stay below this. A lattice
/// past it is reduced in multiprecision under the same form, not refused.
pub const MAX_WEIGHTED_COORDINATE: u128 = 1 << 62;

/// Largest numerator the word form of a [`Skew`] holds.
///
/// The numerator multiplies the `b` coordinate, which is 1 in the initial
/// basis, so this cap keeps that side inside [`MAX_WEIGHTED_COORDINATE`] and
/// `build` checks only the `q` side at run time. It is the arithmetic's own
/// bound and nothing lower, since real skews pass `2⁴⁰` by 80 digits. A skew
/// past it is held as an integer over one (a double that large is an
/// integer) and reduced in multiprecision.
///
/// Above `MAX_NUMERATOR / MAX_DENOMINATOR = 2⁴²` this cap binds first; the
/// approximation is coarser but still far inside `f64`'s own resolution.
const MAX_NUMERATOR: u64 = 1 << 62;

// The numerator side of the range check, at compile time, so that raising
// `MAX_NUMERATOR` past the arithmetic's reach fails to build.
const _: () = assert!(MAX_NUMERATOR as u128 <= MAX_WEIGHTED_COORDINATE);

/// A positive double as the exact ratio it is, `m·2ᵉ` over one or `m`
/// over `2⁻ᵉ`, for the terms and the errors of [`Skew::approximating`].
struct Dyadic {
    numerator: u128,
    denominator: u128,
}

impl Dyadic {
    /// `value`, which is positive, finite and at least `2⁻²¹`, so that the
    /// denominator is at most `2⁷³`.
    fn of(value: f64) -> Self {
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as i32;
        let mantissa = bits & ((1 << 52) - 1);
        debug_assert!(exponent > 0, "a normal double");
        let mantissa = u128::from(mantissa | (1 << 52));
        let shift = exponent - 1075;
        if shift >= 0 {
            Self {
                numerator: mantissa << shift,
                denominator: 1,
            }
        } else {
            Self {
                numerator: mantissa,
                denominator: 1 << -shift,
            }
        }
    }

    /// `|p/q − self|`, exactly.
    fn error(&self, (p, q): (u64, u64)) -> Error {
        let wide = |x: u128| BigInt::from_biguint(BigUint::from_u128(x));
        let numerator = wide(u128::from(p))
            .mul(&wide(self.denominator))
            .sub(&wide(u128::from(q)).mul(&wide(self.numerator)))
            .abs();
        Error {
            numerator,
            denominator: BigUint::from_u64(q).mul(&BigUint::from_u128(self.denominator)),
        }
    }
}

/// An exact non-negative rational, compared as one.
#[derive(Debug)]
struct Error {
    numerator: BigUint,
    denominator: BigUint,
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for Error {}

impl PartialOrd for Error {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Error {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.numerator
            .mul(&other.denominator)
            .cmp(&other.numerator.mul(&self.denominator))
    }
}

/// A positive ratio, held exactly.
///
/// The parts are held in multiprecision; they fit words for every skew the
/// word-sized reduction takes. The metric is `a²·q² + b²·p²` for `s = p/q`
/// either way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Skew {
    numerator: BigUint,
    denominator: BigUint,
}

impl Skew {
    /// The closest fraction to `value` within [`MAX_NUMERATOR`] and
    /// [`MAX_DENOMINATOR`], or `None` where `value` is not a positive
    /// finite number, or is below `1/(2·MAX_DENOMINATOR)`, where zero is
    /// closer than any positive fraction within the bounds.
    ///
    /// Why the closest: every best approximation of the first kind is a
    /// convergent or an intermediate fraction (Khinchin, *Continued
    /// Fractions*, Dover, 1964, theorem 15), the intermediate fractions
    /// between the last convergent in bound and the next approach the
    /// latter as their denominators grow, so the largest in bound is the
    /// closest of them, and each convergent is closer than every fraction
    /// of smaller denominator (theorem 16); that settles the closest with
    /// the denominator in bound. The numerator bound binds nothing: below
    /// `2³²` every fraction within one of `value` with the denominator in
    /// bound has a numerator below `2⁵² + 2²⁰`, in bound; from `2³²` a
    /// double's exact value is `m·2ᵉ` with `e ≥ −20`, a numerator within
    /// `2⁶²` over a denominator within `2²⁰`, in bound and exact, which the
    /// terms reach. The tests compare against every fraction in bound at
    /// both sides of `2³²`.
    ///
    /// The double is taken as the exact dyadic rational it is: the terms
    /// come from Euclid's algorithm on its numerator and denominator, and
    /// the errors are compared in exact arithmetic, so a term is never
    /// lost to the rounding of a reciprocal. A value past `MAX_NUMERATOR`
    /// is taken exactly, over one.
    #[must_use]
    pub fn approximating(value: f64) -> Option<Self> {
        if !(value.is_finite() && value > 0.0) {
            return None;
        }
        if value > MAX_NUMERATOR as f64 {
            // Every double above 2⁵³ is an integer.
            return Some(Self {
                numerator: BigUint::from_f64_lossy(value)?,
                denominator: BigUint::from_u64(1),
            });
        }
        // The least positive fraction in bound is 1/MAX_DENOMINATOR, and
        // below half of it zero is closer; the line keeps the exact
        // denominator within 2⁷³, so the arithmetic below stays in u128.
        if value < 0.5 / MAX_DENOMINATOR as f64 {
            return None;
        }
        let exact = Dyadic::of(value);
        let fits = |(p, q): (u64, u64)| p <= MAX_NUMERATOR && q <= MAX_DENOMINATOR;
        // Convergents p/q from the terms, seeded at h(-2)/k(-2) = 0/1 and
        // h(-1)/k(-1) = 1/0, by Euclid on the exact ratio.
        let (mut previous, mut current) = ((0u64, 1u64), (1u64, 0u64));
        let (mut n, mut d) = (exact.numerator, exact.denominator);
        loop {
            // A term past u64 is past every bound; its size past that
            // does not matter.
            let whole = u64::try_from(n / d).unwrap_or(u64::MAX);
            let step = |k: u64| -> Option<(u64, u64)> {
                k.checked_mul(current.0)
                    .and_then(|x| x.checked_add(previous.0))
                    .zip(
                        k.checked_mul(current.1)
                            .and_then(|y| y.checked_add(previous.1)),
                    )
            };
            match step(whole) {
                Some(next) if fits(next) => {
                    previous = current;
                    current = next;
                }
                _ => {
                    // The next convergent is past the bounds: the largest
                    // intermediate fraction between the last two within
                    // them, `k` below the term with `k·p + p'` and `k·q + q'`
                    // in bound, taken where it is as close as the last
                    // convergent.
                    let room = |cap: u64, scale: u64, offset: u64| {
                        cap.saturating_sub(offset)
                            .checked_div(scale)
                            .unwrap_or(u64::MAX)
                    };
                    let k = room(MAX_NUMERATOR, current.0, previous.0)
                        .min(room(MAX_DENOMINATOR, current.1, previous.1))
                        .min(whole.saturating_sub(1));
                    if let Some(between) = step(k).filter(|&(_, q)| k >= 1 && q > 0) {
                        if current.1 == 0 || exact.error(between) <= exact.error(current) {
                            current = between;
                        }
                    }
                    break;
                }
            }
            let remainder = n % d;
            if remainder == 0 {
                break;
            }
            (n, d) = (d, remainder);
        }
        if current.0 == 0 || current.1 == 0 {
            return None;
        }
        Some(Self {
            numerator: BigUint::from_u64(current.0),
            denominator: BigUint::from_u64(current.1),
        })
    }

    /// The parts as the weights of rump's word-sized reduction, `[q, p]`
    /// for `s = p/q`, when both are within the bounds the word arithmetic
    /// was derived for, the numerator within [`MAX_NUMERATOR`]; `None`
    /// sends the lattice to the multiprecision reduction.
    #[must_use]
    pub fn word_weights(&self) -> Option<[NonZeroU64; 2]> {
        let numerator = self.numerator.to_u64().filter(|&p| p <= MAX_NUMERATOR)?;
        Some([
            NonZeroU64::new(self.denominator.to_u64()?)?,
            NonZeroU64::new(numerator)?,
        ])
    }

    /// The metric as a quadratic form, `diag(q², p²)`: what the
    /// multiprecision reduction minimises, and the same `a²·q² + b²·p²`
    /// the word weights square to.
    #[must_use]
    pub fn form(&self) -> Vec<Vec<BigInt>> {
        let square = |x: &BigUint| BigInt::from_biguint(x.mul(x));
        vec![
            vec![square(&self.denominator), BigInt::zero()],
            vec![BigInt::zero(), square(&self.numerator)],
        ]
    }

    /// The square of a vector's length under the metric, `a²·q² + b²·p²`,
    /// as a double: formed exactly and rounded once by the integer's own
    /// conversion, so that every host has the same double for a vector.
    #[must_use]
    pub fn length_squared(&self, (a, b): (i128, i128)) -> f64 {
        let weighted =
            |x: i128, weight: &BigUint| BigUint::from_u128(x.unsigned_abs()).mul(weight).square();
        weighted(a, &self.denominator)
            .add(&weighted(b, &self.numerator))
            .to_f64_lossy()
    }

    /// The ratio as a float, for tests and progress reports; the sieve does
    /// not read it.
    #[must_use]
    pub fn as_f64(&self) -> f64 {
        (self.numerator.ln_approx() - self.denominator.ln_approx()).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_skew_is_approximated_to_far_better_than_the_minimum_resolves() {
        // Accuracy falls with magnitude as the parts are bounded, so the
        // tolerance is per value.
        for &(value, tolerance) in &[
            (1.0f64, 1e-15),
            (2.0, 1e-15),
            (7.5, 1e-15),
            (211.0, 1e-15),
            (1234.5678, 1e-12),
            (33_333.75, 1e-12),
            (987_654.321, 1e-7),
        ] {
            let skew = Skew::approximating(value).expect("positive, finite, in range");
            let relative = (skew.as_f64() - value).abs() / value;
            assert!(
                relative < tolerance,
                "{value} approximated as {}, relative error {relative} exceeds {tolerance}",
                skew.as_f64()
            );
        }
    }

    #[test]
    fn the_weights_are_the_parts_because_rump_squares_them() {
        // Rump's metric is `(w*x)^2`, so the weights are not `[q^2, p^2]`.
        let skew = Skew::approximating(7.5).expect("in range");
        let [a, b] = skew.word_weights().expect("a word skew");
        assert_eq!((a.get(), b.get()), (2, 15), "s = 15/2 weights as [2, 15]");
    }

    #[test]
    fn the_skews_the_ladder_actually_produces_are_representable() {
        // Measured `skew_for` outputs across the ladder: the bounds must
        // admit real skews, not just round numbers.
        for &(digits, skew) in &[
            (19u32, 150.0f64),
            (34, 2_000.0),
            (44, 300_000.0),
            (49, 19_014_111.235_561_73),
            (80, 2_097_403_095_475.166),
        ] {
            let exact = Skew::approximating(skew)
                .unwrap_or_else(|| panic!("{digits} digits: skew {skew} is not representable"));
            let relative = (exact.as_f64() - skew).abs() / skew;
            assert!(
                relative < 1e-6,
                "{digits} digits: skew {skew} approximated as {} ({relative})",
                exact.as_f64()
            );
        }
    }

    /// Three witnesses: a value whose next convergent passes the
    /// denominator takes the intermediate fraction within it, which is
    /// closer by six orders; `2⁻²¹`, half the resolution, is the smallest
    /// positive value with a positive approximation; and a numerator past
    /// the word arithmetic's bound goes to the wide reduction, as the bound
    /// says, though it fits a word.
    #[test]
    fn the_intermediate_fraction_the_resolution_and_the_word_bound_hold() {
        let value = 1.0 + 1.0 / 1_048_577.0;
        let skew = Skew::approximating(value).expect("in range");
        assert_eq!(
            (skew.numerator.to_u64(), skew.denominator.to_u64()),
            (Some(1_048_577), Some(1_048_576))
        );
        assert!((skew.as_f64() - value).abs() < 1e-12);
        let least = Skew::approximating(2f64.powi(-21)).expect("half the resolution");
        assert_eq!(
            (least.numerator.to_u64(), least.denominator.to_u64()),
            (Some(1), Some(1 << 20))
        );
        assert!(
            Skew::approximating(2f64.powi(-22)).is_none(),
            "zero is closer"
        );
        let wide = Skew::approximating(2f64.powi(63)).expect("an integer over one");
        assert!(wide.word_weights().is_none(), "past the word bound");
        let word = Skew::approximating(2f64.powi(62)).expect("at the bound");
        assert!(word.word_weights().is_some());
    }

    /// The fraction returned is as close as any with the denominator in
    /// bound, every denominator tried against the exact double: a
    /// witness whose terms the reciprocals of a float lose and whose
    /// exact chain holds the closer fraction; values at both sides of
    /// `2³²`, from where a double is exact in bound; and a tie at a half.
    #[test]
    fn no_fraction_with_the_denominator_in_bound_is_closer() {
        for &value in &[
            73_861_153.576_191_71f64,
            2.5,
            1.0 + 1.0 / 1_048_577.0,
            0.000_123_456_789,
            2f64.powi(32) - 0.3,
            2f64.powi(32) + 0.3,
            2f64.powi(42) + 0.3,
            2f64.powi(50) + 0.5,
        ] {
            let skew = Skew::approximating(value).expect("in range");
            let got = (
                skew.numerator.to_u64().expect("a word"),
                skew.denominator.to_u64().expect("a word"),
            );
            assert!(got.0 <= MAX_NUMERATOR && got.1 <= MAX_DENOMINATOR);
            let exact = Dyadic::of(value);
            let error = exact.error(got);
            // The nearest numerator a denominator, exactly: the error of
            // any other at that denominator is larger by a whole 1/q.
            for q in 1..=MAX_DENOMINATOR {
                let scaled = exact.numerator * u128::from(q);
                let nearest = (scaled + exact.denominator / 2) / exact.denominator;
                let Ok(p) = u64::try_from(nearest) else {
                    continue;
                };
                if p > MAX_NUMERATOR {
                    continue;
                }
                assert!(
                    error <= exact.error((p, q)),
                    "{value}: {}/{} is farther than {p}/{q}",
                    got.0,
                    got.1
                );
            }
        }
        // The witness's chain fraction, which the float terms missed.
        let skew = Skew::approximating(73_861_153.576_191_71).expect("in range");
        assert_eq!(
            (skew.numerator.to_u64(), skew.denominator.to_u64()),
            (Some(25_973_939_405_450), Some(351_659))
        );
    }

    #[test]
    fn nonsense_is_refused_rather_than_clamped() {
        // Clamping would hide the caller's mistake.
        assert!(Skew::approximating(0.0).is_none());
        assert!(Skew::approximating(-1.0).is_none());
        assert!(Skew::approximating(f64::NAN).is_none());
        assert!(Skew::approximating(f64::INFINITY).is_none());
    }

    #[test]
    fn a_skew_past_a_word_is_held_exactly_and_sent_to_the_wide_reduction() {
        let value = 2.0f64.powi(90) * 1.5;
        let skew = Skew::approximating(value).expect("finite and positive");
        assert!(skew.word_weights().is_none(), "past a word");
        let form = skew.form();
        assert_eq!(form[0][0], BigInt::one(), "over one");
        assert_eq!(
            form[1][1],
            BigInt::from_biguint(BigUint::from_f64_lossy(value * value).expect("finite")),
            "the numerator squared, exactly"
        );
        assert!((skew.as_f64() - value).abs() / value < 1e-15);
    }

    #[test]
    fn the_integer_metric_orders_vectors_exactly_as_the_float_one() {
        // Scaling the metric changes no comparison, over vectors of
        // q-lattice size.
        let float_norm = |v: (i128, i128), s: f64| {
            let a = v.0 as f64 / s.sqrt();
            let b = v.1 as f64 * s.sqrt();
            a * a + b * b
        };
        for &value in &[1.0f64, 0.25, 7.5, 1000.0, 33_333.75] {
            let skew = Skew::approximating(value).expect("positive and finite");
            let [wa, wb] = skew.word_weights().expect("a word skew");
            // Rump's form: weight the coordinate, then square.
            let integer_norm = |v: (i128, i128)| {
                let x = i128::from(wa.get()) * v.0;
                let y = i128::from(wb.get()) * v.1;
                x * x + y * y
            };
            let mut disagreements = 0;
            for a in [-5000i128, -733, -1, 0, 1, 91, 4096] {
                for b in [-3001i128, -17, 0, 1, 250, 8191] {
                    for c in [-4999i128, -12, 1, 77, 5000] {
                        for d in [-2048i128, 0, 3, 199] {
                            let (u, v) = ((a, b), (c, d));
                            let float_order = float_norm(u, skew.as_f64())
                                .partial_cmp(&float_norm(v, skew.as_f64()));
                            let integer_order = integer_norm(u).partial_cmp(&integer_norm(v));
                            if float_order != integer_order {
                                disagreements += 1;
                            }
                        }
                    }
                }
            }
            assert_eq!(
                disagreements, 0,
                "the scaled integer metric disagreed with the float metric at skew {value}"
            );
        }
    }
}
