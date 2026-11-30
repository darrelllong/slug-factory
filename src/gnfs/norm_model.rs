//! Where the norm gets small, and how small.
//!
//! Along a sieve line `b`, the norm is a degree-`d` polynomial in `a`:
//!
//! ```text
//! N(a, b) = Σ cᵢ aⁱ b^{d−i} = c_d ∏ⱼ (a − b·αⱼ)
//! ```
//!
//! over the complex roots `αⱼ` of `f` (Cohen, *A Course in Computational
//! Algebraic Number Theory*, GTM 138, 1993, ch. 4). It vanishes at `a = b·αⱼ`
//! for every real root and dips steeply on either side. The dips hold the
//! smallest norms on the line, the likeliest to be smooth, and a threshold
//! sampled at a few scattered points misses them: it sets the threshold from the
//! large neighbouring values.
//!
//! This module factors `f` numerically once, so the sieve can model
//! `log₂|N(a, b)|` at any position for the cost of a few multiplications.
//! The factorisation is kept in real form, linear factors for the real roots
//! and quadratic factors for the conjugate pairs, without `c_d`:
//!
//! ```text
//! log₂|N(a, b)/c_d| = Σ log₂|a − b·αⱼ| + Σ log₂((a − b·pₖ)² + (b·qₖ)²)
//! ```
//!
//! Pairs cannot be folded into a constant: a pair near the real axis dips as
//! sharply as a real root. For `f = x³ + x² − 10920x + 435601` the pair is at
//! `60 ± 0.0743i`, and `|N|` runs 717, 181, 1, 183, 733 across `a = 58…62` at
//! `b = 1`. The pair is written `(a − bp)² + (bq)²` rather than expanded,
//! because the expanded form cancels away its significant digits exactly where
//! the value is small.
//!
//! The roots come from [`rump::polynomial::PolyZ::factor_real`]. This module
//! decides whether they are accurate enough to place a dip at a sieve
//! position. `f64` suffices: the model only selects which integer positions to
//! evaluate exactly.

use super::config::CONFIG;
use rump::polynomial::{PolyZ, RealFactorization};

/// Append points beside a feature inside the sieve window, or beside the nearest
/// boundary when the feature is outside it.
fn near(centre: f64, half_width: i64, probes: &mut Vec<i64>) {
    if !centre.is_finite() || half_width < 0 {
        return;
    }
    let base = centre
        .clamp(-(half_width as f64), half_width as f64)
        .round() as i64;
    probes.extend(
        CONFIG
            .norm_model
            .probe_offsets
            .iter()
            .filter_map(|offset| base.checked_add(*offset))
            .filter(|a| (-half_width..=half_width).contains(a)),
    );
}

/// `f` factored over the reals: linear factors and quadratic ones.
#[derive(Clone, Debug, Default)]
pub struct NormModel {
    /// Real roots `α`, giving factors `a − b·α`.
    pub real: Vec<f64>,
    /// Conjugate pairs as `(re, im)` with `im > 0`, giving factors
    /// `(a − b·re)² + (b·im)²`.
    pub pairs: Vec<(f64, f64)>,
}

impl NormModel {
    /// Whether the factorization is empty, meaning no model.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.real.is_empty() && self.pairs.is_empty()
    }

    /// Whether the factorization reproduces `f` well enough to trust.
    ///
    /// Compares the modelled `log₂|N(a, 1)|` against the exact value at a
    /// spread of points. Probes beside the model's own features cannot catch
    /// a misresolved root, which is by definition not where the model says, so
    /// the probes also include the real roots of `f` and `f'` found
    /// independently by bisection. The interior minima of `|N|` lie at roots
    /// of `f'`, so a displaced feature shows there by many bits.
    ///
    /// [`Self::log2_norm`] omits the leading coefficient, so the comparison
    /// adds it back. For sieve coordinates `|a| <= half_width` and `b >= 1`,
    /// `a/b` lies in the same interval. All probes stay there; a distant
    /// root is checked at the nearest boundary instead of at irrelevant
    /// coordinates where rounding can collapse distinct integer probes.
    /// These sampled checks do not prove accuracy throughout the region.
    fn agrees_with(&self, f: &PolyZ, half_width: i64) -> bool {
        let leading_bits = f.leading_coefficient().magnitude().ln_approx() / std::f64::consts::LN_2;
        if half_width < 0 || !leading_bits.is_finite() {
            return false;
        }
        let mut probes: Vec<i64> = CONFIG
            .norm_model
            .fixed_probes
            .into_iter()
            .filter(|a| (-half_width..=half_width).contains(a))
            .collect();
        for root in &self.real {
            near(*root, half_width, &mut probes);
        }
        for (re, _) in &self.pairs {
            near(*re, half_width, &mut probes);
        }
        // Where the truth dips, not where the model claims it does.
        for root in real_roots(f) {
            near(root, half_width, &mut probes);
        }
        for turning in real_roots(&f.derivative()) {
            near(turning, half_width, &mut probes);
        }

        for a in probes {
            let exact = super::polynomial_pair::homogeneous_value(f, i128::from(a), 1);
            let magnitude = exact.magnitude();
            if magnitude.is_zero() {
                // A true zero: the model must agree that it is tiny.
                if self.log2_norm(a, 1) + leading_bits > CONFIG.norm_model.agreement_bits {
                    return false;
                }
                continue;
            }
            let modelled = self.log2_norm(a, 1) + leading_bits;
            if !modelled.is_finite() {
                return false;
            }
            // bits() is ⌊log₂⌋ + 1, so a correct model reads up to one bit
            // low; the tolerance holds that bit.
            if (modelled - magnitude.bits() as f64).abs() > CONFIG.norm_model.agreement_bits {
                return false;
            }
        }
        true
    }

    /// `log₂|N(a, b)/c_d|`, from the factored form.
    ///
    /// Returns `f64::NEG_INFINITY` at an exact zero, which is the honest
    /// answer and drives any threshold built on it to the floor.
    #[must_use]
    pub fn log2_norm(&self, a: i64, b: i64) -> f64 {
        let (a, b) = (a as f64, b as f64);
        self.log2_product(b, |centre| a - centre)
    }

    /// A lower bound of [`Self::log2_norm`] over every `a` in `low..=high`:
    /// each factor taken at the point of the interval nearest its root,
    /// where it is least. `f64::NEG_INFINITY` when a real root's zero lies
    /// in the interval.
    ///
    /// Never above `log2_norm` at a point of the interval, in the doubles
    /// as in the reals: the factors are the same expressions at a nearer
    /// point, and a rounded difference, square, sum and product each keep
    /// the order of their operands.
    #[must_use]
    pub fn log2_norm_floor(&self, low: i64, high: i64, b: i64) -> f64 {
        let (low, high, b) = (low as f64, high as f64, b as f64);
        self.log2_product(b, |centre| centre.clamp(low, high) - centre)
    }

    /// The logarithm of the factors' product on line `b`, where
    /// `from(b·re)` is the distance along the line from a root's real part.
    fn log2_product(&self, b: f64, from: impl Fn(f64) -> f64 + Copy) -> f64 {
        // One logarithm of the product rather than one per factor: this runs
        // at every position that clears the rational threshold, and the product
        // stays inside `f64`'s range at the sizes the sieve meets. A product
        // that overflows is taken again as a sum of logarithms.
        let factors = || {
            let pairs = self.pairs.iter().map(move |(re, im)| {
                // Not expanded: that would cancel away every significant
                // digit exactly where the value is smallest.
                let real_part = from(b * re);
                let imaginary = b * im;
                real_part * real_part + imaginary * imaginary
            });
            self.real
                .iter()
                .map(move |root| from(b * root).abs())
                .chain(pairs)
        };
        let mut product = 1.0f64;
        for factor in factors() {
            if factor == 0.0 {
                return f64::NEG_INFINITY;
            }
            product *= factor;
        }
        if product.is_finite() && product > 0.0 {
            product.log2()
        } else {
            // Out of range: the same value as a sum of logarithms, each
            // factor's taken without squaring it, since a conjugate pair's
            // factor can pass `f64` on its own where the roots are large.
            let real = self.real.iter().map(|root| from(b * root).abs().log2());
            let pairs = self
                .pairs
                .iter()
                .map(|(re, im)| 2.0 * from(b * re).hypot(b * im).log2());
            real.chain(pairs).sum()
        }
    }
}

/// A [`NormModel`] for `f`, or an empty one if the result cannot be trusted.
///
/// `max_b` is the largest sieve line the caller will walk and `half_width` the
/// half-length of each line. A root error `Δ` displaces a dip by `b·Δ`
/// positions, and a root places a dip at all only for `b ≤ half_width/|α|`,
/// so each root is judged against the lines it can actually reach.
///
/// An unusable polynomial is not an error: the caller computes the exact
/// integer norm at each position that reaches its threshold, so every refusal
/// collapses to an empty model.
#[must_use]
pub fn build(f: &PolyZ, max_b: i64, half_width: i64) -> NormModel {
    // Every error means the same thing to a sieve: no model. Shifting every
    // coefficient right by the same amount scales the polynomial and leaves
    // its roots where they were but for the bits shifted away, which move
    // them as much as the roots are ill-conditioned to; `roots_are_roots`
    // below is what admits the result, not this.
    let Ok(factored) = super::polynomial_pair::scaled_to_doubles(f).factor_real() else {
        return NormModel::default();
    };
    if factored.degree() == 0 {
        return NormModel::default();
    }

    // Rump reports each root's forward error and refuses none; the budget
    // here is a sieve position.
    if !roots_are_roots(&factored, max_b, half_width) {
        return NormModel::default();
    }

    let candidate = NormModel {
        real: factored.real_roots.iter().map(|root| root.real).collect(),
        pairs: factored
            .conjugate_pairs
            .iter()
            .map(|root| (root.real, root.imaginary))
            .collect(),
    };

    // A small forward error does not make a root right: near a double root
    // the iteration can converge stably onto a pair that is nowhere near the
    // truth. So validate against `f` itself, and decline rather than mislead.
    if candidate.agrees_with(f, half_width) {
        candidate
    } else {
        NormModel::default()
    }
}

/// Whether every root is accurate enough to place a dip.
///
/// Rump's forward error `|f(z)|/|f'(z)|` is Newton's estimate of how far the
/// reported root may be from a true one; multiplied by the largest `b` the
/// root can be consulted at, it is a displacement in positions. A near-double
/// root makes the estimate large, which is right: its position cannot be
/// trusted.
fn roots_are_roots(factored: &RealFactorization, max_b: i64, half_width: i64) -> bool {
    let judged = factored
        .real_roots
        .iter()
        .chain(factored.conjugate_pairs.iter());
    for root in judged {
        // The dip at a = b·α lands inside the window only for
        // b ≤ half_width/|α|. A large root may reach no line at all;
        // charging it the full max_b would demand accuracy below f64 epsilon
        // and discard good models.
        let modulus = root.real.hypot(root.imaginary);
        let reach = if modulus <= 1.0 {
            max_b as f64
        } else {
            (half_width as f64 / modulus).min(max_b as f64)
        };
        if reach < 1.0 {
            continue; // places no dip anywhere the sieve looks
        }
        // The estimate is infinite when the derivative underflowed. A
        // non-finite value must decline the whole model, and `>` alone would
        // accept a NaN.
        let displacement = root.forward_error * reach;
        if !displacement.is_finite() || displacement > CONFIG.norm_model.root_position_error {
            return false;
        }
    }
    true
}

/// The real roots of `f`, ascending, or none if no model can be built.
///
/// If the original coefficients cannot be converted, try the same scaling
/// as model construction. A remaining refusal gives an empty list.
#[must_use]
pub fn real_roots(f: &PolyZ) -> Vec<f64> {
    f.real_roots()
        .or_else(|_| super::polynomial_pair::scaled_to_doubles(f).real_roots())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rump::polynomial::ApproximateRoot;
    use rump::BigInt;
    fn poly(coefficients: &[i64]) -> PolyZ {
        PolyZ::from_i64_slice(coefficients)
    }

    #[test]
    fn remote_features_are_checked_at_sieve_boundaries() {
        let half_width = 64;
        for root in [10_000_000_000_000_000i64, -10_000_000_000_000_000] {
            // The root R-1/3 rounds to R in f64, where f(R)=1.
            // The model can therefore vanish at this remote feature.
            // That feature is outside this sieve's window on every row.
            let f = poly(&[1 - 3 * root, 3]);
            assert_eq!(f.evaluate(&BigInt::from_i64(root)), BigInt::one());
            let model = build(&f, half_width, half_width);
            assert!(
                !model.is_empty(),
                "irrelevant feature at {root} rejected model"
            );
            for b in [1, half_width] {
                for a in -half_width..=half_width {
                    let exact = super::super::polynomial_pair::homogeneous_value(
                        &f,
                        i128::from(a),
                        i128::from(b),
                    );
                    assert!(
                        (model.log2_norm(a, b) + 3.0f64.log2() - exact.magnitude().bits() as f64)
                            .abs()
                            <= CONFIG.norm_model.agreement_bits,
                        "model disagrees at ({a}, {b}), remote feature {root}"
                    );
                }
            }
        }
    }

    #[test]
    fn large_coefficients_keep_the_independent_dip_checks() {
        let f = poly(&[100_000_001, -20_000, 1]);
        let scale = BigInt::from_biguint(rump::BigUint::from_u64(2).pow_u64(1100));
        let mut coefficients: Vec<_> = f.coefficients().iter().map(|c| c.mul(&scale)).collect();
        let wrong = NormModel {
            real: Vec::new(),
            pairs: vec![(0.0, 10_000.0)],
        };
        assert!(!wrong.agrees_with(&f, 20_000));
        // Common content is removed exactly before converting to doubles.
        assert!(!wrong.agrees_with(&PolyZ::new(coefficients.clone()), 20_000));
        coefficients[2] = coefficients[2].add(&BigInt::one());
        let huge = PolyZ::new(coefficients);
        assert!(
            huge.derivative().real_roots().is_err(),
            "primitive coefficients exceed f64"
        );
        assert!(!wrong.agrees_with(&huge, 20_000));
    }

    #[test]
    fn fixed_probes_only_judge_the_sieve_window() {
        let scale = 1i128 << 80;
        for root in [-1000i64, 1000] {
            // The root R + 2^-80 rounds to R, where the exact norm is -1
            // but the model vanishes. That mismatch matters only when R
            // lies in the sieve window.
            let f = PolyZ::new(vec![
                BigInt::from_i128(-i128::from(root) * scale - 1),
                BigInt::from_i128(scale),
            ]);
            let model = NormModel {
                real: vec![root as f64],
                pairs: Vec::new(),
            };
            assert_eq!(f.evaluate(&BigInt::from_i64(root)), BigInt::from_i64(-1));
            assert!(
                model.agrees_with(&f, 64),
                "irrelevant fixed probe at {root} rejected model"
            );
            assert!(
                !model.agrees_with(&f, 1000),
                "an in-window mismatch must still reject the model"
            );
            for invalid_width in [-1, i64::MIN] {
                assert!(!model.agrees_with(&f, invalid_width));
            }
        }
    }

    /// Checks that `f` changes sign in a tight bracket around every root.
    fn assert_roots_are_roots(f: &PolyZ, roots: &[f64]) {
        for &root in roots {
            let scale = root.abs().max(1.0);
            // Not `as_f64`: the oracle must not share the conversion under test.
            let value = |x: f64| {
                let mut total = 0.0f64;
                for c in f.coefficients().iter().rev() {
                    let c: f64 = c.to_str_radix(10).parse().expect("finite");
                    total = total * x + c;
                }
                total
            };
            let low = value(root - scale * 1e-6 - 1e-9);
            let high = value(root + scale * 1e-6 + 1e-9);
            assert!(
                low == 0.0 || high == 0.0 || low.signum() != high.signum(),
                "no sign change around reported root {root}"
            );
        }
    }

    /// The norm agrees bit for bit with a sum-and-product reference: at an
    /// exact zero, at ordinary points, and where the product overflows.
    #[test]
    fn the_factor_logarithms_are_taken_only_out_of_range() {
        let model = NormModel {
            real: vec![-1.25, 0.5, 3_000.75],
            pairs: vec![
                (2.5, 7.0),
                (-40.0, 1e-3),
                (1e12, 1e12),
                (-1e12, 1e12),
                (1e15, 1e15),
            ],
        };
        let eager = |a: i64, b: i64| {
            let (a, b) = (a as f64, b as f64);
            let mut product = 1.0f64;
            let mut log_sum = 0.0f64;
            for root in &model.real {
                let difference = (a - b * root).abs();
                if difference == 0.0 {
                    return f64::NEG_INFINITY;
                }
                product *= difference;
                log_sum += difference.log2();
            }
            for (re, im) in &model.pairs {
                let real_part = a - b * re;
                let imaginary = b * im;
                let modulus = real_part * real_part + imaginary * imaginary;
                if modulus == 0.0 {
                    return f64::NEG_INFINITY;
                }
                product *= modulus;
                log_sum += modulus.log2();
            }
            if product.is_finite() && product > 0.0 {
                product.log2()
            } else {
                log_sum
            }
        };
        let points = [
            (1, 2),
            (1, 1),
            (-5, 3),
            (1_000_000, 1),
            (7, 1_000_000_000_000),
            (i64::MAX, i64::MAX),
        ];
        for (a, b) in points {
            let (got, want) = (model.log2_norm(a, b), eager(a, b));
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "({a}, {b}): {got} against {want}"
            );
        }
        assert_eq!(
            model.log2_norm(1, 2),
            f64::NEG_INFINITY,
            "a root of the model"
        );
        let far = model.log2_norm(i64::MAX, i64::MAX);
        assert!(
            far.is_finite() && far > 1_024.0,
            "past f64's range the sum stands: {far}"
        );
    }

    #[test]
    fn finds_the_roots_of_a_split_cubic() {
        // (x − 1)(x − 2)(x − 3) = x³ − 6x² + 11x − 6.
        let f = poly(&[-6, 11, -6, 1]);
        let roots = real_roots(&f);
        assert_eq!(roots.len(), 3, "expected three real roots, got {roots:?}");
        for (found, want) in roots.iter().zip([1.0, 2.0, 3.0]) {
            assert!((found - want).abs() < 1e-9, "{found} ≠ {want}");
        }
    }

    #[test]
    fn finds_the_single_root_of_an_irreducible_cubic() {
        // x³ + 3x − 7 has one real root and a conjugate pair.
        let f = poly(&[-7, 3, 0, 1]);
        let roots = real_roots(&f);
        assert_eq!(roots.len(), 1, "expected one real root, got {roots:?}");
        assert_roots_are_roots(&f, &roots);
    }

    #[test]
    fn finds_the_roots_of_a_quintic() {
        // (x+2)(x−1)(x−4)(x² + 1) — three real roots, one conjugate pair.
        let quintic = poly(&[8, -8, 2, -2, -3, 1]);
        let roots = real_roots(&quintic);
        assert_eq!(roots.len(), 3, "expected three real roots, got {roots:?}");
        assert_roots_are_roots(&quintic, &roots);
    }

    #[test]
    fn finds_the_small_real_root_of_a_base_m_cubic() {
        // f = x³ + 2x² − 143795x + 907531, the base-m polynomial for
        // 7737210821380255499, has a small real root near 6.3.
        let f = poly(&[907_531, -143_795, 2, 1]);
        let roots = real_roots(&f);
        assert_eq!(roots.len(), 3, "expected three real roots, got {roots:?}");
        assert_roots_are_roots(&f, &roots);
        assert!(
            roots.iter().any(|r| (r - 6.3).abs() < 0.5),
            "the small root near 6.3 was not found: {roots:?}"
        );
    }

    #[test]
    fn the_norm_really_does_dip_at_a_root() {
        // The premise of the module: at a = b·α the norm is far smaller than
        // nearby.
        let f = poly(&[907_531, -143_795, 2, 1]);
        let roots = real_roots(&f);
        let small = roots
            .iter()
            .copied()
            .find(|r| r.abs() < 100.0)
            .expect("a small root");

        let b = 287i64;
        let dip = (b as f64 * small).round() as i64;
        let bits_at = |a: i64| {
            super::super::polynomial_pair::homogeneous_value(&f, i128::from(a), i128::from(b))
                .magnitude()
                .bits()
        };

        let at_dip = bits_at(dip);
        let away = bits_at(dip + 5_000).min(bits_at(dip - 5_000));
        assert!(
            at_dip + 15 < away,
            "no dip: {at_dip} bits at the root against {away} bits away"
        );
    }

    #[test]
    fn the_floor_over_a_span_is_under_the_norm_at_each_of_its_points() {
        // A real root and a pair close to the axis, on spans that hold a
        // dip, straddle one and lie clear of both.
        let model = NormModel {
            real: vec![6.3],
            pairs: vec![(60.0, 0.0743), (-411.5, 290.0)],
        };
        for b in [1i64, 7, 287, 4_000] {
            for low in (-30_000i64..30_000).step_by(256) {
                let high = low + 255;
                let floor = model.log2_norm_floor(low, high, b);
                for a in low..=high {
                    let exact = model.log2_norm(a, b);
                    assert!(
                        floor <= exact,
                        "the floor {floor} over {low}..={high} is above {exact} at a = {a}, b = {b}"
                    );
                }
            }
        }
        // Clear of every root the floor is the nearer end's value.
        assert_eq!(
            model.log2_norm_floor(1_000, 1_255, 1),
            model.log2_norm(1_000, 1)
        );
    }

    #[test]
    fn a_displaced_feature_is_declined_for_the_right_reason() {
        // f has a near-double root at 10⁶ where |N| = 1 and no exact-integer
        // root to make log2_norm return −∞: a kept model must see the dip.
        let f = PolyZ::new(vec![
            "2000000999998000001".parse().expect("digits"),
            "-3000001999998".parse().expect("digits"),
            BigInt::from_i64(1),
            BigInt::from_i64(1),
        ]);
        assert_eq!(
            super::super::polynomial_pair::homogeneous_value(&f, 1_000_000, 1)
                .magnitude()
                .to_u64(),
            Some(1),
            "premise: |N(10⁶, 1)| = 1"
        );
        assert!(
            !f.evaluate(&BigInt::from_i64(-2_000_001)).is_zero(),
            "premise: the third root is not an exact f64 integer"
        );

        let model = build(&f, 60_000, 12_000_000);
        if !model.is_empty() {
            let modelled = model.log2_norm(1_000_000, 1);
            assert!(
                modelled < 6.0,
                "kept a model claiming {modelled} bits where the norm is 1 bit"
            );
        }
    }

    #[test]
    fn a_misresolved_near_double_root_is_declined() {
        // Roots −2000001 and 1000000 ± 5.8e−4: f64 cannot separate the
        // near-double pair, and a misplaced one still has the right root
        // count. The model must be declined or be right at 10⁶.
        let f = PolyZ::new(vec![
            "2000000999999999999".parse().expect("digits"),
            "-3000002000000".parse().expect("digits"),
            BigInt::from_i64(1),
            BigInt::from_i64(1),
        ]);
        assert_eq!(
            super::super::polynomial_pair::homogeneous_value(&f, 1_000_000, 1)
                .magnitude()
                .to_u64(),
            Some(1),
            "the premise: |N(10^6, 1)| = 1"
        );

        let model = build(&f, 60_000, 12_000_000);
        if !model.is_empty() {
            let modelled = model.log2_norm(1_000_000, 1);
            assert!(
                modelled < 6.0,
                "kept a model claiming {modelled} bits where the norm is 1 bit"
            );
        }
    }

    #[test]
    fn the_real_ladder_polynomials_keep_their_models() {
        // A validator that rejects correct models slows the sieve silently.
        use crate::gnfs::polynomial_selection;
        for text in [
            "7737210821380255499",
            "403731070084942565945717",
            "49650422165633017980590555563",
            "2653376516633118474876000170573281",
            "171205007058259241210811892556914457147",
            "16460086406462558636263720979084051803025449",
            "661236903554928973",
        ] {
            let n: rump::BigUint = text.parse().expect("digits");
            // The base-m cubic explicitly, not whatever `select` would pick.
            let Some(setup) =
                polynomial_selection::for_degree(&n, 3, crate::Parallelism::Available)
            else {
                panic!("{text}: no polynomial");
            };
            let model = build(setup.algebraic(), 60_000, 12_000_000);
            assert!(!model.is_empty(), "{text}: model declined");
            assert_eq!(
                model.real.len() + 2 * model.pairs.len(),
                setup.degree(),
                "{text}: model does not account for every root"
            );
        }
    }

    #[test]
    fn base_m_models_survive_at_cubic_and_quintic_sizes() {
        use crate::gnfs::polynomial_selection;
        let mut checked = 0;
        for digits in [65usize, 74, 83, 92, 103] {
            // A composite of about this many digits, odd and not a square.
            let mut text = String::from("1");
            text.push_str(&"3".repeat(digits - 2));
            text.push('9');
            let n: rump::BigUint = text.parse().expect("digits");
            let degree = if digits < 90 { 3 } else { 5 };
            let Some(setup) =
                polynomial_selection::for_degree(&n, degree, crate::Parallelism::Available)
            else {
                continue;
            };
            let model = build(setup.algebraic(), 60_000, 12_000_000);
            assert!(
                !model.is_empty(),
                "{digits} digits (degree {}): model declined",
                setup.degree()
            );
            assert_eq!(
                model.real.len() + 2 * model.pairs.len(),
                setup.degree(),
                "{digits} digits: root count does not match the degree"
            );
            checked += 1;
        }
        assert!(checked >= 4, "only {checked} sizes exercised");
    }

    /// A root at `value` claiming `error` as its forward-error estimate.
    fn root(value: f64, imaginary: f64, error: f64) -> ApproximateRoot {
        ApproximateRoot {
            real: value,
            imaginary,
            forward_error: error,
        }
    }

    fn factorization(real: Vec<ApproximateRoot>, pairs: Vec<ApproximateRoot>) -> RealFactorization {
        RealFactorization {
            leading: 1.0,
            real_roots: real,
            conjugate_pairs: pairs,
        }
    }

    #[test]
    fn accuracy_is_judged_in_sieve_positions_and_not_in_residual() {
        let (max_b, half_width) = (60_000i64, 12_000_000i64);

        // 1e-12 of root error over 60 000 lines is 6e-8 of a position.
        assert!(
            roots_are_roots(
                &factorization(vec![root(1.0, 0.0, 1e-12)], Vec::new()),
                max_b,
                half_width
            ),
            "a root good to 6e-8 positions was rejected"
        );

        // 1e-3 over the same 60 000 lines is sixty positions out, so the dip
        // the sieve is told to expect is nowhere near where it is.
        assert!(
            !roots_are_roots(
                &factorization(vec![root(1.0, 0.0, 1e-3)], Vec::new()),
                max_b,
                half_width
            ),
            "a root sixty positions out was accepted"
        );

        // A conjugate pair is judged by the same rule: its dip is as sharp as
        // a real root's, so its position matters as much.
        assert!(
            !roots_are_roots(
                &factorization(Vec::new(), vec![root(1.0, 0.5, 1e-3)]),
                max_b,
                half_width
            ),
            "an inaccurate conjugate pair was accepted"
        );
    }

    #[test]
    fn the_verdict_does_not_depend_on_the_order_of_the_roots() {
        // An infinite forward error (underflowed derivative) must decline the
        // model wherever it sits in the list.
        let (max_b, half_width) = (60_000i64, 12_000_000i64);
        let blind = root(1.0, 0.0, f64::INFINITY);
        let fine = root(2.0, 0.0, 1e-12);
        let first = factorization(vec![blind, fine], Vec::new());
        let second = factorization(vec![fine, blind], Vec::new());
        assert_eq!(
            roots_are_roots(&first, max_b, half_width),
            roots_are_roots(&second, max_b, half_width),
            "the verdict changed when the list was reordered"
        );
        assert!(
            !roots_are_roots(&first, max_b, half_width),
            "a root whose position f64 cannot determine must decline the model"
        );
    }

    #[test]
    fn a_root_that_places_no_dip_is_not_charged_for_accuracy() {
        // A 128-digit base-m cubic has roots whose dips fall outside the
        // window for every b; the model must still be kept.
        use crate::gnfs::polynomial_selection;
        let mut text = String::from("1");
        text.push_str(&"3".repeat(126));
        text.push('9');
        let n: rump::BigUint = text.parse().expect("digits");
        let Some(setup) = polynomial_selection::for_degree(&n, 3, crate::Parallelism::Available)
        else {
            panic!("no cubic polynomial");
        };

        let (max_b, half_width) = (60_000i64, 12_000_000i64);
        let model = build(setup.algebraic(), max_b, half_width);
        assert!(
            !model.is_empty(),
            "a 128-digit cubic model was declined over roots that place no dip"
        );

        // The premise: some root really is beyond the window.
        let far = model
            .real
            .iter()
            .map(|r| r.abs())
            .chain(model.pairs.iter().map(|(re, im)| re.hypot(*im)))
            .fold(0.0f64, f64::max);
        assert!(
            far > half_width as f64,
            "premise: a root should lie outside the window, largest was {far}"
        );
    }

    #[test]
    fn bisection_resolves_finely_enough_for_the_sieve() {
        // An error ε in a root becomes b·ε positions, so the roots must place
        // the exact local minimum even at b = 60 000.
        let f = PolyZ::new(vec![
            "1617957931005627".parse().expect("digits"),
            "3120112030163687".parse().expect("digits"),
            BigInt::from_i64(2),
            BigInt::from_i64(1),
        ]);
        let roots = real_roots(&f);
        assert!(!roots.is_empty(), "no real root found");

        for root in &roots {
            for b in [1i64, 7_605, 60_000] {
                let centre = (b as f64 * root).round() as i64;
                let at_centre = super::super::polynomial_pair::homogeneous_value(
                    &f,
                    i128::from(centre),
                    i128::from(b),
                )
                .magnitude()
                .bits();
                for offset in [-2i64, -1, 1, 2] {
                    let nearby = super::super::polynomial_pair::homogeneous_value(
                        &f,
                        i128::from(centre + offset),
                        i128::from(b),
                    )
                    .magnitude()
                    .bits();
                    assert!(
                        at_centre <= nearby,
                        "b = {b}: a = {centre} ({at_centre} bits) is not the local minimum; \
                         a = {} has {nearby}",
                        centre + offset
                    );
                }
            }
        }
    }

    #[test]
    fn a_well_separated_polynomial_is_kept() {
        // Validation must not be so strict that it throws away good models.
        for coefficients in [
            &[-7i64, 3, 0, 1][..],      // one real root, a clean pair
            &[-6, 11, -6, 1],           // three real roots
            &[907_531, -143_795, 2, 1], // the 19-digit base-m polynomial
            &[435_601, -10_920, 1, 1],  // the near-real pair case
        ] {
            let f = poly(coefficients);
            assert!(
                !build(&f, 60_000, 12_000_000).is_empty(),
                "declined a well-separated polynomial: {coefficients:?}"
            );
        }
    }

    #[test]
    fn a_polynomial_too_large_for_f64_yields_no_model() {
        // The caller must fall back rather than get nonsense.
        let enormous = PolyZ::new(vec![
            "1".repeat(400).parse().expect("digits"),
            BigInt::from_i64(1),
        ]);
        assert!(real_roots(&enormous).is_empty());
    }
}
