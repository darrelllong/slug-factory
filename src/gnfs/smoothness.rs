//! The chance that a sieve value is a relation: Dickman's `ρ` and the
//! semismoothness probability of the large-prime variation, including the
//! product bound the sieve and the confirmation share.
//!
//! What is modelled is a random integer of the value's size, and the
//! event is the factor shape confirmation admits: smooth below the bound
//! but for at most two primes under the cap, their product under the
//! product bound. The sieve's values are norms, with the roots' bias and
//! the special `q`'s conditioning, and the sieve keeps a value only where
//! its rounded logs and its leftover work admit it; so these are
//! heuristic estimates of acceptance, not its probability. Five errors are
//! kept apart: the recurrence's rounding, bounded in fixed point
//! ([`DICKMAN_FIXED_BITS`]); the series' truncation, bounded by its
//! residual ([`dickman_series`]); the doubles' conversion and evaluation,
//! bounded relative ([`dickman_rho`]); the quadrature's, a midpoint rule on
//! a fixed grid (`CONFIG.score.semismooth_grid`), not bounded; and the model's, the
//! gap to the sieve's own values, which only a run measures.

use super::config::CONFIG;
use rump::{BigInt, BigUint, Sign};

/// Dickman's function `ρ(u)`: the asymptotic probability that a random
/// integer below `x` is `x^{1/u}`-smooth.
///
/// Dickman, *On the frequency of numbers containing prime factors of a
/// certain relative magnitude*, Arkiv för Matematik, Astronomi och Fysik
/// 22A (1930): the delay differential equation `u·ρ′(u) = −ρ(u − 1)` with
/// `ρ(u) = 1` on `[0, 1]`. On each unit interval `ρ` is a power series, as in
/// Marsaglia, Zaman & Marsaglia, *Numerical solution of some classical
/// differential-difference equations*, Math. Comp. 53 (1989), 191–198; see
/// [`dickman_series`]. Zero past the last interval whose left end is a
/// normal double.
///
/// The coefficients are the truncated series' to within the fixed-point
/// bound of [`DICKMAN_FIXED_BITS`], then rounded to doubles within two
/// ulps each ([`to_double`]); the truncated series is within `(K − 1)·R*`
/// of `ρ` over the `K` intervals, below `2^{−1083}` (see
/// [`dickman_series`]), and the tests compare with published values and
/// the integral equation besides. Evaluating the doubles by Horner returns
/// `ρ(u)` within `2⁻³⁹` relative for every double `u` in `(1, K]`, under
/// round-to-nearest with gradual underflow: `u − (k − ½)` is exact, the two
/// within a factor of two (Sterbenz); each rounding is within `v|z| + h`
/// for `v = 2⁻⁵³` and `h = 2⁻¹⁰⁷⁵`, half the least subnormal; and the test
/// `the_doubles_evaluate_rho_within_its_relative_error` carries that
/// through each interval's steps as an outward envelope, with the
/// conversion, the omitted tail, the fixed-point and truncation bounds,
/// against `ρ` at the interval's right end, its least value. The bound is
/// about `k·ln k` times `ε` at `u = k`, the terms being as large as
/// `ρ(k − 1)`. Past `K` the result is zero, an absolute error of at most
/// `ρ(K)`.
fn dickman_rho(u: f64) -> f64 {
    if u <= 0.0 {
        return if u == 0.0 { 1.0 } else { 0.0 };
    }
    if u <= 1.0 {
        return 1.0;
    }
    // Interval k covers (k − 1, k] and is held at index k − 1.
    let k = u.ceil();
    let Some(coefficients) = dickman_series().get(k as usize - 1) else {
        return 0.0;
    };
    let eta = u - (k - 0.5);
    coefficients.iter().rev().fold(0.0, |sum, &c| sum * eta + c)
}

/// Bits below the binary point of the fixed-point recurrence in
/// [`dickman_series`]: `1022 + 53`, so that an absolute error of a unit is
/// under half an ulp of the least normal double, plus `17` guard bits for
/// the error the recurrence accumulates. Each division truncates by under a
/// unit and each shift at `η = ±½` by under one more; carried through all
/// 128 intervals as an integer bound, by the test
/// `the_fixed_point_error_stays_inside_its_guard_bits`, they stay below
/// `2¹⁷` units. In doubles the same recurrence is off by `10⁻⁶` relative at
/// `u = 10`: its absolute error does not grow, but `ρ` falls like `u⁻ᵘ`.
const DICKMAN_FIXED_BITS: usize = 1022 + 53 + 17;

/// Terms of the fixed-point series: the least `M` with `3⁻ᴹ ≤ 2^{−P}` for
/// `P` = [`DICKMAN_FIXED_BITS`], since the terms at `|η| ≤ ½` fall as `3⁻ᵐ`.
fn dickman_terms() -> usize {
    (DICKMAN_FIXED_BITS as f64 * std::f64::consts::LN_2 / 3f64.ln()).ceil() as usize
}

/// The coefficients of `ρ` on each unit interval, built once: index `k − 1`
/// holds `c₀, c₁, …` with `ρ(k − ½ + η) = Σ cₘ·ηᵐ` for `|η| ≤ ½`.
///
/// About the midpoint, so both ends are reached. On `(k − 1, k]` `ρ` is
/// analytic away from the integers `0 … k − 2`, the nearest of them `3/2`
/// from the midpoint, so the terms at `|η| ≤ ½` fall as `3⁻ᵐ`.
///
/// With `ρ(u − 1)` the previous interval's series at the same `η`
/// (coefficients `c′ₘ`), `(k − ½ + η)·ρ′ = −ρ(u − 1)` gives, at `ηᵐ`,
/// `(k − ½)(m + 1)·c_{m+1} + m·cₘ = −c′ₘ`. That fixes `c₁, c₂, …` without
/// `c₀`, which continuity then gives: `ρ(k − 1)` is the previous series at
/// `η = ½` and this one at `η = −½`. The recurrence runs in fixed point
/// ([`DICKMAN_FIXED_BITS`]) while `ρ(k − 1)` is a normal double; each
/// interval keeps as doubles the terms whose omitted rest is at most a
/// quarter of the ulp of `ρ` at the interval's right end, its least value,
/// decided in the fixed point ([`kept_terms`]).
///
/// Three errors are separate. The fixed-point arithmetic's, bounded by
/// [`DICKMAN_FIXED_BITS`]. The series' truncation at [`dickman_terms`]: the
/// recurrence leaves the delay equation's residual of the exact `M`-term
/// polynomial `p_k` in its top coefficient alone,
/// `u·p′_k(u) + p_{k−1}(u − 1) = ((M − 1)·c_{k,M−1} + c_{k−1,M−1})·η^{M−1}`,
/// every lower coefficient cancelling by the recurrence, so the residual
/// on interval `k` is at most `R_k = |(M − 1)·c_{k,M−1} + c_{k−1,M−1}| /
/// 2^{M−1}` for `|η| ≤ ½`; with `e_k = p_k − ρ` continuous at the integers,
/// `u·e′_k(u) = r_k(u) − e_{k−1}(u − 1)` integrates to
/// `E_k ≤ E_{k−1}·k/(k − 1) + R*/(k − 1)` for `R*` the largest residual,
/// whence `E_K ≤ (K − 1)·R*` from `E_1 = 0`. An outward integer envelope on
/// the coefficients bounds `R*`; the test
/// `the_series_truncation_is_bounded_by_its_top_residual` carries it
/// through the `K` intervals and finds `(K − 1)·R*` below `2^{−1083}`. The
/// tests compare the result with published values and the integral
/// equation besides. And the doubles', in [`dickman_rho`].
fn dickman_series() -> &'static [Vec<f64>] {
    use std::sync::OnceLock;
    static SERIES: OnceLock<Vec<Vec<f64>>> = OnceLock::new();
    SERIES.get_or_init(|| {
        dickman_fixed()
            .iter()
            .map(|coefficients| {
                coefficients[..kept_terms(coefficients)]
                    .iter()
                    .map(to_double)
                    .collect()
            })
            .collect()
    })
}

/// The fixed-point series of every interval whose left end is a normal
/// double, index `k − 1` holding interval `k`'s `M` coefficients scaled by
/// `2^P` ([`DICKMAN_FIXED_BITS`]): the recurrence of [`dickman_series`],
/// computed afresh at each call, which the series takes once.
fn dickman_fixed() -> Vec<Vec<BigInt>> {
    let terms = dickman_terms();
    let least_normal = {
        let mut least = BigUint::one();
        least.shl_bits(DICKMAN_FIXED_BITS - 1022);
        BigInt::from_biguint(least)
    };
    let mut one = BigUint::one();
    one.shl_bits(DICKMAN_FIXED_BITS);
    let mut first = vec![BigInt::zero(); terms];
    first[0] = BigInt::from_biguint(one);
    let mut fixed = vec![first];
    loop {
        let previous = fixed.last().expect("the first interval");
        let left = at_half(previous, Sign::Positive);
        if left.sign() != Sign::Positive || left.magnitude() < least_normal.magnitude() {
            break;
        }
        let twice_centre = 2 * fixed.len() as u64 + 1;
        let mut next = vec![BigInt::zero(); terms];
        for m in 0..terms - 1 {
            let sum = previous[m].add(&next[m].mul(&BigInt::from_i64(m as i64)));
            // −2·sum / ((2k − 1)(m + 1)), doubled before the division so
            // that it truncates once, by under a unit, toward zero.
            let doubled = sum.add(&sum);
            let (quotient, _) = doubled
                .magnitude()
                .div_rem_u64(twice_centre * (m as u64 + 1));
            let sign = match sum.sign() {
                Sign::Positive => Sign::Negative,
                _ => Sign::Positive,
            };
            next[m + 1] = BigInt::from_parts(sign, quotient);
        }
        next[0] = left.sub(&at_half(&next, Sign::Negative));
        fixed.push(next);
    }
    fixed
}

/// How many of an interval's fixed-point coefficients the doubles keep: the
/// terms whose omitted rest, `Σ_{m ≥ kept} |cₘ|·2^{−m}` at `|η| ≤ ½` with
/// each term rounded up, is at most a quarter of the ulp of `ρ` at the
/// interval's right end, its least value ([`quarter_ulp_units`]). Exact in
/// the fixed point: neither the relative epsilon, which is up to twice the
/// ulp's spacing, nor an underflow of the threshold decides it.
fn kept_terms(coefficients: &[BigInt]) -> usize {
    let quarter_ulp = quarter_ulp_units(&at_half(coefficients, Sign::Positive));
    let mut rest = BigUint::zero();
    let mut kept = coefficients.len();
    while kept > 1 {
        let with_next = rest.add(&shifted_up(coefficients[kept - 1].magnitude(), kept - 1));
        if with_next > quarter_ulp {
            break;
        }
        rest = with_next;
        kept -= 1;
    }
    kept
}

/// A quarter of the ulp of the double nearest a fixed-point value, in units
/// of `2^{−P}`, from the value's own exponent: `2^{e−54}` for a normal double
/// of exponent `e`, which has `e + 1 + P` fixed bits, so `2^{b−55}` units for
/// `b` those bits; and `2^{−1076}` past the normal range, where the ulp is
/// `2^{−1074}`, so `2^{P−1076}` units. A value at a power of two rounds to a
/// double no smaller, whose ulp is no smaller, so this never overstates.
fn quarter_ulp_units(value: &BigInt) -> BigUint {
    let bits = value.magnitude().bits();
    let mut quarter = BigUint::one();
    if bits >= DICKMAN_FIXED_BITS - 1021 {
        quarter.shl_bits(bits - 55);
    } else {
        quarter.shl_bits(DICKMAN_FIXED_BITS - 1076);
    }
    quarter
}

/// `⌈value / 2^shift⌉`.
fn shifted_up(value: &BigUint, shift: usize) -> BigUint {
    let mut shifted = value.clone();
    shifted.shr_bits(shift);
    let mut back = shifted.clone();
    back.shl_bits(shift);
    if back < *value {
        shifted = shifted.add(&BigUint::one());
    }
    shifted
}

/// A fixed-point series at `η = ½` (`Sign::Positive`) or `η = −½`, exactly up
/// to the final shift: `Σ ±cₘ·2^{M−1−m}` by Horner, then over `2^{M−1}`.
fn at_half(coefficients: &[BigInt], side: Sign) -> BigInt {
    let mut sum = BigInt::zero();
    for (m, c) in coefficients.iter().enumerate() {
        sum = sum.add(&sum);
        sum = if side == Sign::Negative && m % 2 == 1 {
            sum.sub(c)
        } else {
            sum.add(c)
        };
    }
    let mut magnitude = sum.magnitude().clone();
    magnitude.shr_bits(coefficients.len() - 1);
    BigInt::from_parts(sum.sign(), magnitude)
}

/// A fixed-point value as a double within two units in its last place: the
/// top 64 bits, truncated, rounded to the double's 53, then the scale in
/// two factors so that neither underflows on its own, exact unless the
/// result is subnormal.
fn to_double(value: &BigInt) -> f64 {
    let mut magnitude = value.magnitude().clone();
    let shift = magnitude.bits().saturating_sub(64);
    magnitude.shr_bits(shift);
    let exponent = shift as i32 - DICKMAN_FIXED_BITS as i32;
    let double =
        magnitude.to_f64_lossy() * 2f64.powi(exponent / 2) * 2f64.powi(exponent - exponent / 2);
    if value.sign() == Sign::Negative {
        -double
    } else {
        double
    }
}

/// The probability that a number of natural logarithm `ln_n` is smooth
/// over the primes below `e^ln_bound` up to at most `large_primes` prime
/// factors, each below `e^ln_cap` and with their product below
/// `e^ln_product`, in the heuristic where the largest prime factors of a
/// random number are distributed as Dickman's `ρ` says.
///
/// With `x = ln n` and `b = ln bound`, a number with no prime factor above
/// the bound has probability `ρ(x/b)`; one whose primes above the bound
/// are exactly one, near `e^s`, has density `ρ((x − s)/b)·ds/s` in `s`
/// (a prime near `e^s` in an interval of logarithmic width `ds` with
/// probability `ds/s`, the prime number theorem); two, near `e^{s₁}` and
/// `e^{s₂}` with `s₁ ≤ s₂`, `ρ((x − s₁ − s₂)/b)·ds₁ds₂/(s₁s₂)`. The
/// sum over the admitted counts, with `s` over `(b, ln cap]`, is the
/// semismoothness probability of Bach & Peralta (*Asymptotic
/// semismoothness probabilities*, Math. Comp. 65 (1996), 1701–1715),
/// whose `G(α, β)` is the `large_primes = 1` case in their normalisation;
/// the two-prime term is the same integral one dimension up (Lambert,
/// *Computational aspects of discrete logarithms*, PhD thesis, University
/// of Waterloo, 1996). Integrated with the midpoint rule on a grid of
/// `CONFIG.score.semismooth_grid` points a dimension, a cell counted whole where its
/// midpoint leaves a smooth remainder and, for the product bound, where
/// its midpoint lies within it.
///
/// This, not `ρ` at the bound or the cap, is the model's chance of the
/// factor shape the sieve accepts, for a random integer of the value's
/// size (see the module's head for what that leaves out). The product
/// bound binds only for two primes and only between the base squared and
/// the cap squared, where it must be modelled because the sieve and
/// confirmation enforce it. `large_primes` is 0, 1 or 2, the shapes
/// confirmation admits; more is not modelled and is refused.
pub(super) fn semismooth_probability(
    ln_n: f64,
    ln_bound: f64,
    ln_cap: f64,
    ln_product: f64,
    large_primes: usize,
) -> f64 {
    assert!(
        large_primes <= 2,
        "{large_primes} large primes a side: the model has at most two"
    );
    if !(ln_n.is_finite() && ln_bound.is_finite() && ln_cap.is_finite())
        || ln_bound <= 0.0
        || (large_primes == 2 && ln_product.is_nan())
    {
        return 0.0;
    }
    if ln_n <= 0.0 {
        return 1.0;
    }
    let smooth = |ln_rest: f64| dickman_rho(ln_rest / ln_bound);
    let mut total = smooth(ln_n);
    let (low, high) = (ln_bound, ln_cap.min(ln_n));
    if large_primes == 0 || high <= low {
        return total;
    }
    let grid = CONFIG.score.semismooth_grid;
    let width = (high - low) / grid as f64;
    let node = |k: usize| low + (k as f64 + 0.5) * width;
    // One large prime.
    for k in 0..grid {
        let s = node(k);
        total += smooth(ln_n - s) * width / s;
    }
    if large_primes == 2 {
        // Two, ordered s₁ ≤ s₂: the unordered pair counted once, and
        // their product within the bound. Every midpoint is below the cap,
        // so a bound at the cap squared or above never breaks.
        for k1 in 0..grid {
            let s1 = node(k1);
            for k2 in k1..grid {
                let s2 = node(k2);
                if s1 + s2 > ln_product {
                    break;
                }
                let rest = ln_n - s1 - s2;
                if rest < 0.0 {
                    break;
                }
                let cell = if k1 == k2 { 0.5 } else { 1.0 };
                total += smooth(rest) * cell * width * width / (s1 * s2);
            }
        }
    }
    total.min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    use rump::number_theory::primes_below;

    #[test]
    fn dickman_reproduces_the_published_values() {
        // ρ(2) = 1 − ln 2 exactly; the rest from van de Lune & Wattel's
        // tabulation, each to half a unit in its last published digit.
        assert!((dickman_rho(2.0) - (1.0 - std::f64::consts::LN_2)).abs() < 1e-15);
        for &(u, expected, half_unit) in &[
            (1.0, 1.0, 0.0),
            (3.0, 0.048_608_388_3, 0.5e-10),
            (4.0, 0.004_910_925_6, 0.5e-10),
            (5.0, 0.000_354_724_7, 0.5e-10),
            (10.0, 2.770_17e-11, 0.5e-16),
        ] {
            let got = dickman_rho(u);
            assert!(
                (got - expected).abs() <= half_unit,
                "rho({u}) = {got}, expected {expected}"
            );
        }
    }

    /// The fixed-point recurrence's error, carried as integer upper bounds
    /// in units of `2^{−P}` exactly as [`dickman_series`] computes: a new
    /// coefficient's error is its inputs' error over the divisor, rounded
    /// up, plus one for the truncation; a series at `η = ±½` adds its
    /// coefficients' errors times `2⁻ᵐ`, rounded up term by term, plus one
    /// for the shift; `c₀` takes one such evaluation of each neighbour. The
    /// bound on any evaluation must stay inside the guard bits.
    #[test]
    fn the_fixed_point_error_stays_inside_its_guard_bits() {
        const GUARD_BITS: u32 = 17;
        let terms = dickman_terms();
        let intervals = dickman_series().len();
        // Σ eₘ·2⁻ᵐ by Horner from the top, each halving rounded up.
        let at_half = |errors: &[u64]| {
            errors
                .iter()
                .rev()
                .fold(0u64, |sum, &e| e + sum.div_ceil(2))
        };
        let mut previous = vec![0u64; terms];
        let mut worst = 0u64;
        for index in 1..intervals {
            let twice_centre = 2 * index as u64 + 1;
            let mut next = vec![0u64; terms];
            for m in 0..terms - 1 {
                let input = 2 * (previous[m] + m as u64 * next[m]);
                next[m + 1] = input.div_ceil(twice_centre * (m as u64 + 1)) + 1;
            }
            next[0] = at_half(&previous) + 1 + at_half(&next) + 1;
            worst = worst.max(at_half(&next) + 1);
            previous = next;
        }
        assert!(
            worst < 1 << GUARD_BITS,
            "{worst} units against 2^{GUARD_BITS} over {intervals} intervals"
        );
        assert_eq!(DICKMAN_FIXED_BITS, 1022 + 53 + GUARD_BITS as usize);
    }

    /// The series' truncation, bounded: an outward integer envelope on the
    /// exact coefficients, `U ≥ 2^P·|c|`, carried through every interval by
    /// the recurrence with each division rounded up and the constant term
    /// from continuity, bounds each interval's residual
    /// `R_k ≤ ((M − 1)·U_{k,M−1} + U_{k−1,M−1}) / 2^{M−1}` in units of
    /// `2^{−P}`, and `(K − 1)·R*` is the truncation over `[0, K]`
    /// ([`dickman_series`]). At the series' own `P`, `M` and `K` it is below
    /// `2^9` units, that is below `2^{−1083}`.
    #[test]
    fn the_series_truncation_is_bounded_by_its_top_residual() {
        let terms = dickman_terms();
        let intervals = dickman_series().len();
        let ceil_div = |n: &BigUint, d: u64| -> BigUint {
            let (quotient, remainder) = n.div_rem_u64(d);
            if remainder == 0 {
                quotient
            } else {
                quotient.add(&BigUint::one())
            }
        };
        // ⌈Σ Uₘ·2⁻ᵐ⌉ by Horner from the top, each halving rounded up.
        let at_half = |envelope: &[BigUint]| -> BigUint {
            envelope
                .iter()
                .rev()
                .fold(BigUint::zero(), |sum, u| u.add(&ceil_div(&sum, 2)))
        };
        let mut previous = vec![BigUint::zero(); terms];
        previous[0] = {
            let mut scale = BigUint::one();
            scale.shl_bits(DICKMAN_FIXED_BITS);
            scale
        };
        let mut worst = BigUint::zero();
        for index in 1..intervals {
            let twice_centre = 2 * index as u64 + 1;
            let mut next = vec![BigUint::zero(); terms];
            for m in 0..terms - 1 {
                let sum = previous[m].add(&next[m].mul(&BigUint::from_u64(m as u64)));
                next[m + 1] = ceil_div(&sum.add(&sum), twice_centre * (m as u64 + 1));
            }
            next[0] = at_half(&previous).add(&at_half(&next));
            // The residual's coefficient, over 2^{M−1} for |η| ≤ ½, rounded up.
            let top = next[terms - 1]
                .mul(&BigUint::from_u64(terms as u64 - 1))
                .add(&previous[terms - 1]);
            let mut residual = top.clone();
            residual.shr_bits(terms - 1);
            let mut back = residual.clone();
            back.shl_bits(terms - 1);
            if back < top {
                residual = residual.add(&BigUint::one());
            }
            if residual > worst {
                worst = residual;
            }
            previous = next;
        }
        let truncation = worst.mul(&BigUint::from_u64(intervals as u64 - 1));
        assert!(
            truncation.bits() <= 9,
            "{truncation} units of 2^-{DICKMAN_FIXED_BITS} over {intervals} intervals of {terms} terms"
        );
    }

    /// The doubles kept omit a tail of at most a quarter of the ulp of `ρ`
    /// at the interval's right end, exactly in the fixed point, on every
    /// interval including the last, whose right end is subnormal; and the
    /// quarter ulp taken from the fixed value's exponent is at most the
    /// nearest double's own, `next_up` less the value, and at least half
    /// of it.
    #[test]
    fn the_doubles_omit_at_most_a_quarter_ulp_of_the_least_value() {
        let fixed = dickman_fixed();
        let series = dickman_series();
        assert_eq!(fixed.len(), series.len());
        assert!(fixed.len() >= 128, "{} intervals", fixed.len());
        for (index, (coefficients, doubles)) in fixed.iter().zip(series).enumerate() {
            let least = at_half(coefficients, Sign::Positive);
            let quarter = quarter_ulp_units(&least);
            let least_double = to_double(&least);
            let mut expected = BigUint::one();
            if least_double.is_normal() {
                // The spacing is a power of two: its exponent from its bits,
                // a subnormal spacing's from its mantissa.
                let spacing = least_double.next_up() - least_double;
                let bits = spacing.to_bits();
                let field = (bits >> 52) & 0x7ff;
                let exponent: i64 = if field == 0 {
                    i64::from((bits & ((1u64 << 52) - 1)).trailing_zeros()) - 1074
                } else {
                    field as i64 - 1023
                };
                let shift = exponent - 2 + DICKMAN_FIXED_BITS as i64;
                expected.shl_bits(usize::try_from(shift).expect("a positive shift"));
            } else {
                expected.shl_bits(DICKMAN_FIXED_BITS - 1076);
            }
            assert!(
                quarter <= expected,
                "interval {}: the quarter ulp overstates",
                index + 1
            );
            assert!(
                expected <= quarter.add(&quarter),
                "interval {}: the quarter ulp understates by more than half",
                index + 1
            );
            let tail = (doubles.len()..coefficients.len()).fold(BigUint::zero(), |sum, m| {
                sum.add(&shifted_up(coefficients[m].magnitude(), m))
            });
            assert!(
                tail <= quarter,
                "interval {}: the omitted tail passes a quarter ulp",
                index + 1
            );
            assert!(!doubles.is_empty());
        }
    }

    /// A double exactly, in units of `2^{−P}`.
    fn double_units(value: f64) -> BigInt {
        let bits = value.to_bits();
        let field = (bits >> 52) & 0x7ff;
        let mut mantissa = BigUint::from_u64(bits & ((1u64 << 52) - 1));
        let exponent = if field == 0 {
            -1074
        } else {
            mantissa = mantissa.add(&BigUint::from_u64(1 << 52));
            field as i64 - 1075
        };
        let shift = exponent + DICKMAN_FIXED_BITS as i64;
        mantissa.shl_bits(usize::try_from(shift).expect("a double's unit is above 2^-P"));
        let sign = if value.is_sign_negative() {
            Sign::Negative
        } else {
            Sign::Positive
        };
        BigInt::from_parts(sign, mantissa)
    }

    /// The doubles' evaluation returns `ρ(u)` within `2⁻³⁹` relative on
    /// every interval past the first ([`dickman_rho`]). In units of
    /// `2^{−P−64}`, rounded up at every step: Horner from the top with `A`
    /// bounding the computed suffix and `E` its error against the exact
    /// polynomial of the doubles, a product then a sum each within
    /// `v|z| + h`, so `E′ = E/2 + v|a| + v(2 + v)A/2 + (2 + v)h` and
    /// `A′ = (1 + v)(|a| + (1 + v)A/2 + h) + h`, every `|a|` allowed its two
    /// ulps over the fixed coefficient; the conversion's two ulps each,
    /// weighted by `2⁻ᵐ`; the omitted tail; the recurrence's `2¹⁷` units
    /// and the truncation's `2⁹`; against the right end's fixed value less
    /// those. Each kept double is checked within its two ulps, and the
    /// suffix below two, so no step overflows.
    #[test]
    fn the_doubles_evaluate_rho_within_its_relative_error() {
        const EXTRA: usize = 64;
        const V: usize = 53;
        const RELATIVE_BITS: usize = 39;
        let fixed = dickman_fixed();
        let series = dickman_series();
        let power = |bits: usize| {
            let mut power = BigUint::one();
            power.shl_bits(bits);
            power
        };
        let h = power(DICKMAN_FIXED_BITS + EXTRA - 1075);
        let sum_roundings = h.add(&h).add(&shifted_up(&h, V));
        let fixed_and_truncation = power(17 + EXTRA).add(&power(9 + EXTRA));
        for (index, (coefficients, doubles)) in fixed.iter().zip(series).enumerate().skip(1) {
            let kept = doubles.len();
            let two_ulps = |m: usize| {
                let mut two_ulps = quarter_ulp_units(&coefficients[m]);
                two_ulps.shl_bits(3);
                two_ulps
            };
            let allowance: Vec<BigUint> = (0..kept)
                .map(|m| {
                    let off = double_units(doubles[m]).sub(&coefficients[m]);
                    assert!(
                        *off.magnitude() <= two_ulps(m),
                        "interval {}: coefficient {m} is off by more than two ulps",
                        index + 1
                    );
                    let mut bound = coefficients[m].magnitude().add(&two_ulps(m));
                    bound.shl_bits(EXTRA);
                    bound
                })
                .collect();
            let mut suffix = allowance[kept - 1].clone();
            let mut error = BigUint::zero();
            for bound in allowance[..kept - 1].iter().rev() {
                error = shifted_up(&error, 1)
                    .add(&shifted_up(bound, V))
                    .add(&shifted_up(&suffix, V))
                    .add(&shifted_up(&suffix, 2 * V + 1))
                    .add(&sum_roundings);
                let inner = bound
                    .add(&shifted_up(&suffix, 1))
                    .add(&shifted_up(&suffix, V + 1))
                    .add(&h);
                suffix = inner.add(&shifted_up(&inner, V)).add(&h);
            }
            assert!(
                suffix.bits() <= DICKMAN_FIXED_BITS + EXTRA + 1,
                "interval {}: the suffix reaches two",
                index + 1
            );
            let conversion = (0..kept).fold(BigUint::zero(), |sum, m| {
                let mut weighted = two_ulps(m);
                weighted.shl_bits(EXTRA);
                sum.add(&shifted_up(&weighted, m))
            });
            let mut tail = (kept..coefficients.len()).fold(BigUint::zero(), |sum, m| {
                sum.add(&shifted_up(coefficients[m].magnitude(), m))
            });
            tail.shl_bits(EXTRA);
            let total = error.add(&conversion).add(&tail).add(&fixed_and_truncation);
            let mut least = at_half(coefficients, Sign::Positive).magnitude().clone();
            least.shl_bits(EXTRA);
            let least = least.sub(&fixed_and_truncation);
            let mut scaled = total.clone();
            scaled.shl_bits(RELATIVE_BITS);
            assert!(
                scaled < least,
                "interval {}: {total} against ρ at the right end {least}, in units of 2^-{}",
                index + 1,
                DICKMAN_FIXED_BITS + EXTRA
            );
        }
    }

    /// The series reproduce the integral equation `u·ρ(u) = ∫_{u−1}^{u} ρ`,
    /// checked by Simpson's rule on each interval's own pieces, and agree at
    /// every interval's ends. Within `2⁻⁴⁰` relative: the rule sums `2·STEPS
    /// + 2` values with weights up to four, about `2¹³` ulps of rounding, and
    /// its truncation, `h⁴` of the fourth derivative, is far below that.
    #[test]
    fn dickman_satisfies_its_integral_equation() {
        const STEPS: usize = 1024;
        let series = dickman_series();
        for k in 2..series.len() {
            let left = k as f64 - 1.0;
            // Both pieces of the series meet at the integer.
            let below = series[k - 2]
                .iter()
                .rev()
                .fold(0.0, |sum, &c| sum * 0.5 + c);
            let above = series[k - 1]
                .iter()
                .rev()
                .fold(0.0, |sum, &c| sum * -0.5 + c);
            // Each evaluation's rounding is ε times its largest term, at
            // most the value at the interval's far end.
            let rounding = 2.0 * f64::EPSILON * (dickman_rho(left - 1.0) + below);
            assert!((below - above).abs() <= rounding, "a jump at {left}");
            let u = k as f64 - 0.25;
            let simpson = |from: f64, to: f64| {
                let steps = STEPS;
                let h = (to - from) / steps as f64;
                (0..=steps)
                    .map(|i| {
                        let weight = if i == 0 || i == steps {
                            1.0
                        } else if i % 2 == 1 {
                            4.0
                        } else {
                            2.0
                        };
                        weight * dickman_rho(from + i as f64 * h)
                    })
                    .sum::<f64>()
                    * h
                    / 3.0
            };
            let integral = simpson(u - 1.0, left) + simpson(left, u);
            let product = u * dickman_rho(u);
            assert!(
                (integral - product).abs() <= product / (1u64 << 40) as f64,
                "u ρ(u) = {product} against ∫ = {integral} at u = {u}"
            );
        }
    }

    #[test]
    fn dickman_edges_behave() {
        assert_eq!(dickman_rho(0.0), 1.0);
        assert_eq!(dickman_rho(-1.0), 0.0);
        assert_eq!(dickman_rho(0.5), 1.0);
        assert!(dickman_rho(30.0) > 0.0, "ρ(30) is a normal double");
        assert_eq!(
            dickman_rho(1000.0),
            0.0,
            "below the smallest double is zero"
        );
        assert!(dickman_rho(2.0) > dickman_rho(2.5));
        assert!(dickman_rho(6.0) > dickman_rho(7.0));
    }

    /// The model against trial-divided 48-bit numbers: within a fifth (it
    /// is asymptotic), and increasing in the large primes admitted.
    #[test]
    fn the_semismooth_probabilities_track_the_shapes_of_random_numbers() {
        let (bound, cap) = (1u64 << 12, 1u64 << 18);
        let primes = primes_below(cap + 1);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let samples = 40_000usize;
        let (mut smooth, mut one, mut two) = (0usize, 0usize, 0usize);
        for _ in 0..samples {
            let mut n = (next() >> 16) | (1u64 << 47);
            let mut large = 0usize;
            for &p in &primes {
                if p * p > n {
                    break;
                }
                while n.is_multiple_of(p) {
                    n /= p;
                    if p >= bound {
                        large += 1;
                    }
                }
            }
            // The cofactor is 1 or a prime; a prime below the bound is
            // smooth, one up to the cap is a large prime, above it is out.
            if n > 1 {
                if n >= bound && n <= cap {
                    large += 1;
                } else if n > cap {
                    continue;
                }
            }
            match large {
                0 => smooth += 1,
                1 => one += 1,
                2 => two += 1,
                _ => {}
            }
        }
        let ln_n = 47.5 * std::f64::consts::LN_2;
        let (ln_b, ln_c) = ((bound as f64).ln(), (cap as f64).ln());
        let p = |large| semismooth_probability(ln_n, ln_b, ln_c, 2.0 * ln_c, large);
        let (p0, p1, p2) = (p(0), p(1), p(2));
        assert!(p0 < p1 && p1 < p2, "{p0} {p1} {p2}");
        let observed = [
            smooth as f64 / samples as f64,
            (smooth + one) as f64 / samples as f64,
            (smooth + one + two) as f64 / samples as f64,
        ];
        for (model, truth) in [p0, p1, p2].iter().zip(observed) {
            assert!(
                (model - truth).abs() <= 0.2 * truth.max(1e-3) + 1e-3,
                "model {model} against observed {truth}"
            );
        }
        assert_eq!(
            semismooth_probability(ln_n, ln_b, ln_b, 2.0 * ln_b, 2),
            p0,
            "an empty window admits nothing"
        );
    }

    /// The product bound does not bind for one prime or at the cap squared;
    /// between the base squared and the cap squared it lies strictly between
    /// the one- and two-prime probabilities and grows with the bound.
    #[test]
    fn the_product_bound_is_its_own_event_between_the_base_squared_and_the_cap_squared() {
        let (ln_base, ln_cap) = (5_512_648f64.ln(), 16_537_944f64.ln());
        let ln_n = 200.0 * std::f64::consts::LN_2;
        let at = |ln_product: f64, large| {
            semismooth_probability(ln_n, ln_base, ln_cap, ln_product, large)
        };
        for large in 0..=2 {
            assert_eq!(at(2.0 * ln_cap, large), at(3.0 * ln_cap, large));
            assert_eq!(at(2.0 * ln_cap, large), at(f64::INFINITY, large));
        }
        assert_eq!(at(0.0, 1), at(2.0 * ln_cap, 1), "one prime ignores it");
        let one = at(2.0 * ln_cap, 1);
        let two = at(2.0 * ln_cap, 2);
        assert!(one < two);
        let bits = |bits: f64| at(bits * std::f64::consts::LN_2, 2);
        let (narrow, wide) = (bits(45.0), bits(46.0));
        assert!(2.0 * ln_base < 45.0 * std::f64::consts::LN_2);
        assert!(46.0 * std::f64::consts::LN_2 < 2.0 * ln_cap);
        assert!(one < narrow, "{one} against {narrow}");
        assert!(narrow < wide, "{narrow} against {wide}");
        assert!(wide < two, "{wide} against {two}");
        // Below the base squared no pair fits, and the event is one prime's.
        assert_eq!(bits(44.0), one);
    }
}
