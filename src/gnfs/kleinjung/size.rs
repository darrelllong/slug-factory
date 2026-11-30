//! Size optimisation finds the translation and the combination of `f` and
//! `g` of the smallest norm over the sieve's region, by lattice reduction
//! and a short descent.

use super::super::config::CONFIG;
use super::super::lattice_geometry::{skew_for, typical_norm_bits};
use super::super::polynomial_selection::{self, Yardstick};
use super::raw::{linear_parts, translated_linear};
use rump::polynomial::PolyZ;
use rump::{BigInt, BigUint};

/// Pattern search from `best`, of value `value`, over the integers: each
/// round tries `moves` of the step in turn, each applied to the best so
/// far, and keeps the ones that improve; a round that improved doubles the
/// step and one that did not halves it, down to a step of one, so the walk
/// to an optimum far from the start takes a number of rounds logarithmic
/// in the distance.
fn pattern_search<S, M>(
    mut best: S,
    mut value: f64,
    mut step: BigInt,
    moves: impl Fn(&BigInt) -> Vec<M>,
    apply: impl Fn(&S, &M) -> S,
    objective: impl Fn(&S) -> f64,
) -> S {
    let (one, two) = (BigInt::one(), BigInt::from_i64(2));
    while step >= one {
        let mut improved = false;
        for direction in moves(&step) {
            let candidate = apply(&best, &direction);
            let candidate_value = objective(&candidate);
            if candidate_value < value {
                value = candidate_value;
                best = candidate;
                improved = true;
            }
        }
        step = if improved {
            step.mul(&two)
        } else {
            step.div_rem(&two).0
        };
    }
    best
}

/// The translation descent: `x ↦ x + t` by [`pattern_search`] from a step
/// of `start`, minimising `objective`, with the rational side moved along.
pub(super) fn translate_descent(
    f: &PolyZ,
    g: &PolyZ,
    start: u64,
    objective: &dyn Fn(&PolyZ, &PolyZ) -> f64,
) -> (PolyZ, PolyZ) {
    let (p, m) = linear_parts(g);
    let rational = |t: &BigInt| translated_linear(&p, &m, t);
    let start_at = (f.clone(), BigInt::zero());
    let value = objective(f, &rational(&BigInt::zero()));
    let (f, t) = pattern_search(
        start_at,
        value,
        BigInt::from_biguint(BigUint::from_u64(start.max(1))),
        |step| vec![step.clone(), step.negated()],
        |(f, t), direction| (f.translate(direction), t.add(direction)),
        |(f, t)| objective(f, &rational(t)),
    );
    (f, rational(&t))
}

/// The rotation descent: `f + (λx + μ)·g` by [`pattern_search`] on
/// `(λ, μ)`, minimising `objective`. The first step is of the order of
/// `a_1/m`, since `λ·m` enters `a_1`.
fn rotation_descent(
    f: &PolyZ,
    g: &PolyZ,
    objective: &dyn Fn(&PolyZ, &PolyZ) -> f64,
) -> (PolyZ, PolyZ) {
    let m = &g.coefficients()[0];
    let rotated = |lambda: &BigInt, mu: &BigInt| -> PolyZ {
        let rotation = PolyZ::new(vec![mu.clone(), lambda.clone()]).mul(g);
        f.add(&rotation)
    };
    let a_1 = &f.coefficients()[1];
    let start = if a_1.is_zero() || m.is_zero() {
        0.0
    } else {
        (a_1.magnitude().ln_approx() - m.magnitude().ln_approx()).exp()
    };
    let step = BigInt::from_biguint(
        BigUint::from_f64_lossy(start * CONFIG.size.rotation_first_step_multiple)
            .unwrap_or_else(|| BigUint::from_u64(0)),
    )
    .add(&BigInt::one());
    // The state is the rotation `(λ, μ)` with the polynomial it makes.
    let start_at = (f.clone(), BigInt::zero(), BigInt::zero());
    let (rotated_f, _, _) = pattern_search(
        start_at,
        objective(f, g),
        step,
        |step| {
            vec![
                (step.clone(), BigInt::zero()),
                (step.negated(), BigInt::zero()),
                (BigInt::zero(), step.clone()),
                (BigInt::zero(), step.negated()),
            ]
        },
        |(_, lambda, mu), (dl, dm)| {
            let (lambda, mu) = (lambda.add(dl), mu.add(dm));
            (rotated(&lambda, &mu), lambda, mu)
        },
        |(f, _, _)| objective(f, g),
    );
    (rotated_f, g.clone())
}

/// The translations `k` at which the two coefficients below the ones
/// Kleinjung's construction controls, `a_{d−2}` and `a_{d−3}` of
/// `f(x + k)`, can vanish together under one rotation by `q·x^{d−3}·g`:
/// the rotation adds `q·m₂` to the one and `q·(m₂k − m₁)` to the other,
/// so eliminating `q` leaves
///
/// ```text
/// R(k) = m₂·c_{d−3}(k) − c_{d−2}(k)·(m₂k − m₁),
/// ```
///
/// whose real roots are the translations — `R` is quadratic at degree
/// five, where the cubic terms cancel, and cubic from six — and whose
/// stationary points are taken too, which matters where it has one real
/// root (Bai, Bouvier, Kruppa &
/// Zimmermann, *Better polynomials for GNFS*, Math. Comp. 85 (2016),
/// 861–873, §3.4.1, who eliminate `k` instead and approximate the roots
/// in `q` by rationals; the lattice reduction that follows finds `q` and
/// the multiplier itself, so only `k` is wanted here). Rounded to
/// integers; nought among them, the raw candidate's own translation.
fn resultant_translations(f: &PolyZ, g: &PolyZ) -> Vec<BigInt> {
    let c = f.coefficients();
    let d = c.len().saturating_sub(1);
    if d < 3 || g.degree() != Some(1) {
        return vec![BigInt::zero()];
    }
    let (m2, m1) = linear_parts(g);
    let binomial = |j: usize, i: usize| -> BigInt {
        let mut value = BigInt::one();
        for k in 0..i {
            value = value
                .mul(&BigInt::from_i64((j - k) as i64))
                .div_rem(&BigInt::from_i64((k + 1) as i64))
                .0;
        }
        value
    };
    // c_i(k) = Σ_{j ≥ i} c_j · C(j, i) · k^{j−i}, as a polynomial in k.
    let coefficient = |i: usize| PolyZ::new((i..=d).map(|j| c[j].mul(&binomial(j, i))).collect());
    let r = coefficient(d - 3)
        .scale(&m2)
        .sub(&coefficient(d - 2).mul(&PolyZ::new(vec![m1.negated(), m2.clone()])));
    let roots_of = |polynomial: &PolyZ| -> Vec<f64> {
        super::super::polynomial_pair::scaled_to_doubles(polynomial)
            .real_roots()
            .unwrap_or_default()
    };
    let mut shifts: Vec<BigInt> = roots_of(&r)
        .into_iter()
        .chain(roots_of(&r.derivative()))
        .filter_map(BigInt::from_f64_lossy)
        .collect();
    shifts.push(BigInt::zero());
    shifts.sort_unstable();
    shifts.dedup();
    shifts
}

/// The Gram matrix of the monomials `xⁱ·y^{d−i}` under the `L²` inner
/// product over the skewed disc `{(x, y) : x²/s + s·y² ≤ 1}`, as integers.
///
/// With `x = √s·r·cos θ`, `y = r·sin θ/√s` the product of two monomials
/// integrates to `s^{(i+j−d)}` times `∫cos^{i+j}θ·sin^{2d−i−j}θ dθ`, and
/// the angular integral over the circle is the Beta integral
/// `∫₀^{2π} cos^{2a}θ·sin^{2b}θ dθ = 2π·(2a−1)!!·(2b−1)!!/(2a+2b)!!`
/// (Abramowitz & Stegun, *Handbook of Mathematical Functions*, 6.2.1),
/// which is `2π·(i+j−1)!!·(2d−i−j−1)!!/(2d)!!`
/// for `i + j` even and zero for `i + j` odd. The common factors
/// `2π/(2d)!!`, the radial integral and `s^{−d}` are dropped, and `s` is
/// taken as an integer, so the entry is `S^{i+j}·(i+j−1)!!·(2d−i−j−1)!!`.
///
/// This is the mean of `F²` over the region the sieve covers, where the
/// diagonal `Σ cᵢ² s^{2i−d}` only stands in for it. For `d = 4` its
/// diagonal is `105 : 15 : 9 : 15 : 105`, so the end coefficients cost
/// about twelve times the middle one: the shape Murphy's `E` rewards. The
/// `L²` norm as the size measure is Murphy's (thesis, ch. 5) and Bai,
/// Bouvier, Kruppa & Zimmermann's (*Better polynomials for GNFS*, Math.
/// Comp. 85 (2016), 861–873).
pub(super) fn l2_form(d: usize, skew: f64) -> Vec<Vec<BigInt>> {
    let double_factorial = |k: i64| -> BigInt {
        let mut value = BigInt::one();
        let mut n = k;
        while n > 1 {
            value = value.mul(&BigInt::from_i64(n));
            n -= 2;
        }
        value
    };
    let s = BigInt::from_biguint(
        BigUint::from_f64_lossy(skew.round().max(1.0)).unwrap_or_else(|| BigUint::from_u64(1)),
    );
    (0..=d)
        .map(|i| {
            (0..=d)
                .map(|j| {
                    if (i + j).is_multiple_of(2) {
                        s.pow_u64((i + j) as u64)
                            .mul(&double_factorial((i + j) as i64 - 1))
                            .mul(&double_factorial((2 * d - i - j) as i64 - 1))
                    } else {
                        BigInt::zero()
                    }
                })
                .collect()
        })
        .collect()
}

/// Size optimisation: `ℓ·f(x + k) + r(x)·g(x + k)` of the smallest `L²`
/// norm over the sieve's region, `r` of degree `d − 3`, found by lattice
/// reduction and polished on Murphy's `E` without `α`.
///
/// For a translation `k` and a skew `s` the polynomials `ℓ·f_k + r·g_k`
/// are the lattice spanned by `f_k` and `x^i·g_k`, `i ≤ d − 3`, and the
/// region's `L²` norm is the quadratic form [`l2_form`] on their
/// coefficients, so a basis reduced under the form holds the short
/// combinations — multipliers `ℓ ≠ ±1` among them, which no descent from
/// `ℓ = 1` reaches, and the pair's resultant is then `ℓ·n` (Bai, Bouvier,
/// Kruppa & Zimmermann, *Better polynomials for GNFS*, Math. Comp. 85
/// (2016), 861–873, §3.3; `a_d` and `a_{d−1}` are fixed up to `ℓ`). The
/// translation is not a lattice move, so it is found first, where the two
/// coefficients below the controlled ones can vanish together under the
/// rotation ([`resultant_translations`], §3.4.1), and each translation is
/// reduced at every decade of skew from `CONFIG.size.reduction_skew_decade_least`
/// to the raw's own. Of every reduced vector with `ℓ ≠ 0` (its sign made
/// positive, `v` and `−v` being one polynomial to the sieve) the
/// `CONFIG.size.reduction_scored` smallest by the mean-log norm at their own skew
/// are scored by `E`, and the best of them, or the raw candidate where it
/// scores higher, is polished by the translation and rotation descents.
/// The polish is worth its cost for that one and for no other: the next
/// two polished as well left the best sixteen of a pool as they were
/// after the root sieve.
///
/// Every raw is optimised: the raws that optimise best are not the best
/// by raw size.
#[must_use]
pub fn size_optimize(f: &PolyZ, g: &PolyZ, yardstick: Yardstick) -> (PolyZ, PolyZ) {
    let objective =
        |f: &PolyZ, g: &PolyZ| -polynomial_selection::murphy_e_size_only(f, g, yardstick);
    let (Some(d), Some(1)) = (f.degree(), g.degree()) else {
        return (f.clone(), g.clone());
    };
    if d < 3 {
        return (f.clone(), g.clone());
    }
    let (p, m) = linear_parts(g);
    let translated = |t: &BigInt| (f.translate(t), translated_linear(&p, &m, t));
    let shifts = resultant_translations(f, g);
    // Every translation reduced at each decade of skew up to the raw's
    // own; each reduced vector with `ℓ ≠ 0` is a candidate, screened by
    // the mean-log norm at its own skew.
    let Some(skew) = skew_for(f) else {
        return (f.clone(), g.clone());
    };
    let highest_decade = (skew.log10().ceil() as i32).max(CONFIG.size.reduction_skew_decade_least);
    let mut candidates: Vec<(f64, PolyZ, PolyZ)> = Vec::new();
    for t in &shifts {
        let (ft, gt) = translated(t);
        if ft.degree() != Some(d) {
            continue;
        }
        for decade in CONFIG.size.reduction_skew_decade_least..=highest_decade {
            let form = l2_form(d, 10f64.powi(decade));
            let mut rows: Vec<Vec<BigInt>> = Vec::with_capacity(d - 1);
            let mut row = ft.coefficients().to_vec();
            row.resize(d + 1, BigInt::zero());
            rows.push(row);
            for i in 0..=d - 3 {
                let mut row = vec![BigInt::zero(); d + 1];
                row[i] = gt.coefficients()[0].clone();
                row[i + 1] = gt.coefficients()[1].clone();
                rows.push(row);
            }
            rump::lattice::lll_reduce_form(&mut rows, &form, 3, 4);
            for row in rows {
                if row[d].is_zero() {
                    continue;
                }
                let h = PolyZ::new(row).primitive_part();
                if h.degree() != Some(d) {
                    continue;
                }
                let h = if h.leading_coefficient().sign() == rump::Sign::Negative {
                    h.negated()
                } else {
                    h
                };
                candidates.push((typical_norm_bits(&h), h, gt.clone()));
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    candidates.dedup_by(|a, b| a.1.coefficients() == b.1.coefficients());
    let mut scored: Vec<(f64, PolyZ, PolyZ)> = candidates
        .into_iter()
        .take(CONFIG.size.reduction_scored)
        .map(|(_, h, gt)| (objective(&h, &gt), h, gt))
        .collect();
    scored.push((objective(f, g), f.clone(), g.clone()));
    // The first of the least, as a stable sort would leave it.
    let (_, h, gt) = scored
        .into_iter()
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .expect("the raw candidate is always scored");
    let (ft, gt) = translate_descent(&h, &gt, CONFIG.size.polish_step, &objective);
    rotation_descent(&ft, &gt, &objective)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_accepts_a_linear_root_at_zero() {
        let f = PolyZ::from_i64_slice(&[1, 7, 1]);
        let g = PolyZ::from_i64_slice(&[0, 1]);
        let result = rotation_descent(&f, &g, &|_, _| 0.0);
        assert_eq!(result, (f, g));
    }
}
