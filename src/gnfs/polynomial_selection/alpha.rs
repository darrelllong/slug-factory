//! A polynomial's `α`: what its roots modulo small primes add to the
//! smoothness of its values.

use super::super::config::CONFIG;
use super::super::factor_bases::ROOT_SEED;
use rump::polynomial::PolyZ;
use rump::{BigInt, BigUint};

/// `α(f)` with the variance of the logarithm of the smooth part: the
/// first moment `α` is `Σ_p (1/(p − 1) − E[X_p]) ln p`, and the variance
/// `Σ_p Var[X_p] ln² p`, the valuations at distinct primes independent
/// (David & Zimmermann, as at [`valuation_moments`], equation (4)).
#[must_use]
pub fn alpha_with_variance(f: &PolyZ) -> (f64, f64) {
    let (mut alpha, mut variance) = (0.0, 0.0);
    for prime in rump::number_theory::primes_below(CONFIG.search.alpha_bound) {
        let p = prime as f64;
        let (mean, second) = valuation_moments(f, prime);
        let ln_p = p.ln();
        alpha += (1.0 / (p - 1.0) - mean) * ln_p;
        variance += (second - mean * mean).max(0.0) * ln_p * ln_p;
    }
    (alpha, variance)
}

/// `α(f)`: how much more than a random integer `N(a, b)` gives up to small
/// primes, in nats.
///
/// For a random integer the expected power of `p` is `1/(p−1)`; `α` is the
/// shortfall of `N(a, b)` against that, weighted by `ln p` and summed over
/// primes below `CONFIG.search.alpha_bound`. A prime dividing the leading coefficient
/// also contributes through its projective root; see [`expected_valuation`].
pub(in super::super) fn alpha(f: &PolyZ) -> f64 {
    let mut total = 0.0;
    for prime in rump::number_theory::primes_below(CONFIG.search.alpha_bound) {
        let p = prime as f64;
        total += (1.0 / (p - 1.0) - expected_valuation(f, prime)) * p.ln();
    }
    total
}

/// `E[v_p(N(a, b))]` over coprime pairs.
///
/// Parametrise by `t = a·b⁻¹`, which is legitimate because a monic `f` forces
/// `p ∤ b` whenever `p | N` — otherwise `p` divides `a^d` and so `a`, against
/// `gcd(a, b) = 1`. Counting the pairs mod `p^k` that reduce to each root then
/// gives
///
/// ```text
/// Pr[p^k | N]  =  n_p(k) · p / (p^k · (p + 1))
/// ```
///
/// with `n_p(k)` the roots of `f` modulo `p^k`, and `E[v_p] = Σ_k Pr[p^k | N]`.
/// The `p/(p + 1)` is the proportion of affine points among the `p + 1`
/// points of `ℙ¹(𝔽_p)`.
///
/// # Why this is not the one-line formula
///
/// Where every root modulo `p` is simple (`f'(r) ≢ 0`), Hensel lifts each
/// uniquely, so `n_p(k) = n_p` and the series collapses to `n_p·p/(p²−1)`.
/// At primes dividing `disc f` that closed form is wrong in both directions:
///
/// - a root with `f'(r) ≡ 0` and `p^{k+1} | f(r)` fans out into `p` roots one
///   level up, so the closed form understates the valuation;
/// - a root with `f'(r) ≡ 0` and `p^{k+1} ∤ f(r)` lifts to none, so the closed
///   form overstates it and makes a bad polynomial look good.
///
/// So simple roots keep the closed form and multiple ones are lifted
/// explicitly. The quantity is Murphy's `α` (*Polynomial selection for the
/// number field sieve integer factorisation algorithm*, PhD thesis,
/// Australian National University, 1999, ch. 3); the lifted valuations at
/// multiple roots follow Bai, Brent & Thomé (*Root optimization of
/// polynomials in the number field sieve*, Math. Comp. 84 (2015),
/// 2447–2457).
///
/// # The projective root
///
/// The parametrisation `t = a/b` needs `p ∤ b`, which a monic `f` forces
/// whenever `p | N`. When `p | f_d` the pairs with `p | b` have `p | N` too,
/// and `a/b` is not defined for them; but `b/a` is, and by the symmetry of
/// the homogeneous form `N(a, b) = a^d · f*(b/a)` for the reversed
/// polynomial `f*(y) = y^d f(1/y)`. Those pairs are exactly the ones with
/// `b/a ≡ 0`, the root at zero of `f*` — so their share of the valuation is
/// the root `0` of `f*` treated exactly like an affine root, simple when
/// `f*'(0) = f_{d−1} ≢ 0`, lifted otherwise. The pairs with `p ∤ b` are
/// counted by the affine roots as before, and the two sets partition the
/// pairs with `p | N`, so the sum is the whole expectation.
pub(in super::super) fn expected_valuation(f: &PolyZ, prime: u64) -> f64 {
    valuation_moments(f, prime).0
}

/// The first two moments `(E[X], E[X²])` of the `p`-valuation `X` of
/// `F(a, b)` over coprime pairs: the mean that `α` is built from and the
/// second moment that the spread of the smooth part needs (David &
/// Zimmermann, *A new ranking function for polynomial selection in the
/// number field sieve*, Contemporary Mathematics 754 (2020), 315–331,
/// Algorithms 1 and 2: the moments over the affine roots and the
/// projective one, the latter through the reversed polynomial). With
/// `P(X ≥ k)` known level by level, `E[X] = Σ_k P(X ≥ k)` and
/// `E[X²] = Σ_k (2k − 1)·P(X ≥ k)`.
pub(super) fn valuation_moments(f: &PolyZ, prime: u64) -> (f64, f64) {
    let (mut mean, mut second) = valuation_moments_at_affine_roots(f, prime);
    let degree = f.degree().expect("a scored polynomial is non-zero");
    if f.coefficients()[degree].magnitude().rem_u64(prime) == 0 {
        let reversed = PolyZ::new(f.coefficients().iter().rev().cloned().collect());
        let (m, s) = valuation_moments_at_root(&reversed, prime, 0);
        mean += m;
        second += s;
    }
    (mean, second)
}

/// The affine roots' share of the moments of [`valuation_moments`]. The
/// roots modulo the prime are found in words, ascending
/// ([`PolyZ::roots_mod_u64`]). A polynomial that vanishes modulo the
/// prime has every residue for a root, which that routine, taking it for
/// a constant, does not list.
pub(super) fn valuation_moments_at_affine_roots(f: &PolyZ, prime: u64) -> (f64, f64) {
    let modulus = i128::from(prime);
    let reduced = reduce_mod(f, modulus);
    let derivative = derivative_mod(&reduced, modulus);
    let roots: Vec<u64> = if reduced.iter().all(|&coefficient| coefficient == 0) {
        (0..prime).collect()
    } else {
        f.roots_mod_u64(prime, &mut crate::rng::seeded_rng(ROOT_SEED ^ prime))
    };
    let (mut mean, mut second) = (0.0, 0.0);
    for root in roots {
        let (m, s) = moments_at_root(f, prime, i128::from(root), &derivative);
        mean += m;
        second += s;
    }
    (mean, second)
}

/// One root's share: the closed form when it is simple, the lift otherwise.
pub(super) fn valuation_moments_at_root(f: &PolyZ, prime: u64, root: i128) -> (f64, f64) {
    let modulus = i128::from(prime);
    let derivative = derivative_mod(&reduce_mod(f, modulus), modulus);
    moments_at_root(f, prime, root, &derivative)
}

/// [`valuation_moments_at_root`] with the derivative of `f` reduced modulo
/// the prime, which every root of one prime shares.
fn moments_at_root(f: &PolyZ, prime: u64, root: i128, derivative: &[i128]) -> (f64, f64) {
    let p = prime as f64;
    let modulus = i128::from(prime);
    if evaluate_mod(derivative, root, modulus) != 0 {
        // A simple root lifts to every level: `P(X ≥ k) = (p/(p+1))·p^{−k}`,
        // so the mean is `p/(p² − 1)` and the second moment `p/(p − 1)²`.
        (p / (p * p - 1.0), p / ((p - 1.0) * (p - 1.0)))
    } else {
        lifted_valuation(f, prime, root)
    }
}

/// The valuation contributed by one multiple root `r` modulo `p`: the
/// moments of `v_p(f(r + p·y))` over the `p`-adic integers `y`
/// ([`class_moments`]), times the class's share `1/(p + 1)` of the
/// projective line. Nothing is truncated for a squarefree `f`.
fn lifted_valuation(f: &PolyZ, prime: u64, root: i128) -> (f64, f64) {
    let p = prime as f64;
    let root = u64::try_from(root).expect("a root is a residue of a word prime");
    let (mean, second) = class_moments(&shifted(f, root, prime), prime, deepest_branch(f, prime));
    (mean / (p + 1.0), second / (p + 1.0))
}

/// The first two moments of `X = v_p(h(y))`, `y` uniform over the `p`-adic
/// integers, for a non-zero `h`.
///
/// With `h = p^c·g` and `g` not divisible by `p`, `X` is `c` more than
/// `g`'s valuation. `g(y)` is a unit unless `y` is in the class of a root
/// `s` of `g` modulo `p`, a class of probability `1/p`, and in it
/// `g(y) = g(s + p·z)`. Above a simple root Hensel's lemma gives one root
/// at every level, so in its class `P(X ≥ k) = p^{1−k}`: mean `p/(p − 1)`
/// and second moment `p(p + 1)/(p − 1)²`. A multiple root is the same
/// question of `g(s + p·z)`. This is the computation of the valuation at a
/// multiple root in Murphy's thesis (ch. 3) and in Bai, Brent & Thomé,
/// carried to the second moment.
///
/// It ends for a squarefree `f`, and `depth` counts the levels a multiple
/// root may still be followed ([`deepest_branch`]). One found with none
/// left belongs to an `f` with a repeated root; its class is given the
/// one power of `p` that is certain, which understates the polynomial.
fn class_moments(h: &PolyZ, prime: u64, depth: u32) -> (f64, f64) {
    let p = prime as f64;
    let (content, g) = without_content(h, prime);
    let modulus = i128::from(prime);
    let derivative = derivative_mod(&reduce_mod(&g, modulus), modulus);
    let (mut mean, mut second) = (0.0, 0.0);
    for s in g.roots_mod_u64(prime, &mut crate::rng::seeded_rng(ROOT_SEED ^ prime)) {
        let (m, m2) = if evaluate_mod(&derivative, i128::from(s), modulus) != 0 {
            (p / (p - 1.0), p * (p + 1.0) / ((p - 1.0) * (p - 1.0)))
        } else if depth == 0 {
            (1.0, 1.0)
        } else {
            class_moments(&shifted(&g, s, prime), prime, depth - 1)
        };
        mean += m / p;
        second += m2 / p;
    }
    let c = f64::from(content);
    (c + mean, c * c + 2.0 * c * mean + second)
}

/// A bound on the levels at which a squarefree `f` of degree `d` has a
/// multiple root modulo `p` in [`class_moments`]: `v_p(Res(f, f′))`, and so
/// `log_p` of Hadamard's bound `d^d·‖f‖₂^{2d−1}` on that resultant, taken
/// in whole bits from above.
///
/// `Res(f, f′) = u·f + w·f′` with `u` and `w` integral. At level `k` the
/// class is `x = r + p^k·z`, and a node with a root has taken at least two
/// powers of `p` a level from `f`, `2k` in all: one alone leaves a non-zero
/// constant modulo `p`. So at a root `p^{2k+1}` divides `f(x)`, and where
/// the root is multiple `p^{k+1}` divides `f′(x)`: `k + 1 ≤ v_p(Res)`.
fn deepest_branch(f: &PolyZ, prime: u64) -> u32 {
    let degree = f.degree().expect("a scored polynomial is non-zero") as u32;
    let bits = |x: u32| x.max(1).ilog2() + 1;
    let widest = f
        .coefficients()
        .iter()
        .map(|c| c.magnitude().bits())
        .max()
        .unwrap_or(0);
    let widest = u32::try_from(widest).unwrap_or(u32::MAX);
    // ‖f‖₂ is under `2^(widest + bits(d + 1))`.
    let resultant_bits = degree.saturating_mul(bits(degree)).saturating_add(
        (2 * degree)
            .saturating_sub(1)
            .saturating_mul(widest.saturating_add(bits(degree + 1))),
    );
    resultant_bits / prime.max(2).ilog2()
}

/// `h` with the power of `p` in its content taken out, and that power.
fn without_content(h: &PolyZ, prime: u64) -> (u32, PolyZ) {
    let mut coefficients = h.coefficients().to_vec();
    let mut content = 0;
    while !h.is_zero()
        && coefficients
            .iter()
            .all(|c| c.magnitude().rem_u64(prime) == 0)
    {
        for c in &mut coefficients {
            *c = BigInt::from_parts(c.sign(), c.magnitude().div_rem_u64(prime).0);
        }
        content += 1;
    }
    (content, PolyZ::new(coefficients))
}

/// `g(s + p·z)` as a polynomial in `z`: Horner's shift to `s`, then the
/// coefficient of `z^i` times `p^i`.
fn shifted(g: &PolyZ, s: u64, prime: u64) -> PolyZ {
    let mut coefficients = g.coefficients().to_vec();
    let s = BigInt::from_biguint(BigUint::from_u64(s));
    let degree = coefficients.len().saturating_sub(1);
    for i in 0..degree {
        for j in (i..degree).rev() {
            coefficients[j] = coefficients[j].add(&s.mul(&coefficients[j + 1]));
        }
    }
    let prime = BigUint::from_u64(prime);
    let mut power = BigUint::from_u64(1);
    for coefficient in coefficients.iter_mut().skip(1) {
        power = power.mul(&prime);
        *coefficient = coefficient.mul_biguint(&power);
    }
    PolyZ::new(coefficients)
}

/// `f`'s coefficients reduced into `[0, modulus)`, for a modulus of a
/// word, which a prime is and every power of one the lift reaches.
pub(super) fn reduce_mod(f: &PolyZ, modulus: i128) -> Vec<i128> {
    let word = u64::try_from(modulus).expect("a modulus is positive and below 2⁶⁴");
    f.coefficients()
        .iter()
        .map(|c| {
            let magnitude = i128::from(c.magnitude().rem_u64(word));
            if c.sign() == rump::Sign::Negative {
                (-magnitude).rem_euclid(modulus)
            } else {
                magnitude
            }
        })
        .collect()
}

/// The formal derivative of an already-reduced polynomial.
fn derivative_mod(coefficients: &[i128], modulus: i128) -> Vec<i128> {
    coefficients
        .iter()
        .enumerate()
        .skip(1)
        .map(|(power, c)| (c * power as i128).rem_euclid(modulus))
        .collect()
}

/// Horner evaluation of an already-reduced polynomial.
pub(super) fn evaluate_mod(coefficients: &[i128], x: i128, modulus: i128) -> i128 {
    coefficients
        .iter()
        .rev()
        .fold(0i128, |acc, c| (acc * x + c).rem_euclid(modulus))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `x² − 90` at 3: `f(3y) = 9(y² − 10)`, two powers of content and two
    /// simple roots, so the class's mean is `2 + 2·(3/2)/3 = 3` and its
    /// second moment `4 + 4 + 2 = 10`; a quarter of each is the root's
    /// share. Level by level the mean is `1/4 + 1/4 + Σ_{k≥3} 4.5/3^k`.
    #[test]
    fn a_multiple_root_is_summed_to_its_end() {
        let f = PolyZ::from_i64_slice(&[-90, 0, 1]);
        let (mean, second) = lifted_valuation(&f, 3, 0);
        assert!((mean - 0.75).abs() < 1e-15, "{mean}");
        assert!((second - 2.5).abs() < 1e-15, "{second}");
    }

    /// The recursion against counting: the roots modulo `p^k` above a
    /// multiple root, level by level to a modulus near a million, each
    /// level's share `n(k)·p/(p^k(p + 1))`. Once the count has stopped
    /// growing every root left is simple and the levels beyond fall by `p`
    /// each, a tail of the last share over `p − 1`.
    #[test]
    fn the_recursion_is_the_count_of_roots_level_by_level() {
        let cases: [(&[i64], u64); 5] = [
            (&[-90, 0, 1], 3),
            (&[-98, 0, 1], 7),
            (&[4, 0, 0, 0, 1], 2),
            (&[29, -3, 0, 1], 3),
            (&[-1250, 0, 75, 0, 1], 5),
        ];
        for (coefficients, prime) in cases {
            let f = PolyZ::from_i64_slice(coefficients);
            let at = |x: u64, modulus: u64| {
                let m = i128::from(modulus);
                coefficients.iter().rev().fold(0i128, |value, &c| {
                    (value * i128::from(x) + i128::from(c)).rem_euclid(m)
                })
            };
            let p = prime as f64;
            let mut lifted = 0;
            for root in (0..prime).filter(|&r| at(r, prime) == 0) {
                let double = (0..prime)
                    .all(|t| at(root + t * prime, prime * prime) == at(root, prime * prime));
                if !double {
                    continue;
                }
                lifted += 1;
                let (mut modulus, mut level, mut mean) = (prime, vec![root], 0.0);
                let (mut share, mut counts) = (0.0, Vec::new());
                while modulus < 1_000_000 / prime {
                    share = level.len() as f64 * p / (modulus as f64 * (p + 1.0));
                    mean += share;
                    counts.push(level.len());
                    let next = modulus * prime;
                    level = level
                        .iter()
                        .flat_map(|&x| (0..prime).map(move |t| x + t * modulus))
                        .filter(|&x| at(x, next) == 0)
                        .collect();
                    modulus = next;
                }
                let settled = counts.len() >= 3
                    && counts[counts.len() - 3..].windows(2).all(|w| w[0] == w[1]);
                assert!(
                    settled,
                    "{coefficients:?} at {prime}: {counts:?} has not settled"
                );
                let counted = mean + share / (p - 1.0);
                let (exact, _) = lifted_valuation(&f, prime, i128::from(root));
                assert!(
                    (exact - counted).abs() < 1e-12,
                    "{coefficients:?} at {prime}, root {root}: {exact} against {counted} from {counts:?}"
                );
            }
            assert!(
                lifted > 0,
                "{coefficients:?} has no multiple root at {prime}"
            );
        }
    }

    /// A polynomial with a repeated root is no candidate, and the
    /// recursion on it has no end of its own: the bound on a squarefree
    /// polynomial's depth ends it, with a finite share no less than the
    /// levels counted.
    #[test]
    fn a_repeated_root_ends_at_the_bound() {
        // (x − 1)²(x + 3) = x³ + x² − 5x + 3, at 5 and at 2.
        let f = PolyZ::from_i64_slice(&[3, -5, 1, 1]);
        for prime in [5u64, 2] {
            let (mean, second) = lifted_valuation(&f, prime, 1);
            assert!(mean.is_finite() && second.is_finite(), "{mean} {second}");
            assert!(mean > 2.0 / (prime as f64 + 1.0), "p = {prime}: {mean}");
        }
        assert!(deepest_branch(&f, 5) >= 1);
    }
}
