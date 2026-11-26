//! The raw pairs of Kleinjung's second algorithm at one leading coefficient.
//! The linear side's `m₂` is found where roots modulo `p²` collide, and the
//! pair is then expanded.

use super::super::factor_bases::ROOT_SEED;
use super::super::polynomial_selection::{self, Yardstick};
#[cfg(test)]
use super::SearchParameters;
use super::MIN_DEGREE;
use rump::modular::{Montgomery64, Residue64};
use rump::polynomial::PolyZ;
use rump::{BigInt, BigUint};

/// The band's primes with what the collision search takes of each: its
/// square as a Montgomery modulus, so that a product modulo it is a
/// reduction and no division.
pub(super) struct BandPrimes {
    primes: Vec<u64>,
    /// Arithmetic modulo each prime's square.
    squares: Vec<Montgomery64>,
}

impl BandPrimes {
    /// The band of these primes, each odd and below `2³²`.
    pub(super) fn new(primes: &[u64]) -> Self {
        Self {
            primes: primes.to_vec(),
            squares: primes
                .iter()
                .map(|&p| {
                    Montgomery64::new(p * p).expect("a band prime is odd and its square a word")
                })
                .collect(),
        }
    }

    /// For a special prime `q` past the band and each band prime `p`,
    /// what the special-`q` variant shifts a root by: the inverse of `q²`
    /// modulo `p²`, as a residue, and the least multiple of `p²` at or
    /// past `q²`, which makes a band root less a root of `q` a positive
    /// word. They depend on the two primes alone, so they are taken once
    /// for a special prime and used at every leading coefficient.
    pub(super) fn shifts_of(&self, q: u64) -> Vec<(Residue64, u64)> {
        let q_square = q * q;
        self.squares
            .iter()
            .map(|square| {
                let modulus = square.modulus();
                let inverse = rump::modular::mod_inverse_u64(q_square % modulus, modulus)
                    .expect("a special prime is past the band and prime to it");
                (square.enter(inverse), q_square.next_multiple_of(modulus))
            })
            .collect()
    }
}

/// The multiplier of the shifted roots' hash, `⌊2⁶⁴/φ⌋` made odd:
/// multiplying by the golden ratio's fraction and taking the leading bits
/// spreads keys that lie close together furthest apart (Knuth, *The Art
/// of Computer Programming* 3, section 6.4, the multiplicative method).
const GOLDEN_MULTIPLIER: u64 = 0x9e37_79b9_7f4a_7c15;

/// A slot of [`Shifted`] that holds no root. A root is below its prime's
/// square, which is below this.
const VACANT: u64 = u64::MAX;

/// The set of the band's roots as one root of a special prime shifts
/// them, to tell whether two of them agree. A collision is rare, some
/// thousandths of one a leading coefficient and special prime
/// ([`super::SearchParameters::expected_a_special`]), so the roots go into
/// the set as they are made, and are made again and sorted for their
/// pairs only where the set has met one twice. Kept by the caller across
/// leading coefficients.
pub(super) struct Shifted {
    /// An open-addressed set, probed linearly: a power of two of slots,
    /// at least twice the roots, so that a root not yet in it is settled
    /// in 2.5 probes on average (Knuth, as above, the linear probe's
    /// `(1 + 1/(1 − α)²)/2` at a load `α` of a half).
    slots: Vec<u64>,
    /// The roots taken.
    taken: usize,
    /// Whether the set has met a root twice.
    met_twice: bool,
}

impl Shifted {
    pub(super) const fn new() -> Self {
        Self {
            slots: Vec::new(),
            taken: 0,
            met_twice: false,
        }
    }

    /// Emptied, for at most `count` roots.
    fn begin(&mut self, count: usize) {
        self.slots.clear();
        self.slots
            .resize((2 * count).next_power_of_two().max(2), VACANT);
        self.taken = 0;
        self.met_twice = false;
    }

    /// The root `key` taken.
    fn take(&mut self, key: u64) {
        debug_assert_ne!(key, VACANT);
        self.taken += 1;
        // Half the slots stay vacant, so the probe below ends.
        debug_assert!(2 * self.taken <= self.slots.len());
        let mask = self.slots.len() - 1;
        let bits = self.slots.len().trailing_zeros();
        let mut slot = (key.wrapping_mul(GOLDEN_MULTIPLIER) >> (u64::BITS - bits)) as usize;
        loop {
            let held = self.slots[slot];
            if held == VACANT {
                self.slots[slot] = key;
                return;
            }
            if held == key {
                self.met_twice = true;
                return;
            }
            slot = (slot + 1) & mask;
        }
    }
}

/// One leading coefficient's side of Kleinjung's second algorithm: the
/// numbers its expansions are made from, and the band's roots.
///
/// Kleinjung (*Polynomial selection*, CADO workshop on integer
/// factorization, Nancy, 2008), as set out by Bai (*Polynomial selection
/// for the number field sieve*, PhD thesis, ANU, 2011, §4.2, Algorithm
/// 4.1): with `ñ = d^d c_d^{d−1} n` and `m̃ = d·c_d·m₁ + c_{d−1}·m₂`,
/// `ñ = m̃^d + m₂²·R̃`, and `c_{d−2} ≈ R̃/(d²c_d m̃^{d−2}) ≈ m₀·σ̃/m₂²`
/// for `σ̃ = m̃ − ñ^{1/d}`. So `m̃` is sought near `m̃₀ = ⌊ñ^{1/d}⌋` with
/// `ñ ≡ m̃^d` modulo the square of `m₂`: for each band prime `p` the roots
/// `r_p` of `ñ ≡ (m̃₀ + r)^d (mod p²)`, and `m₂ = p₁p₂` where two primes
/// share a root ([`Self::plain_pairs`]). Collisions are rare, one in
/// `log² B` a coefficient, so the special-`q` variant multiplies them
/// ([`Self::special_pairs`]): for a prime `q` past the band with a root
/// `r_q` modulo `q²`, each `p` gives `i_p` with
/// `r_q + i_p q² ≡ r_p (mod p²)`, two primes sharing an `i` give
/// `m₂ = p₁p₂q` and `r = r_q + i q²`, and every `q` is a fresh draw. Then
/// `c_{d−1} ≡ m̃/m₂ (mod d·c_d)` and `m₁ = (m̃ − c_{d−1}m₂)/(d·c_d)`. Each
/// pair `(m₁, m₂)` is the base of an expansion `n = Σ cᵢ m₁ⁱ m₂^{d−i}`
/// whose second coefficient is below `d·c_d` and whose third is of the
/// order of `m₁/B²`, where his 2006 construction's is of the order of `m₁`.
///
/// It holds a root and a prime's place for every root of the band, some
/// one a prime.
pub(super) struct Band {
    leading: u64,
    d_leading: u64,
    m_tilde_0: BigUint,
    /// `x^d − ñ`, whose roots modulo `p²` are the `m̃` with `ñ ≡ m̃^d`.
    power: PolyZ,
    /// `(r_p, the place of p in the band)` for every band prime and root,
    /// ascending.
    roots: Vec<(u64, u32)>,
}

impl Band {
    /// The band's roots at `leading` for a search of degree `d`.
    pub(super) fn new(n: &BigUint, leading: u64, d: usize, band: &BandPrimes) -> Self {
        let d_leading = d as u64 * leading;
        let n_tilde = BigUint::from_u64(d as u64)
            .pow_u64(d as u64)
            .mul(&BigUint::from_u64(leading).pow_u64(d as u64 - 1))
            .mul(n);
        let m_tilde_0 = n_tilde.nth_root_floor(d as u64);
        let mut coefficients = vec![BigInt::from_biguint(n_tilde).negated()];
        coefficients.resize(d, BigInt::zero());
        coefficients.push(BigInt::one());
        let mut this = Self {
            leading,
            d_leading,
            m_tilde_0,
            power: PolyZ::new(coefficients),
            roots: Vec::new(),
        };
        let mut generator = crate::rng::seeded_rng(ROOT_SEED ^ leading);
        for (place, &p) in band.primes.iter().enumerate() {
            if d_leading.is_multiple_of(p) {
                continue;
            }
            let found = this.roots_from_centre(p, &mut generator);
            this.roots
                .extend(found.into_iter().map(|r| (r, place as u32)));
        }
        this.roots.sort_unstable();
        this
    }

    /// The `r` below `q²` with `ñ ≡ (m̃₀ + r)^d (mod q²)`, in the order of
    /// the roots `m̃₀ + r` modulo `q²`.
    fn roots_from_centre(
        &self,
        q: u64,
        generator: &mut impl rump::random::RandomSource,
    ) -> Vec<u64> {
        let square = q * q;
        let centre = self.m_tilde_0.rem_u64(square);
        self.power
            .roots_mod_u64_power(q, 2, generator)
            .into_iter()
            .map(|y| (y + square - centre) % square)
            .collect()
    }

    /// The pair for `m₂` and the root `r`, where `m₂` is prime to `d·c_d`.
    fn pair(&self, m2: BigUint, r: u128) -> Option<(BigInt, BigUint)> {
        let m_tilde = BigInt::from_biguint(self.m_tilde_0.add(&BigUint::from_u128(r)));
        self.pair_from_root(&m_tilde, &m2).map(|m1| (m1, m2))
    }

    /// Solve `m̃ = d·c_d·m₁ + c_{d−1}·m₂` with `0 ≤ c_{d−1} < d·c_d`.
    /// Signed subtraction also admits an `m₂` larger than the root.
    fn pair_from_root(&self, m_tilde: &BigInt, m2: &BigUint) -> Option<BigInt> {
        let divisor = BigUint::from_u64(self.d_leading);
        let inverse = rump::modular::mod_inverse_u64(m2.rem_u64(self.d_leading), self.d_leading)?;
        let second = (u128::from(m_tilde.rem_euclid(&divisor).to_u64()?) * u128::from(inverse)
            % u128::from(self.d_leading)) as u64;
        let (m1, rest) = m_tilde
            .sub(&BigInt::from_biguint(m2.mul(&BigUint::from_u64(second))))
            .div_rem(&BigInt::from_biguint(divisor));
        debug_assert!(
            rest.is_zero(),
            "m̃ ≡ c_{{d−1}}·m₂ modulo d·c_d by construction"
        );
        Some(m1)
    }

    /// The pairs of collisions on the band alone.
    pub(super) fn plain_pairs(&self, band: &BandPrimes) -> Vec<(BigInt, BigUint)> {
        let roots: Vec<(u64, u64)> = self
            .roots
            .iter()
            .map(|&(r, place)| (r, band.primes[place as usize]))
            .collect();
        sharing_pairs(&roots)
            .filter_map(|(r, p1, p2)| self.pair(BigUint::from_u64(p1 * p2), u128::from(r)))
            .collect()
    }

    /// The pairs of the special-`q` variant for the special prime `q`,
    /// whose shifts are `shifts` ([`BandPrimes::shifts_of`]). `shifted`
    /// is room for the set of the band's roots, kept by the caller across
    /// leading coefficients.
    pub(super) fn special_pairs(
        &self,
        q: u64,
        shifts: &[(Residue64, u64)],
        band: &BandPrimes,
        shifted: &mut Shifted,
    ) -> Vec<(BigInt, BigUint)> {
        let mut pairs = Vec::new();
        if self.d_leading.is_multiple_of(q) {
            return pairs;
        }
        let mut generator = crate::rng::seeded_rng(ROOT_SEED ^ self.leading);
        let q_square = q * q;
        for r_q in self.roots_from_centre(q, &mut generator) {
            // i ≡ (r_p − r_q)·q⁻² (mod p²), a plain integer by one
            // reduction: the difference is taken up by a multiple of p²
            // past q², which r_q is below.
            let shift = |r_p: u64, place: u32| {
                let (inverse, multiple) = shifts[place as usize];
                band.squares[place as usize].mul_plain(r_p + (multiple - r_q), inverse)
            };
            shifted.begin(self.roots.len());
            for &(r_p, place) in &self.roots {
                shifted.take(shift(r_p, place));
            }
            if !shifted.met_twice {
                continue;
            }
            let mut agreeing: Vec<(u64, u64)> = self
                .roots
                .iter()
                .map(|&(r_p, place)| (shift(r_p, place), band.primes[place as usize]))
                .collect();
            agreeing.sort_unstable();
            for (i, p1, p2) in sharing_pairs(&agreeing) {
                let m2 = BigUint::from_u64(p1 * p2).mul(&BigUint::from_u64(q));
                let r = u128::from(r_q) + u128::from(i) * u128::from(q_square);
                pairs.extend(self.pair(m2, r));
            }
        }
        pairs
    }

    /// Enlarge `m₂` using square divisors of the residual, without changing
    /// `n`. For `D = d·c_d` and `T = D·m₁ + c_{d−1}·m₂`, the first two
    /// terms of the binomial expansion give `T^d ≡ d^d c_d^{d−1} n (mod m₂²)`.
    /// Thus `p² | (T^d − ñ)/m₂²` permits replacing `m₂` by `p·m₂` when
    /// `p` is prime to `D` and `T`. Use only primes below the existing band:
    /// they cannot supply a different collision seed's band or special primes.
    /// Distinct seed denominators therefore remain distinct after enlargement.
    /// This `T` need not be the original collision centre. Keep the original
    /// candidate too: a larger linear coefficient need not improve its norm.
    fn enlarged_pair(
        &self,
        f: &PolyZ,
        m1: &BigInt,
        m2: &BigUint,
        primes: &[u64],
    ) -> Option<(BigInt, BigUint)> {
        let d = f.degree()?;
        let m_tilde = m1
            .mul_biguint(&BigUint::from_u64(self.d_leading))
            .add(&f.coefficients()[d - 1].mul_biguint(m2));
        let (mut residual, rest) = self.power.evaluate(&m_tilde).abs().div_rem(&m2.mul(m2));
        // Zero has no finite maximal square divisor.
        if !rest.is_zero() || residual.is_zero() {
            return None;
        }
        let mut enlarged = m2.clone();
        for &p in primes {
            if self.d_leading.is_multiple_of(p) {
                continue;
            }
            let square = p * p;
            while residual.rem_u64(square) == 0 {
                if m_tilde.magnitude().rem_u64(p) == 0 {
                    break;
                }
                enlarged = enlarged.mul(&BigUint::from_u64(p));
                residual = residual.div_rem_u64(square).0;
            }
        }
        if enlarged == *m2 {
            return None;
        }
        self.pair_from_root(&m_tilde, &enlarged)
            .map(|m1| (m1, enlarged))
    }

    /// The original candidates of `pairs` and their square-divisor variants,
    /// each expanded and scored by size-only `E` in Kleinjung's normal form,
    /// after the translation that cancels `a_{d−2}`, for the ranking across
    /// leading coefficients. The form is for ranking only: survivors are
    /// optimised from the expansion itself ([`super::size_optimize`]), since
    /// this translation is a poor basin to descend from.
    pub(super) fn raws(
        &self,
        n: &BigUint,
        pairs: &[(BigInt, BigUint)],
        d: usize,
        yardstick: Yardstick,
        primes: &[u64],
    ) -> Vec<Raw> {
        let mut found = Vec::new();
        for (m1, m2) in pairs {
            let Some((f, g)) = expand(n, self.leading, m2, m1, d) else {
                continue;
            };
            let enlarged = self
                .enlarged_pair(&f, m1, m2, primes)
                .and_then(|(m1, m2)| expand(n, self.leading, &m2, &m1, d));
            for (f, g) in std::iter::once((f, g)).chain(enlarged) {
                let (normal, normal_g) = translate_to_kill_second(&f, &g);
                found.push(Raw {
                    e0: polynomial_selection::murphy_e_size_only(&normal, &normal_g, yardstick),
                    f,
                    g,
                });
            }
        }
        found
    }
}

/// The pairs `(m₁, m₂)` of one leading coefficient, the band's own and
/// then each special prime's: [`Band`] taken whole, for the tests.
#[cfg(test)]
pub(super) fn collision_pairs(
    n: &BigUint,
    leading: u64,
    d: usize,
    primes: &[u64],
    specials: &[u64],
) -> Vec<(BigInt, BigUint)> {
    let band = BandPrimes::new(primes);
    let at = Band::new(n, leading, d, &band);
    let mut pairs = at.plain_pairs(&band);
    let mut shifted = Shifted::new();
    for &q in specials {
        pairs.extend(at.special_pairs(q, &band.shifts_of(q), &band, &mut shifted));
    }
    pairs
}

/// The raw candidates of one leading coefficient: [`collision_pairs`]
/// expanded, for the tests.
#[cfg(test)]
pub(super) fn raw_candidates_for_leading(
    n: &BigUint,
    leading: u64,
    primes: &[u64],
    specials: &[u64],
    parameters: SearchParameters,
    yardstick: Yardstick,
) -> Vec<Raw> {
    let band = BandPrimes::new(primes);
    let pairs = collision_pairs(n, leading, parameters.degree, primes, specials);
    let small_primes = rump::number_theory::primes_below(parameters.prime_bound);
    Band::new(n, leading, parameters.degree, &band).raws(
        n,
        &pairs,
        parameters.degree,
        yardstick,
        &small_primes,
    )
}

/// Every two distinct primes that share a key in `sorted`, a list of
/// `(key, prime)` in ascending order, as `(key, lesser, greater)` in the
/// list's order. Three primes on one key are three pairs, not the two
/// that neighbours make.
pub(super) fn sharing_pairs(sorted: &[(u64, u64)]) -> impl Iterator<Item = (u64, u64, u64)> + '_ {
    sorted.chunk_by(|a, b| a.0 == b.0).flat_map(|group| {
        group
            .iter()
            .enumerate()
            .flat_map(move |(place, &(key, first))| {
                group[place + 1..]
                    .iter()
                    .filter(move |&&(_, second)| second != first)
                    .map(move |&(_, second)| (key, first, second))
            })
    })
}

/// A raw candidate: expanded and scored by size-only `E`.
pub(super) struct Raw {
    pub(super) e0: f64,
    pub(super) f: PolyZ,
    pub(super) g: PolyZ,
}

/// The translation that cancels `a_{d−2}`: the least real root of
/// `C(d,2)·a_d·t² + (d−1)·a_{d−1}·t + a_{d−2} = 0` in magnitude, or the
/// vertex when there is none, rounded; `None` below degree three or where
/// it is not finite.
fn kill_second_translation(f: &PolyZ) -> Option<BigInt> {
    let d = f.degree().unwrap_or(0);
    if d < MIN_DEGREE {
        return None;
    }
    let c = f.coefficients();
    // The quadratic divided through by a_d: its coefficients are the
    // ratios a_{d−1}/a_d and a_{d−2}/a_d, formed as differences of
    // logarithms so that coefficients of any size stay in range.
    let ratio_to_leading = |x: &BigInt| {
        if x.is_zero() {
            return 0.0;
        }
        let magnitude = (x.magnitude().ln_approx() - c[d].magnitude().ln_approx()).exp();
        if (x.sign() == rump::Sign::Negative) != (c[d].sign() == rump::Sign::Negative) {
            -magnitude
        } else {
            magnitude
        }
    };
    let (a_1, a_2) = (ratio_to_leading(&c[d - 1]), ratio_to_leading(&c[d - 2]));
    let quadratic = (d * (d - 1) / 2) as f64;
    let linear = (d - 1) as f64 * a_1;
    let discriminant = linear * linear - 4.0 * quadratic * a_2;
    let t = if discriminant >= 0.0 {
        let root = discriminant.sqrt();
        let t1 = (-linear + root) / (2.0 * quadratic);
        let t2 = (-linear - root) / (2.0 * quadratic);
        if t1.abs() < t2.abs() {
            t1
        } else {
            t2
        }
    } else {
        -linear / (2.0 * quadratic)
    };
    BigInt::from_f64_lossy(t)
}

/// The pair in Kleinjung's normal form: [`kill_second_translation`] applied
/// exactly to both sides, and the pair unchanged where there is none.
fn translate_to_kill_second(f: &PolyZ, g: &PolyZ) -> (PolyZ, PolyZ) {
    let Some(t) = kill_second_translation(f) else {
        return (f.clone(), g.clone());
    };
    let (p, m) = linear_parts(g);
    (f.translate(&t), translated_linear(&p, &m, &t))
}

/// The coefficients below the leading one from `F(m, p) = n`.
///
/// With `S_d = n`: `S_{i−1} = (S_i − a_i m^i)/p`, where `a_i` is the
/// representative of the class `S_i·m^{−i} (mod p)` nearest to the real
/// quotient `S_i/m^i`; the division is exact by the choice of the class,
/// and `a_0 = S_0`. `None` when `p ∤ n − a_d m^d` (the pair was not built
/// for this `p`) or when `m` is not invertible modulo `p`.
#[must_use]
pub(super) fn expand(
    n: &BigUint,
    leading: u64,
    p: &BigUint,
    m: &BigInt,
    d: usize,
) -> Option<(PolyZ, PolyZ)> {
    let p_big = BigInt::from_biguint(p.clone());
    let m_inverse = rump::modular::mod_inverse(&m.rem_euclid(p), p)?;
    // m, m², …, m^d once: the expansion is on the raw stage's hot path.
    let mut m_powers = Vec::with_capacity(d + 1);
    m_powers.push(BigInt::one());
    for i in 1..=d {
        let next = m_powers[i - 1].mul(m);
        m_powers.push(next);
    }
    let mut coefficients = vec![BigInt::zero(); d + 1];
    coefficients[d] = BigInt::from_i64(i64::try_from(leading).ok()?);
    let mut remaining = BigInt::from_biguint(n.clone()).sub(&coefficients[d].mul(&m_powers[d]));
    let (quotient, rest) = remaining.div_rem(&p_big);
    if !rest.is_zero() {
        return None;
    }
    remaining = quotient;
    let mut inverse_powers = vec![BigUint::one(); d];
    for i in 1..d {
        inverse_powers[i] = inverse_powers[i - 1].mul(&m_inverse).rem(p);
    }
    let half_p = p.div_rem_u64(2).0;
    for i in (1..d).rev() {
        let m_power = &m_powers[i];
        // The class: a_i ≡ S_i · m^{−i} (mod p).
        let class = remaining.rem_euclid(p).mul(&inverse_powers[i]).rem(p);
        // The nearest representative to the real quotient S_i / m^i.
        let nearest = remaining.div_rem(m_power).0;
        let adjust = BigInt::from_biguint(class).sub(&nearest).rem_euclid(p);
        let mut adjust = BigInt::from_biguint(adjust);
        if adjust.magnitude() > &half_p {
            adjust = adjust.sub(&p_big);
        }
        let coefficient = nearest.add(&adjust);
        let (next, rest) = remaining.sub(&coefficient.mul(m_power)).div_rem(&p_big);
        if !rest.is_zero() {
            return None;
        }
        coefficients[i] = coefficient;
        remaining = next;
    }
    coefficients[0] = remaining;
    let f = PolyZ::new(coefficients);
    let g = PolyZ::new(vec![m.negated(), p_big]);
    debug_assert_eq!(
        f.homogeneous_at(m, &BigInt::from_biguint(p.clone())),
        BigInt::from_biguint(n.clone())
    );
    Some((f, g))
}

/// `g = p·x − m` as `(p, m)`.
pub(super) fn linear_parts(g: &PolyZ) -> (BigInt, BigInt) {
    (g.leading_coefficient(), g.coefficients()[0].negated())
}

/// `g(x + t)` for `g = p·x − m`: `p·x + (p·t − m)`.
pub(super) fn translated_linear(p: &BigInt, m: &BigInt, t: &BigInt) -> PolyZ {
    PolyZ::new(vec![p.mul(t).sub(m), p.clone()])
}

#[cfg(test)]
mod tests {
    use super::Shifted;

    /// Exact square divisors may enlarge the rational side past a word;
    /// the seed still stands, and signed roots and a zero residual are safe.
    #[test]
    fn square_divisors_add_wide_candidates_without_replacing_the_seed() {
        use super::{Band, BandPrimes};
        use rump::{BigInt, BigUint};

        let primes = rump::number_theory::primes_below(13);
        let band = BandPrimes::new(&[13]);
        let yardstick = crate::gnfs::parameters::Parameters::for_digits(70).yardstick();
        let word = BigUint::from_u128(1u128 << 64);
        let p = BigUint::from_u64((1u64 << 61) - 1);
        let m = p
            .mul(&BigUint::from_u64(11))
            .mul(&word)
            .add(&BigUint::one());
        for coefficient in [0, 121] {
            let n = m
                .pow_u64(3)
                .add(&m.mul(&p.mul(&p)).mul(&BigUint::from_u64(coefficient)));
            let seed = (BigInt::from_biguint(m.clone()), p.clone());
            let candidates = Band::new(&n, 1, 3, &band).raws(
                &n,
                std::slice::from_ref(&seed),
                3,
                yardstick,
                &primes,
            );
            assert_eq!(
                candidates.len(),
                if coefficient == 0 { 1 } else { 2 },
                "an exact square divisor should add one candidate"
            );
            assert_eq!(candidates[0].g.coefficients()[1].abs(), p);
            if coefficient != 0 {
                let enlarged = candidates[1].g.coefficients()[1].abs();
                assert_eq!(enlarged, p.mul(&BigUint::from_u64(11)));
                assert!(enlarged.to_u64().is_none());
            }
            for raw in candidates {
                let (p, m) = super::linear_parts(&raw.g);
                assert_eq!(
                    raw.f.homogeneous_at(&m, &p),
                    BigInt::from_biguint(n.clone())
                );
            }
        }

        // f = x³ + x², m = −k, p = 9k−R, k = R/7+1. Then N=k²(p−k)>0,
        // T=6k−R<0 and (27N−T³)/p²=R. Its 7⁴ contributes two factors of 7;
        // 11 is not square, and 2 divides T so cannot preserve invertibility.
        let residual = word.mul(&BigUint::from_u64(7u64.pow(4) * 11));
        let k = residual.div_rem_u64(7).0.add(&BigUint::one());
        let p = k.mul(&BigUint::from_u64(9)).sub(&residual);
        let n = k.mul(&k).mul(&p.sub(&k));
        let m = BigInt::from_biguint(k).negated();
        assert!(p.to_u64().is_none());
        let candidates =
            Band::new(&n, 1, 3, &band).raws(&n, &[(m, p.clone())], 3, yardstick, &primes);
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].g.coefficients()[1].abs(), p);
        assert_eq!(
            candidates[1].g.coefficients()[1].abs(),
            p.mul(&BigUint::from_u64(49))
        );
        for raw in candidates {
            let (p, m) = super::linear_parts(&raw.g);
            assert!(m < BigInt::zero());
            assert_eq!(
                raw.f.homogeneous_at(&m, &p),
                BigInt::from_biguint(n.clone())
            );
        }
    }

    /// The set knows a pass in which two roots agree from one in which
    /// none do, against a sort of every pass: over passes of 64 keys
    /// drawn from few values, so that some repeat and some do not, and
    /// from many, so that none does while keys still share slots.
    #[test]
    fn the_set_knows_a_pass_in_which_two_roots_agree() {
        let mut state = 1u64;
        let mut draw = |below: u64| {
            // SplitMix64.
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) % below
        };
        let mut shifted = Shifted::new();
        let (mut with, mut without) = (0usize, 0usize);
        for below in [1u64 << 10, 1 << 12, 1 << 40] {
            for _ in 0..64 {
                let mut keys: Vec<u64> = (0..64).map(|_| draw(below)).collect();
                shifted.begin(keys.len());
                for &key in &keys {
                    shifted.take(key);
                }
                keys.sort_unstable();
                let agree = keys.windows(2).any(|two| two[0] == two[1]);
                assert_eq!(shifted.met_twice, agree);
                if agree {
                    with += 1;
                } else {
                    without += 1;
                }
            }
        }
        assert!(
            with >= 64 && without >= 64,
            "{with} with, {without} without"
        );
    }
}
