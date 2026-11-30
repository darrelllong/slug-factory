//! The rational and algebraic factor bases, and the quadratic characters.
//!
//! For a coprime pair `(a, b)`, the two forms are
//!
//! - `G(a, b) = g₁a + g₀b`, the rational value;
//! - `F(a, b) = Σ fᵢ aⁱ b^{d−i}`, the algebraic norm form.
//!
//! A base entry is a root `(p, r)` of the corresponding polynomial in
//! `ℙ¹(𝔽_p)`. An affine root contributes when `a ≡ rb (mod p)`; a
//! projective root contributes when `p | b`. Relations may also contain
//! accepted large primes outside these bases.
//!
//! See Pomerance, *A Tale of Two Sieves*, Notices of the AMS 43 (1996),
//! 1473–1485, for the factor-base construction.
//!
//! # Projective roots
//!
//! When `p | f_d`, the form `F` also vanishes on pairs with `p | b`, which no
//! affine `r` describes. That is the root at infinity of `f` modulo `p`, a
//! base element like any other: it names the prime ideal (or ideals, when
//! the root is repeated) above `p` at which `α` has a pole, and divides
//! exactly the pairs with `p | b`. It is written `root = prime`
//! ([`super::polynomial_pair::roots_in_projective_line`]), so every
//! `(prime, root)` key stays a pair of words. The rational side has one
//! when `p | g₁`; a monic polynomial has none.
//!
//! # Primes dividing the discriminant
//!
//! Every root of `f` modulo every prime below the bound is in the base,
//! ramified and index-dividing primes included. What the base claims of a
//! pair `(p, r)` is only this: for coprime `(a, b)` with `(a : b) ≡ r`, the
//! whole of `v_p(F(a, b))` is charged to the column of `(p, r)`. That
//! bookkeeping, the `e_{p,r}` of Buhler, Lenstra and Pomerance (*Factoring
//! integers with the number field sieve*, in A. K. Lenstra and H. W. Lenstra
//! Jr. (eds.), *The development of the number field sieve*, LNM 1554,
//! Springer, 1993, 50–94), is exact for every prime, because `(a : b)` is
//! one point of `ℙ¹(𝔽_p)`.
//!
//! Where `r` is a simple root of `f` modulo `p`, one degree-one prime ideal
//! has residue point `r` and the column is that ideal's valuation. Where `r`
//! is a repeated root, several ideals may share the point and the column is
//! the sum of their valuations, so an even column does not make each
//! valuation even. The quadratic characters settle that heuristically (a
//! non-square fails a random character with probability about one half, as
//! both Adleman and Buhler, Lenstra and Pomerance state), and the algebraic
//! square root verifies its square exactly, so a dependency that slips past
//! the characters is rejected if that exact check fails.
//!
//! Primes dividing `disc f` are retained, as are projective roots at primes
//! dividing `f_d`. These sets need not coincide: `2x² + x + 1` has leading
//! coefficient 2 and discriminant −7.
//!
//! # Quadratic characters
//!
//! Away from the exceptional primes described above, even ideal valuations
//! make the product ideal a square. This is weaker than
//! making the *element* a square: the class group and the units are
//! invisible in the exponent vectors. The repair (Adleman, *Factoring
//! numbers using singular integers*, STOC 1991, 64–71) appends quadratic
//! characters: primes `q` beyond the factor base, not dividing `f_d`, with a
//! simple root `s` of `f` (`f'(s) ≢ 0`, so the character is well defined),
//! recording the Legendre symbol `((a − bs)/q)` as one more bit per
//! relation. A genuine square has every character `+1`; requiring all `k`
//! to cancel in the dependency removes the obstruction with probability
//! about `1 − 2^{−k}`.

use super::config::CONFIG;
use rump::integer::WordReciprocal;
use rump::polynomial::PolyZ;
use rump::{BigInt, BigUint};

use std::num::NonZeroU64;

use super::polynomial_pair::{self, PolynomialPair};
use crate::rng;

/// The seed every root-finding generator here derives from: the bases',
/// the special primes', `α`'s and the polynomial search's.
///
/// XORed with the prime, or with the search's leading coefficient, so each
/// Cantor–Zassenhaus root finding (Cantor and Zassenhaus, Math. Comp. 36
/// (1981), 587–592; rump's `PolyMod::roots`) runs on its own reproducible
/// stream whatever the schedule. The stream cannot change the answer: the
/// splitting is exact, ending when every root of `gcd(f, x^p − x)` is
/// separated, so its draws choose how the roots are separated and never
/// which are found, and rump returns each root set ascending. Any fixed
/// value would serve. rump gives up, with a panic, after 256 draws in a
/// row that separate nothing; that limit is rump's and no seed's.
pub(super) const ROOT_SEED: u64 = 0x9f5b_2c17_a3e4_d081;

/// A rational factor base element: `p`, with the root of `g` modulo it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RationalPrime {
    /// The prime.
    pub prime: u64,
    /// The root of `g` in `ℙ¹(𝔽_p)`: `−g₀/g₁ mod p`, or `prime` itself for
    /// the projective root when `p | g₁`. `p | G(a, b)` exactly when
    /// `a ≡ b · root (mod p)`, or when `p | b` for the projective root.
    pub root: u64,
}

/// An algebraic factor base element: the prime ideal above `p` picked out by
/// the root `r` of `f` in `ℙ¹(𝔽_p)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AlgebraicPrime {
    /// The rational prime below the ideal.
    pub prime: u64,
    /// A root of `f` modulo `p`, or `prime` itself for the projective root
    /// when `p | f_d`. The ideal divides `F(a, b)` exactly when
    /// `a ≡ root · b (mod p)`, or when `p | b` for the projective root.
    pub root: u64,
}

/// A prime power `p^e` (`e ≥ 2`) with a root of its side's polynomial
/// modulo it: the sieve adds `log p` for it on top of the prime's own, and
/// nothing else — no matrix column, no confirmation divisor, since the
/// prime's exponent is counted exactly at confirmation whatever the
/// sieve added.
///
/// Without these the sieve adds one `log p` for a value `p^e` divides,
/// and the threshold must carry the shortfall as slack, admitting many
/// false candidates. An affine root `r` of `f` modulo `p^e` divides
/// `F(a, b)` where `a ≡ r·b`. Where `p` divides `b` the value is
/// `a^d·f*(b/a)` for the reversed polynomial `f*(y) = y^d f(1/y)`, and a
/// root `y` of `f*` modulo `p^e` with `p | y` divides it where `b ≡ y·a`:
/// the lifts of the projective root. A prime dividing the leading
/// coefficient has them, and a leading coefficient `2⁷·3²·5²`, as the
/// polynomial selection of CADO-NFS makes them, puts four factors of two
/// into every value with `b` even where the prime's own stride adds
/// one, bits the score falls short by unless the lifts are sieved. The lifts branch
/// where the root is not
/// simple, and every branch is an entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PrimePower {
    /// The prime.
    pub prime: u64,
    /// `p^e`.
    pub modulus: u64,
    /// A root modulo `p^e`: of `f`, dividing where `a ≡ root·b`, or of the
    /// reversed polynomial where `reversed`, dividing where `b ≡ root·a`.
    pub root: u64,
    /// Whether `root` is a root of the reversed polynomial.
    pub reversed: bool,
}

/// A quadratic character: a prime beyond the bases with a simple affine
/// root of `f`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Character {
    /// The prime.
    pub prime: u64,
    /// A simple root of `f` modulo it.
    pub root: u64,
}

/// One factor-base congruence prepared for repeated exact confirmation.
///
/// Kept beside rather than inside [`RationalPrime`] and [`AlgebraicPrime`]:
/// the sieve streams those compact pairs for every stride, and only
/// confirmation needs the reciprocal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ConfirmationDivisor {
    root: u64,
    projective: bool,
    reciprocal: WordReciprocal,
}

impl ConfirmationDivisor {
    pub(super) fn new(prime: u64, root: u64) -> Self {
        Self {
            root,
            projective: polynomial_pair::is_projective(prime, root),
            reciprocal: WordReciprocal::new(
                NonZeroU64::new(prime).expect("factor-base primes are non-zero"),
            ),
        }
    }

    /// Whether this divisor's ideal divides the value at `(a, b)`:
    /// `a ≡ root·b` for an affine root, `p | b` for the projective one.
    pub(super) fn divides(self, a: i128, b: i128) -> bool {
        let b = self.reciprocal.rem_euclid_i128(b);
        if self.projective {
            return b == 0;
        }
        let a = self.reciprocal.rem_euclid_i128(a);
        let product = self.root.checked_mul(b).map_or_else(
            || {
                (u128::from(self.root) * u128::from(b) % u128::from(self.reciprocal.divisor()))
                    as u64
            },
            |product| self.reciprocal.rem(product),
        );
        a == product
    }

    /// The prime.
    pub(super) fn prime(self) -> u64 {
        self.reciprocal.divisor()
    }

    /// Divides the prime out of `value` as often as it goes: the exponent.
    /// The remainder is taken first, without a quotient to allocate, so the
    /// failing division allocates nothing.
    pub(super) fn divide_out(self, value: &mut BigUint) -> u32 {
        let mut exponent = 0;
        while value.rem_reciprocal(&self.reciprocal) == 0 {
            *value = value.div_rem_reciprocal(&self.reciprocal).0;
            exponent += 1;
        }
        exponent
    }
}

/// Everything the matrix has columns for: built from one pair by
/// [`build`], every side's arrays aligned by construction, entry for entry,
/// and cut back only within the bounds it was built to.
///
/// What it costs to build: a root finding modulo every prime below each
/// bound, rump's `roots_mod_u64`, which past the least primes is the
/// gcd with `x^p − x` and a splitting, polynomial in `d` the degree and
/// `log p`; the lifts of the small primes' powers; and a root finding per
/// character prime past the window. What it holds is at most `π(B)`
/// rational entries and `d·π(B)` algebraic ones, an entry an affine root,
/// each with its confirmation divisor and its log; the rational side's
/// degree is one. The base is bounded by its index, 32 bits, after root
/// finding; the primes themselves are enumerated before, by a sieve of
/// `O(B)` bytes, which is the construction's memory.
#[derive(Clone, Debug)]
pub struct Bases {
    /// Rational entries, ascending by `(prime, root)`; one per prime.
    pub rational: Vec<RationalPrime>,
    /// Algebraic prime ideals, ascending by `(prime, root)`.
    pub algebraic: Vec<AlgebraicPrime>,
    /// Rational base entries prepared for confirmation, in matrix order.
    pub(super) rational_confirmation: Vec<ConfirmationDivisor>,
    /// Algebraic base entries prepared for confirmation, in matrix order.
    pub(super) algebraic_confirmation: Vec<ConfirmationDivisor>,
    /// Quadratic characters.
    pub characters: Vec<Character>,
    /// Prime powers sieved on the rational side.
    pub rational_powers: Vec<PrimePower>,
    /// Prime powers sieved on the algebraic side.
    pub algebraic_powers: Vec<PrimePower>,
    /// What the sieve adds to a point's score for each entry, in the entries'
    /// order: `log₂ p` rounded, and for a power its prime's. Computed once for
    /// the base, not once a prime a lattice.
    pub(super) rational_logs: Vec<u16>,
    pub(super) algebraic_logs: Vec<u16>,
    pub(super) rational_power_logs: Vec<u16>,
    pub(super) algebraic_power_logs: Vec<u16>,
}

/// What the sieve adds to a point's score for a prime: `log₂ p` rounded.
fn rounded_log(prime: u64) -> u16 {
    u16::from(crate::log2_round(prime))
}

/// Matrix columns ahead of the three groups: the two signs and the
/// relation-count parity.
///
/// A square product of rationals must be positive, and so must a square
/// product of norms, since `N(β)² = N(β²)`; hence the two sign columns. The
/// third column is set on every relation, so a dependency uses an even
/// number of them: the congruence carries `f_d^{|S|}` and `g₁^{|S|}`, which
/// are squares only for even `|S|` (derivation in
/// [`super::polynomial_pair`]; Buhler, Lenstra and Pomerance, *Factoring
/// integers with the number field sieve*, LNM 1554, 1993, 50–94). For a
/// monic pair it costs one relation; keeping it unconditional keeps one
/// layout.
///
/// Shared by [`Bases::columns`] and
/// [`super::relation::Relation::parity_row`] so the two cannot disagree.
pub const PREFIX_COLUMNS: usize = 3;

impl Bases {
    /// Total matrix width: the prefix columns, then the three groups.
    #[must_use]
    pub fn columns(&self) -> usize {
        PREFIX_COLUMNS + self.rational.len() + self.algebraic.len() + self.characters.len()
    }

    /// Whether the prime ideal `(prime, root)` carries a quadratic character.
    ///
    /// The pair, not the prime. A character `(q, s)` is the Legendre symbol
    /// of `a − b·s`, and [`usable_for_characters`] drops any pair where that
    /// vanishes. On the lattice of `(q, s)` it vanishes everywhere, by the
    /// lattice's defining congruence, so that lattice yields nothing.
    ///
    /// On the lattice of `(q, r)` with `r ≢ s` it does not vanish:
    /// `a − b·s ≡ b(r − s) (mod q)`, and `q ∤ b` there, since `q | b` with
    /// `a ≡ r·b` would contradict coprimality. Barring the whole prime would
    /// discard the other roots' lattices.
    #[must_use]
    pub fn is_character(&self, prime: u64, root: u64) -> bool {
        self.characters
            .iter()
            .any(|character| character.prime == prime && character.root == root)
    }
}

/// Builds the bases for a polynomial pair.
///
/// `rational_bound` and `algebraic_bound` cap the primes in each base;
/// `character_count` is how many quadratic characters to append, taken from
/// well beyond `algebraic_bound` — see `CONFIG.bases.character_window`.
#[must_use]
pub fn build(
    pair: &PolynomialPair,
    rational_bound: u64,
    algebraic_bound: u64,
    character_count: usize,
    workers: crate::Parallelism,
) -> Bases {
    let rational: Vec<RationalPrime> = roots_below(pair.rational(), rational_bound, workers)
        .map(|(prime, root)| RationalPrime { prime, root })
        .collect();
    let algebraic: Vec<AlgebraicPrime> = roots_below(pair.algebraic(), algebraic_bound, workers)
        .map(|(prime, root)| AlgebraicPrime { prime, root })
        .collect();

    // Relations and bucket hits index a base entry in 32 bits, with the top
    // value reserved as the sieve's "no hint"; refuse a larger base here.
    let characters = collect_characters(
        pair.algebraic(),
        algebraic_bound.saturating_mul(CONFIG.bases.character_window),
        character_count,
        workers,
    );
    // The matrix indexes every column — a prefix column, a rational or
    // algebraic base entry, or a character — in 32 bits, with `u32::MAX`
    // reserved as a sentinel, so their sum must stay below it. The per-base
    // sizes alone do not bound the total.
    let columns = PREFIX_COLUMNS + rational.len() + algebraic.len() + characters.len();
    assert!(
        columns < u32::MAX as usize,
        "{columns} columns: the matrix is indexed in thirty-two bits"
    );
    let rational_powers = prime_powers(pair.rational(), rational_bound);
    let algebraic_powers = prime_powers(pair.algebraic(), algebraic_bound);
    let rational_confirmation = rational
        .iter()
        .map(|entry| ConfirmationDivisor::new(entry.prime, entry.root))
        .collect();
    let algebraic_confirmation = algebraic
        .iter()
        .map(|entry| ConfirmationDivisor::new(entry.prime, entry.root))
        .collect();

    Bases {
        rational_logs: rational.iter().map(|e| rounded_log(e.prime)).collect(),
        algebraic_logs: algebraic.iter().map(|e| rounded_log(e.prime)).collect(),
        rational_power_logs: rational_powers
            .iter()
            .map(|e| rounded_log(e.prime))
            .collect(),
        algebraic_power_logs: algebraic_powers
            .iter()
            .map(|e| rounded_log(e.prime))
            .collect(),
        rational,
        algebraic,
        rational_confirmation,
        algebraic_confirmation,
        characters,
        rational_powers,
        algebraic_powers,
    }
}

/// Every `(prime, root)` of the polynomial in `ℙ¹(𝔽_p)` for the primes
/// below `bound`, ascending. Root finding dominates and is independent per
/// prime, so the primes are fanned out; each seeds its own generator and
/// rump sorts the roots, so the result does not depend on the worker count.
fn roots_below(
    polynomial: &PolyZ,
    bound: u64,
    workers: crate::Parallelism,
) -> impl Iterator<Item = (u64, u64)> {
    let primes = rump::number_theory::primes_below(bound);
    workers
        .map_ordered(&primes, |_, &prime| {
            let mut generator = rng::seeded_rng(ROOT_SEED ^ prime);
            polynomial_pair::roots_in_projective_line(polynomial, prime, &mut generator)
                .into_iter()
                .map(|root| (prime, root))
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
}

/// The prime powers `p^e ≤ bound`, `e ≥ 2`, with every affine root of the
/// polynomial modulo each, ascending: every prime that has such a power,
/// which is every prime to `⌊√bound⌋`.
fn prime_powers(polynomial: &PolyZ, bound: u64) -> Vec<PrimePower> {
    let mut powers = Vec::new();
    let degree = polynomial.degree().expect("a side has a degree");
    for prime in rump::number_theory::primes_below(bound.isqrt() + 1) {
        let big_prime = BigUint::from_u64(prime);
        let mut modulus = prime;
        let mut exponent = 1u32;
        while let Some(next) = modulus.checked_mul(prime).filter(|&m| m <= bound) {
            modulus = next;
            exponent += 1;
            let roots: Vec<u64> = if degree == 1 {
                // g₁·x + g₀ ≡ 0 (mod p^e): one root when p ∤ g₁.
                let big_modulus = BigUint::from_u64(modulus);
                let g1 = polynomial.leading_coefficient().rem_euclid(&big_modulus);
                let g0 = polynomial.coefficients()[0].rem_euclid(&big_modulus);
                match g1
                    .to_u64()
                    .and_then(|g1| rump::modular::mod_inverse_u64(g1, modulus))
                {
                    Some(inverse) => {
                        let g0 = g0.to_u64().expect("a residue fits");
                        let negated = if g0 == 0 { 0 } else { modulus - g0 };
                        vec![
                            ((u128::from(negated) * u128::from(inverse)) % u128::from(modulus))
                                as u64,
                        ]
                    }
                    None => Vec::new(),
                }
            } else {
                let mut generator = rng::seeded_rng(ROOT_SEED ^ modulus);
                polynomial
                    .roots_mod_prime_power(&big_prime, exponent, &mut generator)
                    .into_iter()
                    .map(|root| root.to_u64().expect("a residue mod a word fits a word"))
                    .collect()
            };
            for root in roots {
                powers.push(PrimePower {
                    prime,
                    modulus,
                    root,
                    reversed: false,
                });
            }
        }
        powers.extend(reversed_powers(polynomial, prime, bound));
    }
    powers
}

/// The lifts of the projective root of `prime` to its powers within the
/// bound, where it divides the leading coefficient: the roots `y` of the
/// reversed polynomial modulo `p^e`, `e ≥ 2`, with `p | y`; the first
/// power is the base's own projective entry. A level with more lifts than
/// `CONFIG.bases.most_reversed_roots` ends the lifting. See [`PrimePower`].
fn reversed_powers(polynomial: &PolyZ, prime: u64, bound: u64) -> Vec<PrimePower> {
    let big_prime = BigUint::from_u64(prime);
    if polynomial.leading_coefficient().magnitude().rem_u64(prime) != 0 {
        return Vec::new();
    }
    let reversed = PolyZ::new(polynomial.coefficients().iter().rev().cloned().collect());
    // A content divisible by the power would make every residue a root;
    // a primitive polynomial has none, and the lift is not asked for it.
    let content_valuation = polynomial
        .coefficients()
        .iter()
        .filter(|c| !c.is_zero())
        .map(|c| {
            let mut value = c.magnitude().clone();
            let mut count = 0u32;
            while value.rem_u64(prime) == 0 {
                value = value.div_rem_u64(prime).0;
                count += 1;
            }
            count
        })
        .min()
        .unwrap_or(0);
    let mut powers = Vec::new();
    let mut modulus = prime;
    let mut exponent = 1u32;
    while let Some(next) = modulus.checked_mul(prime).filter(|&m| m <= bound) {
        modulus = next;
        exponent += 1;
        if content_valuation >= exponent {
            break;
        }
        let mut generator = rng::seeded_rng(ROOT_SEED ^ modulus);
        let lifts: Vec<u64> = reversed
            .roots_mod_prime_power(&big_prime, exponent, &mut generator)
            .into_iter()
            .map(|root| root.to_u64().expect("a residue mod a word fits a word"))
            .filter(|root| root % prime == 0)
            .collect();
        if lifts.is_empty() || lifts.len() > CONFIG.bases.most_reversed_roots {
            break;
        }
        for root in lifts {
            powers.push(PrimePower {
                prime,
                modulus,
                root,
                reversed: true,
            });
        }
    }
    powers
}

/// Primes past `lower_bound` carrying a simple affine root of `f`: `wanted`
/// of them, or fewer where the primes past the bound run out, which the
/// caller reads in the length. Odd primes only: the character is the
/// Legendre symbol, which 2 has none of.
fn collect_characters(
    f: &PolyZ,
    lower_bound: u64,
    wanted: usize,
    workers: crate::Parallelism,
) -> Vec<Character> {
    if wanted == 0 {
        return Vec::new();
    }
    let derivative = f.derivative();
    let mut characters = Vec::with_capacity(wanted);
    // The primes past the bound in order, from a sieve a window at a time:
    // a few dozen characters want a few hundred primes, where sieving to
    // twice the bound is a byte for every odd number below it. Fanned out
    // one prime per worker, gathered in prime order, taken until
    // `wanted`, so the choice matches a serial scan; root finding is the
    // whole cost, and the overshoot is at most one chunk.
    let chunk = workers.count();
    let mut primes = rump::number_theory::primes_past(lower_bound.max(2));
    loop {
        let window_chunk: Vec<u64> = primes.by_ref().take(chunk).collect();
        if window_chunk.is_empty() {
            return characters;
        }
        let found = workers.map_ordered(&window_chunk, |_, &prime| {
            let modulus = BigUint::from_u64(prime);
            // A prime dividing the leading coefficient has a projective
            // root and a reduced degree; the Legendre symbol of `a − bs`
            // is not the character of `a − bα` there. Skip the prime.
            let leading = f.coefficients().last().expect("f has a degree");
            if leading.magnitude().rem_u64(prime) == 0 {
                return Vec::new();
            }
            let mut generator = rng::seeded_rng(ROOT_SEED ^ prime);
            f.roots_mod_u64(prime, &mut generator)
                .into_iter()
                .filter(|&root| {
                    // A simple root, or the character is not well defined.
                    let slope = derivative
                        .evaluate(&BigInt::from_biguint(BigUint::from_u64(root)))
                        .rem_euclid(&modulus);
                    !slope.is_zero()
                })
                .map(|root| Character { prime, root })
                .collect::<Vec<_>>()
        });
        for character in found.into_iter().flatten() {
            characters.push(character);
            if characters.len() == wanted {
                return characters;
            }
        }
    }
}

/// The quadratic character bit: `0` when the Legendre symbol is `+1`, `1`
/// otherwise.
///
/// A relation whose `a − bs` is divisible by `q` would give a symbol of zero,
/// which carries no information and would corrupt the column; such relations
/// are rejected upstream by [`usable_for_characters`].
#[must_use]
pub fn character_bit(character: Character, a: i128, b: i128) -> u8 {
    match rump::number_theory::jacobi_u64(character_residue(character, a, b), character.prime) {
        Some(1) => 0,
        _ => 1,
    }
}

/// `(a − b·r) mod p` in machine words.
///
/// Each coordinate is reduced first, so the product is of two residues
/// below `p`. A sieve's coordinates fit a word and its character primes are
/// under 2³², so the product fits `u64` and each reduction is a machine
/// division, where in `u128` it is a call: three of them a character, 32
/// characters a relation. Past
/// either, the product is taken in `u128`, which fits it for any word-sized
/// `p`.
fn character_residue(character: Character, a: i128, b: i128) -> u64 {
    let prime = character.prime;
    if let (Ok(a), Ok(b), true) = (i64::try_from(a), i64::try_from(b), prime < 1 << 32) {
        let signed = prime as i64;
        let product = (b.rem_euclid(signed) as u64) * (character.root % prime) % prime;
        return (a.rem_euclid(signed) as u64 + prime - product) % prime;
    }
    let p = i128::from(character.prime);
    let wide = u128::from(character.prime);
    let product = (b.rem_euclid(p) as u128) * u128::from(character.root % character.prime) % wide;
    ((a.rem_euclid(p) as u128 + wide - product) % wide) as u64
}

/// Whether every character is defined on this relation.
#[must_use]
pub fn usable_for_characters(characters: &[Character], a: i128, b: i128) -> bool {
    characters
        .iter()
        .all(|character| character_residue(*character, a, b) != 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gnfs::polynomial_pair::{from_resultant, homogeneous_value};
    use crate::gnfs::polynomial_selection::selected_pair as setup;

    #[test]
    fn the_bases_do_not_depend_on_the_worker_count() {
        // Field by field, since equal lengths would pass a scrambled base.
        let setup = setup("7737210821380255499");
        let one = build(
            &setup,
            2_000,
            4_000,
            16,
            crate::Parallelism::Fixed(std::num::NonZeroUsize::new(1).expect("one")),
        );
        let many = build(
            &setup,
            2_000,
            4_000,
            16,
            crate::Parallelism::Fixed(std::num::NonZeroUsize::new(11).expect("eleven")),
        );
        assert_eq!(one.rational, many.rational);
        assert_eq!(one.algebraic, many.algebraic);
        assert_eq!(one.rational_confirmation, many.rational_confirmation);
        assert_eq!(one.algebraic_confirmation, many.algebraic_confirmation);
        assert_eq!(one.characters, many.characters);
    }

    #[test]
    fn algebraic_roots_really_are_roots() {
        let setup = setup("2653376516633118474876000170573281");
        let bases = build(&setup, 500, 500, 8, crate::Parallelism::Available);
        assert!(!bases.algebraic.is_empty());
        for element in &bases.algebraic {
            assert!(
                !polynomial_pair::is_projective(element.prime, element.root),
                "a monic f has no projective root"
            );
            let modulus = BigUint::from_u64(element.prime);
            let value = setup
                .algebraic()
                .evaluate(&BigInt::from_biguint(BigUint::from_u64(element.root)))
                .rem_euclid(&modulus);
            assert!(
                value.is_zero(),
                "f({}) ≢ 0 mod {}",
                element.root,
                element.prime
            );
        }
    }

    #[test]
    fn the_algebraic_divisibility_rule_holds_both_ways() {
        // For coprime (a, b), p | F(a, b) exactly when some base entry
        // (p, r) divides by its rule, ramified primes included: the
        // invariant the algebraic sieve rests on.
        let setup = setup("7737210821380255499");
        let bases = build(&setup, 200, 200, 4, crate::Parallelism::Available);
        let discriminant = setup.algebraic().discriminant().magnitude().clone();
        let mut ramified_checked = false;
        for prime in bases.rational.iter().map(|e| e.prime) {
            if discriminant.rem_u64(prime) == 0 {
                ramified_checked = true;
            }
            let roots: Vec<u64> = bases
                .algebraic
                .iter()
                .filter(|e| e.prime == prime)
                .map(|e| e.root)
                .collect();
            for b in 1i64..12 {
                for a in -20i64..20 {
                    if !crate::coprime(i128::from(a), i128::from(b)) {
                        continue;
                    }
                    let value = homogeneous_value(setup.algebraic(), i128::from(a), i128::from(b));
                    let divides = value.rem_euclid(&BigUint::from_u64(prime)).is_zero();
                    let predicted = roots.iter().any(|&r| {
                        crate::gnfs::polynomial_pair::root_divides(
                            prime,
                            r,
                            i128::from(a),
                            i128::from(b),
                        )
                    });
                    assert_eq!(
                        divides, predicted,
                        "p = {prime}, (a, b) = ({a}, {b}): rule disagrees with the norm"
                    );
                }
            }
        }
        assert!(
            ramified_checked,
            "no ramified prime below 200; the case went untested"
        );
    }

    #[test]
    fn a_monic_polynomial_has_no_projective_roots() {
        // With f monic and gcd(a, b) = 1, a prime dividing b cannot divide
        // the norm, so the base carries no root at infinity.
        let setup = setup("49650422165633017980590555563");
        let bases = build(&setup, 100, 100, 0, crate::Parallelism::Available);
        assert!(bases
            .algebraic
            .iter()
            .all(|e| !polynomial_pair::is_projective(e.prime, e.root)));
        assert!(bases
            .rational
            .iter()
            .all(|e| !polynomial_pair::is_projective(e.prime, e.root)));
        for prime in [3u64, 5, 7, 11, 13] {
            let b = prime as i64;
            for a in 1i64..15 {
                if rump::number_theory::gcd_u64(a.unsigned_abs(), b.unsigned_abs()) != 1 {
                    continue;
                }
                let value = homogeneous_value(setup.algebraic(), i128::from(a), i128::from(b));
                assert!(
                    !value.rem_euclid(&BigUint::from_u64(prime)).is_zero(),
                    "p = {prime} divided the norm at ({a}, {b})"
                );
            }
        }
    }

    #[test]
    fn a_non_monic_pair_carries_its_projective_roots_on_both_sides() {
        // f = 6x³ + x + 1 has the root at infinity modulo 2 and 3; g = 7x + 5
        // has it modulo 7. Each is a base entry written `root = prime`, the
        // confirmation divisor built from it divides exactly the pairs with
        // p | b, and the divisibility rule holds over a grid on both sides.
        let f = PolyZ::from_i64_slice(&[1, 1, 0, 6]);
        let g = PolyZ::from_i64_slice(&[5, 7]);
        let (pair, _) = from_resultant(f, g);
        let bases = build(&pair, 50, 50, 0, crate::Parallelism::Available);
        let projective_algebraic: Vec<u64> = bases
            .algebraic
            .iter()
            .filter(|e| polynomial_pair::is_projective(e.prime, e.root))
            .map(|e| e.prime)
            .collect();
        assert_eq!(projective_algebraic, vec![2, 3]);
        let projective_rational: Vec<u64> = bases
            .rational
            .iter()
            .filter(|e| polynomial_pair::is_projective(e.prime, e.root))
            .map(|e| e.prime)
            .collect();
        assert_eq!(projective_rational, vec![7]);
        // One rational entry per prime, always: a linear g has exactly one
        // root in ℙ¹(𝔽_p).
        assert_eq!(
            bases.rational.len(),
            rump::number_theory::primes_below(50).len()
        );

        for (entry, divisor) in bases.algebraic.iter().zip(&bases.algebraic_confirmation) {
            for b in 1i64..30 {
                for a in -30i64..30 {
                    if !crate::coprime(i128::from(a), i128::from(b)) {
                        continue;
                    }
                    let rule = crate::gnfs::polynomial_pair::root_divides(
                        entry.prime,
                        entry.root,
                        i128::from(a),
                        i128::from(b),
                    );
                    assert_eq!(
                        divisor.divides(i128::from(a), i128::from(b)),
                        rule,
                        "divisor vs rule at ({a}, {b})"
                    );
                    if rule {
                        let value = pair.algebraic_norm(i128::from(a), i128::from(b));
                        assert!(
                            value.rem_euclid(&BigUint::from_u64(entry.prime)).is_zero(),
                            "({}, {}) claimed ({a}, {b}) and does not divide",
                            entry.prime,
                            entry.root
                        );
                    }
                }
            }
        }
        for (entry, divisor) in bases.rational.iter().zip(&bases.rational_confirmation) {
            for b in 1i64..30 {
                for a in -30i64..30 {
                    if !crate::coprime(i128::from(a), i128::from(b)) {
                        continue;
                    }
                    let value = pair.rational_norm(i128::from(a), i128::from(b));
                    let divides = value.rem_euclid(&BigUint::from_u64(entry.prime)).is_zero();
                    assert_eq!(
                        divisor.divides(i128::from(a), i128::from(b)),
                        divides,
                        "p = {} at ({a}, {b})",
                        entry.prime
                    );
                }
            }
        }
    }

    #[test]
    fn the_rational_divisibility_rule_holds() {
        let setup = setup("2653376516633118474876000170573281");
        let bases = build(&setup, 300, 300, 4, crate::Parallelism::Available);
        for element in bases.rational.iter().take(30) {
            let prime = element.prime;
            for b in 1i64..8 {
                for a in -15i64..15 {
                    let value = setup.rational_norm(i128::from(a), i128::from(b));
                    let divides = value.rem_euclid(&BigUint::from_u64(prime)).is_zero();
                    let predicted = a.rem_euclid(prime as i64)
                        == (element.root as i64 * b).rem_euclid(prime as i64);
                    assert_eq!(divides, predicted, "p = {prime} at ({a}, {b})");
                }
            }
        }
    }

    #[test]
    fn characters_are_simple_roots_beyond_the_base() {
        let setup = setup("7737210821380255499");
        let bound = 400;
        let bases = build(&setup, bound, bound, 12, crate::Parallelism::Available);
        assert_eq!(bases.characters.len(), 12);
        let derivative = setup.algebraic().derivative();
        for character in &bases.characters {
            assert!(character.prime > bound, "character inside the factor base");
            let modulus = BigUint::from_u64(character.prime);
            let point = BigInt::from_biguint(BigUint::from_u64(character.root));
            assert!(
                setup
                    .algebraic()
                    .evaluate(&point)
                    .rem_euclid(&modulus)
                    .is_zero(),
                "not a root"
            );
            assert!(
                !derivative.evaluate(&point).rem_euclid(&modulus).is_zero(),
                "not a simple root"
            );
        }
    }

    #[test]
    fn taking_more_windows_of_primes_does_not_repeat_a_character() {
        // More characters than the first chunk of primes supplies, so the
        // cursor goes on past it; no (prime, root) may appear twice.
        let setup = setup("7737210821380255499");
        let wanted = 400;
        let bases = build(&setup, 200, 200, wanted, crate::Parallelism::Available);
        assert_eq!(bases.characters.len(), wanted, "did not supply enough");

        let mut seen: Vec<(u64, u64)> =
            bases.characters.iter().map(|c| (c.prime, c.root)).collect();
        let before = seen.len();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(before, seen.len(), "duplicate (prime, root) characters");
    }

    #[test]
    fn the_residue_in_words_is_the_residue_in_u128() {
        let wide = |character: Character, a: i128, b: i128| -> u64 {
            let p = i128::from(character.prime);
            let product = (b.rem_euclid(p) as u128) * u128::from(character.root % character.prime)
                % u128::from(character.prime);
            ((a.rem_euclid(p) as u128 + u128::from(character.prime) - product)
                % u128::from(character.prime)) as u64
        };
        let extremes = [i128::from(i64::MIN), -1, 0, 1, i128::from(i64::MAX)];
        for prime in [3u64, 1_000_003, (1 << 32) - 5] {
            for root in [0, 1, prime / 2, prime - 1] {
                let character = Character { prime, root };
                for &a in &extremes {
                    for &b in &extremes {
                        assert_eq!(
                            character_residue(character, a, b),
                            wide(character, a, b),
                            "p {prime}, r {root}, a {a}, b {b}"
                        );
                    }
                }
                for k in 0..1_000i128 {
                    let (a, b) = (k * 7_919_000_003 - 3_000_000_000_000, k * 104_729 - 50);
                    assert_eq!(character_residue(character, a, b), wide(character, a, b));
                }
            }
        }
    }

    #[test]
    fn the_character_bit_tracks_the_legendre_symbol() {
        // Word arithmetic against a multiprecision Legendre oracle, over
        // both signs of `a` and the extremes where a widening multiply fails.
        let setup = setup("7737210821380255499");
        let bases = build(&setup, 200, 200, 6, crate::Parallelism::Available);
        for character in &bases.characters {
            for (a, b) in [
                (3i64, 1i64),
                (-5, 2),
                (17, 4),
                (-1, 1),
                (0, 3),
                (i64::MAX, 1),
                (i64::MIN, 1),
                (i64::MIN, i64::MAX),
                (-982_451_653, 852_654_291),
            ] {
                if !usable_for_characters(
                    std::slice::from_ref(character),
                    i128::from(a),
                    i128::from(b),
                ) {
                    continue;
                }
                let bit = character_bit(*character, i128::from(a), i128::from(b));
                let modulus = BigUint::from_u64(character.prime);
                let shifted = BigInt::from_i64(b).mul(&BigInt::from_i64(character.root as i64));
                let residue = BigInt::from_i64(a).sub(&shifted).rem_euclid(&modulus);
                let expected =
                    u8::from(rump::number_theory::legendre(&residue, &modulus) != Some(1));
                assert_eq!(bit, expected);
            }
        }
    }

    /// CADO-NFS's c105 polynomial of 2026-10-09, leading coefficient
    /// `−28 800 = −2⁷·3²·5²`. Reversed, `f*(2t) ≡ c₅ + 2t·c₄ + 4t²·c₃ + 8t³·c₂
    /// (mod 16)` with `2⁷ | c₅`, `2⁵ | c₄`, `2 ∥ c₃`, `c₂` odd: zero for
    /// every `t` modulo 4, 8 and 16, so every even residue is a lift there
    /// and every even `b` gives the norm four factors of two at least;
    /// each lift is an entry, and each is a root of the reversed polynomial
    /// modulo its power. Seven does not divide the leading coefficient.
    #[test]
    fn reversed_powers_lift_the_projective_root_to_every_branch() {
        let f = PolyZ::new(
            [
                "31615188688898713242462",
                "-17464802688077440841",
                "-1537548257592603",
                "2671314018374",
                "251526240",
                "-28800",
            ]
            .map(|c| c.parse::<BigInt>().expect("decimal"))
            .to_vec(),
        );
        let twos = reversed_powers(&f, 2, 1_400_000);
        for modulus in [4u64, 8, 16] {
            let lifts: Vec<u64> = twos
                .iter()
                .filter(|w| w.modulus == modulus)
                .map(|w| w.root)
                .collect();
            assert_eq!(
                lifts.len() as u64,
                modulus / 2,
                "every even residue modulo {modulus}"
            );
            assert!(lifts.iter().all(|&y| y % 2 == 0));
        }
        let reversed = PolyZ::new(f.coefficients().iter().rev().cloned().collect());
        for w in &twos {
            assert!(w.reversed);
            let value = reversed.evaluate(&BigInt::from_biguint(BigUint::from_u64(w.root)));
            assert_eq!(
                value.magnitude().rem_u64(w.modulus),
                0,
                "{} is a root modulo {}",
                w.root,
                w.modulus
            );
        }
        assert!(!reversed_powers(&f, 3, 1_400_000).is_empty());
        assert!(reversed_powers(&f, 7, 1_400_000).is_empty());
        assert!(prime_powers(&f, 1_400_000).iter().any(|w| w.reversed));
    }

    #[test]
    fn every_prime_whose_square_is_within_the_bound_has_its_powers() {
        // The squares to the bound, each against brute force: the roots of
        // the polynomial modulo `p`, and of their `p` lifts those that are
        // roots modulo `p²`. The primes run to 1 181, the last whose square
        // is within 1 400 000.
        let coefficients = [1i128, 1, 0, 6];
        let f = PolyZ::from_i64_slice(&[1, 1, 0, 6]);
        let bound = 1_400_000u64;
        let at = |x: u64, modulus: u64| {
            let m = i128::from(modulus);
            coefficients
                .iter()
                .rev()
                .fold(0i128, |value, c| (value * i128::from(x) + c).rem_euclid(m))
        };
        let powers = prime_powers(&f, bound);
        let mut last = 0;
        for prime in rump::number_theory::primes_below(bound.isqrt() + 1) {
            if prime == 2 || prime == 3 {
                continue; // they divide the leading coefficient
            }
            let square = prime * prime;
            let mut expected: Vec<u64> = (0..prime)
                .filter(|&r| at(r, prime) == 0)
                .flat_map(|r| (0..prime).map(move |t| r + t * prime))
                .filter(|&lift| at(lift, square) == 0)
                .collect();
            expected.sort_unstable();
            let mut found: Vec<u64> = powers
                .iter()
                .filter(|w| w.modulus == square && !w.reversed)
                .map(|w| w.root)
                .collect();
            found.sort_unstable();
            assert_eq!(found, expected, "the roots modulo {prime}²");
            if !expected.is_empty() {
                last = prime;
            }
        }
        assert!(
            last > 1_000,
            "a prime past a thousand has its square: {last}"
        );
        assert!(powers.iter().all(|w| w.modulus <= bound));
    }

    #[test]
    fn prime_powers_carry_roots_of_their_side_modulo_the_power() {
        // Both sides of a non-monic pair: every entry is a root modulo p^e
        // within the bound, and brute force finds no affine root missing.
        let f = PolyZ::from_i64_slice(&[1, 1, 0, 6]);
        let g = PolyZ::from_i64_slice(&[5, 7]);
        let (pair, _) = from_resultant(f, g);
        let bases = build(&pair, 400, 400, 0, crate::Parallelism::Available);
        assert!(!bases.rational_powers.is_empty() && !bases.algebraic_powers.is_empty());
        for (powers, polynomial) in [
            (&bases.rational_powers, pair.rational()),
            (&bases.algebraic_powers, pair.algebraic()),
        ] {
            let reversed = PolyZ::new(polynomial.coefficients().iter().rev().cloned().collect());
            for entry in powers {
                assert!(entry.modulus <= 400 && entry.modulus > entry.prime);
                assert!(entry.modulus.is_multiple_of(entry.prime));
                let modulus = BigUint::from_u64(entry.modulus);
                // A reversed entry is a lift of the projective root: a root
                // of the reversed polynomial, divisible by the prime.
                let side = if entry.reversed {
                    &reversed
                } else {
                    polynomial
                };
                assert!(!entry.reversed || entry.root % entry.prime == 0);
                let value = side
                    .evaluate(&BigInt::from_biguint(BigUint::from_u64(entry.root)))
                    .rem_euclid(&modulus);
                assert!(
                    value.is_zero(),
                    "{} is not a root mod {}{}",
                    entry.root,
                    entry.modulus,
                    if entry.reversed {
                        " of the reversed polynomial"
                    } else {
                        ""
                    }
                );
            }
            // Brute force at 4, 8, 9, 25, 27, 49: every affine root present.
            for modulus in [4u64, 8, 9, 25, 27, 49] {
                let big = BigUint::from_u64(modulus);
                let leading_divisible = polynomial
                    .leading_coefficient()
                    .rem_euclid(&BigUint::from_u64(smallest_prime_factor(modulus)))
                    .is_zero();
                if leading_divisible {
                    continue; // this brute force is of affine roots alone
                }
                let expected: Vec<u64> = (0..modulus)
                    .filter(|&r| {
                        polynomial
                            .evaluate(&BigInt::from_biguint(BigUint::from_u64(r)))
                            .rem_euclid(&big)
                            .is_zero()
                    })
                    .collect();
                let mut found: Vec<u64> = powers
                    .iter()
                    .filter(|e| e.modulus == modulus)
                    .map(|e| e.root)
                    .collect();
                found.sort_unstable();
                assert_eq!(found, expected, "roots modulo {modulus}");
            }
        }
    }

    fn smallest_prime_factor(n: u64) -> u64 {
        (2..=n).find(|p| n.is_multiple_of(*p)).expect("n ≥ 2")
    }

    #[test]
    fn asking_for_no_characters_returns_immediately() {
        let setup = setup("7737210821380255499");
        let bases = build(&setup, 200, 200, 0, crate::Parallelism::Available);
        assert!(bases.characters.is_empty());
    }
}
