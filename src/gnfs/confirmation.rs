//! Exact confirmation: the division that decides a candidate pair.
//!
//! A candidate `(a, b)` arrives from a sweep that could not rule it out.
//! Exact division on both sides turns it into a
//! [`super::relation::Relation`] or refuses it. Confirmation never invents a
//! smooth value: every prime and ideal recorded divides with its true
//! exponent, and a special `q` that fails to divide refuses the pair.

use rump::{BigInt, BigUint};

use super::factor_bases::{self, AlgebraicPrime, Bases, ConfirmationDivisor};
use super::polynomial_pair::PolynomialPair;
use super::relation::{Relation, SpecialQ};

/// How large a leftover each side may keep after its base has divided out.
///
/// The lower limit is implicit: a leftover must exceed the largest prime in
/// the base, since every prime below the bound with a root in `ℙ¹(𝔽_p)` is
/// in the base and divided out completely. A cap of zero admits nothing.
///
/// A leftover's primality is tested, not inferred: under a cap above the
/// base bound squared, a composite of two primes above the base would
/// otherwise be recorded as one prime.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Leftovers {
    /// Cap on a leftover rational prime.
    pub rational: u64,
    /// Cap on a leftover algebraic prime.
    pub algebraic: u64,
    /// The largest product of *two* algebraic leftovers kept: a composite
    /// cofactor up to it is split into a pair of primes each within the cap
    /// (Lenstra and Manasse, *Factoring with two large primes*, Math. Comp.
    /// 63 (1994)). Two primes above the base multiply past the base bound
    /// squared, so a bound under that admits no pair.
    pub algebraic_product: u128,
    /// The same for the rational side.
    pub rational_product: u128,
}

/// Confirms a candidate by division on both sides.
///
/// Returns `None` when a character is undefined at `(a, b)`, when either
/// side leaves a cofactor the `leftovers` policy refuses, or when the
/// special `q` does not divide the norm. `hints`, when given, name the base
/// entries the sieve saw divide, so the whole base is not scanned.
///
/// One function for both sieves, so the leftover policy is stated once.
///
/// Assumes `gcd(a, b) = 1`: with a common factor every divisor's congruence
/// holds, and the first root in base order would take the whole valuation.
///
/// With `special = None` no special `q` is divided out first, and the
/// leftovers the policy admits stand as with one. With `Some((q, r))` the
/// norm is divided by `q` first, because `q` lies above the algebraic base;
/// that `q` is prime, that `r` is a root of `f` below it and that `(a, b)`
/// lies in its ideal are the sieve's, which chose the lattice, and are
/// taken on trust here. The hints, where given, are the sieve's too: each
/// an index into the side's base, ascending, and one past the base is a
/// defect of the producer, refused in every build.
pub(super) fn examine(
    pair: &PolynomialPair,
    bases: &Bases,
    a: i128,
    b: i128,
    special: Option<AlgebraicPrime>,
    leftovers: Leftovers,
    hints: Option<Hints<'_>>,
) -> Option<Relation> {
    // The cheap stages of both sides before a cofactor is split on either:
    // the norm, the division by the base, and the leftover's bounds. A
    // split costs microseconds and most fail at the caps, so none is paid
    // for a candidate the other side refuses for free.
    let rational_value = pair.rational_norm(a, b);
    let rational_negative = rational_value.sign() == rump::Sign::Negative;
    let (rational, residue) = match &hints {
        Some(hints) => factor_by_hints(
            rational_value.magnitude().clone(),
            &bases.rational_confirmation,
            hints.rational,
            hints.floor,
            a,
            b,
        )?,
        None => factor_leaving(
            rational_value.magnitude().clone(),
            &bases.rational_confirmation,
            a,
            b,
        )?,
    };
    let rational_ceiling = bases.rational.last().map_or(0, |entry| entry.prime);
    let rational_leftover = Leftover::of(
        &residue,
        rational_ceiling,
        leftovers.rational,
        leftovers.rational_product,
    )?;

    let norm_value = pair.algebraic_norm(a, b);
    let norm_negative = norm_value.sign() == rump::Sign::Negative;
    let mut magnitude = norm_value.magnitude().clone();
    if magnitude.is_zero() {
        return None;
    }

    let special_q = match special {
        None => None,
        Some(q) => {
            // Strip q, recording its exponent: a dependency must cancel it
            // modulo two like any other column.
            let exponent = crate::divide_out(&mut magnitude, q.prime);
            // A zero exponent means the lattice was not built for this `q`;
            // a relation naming an ideal that does not divide is false.
            if exponent == 0 {
                return None;
            }
            Some(SpecialQ {
                prime: q.prime,
                root: q.root,
                exponent,
            })
        }
    };

    let (algebraic, residue) = match &hints {
        Some(hints) => factor_by_hints(
            magnitude,
            &bases.algebraic_confirmation,
            hints.algebraic,
            hints.floor,
            a,
            b,
        )?,
        None => factor_leaving(magnitude, &bases.algebraic_confirmation, a, b)?,
    };
    let algebraic_ceiling = bases.algebraic.last().map_or(0, |entry| entry.prime);
    let algebraic_leftover = Leftover::of(
        &residue,
        algebraic_ceiling,
        leftovers.algebraic,
        leftovers.algebraic_product,
    )?;

    // Both sides screened before either is split; then the splits, the
    // larger cofactor first, since a split that fails refuses before the
    // other is paid for.
    let rational_leftover = rational_leftover.ready()?;
    let algebraic_leftover = algebraic_leftover.ready()?;
    let (large_rationals, large_algebraics) =
        if rational_leftover.cofactor() >= algebraic_leftover.cofactor() {
            let rationals = rational_leftover.primes(rational_ceiling, leftovers.rational)?;
            let algebraics = algebraic_leftover.primes(algebraic_ceiling, leftovers.algebraic)?;
            (rationals, algebraics)
        } else {
            let algebraics = algebraic_leftover.primes(algebraic_ceiling, leftovers.algebraic)?;
            let rationals = rational_leftover.primes(rational_ceiling, leftovers.rational)?;
            (rationals, algebraics)
        };
    let large_algebraics = large_algebraics
        .into_iter()
        .map(|prime| named_ideal(pair, prime, a, b))
        .collect::<Option<Vec<AlgebraicPrime>>>()?;

    // Characters must all be defined, or the relation cannot carry a column.
    // Last, since it is a two-word remainder a character, and the stages
    // above refuse all but one candidate in seventy for less.
    if !factor_bases::usable_for_characters(&bases.characters, a, b) {
        return None;
    }

    Some(Relation {
        a,
        b,
        rational_negative,
        norm_negative,
        rational,
        algebraic,
        large_rationals,
        large_algebraics,
        special_q,
    })
}

/// What a side leaves after its base has divided out, within the policy.
enum Leftover {
    /// Nothing: the value was smooth.
    Smooth,
    /// One prime above the base and within the cap, tested.
    Prime(u64),
    /// A composite past the base bound squared and within the product
    /// bound, still to be split.
    Composite(u128),
}

/// A side ready to split: its leftover with a composite screened.
enum Ready {
    Smooth,
    Prime(u64),
    Composite(crate::cofactor::Screened),
}

impl Leftover {
    /// The leftover `residue` makes under the policy, or `None` where the
    /// policy refuses it: a value past two words, a prime past the cap, a
    /// composite past the product bound, or one at or under the base bound
    /// squared, which two primes above the base cannot make. The primality
    /// is tested, not inferred: `121 = 11²` is not a prime under a cap of
    /// 121 over a base ending at 7.
    fn of(residue: &BigUint, ceiling: u64, cap: u64, product: u128) -> Option<Self> {
        let cofactor = (residue.bits() <= 128).then(|| residue.low_u128())?;
        match cofactor {
            1 => Some(Self::Smooth),
            prime
                if prime > u128::from(ceiling)
                    && prime <= u128::from(cap)
                    && rump::number_theory::is_prime_u64(prime as u64) =>
            {
                Some(Self::Prime(prime as u64))
            }
            composite
                if composite > u128::from(ceiling) * u128::from(ceiling)
                    && composite <= product =>
            {
                Some(Self::Composite(composite))
            }
            _ => None,
        }
    }

    /// The side made ready to split: a composite screened (odd, not a
    /// probable prime), `None` where the screen refuses it. Both sides are
    /// made ready before either is split, so a side's refusal by the
    /// screen costs no split of the other.
    fn ready(self) -> Option<Ready> {
        match self {
            Self::Smooth => Some(Ready::Smooth),
            Self::Prime(prime) => Some(Ready::Prime(prime)),
            Self::Composite(composite) => crate::cofactor::screen(composite).map(Ready::Composite),
        }
    }
}

impl Ready {
    /// The cofactor, for ordering the splits.
    fn cofactor(&self) -> u128 {
        match self {
            Self::Smooth => 1,
            Self::Prime(prime) => u128::from(*prime),
            Self::Composite(composite) => composite.value(),
        }
    }

    /// The primes, a composite split into its two (Lenstra and Manasse,
    /// *Factoring with two large primes*, Math. Comp. 63 (1994), 785–798):
    /// `None` where the split refuses it, a prime or three primes, or a
    /// part lies at or under the base bound or past the cap.
    fn primes(self, ceiling: u64, cap: u64) -> Option<Vec<u64>> {
        match self {
            Self::Smooth => Some(Vec::new()),
            Self::Prime(prime) => Some(vec![prime]),
            Self::Composite(composite) => {
                let (small, large) = crate::cofactor::split_screened(composite)?;
                if small <= ceiling || large > cap {
                    return None;
                }
                Some(vec![small, large])
            }
        }
    }
}

/// The named ideal for one leftover prime, or `None` when the pair does
/// not identify a single degree-one ideal.
fn named_ideal(pair: &PolynomialPair, prime: u64, a: i128, b: i128) -> Option<AlgebraicPrime> {
    let root = ideal_root(pair, prime, a, b)?;
    names_a_degree_one_ideal(pair, prime, root).then_some(AlgebraicPrime { prime, root })
}

/// Whether `(prime, root)` really is the name of one degree-one prime ideal.
///
/// A leftover column claims that this pair identifies a single ideal, so
/// that two relations naming the same pair cancel the same thing. The claim
/// fails in two ways:
///
/// - **The leftover is composite.** A composite recorded as the ideal
///   `(600009, r)` would share factors with other leftovers while posing as
///   independent of them, and the matrix parity would be no ideal's parity.
/// - **`f` has a repeated root at `root` modulo `prime`.** Then the pair
///   `(p, r)` does not by itself name one prime ideal of the maximal order
///   with `e = f = 1`: the primes above `p` through that residue class may
///   be one that ramifies, as `(2, √2)` for `x² − 2`, where `0` is a double
///   root and `(2, √2) = (√2)` is prime; or several, as for Dedekind's
///   `x³ − x² − 2x − 8`, where `f ≡ x²(x + 1) (mod 2)` while `2` splits into
///   three degree-one primes; and the exponent the norm shows need not be
///   one ideal's valuation. The test does not tell these apart, and refuses
///   the pair in every case: a refusal of some good pairs, never an
///   acceptance of a bad one. (Cohen, *A Course in Computational Algebraic
///   Number Theory*, GTM 138, 1993, Theorem 6.1.4 and §6.1.)
///
/// The test is a sufficient condition for one ideal, not a necessary one.
/// `f(r) ≡ 0` with `f'(r) ≢ 0 (mod p)` makes `(x − r)` a simple factor, so
/// Hensel's lemma (Hensel, *Neue Grundlagen der Arithmetik*, J. reine angew.
/// Math. 127 (1904), 51–84) splits `f` over `ℤ_p` into coprime pieces, and
/// that component of `O_K ⊗ ℤ_p` is `ℤ_p` itself, so `(p, α − r)` is prime
/// with `e = f = 1` whether or not `p` divides the index `[O_K : ℤ[α]]`.
/// Pairs rejected that a full Dedekind criterion would accept cost yield,
/// never correctness.
///
/// A projective root is the root at zero of the reversed polynomial
/// `x^d f(1/x)`; it requires `p | f_d`, is simple exactly when
/// `p ∤ f_{d−1}`, and the same Hensel argument applies.
///
/// Primality is rump's `is_prime_u64`, deterministic on a word.
fn names_a_degree_one_ideal(pair: &PolynomialPair, prime: u64, root: u64) -> bool {
    if !rump::number_theory::is_prime_u64(prime) {
        return false;
    }
    let modulus = BigUint::from_u64(prime);
    let f = pair.algebraic();
    if super::polynomial_pair::is_projective(prime, root) {
        let degree = pair.degree();
        let coefficients = f.coefficients();
        return coefficients[degree].rem_euclid(&modulus).is_zero()
            && !coefficients[degree - 1].rem_euclid(&modulus).is_zero();
    }
    // The same simplicity test the character base applies to its own `(p, r)`,
    // for the same reason: a repeated root names no single ideal.
    !f.derivative()
        .evaluate(&BigInt::from_biguint(BigUint::from_u64(root)))
        .rem_euclid(&modulus)
        .is_zero()
}

/// The root naming the ideal above `prime` that divides `a − bα`.
///
/// `r = a·b⁻¹ (mod p)` when `p ∤ b`. When `p | b` the pair is coprime so
/// `p ∤ a`, and `p | F(a, b)` forces `p | f_d·a^d` and so `p | f_d`: the
/// ideal is the projective one, named `prime`.
fn ideal_root(pair: &PolynomialPair, prime: u64, a: i128, b: i128) -> Option<u64> {
    let modulus = i128::from(prime);
    let residue = b.rem_euclid(modulus);
    let Some(inverse) = rump::modular::mod_inverse_u64(residue as u64, modulus as u64) else {
        let divides_leading = pair
            .leading_coefficient()
            .rem_euclid(&BigUint::from_u64(prime))
            .is_zero();
        return divides_leading.then_some(prime);
    };
    let a_residue = a.rem_euclid(modulus) as u128;
    let root = a_residue * u128::from(inverse) % u128::from(prime);
    u64::try_from(root).ok()
}

/// What the sieve knows about a candidate: the base entries whose strides
/// hit its position, per side, and the floor below which primes were not
/// swept and must still be tried.
#[derive(Clone, Copy, Debug)]
pub(super) struct Hints<'a> {
    /// Rational base entries that divide the rational value.
    pub rational: &'a [u32],
    /// Algebraic base entries that divide the norm.
    pub algebraic: &'a [u32],
    /// Primes below this were not sieved.
    pub floor: u64,
}

/// [`factor_leaving`] with the divisors named in advance: entries below the
/// sieve's floor are tried by congruence, the hinted entries are divided out
/// to their full exponent, and nothing else is touched. A stride hits a
/// position exactly when its prime divides there, so the hints are the
/// divisors and the base is not scanned per candidate.
fn factor_by_hints(
    mut value: BigUint,
    divisors: &[ConfirmationDivisor],
    hints: &[u32],
    floor: u64,
    a: i128,
    b: i128,
) -> Option<(Vec<(u32, u32)>, BigUint)> {
    if value.is_zero() {
        return None;
    }
    let mut factors = Vec::with_capacity(hints.len());
    if value.is_one() {
        return Some((factors, value));
    }
    let divide = |index: usize, value: &mut BigUint, factors: &mut Vec<(u32, u32)>| {
        let exponent = divisors[index].divide_out(value);
        if exponent > 0 {
            factors.push((index as u32, exponent));
        }
    };
    // The unswept small primes first, in base order; then the hints, which
    // are ascending entries and so keep the factor list ordered.
    for (index, divisor) in divisors.iter().enumerate() {
        if divisor.prime() >= floor {
            break;
        }
        if divisor.divides(a, b) {
            divide(index, &mut value, &mut factors);
        }
    }
    for &index in hints {
        assert!(
            (index as usize) < divisors.len(),
            "hint {index} names no base entry"
        );
        if divisors[index as usize].prime() >= floor {
            divide(index as usize, &mut value, &mut factors);
        }
    }
    factors.sort_unstable();
    Some((factors, value))
}

/// Divides `value` by every base entry whose ideal contains `(a, b)`, to its
/// full exponent, returning the `(index, exponent)` list and what is left.
///
/// `None` only for a zero input; a leftover of one is the smooth case and
/// anything else is the caller's to judge.
fn factor_leaving(
    mut value: BigUint,
    divisors: &[ConfirmationDivisor],
    a: i128,
    b: i128,
) -> Option<(Vec<(u32, u32)>, BigUint)> {
    if value.is_zero() {
        return None;
    }
    let mut factors = Vec::new();
    if value.is_one() {
        return Some((factors, value));
    }
    for (index, &divisor) in divisors.iter().enumerate() {
        if !divisor.divides(a, b) {
            continue;
        }
        let exponent = divisor.divide_out(&mut value);
        if exponent > 0 {
            factors.push((index as u32, exponent));
            // Only a division changes `value`, so test for one only here.
            if value.is_one() {
                break;
            }
        }
    }
    Some((factors, value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gnfs::lattice_sieve::sample_relations;
    use crate::gnfs::polynomial_selection::selected_pair as setup;

    #[test]
    fn fixed_divisor_linear_form_matches_the_wide_definition() {
        let values = [i64::MIN, -9_876_543_210, -1, 0, 1, 9_876_543_210, i64::MAX];
        for modulus in [2u64, 3, 65_537, 4_294_967_291, u64::MAX - 58] {
            for root in [0, 1, modulus / 2, modulus - 1] {
                let divisor = ConfirmationDivisor::new(modulus, root);
                for a in values {
                    for b in values {
                        let wide_modulus = i128::from(modulus);
                        let expected = i128::from(a).rem_euclid(wide_modulus)
                            == (i128::from(root) * i128::from(b)).rem_euclid(wide_modulus);
                        assert_eq!(
                            divisor.divides(i128::from(a), i128::from(b)),
                            expected,
                            "a={a}, b={b}, root={root}, modulus={modulus}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn factor_leaving_reaches_one_with_prepared_divisors() {
        // root = 0 and (a, b) = (0, 1) make every congruence true.
        let divisors: Vec<_> = [2u64, 3, 5, 7, 11]
            .into_iter()
            .map(|prime| ConfirmationDivisor::new(prime, 0))
            .collect();
        let (factors, residue) =
            factor_leaving(BigUint::from_u64(3 * 5 * 5), &divisors, 0, 1).expect("non-zero input");
        assert_eq!(factors, vec![(1, 1), (2, 2)]);
        assert_eq!(residue, BigUint::one());
    }

    /// The product of the factor-base primes at `factors`' indices, to the
    /// recorded exponents.
    fn product(base_primes: &[u64], factors: &[(u32, u32)]) -> BigUint {
        let mut value = BigUint::one();
        for &(index, exponent) in factors {
            let prime = BigUint::from_u64(base_primes[index as usize]);
            for _ in 0..exponent {
                value = value.mul(&prime);
            }
        }
        value
    }

    /// Over `f = x² + 1`, `g = x − 8`, `n = 65`, the point `(129, 1)` leaves
    /// `G = 121 = 11²` after a base ending at 7; under a cap of 121 it must
    /// not be recorded as one leftover prime.
    #[test]
    fn a_composite_leftover_is_never_recorded_as_a_prime() {
        let pair = PolynomialPair::base_m(
            rump::polynomial::PolyZ::from_i64_slice(&[1, 0, 1]),
            &BigUint::from_u64(8),
            &BigUint::from_u64(65),
        )
        .expect("x² + 1 and x − 8 share a root modulo 65");
        let one = std::num::NonZeroUsize::new(1).expect("one is non-zero");
        let bases = factor_bases::build(&pair, 10, 200, 0, crate::Parallelism::Fixed(one));
        assert_eq!(pair.rational_norm(129, 1), BigInt::from_i64(121));
        let single = Leftovers {
            rational: 121,
            ..Leftovers::default()
        };
        assert!(
            examine(&pair, &bases, 129, 1, None, single, None).is_none(),
            "121 is not a leftover prime"
        );
        let paired = Leftovers {
            rational_product: 121 * 121,
            ..single
        };
        let relation = examine(&pair, &bases, 129, 1, None, paired, None)
            .expect("with a pair allowed, 121 splits into two leftovers");
        assert_eq!(relation.large_rationals, vec![11, 11]);
    }

    #[test]
    fn a_leftover_ideal_is_rejected_unless_it_names_one_prime() {
        let setup = setup("2653376516633118474876000170573281");
        let pair = &setup;
        let f = setup.algebraic();

        // 600009 = 3 · 200003, the composite the doc names.
        assert!(
            !names_a_degree_one_ideal(pair, 600_009, 1),
            "a composite leftover was accepted as a prime ideal"
        );
        for composite in [
            4u64,
            9,
            15,
            3 * 1_000_003,
            65_537 * 3,
            1_000_003 * 1_000_033,
        ] {
            for root in [0u64, 1, 2] {
                assert!(
                    !names_a_degree_one_ideal(pair, composite, root % composite),
                    "{composite} is composite but was accepted"
                );
            }
        }

        // A repeated root: f'(r) ≡ 0, so (p, α − r) names no single ideal.
        // Searched for, since which primes do this depends on the selected
        // polynomial.
        let derivative = f.derivative();
        let mut repeated = 0;
        let mut simple = 0;
        for prime in rump::number_theory::primes_below(3_000) {
            let modulus = BigUint::from_u64(prime);
            for root in 0..prime.min(200) {
                let big_root = BigInt::from_biguint(BigUint::from_u64(root));
                if !f.evaluate(&big_root).rem_euclid(&modulus).is_zero() {
                    continue; // not a root of f at all
                }
                let flat = derivative
                    .evaluate(&big_root)
                    .rem_euclid(&modulus)
                    .is_zero();
                assert_eq!(
                    names_a_degree_one_ideal(pair, prime, root),
                    !flat,
                    "prime {prime}, root {root}: f'(root) = 0 is {flat}"
                );
                if flat {
                    repeated += 1;
                } else {
                    simple += 1;
                }
            }
        }
        assert!(
            simple > 20,
            "only {simple} simple roots — too few to mean much"
        );
        assert!(
            repeated > 0,
            "no repeated root turned up, so the rejection it exists for is \
             still unobserved"
        );
    }

    #[test]
    fn every_relation_factors_exactly_on_both_sides() {
        // Both exponent vectors multiply back to the values they factor, and
        // both sign flags match.
        let setup = setup("7737210821380255499");
        let bases = factor_bases::build(&setup, 2_000, 2_000, 16, crate::Parallelism::Available);
        let relations = sample_relations(&setup, &bases, 30);
        assert!(!relations.is_empty(), "the sieve found nothing");

        let rational_primes: Vec<u64> = bases.rational.iter().map(|e| e.prime).collect();
        let algebraic_primes: Vec<u64> = bases.algebraic.iter().map(|e| e.prime).collect();

        for relation in &relations {
            let rational_value = setup.rational_norm(relation.a, relation.b);
            let norm_value = setup.algebraic_norm(relation.a, relation.b);
            assert_eq!(
                product(&rational_primes, &relation.rational),
                rational_value.magnitude().clone(),
                "rational side of ({}, {})",
                relation.a,
                relation.b
            );
            assert_eq!(
                product(&algebraic_primes, &relation.algebraic),
                norm_value.magnitude().clone(),
                "algebraic side of ({}, {})",
                relation.a,
                relation.b
            );
            assert_eq!(
                relation.rational_negative,
                rational_value.sign() == rump::Sign::Negative
            );
            assert_eq!(
                relation.norm_negative,
                norm_value.sign() == rump::Sign::Negative
            );
            assert!(crate::coprime(relation.a, relation.b), "not coprime");
            assert!(relation.b > 0, "b must be positive");
        }
    }
}
