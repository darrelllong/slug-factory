//! The polynomial pair a number field sieve run is built on.
//!
//! Two polynomials `f` (the algebraic side, degree `d ≥ 2`) and `g` (the
//! rational side, linear) with a common root `m` modulo `n`:
//! `f(m) ≡ g(m) ≡ 0 (mod n)`. Neither needs to be monic. A relation is a
//! coprime pair `(a, b)` for which both homogeneous values
//!
//! ```text
//! F(a, b) = Σ fᵢ aⁱ b^{d−i}      G(a, b) = g₁·a + g₀·b
//! ```
//!
//! are smooth over their sides' bases.
//!
//! # Why non-monic
//!
//! The monic base-`m` construction — `f(x) = x^d + …` from writing `n` in
//! base `m = ⌊n^{1/d}⌋`, `g = x − m` — has coefficients of size `n^{1/d}` on
//! both sides: `2⁷⁷` at seventy digits with `d = 3`. A quartic with a small
//! leading coefficient has `n^{1/4} ≈ 2⁵⁸`, and a non-monic linear side
//! brings the ideal down to `n^{1/(d+1)}` (Kleinjung, *On polynomial
//! selection for the general number field sieve*, Math. Comp. 75 (2006),
//! 2037–2047). Twenty bits off every norm the sieve tests is the difference
//! between finding relations and not.
//!
//! # What non-monic costs
//!
//! - **Projective roots.** When `p | f_d` the form `F` vanishes on pairs
//!   with `p | b`, which no affine root `a ≡ r·b` describes. The factor
//!   bases carry a root at infinity for those primes
//!   ([`super::factor_bases`]), written as `root = prime` so that
//!   `(prime, root)` stays a pair of machine words. The same holds on the
//!   rational side when `p | g₁`.
//! - **The ring.** `α`, a root of a non-monic `f`, is not an algebraic
//!   integer. The square root works in `ℤ[f_d·α]`, whose minimal polynomial
//!   is [`PolynomialPair::monic_algebraic`]
//!   ([`rump::polynomial::PolyZ::monic_scaling`]), and every `a − bα`
//!   becomes `f_d·a − b·(f_d α)`. See [`super::algebraic_square_root`].
//! - **The parity of a dependency.** `f_d^{|S|}` and `g₁^{|S|}` enter the
//!   congruence, so a dependency must use an even number of relations. A
//!   count column, set on every row, ensures that
//!   ([`super::factor_bases::PREFIX_COLUMNS`]).
//!
//! Reference for all three: Buhler, Lenstra & Pomerance, *Factoring integers
//! with the number field sieve*, in A. K. Lenstra & H. W. Lenstra Jr. (eds.),
//! *The development of the number field sieve*, LNM 1554, Springer, 1993,
//! 50–94.
//!
//! # Sources
//!
//! Whether built by [`super::polynomial_selection`], by `kleinjung`, or read
//! from a CADO-NFS polynomial file ([`PolynomialPair::parse_cado`]), every
//! pair goes through [`PolynomialPair::new`], which checks everything the
//! sieve relies on.

use super::config::CONFIG;
use rump::modular::mod_inverse;
use rump::number_theory::gcd;
use rump::polynomial::PolyZ;
use rump::{BigInt, BigUint};

/// A polynomial pair with a common root modulo `n`.
#[derive(Clone, Debug, PartialEq)]
pub struct PolynomialPair {
    /// `f`: primitive, irreducible (certified), degree at least two.
    algebraic: PolyZ,
    /// `g = g₁x + g₀`: primitive, `g₁ ≠ 0`.
    rational: PolyZ,
    /// `f_d^{d−1}·f(x/f_d)`, monic, the minimal polynomial of `f_d·α`.
    monic_algebraic: PolyZ,
    /// `m ≡ −g₀·g₁⁻¹ (mod n)`, the common root.
    root: BigUint,
    /// The `n` the root is modulo: a pair holds for one number.
    modulus: BigUint,
    /// The `|a| : |b|` ratio the sieve region should have.
    skew: f64,
}

/// Why a pair was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PairError {
    /// `f` has degree below two, or `g` is not linear.
    WrongDegree,
    /// `f` could not be certified irreducible. Not a verdict of
    /// reducibility — see [`rump::polynomial::PolyZ::certified_irreducible_below`].
    NotCertifiedIrreducible,
    /// A coefficient gcd shares a factor with `n`; the factor is carried,
    /// because a factor is an answer and not an obstacle.
    SharedFactor(BigUint),
    /// `f(m) ≢ 0 (mod n)` for `m = −g₀/g₁`: the two do not share a root.
    NoCommonRoot,
    /// The modulus is below two.
    TrivialModulus,
    /// A CADO polynomial file could not be read; the payload says why.
    Format(String),
    /// No skew was given and the roots of `f`, from which it is computed,
    /// could not be found.
    NoSkew,
}

impl core::fmt::Display for PairError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::WrongDegree => f.write_str("f needs degree at least two and g must be linear"),
            Self::NotCertifiedIrreducible => f.write_str("f could not be certified irreducible"),
            Self::SharedFactor(factor) => {
                write!(f, "a coefficient gcd shares the factor {factor} with n")
            }
            Self::NoCommonRoot => f.write_str("f and g have no common root modulo n"),
            Self::TrivialModulus => f.write_str("the modulus is below two"),
            Self::Format(why) => write!(f, "polynomial file: {why}"),
            Self::NoSkew => f.write_str("no skew given, and the roots of f could not be found"),
        }
    }
}

impl std::error::Error for PairError {}

impl PolynomialPair {
    /// Builds and checks a pair for `n`.
    ///
    /// Contents are divided out of both polynomials, since a common factor
    /// of the coefficients says nothing about the field, unless the content
    /// shares a factor with `n`. The skew is the caller's if the sieve's
    /// exact skew can hold it, which takes a finite value of at least 2⁻²⁰,
    /// and otherwise `lattice_geometry::skew_for` of `f`; a pair with
    /// neither is refused.
    ///
    /// # Errors
    ///
    /// A [`PairError`] naming the first check that fails.
    pub fn new(
        algebraic: PolyZ,
        rational: PolyZ,
        n: &BigUint,
        skew: Option<f64>,
    ) -> Result<Self, PairError> {
        if *n < BigUint::from_u64(2) {
            return Err(PairError::TrivialModulus);
        }
        let degree = algebraic.degree().ok_or(PairError::WrongDegree)?;
        if degree < 2 || rational.degree() != Some(1) {
            return Err(PairError::WrongDegree);
        }
        let algebraic = primitive_or_factor(&algebraic, n)?;
        let rational = primitive_or_factor(&rational, n)?;
        if !algebraic.certified_irreducible_below(CONFIG.pair.irreducibility_prime_bound) {
            return Err(PairError::NotCertifiedIrreducible);
        }

        // m = −g₀ · g₁⁻¹ (mod n). A non-invertible g₁ shares a factor with n.
        let g1 = rational.leading_coefficient().rem_euclid(n);
        let g0 = rational.coefficients()[0].rem_euclid(n);
        let Some(inverse) = mod_inverse(&g1, n) else {
            let shared = gcd(&g1, n);
            return Err(if shared > BigUint::one() && shared < *n {
                PairError::SharedFactor(shared)
            } else {
                PairError::NoCommonRoot
            });
        };
        let root = BigUint::mod_mul(&n.sub(&g0).rem(n), &inverse, n);
        let at_root = algebraic
            .evaluate(&BigInt::from_biguint(root.clone()))
            .rem_euclid(n);
        if !at_root.is_zero() {
            return Err(PairError::NoCommonRoot);
        }

        let monic_algebraic = algebraic.monic_scaling();
        let skew = skew
            .filter(|&value| super::skew::Skew::approximating(value).is_some())
            .or_else(|| super::lattice_geometry::skew_for(&algebraic))
            .ok_or(PairError::NoSkew)?;
        Ok(Self {
            algebraic,
            rational,
            monic_algebraic,
            root,
            modulus: n.clone(),
            skew,
        })
    }

    /// The base-`m` pair: `g = x − m`, and `f` with `f(m) ≡ 0 (mod n)`.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn base_m(algebraic: PolyZ, m: &BigUint, n: &BigUint) -> Result<Self, PairError> {
        let rational = PolyZ::new(vec![
            BigInt::from_biguint(m.clone()).negated(),
            BigInt::one(),
        ]);
        Self::new(algebraic, rational, n, None)
    }

    /// `f`, the algebraic side.
    #[must_use]
    pub fn algebraic(&self) -> &PolyZ {
        &self.algebraic
    }

    /// `g`, the rational side, of degree one.
    #[must_use]
    pub fn rational(&self) -> &PolyZ {
        &self.rational
    }

    /// The monic minimal polynomial of `f_d·α`; `f` itself when `f` is monic.
    #[must_use]
    pub fn monic_algebraic(&self) -> &PolyZ {
        &self.monic_algebraic
    }

    /// `deg f`.
    #[must_use]
    pub fn degree(&self) -> usize {
        self.algebraic.degree().expect("f has degree at least two")
    }

    /// `f_d`, the leading coefficient of `f`.
    #[must_use]
    pub fn leading_coefficient(&self) -> BigInt {
        self.algebraic.leading_coefficient()
    }

    /// `g₁`, the leading coefficient of `g`.
    #[must_use]
    pub fn rational_leading_coefficient(&self) -> BigInt {
        self.rational.leading_coefficient()
    }

    /// Whether both sides are monic: no projective roots and no
    /// leading-coefficient corrections.
    #[cfg(test)]
    #[must_use]
    pub(super) fn is_monic(&self) -> bool {
        self.algebraic.leading_coefficient().is_one()
            && self.rational.leading_coefficient().is_one()
    }

    /// The common root `m` modulo `n`.
    #[must_use]
    pub fn root(&self) -> &BigUint {
        &self.root
    }

    /// Whether this pair was built for `n`; the root means nothing modulo
    /// any other number.
    #[must_use]
    pub fn holds_for(&self, n: &BigUint) -> bool {
        self.modulus == *n
    }

    /// The `|a| : |b|` ratio the sieve region wants.
    #[must_use]
    pub fn skew(&self) -> f64 {
        self.skew
    }

    /// `F(a, b)`, the algebraic side's value at a pair.
    #[must_use]
    pub fn algebraic_norm(&self, a: i128, b: i128) -> BigInt {
        homogeneous_value(&self.algebraic, a, b)
    }

    /// `G(a, b) = g₁·a + g₀·b`, the rational side's value at a pair.
    #[must_use]
    pub fn rational_norm(&self, a: i128, b: i128) -> BigInt {
        homogeneous_value(&self.rational, a, b)
    }

    /// Reads a CADO-NFS polynomial file.
    ///
    /// The format is `key: value` lines with `#` comments: `n`, `skew`,
    /// `c0`…`cd` for `f`, `Y0` and `Y1` for `g`, or the older `poly0`/`poly1`
    /// comma-separated forms. Unknown keys are ignored. If the file names
    /// `n`, it must be the `n` given. A coefficient is given once, in
    /// either form; a file defining degree `d` holds `d + 1` coefficient
    /// lines, so an index past the file's own length names a coefficient
    /// the file cannot complete, and is refused before anything is sized
    /// for it.
    ///
    /// # Errors
    ///
    /// [`PairError::Format`] for anything unreadable, then [`Self::new`]'s
    /// errors for a pair that reads but does not hold.
    pub fn parse_cado(text: &str, n: &BigUint) -> Result<Self, PairError> {
        let mut algebraic: Vec<Option<BigInt>> = Vec::new();
        let mut rational: Vec<Option<BigInt>> = Vec::new();
        let mut skew = None;
        let format = |why: String| PairError::Format(why);
        let parse_int = |value: &str, key: &str| {
            value
                .trim()
                .parse::<BigInt>()
                .map_err(|_| format(format!("`{key}` is not an integer: `{}`", value.trim())))
        };
        let place = |slots: &mut Vec<Option<BigInt>>,
                     key: &str,
                     index: usize,
                     value: BigInt|
         -> Result<(), PairError> {
            if index >= text.len() {
                return Err(format(format!(
                    "`{key}` names coefficient {index} of a file of {} bytes",
                    text.len()
                )));
            }
            if slots.len() <= index {
                slots.resize(index + 1, None);
            }
            if slots[index].is_some() {
                return Err(format(format!(
                    "coefficient {index} of `{key}` is given twice"
                )));
            }
            slots[index] = Some(value);
            Ok(())
        };
        for raw in text.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((key, value)) = line.split_once(':') else {
                return Err(format(format!("line without `key: value`: `{line}`")));
            };
            let key = key.trim();
            match key {
                "n" => {
                    let named: BigUint = value.trim().parse().map_err(|_| {
                        format(format!("`n` is not an integer: `{}`", value.trim()))
                    })?;
                    if named != *n {
                        return Err(format(format!("the file is for n = {named}, not {n}")));
                    }
                }
                "skew" => {
                    let parsed: f64 = value.trim().parse().map_err(|_| {
                        format(format!("`skew` is not a number: `{}`", value.trim()))
                    })?;
                    skew = Some(parsed);
                }
                "poly0" | "poly1" => {
                    let side = if key == "poly0" {
                        &mut rational
                    } else {
                        &mut algebraic
                    };
                    for (index, piece) in value.split(',').enumerate() {
                        place(side, key, index, parse_int(piece, key)?)?;
                    }
                }
                _ => {
                    let (side, digits) = if let Some(rest) = key.strip_prefix('c') {
                        (&mut algebraic, rest)
                    } else if let Some(rest) = key.strip_prefix('Y') {
                        (&mut rational, rest)
                    } else {
                        continue; // type, name, m, and whatever else CADO writes
                    };
                    let Ok(index) = digits.parse::<usize>() else {
                        continue;
                    };
                    place(side, key, index, parse_int(value, key)?)?;
                }
            }
        }
        let gather = |slots: Vec<Option<BigInt>>, side: &str| -> Result<PolyZ, PairError> {
            if slots.is_empty() {
                return Err(format(format!("no {side} coefficients")));
            }
            let coefficients = slots
                .into_iter()
                .enumerate()
                .map(|(index, slot)| {
                    slot.ok_or_else(|| format(format!("{side} coefficient {index} is missing")))
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(PolyZ::new(coefficients))
        };
        let algebraic = gather(algebraic, "algebraic")?;
        let rational = gather(rational, "rational")?;
        Self::new(algebraic, rational, n, skew)
    }

    /// The pair in CADO-NFS's polynomial file format, the skew in the
    /// fewest digits that read back as the same `f64`: the sieve's lattices
    /// are reduced under it, so a plan read back must have the very skew.
    #[must_use]
    pub fn to_cado(&self, n: &BigUint) -> String {
        let mut out = format!("n: {n}\nskew: {}\n", self.skew);
        for (index, coefficient) in self.algebraic.coefficients().iter().enumerate() {
            out.push_str(&format!("c{index}: {coefficient}\n"));
        }
        for (index, coefficient) in self.rational.coefficients().iter().enumerate() {
            out.push_str(&format!("Y{index}: {coefficient}\n"));
        }
        out
    }
}

/// The primitive part, or the factor of `n` the content exposes.
fn primitive_or_factor(polynomial: &PolyZ, n: &BigUint) -> Result<PolyZ, PairError> {
    let content = polynomial.content();
    if content.is_zero() {
        return Err(PairError::WrongDegree);
    }
    if content.magnitude().is_one() {
        return Ok(polynomial.clone());
    }
    let shared = gcd(content.magnitude(), n);
    if shared > BigUint::one() {
        return Err(if shared < *n {
            PairError::SharedFactor(shared)
        } else {
            PairError::NoCommonRoot
        });
    }
    Ok(polynomial.primitive_part())
}

/// The homogeneous value `Σ cᵢ aⁱ b^{d−i}` of a polynomial at a pair of
/// sieve coordinates: rump's `PolyZ::homogeneous_at` at the words. For `f`
/// this is the resultant of `f(x)` with `a − bx` up to sign; for a linear
/// `g` it is `g₁a + g₀b`.
#[must_use]
pub fn homogeneous_value(polynomial: &PolyZ, a: i128, b: i128) -> BigInt {
    polynomial.homogeneous_at(&BigInt::from_i128(a), &BigInt::from_i128(b))
}

/// The polynomial with every coefficient shifted right by the same amount,
/// so the largest fits in 1000 bits and converts to a double with roots
/// close to the original's: below `f64`'s `2¹⁰²⁴`, with a margin set by hand.
/// The identity when already that small.
pub(crate) fn scaled_to_doubles(polynomial: &PolyZ) -> PolyZ {
    const WITHIN_DOUBLES: usize = 1_000;
    let widest = polynomial
        .coefficients()
        .iter()
        .map(|c| c.magnitude().bits())
        .max()
        .unwrap_or(0);
    if widest <= WITHIN_DOUBLES {
        return polynomial.clone();
    }
    let shift = widest - WITHIN_DOUBLES;
    PolyZ::new(
        polynomial
            .coefficients()
            .iter()
            .map(|c| {
                let mut magnitude = c.magnitude().clone();
                magnitude.shr_bits(shift);
                let shifted = BigInt::from_biguint(magnitude);
                if c.sign() == rump::Sign::Negative {
                    shifted.negated()
                } else {
                    shifted
                }
            })
            .collect(),
    )
}

/// The roots of a polynomial in `ℙ¹(𝔽_p)`, ascending, the projective root
/// last and written as `prime`.
///
/// The projective root is present exactly when `p` divides the leading
/// coefficient, since the homogeneous form then vanishes at `(1 : 0)`. A
/// prime dividing the whole polynomial (impossible for a primitive one)
/// gives an empty list.
///
/// Naming the projective root `prime` cannot collide with an affine root,
/// sorts after all of them, and keeps `(prime, root)` two machine words.
#[must_use]
pub fn roots_in_projective_line(
    polynomial: &PolyZ,
    prime: u64,
    generator: &mut impl rump::random::RandomSource,
) -> Vec<u64> {
    let vanishes = |coefficient: &BigInt| coefficient.magnitude().rem_u64(prime) == 0;
    if polynomial.coefficients().iter().all(vanishes) {
        return Vec::new();
    }
    let mut roots = polynomial.roots_mod_u64(prime, generator);
    if polynomial.coefficients().last().is_some_and(vanishes) {
        roots.push(prime);
    }
    roots
}

/// Whether a root, named as [`roots_in_projective_line`] names it, is the
/// projective one.
#[must_use]
pub fn is_projective(prime: u64, root: u64) -> bool {
    root == prime
}

/// Whether `(prime, root)` divides the homogeneous value at `(a, b)`.
///
/// Affine: `a ≡ root·b (mod p)`. Projective: `p | b`. The reference that
/// the word-sized versions in the factor bases and [`super::confirmation`]
/// are tested against.
#[cfg(test)]
#[must_use]
pub(super) fn root_divides(prime: u64, root: u64, a: i128, b: i128) -> bool {
    let p = i128::from(prime);
    if is_projective(prime, root) {
        return b.rem_euclid(p) == 0;
    }
    let product = u128::from(root) * (b.rem_euclid(p) as u128) % u128::from(prime);
    a.rem_euclid(p) as u128 == product
}

/// A pair built backwards from its polynomials: `n = |Res(f, g)|`.
///
/// `Res(f, g₁x + g₀) = ±F(−g₀, g₁)`, so `f` and `g` share the root
/// `−g₀/g₁` modulo it by construction: a non-monic pair with a small
/// modulus, for tests. The modulus may be composite with small factors.
#[cfg(test)]
pub(super) fn from_resultant(f: PolyZ, g: PolyZ) -> (PolynomialPair, BigUint) {
    let n = f.resultant(&g).magnitude().clone();
    let pair = PolynomialPair::new(f, g, &n, None).expect("a resultant pair holds by construction");
    (pair, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> BigUint {
        text.parse().expect("decimal digits")
    }

    /// CADO-NFS's polynomial for a 70-digit number, verbatim.
    const CADO_C70: &str = "\
n: 4684936175968850309315468074969774863604035090451538518254680952491021
skew: 5159.788
c0: -6110384336500620375
c1: -1985703617230840
c2: 2132719574305
c3: 79192896
c4: 2340
Y0: -18884318817135346
Y1: 2224430284211
# type: gnfs
";

    #[test]
    fn the_cado_c70_polynomial_reads_and_holds() {
        let n = parse("4684936175968850309315468074969774863604035090451538518254680952491021");
        let pair = PolynomialPair::parse_cado(CADO_C70, &n).expect("CADO's own pair holds");
        assert_eq!(pair.degree(), 4);
        assert_eq!(pair.leading_coefficient(), BigInt::from_i64(2340));
        assert!(!pair.is_monic());
        assert!((pair.skew() - 5159.788).abs() < 1e-9);
        // f(m) ≡ g(m) ≡ 0 (mod n).
        let m = BigInt::from_biguint(pair.root().clone());
        assert!(pair.algebraic().evaluate(&m).rem_euclid(&n).is_zero());
        assert!(pair.rational().evaluate(&m).rem_euclid(&n).is_zero());
        // The monic scaling is monic, of the same degree, and vanishes at
        // f_d·m modulo n.
        let scaled = pair.monic_algebraic();
        assert!(scaled.leading_coefficient().is_one());
        assert_eq!(scaled.degree(), Some(4));
        let scaled_root = m.mul(&BigInt::from_i64(2340));
        assert!(scaled.evaluate(&scaled_root).rem_euclid(&n).is_zero());
        let again = PolynomialPair::parse_cado(&pair.to_cado(&n), &n).expect("round trip");
        assert_eq!(again, pair);
    }

    #[test]
    fn a_skew_reads_back_to_the_bit() {
        let n = BigUint::from_u64(65);
        let skew = (8.0f64 / 3.0).sqrt() - 1e-6;
        let pair = PolynomialPair::new(
            PolyZ::from_i64_slice(&[1, 0, 1]),
            PolyZ::from_i64_slice(&[-8, 1]),
            &n,
            Some(skew),
        )
        .expect("x² + 1 and x − 8 share a root modulo 65");
        let again = PolynomialPair::parse_cado(&pair.to_cado(&n), &n).expect("round trip");
        assert_eq!(again.skew().to_bits(), skew.to_bits());
        assert_eq!(again, pair);
    }

    #[test]
    fn a_resultant_pair_shares_its_root() {
        let f = PolyZ::from_i64_slice(&[1, 1, 0, 6]);
        let g = PolyZ::from_i64_slice(&[5, 7]);
        let (pair, n) = from_resultant(f, g);
        let m = BigInt::from_biguint(pair.root().clone());
        assert!(pair.algebraic().evaluate(&m).rem_euclid(&n).is_zero());
        assert!(pair.rational().evaluate(&m).rem_euclid(&n).is_zero());
        assert!(!pair.is_monic());
        assert_eq!(pair.rational_leading_coefficient(), BigInt::from_i64(7));
    }

    #[test]
    fn the_file_must_name_the_right_n() {
        let wrong = parse("7737210821380255499");
        assert!(matches!(
            PolynomialPair::parse_cado(CADO_C70, &wrong),
            Err(PairError::Format(_))
        ));
    }

    #[test]
    fn the_older_poly_lines_are_read_too() {
        let n = parse("4684936175968850309315468074969774863604035090451538518254680952491021");
        let text = "poly0: -18884318817135346, 2224430284211\n\
                    poly1: -6110384336500620375,-1985703617230840,2132719574305,79192896,2340\n";
        let pair = PolynomialPair::parse_cado(text, &n).expect("poly0/poly1 form");
        let modern = PolynomialPair::parse_cado(CADO_C70, &n).expect("c/Y form");
        assert_eq!(pair.algebraic(), modern.algebraic());
        assert_eq!(pair.rational(), modern.rational());
        // No skew line: the pair computes its own, which a `Skew` holds.
        assert!(super::super::skew::Skew::approximating(pair.skew()).is_some());
    }

    /// The line `c18446744073709551615: 1`, and its kin: an index
    /// the file cannot complete, and a coefficient given twice, in one form
    /// or across the two, are refused before anything is sized for them.
    #[test]
    fn an_index_past_the_file_or_a_coefficient_twice_is_refused() {
        let n = parse("7737210821380255499");
        for text in [
            "c18446744073709551615: 1\nc0: 1\nY0: 1\nY1: 1\n",
            "c4000: 1\nc0: 1\nY0: 1\nY1: 1\n",
            "c0: 1\nc1: 2\nc1: 3\nc2: 1\nY0: 1\nY1: 1\n",
            "poly1: 1,2,1\nc0: 1\nY0: 1\nY1: 1\n",
            "poly0: 1,1\nY1: 1\nc0: 1\nc1: 0\nc2: 1\n",
        ] {
            assert!(
                matches!(
                    PolynomialPair::parse_cado(text, &n),
                    Err(PairError::Format(_))
                ),
                "`{text}` was read"
            );
        }
    }

    #[test]
    fn a_missing_coefficient_is_refused() {
        let n = parse("7737210821380255499");
        let text = "c0: 1\nc2: 1\nY0: 1\nY1: 1\n"; // c1 missing
        assert!(matches!(
            PolynomialPair::parse_cado(text, &n),
            Err(PairError::Format(_))
        ));
    }

    #[test]
    fn a_pair_without_a_common_root_is_refused() {
        let n = parse("7737210821380255499");
        let f = PolyZ::from_i64_slice(&[-7, 3, 0, 1]);
        let g = PolyZ::from_i64_slice(&[5, 1]);
        assert_eq!(
            PolynomialPair::new(f, g, &n, None).unwrap_err(),
            PairError::NoCommonRoot
        );
    }

    #[test]
    fn degrees_are_checked() {
        let n = parse("7737210821380255499");
        let linear = PolyZ::from_i64_slice(&[1, 1]);
        let quadratic = PolyZ::from_i64_slice(&[1, 1, 1]);
        assert_eq!(
            PolynomialPair::new(linear.clone(), linear.clone(), &n, None).unwrap_err(),
            PairError::WrongDegree
        );
        assert_eq!(
            PolynomialPair::new(quadratic.clone(), quadratic, &n, None).unwrap_err(),
            PairError::WrongDegree
        );
    }

    #[test]
    fn a_reducible_f_is_refused() {
        // f = (x + 1)(x + 2) and g = x + 1 share the root −1 modulo anything,
        // so only the irreducibility check can refuse this.
        let n = parse("7737210821380255499");
        let f = PolyZ::from_i64_slice(&[2, 3, 1]);
        let g = PolyZ::from_i64_slice(&[1, 1]);
        assert_eq!(
            PolynomialPair::new(f, g, &n, None).unwrap_err(),
            PairError::NotCertifiedIrreducible
        );
    }

    #[test]
    fn a_content_sharing_a_factor_with_n_is_an_answer() {
        // n = 2587415111 · 2990324509; g scaled by the first factor.
        let n = parse("7737210821380255499");
        let m = n.nth_root_floor(3);
        let f = PolyZ::balanced_base_expansion(&BigInt::from_biguint(n.clone()), &m, 3);
        let p = BigInt::from_biguint(parse("2587415111"));
        let g = PolyZ::new(vec![BigInt::from_biguint(m).negated(), BigInt::one()]).scale(&p);
        assert_eq!(
            PolynomialPair::new(f, g, &n, None).unwrap_err(),
            PairError::SharedFactor(parse("2587415111"))
        );
    }

    #[test]
    fn a_harmless_content_is_divided_out() {
        let n = parse("7737210821380255499");
        let m = n.nth_root_floor(3);
        let f = PolyZ::balanced_base_expansion(&BigInt::from_biguint(n.clone()), &m, 3);
        let g = PolyZ::new(vec![
            BigInt::from_biguint(m.clone()).negated(),
            BigInt::one(),
        ]);
        let scaled = PolynomialPair::new(
            f.scale(&BigInt::from_i64(6)),
            g.scale(&BigInt::from_i64(-10)),
            &n,
            None,
        )
        .expect("contents coprime to n are divided out");
        let plain = PolynomialPair::base_m(f, &m, &n).expect("the base-m pair");
        assert_eq!(scaled.algebraic(), plain.algebraic());
        // The sign stays with the primitive part: g comes back negated,
        // with the same root.
        assert_eq!(scaled.root(), plain.root());
        assert_eq!(scaled.rational(), &plain.rational().negated());
    }

    #[test]
    fn the_homogeneous_value_matches_a_direct_evaluation() {
        let f = PolyZ::from_i64_slice(&[-7, 3, 0, 5]);
        for a in [-97i64, -5, -1, 0, 1, 5, 97, 1234] {
            for b in [1i64, 2, 7, 100] {
                let mut direct = BigInt::zero();
                for (index, c) in f.coefficients().iter().enumerate() {
                    let mut term = c.clone();
                    for _ in 0..index {
                        term = term.mul(&BigInt::from_i64(a));
                    }
                    for _ in 0..(3 - index) {
                        term = term.mul(&BigInt::from_i64(b));
                    }
                    direct = direct.add(&term);
                }
                assert_eq!(
                    homogeneous_value(&f, i128::from(a), i128::from(b)),
                    direct,
                    "F({a}, {b})"
                );
            }
        }
        // And it is the resultant up to sign.
        for (a, b) in [(3i64, 1i64), (-7, 2), (11, 5), (1000, 3)] {
            let linear = PolyZ::new(vec![BigInt::from_i64(a), BigInt::from_i64(-b)]);
            assert_eq!(
                f.resultant(&linear).magnitude(),
                homogeneous_value(&f, i128::from(a), i128::from(b)).magnitude(),
                "resultant disagrees at ({a}, {b})"
            );
        }
    }

    #[test]
    fn projective_roots_appear_exactly_where_the_leading_coefficient_vanishes() {
        // 6x³ + x + 1: the projective root is present modulo 2 and 3 and
        // absent modulo 5 and 7.
        let f = PolyZ::from_i64_slice(&[1, 1, 0, 6]);
        let mut generator = crate::rng::seeded_rng(1);
        for prime in [2u64, 3, 5, 7, 11, 13] {
            let roots = roots_in_projective_line(&f, prime, &mut generator);
            let projective = roots.iter().any(|&r| is_projective(prime, r));
            assert_eq!(projective, prime == 2 || prime == 3, "p = {prime}");
            // Ascending, and every root divides exactly where the rule says,
            // over a grid of coprime pairs.
            assert!(
                roots.windows(2).all(|w| w[0] < w[1]),
                "p = {prime}: not ascending"
            );
            for a in -12i64..12 {
                for b in 1i64..12 {
                    if !crate::coprime(i128::from(a), i128::from(b)) {
                        continue;
                    }
                    let divides = homogeneous_value(&f, i128::from(a), i128::from(b))
                        .rem_euclid(&BigUint::from_u64(prime))
                        .is_zero();
                    let predicted = roots
                        .iter()
                        .any(|&r| root_divides(prime, r, i128::from(a), i128::from(b)));
                    assert_eq!(divides, predicted, "p = {prime} at ({a}, {b})");
                }
            }
        }
    }

    #[test]
    fn linear_roots_take_the_inverse_path_and_agree_with_the_general_one() {
        // g = 6x + 5: affine root −5/6 where 6 is invertible, projective
        // modulo 2 and 3.
        let g = PolyZ::from_i64_slice(&[5, 6]);
        let mut generator = crate::rng::seeded_rng(2);
        for prime in [2u64, 3, 5, 7, 11, 101] {
            let roots = roots_in_projective_line(&g, prime, &mut generator);
            for a in -12i64..12 {
                for b in 1i64..12 {
                    if !crate::coprime(i128::from(a), i128::from(b)) {
                        continue;
                    }
                    let divides = homogeneous_value(&g, i128::from(a), i128::from(b))
                        .rem_euclid(&BigUint::from_u64(prime))
                        .is_zero();
                    let predicted = roots
                        .iter()
                        .any(|&r| root_divides(prime, r, i128::from(a), i128::from(b)));
                    assert_eq!(divides, predicted, "p = {prime} at ({a}, {b})");
                }
            }
        }
    }
}
