//! Relations as text, so that a collection can be split across machines.
//!
//! A [`Relation`] names its factors by their position in the factor bases,
//! which exist only inside one run. A file that named positions would be
//! readable only by a run that rebuilt exactly the same bases, so a line names
//! primes instead — and algebraic ideals name the prime and its root, since
//! `p` alone does not name an ideal. The reader looks each one up and decides
//! then whether it is a base entry or a leftover, so a file collected under
//! one pair of bounds can be read under another.
//!
//! One line a relation:
//!
//! ```text
//! a,b:r1^e1,r2^e2,...:p1/t1^e1,p2/t2^e2,...:q/t^e
//! ```
//!
//! `a` and `b` in decimal, then the rational primes, then the algebraic
//! ideals as `prime/root`, then the special `q` if the relation came from a
//! lattice. An exponent of one is left off. The signs of `G(a, b)` and
//! `F(a, b)` are not written: the reader has the pair and evaluates them, so
//! a file cannot disagree with the polynomial about a sign.
//!
//! Nor can it disagree about a factor. The reader divides each side's value
//! by the factors the line names and refuses a line that leaves anything
//! over, or names an ideal `(p, r)` that `a − bα` does not lie in. A file
//! from another machine, or one edited or cut short, is then caught at the
//! line and not at a square root that does not come out.

use std::fmt::{Display, Write as _};

use super::factor_bases::{AlgebraicPrime, Bases};
use super::polynomial_pair::PolynomialPair;
use super::relation::{Relation, SpecialQ};
use rump::BigUint;

/// What a line could not be read as.
#[derive(Debug, PartialEq, Eq)]
pub enum RelationTextError {
    /// The line has the wrong number of fields.
    Fields,
    /// A number would not parse, naming the field.
    Number(&'static str),
    /// An algebraic ideal or special `q` lacks its root.
    Root,
    /// The factors named are not the factorization of the side's value at
    /// `(a, b)`, naming the side.
    Factors(&'static str),
    /// An ideal named does not divide, or is not one: `a ≢ r·b (mod p)`, or
    /// `p ∤ b` for a projective root, or `r` no root of `f` below `p`.
    Ideal(u64, u64),
    /// `a` and `b` have a common factor.
    NotCoprime,
    /// A factor named is not a prime.
    NotPrime(u64),
    /// `b` is not positive: a relation is written with `b > 0`, `(−a, −b)`
    /// being the same pair.
    Sign,
    /// A factor is written to the power zero, naming the field.
    Exponent(&'static str),
    /// A quadratic-character prime divides `a − b·r`, so the relation
    /// cannot carry its character column. The sieve drops such relations
    /// ([`super::confirmation`]); an import must too, or a spurious parity
    /// bit corrupts a dependency.
    Characters,
}

impl std::fmt::Display for RelationTextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fields => write!(f, "a relation line has four colon-separated fields"),
            Self::Sign => write!(f, "a relation's b is positive"),
            Self::Exponent(field) => write!(f, "a {field} factor is written to the power zero"),
            Self::Number(field) => write!(f, "the {field} field is not a number"),
            Self::Root => write!(f, "an algebraic ideal is written prime/root"),
            Self::Factors(side) => {
                write!(
                    f,
                    "the {side} factors do not multiply to the value at (a, b)"
                )
            }
            Self::NotCoprime => write!(f, "a relation's a and b have a common factor"),
            Self::NotPrime(value) => write!(f, "{value} is no prime"),
            Self::Ideal(prime, root) => {
                write!(f, "the ideal {prime}/{root} does not divide at (a, b)")
            }
            Self::Characters => {
                write!(f, "a character prime divides a - b*r, so the relation carries no character column")
            }
        }
    }
}

impl std::error::Error for RelationTextError {}

/// One relation as a line, without its newline.
#[must_use]
pub fn to_line(relation: &Relation, bases: &Bases) -> String {
    let mut line = String::new();
    let _ = write!(line, "{},{}:", relation.a, relation.b);
    let mut first = true;
    for &(index, exponent) in &relation.rational {
        let prime = bases.rational[index as usize].prime;
        push_power(&mut line, &mut first, prime, exponent);
    }
    for &prime in &relation.large_rationals {
        push_power(&mut line, &mut first, prime, 1);
    }
    line.push(':');
    first = true;
    for &(index, exponent) in &relation.algebraic {
        let AlgebraicPrime { prime, root } = bases.algebraic[index as usize];
        push_power(
            &mut line,
            &mut first,
            format_args!("{prime}/{root}"),
            exponent,
        );
    }
    for &AlgebraicPrime { prime, root } in &relation.large_algebraics {
        push_power(&mut line, &mut first, format_args!("{prime}/{root}"), 1);
    }
    line.push(':');
    if let Some(q) = &relation.special_q {
        let _ = write!(line, "{}/{}", q.prime, q.root);
        if q.exponent != 1 {
            let _ = write!(line, "^{}", q.exponent);
        }
    }
    line
}

/// One factor, with its exponent when that is not one.
fn push_power(line: &mut String, first: &mut bool, name: impl Display, exponent: u32) {
    if !*first {
        line.push(',');
    }
    *first = false;
    let _ = write!(line, "{name}");
    if exponent != 1 {
        let _ = write!(line, "^{exponent}");
    }
}

/// The relation a line holds, with its factors placed against `bases`.
///
/// A factor the bases hold becomes an exponent on its column; one they do not
/// becomes a leftover, repeated as often as its exponent says, which is how
/// the collection carries them. The signs come from `pair`, not the file.
///
/// A line is admitted only as what a sieve can have found: `b` positive,
/// `a` and `b` coprime, every factor a prime to a positive power, every
/// ideal a root of `f` written as the base writes it, and the factors the
/// whole of each norm. What the bases hold is theirs to vouch for; the rest
/// is checked here. A relation read under bases smaller than those it was
/// found under can carry more leftovers than the collection's cap: the
/// two-leftover bound is the collector's, not a relation's.
pub fn from_line(
    line: &str,
    bases: &Bases,
    pair: &PolynomialPair,
) -> Result<Relation, RelationTextError> {
    let mut fields = line.split(':');
    let (coordinates, rationals, algebraics, special) = match (
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
    ) {
        (Some(coordinates), Some(rationals), Some(algebraics), Some(special), None) => {
            (coordinates, rationals, algebraics, special)
        }
        _ => return Err(RelationTextError::Fields),
    };
    let (a, b) = coordinates
        .split_once(',')
        .ok_or(RelationTextError::Fields)?;
    let a: i128 = a
        .trim()
        .parse()
        .map_err(|_| RelationTextError::Number("a"))?;
    let b: i128 = b
        .trim()
        .parse()
        .map_err(|_| RelationTextError::Number("b"))?;
    if b <= 0 {
        return Err(RelationTextError::Sign);
    }
    if rump::number_theory::gcd_u128(a.unsigned_abs(), b.unsigned_abs()) != 1 {
        return Err(RelationTextError::NotCoprime);
    }
    // The factors as written, each term one entry whatever its exponent.
    let rational_terms = rationals
        .split(',')
        .filter(|entry| !entry.trim().is_empty())
        .map(|entry| {
            let (name, exponent) = one_power(entry.trim(), "rational")?;
            let prime = name
                .parse::<u64>()
                .map_err(|_| RelationTextError::Number("rational"))?;
            Ok((prime, exponent))
        })
        .collect::<Result<Vec<_>, RelationTextError>>()?;
    let algebraic_terms = algebraics
        .split(',')
        .filter(|entry| !entry.trim().is_empty())
        .map(|entry| {
            let (name, exponent) = one_power(entry.trim(), "algebraic")?;
            Ok((parse_ideal(name)?, exponent))
        })
        .collect::<Result<Vec<_>, RelationTextError>>()?;
    let special = special.trim();
    let special_term = if special.is_empty() {
        None
    } else {
        let (name, exponent) = one_power(special, "special q")?;
        Some((parse_ideal(name)?, exponent))
    };

    // The line's factors against the values themselves, before anything is
    // made of them: a term that does not divide ends the division, so what
    // is expanded below is bounded by the norms.
    let rational_value = pair.rational_norm(a, b);
    let norm_value = pair.algebraic_norm(a, b);
    if !divides_out(rational_value.magnitude(), rational_terms.iter().copied()) {
        return Err(RelationTextError::Factors("rational"));
    }
    let ideals = || algebraic_terms.iter().chain(&special_term).copied();
    if !divides_out(
        norm_value.magnitude(),
        ideals().map(|(ideal, exponent)| (ideal.prime, exponent)),
    ) {
        return Err(RelationTextError::Factors("algebraic"));
    }
    if let Some((ideal, _)) = ideals().find(|&(ideal, _)| !lies_in(a, b, ideal)) {
        return Err(RelationTextError::Ideal(ideal.prime, ideal.root));
    }

    // One entry an identity, its exponents summed: a factorization written
    // as `2,2` or `2^2`, or an ideal named both as a factor and as the
    // special `q`, is one factorization and one row.
    let mut rational_powers: std::collections::BTreeMap<u64, u32> = Default::default();
    for (prime, exponent) in rational_terms {
        let total = rational_powers.entry(prime).or_default();
        *total = total.saturating_add(exponent);
    }
    let mut ideal_powers: std::collections::BTreeMap<(u64, u64), u32> = Default::default();
    for (ideal, exponent) in ideals() {
        let total = ideal_powers.entry((ideal.prime, ideal.root)).or_default();
        *total = total.saturating_add(exponent);
    }

    let mut rational = Vec::new();
    let mut large_rationals = Vec::new();
    for (prime, exponent) in rational_powers {
        match bases.rational.binary_search_by_key(&prime, |e| e.prime) {
            Ok(index) => rational.push((index as u32, exponent)),
            Err(_) if rump::number_theory::is_prime_u64(prime) => {
                large_rationals.extend(std::iter::repeat_n(prime, exponent as usize));
            }
            Err(_) => return Err(RelationTextError::NotPrime(prime)),
        }
    }
    // The special `q` is the lattice the line was found on, kept where it is
    // above the base; there its exponent is the ideal's, and the leftovers
    // hold the other ideals above the base.
    let special = special_term.map(|(ideal, _)| (ideal.prime, ideal.root));
    let mut algebraic = Vec::new();
    let mut large_algebraics = Vec::new();
    let mut special_q = None;
    for ((prime, root), exponent) in ideal_powers {
        let ideal = AlgebraicPrime { prime, root };
        match bases
            .algebraic
            .binary_search_by_key(&(prime, root), |e| (e.prime, e.root))
        {
            Ok(index) => algebraic.push((index as u32, exponent)),
            Err(_) => {
                // Character primes lie above the algebraic base.
                if bases.is_character(prime, root) {
                    return Err(RelationTextError::Characters);
                }
                admit_ideal(ideal, pair)?;
                if special == Some((prime, root)) {
                    special_q = Some(SpecialQ {
                        prime,
                        root,
                        exponent,
                    });
                } else {
                    large_algebraics.extend(std::iter::repeat_n(ideal, exponent as usize));
                }
            }
        }
    }

    Ok(Relation {
        a,
        b,
        rational_negative: rational_value.sign() == rump::Sign::Negative,
        norm_negative: norm_value.sign() == rump::Sign::Negative,
        rational,
        algebraic,
        large_rationals,
        large_algebraics,
        special_q,
    })
}

/// Refuses what is not a degree-one prime ideal of `f` as the base writes it:
/// `p` prime, and `r` a root of `f` below `p`, or `r = p` where `p` divides the
/// leading coefficient, the projective root.
fn admit_ideal(ideal: AlgebraicPrime, pair: &PolynomialPair) -> Result<(), RelationTextError> {
    let AlgebraicPrime { prime, root } = ideal;
    if !rump::number_theory::is_prime_u64(prime) {
        return Err(RelationTextError::NotPrime(prime));
    }
    let f = pair.algebraic();
    let modulus = u128::from(prime);
    let prime_modulus = BigUint::from_u64(prime);
    let value = if root < prime {
        f.coefficients()
            .iter()
            .rev()
            .fold(0u128, |value, coefficient| {
                let residue = coefficient.rem_euclid(&prime_modulus);
                let residue = residue.to_u64().expect("a residue fits");
                (value * u128::from(root) + u128::from(residue)) % modulus
            })
    } else if root == prime {
        f.leading_coefficient()
            .rem_euclid(&prime_modulus)
            .to_u64()
            .map_or(1, u128::from)
    } else {
        1
    };
    if value == 0 {
        Ok(())
    } else {
        Err(RelationTextError::Ideal(prime, root))
    }
}

/// Whether `value` is exactly the product of the `factors`, each a prime
/// with its exponent: divided by each as often as it is named, with nothing
/// left at any step and one left at the end. Zero is no product.
fn divides_out(value: &rump::BigUint, factors: impl Iterator<Item = (u64, u32)>) -> bool {
    if value.is_zero() {
        return false;
    }
    let mut left = value.clone();
    for (prime, exponent) in factors {
        if prime < 2 {
            return false;
        }
        for _ in 0..exponent {
            let (quotient, remainder) = left.div_rem_u64(prime);
            if remainder != 0 {
                return false;
            }
            left = quotient;
        }
    }
    left.is_one()
}

/// Whether `a − bα` lies in the ideal `(p, r)`: `a ≡ r·b (mod p)`, or
/// `p | b` for the projective root `r = p`.
fn lies_in(a: i128, b: i128, ideal: AlgebraicPrime) -> bool {
    let p = i128::from(ideal.prime);
    let (a, b) = (a.rem_euclid(p) as u128, b.rem_euclid(p) as u128);
    if ideal.root == ideal.prime {
        b == 0
    } else {
        a == u128::from(ideal.root) * b % u128::from(ideal.prime)
    }
}

/// `prime/root` as an ideal.
fn parse_ideal(name: &str) -> Result<AlgebraicPrime, RelationTextError> {
    let (prime, root) = name.split_once('/').ok_or(RelationTextError::Root)?;
    Ok(AlgebraicPrime {
        prime: prime
            .parse()
            .map_err(|_| RelationTextError::Number("algebraic"))?,
        root: root
            .parse()
            .map_err(|_| RelationTextError::Number("root"))?,
    })
}

/// One `name^exponent`, the exponent one where it is left off.
fn one_power<'a>(entry: &'a str, what: &'static str) -> Result<(&'a str, u32), RelationTextError> {
    match entry.split_once('^') {
        Some((name, exponent)) => {
            let exponent: u32 = exponent
                .parse()
                .map_err(|_| RelationTextError::Number(what))?;
            if exponent == 0 {
                return Err(RelationTextError::Exponent(what));
            }
            Ok((name, exponent))
        }
        None => Ok((entry, 1)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gnfs::polynomial_selection::selected_pair;
    use crate::gnfs::{factor_bases, lattice_geometry, lattice_sieve, relation_collection};
    use crate::Parallelism;

    /// N = 65 under x² + 1 and x − 8, with bases to 8.
    fn tiny() -> (PolynomialPair, Bases) {
        use rump::polynomial::PolyZ;
        let pair = PolynomialPair::new(
            PolyZ::from_i64_slice(&[1, 0, 1]),
            PolyZ::from_i64_slice(&[-8, 1]),
            &BigUint::from_u64(65),
            None,
        )
        .expect("x² + 1 and x − 8 share a root modulo 65");
        let bases = factor_bases::build(&pair, 8, 8, 0, Parallelism::Available);
        (pair, bases)
    }

    #[test]
    fn a_line_is_admitted_only_as_what_a_sieve_can_find() {
        let (pair, bases) = tiny();
        let canonical = "2,1:2,3:5/2:";
        assert!(from_line(canonical, &bases, &pair).is_ok());
        for (line, why) in [
            ("2,1:bad,7^0:5/2:", "multiple malformed rational terms"),
            ("2,1:2,3:bad,5/2^0:", "multiple malformed algebraic terms"),
            ("2,1:6:5/2:", "a composite rational factor"),
            ("2,2:2,7:2/0^3:", "a pair not coprime and no root"),
            ("2,1:2,3:5/7:", "a root past its prime"),
            ("2,1:2,3:15/2:", "a composite ideal"),
            (
                "2,1:2,3:5/3:",
                "the other root of f, which a − bα is not in",
            ),
        ] {
            assert!(from_line(line, &bases, &pair).is_err(), "{why}: {line}");
        }
        // b is positive, and no factor is to the power zero.
        assert_eq!(
            from_line("1,0:::", &bases, &pair).unwrap_err(),
            RelationTextError::Sign
        );
        assert_eq!(
            from_line("-2,-1:2,3:5/2:", &bases, &pair).unwrap_err(),
            RelationTextError::Sign
        );
        assert_eq!(
            from_line("2,1:2,3,7^0:5/2:", &bases, &pair).unwrap_err(),
            RelationTextError::Exponent("rational")
        );
    }

    #[test]
    fn imports_refuse_a_zero_character_but_keep_the_other_root() {
        let (pair, _) = tiny();
        let mut bases = factor_bases::build(&pair, 2, 2, 0, Parallelism::Available);
        bases
            .characters
            .push(factor_bases::Character { prime: 5, root: 2 });
        assert_eq!(
            from_line("2,1:2,3:5/2:", &bases, &pair),
            Err(RelationTextError::Characters)
        );
        for line in ["2,1:2,3::5/2", "7,1::2/1,5/2^2:"] {
            assert_eq!(
                from_line(line, &bases, &pair),
                Err(RelationTextError::Characters)
            );
        }
        assert!(from_line("3,1:5:2/1,5/3:", &bases, &pair).is_ok());
    }

    #[test]
    fn one_factorization_is_one_relation_however_it_is_written() {
        let (pair, bases) = tiny();
        for (written, same) in [
            ("2,1: 2, ,3, : 5/2, :", "2,1:2,3:5/2:"),
            ("4,1:2^2:17/4:", "4,1:2,2:17/4:"),
            ("7,1::2/1,5/2^2:", "7,1::2/1,5/2,5/2:"),
            ("7,1::2/1,5/2^2:", "7,1::2/1,5/2:5/2"),
        ] {
            let (one, other) = (
                from_line(written, &bases, &pair).expect(written),
                from_line(same, &bases, &pair).expect(same),
            );
            assert_eq!(one, other, "{written} against {same}");
        }
    }

    #[test]
    fn terms_past_the_norm_are_refused_before_they_are_expanded() {
        let (pair, bases) = tiny();
        let repeated = |term: &str| vec![term; 1_000].join(",");
        for line in [
            "2,1:11^4294967295:5/2:".to_owned(),
            "2,1:2,3:13/5^4294967295:".to_owned(),
            format!("2,1:{}:5/2:", repeated("3^4")),
            format!("2,1:2,3:{}:", repeated("5/2^3")),
        ] {
            assert!(from_line(&line, &bases, &pair).is_err(), "{line}");
        }
    }

    /// Relations from a real collection, so the round trip meets the shapes a
    /// run actually produces: several exponents, both leftovers, a special `q`.
    fn collected() -> (PolynomialPair, Bases, Vec<Relation>) {
        let pair = selected_pair("16460086406462558636263720979084051803025449");
        let bases = factor_bases::build(&pair, 8_000, 16_000, 32, Parallelism::Available);
        let skew = lattice_geometry::exact_skew(&pair).expect("a skew");
        let plan = relation_collection::LatticeSievePlan {
            region: lattice_sieve::Region {
                floor: 0,
                ..lattice_sieve::Region::of(256, 256)
            },
            skew,
            leftovers: crate::gnfs::confirmation::Leftovers {
                rational: 16_000 * 8,
                algebraic: 32_000 * 8,
                ..Default::default()
            },
        };
        let mut scratches = Vec::new();
        let run = relation_collection::collect(
            &pair,
            &bases,
            &plan,
            16_000,
            64,
            Vec::new(),
            64,
            Parallelism::Available,
            |lower, wanted| {
                crate::gnfs::special_q::special_qs(pair.algebraic(), &bases, lower, wanted)
            },
            &crate::progress::Silent,
            &mut scratches,
        );
        (pair, bases, run.relations)
    }

    #[test]
    fn a_relation_survives_the_round_trip_through_text() {
        let (pair, bases, relations) = collected();
        assert!(!relations.is_empty(), "no relations to round trip");
        let mut carried = 0;
        for relation in &relations {
            let line = to_line(relation, &bases);
            let read = from_line(&line, &bases, &pair).expect("the line reads back");
            assert_eq!(*relation, read, "line {line}");
            if !relation.large_rationals.is_empty() || !relation.large_algebraics.is_empty() {
                carried += 1;
            }
        }
        assert!(carried > 0, "no leftovers were exercised");
        assert!(
            relations.iter().any(|r| r.special_q.is_some()),
            "no special q was exercised"
        );
    }

    #[test]
    fn a_line_places_its_factors_against_whatever_bases_it_is_read_with() {
        // The point of naming primes rather than positions: a file collected
        // under one bound reads under another, its factors above the smaller
        // bound becoming leftovers.
        let (pair, bases, relations) = collected();
        let narrow = factor_bases::build(
            &pair,
            4_000,
            8_000,
            bases.characters.len(),
            crate::Parallelism::Available,
        );
        let relation = relations
            .iter()
            .find(|r| !r.rational.is_empty() && !r.algebraic.is_empty())
            .expect("a relation with factors on both sides");
        let read = from_line(&to_line(relation, &bases), &narrow, &pair).expect("reads");
        assert_eq!(read.a, relation.a);
        assert_eq!(read.b, relation.b);
        let before = relation.rational.len() + relation.large_rationals.len();
        let after = read.rational.len() + read.large_rationals.len();
        assert!(
            after >= before,
            "a narrower base splits factors out, never loses them: {before} then {after}"
        );
    }

    /// A line that reads but is false is refused, and for the right reason:
    /// each of a relation's parts changed in turn.
    #[test]
    fn a_false_line_is_refused() {
        let (pair, bases, relations) = collected();
        let relation = relations
            .iter()
            .find(|r| {
                r.special_q.is_some()
                    && !r.rational.is_empty()
                    && r.algebraic.len() > 1
                    && !r.large_rationals.is_empty()
            })
            .expect("a relation with every part");
        let line = to_line(relation, &bases);
        assert_eq!(from_line(&line, &bases, &pair).as_ref(), Ok(relation));
        let fields: Vec<&str> = line.split(':').collect();
        let with = |field: usize, text: String| {
            let mut changed: Vec<String> = fields.iter().map(|f| (*f).to_owned()).collect();
            changed[field] = text;
            from_line(&changed.join(":"), &bases, &pair)
        };
        // Another pair: the factors are no longer the values'.
        let moved = format!("{},{}", relation.a + 1, relation.b);
        assert!(matches!(with(0, moved), Err(RelationTextError::Factors(_))));
        // A rational factor dropped, and one raised.
        let (first, rest) = fields[1].split_once(',').expect("two rational factors");
        assert_eq!(
            with(1, rest.to_owned()),
            Err(RelationTextError::Factors("rational"))
        );
        let name = first.split('^').next().expect("a prime");
        assert_eq!(
            with(1, format!("{name}^9,{rest}")),
            Err(RelationTextError::Factors("rational"))
        );
        // An algebraic ideal dropped: the norm is left with its prime.
        let (_, rest) = fields[2].split_once(',').expect("two algebraic ideals");
        assert_eq!(
            with(2, rest.to_owned()),
            Err(RelationTextError::Factors("algebraic"))
        );
        // The right prime under another root: it multiplies out and does
        // not divide.
        let ideal = bases.algebraic[relation.algebraic[0].0 as usize];
        let other = (ideal.root + 1) % ideal.prime;
        let renamed = fields[2].replacen(
            &format!("{}/{}", ideal.prime, ideal.root),
            &format!("{}/{}", ideal.prime, other),
            1,
        );
        assert_eq!(
            with(2, renamed),
            Err(RelationTextError::Ideal(ideal.prime, other))
        );
        // The special q's root, and the special q left off.
        let q = relation.special_q.as_ref().expect("a special q");
        let other = (q.root + 1) % q.prime;
        assert_eq!(
            with(3, format!("{}/{}", q.prime, other)),
            Err(RelationTextError::Ideal(q.prime, other))
        );
        assert_eq!(
            with(3, String::new()),
            Err(RelationTextError::Factors("algebraic"))
        );
    }

    #[test]
    fn a_malformed_line_is_refused_rather_than_guessed() {
        let (pair, bases, _) = collected();
        for (line, expected) in [
            ("1,2:3:5/1", RelationTextError::Fields),
            ("1:3:5/1:", RelationTextError::Fields),
            ("x,2:3:5/1:", RelationTextError::Number("a")),
            ("1,2:3:5:", RelationTextError::Root),
            ("1,2:3^x:5/1:", RelationTextError::Number("rational")),
        ] {
            assert_eq!(
                from_line(line, &bases, &pair).expect_err("refused"),
                expected,
                "line {line}"
            );
        }
    }
}
