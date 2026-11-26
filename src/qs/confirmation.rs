//! Exact confirmation: the arithmetic that turns a report into a relation.
//!
//! A report is a position the sweep could not rule out. Confirmation must
//! never invent a smooth value: every recorded factor divides with the
//! recorded exponent, and a class that claims a prime which does not divide
//! refuses the candidate.
//!
//! Two implementations; [`ConfirmationOrder`] says which runs, and a test in
//! [`super::relation_sieve`] holds them to identical output.

use super::factor_base::FactorBase;
use super::polynomial_family::{Polynomial, Positions};
use super::relation::{QuadraticSieveStats, Relation};

/// Which way round confirmation walks the factor base and the reports.
///
/// Both do the same arithmetic on the same pairs and produce the same
/// relations in the same order; they differ in how often the factor base is
/// streamed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConfirmationOrder {
    /// One pass over the factor base per polynomial, testing each progression
    /// against every report that polynomial produced. The default: a
    /// polynomial yields many reports, so the base is streamed far less often.
    #[default]
    ProgressionOuter,
    /// One pass over the factor base per report. Compiled for tests only, as
    /// the oracle for [`ConfirmationOrder::ProgressionOuter`].
    #[cfg(test)]
    ReportOuter,
}

/// Confirms a whole polynomial's reports in one pass over the factor base.
///
/// The relations come out in ascending `x`, each with its factors ascending by
/// base index: reports arrive in ascending `x` because blocks are swept in
/// order, and progressions are walked in base order. Each is numbered
/// polynomial zero; the collector adds its unit's offset. A cap of one admits
/// no partials.
pub(super) fn confirm_progression_outer(
    polynomial: &Polynomial,
    base: &FactorBase,
    positions: &[Positions],
    reports: &super::relation_sieve::Reports,
    cap: u64,
    census: &mut QuadraticSieveStats,
) -> Vec<Relation> {
    /// One report, part-way through being divided down.
    struct Candidate<'a> {
        x: i64,
        magnitude: rump::BigUint,
        negative: bool,
        factors: Vec<(u32, u32)>,
        refused: bool,
        /// The base primes the sieve recorded hitting this position,
        /// ascending: every prime of the base at least a block long that
        /// divides the value, and no others.
        hints: &'a [u32],
    }

    let mut candidates: Vec<Candidate> = Vec::with_capacity(reports.positions.len());
    for (report, &x) in reports.positions.iter().enumerate() {
        let (magnitude, negative) = polynomial.evaluate(x);
        if magnitude.is_zero() {
            // g(x) = 0 would poison the product.
            continue;
        }
        candidates.push(Candidate {
            x,
            magnitude,
            negative,
            factors: Vec::new(),
            refused: false,
            hints: reports.hints.get(report).map_or(&[][..], Vec::as_slice),
        });
    }

    // Preserve candidates in report order; only this index list shrinks as
    // exact division settles them. The scan visits sum_j L_j slots, where
    // L_j is the number still unsettled before small-base prime j. Retaining
    // their indices costs O(L_j) too. The temporary vector has capacity for
    // the initial P candidates, one usize index each.
    let mut active: Vec<usize> = (0..candidates.len()).collect();
    for (index, progression) in base.primes.iter().enumerate() {
        if active.is_empty() {
            break;
        }
        if progression.modulus >= super::relation_sieve::BLOCK as u64 {
            // Its hits are in the candidates' own lists.
            break;
        }
        let prime = progression.modulus;
        let offsets = positions[index].offsets();
        active.retain(|&at| {
            let candidate = &mut candidates[at];
            let residue = candidate.x.rem_euclid(prime as i64) as u64;
            if !offsets.contains(&residue) {
                return true;
            }
            let exponent = crate::divide_out(&mut candidate.magnitude, prime);
            if exponent == 0 {
                // The class claimed a prime that does not divide: refuse the
                // candidate rather than record a zero exponent.
                candidate.refused = true;
                candidate.factors.clear();
                return false;
            }
            candidate.factors.push((index as u32, exponent));
            // Fully factored candidates need no later small-base visit.
            !candidate.magnitude.is_one()
        });
    }
    drop(active);

    // The primes the sieve named, in ascending order after the smaller ones.
    for candidate in candidates.iter_mut() {
        if candidate.refused {
            continue;
        }
        for &index in candidate.hints {
            if candidate.magnitude.is_one() {
                break;
            }
            let prime = base.primes[index as usize].modulus;
            let exponent = crate::divide_out(&mut candidate.magnitude, prime);
            if exponent == 0 {
                // A recorded hit that does not divide: refuse the candidate,
                // as a root class that does not divide is refused.
                candidate.refused = true;
                candidate.factors.clear();
                break;
            }
            candidate.factors.push((index, exponent));
        }
    }

    let mut found = Vec::new();
    for candidate in candidates {
        // A refused candidate's part-divided magnitude could pass for a
        // large prime; it is not a relation.
        if candidate.refused {
            continue;
        }
        let Some(large_prime) = leftover(&candidate.magnitude, cap) else {
            continue;
        };
        if large_prime == 1 {
            census.confirmed += 1;
        } else {
            census.partials += 1;
        }
        found.push(Relation {
            x: candidate.x,
            polynomial: 0,
            negative: candidate.negative,
            factors: with_leading(candidate.factors, &polynomial.a_factors),
            large_prime,
        });
    }
    found
}

/// What a report is once the base has been divided out of it: `Some(1)` when
/// nothing is left, `Some(q)` when what is left is a prime `q` no larger than
/// `cap`, and `None` otherwise.
///
/// Primality is tested exactly rather than inferred from the leftover being
/// below the base bound squared: that inference assumes every base prime
/// claimed its positions, and the square root trusts what is recorded here.
fn leftover(magnitude: &rump::BigUint, cap: u64) -> Option<u64> {
    if magnitude.is_one() {
        return Some(1);
    }
    let value = magnitude.to_u64()?;
    (value <= cap && rump::number_theory::is_prime_u64(value)).then_some(value)
}

/// Confirms one candidate by division, walking the whole base for it: the
/// report-outer oracle's arithmetic.
///
/// `p` divides `g(x)` exactly when `x` lies in one of the classes this
/// polynomial's [`Positions`] names, so divisibility is a machine-word test
/// rather than a multiprecision remainder.
#[cfg(test)]
pub(super) fn examine(
    polynomial: &Polynomial,
    base: &FactorBase,
    positions: &[Positions],
    x: i64,
    cap: u64,
) -> Option<Relation> {
    let (mut magnitude, negative) = polynomial.evaluate(x);
    if magnitude.is_zero() {
        // g(x) = 0 would poison the product.
        return None;
    }

    let mut factors = Vec::new();
    for (index, progression) in base.primes.iter().enumerate() {
        let prime = progression.modulus;
        let residue = x.rem_euclid(prime as i64) as u64;
        if !positions[index].offsets().contains(&residue) {
            continue;
        }

        let exponent = crate::divide_out(&mut magnitude, prime);
        if exponent == 0 {
            // The class said `p` divides and it does not, so `positions` and
            // `polynomial` describe different polynomials. Refuse rather than
            // record a factor `extract` would read as true.
            return None;
        }
        factors.push((index as u32, exponent));

        if magnitude.is_one() {
            break; // fully factored
        }
    }

    let large_prime = leftover(&magnitude, cap)?;
    Some(Relation {
        x,
        polynomial: 0,
        negative,
        factors: with_leading(factors, &polynomial.a_factors),
        large_prime,
    })
}

/// The factors of `a·g(x)` from those of `g(x)`: each prime of `a` once more.
fn with_leading(mut factors: Vec<(u32, u32)>, a_factors: &[u32]) -> Vec<(u32, u32)> {
    debug_assert!(a_factors.windows(2).all(|pair| pair[0] < pair[1]));
    debug_assert!(factors.windows(2).all(|pair| pair[0].0 < pair[1].0));
    // Both lists are ascending and unique. Count absent primes before growing
    // the vector, and increment the exponents already present in place.
    let mut missing = 0;
    for &prime in a_factors {
        match factors.binary_search_by_key(&prime, |&(index, _)| index) {
            Ok(at) => factors[at].1 += 1,
            Err(_) => missing += 1,
        }
    }
    if missing == 0 {
        return factors;
    }

    // Merge backward into the enlarged vector, moving each old entry at
    // most once.
    // `write - read` is the number of missing primes still to insert; when
    // it reaches zero, the untouched prefix is already in its final place.
    let mut read = factors.len();
    factors.resize(read + missing, (0, 0));
    let mut write = factors.len();
    let mut leading = a_factors.len();
    while write > read {
        let prime = a_factors[leading - 1];
        write -= 1;
        if read > 0 && factors[read - 1].0 >= prime {
            read -= 1;
            factors[write] = factors[read];
            if factors[read].0 == prime {
                leading -= 1; // its exponent was incremented above
            }
        } else {
            factors[write] = (prime, 1);
            leading -= 1;
        }
    }
    factors
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qs::factor_base::{self, FactorBaseBuild};
    use crate::qs::polynomial_family;
    use rump::BigUint;

    /// The product a*g adds one to each exponent named by a, including
    /// primes absent from g. Every pair of supports over these six indices
    /// covers empty, overlapping and interleaved lists.
    #[test]
    fn leading_primes_add_once_to_each_exponent() {
        let indices = [0, 1, 7, 63, 1023, u32::MAX];
        for support in 0..1u32 << indices.len() {
            for leading in 0..1u32 << indices.len() {
                let mut factors = Vec::new();
                let mut a_factors = Vec::new();
                let mut expected = Vec::new();
                for (at, &index) in indices.iter().enumerate() {
                    let exponent = if support & (1 << at) != 0 {
                        at as u32 + 1
                    } else {
                        0
                    };
                    let extra = u32::from(leading & (1 << at) != 0);
                    if exponent != 0 {
                        factors.push((index, exponent));
                    }
                    if extra != 0 {
                        a_factors.push(index);
                    }
                    if exponent + extra != 0 {
                        expected.push((index, exponent + extra));
                    }
                }
                assert_eq!(with_leading(factors, &a_factors), expected);
            }
        }
    }

    /// A base and the classical polynomial for it, for testing `examine`.
    fn setup(text: &str, bound: u64) -> (Box<factor_base::FactorBase>, Polynomial) {
        let n: BigUint = text.parse().expect("decimal digits");
        let multiplier = factor_base::choose_multiplier(&n, bound);
        let kn = n.mul(&BigUint::from_u64(multiplier));
        let shift = crate::qs::ceil_sqrt(&kn);
        let FactorBaseBuild::Base(base) = factor_base::build(&n, multiplier, bound) else {
            panic!("no small factor expected");
        };
        let polynomial = polynomial_family::first(&kn, &shift);
        (base, polynomial)
    }

    #[test]
    fn a_root_class_that_does_not_divide_refuses_the_candidate() {
        // `positions` and `polynomial` reach `examine` unpaired, so a class may
        // name a prime that does not divide; the candidate must be refused.
        // The corrupt base adds one progression whose root puts `x` in its
        // class (with `a = 1`, `t = x + b`) while the prime does not divide
        // `g(x)`. The honest primes still factor the value fully, so the
        // relation would look complete while being described wrongly.
        let (honest, polynomial) = setup("2301253", 1_500);
        let (honest, polynomial) = (&honest, &polynomial);
        assert!(polynomial.a.is_one(), "the classical polynomial has a = 1");

        let positions = polynomial.positions(honest);
        let x = (-5_000i64..5_000)
            .find(|&x| examine(polynomial, honest, &positions, x, 1).is_some())
            .expect("some position in the interval is smooth");

        // A prime above the base bound that does not divide g(x).
        let (magnitude, _) = polynomial.evaluate(x);
        let liar = [1_531u64, 1_543, 1_549, 1_553, 1_559, 1_567]
            .into_iter()
            .find(|&p| magnitude.rem_u64(p) != 0)
            .expect("some prime above the bound does not divide");

        let mut corrupt = factor_base::FactorBase {
            primes: honest.primes.clone(),
            powers: honest.powers.clone(),
        };
        let b = polynomial.b.rem_u64(liar);
        let mut roots = [0u64; factor_base::ROOT_LIMIT];
        roots[0] = (x.rem_euclid(liar as i64) as u64 + b) % liar;
        // First, not last: `examine` stops once the magnitude reaches one, so
        // a liar after the honest primes would never be consulted.
        corrupt.primes.insert(
            0,
            factor_base::Progression {
                modulus: liar,
                log: 11,
                roots,
                root_count: 1,
            },
        );
        let liar_index = 0;
        let corrupt_positions = polynomial.positions(&corrupt);
        let claimed = &corrupt_positions[liar_index];
        assert!(
            claimed
                .offsets()
                .contains(&(x.rem_euclid(liar as i64) as u64)),
            "the corrupt class must actually claim x, or the test proves nothing"
        );

        let outcome = examine(polynomial, &corrupt, &corrupt_positions, x, 1);
        assert!(
            outcome.is_none(),
            "a class naming a prime that does not divide must refuse the \
             candidate, not record an exponent of zero: {:?}",
            outcome.map(|relation| relation.factors)
        );

        // The progression-outer traversal must also retire a refused report,
        // not let its partly divided residue become a full or partial relation.
        let reports = super::super::relation_sieve::Reports {
            positions: vec![x],
            hints: Vec::new(),
        };
        let mut census = QuadraticSieveStats::default();
        assert!(confirm_progression_outer(
            polynomial,
            &corrupt,
            &corrupt_positions,
            &reports,
            u64::MAX,
            &mut census,
        )
        .is_empty());
        assert_eq!(census, QuadraticSieveStats::default());
    }
}
