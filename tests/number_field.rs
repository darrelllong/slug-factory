//! End-to-end checks on the number field sieve.
//!
//! Unit tests inside `gnfs` check each stage; these check the composition,
//! that the final congruence `u² ≡ v² (mod n)` is genuine and its gcd divides.
//! Cases are also factored by the quadratic sieve, a second route to the
//! same factors: the two share rump's arithmetic, the `GF(2)` null space
//! and the crate's own primitives, so their agreement is evidence against a
//! defect in either sieve's own stages, not in what they share.
//!
//! By default only the 19- and 24-digit cases run; the 29- through 49-digit
//! ladder is ignored as slow. These are correctness tests, not benchmarks.

use factoring::{number_field_sieve, quadratic_sieve};
use rump::BigUint;
/// Balanced semiprimes: `(n, smaller factor, larger factor)`.
const LADDER: &[(&str, &str, &str)] = &[
    ("7737210821380255499", "2587415111", "2990324509"),
    ("403731070084942565945717", "598258795657", "674843517581"),
];

/// Run only when asked; minutes each.
const SLOW_LADDER: &[(&str, &str, &str)] = &[
    (
        "49650422165633017980590555563",
        "193264221312719",
        "256904365579877",
    ),
    (
        "2653376516633118474876000170573281",
        "43120266817983937",
        "61534325096673313",
    ),
    (
        "171205007058259241210811892556914457147",
        "10192460275565906531",
        "16797220928953150537",
    ),
    (
        "16460086406462558636263720979084051803025449",
        "3874422894557420339399",
        "4248396949539193943951",
    ),
    (
        "4717667566900257571873864135051292273115474120443",
        "901699297777852930590461",
        "5231974316189969278917463",
    ),
];

/// Splits `n` and checks the divisor really divides, returning both parts.
fn split(n: &BigUint) -> (BigUint, BigUint) {
    let divisor = number_field_sieve(n).unwrap_or_else(|| panic!("no factor found for {n}"));
    assert!(divisor > BigUint::one(), "{n}: trivial divisor");
    assert!(divisor < *n, "{n}: improper divisor");
    let (cofactor, remainder) = n.div_rem(&divisor);
    assert!(remainder.is_zero(), "{n}: {divisor} does not divide");
    (divisor, cofactor)
}

fn check_ladder(cases: &[(&str, &str, &str)]) {
    for (text, small, large) in cases {
        let n: BigUint = text.parse().expect("decimal digits");
        let (divisor, cofactor) = split(&n);

        let mut found = [divisor.to_string(), cofactor.to_string()];
        found.sort();
        let mut expected = [(*small).to_string(), (*large).to_string()];
        expected.sort();
        assert_eq!(found, expected, "{text}: wrong factors");
    }
}

#[test]
fn the_sieve_splits_balanced_semiprimes() {
    check_ladder(LADDER);
}

#[test]
#[ignore = "slow GNFS correctness ladder"]
fn the_larger_ladder() {
    check_ladder(SLOW_LADDER);
}

fn check_sieves_agree(cases: &[(&str, &str, &str)]) {
    for (text, _, _) in cases {
        let n: BigUint = text.parse().expect("decimal digits");

        let by_field = number_field_sieve(&n).expect("nfs found no factor");
        let by_quadratic = quadratic_sieve(&n).expect("qs found no factor");

        let mut field_pair = [by_field.clone(), n.div_rem(&by_field).0];
        field_pair.sort();
        let mut quadratic_pair = [by_quadratic.clone(), n.div_rem(&by_quadratic).0];
        quadratic_pair.sort();

        assert_eq!(
            field_pair, quadratic_pair,
            "{text}: the two sieves disagree"
        );
    }
}

#[test]
fn the_two_sieves_agree() {
    check_sieves_agree(LADDER);
}

#[test]
#[ignore = "slow GNFS/QS cross-check ladder"]
fn the_two_sieves_agree_on_the_larger_ladder() {
    check_sieves_agree(SLOW_LADDER);
}

#[test]
fn a_composite_with_three_factors_still_splits() {
    // Not a semiprime: the sieve promises a proper divisor, not a prime one.
    let n: BigUint = "310031930420259935983407959"
        .parse()
        .expect("decimal digits");
    split(&n);
}

#[test]
fn degenerate_inputs_are_refused_not_mishandled() {
    // Even inputs and perfect squares take shortcuts before the sieve.
    assert_eq!(
        number_field_sieve(&BigUint::from_u64(1_000_000)),
        Some(BigUint::from_u64(2))
    );
    let p = BigUint::from_u64(1_000_003);
    assert_eq!(number_field_sieve(&p.square()), Some(p.clone()));

    // Primes are declined; tiny inputs must not yield a bogus divisor.
    assert_eq!(number_field_sieve(&p), None);
    for small in [0u64, 1, 3, 9, 999] {
        let n = BigUint::from_u64(small);
        let answer = number_field_sieve(&n);
        if let Some(divisor) = answer {
            assert!(n.rem(&divisor).is_zero(), "{small}: bogus divisor");
        }
    }
}

#[test]
fn the_sieve_splits_a_mersenne_composite_into_its_known_parts() {
    // Checked against the known factorization of 2^67 − 1.
    let n: BigUint = "147573952589676412927".parse().expect("decimal digits");
    let expected: BigUint = "193707721".parse().expect("decimal digits");
    let divisor = number_field_sieve(&n).expect("2^67 − 1 is composite");
    let cofactor = n.div_rem(&divisor).0;
    assert!(
        divisor == expected || cofactor == expected,
        "expected 193707721 as one part, got {divisor} · {cofactor}"
    );
}
