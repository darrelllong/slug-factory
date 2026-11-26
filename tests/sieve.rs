//! End-to-end checks on the quadratic sieve.
//!
//! Unit tests inside `qs` check the parts; these check the composition, on
//! balanced semiprimes with known factors, the shape the sieve exists for.
//!
//! The 39-, 44- and 49-digit ladder is ignored because it is slow in debug
//! builds.

use factoring::{factor, quadratic_sieve};
use rump::BigUint;
/// Balanced semiprimes: `(n, smaller factor, larger factor)`.
const LADDER: &[(&str, &str, &str)] = &[
    ("7737210821380255499", "2587415111", "2990324509"),
    ("403731070084942565945717", "598258795657", "674843517581"),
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
];

/// The cases worth running only when asked.
const SLOW_LADDER: &[(&str, &str, &str)] = &[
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
        "1240687983764520264183160667015467642160781941321",
        "1030845663525871989798869",
        "1203563275923294105593509",
    ),
];

fn check_ladder(cases: &[(&str, &str, &str)]) {
    for (text, small, large) in cases {
        let n: BigUint = text.parse().expect("decimal digits");
        let divisor = quadratic_sieve(&n).unwrap_or_else(|| panic!("no factor found for {text}"));

        assert!(divisor > BigUint::one() && divisor < n, "{text}: improper");
        let (cofactor, remainder) = n.div_rem(&divisor);
        assert!(remainder.is_zero(), "{text}: {divisor} does not divide");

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
fn the_driver_reaches_the_same_answers() {
    // Through `factor` and its automatic policy; the answers must be the
    // primes.
    for (text, small, large) in LADDER {
        let n: BigUint = text.parse().expect("decimal digits");
        let result = factor(&n);
        assert!(result.recomposes(&n), "{text}: does not reconstruct");
        assert!(result.is_complete(), "{text}: left a composite");

        let mut found: Vec<String> = result
            .probable_prime_factors()
            .iter()
            .map(BigUint::to_string)
            .collect();
        found.sort();
        let mut expected = vec![(*small).to_string(), (*large).to_string()];
        expected.sort();
        assert_eq!(found, expected, "{text}: wrong factors");
    }
}

#[test]
#[ignore = "slow QS correctness ladder"]
fn the_larger_ladder() {
    check_ladder(SLOW_LADDER);
}

#[test]
fn the_sieve_agrees_with_the_driver_where_both_apply() {
    // Composites small enough for the driver's own route, rho or a sieve
    // by its policy: the sieve must return a proper divisor, and the
    // driver a complete factorization that multiplies back.
    for text in [
        "8051",
        "1000006000009",
        "147573952589676412927",
        "2535301200456458802993406410751",
    ] {
        let n: BigUint = text.parse().expect("decimal digits");
        let divisor = quadratic_sieve(&n).unwrap_or_else(|| panic!("no factor for {text}"));
        assert!(divisor > BigUint::one() && divisor < n, "{text}: improper");
        assert!(n.rem(&divisor).is_zero(), "{text}: does not divide");

        let via_driver = factor(&n);
        assert!(
            via_driver.recomposes(&n) && via_driver.is_complete(),
            "{text}"
        );
    }
}

#[test]
fn degenerate_inputs_are_refused_not_mishandled() {
    for small in [0u64, 1, 2, 3, 5, 97] {
        assert_eq!(
            quadratic_sieve(&BigUint::from_u64(small)),
            None,
            "n = {small} has no proper divisor"
        );
    }
    // Even inputs and perfect squares take shortcuts before the sieve.
    assert_eq!(
        quadratic_sieve(&BigUint::from_u64(1_000_000)),
        Some(BigUint::from_u64(2))
    );
    let p = BigUint::from_u64(1_000_003);
    assert_eq!(quadratic_sieve(&p.square()), Some(p));
}
