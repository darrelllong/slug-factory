//! Differential tests against oracles that share no code with the search.
//!
//! A defect in a Monte Carlo search can look right on any single case, so
//! every answer is checked against plain trial division to `√n` and against
//! `∏ factors = n`, over many inputs. `FACTOR_FUZZ_TRIALS` sets the trial
//! count for longer soak runs.

use entropy::rng::{Jsf64, Rng as Generator};
use factoring::{factor, factor_with_rng, pollard_rho, rng, FactorOptions};
use rump::BigUint;
/// How many random cases each fuzz test runs; `FACTOR_FUZZ_TRIALS` overrides
/// with a positive count, a zero or anything else being refused rather than
/// running the test over nothing.
fn trials(default: usize) -> usize {
    match std::env::var("FACTOR_FUZZ_TRIALS") {
        Ok(value) => match value.parse::<usize>() {
            Ok(count) if count > 0 => count,
            _ => panic!("FACTOR_FUZZ_TRIALS=`{value}` is not a positive count"),
        },
        Err(_) => default,
    }
}

/// In `[low, high)`, with modulo bias that test inputs can ignore.
fn below(generator: &mut Jsf64, low: u64, high: u64) -> u64 {
    low + generator.next_u64() % (high - low)
}

/// The oracle: factor by dividing out every candidate up to `√n`.
///
/// Shares no code with the implementation, so agreement is evidence.
fn oracle(mut n: u64) -> Vec<u64> {
    let mut factors = Vec::new();
    let mut divisor = 2u64;
    while divisor.saturating_mul(divisor) <= n {
        while n.is_multiple_of(divisor) {
            factors.push(divisor);
            n /= divisor;
        }
        divisor += 1;
    }
    if n > 1 {
        factors.push(n);
    }
    factors
}

/// Primality by the same exhaustive division, for checking rho's divisors.
fn oracle_is_prime(n: u64) -> bool {
    n > 1 && oracle(n).len() == 1
}

/// Factor through the crate and return the primes as `u64`, asserting the
/// result is complete and recomposes.
fn factored(n: u64) -> Vec<u64> {
    let value = BigUint::from_u64(n);
    let result = factor(&value);
    assert!(
        result.recomposes(&value),
        "factors of {n} do not multiply back"
    );
    assert!(
        result.is_complete(),
        "factorization of {n} left a composite"
    );
    result
        .probable_prime_factors()
        .iter()
        .map(|f| f.to_string().parse().expect("factors of a u64 fit u64"))
        .collect()
}

#[test]
fn agrees_with_trial_division_on_every_small_number() {
    for n in 1..20_000u64 {
        assert_eq!(factored(n), oracle(n), "disagreement at n = {n}");
    }
}

#[test]
fn agrees_with_trial_division_on_random_inputs() {
    // Up to 2^42: past what trial division alone settles, and still cheap
    // for the oracle.
    let mut generator = Jsf64::new(0x0dd_f00d);
    for _ in 0..trials(300) {
        let n = below(&mut generator, 2, 1 << 42);
        assert_eq!(factored(n), oracle(n), "disagreement at n = {n}");
    }
}

#[test]
fn agrees_on_random_semiprimes() {
    // Products of two primes near 2^24: the shape trial division handles
    // worst.
    let mut generator = Jsf64::new(0xbeef_cafe);
    let mut checked = 0;
    while checked < trials(60) {
        let p = below(&mut generator, 1 << 23, 1 << 24);
        let q = below(&mut generator, 1 << 23, 1 << 24);
        if !oracle_is_prime(p) || !oracle_is_prime(q) {
            continue;
        }
        let mut expected = [p, q];
        expected.sort_unstable();
        assert_eq!(factored(p * q), expected, "disagreement at {p} · {q}");
        checked += 1;
    }
}

#[test]
fn rho_returns_genuine_proper_divisors() {
    // Rho without the driver, checked with machine arithmetic.
    let mut generator = Jsf64::new(0x51de_51de);
    let mut source = rng::seeded_rng(0xf00d);
    let mut checked = 0;
    while checked < trials(200) {
        let n = below(&mut generator, 4, 1 << 40);
        if oracle_is_prime(n) {
            continue;
        }
        let divisor: u64 = pollard_rho(&BigUint::from_u64(n), &mut source)
            .unwrap_or_else(|| panic!("rho failed on the composite {n}"))
            .to_string()
            .parse()
            .expect("a divisor of a u64 fits u64");
        assert!(
            divisor > 1 && divisor < n,
            "{divisor} is not proper for {n}"
        );
        assert_eq!(n % divisor, 0, "{divisor} does not divide {n}");
        checked += 1;
    }
}

#[test]
fn the_seed_changes_the_search_but_not_the_answer() {
    let n: BigUint = "3436487150858257077344447".parse().expect("decimal digits");
    let reference = factor(&n);
    assert!(reference.is_complete() && reference.recomposes(&n));
    for seed in [1u64, 2, 3, 0xdead_beef, u64::MAX] {
        let result = factor_with_rng(&n, &FactorOptions::default(), &mut rng::seeded_rng(seed));
        assert_eq!(result, reference, "seed {seed} produced a different answer");
    }
}

#[test]
fn known_hard_shapes() {
    let cases: &[(&str, &[&str])] = &[
        // Carmichael: fools a naive Fermat test.
        ("561", &["3", "11", "17"]),
        // Carmichael with four prime factors.
        ("41041", &["7", "11", "13", "41"]),
        // A prime squared, for the perfect-power path.
        ("1000006000009", &["1000003", "1000003"]),
        // Small primes and a repeated mid-size one.
        ("1000004000004", &["2", "2", "3", "3", "166667", "166667"]),
        // 2^61 − 1, prime.
        ("2305843009213693951", &["2305843009213693951"]),
        // 2^67 − 1 (Cole, 1903).
        ("147573952589676412927", &["193707721", "761838257287"]),
        // 2^89 − 1, prime.
        (
            "618970019642690137449562111",
            &["618970019642690137449562111"],
        ),
        // 2^97 − 1: a five-digit factor beside a twenty-six-digit one.
        (
            "158456325028528675187087900671",
            &["11447", "13842607235828485645766393"],
        ),
        // 2^101 − 1: both factors far beyond trial division.
        (
            "2535301200456458802993406410751",
            &["7432339208719", "341117531003194129"],
        ),
        // 3^40 + 2: next to a perfect power, which root extraction must not
        // round into.
        ("12157665459056928803", &["1170408739", "10387538177"]),
        // 3^41, a prime power removed by trial division.
        ("36472996377170786403", &["3"; 41]),
    ];

    for (input, expected) in cases {
        let n: BigUint = input.parse().expect("decimal digits");
        let result = factor(&n);
        assert!(result.recomposes(&n), "{input} does not reconstruct");
        assert!(result.is_complete(), "{input} left a composite");
        let mut want: Vec<BigUint> = expected
            .iter()
            .map(|f| f.parse().expect("decimal digits"))
            .collect();
        want.sort();
        assert_eq!(
            result.probable_prime_factors(),
            want,
            "disagreement on {input}"
        );
    }
}
