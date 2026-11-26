//! Choosing which special `q` to sieve, and in what order.
//!
//! A special `q` is an algebraic prime ideal whose lattice every relation
//! found on it lies in, so each such relation's norm carries `q`. This
//! module decides which ideals are eligible.
//!
//! The lattice sieve is Pollard's (J. M. Pollard, *The lattice sieve*, LNM
//! 1554, Springer, 1993, pp. 43–49); the special-`q` idea comes from Davis
//! and Holdridge (*Factorization using the quadratic sieve algorithm*,
//! CRYPTO '83, Plenum, 1984, 103–113).

use rump::polynomial::PolyZ;
use rump::BigUint;

use super::factor_bases::{AlgebraicPrime, Bases};

/// Special-`q` candidates: the prime ideals above the algebraic base, taken in
/// ascending order of prime from `lower`.
///
/// The units: `lower` is exclusive, the first ideal taken lying above a
/// prime past it; `wanted` counts ideals, and a prime's ideals are taken
/// whole, so the count returned passes `wanted` by at most the degree less
/// one; `wanted` of zero takes nothing and advances into no prime.
///
/// `lower` may sit inside the factor base. On the lattice of `q` the norm
/// carries `q`, but the reduced basis has entries near `√q`, so the norms
/// grow with `q` and yield per lattice falls; smaller `q` are worth more. An
/// in-base `q` already has a column, so its relations add none. The cost is
/// overlap: a pair divisible by two in-base primes is found on both lattices,
/// so collection treats its output as a set (see
/// [`super::relation_collection`]). The expected number of in-base divisors
/// in `[lower, ceiling]` is `Σ 1/p` over the band, a difference of two
/// `ln ln`s by Mertens' theorem (Hardy & Wright, *An Introduction to the
/// Theory of Numbers*, 6th ed., Theorem 427), so a modest reach below the
/// ceiling duplicates little.
///
/// Primes dividing the discriminant are skipped, a conservative exclusion of
/// every prime with a repeated root, and so is any ideal carrying a quadratic
/// character
/// ([`Bases::is_character`]), whose lattice the character empties; this is a
/// backstop, as `CONFIG.bases.character_window` keeps characters
/// out of this band.
///
/// Inside the base the ideals are read off the base; above it the primes are
/// enumerated and their roots found.
#[must_use]
pub fn special_qs(f: &PolyZ, bases: &Bases, lower: u64, wanted: usize) -> Vec<AlgebraicPrime> {
    special_qs_below(f, bases, lower, u64::MAX, wanted)
}

/// [`special_qs`] of the primes below `below`, exclusive: a range's end
/// stops the supply, so nothing past it is found.
#[must_use]
pub fn special_qs_below(
    f: &PolyZ,
    bases: &Bases,
    lower: u64,
    below: u64,
    wanted: usize,
) -> Vec<AlgebraicPrime> {
    let mut found = Vec::new();
    if wanted == 0 || below <= lower.saturating_add(1) {
        return found;
    }
    let discriminant = f.discriminant().magnitude().clone();
    let ceiling = bases.algebraic.last().map_or(0, |entry| entry.prime);
    if lower < ceiling {
        from_the_base(f, bases, &discriminant, lower, below, wanted, &mut found);
    }
    if found.len() < wanted {
        let lower = lower.max(ceiling);
        by_root_finding(f, bases, &discriminant, lower, below, wanted, &mut found);
    }
    found
}

/// The special `q` the base already holds, from the first prime past
/// `lower`: exactly what [`by_root_finding`] returns there, without finding a
/// root again. Ramified primes, character ideals, and the projective root
/// are dropped, as there. Whole primes.
///
/// Panics if the base was not built from `f`, as far as the first prime
/// taken shows it: `f` is evaluated at each of that prime's roots. A sanity
/// check of the base's provenance, which two polynomials sharing those
/// roots would pass; that a `Bases` is built from the pair it is used with
/// is its builder's invariant, not shown here.
fn from_the_base(
    f: &PolyZ,
    bases: &Bases,
    discriminant: &BigUint,
    lower: u64,
    below: u64,
    wanted: usize,
    found: &mut Vec<AlgebraicPrime>,
) {
    let entries = &bases.algebraic;
    let mut start = entries.partition_point(|entry| entry.prime <= lower);
    let mut checked = false;
    while start < entries.len() {
        let prime = entries[start].prime;
        if prime >= below {
            return;
        }
        let end = start + entries[start..].partition_point(|entry| entry.prime == prime);
        if discriminant.rem_u64(prime) != 0 {
            for entry in &entries[start..end] {
                if entry.root == prime || bases.is_character(prime, entry.root) {
                    continue;
                }
                if !checked {
                    for entry in &entries[start..end] {
                        assert!(
                            entry.root == prime
                                || f
                                    .evaluate(&rump::BigInt::from_biguint(BigUint::from_u64(
                                        entry.root
                                    )))
                                    .rem_euclid(&BigUint::from_u64(prime))
                                    .is_zero(),
                            "the bases were not built from this polynomial: ({prime}, {}) is no root",
                            entry.root
                        );
                    }
                    checked = true;
                }
                found.push(*entry);
            }
        }
        start = end;
        if found.len() >= wanted {
            return;
        }
    }
}

/// Special `q` past `lower` by enumerating primes and finding the roots of
/// `f` modulo each: the whole supply above the base, and the oracle that
/// [`from_the_base`] is tested against inside it.
///
/// The primes come from rump's `primes_past`, which sieves only a window past
/// the cursor, so a batch's cost does not grow with the cursor.
fn by_root_finding(
    f: &PolyZ,
    bases: &Bases,
    discriminant: &BigUint,
    lower: u64,
    below: u64,
    wanted: usize,
    found: &mut Vec<AlgebraicPrime>,
) {
    for prime in rump::number_theory::primes_past(lower).take_while(|&prime| prime < below) {
        // A prime dividing the discriminant is skipped, whether or not it
        // has a repeated root. Every special q is affine by enumeration:
        // `roots_mod_u64` returns affine roots only, so `lattice_geometry::build`,
        // which relies on this unchecked, never sees `root == q`.
        if discriminant.rem_u64(prime) == 0 {
            continue;
        }
        // The prime's own stream, as the bases seed theirs; rump sorts the
        // roots, so the stream cannot change them.
        let mut generator = crate::rng::seeded_rng(super::factor_bases::ROOT_SEED ^ prime);
        for root in f.roots_mod_u64(prime, &mut generator) {
            // Per ideal, not per prime: a character on (p, s) is fatal
            // only to the lattice of (p, s). The others above p are fine.
            if bases.is_character(prime, root) {
                continue;
            }
            found.push(AlgebraicPrime { prime, root });
        }
        // Whole primes, even if that overshoots `wanted`: the caller resumes
        // past the last prime returned, so a split prime would lose its
        // remaining ideals.
        if found.len() >= wanted {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gnfs::factor_bases;
    use crate::gnfs::polynomial_selection::selected_pair as setup;

    /// The base supplies exactly the ideals root finding returns, in the same
    /// order, inside the base and across its ceiling.
    #[test]
    fn the_base_supplies_the_ideals_root_finding_finds() {
        for number in ["7737210821380255499", "49650422165633017980590555563"] {
            let pair = setup(number);
            let bases = factor_bases::build(&pair, 2_000, 4_000, 8, crate::Parallelism::Available);
            let f = pair.algebraic();
            let discriminant = f.discriminant().magnitude().clone();
            let ceiling = bases.algebraic.last().expect("a base").prime;
            for lower in [0, 500, 1_999, 2_003, ceiling - 50, ceiling] {
                for wanted in [1, 7, 64, 600] {
                    let mut found = Vec::new();
                    by_root_finding(
                        f,
                        &bases,
                        &discriminant,
                        lower,
                        u64::MAX,
                        wanted,
                        &mut found,
                    );
                    assert_eq!(
                        special_qs(f, &bases, lower, wanted),
                        found,
                        "{number}: lower {lower}, wanted {wanted}"
                    );
                }
            }
        }
    }

    /// A range's end stops the supply where the unbounded one would be cut,
    /// inside the base, across its top and above it, and an empty range
    /// finds nothing.
    #[test]
    fn a_bounded_supply_is_the_unbounded_one_cut_at_its_end() {
        let pair = setup("2653376516633118474876000170573281");
        let bases = factor_bases::build(&pair, 2_000, 4_000, 16, crate::Parallelism::Available);
        let f = pair.algebraic();
        let top = bases.algebraic.last().expect("a base").prime;
        for (lower, below) in [
            (5, 14),
            (100, 101),
            (500, 2_000),
            (top - 50, top + 200),
            (top, top + 500),
        ] {
            let cut: Vec<AlgebraicPrime> = special_qs(f, &bases, lower, 4_000)
                .into_iter()
                .filter(|q| q.prime < below)
                .collect();
            assert_eq!(special_qs_below(f, &bases, lower, below, usize::MAX), cut);
        }
        assert!(special_qs_below(f, &bases, top + 100, top + 100, 8).is_empty());
    }
}
