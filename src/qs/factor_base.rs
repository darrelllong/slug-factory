//! The factor base, the multiplier, and the residues the sieve steps through.
//!
//! Pomerance's observation that turns Kraitchik's polynomial into a sieve
//! (*A Tale of Two Sieves*, Notices AMS 43 (1996), 1473–1485): if `kn` is a
//! nonzero square modulo `p`, then `p` divides `Q(x)` exactly when `x` lies in
//! one of two residue classes, and if it is not, `p` never divides `Q(x)`. So
//! the factor base is the half of the primes below a bound for which `kn` is a
//! quadratic residue, and each contributes two arithmetic progressions.
//!
//! Prime powers are sieved too, or a value divisible by `p³` would be credited
//! only `log p`. Each power is its own progression carrying `log p`, so such a
//! value accumulates `3 log p`.
//!
//! Moduli and roots are machine words; the multiprecision work is reducing
//! `kn` per prime.

use crate::log2_round;
use rump::modular::mod_sqrt_prime_power;
use rump::BigUint;
/// One arithmetic progression for the sieve to walk: a modulus, the log it
/// contributes at each hit, and the square roots of `kn` modulo that modulus.
///
/// A base prime and each of its powers is a separate entry carrying the base
/// prime's `log`, so multiplicity accumulates.
///
/// The roots are of `kn`, not positions in `x`, which is what makes a new
/// polynomial cheap. With `Q(x) = (ax + b)² − kn`, the modulus divides `Q(x)`
/// exactly when `ax + b ≡ ±t`, so the positions are `x ≡ a⁻¹(±t − b)`. The
/// roots are computed once per run; each polynomial costs one modular inverse
/// per progression rather than a square root per prime.
#[derive(Clone, Debug)]
pub struct Progression {
    /// The modulus: a factor base prime or one of its powers.
    pub modulus: u64,
    /// `log₂` of the underlying prime, rounded to nearest.
    pub log: u8,
    /// `t` with `t² ≡ kn (mod modulus)`, ascending.
    ///
    /// Up to four: an odd prime power has two roots, or one; `2^e` has one,
    /// two, then four as `e` passes 1, 2, 3. See [`ROOT_LIMIT`].
    pub roots: [u64; ROOT_LIMIT],
    /// How many of `roots` are live.
    pub root_count: u8,
}

// A precomputed reciprocal per progression is not used: it widens this struct,
// which the sieve streams once per block, by more than it saves in division.

/// The most square roots any modulus in a factor base can have.
///
/// Four, from `2^e` with `e ≥ 3`. Odd prime powers give at most two, and a
/// prime dividing `kn` gives one: such a prime divides the squarefree
/// multiplier and not `n`, so its valuation is one.
pub const ROOT_LIMIT: usize = 4;

impl Progression {
    /// The live roots.
    pub fn roots(&self) -> &[u64] {
        &self.roots[..self.root_count as usize]
    }
}

/// The factor base for one run of the sieve.
///
/// Primes and powers are kept apart because the sieve walks both, while
/// confirmation walks only the primes and uses their root classes as the
/// divisibility test.
#[derive(Clone, Debug)]
pub struct FactorBase {
    /// One entry per factor base prime, ascending. These are the matrix
    /// columns, after the sign column.
    pub primes: Vec<Progression>,
    /// Prime powers above the first, which the sieve walks and trial division
    /// ignores.
    pub powers: Vec<Progression>,
}

impl FactorBase {
    /// Every progression the sieve should walk.
    pub fn progressions(&self) -> impl Iterator<Item = &Progression> {
        self.primes.iter().chain(self.powers.iter())
    }
}

/// What building a factor base produced.
pub enum FactorBaseBuild {
    /// A usable factor base.
    Base(Box<FactorBase>),
    /// A proper factor of `n`, stumbled on because a factor base prime
    /// divided it. Free, and worth taking.
    Factor(BigUint),
    /// `n` is a base prime itself: prime, with no proper divisor.
    Prime,
}

/// Multipliers considered.
///
/// Odd and squarefree: an even `k` would make `kn` even and lose the two-adic
/// gain that the scoring rewards. The list was set by hand; not measured.
const MULTIPLIERS: [u64; 16] = [1, 3, 5, 7, 11, 13, 15, 17, 19, 21, 23, 29, 31, 33, 35, 37];

/// Chooses the Knuth–Schroeppel multiplier for `n`.
///
/// A multiplier is worth its cost when `kn` is a quadratic residue modulo
/// more small primes than `n` is, since each such prime joins the base and
/// makes `Q` values likelier to be smooth. The score adds `2·log(p)/p` for
/// each odd prime that enters the base (half that for a prime dividing `k`)
/// and subtracts `½ log k`, the cost of inflating every `Q` by `√k` (Knuth and
/// Schroeppel, as presented in Silverman, *The multiple polynomial quadratic
/// sieve*, Math. Comp. 48 (1987) 329–339). The odd primes are those below the
/// factor base's `bound`, the base the sieve will use, as in Silverman's
/// definition: a truncated sum leaves out terms whose signs differ between
/// multipliers.
///
/// The two-adic term dominates: `kn ≡ 1 (mod 8)` makes `8 | Q(x)` at every
/// odd `x + s`.
#[must_use]
pub fn choose_multiplier(n: &BigUint, bound: u64) -> u64 {
    let mut scores = MULTIPLIERS.map(|k| {
        let kn = n.mul(&BigUint::from_u64(k));

        // Two's contribution, read off kn mod 8: for odd t, t² ≡ 1 (mod 8),
        // so Q = t² − kn ≡ 1 − kn, and the guaranteed power of two follows.
        let mut score = match kn.low_u128() & 7 {
            1 => 2.0 * std::f64::consts::LN_2,
            5 => std::f64::consts::LN_2,
            _ => 0.5 * std::f64::consts::LN_2,
        };
        score -= 0.5 * (k as f64).ln();
        score
    });

    // Stream the primes into the scores: n mod p and log(p)/p are shared by
    // all multipliers. For P odd primes and M multipliers this computes P
    // weights instead of M*P, keeping M scores instead of P residue pairs.
    // Each score still adds its terms in ascending prime order, so the
    // floating-point sum and the first-best tie rule are unchanged.
    for p in rump::number_theory::primes_below(bound)
        .into_iter()
        .filter(|&p| p != 2)
    {
        let n_mod_p = n.rem_u64(p);
        let weight = (p as f64).ln() / (p as f64);
        for (&k, score) in MULTIPLIERS.iter().zip(&mut scores) {
            // A prime dividing kn has the one root t ≡ 0 of t² ≡ kn;
            // otherwise two where kn is a square mod p, and none where it is
            // not.
            let kn_mod_p = ((u128::from(k % p) * u128::from(n_mod_p)) % u128::from(p)) as u64;
            let roots = match rump::number_theory::jacobi_u64(kn_mod_p, p) {
                Some(0) => 1.0,
                Some(1) => 2.0,
                _ => 0.0,
            };
            *score += roots * weight;
        }
    }

    let mut best = 1u64;
    let mut best_score = f64::NEG_INFINITY;
    for (&k, score) in MULTIPLIERS.iter().zip(scores) {
        if score > best_score {
            best_score = score;
            best = k;
        }
    }
    best
}

/// Builds the factor base for `kn` with primes below `bound`.
///
/// Independent of the polynomial: every polynomial translates the stored
/// roots into its own positions (see [`Progression`]). Returns
/// [`FactorBaseBuild::Factor`] if a base prime below `n` divides it, and
/// [`FactorBaseBuild::Prime`] if `n` is a base prime itself.
#[must_use]
pub fn build(n: &BigUint, multiplier: u64, bound: u64) -> FactorBaseBuild {
    let kn = n.mul(&BigUint::from_u64(multiplier));
    let mut primes = Vec::new();
    let mut powers = Vec::new();

    for prime in rump::number_theory::primes_below(bound) {
        let modulus = BigUint::from_u64(prime);

        // A base prime dividing n is a factor for free, where it is not n;
        // one dividing only kn divides the multiplier and gets a single
        // root below.
        if n.rem(&modulus).is_zero() {
            return if modulus < *n {
                FactorBaseBuild::Factor(modulus)
            } else {
                FactorBaseBuild::Prime
            };
        }

        // One entry per power of the prime up to the bound, each carrying
        // every square root of kn modulo it, dyadic case included.
        let mut power = prime;
        let mut exponent = 1u32;
        let mut lifted: Option<Progression> = None;
        loop {
            let entry = if let Some(source) = &lifted {
                let mut entry = source.clone();
                entry.modulus = power;
                for root in &mut entry.roots[..entry.root_count as usize] {
                    *root %= power;
                }
                entry.roots[..entry.root_count as usize].sort_unstable();
                Some(entry)
            } else {
                let roots = mod_sqrt_prime_power(&kn, &modulus, exponent);
                if roots.is_empty() {
                    // A non-residue at a higher power leaves the lower
                    // powers in the base, notably in the dyadic case.
                    break;
                }
                progression(power, prime, &roots)
            };
            if let Some(entry) = entry {
                if exponent == 1 {
                    // Two roots at an odd prime certify that kn is a unit.
                    // Their unique lifts project bijectively to every lower
                    // power. This is false for dyadic or non-unit roots.
                    if prime != 2 && entry.root_count == 2 {
                        lifted = highest_unit_power_roots(&kn, &modulus, bound);
                    }
                    primes.push(entry);
                } else {
                    powers.push(entry);
                }
            }
            let Some(next) = power.checked_mul(prime) else {
                break;
            };
            if next > bound {
                break;
            }
            power = next;
            exponent += 1;
        }
    }

    FactorBaseBuild::Base(Box::new(FactorBase { primes, powers }))
}

/// Roots at the highest admitted power of an odd prime for which `kn` has
/// two roots modulo the prime. The caller establishes that unit precondition.
///
/// For a highest exponent L >= 3, solve at that power after the prime
/// admission check. Only word roots survive on the stack; the caller obtains
/// lower powers by word reductions and sorting. Finding the highest power
/// costs O(L) checked word products. L <= 2 uses the direct per-power path.
fn highest_unit_power_roots(kn: &BigUint, prime: &BigUint, bound: u64) -> Option<Progression> {
    let prime_word = prime.to_u64()?;
    let mut power = prime_word
        .checked_mul(prime_word)?
        .checked_mul(prime_word)?;
    if power > bound {
        return None;
    }
    let mut exponent = 3u32;
    while let Some(next) = power.checked_mul(prime_word).filter(|&next| next <= bound) {
        power = next;
        exponent += 1;
    }
    let roots = mod_sqrt_prime_power(kn, prime, exponent);
    // A failure to obtain the expected pair keeps the ordinary per-power
    // path; it must not remove already-admitted lower progressions.
    progression(power, prime_word, &roots).filter(|entry| entry.root_count == 2)
}

/// One progression, or `None` when the roots do not fit.
///
/// They always do for a factor base (see [`ROOT_LIMIT`]). Declining the entry
/// rather than truncating the roots keeps a residue class from being sieved
/// short without notice.
fn progression(modulus: u64, prime: u64, roots: &[BigUint]) -> Option<Progression> {
    if roots.len() > ROOT_LIMIT {
        return None;
    }
    let mut stored = [0u64; ROOT_LIMIT];
    for (slot, root) in stored.iter_mut().zip(roots) {
        *slot = root.to_u64()?;
    }
    Some(Progression {
        modulus,
        log: log2_round(prime),
        roots: stored,
        root_count: roots.len() as u8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The score as documented, by brute force: roots of `t² ≡ kn` counted
    /// mod each odd prime, a log a root.
    fn documented_score(n: &BigUint, k: u64, bound: u64) -> f64 {
        let kn = n.mul(&BigUint::from_u64(k));
        let mut score = match kn.low_u128() & 7 {
            1 => 2.0 * std::f64::consts::LN_2,
            5 => std::f64::consts::LN_2,
            _ => 0.5 * std::f64::consts::LN_2,
        } - 0.5 * (k as f64).ln();
        for p in rump::number_theory::primes_below(bound).into_iter().skip(1) {
            let residue = kn.rem(&BigUint::from_u64(p)).to_u64().expect("small");
            let roots = (0..p).filter(|&t| t * t % p == residue).count();
            score += roots as f64 * (p as f64).ln() / p as f64;
        }
        score
    }

    #[test]
    fn the_multiplier_is_the_documented_scores_best() {
        for text in ["1040279", "49650422165633017980590555563"] {
            let n: BigUint = text.parse().expect("digits");
            let bound = super::super::Parameters::for_digits(n.digit_count(10)).bound;
            let best = MULTIPLIERS
                .iter()
                .copied()
                .max_by(|&a, &b| {
                    documented_score(&n, a, bound).total_cmp(&documented_score(&n, b, bound))
                })
                .expect("multipliers");
            assert_eq!(choose_multiplier(&n, bound), best, "{text} below {bound}");
        }
    }

    #[test]
    fn multiplier_scores_cover_small_bounds_and_dividing_primes() {
        for value in [1, 3, 15, 101, 255, 1_040_279] {
            let n = BigUint::from_u64(value);
            for bound in [2, 3, 5, 17, 64] {
                let mut best = 1;
                let mut best_score = f64::NEG_INFINITY;
                for k in MULTIPLIERS {
                    // Count actual roots rather than use Jacobi symbols;
                    // a prime dividing k*n contributes one, not two.
                    let score = documented_score(&n, k, bound);
                    if score > best_score {
                        best = k;
                        best_score = score;
                    }
                }
                assert_eq!(choose_multiplier(&n, bound), best, "{value} below {bound}");
            }
        }
    }

    #[test]
    fn every_root_really_is_a_root() {
        // Each stored `t` satisfies t² ≡ kn modulo its own modulus, prime
        // powers included. That the positions derived from them are right is
        // `polynomial_family::tests::the_positions_are_exactly_where_the_modulus_divides`.
        let n: BigUint = "2653376516633118474876000170573281"
            .parse()
            .expect("digits");
        let FactorBaseBuild::Base(base) = build(&n, 1, 2_000) else {
            panic!("no factor should turn up here");
        };

        for progression in base.progressions() {
            let modulus = BigUint::from_u64(progression.modulus);
            let residue = n.rem(&modulus);
            for &root in progression.roots() {
                assert!(root < progression.modulus, "root outside its modulus");
                let squared = BigUint::from_u64(root).square().rem(&modulus);
                assert_eq!(
                    squared, residue,
                    "modulus {} stores {root}, whose square is not kn",
                    progression.modulus
                );
            }
        }
    }

    #[test]
    fn roots_cover_every_square_root() {
        // The converse: every square root of kn modulo the modulus is stored.
        // A missed one is a residue class the sieve never walks.
        let n: BigUint = "49650422165633017980590555563".parse().expect("digits");
        let FactorBaseBuild::Base(base) = build(&n, 1, 500) else {
            panic!("no factor should turn up here");
        };

        for progression in base.progressions() {
            let modulus = progression.modulus;
            if modulus > 200 || modulus == 2 {
                // Small odd moduli only: the scan covers a full period.
                continue;
            }
            let residue = n.rem(&BigUint::from_u64(modulus));
            for t in 0..modulus {
                let squared = BigUint::from_u64(t)
                    .square()
                    .rem(&BigUint::from_u64(modulus));
                let is_root = squared == residue;
                let claimed = progression.roots().contains(&t);
                assert_eq!(
                    is_root, claimed,
                    "modulus {modulus} disagrees about t = {t}"
                );
            }
        }
    }

    #[test]
    fn power_root_sets_match_brute_force_at_lift_boundaries() {
        // 1009 is above every bound. Multipliers exercise odd unit lifts,
        // primes dividing kn once, and dyadic roots that stop at 2 or 4.
        let n = BigUint::from_u64(1009);
        for multiplier in [1, 3, 5, 15] {
            for bound in [26, 27, 80, 81, 124, 125, 256] {
                let FactorBaseBuild::Base(base) = build(&n, multiplier, bound) else {
                    panic!("no base prime divides 1009");
                };
                for prime in rump::number_theory::primes_below(bound) {
                    let mut power = prime;
                    loop {
                        let expected: Vec<u64> = (0..power)
                            .filter(|&root| root * root % power == 1009 * multiplier % power)
                            .collect();
                        let stored = base
                            .progressions()
                            .find(|entry| entry.modulus == power)
                            .map_or(&[][..], Progression::roots);
                        assert_eq!(stored, expected, "k={multiplier}, bound={bound}, m={power}");
                        if power > bound / prime {
                            break;
                        }
                        power *= prime;
                    }
                }
            }
        }
    }

    #[test]
    fn the_factor_base_admits_only_residues() {
        // Every odd prime kept has kn as a residue (or divides it).
        let n: BigUint = "2653376516633118474876000170573281"
            .parse()
            .expect("digits");
        let bound = 5_000;
        let multiplier = choose_multiplier(&n, bound);
        let kn = n.mul(&BigUint::from_u64(multiplier));
        let FactorBaseBuild::Base(base) = build(&n, multiplier, bound) else {
            panic!("no factor should turn up here");
        };

        for entry in &base.primes {
            let prime = entry.modulus;
            if prime == 2 {
                continue;
            }
            let modulus = BigUint::from_u64(prime);
            let residue = kn.rem(&modulus);
            assert!(
                residue.is_zero() || rump::number_theory::jacobi(&residue, &modulus) == Some(1),
                "prime {prime} is in the base but kn is a non-residue"
            );
        }
        // Roughly half the primes below the bound survive.
        let available = rump::number_theory::primes_below(5_000).len();
        let kept = base.primes.len();
        assert!(
            kept * 3 > available && kept * 3 < available * 2,
            "kept {kept} of {available}, expected about half"
        );
    }

    #[test]
    fn the_multiplier_prefers_kn_congruent_to_one_mod_eight() {
        // The two-adic term dominates the score, so the chosen kn should
        // usually be 1 mod 8.
        let mut good = 0;
        let samples = [
            "2653376516633118474876000170573281",
            "49650422165633017980590555563",
            "171205007058259241210811892556914457147",
            "16460086406462558636263720979084051803025449",
        ];
        for text in samples {
            let n: BigUint = text.parse().expect("digits");
            let k = choose_multiplier(
                &n,
                super::super::Parameters::for_digits(n.digit_count(10)).bound,
            );
            assert!(MULTIPLIERS.contains(&k));
            let kn = n.mul(&BigUint::from_u64(k));
            if kn.low_u128() & 7 == 1 {
                good += 1;
            }
        }
        assert!(good >= 3, "only {good} of 4 multipliers reached 1 mod 8");
    }
}
