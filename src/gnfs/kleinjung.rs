//! Kleinjung's polynomial search: pairs whose second and third
//! coefficients are small by construction, then made smaller by
//! translation and rotation.
//!
//! The base-`m` construction fixes the linear side at `x − m` and gets
//! coefficients of size `n^{1/d}`. Kleinjung's observation (*On polynomial
//! selection for the general number field sieve*, Math. Comp. 75 (2006),
//! 2037–2047) is that a non-monic linear side `g = m₂·x − m₁` buys a
//! second coefficient of the algebraic side that is tiny: with `m₁` near
//! `(n/c_d)^{1/d}` and `m₂ | n − c_d m₁^d`, the expansion `n = Σ cᵢ m₁ⁱ
//! m₂^{d−i}` ([`raw::expand`]) has `c_{d−1}` of the order of `d·c_d`. His
//! second algorithm (*Polynomial selection*, CADO workshop on integer
//! factorization, Nancy, 2008; Bai, *Polynomial selection for the number
//! field sieve*, PhD thesis, ANU, 2011, §4.2) controls `c_{d−2}` as well:
//! with `ñ = d^d c_d^{d−1} n` and `m̃ = d·c_d·m₁ + c_{d−1}·m₂`, `ñ = m̃^d +
//! m₂²·R̃` and `c_{d−2}` is of the order of `m₁·(m̃ − ñ^{1/d})/m₂²`, so
//! `m̃` is sought near `ñ^{1/d}` with `ñ ≡ m̃^d` modulo the square of `m₂`,
//! by collisions of roots modulo `p²` among the band primes
//! ([`raw::Band::special_pairs`]). The coefficient below the controlled ones is
//! then of the order of `m₁`; the translation `x ↦ x + t` in
//! [`size_optimize`] brings it down, since a shift by `t` moves `a_{d−2}`
//! by `C(d, 2)·a_d·t² + (d − 1)·a_{d−1}·t`. Rotation by `(λx + μ)·g`,
//! which keeps the common root, trims the low coefficients (Murphy,
//! *Polynomial selection for the number field sieve integer factorisation
//! algorithm*, PhD thesis, Australian National University, 1999, ch. 5;
//! Bai, Bouvier, Kruppa & Zimmermann, *Better polynomials for GNFS*, Math.
//! Comp. 85 (2016), 861–873). The root sieve of Bai, Brent & Thomé then
//! optimises `α` over rotations ([`root_optimize`]).
//!
//! Candidates are ranked by Murphy's `E` throughout ([`Search`]).

use super::config::CONFIG;
use super::lattice_geometry::skew_for;
use super::polynomial_pair::PolynomialPair;
use super::polynomial_selection::{self, Yardstick};
use crate::Parallelism;
use rump::polynomial::PolyZ;
use rump::{BigInt, BigUint};
mod raw;
mod root_sieve;
mod size;
use raw::{Band, BandPrimes, Raw};
pub use root_sieve::root_optimize;
pub use size::size_optimize;

/// What the search tries.
#[derive(Clone, Copy, Debug)]
pub struct SearchParameters {
    /// `d`, the algebraic degree.
    pub degree: usize,
    /// `a_d` runs over the multiples of this: a highly composite step gives
    /// every leading coefficient projective roots at the small primes.
    pub leading_step: u64,
    /// The smallest leading coefficient tried: the multiples of the step
    /// from it (nought: from the step itself) to `leading_max`.
    pub leading_min: u64,
    /// The largest `a_d` tried.
    pub leading_max: u64,
    /// The auxiliary primes `q` lie in `[P, 2P)`; `p = q₁q₂`.
    pub prime_bound: u64,
    /// How many special primes [`Search::new`] takes, from the
    /// [`Self::special_first`]-th past the band.
    pub special_primes: usize,
    /// How many of the primes past the band are passed over before the
    /// special primes are taken: a search made in rounds takes a block of
    /// them a round, each past the last.
    pub special_first: usize,
}

/// The bound on a prime of the search, of the band or special: `2³¹`.
/// The collision search works in words, and takes a special prime's
/// square with twice a band prime's in one
/// ([`raw::Band::special_pairs`]); three squares below `2⁶²` are below
/// `2⁶⁴`.
const PRIME_LIMIT: u64 = 1 << 31;

impl SearchParameters {
    /// Whether the parameters describe a search the arithmetic can run:
    /// a degree the rotation terms fit under, a leading step of one or
    /// more, else the leading coefficients never end, a range with its
    /// smallest coefficient at most its largest and the largest within
    /// `i64`, which the expansion takes it in, a band from three, and at
    /// least one special prime.
    ///
    /// # Errors
    ///
    /// What is wrong, in words.
    pub fn check(&self) -> Result<(), String> {
        if self.degree < MIN_DEGREE {
            return Err(format!("degree {} is below {MIN_DEGREE}", self.degree));
        }
        if self.leading_step == 0 {
            return Err("a leading step of zero never ends".to_owned());
        }
        if self.leading_min > self.leading_max {
            return Err(format!(
                "leading coefficients from {} to {} are none",
                self.leading_min, self.leading_max
            ));
        }
        if i64::try_from(self.leading_max).is_err() {
            return Err(format!(
                "leading coefficient {} is past i64",
                self.leading_max
            ));
        }
        let last_leading = self.leading_max / self.leading_step * self.leading_step;
        if last_leading >= self.leading_min
            && last_leading.checked_mul(self.degree as u64).is_none()
        {
            return Err("degree times leading coefficient is past u64".to_owned());
        }
        if self.prime_bound < 3 {
            return Err(format!(
                "the search's prime band must start at 3 or above, not {}",
                self.prime_bound
            ));
        }
        if self.prime_bound > PRIME_LIMIT / 2 {
            return Err(format!(
                "a band from {} holds a prime past 2³¹, whose square the search's words do not hold",
                self.prime_bound
            ));
        }
        if self.special_primes == 0 {
            return Err("no special prime, so no collision".to_owned());
        }
        let in_all = self.special_primes_in_all();
        if self
            .special_first
            .checked_add(self.special_primes)
            .is_none_or(|taken| taken > in_all)
        {
            return Err(format!(
                "{} special primes from the {}th are past the {in_all} whose squares the search's words hold",
                self.special_primes, self.special_first
            ));
        }
        Ok(())
    }

    /// The schedule by size: the degree from [`degree_for`], leading
    /// coefficients in steps of `CONFIG.search.leading_step`, and a measured reach.
    #[must_use]
    pub fn for_digits(digits: usize) -> Self {
        // The reach is a measured budget, not a curve: a wider band makes
        // larger second coefficients and spreads the fixed optimisation
        // budgets thinner.
        let leading_max = if digits < CONFIG.search.wide_leading_from_digits {
            CONFIG.search.narrow_leading_max
        } else {
            CONFIG.search.wide_leading_max
        };
        let prime_bound = if digits < CONFIG.search.wide_band_from_digits {
            CONFIG.search.narrow_prime_bound
        } else if digits < CONFIG.search.wider_band_from_digits {
            CONFIG.search.wide_prime_bound
        } else {
            CONFIG.search.wider_prime_bound
        };
        let schedule = Self {
            degree: degree_for(digits),
            leading_step: CONFIG.search.leading_step,
            leading_min: 0,
            leading_max,
            prime_bound,
            special_primes: 0,
            special_first: 0,
        };
        // The first block of special primes; how many follow is decided
        // by the sieve the search serves, in `gnfs::plan::select_and_race`.
        Self {
            special_primes: schedule.first_block(),
            ..schedule
        }
    }

    /// The special primes past the band a search can take in all: as
    /// many as are known to lie below [`PRIME_LIMIT`]. There are more than
    /// `x/ln x` primes below `x` from 17 on (Rosser & Schoenfeld,
    /// *Approximate formulas for some functions of prime numbers*,
    /// Illinois J. Math. 6, 1962, 64–94, Corollary 1), and the band and
    /// what is below it hold fewer primes than numbers.
    #[must_use]
    pub fn special_primes_in_all(&self) -> usize {
        let limit = PRIME_LIMIT as f64;
        ((limit / limit.ln()) as u64).saturating_sub(self.prime_bound.saturating_mul(2)) as usize
    }

    /// The collision seeds a special prime is expected to make over these
    /// leading coefficients and this band, and the band's own pairs as
    /// many again. A seed can also supply a square-divisor variant; those
    /// related candidates are not additional independent collisions.
    ///
    /// At a leading coefficient and a special prime, two band primes
    /// `p₁ < p₂` give a candidate when their shifted roots agree, one
    /// chance in `p₂²`, the roots being a prime's one on average for each
    /// of the three primes: the roots of an irreducible polynomial modulo
    /// a prime average one (Frobenius' density theorem), and `x^d − ñ` is
    /// irreducible unless `ñ` is a perfect power. So the expectation is,
    /// at each leading coefficient, the sum over the band's primes,
    /// ascending, of the count of smaller ones over the prime's square.
    /// The band's own pairs are the same two roots agreeing unshifted. A
    /// test holds a search's count to it
    /// (`blocks_of_special_primes_partition_the_search`).
    #[must_use]
    pub fn expected_a_special(&self) -> f64 {
        let step = self.leading_step.max(1);
        let leadings =
            (self.leading_max / step).saturating_sub(self.leading_min.saturating_sub(1) / step);
        let a_leading: f64 = rump::number_theory::primes_below(2 * self.prime_bound)
            .into_iter()
            .filter(|&p| p >= self.prime_bound)
            .enumerate()
            .map(|(smaller, p)| smaller as f64 / (p as f64 * p as f64))
            .sum();
        leadings as f64 * a_leading
    }

    /// The special primes of a search's first block: the fewest, and one
    /// at least, that with the band's own pairs are expected to make the
    /// least pool a tail is read from
    /// ([`polynomial_selection::Pool::least_with_a_tail`]), after which the
    /// pool itself says what to take ([`polynomial_selection::Pool::next`]).
    /// A search with no leading coefficient or no two band primes makes
    /// nothing and has no first block.
    #[must_use]
    pub fn first_block(&self) -> usize {
        let a_special = self.expected_a_special();
        if a_special > 0.0 {
            let least = polynomial_selection::Pool::least_with_a_tail() as f64;
            ((least / a_special).ceil() as usize)
                .saturating_sub(1)
                .max(1)
        } else {
            0
        }
    }
}

/// The degree of the algebraic side for a number of `digits` digits.
///
/// Balancing the coefficients, `n^{1/d}`, against a norm's `a^d` term puts
/// the degree at `(3 ln n / ln ln n)^{1/3}` (Buhler, Lenstra & Pomerance,
/// *Factoring integers with the number field sieve*, in *The development of
/// the number field sieve*, LNM 1554, Springer, 1993, 50–94). The analysis
/// is asymptotic, and the search's coefficients are well under `n^{1/d}`,
/// so the formula less six tenths is used, rounded, which puts the
/// crossover from four to five where it was measured. It gives four from 47
/// digits, five from 106, six from 202, seven from 347, eight from 550.
#[must_use]
pub fn degree_for(digits: usize) -> usize {
    let value = calibrated_degree(digits);
    (value.round() as usize).max(MIN_DEGREE)
}

/// The smallest degree searched: the translation that cancels `a_{d−2}`
/// and the root sieve's rotation terms need `d ≥ 3`.
pub(super) const MIN_DEGREE: usize = 3;

/// [`degree_for`] with the neighbour it nearly chose: both degrees when the
/// calibrated value lies past the midpoint between them by less than
/// `CONFIG.search.degree_race_margin`, so that the run's own measurement — Murphy's `E`
/// over its yardstick, then the finalist race — decides where the formula
/// cannot; the nearest degree otherwise.
///
/// Only past the midpoint, where the nearest degree is the upper one. Below
/// it the upper degree is not searched: alone it held only 0.75 to 0.84 of
/// the rate of searching both at 95 to 105 digits, and the lower one alone
/// held all of it.
#[must_use]
pub fn degrees_for(digits: usize) -> Vec<usize> {
    let value = calibrated_degree(digits);
    let fraction = value - value.floor();
    if fraction >= 0.5 && fraction - 0.5 < CONFIG.search.degree_race_margin {
        let lower = (value.floor() as usize).max(MIN_DEGREE);
        vec![lower, lower + 1]
    } else {
        vec![degree_for(digits)]
    }
}

/// `(3 ln n / ln ln n)^{1/3}` less the calibration, see [`degree_for`].
fn calibrated_degree(digits: usize) -> f64 {
    let ln_n = digits as f64 * std::f64::consts::LN_10;
    (3.0 * ln_n / ln_n.ln()).cbrt() - CONFIG.search.degree_calibration
}

/// One expanded, size-optimised candidate with its score.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// Its place among the search's raw candidates by size-only `E`, from
    /// zero: the key the search knows it by.
    rank: usize,
    /// The algebraic side.
    pub algebraic: PolyZ,
    /// The linear side `p·x − m`.
    pub rational: PolyZ,
    /// Murphy's `E` over the run's yardstick, with `α`, at [`Self::skew`].
    pub murphy_e: f64,
    /// The skew the sieve should use: `E`'s own optimum for root-sieved
    /// candidates, the mean-log-norm skew for the rest. `None` when the
    /// roots of the algebraic side could not be found; its `E` is then zero.
    pub skew: Option<f64>,
}

/// The whole [`Search`] in one call, [`Search::new`] then
/// [`Search::deepen`] with at most `keep` size-optimised and `sieve`
/// root-sieved, for the tests.
#[cfg(test)]
#[must_use]
pub fn search(
    n: &BigUint,
    parameters: SearchParameters,
    (keep, sieve): (usize, usize),
    yardstick: Yardstick,
    workers: Parallelism,
) -> Vec<Candidate> {
    let mut search =
        Search::new(n, parameters, yardstick, workers, &|| false).expect("parameters admitted");
    search.deepen(keep, sieve, workers, &|| false);
    search.ranked().into_iter().cloned().collect()
}

/// One block of a search: the raw candidates of every leading coefficient
/// over one block of special primes, then their later stages.
///
/// The search, in stages: every `a_d`, the `(q, r)` roots, the best
/// `(q₁, q₂)` pairs by `|u|`, each expanded and scored by Murphy's `E`
/// without `α`; those size-optimised and scored by `E` with `α`; the best
/// of those root-sieved, their skew chosen for `E`, and scored by it
/// ([`Search::deepen`]); [`Search::ranked`] lists the candidates by `E`,
/// descending, and [`Search::pool`] says what the block amounts to as a
/// sample.
///
/// `E`, not the size-plus-`α` proxy, because the proxy ranks the mean of
/// `log|F|` and yield is not a function of the mean: small end coefficients
/// give cheap norms in the corners of the region, which `E` counts. Two c70
/// pairs tied on the proxy differed by 1.8× in `E` and in relations.
///
/// Each stage costs orders of magnitude more per candidate than the one
/// before, so each sees only as many candidates as the next can afford.
pub struct Search {
    yardstick: Yardstick,
    /// Every raw candidate, by size-only `E` descending; a candidate's
    /// rank is its index.
    raw: Vec<Raw>,
    raw_count: usize,
    /// The special primes past the band taken with this block.
    specials: usize,
    /// The size-optimised candidates, in raw order: a prefix of the pool.
    optimised: Vec<Candidate>,
    /// The root-sieved candidates, by rank.
    sieved: std::collections::BTreeMap<usize, Candidate>,
}

impl Search {
    /// The raw stage: every candidate expanded and scored by size.
    ///
    /// # Errors
    ///
    /// The parameters are refused by [`SearchParameters::check`].
    pub fn new(
        n: &BigUint,
        parameters: SearchParameters,
        yardstick: Yardstick,
        workers: Parallelism,
        called_off: &(dyn Fn() -> bool + Sync),
    ) -> Result<Self, String> {
        parameters.check()?;
        let leadings: Vec<u64> = (1..)
            .map(|k| k * parameters.leading_step)
            .take_while(|&a| a <= parameters.leading_max)
            .filter(|&a| a >= parameters.leading_min)
            .collect();
        // Every prime of the band: a prime `q ≢ 1 (mod d)` has fewer roots
        // of `a_d x^d ≡ n` than `d`, not none.
        let primes = rump::number_theory::primes_below(2 * parameters.prime_bound);
        let band_start = primes.partition_point(|&p| p < parameters.prime_bound);
        let (small_primes, band_primes) = primes.split_at(band_start);
        // The second algorithm's special primes: the block past the band.
        let specials = special_block(
            2 * parameters.prime_bound,
            parameters.special_first,
            parameters.special_primes,
        );
        // Every leading coefficient's band roots; then a special prime at
        // a time, its shifts taken once and used at every leading
        // coefficient. The band's own pairs are the search's and not a
        // block's: the block that begins at the first special prime takes
        // them, so that blocks partition the search. The roots are held
        // for the whole of it, a root and a place for every band root of
        // every leading coefficient. Asked at each special prime: called
        // off, the rest of the raw pool is not built, and what was built
        // stands.
        let band = BandPrimes::new(band_primes);
        let degree = parameters.degree;
        let first_block = parameters.special_first == 0;
        let mut bands: Vec<(Band, Vec<(BigInt, BigUint)>)> =
            workers.map_ordered(&leadings, |_, &leading| {
                let at = Band::new(n, leading, degree, &band);
                let pairs = if first_block {
                    at.plain_pairs(&band)
                } else {
                    Vec::new()
                };
                (at, pairs)
            });
        let by_special = workers.map_ordered(&specials, |_, &q| {
            if called_off() {
                return Vec::new();
            }
            let shifts = band.shifts_of(q);
            let mut shifted = raw::Shifted::new();
            bands
                .iter()
                .enumerate()
                .filter_map(|(place, (at, _))| {
                    let pairs = at.special_pairs(q, &shifts, &band, &mut shifted);
                    (!pairs.is_empty()).then_some((place, pairs))
                })
                .collect::<Vec<_>>()
        });
        for (place, pairs) in by_special.into_iter().flatten() {
            bands[place].1.extend(pairs);
        }
        let mut raw: Vec<Raw> = workers
            .map_ordered(&bands, |_, (at, pairs)| {
                at.raws(n, pairs, degree, yardstick, small_primes)
            })
            .into_iter()
            .flatten()
            .collect();
        let raw_count = raw.len();
        raw.sort_by(|a, b| b.e0.total_cmp(&a.e0));
        Ok(Self {
            yardstick,
            raw,
            raw_count,
            specials: parameters.special_first + parameters.special_primes,
            optimised: Vec::new(),
            sieved: std::collections::BTreeMap::new(),
        })
    }

    /// The later stages: at most `keep` candidates size-optimised and at
    /// most `sieve` of those root-sieved, a batch at a time for as long as
    /// the batches pay, doing only what earlier calls have not.
    /// [`Self::ranked`] then lists every candidate seen.
    pub fn deepen(
        &mut self,
        keep: usize,
        sieve: usize,
        workers: Parallelism,
        called_off: &dyn Fn() -> bool,
    ) {
        // Asked before each stage: a search called off leaves its pool as
        // it stands, every candidate optimised or sieved so far kept.
        if called_off() {
            return;
        }
        // Stage 2: size optimisation and α on the raw candidates not yet
        // optimised, up to the budget. The optimised are a prefix of the
        // raw, so a raw candidate's rank is where its optimised form goes.
        let keep = keep.min(self.raw.len());
        let first = self.optimised.len().min(keep);
        let fresh: Vec<(usize, &Raw)> = (first..keep).zip(&self.raw[first..keep]).collect();
        let yardstick = self.yardstick;
        let optimised: Vec<Candidate> = workers.map_ordered(&fresh, |_, &(rank, raw)| {
            let (f, g) = size_optimize(&raw.f, &raw.g, yardstick);
            let murphy_e = polynomial_selection::murphy_e(&f, &g, yardstick);
            let skew = skew_for(&f);
            Candidate {
                rank,
                algebraic: f,
                rational: g,
                murphy_e,
                skew,
            }
        });
        self.optimised.extend(optimised);
        // The ranking by `E` with α.
        let mut order: Vec<usize> = (0..self.optimised.len()).collect();
        order.sort_by(|&a, &b| {
            self.optimised[b]
                .murphy_e
                .total_cmp(&self.optimised[a].murphy_e)
        });
        if called_off() {
            return;
        }
        // Stage 3: the root sieve, a batch at a time in the order of `E`,
        // up to the budget, until a batch puts none of its candidates
        // among the pool's best. The best are the `√n` the tail is read
        // from and a batch is as many: a pool of `n` candidates holds one
        // of its best `√n` in every `√n`, so a batch that yields none is
        // finding them slower than making candidates does.
        let count = polynomial_selection::Pool::tail_count(self.optimised.len());
        let mut at = 0usize;
        while at < order.len().min(sieve) {
            let end = (at + count).min(order.len()).min(sieve);
            let batch: Vec<&Candidate> = order[at..end]
                .iter()
                .map(|&index| &self.optimised[index])
                .filter(|candidate| !self.sieved.contains_key(&candidate.rank))
                .collect();
            at = end;
            if batch.is_empty() {
                continue;
            }
            let sieved: Vec<Candidate> = workers.map_ordered(&batch, |_, candidate| {
                let (f, g) = root_optimize(&candidate.algebraic, &candidate.rational, yardstick);
                let (skew, murphy_e) = polynomial_selection::skew_for_e(&f, &g, yardstick)
                    .map_or((None, 0.0), |(skew, e)| (Some(skew), e));
                Candidate {
                    rank: candidate.rank,
                    algebraic: f,
                    rational: g,
                    murphy_e,
                    skew,
                }
            });
            let entered: Vec<f64> = sieved.iter().map(|candidate| candidate.murphy_e).collect();
            for candidate in sieved {
                self.sieved.insert(candidate.rank, candidate);
            }
            // The bar: the `E` of the pool's `count`-th best as it stands,
            // each candidate at its sieved value where it has one.
            let mut values: Vec<f64> = self.ranked().iter().map(|c| c.murphy_e).collect();
            let bar = if values.len() > count {
                *values
                    .select_nth_unstable_by(count - 1, |a, b| b.total_cmp(a))
                    .1
            } else {
                0.0
            };
            if called_off() || !entered.iter().any(|&e| e >= bar) {
                break;
            }
        }
    }

    /// Every candidate seen so far, borrowed, by `E` descending: the
    /// sieved form where there is one. The pool stays here; a caller
    /// copies only the candidates it takes.
    #[must_use]
    pub fn ranked(&self) -> Vec<&Candidate> {
        let mut all: Vec<&Candidate> = self
            .optimised
            .iter()
            .map(|candidate| self.sieved.get(&candidate.rank).unwrap_or(candidate))
            .collect();
        all.sort_by(|a, b| b.murphy_e.total_cmp(&a.murphy_e));
        all
    }

    /// The search as a sample: the raw candidates made and the `E` of
    /// those root-sieved, its cost left for the caller, who has the clock.
    /// The count includes related square-divisor variants, so the pool's
    /// sampling probabilities remain heuristics, not independent-draw guarantees.
    #[must_use]
    pub fn pool(&self) -> polynomial_selection::Pool {
        let mut sieved: Vec<f64> = self.sieved.values().map(|c| c.murphy_e).collect();
        sieved.sort_by(|a, b| b.total_cmp(a));
        polynomial_selection::Pool {
            raws: self.raw_count,
            specials: self.specials,
            seconds: 0.0,
            sieved,
        }
    }
}

/// A block of special primes: `count` primes in order, from the `first`-th
/// at or past `from`. The primes below a bound are taken and the bound
/// doubled until the block lies under it.
pub(super) fn special_block(from: u64, first: usize, count: usize) -> Vec<u64> {
    let wanted = first.saturating_add(count);
    let mut bound = from.max(2).saturating_mul(2);
    loop {
        let primes: Vec<u64> = rump::number_theory::primes_below(bound)
            .into_iter()
            .filter(|&q| q >= from)
            .skip(first)
            .take(count)
            .collect();
        if primes.len() == count || bound == u64::MAX {
            debug_assert!(primes.len() <= wanted);
            return primes;
        }
        bound = bound.saturating_mul(2);
    }
}

/// The first `count` distinct certified pairs among `candidates`, in
/// their order; fewer when fewer certify. Only the candidates visited
/// are copied: the pool behind them is not.
#[must_use]
pub fn certified_pairs(
    n: &BigUint,
    candidates: &[&Candidate],
    count: usize,
) -> Vec<PolynomialPair> {
    let mut pairs: Vec<PolynomialPair> = Vec::with_capacity(count);
    for &candidate in candidates {
        if pairs.len() == count {
            break;
        }
        let Ok(pair) = PolynomialPair::new(
            candidate.algebraic.clone(),
            candidate.rational.clone(),
            n,
            candidate.skew,
        ) else {
            continue;
        };
        if !pairs.contains(&pair) {
            pairs.push(pair);
        }
    }
    pairs
}

#[cfg(test)]
mod tests {
    use super::raw::{
        collision_pairs, expand, linear_parts, raw_candidates_for_leading, sharing_pairs, Raw,
    };
    use super::root_sieve::{
        bounded_root_sieve_classes, root_optimize, root_sieve_classes, root_sieve_classes_meeting,
        root_sieve_table, stream_root_sieve_classes, RootSieveTable,
    };
    use super::size::size_optimize;
    use super::*;

    fn root_sieve_low_tables(f: &PolyZ, g: &PolyZ) -> Vec<RootSieveTable> {
        [(2, 8, 64), (3, 9, 27), (5, 5, 25), (7, 7, 49)]
            .into_iter()
            .map(|(prime, low, full)| {
                let values = root_sieve_table(f, g, prime, full);
                let ratio = full / low;
                let mut averages = vec![0.0; (low * low) as usize];
                for u in 0..low {
                    for v in 0..low {
                        let mut sum = 0.0;
                        for k in 0..ratio {
                            for l in 0..ratio {
                                sum += values[((u + k * low) * full + v + l * low) as usize];
                            }
                        }
                        averages[(u * low + v) as usize] = sum / (ratio * ratio) as f64;
                    }
                }
                RootSieveTable {
                    modulus: low as i64,
                    weight: (prime as f64).ln(),
                    values: averages,
                    low: true,
                }
            })
            .collect()
    }

    #[test]
    fn crt_classes_match_actual_tables_and_admission_fallback() {
        let families: [(&[i64], &[i64]); 3] = [
            (&[1, 2, 3, 1], &[-5, 2]),
            (&[2, -1, 0, 2], &[-3, 1]),
            (&[1, 0, 1, 0, 1], &[-7, 3]),
        ];
        for (f, g) in families {
            let tables =
                root_sieve_low_tables(&PolyZ::from_i64_slice(f), &PolyZ::from_i64_slice(g));
            let tables: Vec<_> = tables.iter().collect();
            let expected = stream_root_sieve_classes(&tables, 2520, 32);
            for budget in [0, 1, 32, 128, CONFIG.root_sieve.class_nodes] {
                let bounded = bounded_root_sieve_classes(&tables, 2520, 32, budget);
                if budget == CONFIG.root_sieve.class_nodes {
                    assert!(bounded.is_some(), "fixture should use the shortcut");
                }
                let actual =
                    bounded.unwrap_or_else(|| stream_root_sieve_classes(&tables, 2520, 32));
                assert_eq!(actual, expected);
            }
            assert_eq!(root_sieve_classes(&tables, 2520, 32), expected);
        }
    }

    /// The classes chosen for a region are the best of those with a point
    /// in it, against every class scored one by one: a region thinner than
    /// the modulus in `u` or in `v` has only the classes of the integers
    /// within it, and one that spans the modulus has every residue.
    #[test]
    fn classes_are_chosen_among_those_that_meet_the_region() {
        let tables = root_sieve_low_tables(
            &PolyZ::from_i64_slice(&[1, 2, 3, 1]),
            &PolyZ::from_i64_slice(&[-5, 2]),
        );
        let refs: Vec<_> = tables.iter().collect();
        let m = 2_520i64;
        let score = |u: i64, v: i64| {
            refs.iter().fold(0.0, |sum, table| {
                let at = u.rem_euclid(table.modulus) * table.modulus + v.rem_euclid(table.modulus);
                sum + table.values[at as usize] * table.weight
            })
        };
        // Whether the residue `c` has a representative within `extent`.
        let meets = |c: i64, extent: i64| {
            let c = c.rem_euclid(m);
            2 * extent + 1 >= m || c <= extent || m - c <= extent
        };
        assert_eq!(
            root_sieve_classes_meeting(&refs, m, 32, 1_260, 5_000),
            root_sieve_classes(&refs, m, 32),
            "a region that spans the modulus has every class"
        );
        for (u_max, v_max) in [(4, 1_000_000), (18, 5_000), (1_000_000, 7), (3, 5)] {
            let chosen = root_sieve_classes_meeting(&refs, m, 32, u_max, v_max);
            assert_eq!(chosen.len(), 32);
            for &(_, u0, v0) in &chosen {
                assert!(
                    meets(u0, u_max) && meets(v0, v_max),
                    "({u0}, {v0}) has no point within ±{u_max}, ±{v_max}"
                );
            }
            let mut every: Vec<f64> = (0..m)
                .filter(|&u| meets(u, u_max))
                .flat_map(|u| {
                    (0..m)
                        .filter(move |&v| meets(v, v_max))
                        .map(move |v| (u, v))
                })
                .map(|(u, v)| score(u, v))
                .collect();
            every.sort_by(|a, b| b.total_cmp(a));
            let scores: Vec<f64> = chosen.iter().map(|&(score, _, _)| score).collect();
            assert_eq!(scores, every[..32], "region ±{u_max}, ±{v_max}");
        }
    }

    /// A pair whose rotations within the size tolerance are a strip a few
    /// `u` wide and hundreds of thousands of `v` long, narrower than the
    /// sublattice modulus, is rotated all the same: the sublattices are
    /// chosen among the classes of the strip. The pair is a size-optimised
    /// candidate of a search of RSA-155.
    #[test]
    fn a_pair_whose_region_is_a_thin_strip_is_rotated() {
        let n = parse(
            "10941738641570527421809707322040357612003732945449205990913842131476349984288934784717997257891267332497625752899781833797076537244027146743531593354333897",
        );
        let integers = |texts: &[&str]| -> Vec<BigInt> {
            texts
                .iter()
                .map(|text| text.parse().expect("an integer"))
                .collect()
        };
        let f = PolyZ::new(integers(&[
            "24017828554067766036902204339782964",
            "-106226380602876698749298807174",
            "-3381499658509998338694151",
            "1874340974993674117",
            "19748501338080",
            "-6325200",
        ]));
        let g = PolyZ::new(integers(&[
            "-635671665585297866878066734956",
            "442162978662330539",
        ]));
        PolynomialPair::new(f.clone(), g.clone(), &n, None).expect("the candidate holds");
        let yardstick = crate::gnfs::parameters::Parameters::for_digits(155).yardstick();
        let (rotated, _) = root_optimize(&f, &g, yardstick);
        let (before, after) = (
            polynomial_selection::alpha(&f),
            polynomial_selection::alpha(&rotated),
        );
        assert!(after < before - 3.0, "alpha {before:.2} to {after:.2}");
    }

    #[test]
    fn crt_classes_preserve_boundary_ties_and_exhaustion() {
        let mut tables: Vec<_> = [2i64, 3, 5, 7]
            .into_iter()
            .map(|modulus| RootSieveTable {
                modulus,
                weight: 1.0,
                values: vec![1.0; (modulus * modulus) as usize],
                low: true,
            })
            .collect();
        let refs: Vec<_> = tables.iter().collect();
        let expected = stream_root_sieve_classes(&refs, 210, 32);
        assert!(
            bounded_root_sieve_classes(&refs, 210, 32, CONFIG.root_sieve.class_nodes).is_none()
        );
        assert_eq!(root_sieve_classes(&refs, 210, 32), expected);
        // Full enumeration of a tied product checks the unique-parent
        // traversal and the canonical tie order independently of fallback.
        let all = bounded_root_sieve_classes(&refs, 210, 44_100, 44_100).unwrap();
        assert_eq!(all.len(), 44_100);
        for (i, &(score, u, v)) in all.iter().enumerate() {
            assert_eq!((score, u, v), (4.0, i as i64 / 210, i as i64 % 210));
        }
        // Mixed plateaus, different table weights, and rounded sums:
        // compare against a row-major oracle on the smaller CRT domain.
        for seed in 0..12usize {
            for (k, table) in tables.iter_mut().enumerate() {
                table.weight = if seed % 3 == 0 && k == 0 { 1e16 } else { 0.75 };
                for (i, value) in table.values.iter_mut().enumerate() {
                    *value = ((i * 17 + seed * 13 + k * 7) % 23) as f64;
                }
            }
            let refs: Vec<_> = tables.iter().collect();
            let expected = stream_root_sieve_classes(&refs, 210, 32);
            let actual = bounded_root_sieve_classes(&refs, 210, 32, 44_100).unwrap();
            assert_eq!(actual, expected, "seed {seed}");
        }
    }

    #[test]
    fn crt_classes_decline_invalid_inputs_and_failed_reservation() {
        let mut tables = root_sieve_low_tables(
            &PolyZ::from_i64_slice(&[1, 2, 3, 1]),
            &PolyZ::from_i64_slice(&[-5, 2]),
        );
        let refs: Vec<_> = tables.iter().collect();
        // Vec/BinaryHeap reject this layout before asking the allocator.
        // Exercise the real reservation-error path without causing
        // process-wide OOM.
        assert!(bounded_root_sieve_classes(&refs, 2520, 32, usize::MAX).is_none());
        assert!(bounded_root_sieve_classes(&refs, 2520, usize::MAX, 512).is_none());
        assert_eq!(
            bounded_root_sieve_classes(&refs, 2520, 0, 0),
            Some(Vec::new())
        );
        assert!(bounded_root_sieve_classes(&refs[..3], 2520, 32, 512).is_none());
        assert!(bounded_root_sieve_classes(&refs, 2519, 32, 512).is_none());
        let original = tables[0].values[0];
        for bad in [f64::NAN, f64::INFINITY, -1.0] {
            tables[0].values[0] = bad;
            let refs: Vec<_> = tables.iter().collect();
            assert!(bounded_root_sieve_classes(&refs, 2520, 32, 512).is_none());
        }
        tables[0].values[0] = original;
        tables[0].values.pop();
        assert!(
            bounded_root_sieve_classes(&tables.iter().collect::<Vec<_>>(), 2520, 32, 512).is_none()
        );
        for table in &mut tables {
            table.weight = 1.0;
            table.values = vec![f64::MAX; (table.modulus * table.modulus) as usize];
        }
        assert!(
            bounded_root_sieve_classes(&tables.iter().collect::<Vec<_>>(), 2520, 32, 512).is_none()
        );
        // Product matches and is within the supported range, but two
        // moduli share a factor, so no CRT coordinate bijection exists.
        for (table, modulus) in tables.iter_mut().zip([2, 4, 5, 7]) {
            table.modulus = modulus;
            table.values = vec![1.0; (modulus * modulus) as usize];
        }
        assert!(
            bounded_root_sieve_classes(&tables.iter().collect::<Vec<_>>(), 280, 32, 512).is_none()
        );
    }

    /// The pairs sharing a key are all of them, against the plain double
    /// loop: neighbours alone miss the first and last of three.
    #[test]
    fn primes_sharing_a_key_pair_off_completely() {
        let mut list = vec![
            (7, 3),
            (7, 5),
            (7, 11),
            (9, 13),
            (12, 3),
            (12, 3),
            (12, 17),
            (12, 19),
            (12, 23),
            (40, 29),
        ];
        list.sort_unstable();
        let mut expected = Vec::new();
        for (place, &(key, first)) in list.iter().enumerate() {
            for &(other, second) in &list[place + 1..] {
                if other == key && second != first {
                    expected.push((key, first, second));
                }
            }
        }
        let found: Vec<_> = sharing_pairs(&list).collect();
        assert_eq!(found, expected);
        assert!(found.contains(&(7, 3, 11)), "the pair neighbours miss");
        // 3 of 3 on key 7; on key 12 the six of four primes, the repeated
        // 3 pairing with each of the others twice and never with itself.
        assert_eq!(found.iter().filter(|pair| pair.0 == 7).count(), 3);
        assert_eq!(found.iter().filter(|pair| pair.0 == 12).count(), 9);
        assert!(sharing_pairs(&[]).next().is_none());
    }

    /// The c70 run's own geometry, as the schedule sets it.
    fn yardstick() -> Yardstick {
        crate::gnfs::parameters::Parameters::for_digits(70).yardstick()
    }

    /// A cubic witness: `f = 17 + x + x² + 2x³`, `g = 1 + x`, `p = 2`.
    /// In the class `(u, v) = (1, 0)` the rotation makes `a₂ = 1 + 1 ≡ 0`,
    /// so the projective root is multiple, and the reversed form is 2
    /// modulo 4 at `y = 0` and `y = 2`: it does not lift, and its share is
    /// the one level, `p/(p(p + 1)) = 1/3`, not the simple root's `2/3`.
    #[test]
    fn the_projective_derivative_of_a_cubic_moves_with_the_rotation() {
        let f = PolyZ::from_i64_slice(&[17, 1, 1, 2]);
        let g = PolyZ::from_i64_slice(&[1, 1]);
        let table = root_sieve_table(&f, &g, 2, 8);
        assert!(
            (table[8] - 1.0 / 3.0).abs() < 1e-12,
            "class (1, 0): {}",
            table[8]
        );
        // Every class against the exact per-class valuation.
        for u in 0..8u64 {
            for v in 0..8u64 {
                let rotation =
                    PolyZ::new(vec![BigInt::from_i64(v as i64), BigInt::from_i64(u as i64)])
                        .mul(&g);
                let scored =
                    super::super::polynomial_selection::expected_valuation(&f.add(&rotation), 2);
                let lifted = table[(u * 8 + v) as usize];
                assert!(
                    (scored - lifted).abs() < 0.6,
                    "class ({u}, {v}): scored {scored} lifted {lifted}"
                );
            }
        }
    }

    /// The lifted table agrees with the per-class expected valuation
    /// exactly on over a quarter of the classes and within 0.6 on all.
    #[test]
    fn the_root_sieve_table_matches_the_per_class_valuation() {
        let f = PolyZ::from_i64_slice(&[7, -3, 5, 2, 60]);
        let g = PolyZ::from_i64_slice(&[-11, 3]);
        for (prime, modulus) in [(2u64, 64u64), (3, 27), (5, 25), (7, 49), (11, 11)] {
            let table = root_sieve_table(&f, &g, prime, modulus);
            let mut exact = 0usize;
            let mut worst = 0.0f64;
            for u in 0..modulus {
                for v in 0..modulus {
                    let rotation =
                        PolyZ::new(vec![BigInt::from_i64(v as i64), BigInt::from_i64(u as i64)])
                            .mul(&g);
                    let candidate = f.add(&rotation);
                    let scored =
                        super::super::polynomial_selection::expected_valuation(&candidate, prime);
                    let lifted = table[(u * modulus + v) as usize];
                    assert!(
                        (scored - lifted).abs() < 0.6,
                        "p = {prime}, class ({u}, {v}): scored {scored} lifted {lifted}"
                    );
                    worst = worst.max((scored - lifted).abs());
                    if (scored - lifted).abs() < 1e-9 {
                        exact += 1;
                    }
                }
            }
            eprintln!(
                "p = {prime}: {exact} of {} exact, worst {worst:.4}",
                modulus * modulus
            );
            assert!(
                exact * 4 > (modulus * modulus) as usize,
                "p = {prime}: only {exact} of {} classes agree exactly",
                modulus * modulus
            );
        }
    }

    /// The `m₂` of a leading coefficient are those of the definition, taken
    /// with multiprecision roots and plain remainders: two band primes with
    /// a root in common give `p₁p₂`; and for a special prime `q` with a
    /// root `r_q` modulo `q²`, two band primes whose
    /// `i_p = (r_p − r_q)·q⁻² mod p²` agree give `p₁p₂q`.
    #[test]
    fn the_collisions_are_those_of_the_definition() {
        let n: BigUint = "1522605027922533360535618378132637429718068114961380688657908494580122963258952897654000350692006139"
            .parse()
            .expect("decimal");
        let d = 5usize;
        let band: Vec<u64> = rump::number_theory::primes_below(400)
            .into_iter()
            .filter(|&p| p >= 200)
            .collect();
        let specials: Vec<u64> = rump::number_theory::primes_below(3_000)
            .into_iter()
            .filter(|&p| p >= 400)
            .collect();
        let mut generator = crate::rng::seeded_rng(super::super::factor_bases::ROOT_SEED);
        let mut collisions = 0usize;
        for leading in (1..=20u64).map(|k| k * CONFIG.search.leading_step) {
            let d_leading = d as u64 * leading;
            let n_tilde = BigUint::from_u64(d as u64)
                .pow_u64(d as u64)
                .mul(&BigUint::from_u64(leading).pow_u64(d as u64 - 1))
                .mul(&n);
            let centre = n_tilde.nth_root_floor(d as u64);
            let mut coefficients = vec![BigInt::from_biguint(n_tilde).negated()];
            coefficients.resize(d, BigInt::zero());
            coefficients.push(BigInt::one());
            let power = PolyZ::new(coefficients);
            let mut roots = |q: u64| -> Vec<u64> {
                let square = q * q;
                power
                    .roots_mod_prime_power(&BigUint::from_u64(q), 2, &mut generator)
                    .into_iter()
                    .map(|y| (y.rem_u64(square) + square - centre.rem_u64(square)) % square)
                    .collect()
            };
            let of_band: Vec<(u64, Vec<u64>)> = band
                .iter()
                .filter(|&&p| !d_leading.is_multiple_of(p))
                .map(|&p| (p, roots(p)))
                .collect();
            let mut expected: Vec<u64> = Vec::new();
            for (a, (p1, first)) in of_band.iter().enumerate() {
                for (p2, second) in &of_band[a + 1..] {
                    let shared = first.iter().filter(|r| second.contains(r)).count();
                    expected.extend(std::iter::repeat_n(p1 * p2, shared));
                }
            }
            for &q in specials.iter().filter(|&&q| !d_leading.is_multiple_of(q)) {
                for r_q in roots(q) {
                    let shift = |p: u64, r_p: u64| -> u64 {
                        let square = u128::from(p * p);
                        let inverse = rump::modular::mod_inverse_u64(
                            (u128::from(q * q) % square) as u64,
                            square as u64,
                        )
                        .expect("coprime");
                        let difference =
                            (u128::from(r_p) + square - u128::from(r_q) % square) % square;
                        (difference * u128::from(inverse) % square) as u64
                    };
                    for (a, (p1, first)) in of_band.iter().enumerate() {
                        for (p2, second) in &of_band[a + 1..] {
                            for &r1 in first {
                                for &r2 in second {
                                    if shift(*p1, r1) == shift(*p2, r2) {
                                        expected.push(p1 * p2 * q);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // A pair wants `m₂` prime to `d·c_d`: the definition's are kept
            // where it is.
            expected.retain(|&m2| rump::number_theory::gcd_u64(m2 % d_leading, d_leading) == 1);
            let mut found: Vec<u64> = collision_pairs(&n, leading, d, &band, &specials)
                .into_iter()
                .map(|(_, m2)| m2.to_u64().expect("small fixture coefficient"))
                .collect();
            expected.sort_unstable();
            found.sort_unstable();
            assert_eq!(found, expected, "at a_d = {leading}");
            collisions += found.len();
        }
        assert!(
            collisions >= 4,
            "only {collisions} collisions among twenty leading coefficients"
        );
    }

    /// The screen and the optimisers are not tied to the quartic.
    #[test]
    fn collisions_bound_the_third_coefficient_by_the_band() {
        let n = parse("4684936175968850309315468074969774863604035090451538518254680952491021");
        let d = 5;
        let band: Vec<u64> = rump::number_theory::primes_below(400)
            .into_iter()
            .filter(|&p| p >= 200)
            .collect();
        let specials: Vec<u64> = rump::number_theory::primes_below(3_000)
            .into_iter()
            .filter(|&p| p >= 400)
            .collect();
        let mut pairs = 0;
        for leading in (1..=20u64).map(|k| k * CONFIG.search.leading_step) {
            for (m1, m2) in collision_pairs(&n, leading, d, &band, &specials) {
                let (f, g) = expand(&n, leading, &m2, &m1, d).expect("the pair expands");
                assert_eq!(g.coefficients()[1], BigInt::from_biguint(m2));
                let second = f.coefficients()[d - 1].abs();
                assert!(
                    second < BigUint::from_u64(d as u64 * leading),
                    "c_{{d−1}} = {second} at a_d = {leading}"
                );
                // The third coefficient is of the order of m₁/B², against
                // the 2006 construction's m₁; a bound of m₁/B leaves a wide
                // margin to the band's roots lying anywhere in [0, 4B²).
                let third = f.coefficients()[d - 2].abs().mul(&BigUint::from_u64(200));
                assert!(
                    third < m1.abs(),
                    "c_{{d−2}} = {} against m₁ = {m1} at a_d = {leading}",
                    f.coefficients()[d - 2]
                );
                pairs += 1;
            }
        }
        assert!(
            pairs >= 4,
            "only {pairs} collisions among twenty leading coefficients"
        );
    }

    /// Parameters no search can run are refused with why, before anything
    /// is built: a step of zero would never end the leading coefficients.
    #[test]
    fn parameters_no_search_can_run_are_refused_before_anything_is_built() {
        let n = parse("4684936175968850309315468074969774863604035090451538518254680952491021");
        let good = SearchParameters::for_digits(70);
        assert_eq!(good.check(), Ok(()));
        for (bad, what) in [
            (
                SearchParameters {
                    leading_step: 0,
                    ..good
                },
                "step",
            ),
            (SearchParameters { degree: 2, ..good }, "degree"),
            (
                SearchParameters {
                    leading_min: 10,
                    leading_max: 9,
                    ..good
                },
                "none",
            ),
            (
                SearchParameters {
                    leading_max: u64::MAX,
                    ..good
                },
                "i64",
            ),
            (
                SearchParameters {
                    leading_max: i64::MAX as u64,
                    ..good
                },
                "degree times leading",
            ),
            (
                SearchParameters {
                    prime_bound: 1,
                    ..good
                },
                "prime",
            ),
            (
                SearchParameters {
                    prime_bound: 2,
                    ..good
                },
                "prime",
            ),
            (
                SearchParameters {
                    special_primes: 0,
                    ..good
                },
                "special",
            ),
            (
                SearchParameters {
                    prime_bound: 1 << 31,
                    ..good
                },
                "2³¹",
            ),
            (
                SearchParameters {
                    special_first: good.special_primes_in_all(),
                    ..good
                },
                "words hold",
            ),
            (
                SearchParameters {
                    special_first: usize::MAX,
                    ..good
                },
                "words hold",
            ),
        ] {
            let why = bad.check().expect_err(what);
            assert!(why.contains(what), "{why}");
            assert!(Search::new(&n, bad, yardstick(), Parallelism::Available, &|| false).is_err());
        }
    }

    #[test]
    fn leading_counts_match_positive_multiples() {
        let schedule = SearchParameters::for_digits(70);
        let mut one = schedule;
        one.leading_min = 1;
        one.leading_max = 1;
        one.leading_step = 1;
        let per_leading = one.expected_a_special();
        for step in [0u64, 1, 2, 7] {
            for lower in [0u64, 1, 2, 8, 20] {
                for upper in [0u64, 1, 2, 8, 20] {
                    let mut parameters = schedule;
                    parameters.leading_step = step;
                    parameters.leading_min = lower;
                    parameters.leading_max = upper;
                    let expected = (1..=upper)
                        .filter(|a| *a >= lower && *a % step.max(1) == 0)
                        .count();
                    assert_eq!(
                        parameters.expected_a_special(),
                        expected as f64 * per_leading
                    );
                }
            }
        }
    }

    #[test]
    fn the_leading_product_bound_applies_only_to_searched_coefficients() {
        let parameters = SearchParameters {
            degree: 4,
            leading_step: (1 << 62) - 1,
            leading_max: 1 << 62,
            prime_bound: 3,
            special_primes: 1,
            ..SearchParameters::for_digits(70)
        };
        assert_eq!(parameters.check(), Ok(()));
        let overflowing = SearchParameters {
            leading_step: 1 << 62,
            ..parameters
        };
        assert!(overflowing.check().is_err());
        let empty = SearchParameters {
            leading_min: (1 << 62) + 1,
            leading_max: (1 << 62) + 1,
            ..overflowing
        };
        assert_eq!(empty.check(), Ok(()));
    }

    /// The special primes a search can take in all are there to take:
    /// the count is below that of the primes under the limit past the
    /// band, by the bound it is made from, which is held here to the
    /// primes themselves at limits small enough to list.
    #[test]
    fn the_special_primes_in_all_are_fewer_than_there_are() {
        for bits in [10u32, 16, 22] {
            let limit = 1u64 << bits;
            let primes = rump::number_theory::primes_below(limit).len() as f64;
            let bound = limit as f64 / (limit as f64).ln();
            assert!(bound < primes, "2^{bits}: {bound} against {primes}");
            assert!(bound > 0.8 * primes, "2^{bits}: a bound of no use");
        }
        let schedule = SearchParameters::for_digits(155);
        let in_all = schedule.special_primes_in_all();
        assert!(in_all > 90_000_000 && in_all < 105_097_565, "{in_all}");
        let last = SearchParameters {
            special_first: in_all - 1,
            special_primes: 1,
            ..schedule
        };
        assert_eq!(last.check(), Ok(()));
    }

    #[test]
    fn the_search_produces_quintic_candidates() {
        let n = parse("4684936175968850309315468074969774863604035090451538518254680952491021");
        let parameters = SearchParameters {
            degree: 5,
            leading_max: 600,
            special_primes: 64,
            ..SearchParameters::for_digits(70)
        };
        let found = search(&n, parameters, (40, 2), yardstick(), Parallelism::Available);
        assert!(!found.is_empty(), "no quintic candidates");
        let best = &found[0];
        assert_eq!(best.algebraic.degree(), Some(5));
        PolynomialPair::new(best.algebraic.clone(), best.rational.clone(), &n, best.skew)
            .expect("the best quintic holds");
    }

    /// Blocks of special primes partition a search: the candidates of
    /// two blocks are those of the one block over both, each once, the
    /// band's own pairs in the block that begins at the first special
    /// prime. And the search makes what its band is expected to
    /// ([`SearchParameters::expected_a_special`]): the count is within four
    /// standard deviations of the expectation, its variance the
    /// expectation's own, as of a count of rare events.
    #[test]
    fn blocks_of_special_primes_partition_the_search() {
        let n = parse("4684936175968850309315468074969774863604035090451538518254680952491021");
        let schedule = SearchParameters::for_digits(70);
        let block = |first: usize, count: usize| {
            let parameters = SearchParameters {
                special_first: first,
                special_primes: count,
                ..schedule
            };
            let search = Search::new(&n, parameters, yardstick(), Parallelism::Available, &|| {
                false
            })
            .expect("parameters admitted");
            let mut pairs: Vec<String> = search
                .raw
                .iter()
                .map(|raw| format!("{:?} {:?}", raw.f, raw.g))
                .collect();
            pairs.sort_unstable();
            pairs
        };
        let whole = block(0, 96);
        let mut parts = block(0, 32);
        parts.extend(block(32, 64));
        parts.sort_unstable();
        assert_eq!(parts, whole);
        let mut once = whole.clone();
        once.dedup();
        assert_eq!(once.len(), whole.len(), "a candidate made twice");
        // The collision formula counts seeds, not their additional square-divisor variants.
        let primes: Vec<_> = rump::number_theory::primes_below(2 * schedule.prime_bound)
            .into_iter()
            .filter(|&p| p >= schedule.prime_bound)
            .collect();
        let specials = special_block(2 * schedule.prime_bound, 0, 96);
        let seeds: usize = (1..)
            .map(|k| k * schedule.leading_step)
            .take_while(|&a| a <= schedule.leading_max)
            .filter(|&a| a >= schedule.leading_min)
            .map(|a| collision_pairs(&n, a, schedule.degree, &primes, &specials).len())
            .sum();
        let expected = 97.0 * schedule.expected_a_special();
        let spread = 4.0 * expected.sqrt();
        assert!(
            (seeds as f64 - expected).abs() <= spread,
            "{seeds} collision seeds where {expected:.1} are expected"
        );
    }

    /// A search called off deepens nothing: before its stages, no
    /// candidate is optimised; between them, the optimised are kept and
    /// none is root-sieved.
    #[test]
    fn a_search_called_off_leaves_its_pool_as_it_stands() {
        let n = parse("4684936175968850309315468074969774863604035090451538518254680952491021");
        let parameters = SearchParameters {
            degree: 5,
            leading_max: 600,
            special_primes: 64,
            ..SearchParameters::for_digits(70)
        };
        let at_once = Search::new(&n, parameters, yardstick(), Parallelism::Available, &|| {
            true
        })
        .expect("parameters admitted");
        assert_eq!(at_once.raw_count, 0, "a search called off built a raw pool");
        let mut search = Search::new(&n, parameters, yardstick(), Parallelism::Available, &|| {
            false
        })
        .expect("parameters admitted");
        search.deepen(40, 2, Parallelism::Available, &|| true);
        assert!(search.ranked().is_empty(), "a search called off optimised");
        let asked = std::cell::Cell::new(0usize);
        let after_one_stage = || {
            asked.set(asked.get() + 1);
            asked.get() > 1
        };
        search.deepen(40, 2, Parallelism::Available, &after_one_stage);
        assert!(
            !search.ranked().is_empty(),
            "the stage before the call-off is kept"
        );
        assert!(search.sieved.is_empty(), "a search called off root-sieved");
    }

    /// Both neighbouring degrees are searched only just past the midpoint.
    #[test]
    fn both_degrees_are_searched_only_past_the_midpoint() {
        for digits in [90, 95, 100, 105] {
            assert_eq!(degrees_for(digits), vec![4], "{digits} digits");
        }
        for digits in [110, 115] {
            assert_eq!(degrees_for(digits), vec![4, 5], "{digits} digits");
        }
        assert_eq!(degrees_for(125), vec![5], "125 digits");
    }

    fn parse(text: &str) -> BigUint {
        text.parse().expect("digits")
    }

    #[test]
    fn expansion_reproduces_n_with_a_tiny_second_coefficient() {
        // Raw candidates at a_d = 60 from the band and the first special
        // primes past it keep their common root through size and root
        // optimisation.
        let n = parse("4684936175968850309315468074969774863604035090451538518254680952491021");
        let parameters = SearchParameters::for_digits(70);
        let primes: Vec<u64> = rump::number_theory::primes_below(2 * parameters.prime_bound)
            .into_iter()
            .filter(|&q| q >= parameters.prime_bound)
            .collect();
        let specials = special_block(2 * parameters.prime_bound, 0, 64);
        let found = raw_candidates_for_leading(&n, 60, &primes, &specials, parameters, yardstick());
        assert!(!found.is_empty(), "no candidate for a_d = 60");
        for Raw { f, g, .. } in &found {
            let (f, g) = size_optimize(f, g, yardstick());
            let (f, g) = root_optimize(&f, &g, yardstick());
            let (p, m) = linear_parts(&g);
            assert_eq!(f.degree(), Some(4));
            // The optimiser keeps the common root, not the resultant: the
            // kernel lattice admits every multiple of n, and −f is the
            // same polynomial to the sieve.
            let value = f.homogeneous_at(&m, &p);
            assert!(!value.is_zero(), "F(m, p) vanished after size optimisation");
            assert!(
                value.rem_euclid(&n).is_zero(),
                "F(m, p) ≢ 0 (mod n) after size optimisation"
            );
            // The pair holds modulo n through the type's own checks.
            PolynomialPair::new(f.clone(), g.clone(), &n, None).expect("a Kleinjung pair holds");
        }
    }

    #[test]
    fn translation_keeps_the_common_root_and_rotation_too() {
        let f = PolyZ::from_i64_slice(&[7, -3, 5, 2]);
        let g = PolyZ::from_i64_slice(&[-11, 3]); // 3x − 11
        let t = BigInt::from_i64(5);
        let shifted = f.translate(&t);
        // f(x + t) at x = y − t equals f(y): check at a few points.
        for y in [-4i64, 0, 3, 17] {
            let y = BigInt::from_i64(y);
            assert_eq!(shifted.evaluate(&y.sub(&t)), f.evaluate(&y));
        }
        // The modulus this toy pair names is F(m, p) = |Res(f, g)| itself.
        let n = f.resultant(&g).magnitude().clone();
        let (f2, g2) = size_optimize(&f, &g, yardstick());
        // Whatever the optimiser did, the pair still names a root of n:
        // F₂(m₂, p₂) ≡ 0 (mod n) and is not zero. The resultant need not
        // equal n any more — the kernel lattice admits every multiple.
        let value = f2.resultant(&g2);
        assert!(!value.is_zero());
        assert!(value.rem_euclid(&n).is_zero(), "the common root was lost");
    }

    #[test]
    fn the_search_beats_the_leading_coefficient_base_m_on_the_yardstick() {
        // On the c70 integer the search's best must beat the quartic
        // base-m pair by Murphy's E.
        let n = parse("4684936175968850309315468074969774863604035090451538518254680952491021");
        let parameters = SearchParameters {
            leading_max: 1_200,
            special_primes: 4_000,
            ..SearchParameters::for_digits(70)
        };
        let found = search(&n, parameters, (40, 4), yardstick(), Parallelism::Available);
        assert!(
            found.len() > 10,
            "the search found only {} candidates",
            found.len()
        );
        let best = &found[0];
        let (_, base_m) = super::super::polynomial_selection::for_degree_with_leading(
            &n,
            4,
            5040,
            Parallelism::Available,
        )
        .expect("the base-m quartic");
        let base_e = super::super::polynomial_selection::murphy_e(
            base_m.algebraic(),
            base_m.rational(),
            yardstick(),
        );
        assert!(
            best.murphy_e > base_e,
            "search E {:.3e} is not above base-m E {base_e:.3e}",
            best.murphy_e
        );
        PolynomialPair::new(best.algebraic.clone(), best.rational.clone(), &n, None)
            .expect("the best candidate holds");
    }
}
