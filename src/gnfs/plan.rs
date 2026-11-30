//! The plan of a run: the pair and the parameters, chosen once and told to
//! every host.

use super::attempt::CHARACTERS;
use super::config::CONFIG;
use super::finalists::race_finalists;
use super::parameters::Parameters;
use super::polynomial_pair::PolynomialPair;
use super::probe::projected_sieve;
use super::skew::Skew;
use super::{factor_bases, lattice_geometry, polynomial_selection, recount};
use crate::algorithms::number_field_sieve::{SieveOverrides, SievePlan};
use crate::progress;
use crate::run::clock::user_seconds;
use crate::Parallelism;
use rump::BigUint;

/// `pair` under `parameters`, whole: what a share needs to sieve as the
/// parameters would here.
pub(super) fn sieve_plan(pair: PolynomialPair, parameters: &Parameters) -> SievePlan {
    SievePlan {
        pair,
        rational_bound: parameters.rational_bound,
        algebraic_bound: parameters.algebraic_bound,
        region: parameters.i_bound,
        rows: parameters.j_bound,
        q_lower: parameters.q_lower(),
        rational_cap: parameters.rational_cap,
        algebraic_cap: parameters.algebraic_cap,
        pair_bits: parameters.pair_bits,
        tolerance: parameters.tolerance,
        floor: parameters.floor,
        merge_bound: parameters.merge_bound,
    }
}

/// The sample-sieve cap, threaded from the options into [`super::attempt::search`] as its
/// own type so a bare `Option<usize>` in the signature cannot be mistaken
/// for any other count. It caps the special `q` of the one attempt a sample
/// makes, once the plan is chosen, and holds the parameters as named: the
/// selection and the finalist race that choose the pair are not capped by
/// it, and run as they would for a run.
#[derive(Clone, Copy)]
pub(super) struct SampleCap(pub(super) Option<usize>);

/// The plan a run sieves by, admitted once by [`choose`]: the pair, its
/// exact skew, the parameters, and where each came from. Every attempt
/// consumes it unchanged; a widened attempt, or a sample's cap, is a new
/// plan with its own provenance, made by the methods here and nowhere
/// else.
#[derive(Clone, Debug)]
pub(super) struct Plan {
    pub(super) pair: PolynomialPair,
    pub(super) skew: Skew,
    pub(super) parameters: Parameters,
    pub(super) pair_from: PairSource,
    pub(super) parameters_from: ParametersSource,
}

/// Where a plan's pair came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PairSource {
    /// Given by the caller and taken as it is.
    Given,
    /// Raced here among pairs searched elsewhere.
    Raced,
    /// Searched here and raced; `deepened` when the deeper search was
    /// priced and its winner taken.
    Searched { deepened: bool },
}

/// Where a plan's parameters came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParametersSource {
    /// Each named by the caller or taken from the schedule; nothing was
    /// measured for them.
    Named,
    /// As [`Self::Named`], but for the first special `q`, which was
    /// counted ([`recount::least_first_q`]).
    Counted,
    /// A sample: the plan as it was, its `q` budget cut to `q`.
    Sampled { q: usize },
    /// Widened from the plan of attempt `from`, which found no split.
    Widened { from: usize },
}

/// Why no plan could be made for a pair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanRefused {
    /// The pair was built for another number: its root means nothing
    /// modulo this one.
    OtherNumber,
    /// The pair's skew is not representable, so no lattice can be built
    /// for it at any parameters.
    Skew,
}

impl Plan {
    /// The plan for `pair` under what `overrides` name and the schedule
    /// for `n`, admitted: the pair built for `n` and its skew
    /// representable. The one boundary every plan passes. A pair given
    /// passes it before anything is done with it; a pair raced among
    /// candidates or searched passes it as the race's winner, after the
    /// scoring and the sample sieving that chose it, the candidates having
    /// been filtered for `n` by the race and the searched pairs built for
    /// `n` by the search.
    ///
    /// # Errors
    ///
    /// [`PlanRefused`].
    fn admitted(
        n: &BigUint,
        pair: PolynomialPair,
        overrides: SieveOverrides,
        pair_from: PairSource,
    ) -> Result<Self, PlanRefused> {
        if !pair.holds_for(n) {
            return Err(PlanRefused::OtherNumber);
        }
        let skew = lattice_geometry::exact_skew(&pair).map_err(|_| PlanRefused::Skew)?;
        Ok(Self {
            pair,
            skew,
            parameters: Parameters::of(n, overrides),
            pair_from,
            parameters_from: ParametersSource::Named,
        })
    }

    /// The plan for a pair the caller gives: [`Self::admitted`] with the
    /// pair given, nothing searched, raced or sieved.
    ///
    /// # Errors
    ///
    /// [`PlanRefused`].
    pub(super) fn given(
        n: &BigUint,
        pair: PolynomialPair,
        overrides: SieveOverrides,
    ) -> Result<Self, PlanRefused> {
        Self::admitted(n, pair, overrides, PairSource::Given)
    }

    /// This plan from the first special `q` the count chose.
    fn counted(self, q: u64) -> Self {
        Self {
            parameters: self.parameters.with_first_q(q),
            parameters_from: ParametersSource::Counted,
            ..self
        }
    }

    /// This plan with its `q` budget cut to `q`: a sample of the run.
    pub(super) fn sampled(self, q: usize) -> Self {
        Self {
            parameters: Parameters {
                q_budget: q,
                ..self.parameters
            },
            parameters_from: ParametersSource::Sampled { q },
            ..self
        }
    }

    /// The plan of the attempt after `from`, which found no split: the
    /// same pair at widened parameters.
    pub(super) fn widened(self, from: usize) -> Self {
        Self {
            parameters: self.parameters.widened(),
            parameters_from: ParametersSource::Widened { from },
            ..self
        }
    }

    /// Where the plan came from, for the attempt's milestone.
    pub(super) fn provenance(&self) -> String {
        format!(
            "the pair {}, the parameters {}",
            self.pair_from, self.parameters_from
        )
    }
}

/// The pair a run sieves, its skew, and the parameters it sieves at.
///
/// Split out of [`super::attempt::search`] because these choices must be made once and told
/// to every machine of a distributed collection, and because a coordinator
/// wants them without sieving for them ([`super::number_field_sieve_plan`]).
pub(super) fn choose(
    n: &BigUint,
    parallelism: Parallelism,
    observer: &dyn progress::Observer,
    sample: SampleCap,
    overrides: SieveOverrides,
    imported: Option<&PolynomialPair>,
    candidates: &[PolynomialPair],
) -> Option<Plan> {
    // An imported pair is taken as given. Candidates are raced, the search's
    // work having been done elsewhere. Otherwise the selection searches as
    // far as the run repays and a sample sieve races its finalists, since
    // the score that ranks them is in error by some parts in a hundred.
    let (pair, pair_from) = match imported {
        Some(pair) => (pair.clone(), PairSource::Given),
        None if !candidates.is_empty() => (
            race_candidates(n, candidates, overrides, parallelism, observer)?,
            PairSource::Raced,
        ),
        None => {
            let (pair, deepened) = select_and_race(n, overrides, parallelism, observer)?;
            (pair, PairSource::Searched { deepened })
        }
    };
    // Admitted once, before any parameter is chosen: the pair for `n`, and
    // its skew representable, since no lattice can be built for an
    // unrepresentable skew at any parameters and there is nothing to widen
    // towards.
    let mut plan = match Plan::admitted(n, pair, overrides, pair_from) {
        Ok(plan) => plan,
        Err(refused) => {
            observer.observe(
                progress::Algorithm::NumberFieldSieve,
                progress::Milestone::RunFailed {
                    reason: refused.to_string(),
                },
            );
            return None;
        }
    };
    // The parameters are the schedule's, in the compact shape from the
    // size that begins at ([`expected_parameters`]), their two bounds
    // divided between the sides for this pair ([`Parameters::balanced`]),
    // unless the caller named the region or a bound, or asked for a
    // sample, which measures what was named. They are not chosen by timed
    // probes: where both were run whole, the schedule's cost less.
    let whole = sample.0.is_none();
    if whole && !shaped_by_caller(overrides) {
        plan.parameters = expected_parameters(n, overrides).balanced(&plan.pair);
    }
    // The first special `q` by count, where the caller named none: the one
    // the plan's own parameters need the fewest lattices from.
    if whole && overrides.q_lower.is_none() {
        let bases = factor_bases::build(
            &plan.pair,
            plan.parameters.rational_bound,
            plan.parameters.algebraic_bound,
            CHARACTERS,
            parallelism,
        );
        let first_q = recount::least_first_q(
            &plan.pair,
            &bases,
            plan.parameters,
            &plan.skew,
            parallelism,
            observer,
        );
        plan = plan.counted(first_q);
    }
    observer.observe(
        progress::Algorithm::NumberFieldSieve,
        progress::Milestone::PolynomialChosen {
            degree: plan.pair.degree(),
            skew: plan.skew.as_f64(),
            pair: plan.pair.to_cado(n),
            score: polynomial_selection::quality(plan.pair.algebraic()),
            murphy_e: polynomial_selection::murphy_e(
                plan.pair.algebraic(),
                plan.pair.rational(),
                expected_parameters(n, overrides).yardstick(),
            ),
        },
    );

    Some(plan)
}

/// The selection: the search's first block, further blocks for as long as
/// the run they serve repays them, and the finalists of all of it raced
/// once. With the winner, whether the search went past its first block.
///
/// After each block the pool says whether a further one is expected to
/// save the sieve more than it costs, and how large
/// ([`polynomial_selection::Pool::priced`]), in the process's user
/// seconds throughout. The sieve is projected by one probe of the pool's
/// best pair, at the parameters a run of this size is expected to take
/// ([`expected_parameters`], [`projected_sieve`]), and taken in inverse
/// proportion to the best `E` after that; only the largest block is
/// taken on a projection so carried, and a smaller one or the search's
/// end on a projection made for the best pair it has. A search whose
/// special primes or caps the overrides name is made as named and not
/// priced. The base-m families stand in when the search certifies
/// nothing.
fn select_and_race(
    n: &BigUint,
    overrides: SieveOverrides,
    workers: Parallelism,
    observer: &dyn progress::Observer,
) -> Option<(PolynomialPair, bool)> {
    if observer.called_off() {
        return None;
    }
    let began = user_seconds();
    let yardstick = expected_parameters(n, overrides).yardstick();
    let selection =
        match polynomial_selection::Selection::start(n, workers, &overrides, yardstick, &|| {
            observer.called_off()
        }) {
            Ok(selection) => selection,
            Err(reason) => {
                observer.observe(
                    progress::Algorithm::NumberFieldSieve,
                    progress::Milestone::RunFailed { reason },
                );
                return None;
            }
        };
    let fallback = || {
        let finalists = polynomial_selection::fallback_pairs(n, workers);
        race_candidates(n, &finalists, overrides, workers, observer).map(|pair| (pair, false))
    };
    let Some(mut selection) = selection else {
        return fallback();
    };
    let named = overrides.search_special_first.is_some()
        || overrides.search_special_primes.is_some()
        || overrides.search_keep.is_some()
        || overrides.search_root_optimize.is_some();
    let mut finalists = selection.finalists(workers, &|| observer.called_off());
    let mut spent = user_seconds() - began;
    if observer.called_off() {
        return None;
    }
    let mut deepened = false;
    // The last projection of the sieve, with the best `E` the pool had then.
    let mut kept: Option<(f64, f64)> = None;
    // A search the overrides name is made as named, and is not priced.
    if !named {
        loop {
            let pool = polynomial_selection::Pool {
                seconds: spent,
                ..selection.pool()
            };
            let priced = pool.priced(kept, || {
                let (_, best) = finalists.first()?;
                let skew = lattice_geometry::exact_skew(best).ok()?;
                let parameters = priced_parameters(n, overrides, best);
                let run = projected_sieve(best, &skew, parameters, workers, observer);
                (run.is_finite() && run > 0.0).then_some(run)
            });
            kept = priced.kept;
            let block = match priced.next.within(selection.room()) {
                polynomial_selection::Next::Block(block) => Some(block),
                polynomial_selection::Next::Enough => None,
            };
            observer.observe(
                progress::Algorithm::NumberFieldSieve,
                progress::Milestone::SearchPriced {
                    spent,
                    sieve: priced.sieve,
                    block,
                },
            );
            let Some(block) = block else {
                break;
            };
            let began = user_seconds();
            if selection
                .extend(block, workers, &|| observer.called_off())
                .is_err()
            {
                break;
            }
            finalists = selection.finalists(workers, &|| observer.called_off());
            spent += user_seconds() - began;
            deepened = true;
            if observer.called_off() {
                return None;
            }
        }
    }
    if finalists.is_empty() {
        return fallback();
    }
    race_finalists(n, finalists, overrides, workers, observer).map(|pair| (pair, deepened))
}

/// Whether the caller named the region or a bound. A plan so shaped is
/// sieved as named, at the schedule's split of the bounds.
fn shaped_by_caller(overrides: SieveOverrides) -> bool {
    overrides.region_bound.is_some()
        || overrides.rational_bound.is_some()
        || overrides.algebraic_bound.is_some()
}

/// The parameters a search's pool is priced at for its `best` pair: as the
/// plan takes them for the pair it chooses.
pub(super) fn priced_parameters(
    n: &BigUint,
    overrides: SieveOverrides,
    best: &PolynomialPair,
) -> Parameters {
    let expected = expected_parameters(n, overrides);
    if shaped_by_caller(overrides) {
        expected
    } else {
        expected.balanced(best)
    }
}

/// The parameters a run of `n` is expected to sieve at, before any is
/// measured: the caller's named shape, otherwise the compact shape from
/// `CONFIG.schedule.compact_from_digits` and the schedule's row below.
pub(super) fn expected_parameters(n: &BigUint, overrides: SieveOverrides) -> Parameters {
    let row = Parameters::of(n, overrides);
    if !shaped_by_caller(overrides) && n.digit_count(10) >= CONFIG.schedule.compact_from_digits {
        row.compact().with_overrides(overrides)
    } else {
        row
    }
}

/// The race over pairs searched elsewhere: the slices' finalists of a
/// search split across machines, raced once here. Pairs not for `n` are
/// dropped, the rest scored by `E′` under the run's yardstick, and the
/// race takes them best first for as long as one more is worth its round.
/// Nothing is deepened: the slices were searched to their own depth.
fn race_candidates(
    n: &BigUint,
    candidates: &[PolynomialPair],
    overrides: SieveOverrides,
    workers: Parallelism,
    observer: &dyn progress::Observer,
) -> Option<PolynomialPair> {
    let yardstick = expected_parameters(n, overrides).yardstick();
    let mut scored: Vec<(f64, &PolynomialPair)> = candidates
        .iter()
        .filter(|pair| pair.holds_for(n))
        .map(|pair| {
            (
                polynomial_selection::murphy_e_prime(pair.algebraic(), pair.rational(), yardstick),
                pair,
            )
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let finalists = scored
        .into_iter()
        .map(|(score, pair)| (score, pair.clone()))
        .collect();
    race_finalists(n, finalists, overrides, workers, observer)
}
