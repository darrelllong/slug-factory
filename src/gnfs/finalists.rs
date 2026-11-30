//! The finalist race: the best pairs sieved side by side until one is left.

use super::attempt::CHARACTERS;
use super::config::CONFIG;
use super::parameters::Parameters;
use super::plan::{expected_parameters, PairSource, ParametersSource, PlanRefused};
use super::polynomial_pair::PolynomialPair;
use super::probe::relation_target;
use super::skew::Skew;
use super::{
    factor_bases, lattice_geometry, lattice_sieve, polynomial_selection, relation,
    relation_collection, relation_need, special_q,
};
use crate::algorithms::number_field_sieve::SieveOverrides;
use crate::progress;
use crate::run::clock::user_seconds;
use crate::Parallelism;
use rump::BigUint;

impl std::fmt::Display for PlanRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OtherNumber => write!(f, "the pair was built for another number"),
            Self::Skew => write!(f, "the pair's skew is not representable"),
        }
    }
}

impl std::error::Error for PlanRefused {}

impl std::fmt::Display for PairSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Given => write!(f, "given"),
            Self::Raced => write!(f, "raced among candidates"),
            Self::Searched { deepened: false } => write!(f, "searched and raced"),
            Self::Searched { deepened: true } => write!(f, "searched, deepened and raced"),
        }
    }
}

impl std::fmt::Display for ParametersSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Named => write!(f, "named"),
            Self::Counted => write!(f, "named, the first q counted"),
            Self::Sampled { q } => write!(f, "sampled over {q} special q"),
            Self::Widened { from } => write!(f, "widened from attempt {from}'s"),
        }
    }
}

/// Which arms of the finalist race can still be the fastest, and the bound
/// that decided it. Each arm is the natural logarithm of its rate in every
/// block so far: a block is one band of one round, which every arm sieved,
/// and the rate is the block's relations a lattice it built. What a band's
/// `q` yield to one arm they yield to the others, so the rates are fitted
/// as an arm's effect plus a block's, and the spread left over, on
/// (arms − 1)(blocks − 1) degrees of freedom, bounds the difference of two
/// arms' means at Student's `t` (entropy's `student_t_quantile`). An arm stays
/// while its mean reaches the best mean less that bound. With zero degrees
/// of freedom there is no spread to read, and when the quantile
/// cannot be computed there is no bound: in both cases every arm stays and
/// the bound is infinite.
///
/// The rate is by the lattice and not by the second. The arms sieve one
/// region with bases to one pair of bounds, so a lattice costs each of them
/// the same to a few parts in a hundred, and a second is not the same from
/// one core to the next: on a host with two kinds of core, or two threads a
/// core, which cores a band's few lattices fell to moved a block's seconds
/// by more than the pairs differ. Relations a lattice are the same on
/// every host and at every count of workers, and so is the race.
///
/// The bound is simultaneous: the race compares every arm with the best at
/// every look, so the level `CONFIG.race.alpha` is divided among `field − 1`
/// comparisons over `CONFIG.race.most_rounds` looks (Bonferroni's union bound),
/// and under the model the fastest arm is cut in at most that fraction of
/// races. Bands as blocks give four observations a round, so the first look
/// comes after one round. A bound from the relations' Poisson error alone is
/// not used: the lattices of a band differ in yield by more than that.
fn contenders(rates: &[&[f64]], field: usize) -> Look {
    contenders_by(rates, field, entropy::math::student_t_quantile)
}

/// What one look at the arms found.
///
/// Two questions, two spreads. Whether to *cut* an arm is asked at
/// `CONFIG.race.alpha` spread over every comparison of every look, because cutting
/// the fastest arm is the error no later round undoes. Whether to *race on*
/// is asked of the same spread without that inflation: the stake is what a
/// rival is likely to beat the leader by, not the most the data cannot rule
/// out. Asked both with the simultaneous bound, a race among arms it
/// cannot separate runs to its last round.
struct Look {
    /// Whether each arm can still be the fastest, at the simultaneous bound.
    keep: Vec<bool>,
    /// One standard error of the difference of two arms' means — the same
    /// spread the cut is made at, without its quantile.
    error: f64,
}

/// [`contenders`] with the quantile function supplied.
fn contenders_by<E>(
    rates: &[&[f64]],
    field: usize,
    quantile: impl Fn(usize, f64) -> Result<f64, E>,
) -> Look {
    let arms = rates.len();
    let blocks = rates.iter().map(|arm| arm.len()).min().unwrap_or(0);
    let freedom = arms.saturating_sub(1) * blocks.saturating_sub(1);
    if freedom == 0 {
        return Look::unbounded(arms);
    }
    let arm_means: Vec<f64> = rates
        .iter()
        .map(|arm| arm[..blocks].iter().sum::<f64>() / blocks as f64)
        .collect();
    let block_means: Vec<f64> = (0..blocks)
        .map(|block| rates.iter().map(|arm| arm[block]).sum::<f64>() / arms as f64)
        .collect();
    let grand = arm_means.iter().sum::<f64>() / arms as f64;
    let squares: f64 = rates
        .iter()
        .zip(&arm_means)
        .map(|(arm, arm_mean)| {
            arm[..blocks]
                .iter()
                .zip(&block_means)
                .map(|(rate, block_mean)| (rate - arm_mean - block_mean + grand).powi(2))
                .sum::<f64>()
        })
        .sum();
    let comparisons = (field.max(2) - 1) * CONFIG.race.most_rounds;
    let probability = 1.0 - CONFIG.race.alpha / (2.0 * comparisons as f64);
    let Ok(t) = quantile(freedom, probability) else {
        return Look::unbounded(arms);
    };
    let error = (squares / freedom as f64).sqrt() * (2.0 / blocks as f64).sqrt();
    let bound = t * error;
    let best = arm_means.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Look {
        keep: arm_means.iter().map(|mean| mean + bound >= best).collect(),
        error,
    }
}

impl Look {
    /// No spread to read, so nothing can be cut and nothing is settled.
    fn unbounded(arms: usize) -> Self {
        Look {
            keep: vec![true; arms],
            error: f64::INFINITY,
        }
    }
}

/// Whether racing one more finalist is expected to save the run more
/// than it costs.
///
/// A finalist's score forecasts its rate, with an error the race itself
/// measures. `measured` is, for each finalist of its degree raced so far,
/// the logarithm of its score and of its rate a lattice over its first
/// round, and what a rate's logarithm stands above its score's by is the
/// finalist's residual. The next finalist passes `best`, the best rate
/// measured at any degree, if its residual passes what it needs for
/// that, and gains what it passes it by. That is read from the upper
/// tail of the residuals measured as the search reads its pool's
/// ([`polynomial_selection::Tail`]): the residuals above a threshold,
/// their excesses over it taken as exponential, give the chance of a
/// residual past the need and the mean of what it is past it by. That
/// part of `run`, the run's sieving, is what racing the finalist saves,
/// and racing it costs `cost`, its bases and its round, in the unit of
/// `run`. This is the search's own rule, a draw taken while it is
/// expected to save more than it costs
/// ([`polynomial_selection::Pool::next`]), with the finalists for draws.
///
/// The residuals are a degree's own, because the scores of two degrees
/// are not on one scale: at a size that searches two, the lower degree's
/// pairs score higher and yield less. And only the upper tail is read,
/// because the residuals are not symmetric: some pairs yield far less
/// than they score and none far more.
///
/// A degree's finalists come best score first, so the next one needs at
/// least the largest residual measured, which is past the threshold.
/// With no tail to read, the excesses all nought, the scores forecast
/// exactly and a finalist of a lower score is not worth racing.
///
/// The rule takes more finalists than it should where a round's
/// sampling error is not small beside the score's own: the residuals
/// are of one round's rates and hold both, so the gain is of the rate a
/// round will measure and not of the rate the run will have.
fn worth_racing(measured: &[(f64, f64)], best: f64, ln_score: f64, run: f64, cost: f64) -> bool {
    let mut residuals: Vec<f64> = measured.iter().map(|(score, rate)| rate - score).collect();
    residuals.sort_by(|a, b| b.total_cmp(a));
    let Some(tail) = polynomial_selection::Tail::above(
        &residuals,
        polynomial_selection::Pool::tail_count(residuals.len()),
    ) else {
        return false;
    };
    tail.mean_excess(best - ln_score, residuals.len()) * run > cost
}

/// Which of the finalists waiting join the race's next group.
///
/// `waiting` are their degrees and the logarithms of their scores, in
/// the order they wait, and `measured` the degree, the logarithm of the
/// score and of the first round's rate of each arm raced so far. Each
/// degree is a field of its own. Until a degree has the arms a tail is
/// read from ([`polynomial_selection::Pool::least_with_a_tail`]), its
/// finalists join unasked, as many as it still needs.
/// After that each is asked of ([`worth_racing`]), and no more of a
/// degree join at once than it has measured: what is read from a field
/// is used for as many again as it was read from, as the search's blocks
/// are ([`polynomial_selection::Pool::next`]). `run` and `cost` are
/// [`worth_racing`]'s.
fn joining(
    waiting: &[(usize, f64)],
    measured: &[(usize, f64, f64)],
    run: f64,
    cost: f64,
) -> Vec<bool> {
    let best = measured
        .iter()
        .map(|&(_, _, rate)| rate)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut joined: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    waiting
        .iter()
        .map(|&(degree, ln_score)| {
            let own: Vec<(f64, f64)> = measured
                .iter()
                .filter(|&&(of, _, _)| of == degree)
                .map(|&(_, score, rate)| (score, rate))
                .collect();
            let joined = joined.entry(degree).or_default();
            let unasked = polynomial_selection::Pool::least_with_a_tail().saturating_sub(own.len());
            let joins = if unasked > 0 {
                *joined < unasked
            } else {
                *joined < own.len() && worth_racing(&own, best, ln_score, run, cost)
            };
            *joined += usize::from(joins);
            joins
        })
        .collect()
}

/// How `arms` arms share `workers` workers in a round: the arms sieved at
/// once, as many as there are workers at the most, and the workers each
/// of them has. The two multiply to no more than the workers.
fn shares(workers: usize, arms: usize) -> (usize, usize) {
    let at_once = workers.min(arms).max(1);
    (at_once, (workers / at_once).max(1))
}

/// One round of `arms`, sieved at once on equal shares of the workers, so
/// that what the host does during the round it does to all of them; with
/// fewer workers than arms, as many at once as there are workers. The
/// arms' own threads only wait on their samples.
///
/// `scratches` is the race's sieve scratch, a set for each arm sieved at
/// once and in each one a worker's: an arm borrows a set for its round,
/// so the race holds a scratch a worker however many arms it has.
fn sieve_round(
    arms: &mut [Arm],
    bands: &[u64],
    parameters: &Parameters,
    workers: Parallelism,
    observer: &dyn progress::Observer,
    scratches: &mut Vec<Vec<lattice_sieve::Scratch>>,
) {
    let (at_once, share) = shares(workers.count(), arms.len());
    scratches.resize_with(at_once, Vec::new);
    for set in scratches.iter_mut() {
        set.truncate(share);
    }
    let share = Parallelism::Fixed(std::num::NonZeroUsize::new(share).expect("a worker at least"));
    for group in arms.chunks_mut(at_once) {
        let began = user_seconds();
        std::thread::scope(|scope| {
            for (arm, set) in group.iter_mut().zip(scratches.iter_mut()) {
                scope.spawn(move || arm.sample(bands, parameters, share, observer, set));
            }
        });
        // The arms of a group sieve as many special `q` each, at once, and
        // the process's user seconds over them are shared out in equal
        // parts: an allocation, not a measurement of each arm's own cost.
        let each = (user_seconds() - began) / group.len() as f64;
        for arm in group {
            arm.seconds += each;
            arm.round_worker_seconds = each;
        }
    }
}

/// The finalist race: successive elimination over stratified bands of
/// special `q`, the arms sieved side by side, decided by relations a
/// lattice.
///
/// `finalists` are pairs with their scores, each degree's best score
/// first. The first round admits them, a group at a time ([`joining`]):
/// a finalist joins while racing it is expected to save the run more
/// than it costs, and its bases are built when it joins. That cost and
/// the run's are in worker seconds, so a finalist worth about its cost
/// may join on one host and not on another; the arms that join are
/// ranked by the lattice on both.
///
/// Every round samples every arm on four bands across the run's `q` range,
/// at the parameters a run of this size is expected to take
/// ([`expected_parameters`]), all arms at once on equal shares of the
/// workers, each band resuming past the last `q` it drew. An arm leaves once
/// its mean rate falls further below the best than the blocks' spread
/// allows ([`contenders`]). The race ends when one arm is left, when the
/// lattices raced have cost what the choice still can (the spread times the
/// lattices the run will sieve, projected from the best arm's own sample
/// and used for nothing else), or after `CONFIG.race.most_rounds` rounds; the
/// best mean wins.
///
/// A single finalist is returned unraced; `None` when there is none, or when
/// no finalist's skew is representable. With no block measured by every
/// arm, the first finalist is returned.
///
/// A race called off chooses nothing: the observer is asked before the
/// arms are built and after each round's reports, and an arm's sweep
/// stops within its round.
pub(super) fn race_finalists(
    n: &BigUint,
    finalists: Vec<(f64, PolynomialPair)>,
    overrides: SieveOverrides,
    workers: Parallelism,
    observer: &dyn progress::Observer,
) -> Option<PolynomialPair> {
    if observer.called_off() {
        return None;
    }
    if finalists.len() <= 1 {
        return finalists.into_iter().next().map(|(_, pair)| pair);
    }
    // Search scores, the arms' sieving and the reported `E` use the same
    // expected parameters.
    let parameters = expected_parameters(n, overrides);
    let yardstick = parameters.yardstick();
    let of = finalists.len();
    let bands = race_bands(&parameters);
    let mut waiting: Vec<(usize, (f64, PolynomialPair))> =
        finalists.into_iter().enumerate().collect();
    let mut arms: Vec<Arm> = Vec::new();
    let mut scratches: Vec<Vec<lattice_sieve::Scratch>> = Vec::new();
    // The lattices the race has sieved, over every arm.
    let mut raced = 0usize;
    // The first round, which admits the arms.
    loop {
        // What the arms so far say of the finalists waiting: each one's
        // score against its rate over the round, the run's sieving at the
        // best of them, and what an arm has cost, its bases and its
        // round. Both in user seconds, since bases are not lattices.
        let measured: Vec<(usize, f64, f64)> = arms
            .iter()
            .filter_map(|arm| Some((arm.pair.degree(), arm.ln_score, arm.round_mean()?)))
            .collect();
        let run = arms
            .iter()
            .filter(|arm| arm.round_mean().is_some())
            .max_by(|a, b| a.round_mean().partial_cmp(&b.round_mean()).expect("means"))
            .map_or(f64::INFINITY, Arm::sieve_worker_seconds);
        let cost = arms
            .iter()
            .map(|arm| arm.built + arm.round_worker_seconds)
            .sum::<f64>()
            / arms.len().max(1) as f64;
        let asked: Vec<(usize, f64)> = waiting
            .iter()
            .map(|(_, (score, pair))| (pair.degree(), score.ln()))
            .collect();
        let joins = joining(&asked, &measured, run, cost);
        if !joins.contains(&true) {
            break;
        }
        // A finalist whose skew is not representable builds no arm, and
        // the next group is asked for without it.
        let mut group: Vec<Arm> = Vec::new();
        let mut passed = Vec::with_capacity(waiting.len());
        for ((index, (score, pair)), joins) in waiting.into_iter().zip(joins) {
            if joins {
                group.extend(Arm::new(pair, score, index, &parameters, workers));
            } else {
                passed.push((index, (score, pair)));
            }
        }
        waiting = passed;
        sieve_round(
            &mut group,
            &bands,
            &parameters,
            workers,
            observer,
            &mut scratches,
        );
        for arm in &mut group {
            raced += arm.last_round.1;
            arm.take_need(&parameters);
            arm.report(1, of, yardstick, observer);
        }
        arms.extend(group);
        if observer.called_off() {
            return None;
        }
    }
    if arms.len() <= 1 {
        return arms.pop().map(|arm| arm.pair);
    }
    // The comparisons the race's level is divided among are of the arms
    // that joined, not of the finalists that waited.
    let field = arms.len();
    let mut round = 1usize;
    loop {
        // Blocks every arm measured join the comparison; a band one of
        // them could not sieve ends it.
        let (blocks, complete) = paired_blocks(
            &arms
                .iter()
                .map(|arm| arm.round_rates.as_slice())
                .collect::<Vec<_>>(),
        );
        for (arm, blocks) in arms.iter_mut().zip(blocks) {
            arm.log_rates.extend(blocks);
        }
        if !complete {
            break;
        }
        let look = contenders(
            &arms
                .iter()
                .map(|arm| arm.log_rates.as_slice())
                .collect::<Vec<_>>(),
            field,
        );
        arms = arms
            .into_iter()
            .zip(look.keep)
            .filter_map(|(arm, kept)| kept.then_some(arm))
            .collect();
        // What the choice can still cost: what a surviving arm is likely to
        // beat the best mean by, over the run's sieving at the best arm's
        // last round. Once the rounds have cost that, another cannot pay for
        // itself, and the best mean is taken.
        //
        // `error` and not `bound`: the simultaneous bound is the spread at
        // which an arm cannot be cut, which is a deliberate overestimate of
        // the difference, and using it here asks the race to keep paying
        // until it can rule out a gap far larger than any it is seeing.
        let best = arms
            .iter()
            .max_by(|a, b| a.mean().total_cmp(&b.mean()))
            .expect("the best mean stays");
        if arms.len() <= 1
            || round >= CONFIG.race.most_rounds
            || look.error * best.sieve_lattices() <= raced as f64
        {
            break;
        }
        sieve_round(
            &mut arms,
            &bands,
            &parameters,
            workers,
            observer,
            &mut scratches,
        );
        round += 1;
        for arm in &mut arms {
            raced += arm.last_round.1;
            arm.take_need(&parameters);
            arm.report(round, of, yardstick, observer);
        }
        if observer.called_off() {
            return None;
        }
    }
    // With no block measured there is no evidence to rank by, and the
    // first finalist stands.
    let rates: Vec<&[f64]> = arms.iter().map(|arm| arm.log_rates.as_slice()).collect();
    let chosen = race_winner(&rates).unwrap_or(0);
    arms.into_iter().nth(chosen).map(|arm| arm.pair)
}

/// The bands a race samples: the run's q range, roughly, begins at the
/// first q and ends well inside the base, and the bands begin at the
/// first q and an eighth, a quarter and three eighths of the way from it
/// to the algebraic bound.
fn race_bands(parameters: &Parameters) -> Vec<u64> {
    let q_lower = parameters.q_lower();
    let reach = parameters.algebraic_bound.saturating_sub(q_lower) / CONFIG.race.reach_share;
    (0..CONFIG.race.bands)
        .map(|k| q_lower + reach * k / CONFIG.race.bands)
        .collect()
}

/// One finalist in a race: its pair, bases and skew, built once, and
/// what its rounds have measured.
struct Arm {
    pair: PolynomialPair,
    skew: Skew,
    bases: factor_bases::Bases,
    relations: usize,
    seconds: f64,
    /// The logarithm of the score it came with.
    ln_score: f64,
    /// The process's user seconds its bases took.
    built: f64,
    /// Its place among the finalists, for the report.
    index: usize,
    /// Per band, by its first q: where the band's next sample starts.
    resume: std::collections::HashMap<u64, u64>,
    /// The natural logarithm of the arm's rate, relations a lattice
    /// built, in each block: each band of each round, in the order
    /// sieved, where every arm measured it ([`paired_blocks`]).
    log_rates: Vec<f64>,
    /// The last round's log rate a band, `None` where the band built no
    /// lattice.
    round_rates: Vec<Option<f64>>,
    /// The last round's relations and the special `q` they came from.
    last_round: (Vec<relation::Relation>, usize),
    /// The last round's worker seconds: the process's user seconds over
    /// the arms sieved at once with this one, an arm's part
    /// ([`sieve_round`]), whatever share of the pool the round ran on.
    round_worker_seconds: f64,
    /// The run's need by the last round ([`relation_target`]), taken
    /// once a round for the report and the budget alike.
    need: relation_need::Need,
}

impl Arm {
    /// The arm for `pair`, the `index`-th finalist, with its bases built;
    /// `None` where the pair's skew is not representable, since no lattice
    /// could be built for it.
    fn new(
        pair: PolynomialPair,
        score: f64,
        index: usize,
        parameters: &Parameters,
        workers: Parallelism,
    ) -> Option<Self> {
        let skew = lattice_geometry::exact_skew(&pair).ok()?;
        let began = user_seconds();
        let bases = factor_bases::build(
            &pair,
            parameters.rational_bound,
            parameters.algebraic_bound,
            CHARACTERS,
            workers,
        );
        let built = user_seconds() - began;
        Some(Self {
            pair,
            skew,
            bases,
            relations: 0,
            seconds: 0.0,
            ln_score: score.ln(),
            built,
            index,
            resume: std::collections::HashMap::new(),
            log_rates: Vec::new(),
            round_rates: Vec::new(),
            last_round: (Vec::new(), 0),
            round_worker_seconds: 0.0,
            need: relation_need::Need::NONE,
        })
    }

    /// One round on `share` workers: a sample on every band, each resuming
    /// past the last q the band drew. A band's sweep stops within a round
    /// when the run is called off: what it built by then is its block,
    /// and with nothing built the block is unmeasured.
    /// `scratches` is the sieve scratch lent for the round, a worker's each.
    fn sample(
        &mut self,
        bands: &[u64],
        parameters: &Parameters,
        share: Parallelism,
        observer: &dyn progress::Observer,
        scratches: &mut Vec<lattice_sieve::Scratch>,
    ) {
        let (mut sampled, mut spent) = (Vec::new(), 0usize);
        self.round_rates.clear();
        for &start in bands {
            let plan = parameters.lattice_plan(self.skew.clone());
            let (pair, bases) = (&self.pair, &self.bases);
            let run = relation_collection::sweep(
                pair,
                bases,
                &plan,
                self.resume.get(&start).copied().unwrap_or(start),
                share,
                // The sample the statistic needs, whatever the share: on a
                // wide host workers stand idle for the band's few lattices,
                // and the round costs what it costs on a narrow one.
                relation_collection::first_qs(CONFIG.race.q_per_round, |lower, wanted| {
                    special_q::special_qs(pair.algebraic(), bases, lower, wanted)
                }),
                &progress::CallOff(observer),
                scratches,
            );
            self.relations += run.relations.len();
            // A block is a measurement only if the band built a lattice.
            self.round_rates.push((run.built > 0).then(|| {
                ((run.relations.len() as f64 + CONFIG.race.anscombe_offset) / run.built as f64).ln()
            }));
            self.resume.insert(start, run.highest_q.saturating_add(1));
            spent += run.attempted;
            sampled.extend(run.relations);
        }
        self.last_round = (sampled, spent);
    }

    /// The run's need by the last round, from the round's own mix of large
    /// primes.
    fn take_need(&mut self, parameters: &Parameters) {
        let (sampled, spent) = &self.last_round;
        self.need = relation_target(*parameters, &self.bases, sampled, *spent);
    }

    /// The run's sieving at the last round, in lattices: the relations the
    /// run needs at the round's relations a lattice. Lattices and not
    /// seconds: the same on every host, however many threads it has or how
    /// loaded it is.
    fn sieve_lattices(&self) -> f64 {
        let (sampled, spent) = &self.last_round;
        if sampled.is_empty() {
            return f64::INFINITY;
        }
        self.need.relations * *spent as f64 / sampled.len() as f64
    }

    /// The run's sieving at the last round, in worker seconds: its
    /// lattices at the round's worker seconds a lattice.
    fn sieve_worker_seconds(&self) -> f64 {
        let (sampled, spent) = &self.last_round;
        finalist_projection(self.need, sampled.len(), *spent, self.round_worker_seconds)
            .sieve_seconds
    }

    /// The mean of the last round's log rates, where every band of it
    /// built a lattice.
    fn round_mean(&self) -> Option<f64> {
        let rates: Option<Vec<f64>> = self.round_rates.iter().copied().collect();
        let rates = rates.filter(|rates| !rates.is_empty())?;
        Some(rates.iter().sum::<f64>() / rates.len() as f64)
    }

    /// The mean of the log rates over the blocks every arm measured.
    fn mean(&self) -> f64 {
        self.log_rates.iter().sum::<f64>() / self.log_rates.len() as f64
    }

    /// The arm's sieve cost by its last round, reported beside the rate
    /// the race ranks by ([`finalist_projection`]).
    fn report(
        &self,
        round: usize,
        of: usize,
        yardstick: polynomial_selection::Yardstick,
        observer: &dyn progress::Observer,
    ) {
        let (sampled, spent) = &self.last_round;
        let projected =
            finalist_projection(self.need, sampled.len(), *spent, self.round_worker_seconds);
        observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::FinalistSieved {
                finalist: self.index + 1,
                of,
                round,
                score: polynomial_selection::quality(self.pair.algebraic()),
                murphy_e: polynomial_selection::murphy_e(
                    self.pair.algebraic(),
                    self.pair.rational(),
                    yardstick,
                ),
                relations: self.relations,
                seconds: self.seconds,
                need: projected.need.relations,
                columns: projected.need.columns,
                sieve_seconds: projected.sieve_seconds,
            },
        );
    }
}

/// The blocks of one race round that every arm measured, each arm's in band
/// order, and whether they were all of the round's: a band some arm could
/// not sieve is dropped for every arm, so that the blocks stay paired.
fn paired_blocks(round: &[&[Option<f64>]]) -> (Vec<Vec<f64>>, bool) {
    let bands = round.iter().map(|rates| rates.len()).min().unwrap_or(0);
    let longest = round.iter().map(|rates| rates.len()).max().unwrap_or(0);
    let measured: Vec<bool> = (0..bands)
        .map(|band| round.iter().all(|rates| rates[band].is_some()))
        .collect();
    let blocks = round
        .iter()
        .map(|rates| {
            (0..bands)
                .filter(|&band| measured[band])
                .map(|band| rates[band].expect("measured by every arm"))
                .collect()
        })
        .collect();
    (blocks, bands == longest && measured.iter().all(|&m| m))
}

/// The arm of highest mean log rate over the paired blocks, or `None` when
/// no block was measured.
fn race_winner(log_rates: &[&[f64]]) -> Option<usize> {
    if log_rates.iter().any(|rates| rates.is_empty()) {
        return None;
    }
    let mean = |rates: &[f64]| rates.iter().sum::<f64>() / rates.len() as f64;
    (0..log_rates.len()).max_by(|&a, &b| mean(log_rates[a]).total_cmp(&mean(log_rates[b])))
}

/// A finalist's sieve cost projected from one round of the race.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Projection {
    /// The run's need by the round's sample.
    need: relation_need::Need,
    /// CPU seconds of sieving to that need.
    sieve_seconds: f64,
}

/// A finalist's sieve cost by one round, in CPU seconds: the lattices to
/// `need` (the round's `lattices` for its `sampled` relations, scaled) at
/// the round's worker seconds a lattice. How long the pool takes over them
/// is not said: that depends on how much of the pool the sieve keeps busy.
/// A round with no relations, or a need no count of relations meets,
/// projects no finite cost.
///
/// The need is of distinct relations and the yield is the round's raw
/// yield, so a relation found again on a later lattice counts as found:
/// the probe's fresh-relation accounting is not applied here yet.
fn finalist_projection(
    need: relation_need::Need,
    sampled: usize,
    lattices: usize,
    worker_seconds: f64,
) -> Projection {
    let sieve_seconds = if sampled == 0 || lattices == 0 || !need.relations.is_finite() {
        f64::INFINITY
    } else {
        let lattices_needed = need.relations * lattices as f64 / sampled as f64;
        lattices_needed * worker_seconds / lattices as f64
    };
    Projection {
        need,
        sieve_seconds,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A round's arms share the workers so that the scratch it holds, a
    /// worker's for each worker of each arm sieved at once, is never more
    /// than a scratch a worker: with more arms than workers each sieves on
    /// one, and with fewer each has its share and none is left over to
    /// count twice.
    #[test]
    fn a_round_holds_a_scratch_a_worker_at_the_most() {
        assert_eq!(shares(12, 32), (12, 1));
        assert_eq!(shares(12, 8), (8, 1));
        assert_eq!(shares(12, 6), (6, 2));
        assert_eq!(shares(12, 5), (5, 2));
        assert_eq!(shares(12, 1), (1, 12));
        assert_eq!(shares(1, 4), (1, 1));
        for workers in 1..=64 {
            for arms in 1..=96 {
                let (at_once, share) = shares(workers, arms);
                assert!(at_once * share <= workers && at_once <= arms && share >= 1);
            }
        }
    }

    /// A finalist is raced while it is expected to pay. Four raced, of
    /// one score, with residuals 0.4, 0.2, 0 and −0.1: the tail is the two
    /// above nought, at a scale of 0.3. A finalist of that score needs the
    /// best's 0.4 and gains `(2/4)·0.3·e^{−4/3}`, 0.03954; one scoring 0.3
    /// lower needs 0.7 and gains `(2/4)·0.3·e^{−7/3}`, 0.01455. Each is
    /// worth racing before a run just long enough for that and not before
    /// one just short of it. And where the scores have forecast the rates
    /// exactly there is no tail, and no lower score is worth racing.
    #[test]
    fn a_finalist_is_raced_while_it_is_expected_to_pay() {
        let measured = [(0.0, 0.4), (0.0, 0.2), (0.0, 0.0), (0.0, -0.1)];
        let (best, cost) = (0.4, 32.0);
        let level = 0.5 * 0.3 * (-4.0f64 / 3.0).exp();
        assert!((level - 0.03954).abs() < 1e-5);
        assert!(worth_racing(
            &measured,
            best,
            0.0,
            1.01 * cost / level,
            cost
        ));
        assert!(!worth_racing(
            &measured,
            best,
            0.0,
            0.99 * cost / level,
            cost
        ));
        let lower = 0.5 * 0.3 * (-7.0f64 / 3.0).exp();
        assert!((lower - 0.01455).abs() < 1e-5);
        assert!(worth_racing(
            &measured,
            best,
            -0.3,
            1.01 * cost / lower,
            cost
        ));
        assert!(!worth_racing(
            &measured,
            best,
            -0.3,
            0.99 * cost / lower,
            cost
        ));
        // No tail: the forecast is exact, and a lower score is not raced
        // however long the run.
        let exact = [(0.0, 0.5), (-0.25, 0.25), (-0.5, 0.0), (-0.75, -0.25)];
        assert!(!worth_racing(&exact, 0.5, -1.0, f64::INFINITY, 32.0));
    }

    /// Each degree is a field of its own. With nothing measured, four of
    /// each join unasked, in the order they wait. With four of each
    /// measured, the quartics scoring higher and yielding less by far, a
    /// quintic is forecast by the quintics' residuals and a quartic by
    /// the quartics'; and of five quintics equally worth racing, the four
    /// join that the quintics measured allow.
    #[test]
    fn the_finalists_of_two_degrees_join_by_their_own_degrees() {
        let waiting: Vec<(usize, f64)> = (0..12).map(|k| (4 + k % 2, -0.01 * k as f64)).collect();
        let first = joining(&waiting, &[], f64::INFINITY, 0.0);
        assert_eq!(
            first,
            [true, true, true, true, true, true, true, true, false, false, false, false]
        );
        // Quartics: residuals −0.6, −0.8, −1 and −1.1. Quintics: 0.4, 0.2,
        // 0 and −0.1. Each degree's tail is its two best, over the third,
        // at a scale of 0.3, and the best rate is a quintic's, 0.4.
        let measured = [
            (4, 0.0, -0.6),
            (4, 0.0, -0.8),
            (4, 0.0, -1.0),
            (4, 0.0, -1.1),
            (5, 0.0, 0.4),
            (5, 0.0, 0.2),
            (5, 0.0, 0.0),
            (5, 0.0, -0.1),
        ];
        let waiting = [
            (4, 0.0),
            (5, 0.0),
            (5, 0.0),
            (4, 0.0),
            (5, 0.0),
            (5, 0.0),
            (5, 0.0),
        ];
        // A quintic needs 0.4 and gains 0.03954; a quartic needs 0.4 too,
        // which is 1.4 past the quartics' threshold of −1, and gains
        // `(2/4)·0.3·e^{−14/3}`, 0.00141. A run of a thousand pays a cost
        // of 32 by the first and not by the second; one of thirty
        // thousand pays it by both.
        let next = joining(&waiting, &measured, 1000.0, 32.0);
        assert_eq!(next, [false, true, true, false, true, true, false]);
        let long = joining(&waiting, &measured, 30_000.0, 32.0);
        assert_eq!(long, [true, true, true, true, true, true, false]);
    }

    #[test]
    fn an_empty_round_has_no_finite_worker_cost() {
        let (pair, _) = super::super::polynomial_pair::from_resultant(
            rump::polynomial::PolyZ::from_i64_slice(&[9, 0, 0, 1]),
            rump::polynomial::PolyZ::from_i64_slice(&[-10, 1]),
        );
        let parameters = Parameters {
            rational_bound: 32,
            algebraic_bound: 32,
            ..Parameters::for_digits(4)
        };
        let mut arm = Arm::new(
            pair,
            1.0,
            0,
            &parameters,
            Parallelism::Fixed(std::num::NonZeroUsize::new(1).expect("one")),
        )
        .expect("arm");
        arm.last_round.1 = 1;
        arm.need = relation_need::Need {
            relations: 1_000.0,
            columns: 900.0,
        };
        for seconds in [0.0, 1.0] {
            arm.round_worker_seconds = seconds;
            assert_eq!(arm.sieve_worker_seconds(), f64::INFINITY);
        }
    }

    #[test]
    fn a_finalist_projection_is_the_cpu_seconds_to_the_need() {
        // 1 000 relations needed, 100 found on 50 lattices for 200 worker
        // seconds: 500 lattices at 4 worker seconds each.
        let need = relation_need::Need {
            relations: 1_000.0,
            columns: 900.0,
        };
        let projected = finalist_projection(need, 100, 50, 200.0);
        assert_eq!(projected.need, need);
        assert!((projected.sieve_seconds - 2_000.0).abs() < 1e-9);
        // No relations, or no finite need: no finite cost.
        assert_eq!(
            finalist_projection(need, 0, 50, 200.0).sieve_seconds,
            f64::INFINITY
        );
        assert_eq!(
            finalist_projection(need, 100, 0, 200.0).sieve_seconds,
            f64::INFINITY
        );
        let none = finalist_projection(relation_need::Need::NONE, 100, 50, 200.0);
        assert_eq!(none.sieve_seconds, f64::INFINITY);
    }

    /// A quantile that cannot be computed eliminates no arm.
    #[test]
    fn a_numerical_failure_keeps_every_finalist() {
        let fastest = [0.01, -0.41, 0.30];
        let slower = [-0.51, -0.90, -0.20];
        let rates = [&fastest[..], &slower[..], &slower[..]];
        let look = contenders(&rates, 3);
        assert_eq!(
            look.keep,
            [true, false, false],
            "the healthy quantile eliminates"
        );
        let look = contenders_by(&rates, 3, |_, _| Err(()));
        assert_eq!(look.keep, [true, true, true]);
        assert!(look.error.is_infinite());
    }

    /// Blocks shift every arm's rate alike and leave the residual spread to
    /// bound the arms: the arm a tenth slower leaves, the one a fiftieth slower
    /// stays, at the Student's `t` bound the level implies. Too few degrees of
    /// freedom keep every arm.
    #[test]
    fn a_finalist_leaves_only_when_its_blocks_say_it_cannot_be_the_fastest() {
        let fastest = [0.01, -0.41, 0.30];
        let tenth_slower = [-0.11, -0.50, 0.21];
        let fiftieth_slower = [-0.02, -0.41, 0.27];
        let look = contenders(&[&fastest[..], &tenth_slower[..], &fiftieth_slower[..]], 3);
        assert_eq!(look.keep, [true, false, true]);
        let quantile = entropy::math::student_t_quantile(4, 1.0 - 0.05 / (2.0 * 2.0 * 16.0))
            .expect("a quantile in range");
        assert!((7.4..7.8).contains(&quantile), "the quantile {quantile}");
        // Six residuals of a hundredth: a sum of squares of six
        // ten-thousandths.
        let residual = (0.0006f64 / 4.0).sqrt();
        let expected = residual * (2.0f64 / 3.0).sqrt();
        // The cut is made at `quantile * error`; the stop is made at `error`.
        assert!(
            (look.error / expected - 1.0).abs() < 1e-6,
            "the error {} against {expected}",
            look.error
        );
        let look = contenders(
            &[&fastest[..1], &tenth_slower[..1], &fiftieth_slower[..1]],
            3,
        );
        assert_eq!(look.keep, [true, true, true]);
        assert!(look.error.is_infinite());
        let look = contenders(&[&fastest[..2], &tenth_slower[..2]], 3);
        assert_eq!(look.keep, [true, true]);
        // Four residuals of ±0.0075, on one degree of freedom:
        // sqrt(4 * 0.0075² / 1) * sqrt(2 / 2) = 0.015.
        assert!((look.error / 0.015 - 1.0).abs() < 1e-6);
    }

    /// A race block counts only where every arm measured it, and with none
    /// there is no winner: one arm's bands all unbuilt, every arm's, a band
    /// lost after complete rounds, and a built band that found nothing.
    #[test]
    fn a_race_ranks_only_blocks_every_arm_measured() {
        // A built band with no relations is a measurement, ln(½/t).
        let empty_band = (CONFIG.race.anscombe_offset / 2.0).ln();
        let (blocks, complete) =
            paired_blocks(&[&[Some(1.0), Some(empty_band)], &[Some(0.5), Some(0.25)]]);
        assert!(complete);
        assert_eq!(blocks, vec![vec![1.0, empty_band], vec![0.5, 0.25]]);

        // One arm built nothing: no block is paired, and nothing ranks it.
        let (blocks, complete) = paired_blocks(&[&[None, None], &[Some(-0.7), Some(-0.6)]]);
        assert!(!complete);
        assert!(blocks.iter().all(Vec::is_empty));
        let rates: Vec<&[f64]> = blocks.iter().map(Vec::as_slice).collect();
        assert_eq!(race_winner(&rates), None, "an unmeasured arm must not win");

        // No arm built anything.
        let (blocks, complete) = paired_blocks(&[&[None], &[None]]);
        assert!(!complete);
        assert!(blocks.iter().all(Vec::is_empty));

        // After a complete round, a band lost by one arm is dropped for both;
        // the earlier blocks and the band both arms measured decide, here
        // reversing the earlier order.
        let mut history = vec![vec![-1.0, -1.1], vec![-0.4, -0.5]];
        let (blocks, complete) = paired_blocks(&[&[Some(5.0), None], &[Some(-0.3), Some(-0.2)]]);
        assert!(!complete);
        for (arm, more) in history.iter_mut().zip(blocks) {
            arm.extend(more);
        }
        assert_eq!(history, vec![vec![-1.0, -1.1, 5.0], vec![-0.4, -0.5, -0.3]]);
        let rates: Vec<&[f64]> = history.iter().map(Vec::as_slice).collect();
        assert_eq!(race_winner(&rates), Some(0));
    }

    /// The bound is simultaneous: in 4 000 synthetic races of sixteen rounds,
    /// the fastest of eight arms, a hundredth ahead under noise of a tenth, is
    /// cut in at most one race in twenty.
    #[test]
    fn the_fastest_arm_is_cut_in_fewer_than_one_race_in_twenty() {
        struct Normal(u64);
        impl Normal {
            fn uniform(&mut self) -> f64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                ((self.0 >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
            }
            fn next(&mut self) -> f64 {
                (-2.0 * self.uniform().ln()).sqrt() * (std::f64::consts::TAU * self.uniform()).cos()
            }
        }
        let mut normal = Normal(0x53d5_c33a_7924_516d);
        let trials = 4_000;
        let mut cut = 0usize;
        for _ in 0..trials {
            let mut arms: Vec<(usize, Vec<f64>)> = (0..8).map(|i| (i, Vec::new())).collect();
            for _ in 0..CONFIG.race.most_rounds {
                for (i, rates) in &mut arms {
                    for _ in 0..4 {
                        rates.push(if *i == 0 { 0.01 } else { 0.0 } + 0.10 * normal.next());
                    }
                }
                let look = contenders(
                    &arms.iter().map(|(_, r)| r.as_slice()).collect::<Vec<_>>(),
                    8,
                );
                if arms
                    .iter()
                    .zip(&look.keep)
                    .any(|((i, _), kept)| *i == 0 && !*kept)
                {
                    cut += 1;
                    break;
                }
                arms = arms
                    .into_iter()
                    .zip(look.keep)
                    .filter_map(|(arm, kept)| kept.then_some(arm))
                    .collect();
                if arms.len() == 1 {
                    break;
                }
            }
        }
        println!("the fastest arm was cut in {cut} of {trials} races");
        assert!(
            cut * 20 <= trials,
            "the fastest arm was cut in {cut} of {trials} races"
        );
    }
}
