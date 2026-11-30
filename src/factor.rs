//! Complete factorization with caller-selected or size-selected methods.
//!
//! Each divisor search returns *a* divisor, not a prime one. The driver puts
//! the cheap tests ahead of the expensive search:
//!
//! 1. **Trial division** by every prime below 2¹⁶, each valuation stripped by
//!    rump's [`remove_factor`]. A word-sized remainder per prime beats rho's
//!    `√p`-step walk for any `p` this small, and it removes the factors of two
//!    that Montgomery form cannot accept.
//! 2. **Primality** by Baillie–PSW at every node. This ends the recursion, and
//!    must precede rho, which cannot tell it is splitting a prime.
//! 3. **Perfect powers** by exact integer roots. Rho may recover a proper
//!    power of `p` from `n = pᵏ`, including by replay after a batch gcd of
//!    `n`; [`BigUint::nth_root_floor`] extracts a perfect power directly.
//! 4. **The selected policy**: [`FactorMethod::Auto`] runs budgeted rho, then
//!    a sieve chosen by the cofactor's size, and decides again after every
//!    split. A forced method gets the three checks above but never falls
//!    through to another expensive algorithm.
//!
//! The result separates what was factored from what was not, so an unsplit
//! composite is never listed among the primes.

use std::sync::OnceLock;

use rump::BigUint;

use rump::number_theory::{is_probable_prime_bpsw, remove_factor};

use crate::algorithms::number_field_sieve::{
    NumberFieldSieveOptions, PolynomialPair, SieveOverrides,
};
use crate::algorithms::quadratic_sieve::QuadraticSieveOptions;
use crate::gnfs::number_field_sieve_with;
use crate::progress;
use crate::qs::quadratic_sieve_with;
use crate::rho::pollard_rho_bounded;
use crate::rng;
use crate::run::protocol::Solver;
use crate::Parallelism;
use rump::random::RandomSource;
use std::path::Path;

/// Map evaluations rho may spend before the sieve takes over, by the number
/// of decimal digits in the cofactor.
///
/// Rho checks for a modest factor before the sieve. It can exhaust the
/// allowance even when one exists; unsuccessful work is overhead before
/// the sieve. Each allowance was historically priced near a quarter of an
/// older sieve's time at that size, assuming about ten million map
/// evaluations a second. Those timings do not derive the present budget;
/// see [`RHO_BUDGETS`].
///
/// Under the random-map heuristic, `k²` is a factor-size scale for `k`
/// evaluations, not a detection cutoff. The gcd calendar and replay also
/// affect whether a proper factor is returned within the allowance.
fn rho_budget(digits: usize) -> u64 {
    RHO_BUDGETS
        .iter()
        .find(|&&(through, _)| digits <= through)
        .map_or(RHO_BUDGET_PAST_TABLE, |&(_, budget)| budget)
}

/// Rho's budget in map evaluations, each row serving the digit counts up to
/// and including its first field.
///
/// Each was priced at a quarter of the quadratic sieve's run time at that
/// size, at about ten million evaluations a second, against a sieve older
/// than the present one: a kept choice, not a current calibration.
const RHO_BUDGETS: [(usize, u64); 8] = [
    (29, 15_000),
    (34, 20_000),
    (39, 40_000),
    (44, 120_000),
    (49, 500_000),
    (54, 1_500_000),
    (59, 3_000_000),
    (64, 10_000_000),
];

/// Rho's budget past the last row of [`RHO_BUDGETS`], priced the same way.
const RHO_BUDGET_PAST_TABLE: u64 = 30_000_000;

/// Trial division covers every prime strictly below this bound.
///
/// 2¹⁶ costs 6 542 word-sized remainders, and with the `p² > remaining`
/// cutoff it settles every cofactor below 2³² outright. Afterwards every
/// prime factor exceeds 2¹⁶, so `n = mᵏ` forces `k < log₂(n)/16`.
const TRIAL_LIMIT: usize = 1 << 16;

/// Bits guaranteed in the base of any perfect power reaching the rho stage,
/// since trial division has removed every factor below `2^TRIAL_BITS`.
const TRIAL_BITS: usize = TRIAL_LIMIT.trailing_zeros() as usize;

/// The default rho seed. Fixed, so the same input yields the same search,
/// which is not to say the same time. An arbitrary value; any fixed seed
/// would serve.
///
/// A caller who wants another seed builds a generator with
/// [`crate::rng::seeded_rng`] and passes it to [`factor_with_rng`].
pub(crate) const DEFAULT_SEED: u64 = 0x5fac_7081_1234_5678;

/// The largest size, in bits, at which the automatic profile selects the
/// quadratic sieve; GNFS above it.
///
/// On balanced semiprimes measured through 72 digits, QS took less time than GNFS
/// at every size it factored, so
/// the crossover is put where QS stopped succeeding, not at a time
/// threshold: 238 bits is the largest balanced semiprime, 72 digits, QS
/// factored when measured, and at 74 digits it exhausted its factor base
/// while GNFS still returned. A measured case on one shape, not a crossover
/// shown for every input.
const AUTO_QS_VALIDATED_MAX_BITS: usize = 238;

const AUTO_SIEVE_PROFILE: [(usize, FactorMethod); 2] = [
    (AUTO_QS_VALIDATED_MAX_BITS, FactorMethod::QuadraticSieve),
    (usize::MAX, FactorMethod::NumberFieldSieve),
];

/// Which expensive method a complete-factorization run may use.
///
/// Universal trial division, probable-prime classification, and
/// perfect-power extraction run under every variant. A forced method applies
/// to every composite cofactor produced by recursion and never falls back to
/// another method. The standalone one-divisor functions remain available for
/// expert composition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FactorMethod {
    /// Bounded rho insurance, then a sieve selected from each cofactor's size.
    ///
    /// The quadratic sieve through 238 bits (about 72 digits), where it is far
    /// faster; the general number field sieve above, where QS runs out of
    /// factor base and GNFS still succeeds.
    #[default]
    Auto,
    /// Bounded Pollard rho only.
    ///
    /// The driver gives rho a finite size-based budget so the call always
    /// returns. Use [`crate::pollard_rho`] for an unbounded one-divisor search.
    PollardRho,
    /// The multiple-polynomial quadratic sieve only.
    QuadraticSieve,
    /// The general number field sieve only.
    NumberFieldSieve,
}

/// What a caller may choose about a full factorization.
///
/// There is no seed here: [`factor_with_rng`] takes a generator as well, and
/// would have to ignore it. Seeds belong to [`crate::rng::seeded_rng`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FactorOptions {
    /// The method policy applied independently to every composite cofactor.
    pub method: FactorMethod,
    /// How much of the machine the sieve stage may use.
    ///
    /// Rho is single-threaded; both sieves honor this ceiling. The driver runs
    /// one expensive stage at a time, so sibling cofactors never multiply the
    /// thread budget.
    pub parallelism: Parallelism,
    /// Number-field-sieve parameter overrides, for measurement; the default
    /// is the size schedule.
    pub sieve_overrides: SieveOverrides,
    /// A polynomial pair for the number field sieve to use instead of
    /// selecting one; `None` selects. Used only for the `n` it holds for, so
    /// a cofactor selects its own.
    pub polynomial: Option<PolynomialPair>,
    /// The number field sieve runs the run protocol ([`crate::run`]) with
    /// this process as coordinator, resumed where a run is there; `None`
    /// runs it here and keeps nothing.
    pub run: Option<RunOptions>,
}

/// Where and how the run protocol runs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunOptions {
    /// The run's directory; a cofactor's is below it.
    pub directory: std::path::PathBuf,
    /// The hosts; empty, this one alone. This host is the coordinator's,
    /// and works too, whether it is named or not.
    pub hosts: Vec<String>,
    /// The `ssh` command and options; empty, `ssh`.
    pub ssh: Vec<String>,
    /// The `factor` command on the other hosts; empty, this binary's path,
    /// at the lowest priority, since a host named may be shared.
    pub factor: String,
    /// The solver forced; `None` lets the run choose. Wiedemann with no
    /// slices, `slices: 0`, is a slice a host and eight at the most,
    /// counted here once the hosts are known, this one among them.
    pub solver: Option<crate::run::protocol::Solver>,
    /// Whether the run's bulk stays after its answer.
    pub keep: bool,
    /// Hosts given up: their undecided attempts are dropped and redone.
    pub abandon: Vec<String>,
    /// Whether a crashed run found in the directory is to be taken up.
    pub resume: bool,
    /// An expert's memory allowance in bytes for every worker, `--memory`;
    /// `None` leaves each worker to the memory its system reports.
    pub memory: Option<u64>,
}

/// Why a concrete method was attempted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactorAttemptReason {
    /// The caller forced this method in [`FactorOptions`].
    Forced,
    /// [`FactorMethod::Auto`] gave bounded rho its inexpensive first chance.
    AutomaticRhoInsurance,
    /// [`FactorMethod::Auto`] selected a sieve from the current cofactor size.
    AutomaticSizeSelection,
    /// The work directory holds this number's run, crashed, and `--resume`
    /// takes it up: the run's own sieve, whatever the policy.
    Resumed,
}

/// The verified disposition of one method attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactorAttemptOutcome {
    /// The method returned a proper divisor and exact cofactor.
    ProperSplit,
    /// The method ran to its end without a divisor: a bounded search
    /// exhausted, a sieve that found no dependency that splits, or a run
    /// that finished with no split. What the method did not say of its own
    /// ending it reported to the observer, not here.
    NoDivisor,
    /// The method returned a candidate that failed proper-divisor validation.
    RejectedCandidate,
    /// The method could not run or did not finish: a run refused its
    /// directory, its pair or its settings, or was stopped. Why is
    /// [`FactorAttempt::failure`]; what was searched before a stop is in
    /// the run's directory, and nothing of it here.
    Failed,
}

/// One ordered method attempt made during complete factorization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactorAttempt {
    cofactor: BigUint,
    method: FactorMethod,
    reason: FactorAttemptReason,
    outcome: FactorAttemptOutcome,
    /// Why a [`FactorAttemptOutcome::Failed`] attempt failed.
    failure: Option<String>,
}

impl FactorAttempt {
    /// The composite cofactor presented to the method.
    #[must_use]
    pub fn cofactor(&self) -> &BigUint {
        &self.cofactor
    }

    /// The concrete method attempted; never [`FactorMethod::Auto`].
    #[must_use]
    pub fn method(&self) -> FactorMethod {
        self.method
    }

    /// Why this method was selected.
    #[must_use]
    pub fn reason(&self) -> FactorAttemptReason {
        self.reason
    }

    /// What remained after validating the method's candidate divisor.
    #[must_use]
    pub fn outcome(&self) -> FactorAttemptOutcome {
        self.outcome
    }

    /// Why the attempt failed, for a [`FactorAttemptOutcome::Failed`] one.
    #[must_use]
    pub fn failure(&self) -> Option<&str> {
        self.failure.as_deref()
    }
}

/// The outcome of a factorization attempt.
///
/// The lists are read through accessors so their invariants (ascending order,
/// multiplicity, resolved versus unresolved) cannot be broken by a caller.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Factorization {
    factors: Vec<BigUint>,
    composites: Vec<BigUint>,
}

impl Factorization {
    /// The probable-prime factors, with multiplicity, ascending.
    ///
    /// Each passed Baillie–PSW, which is deterministic below 2⁶⁴ and a
    /// probable-prime test above it. Nothing here is a primality proof.
    #[must_use]
    pub fn probable_prime_factors(&self) -> &[BigUint] {
        &self.factors
    }

    /// The parts that were not resolved into primes, ascending.
    ///
    /// Cofactors the selected policy could not split, and zero, which is no
    /// product of primes in any arrangement. Under a forced policy this may
    /// mean the one selected method declined; under automatic policy it means
    /// both bounded rho and the size-selected sieve declined.
    #[must_use]
    pub fn unresolved_composites(&self) -> &[BigUint] {
        &self.composites
    }

    /// Whether every part was resolved into primes.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.composites.is_empty()
    }

    /// Whether the parts multiply back to `n`.
    ///
    /// It says only that the product is `n`, not that the parts are prime.
    /// Cheap next to the search, so worth asserting on every result.
    #[must_use]
    pub fn recomposes(&self, n: &BigUint) -> bool {
        let product = self
            .factors
            .iter()
            .chain(self.composites.iter())
            .fold(BigUint::one(), |acc, part| acc.mul(part));
        product == *n
    }
}

/// A complete-factorization result together with its ordered method trace.
///
/// The trace records which concrete methods saw which cofactors, why each was
/// selected, and whether its candidate was a proper divisor. [`factor`],
/// [`factor_with`], and [`factor_with_rng`] return only the
/// [`Factorization`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FactorRun {
    factorization: Factorization,
    attempts: Vec<FactorAttempt>,
    refusals: Vec<Refusal>,
}

/// A cofactor the work directory refused before any method saw it: it
/// holds a run the protocol does not take up for the cofactor, or a
/// record it cannot read. No method was selected or run for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    cofactor: BigUint,
    why: String,
}

impl Refusal {
    /// The cofactor refused.
    #[must_use]
    pub fn cofactor(&self) -> &BigUint {
        &self.cofactor
    }

    /// Why the directory refused it.
    #[must_use]
    pub fn why(&self) -> &str {
        &self.why
    }
}

/// What a traced factorization keeps besides its result.
#[derive(Default)]
struct Trace {
    attempts: Vec<FactorAttempt>,
    refusals: Vec<Refusal>,
}

impl FactorRun {
    fn traced(factorization: Factorization, trace: Option<Trace>) -> Self {
        let trace = trace.unwrap_or_default();
        Self {
            factorization,
            attempts: trace.attempts,
            refusals: trace.refusals,
        }
    }

    /// The cofactors the work directory refused before any method saw
    /// them, in order, each with why. They are among the unresolved
    /// composites, and no attempt here is theirs.
    #[must_use]
    pub fn refusals(&self) -> &[Refusal] {
        &self.refusals
    }

    /// The mathematical factorization result.
    #[must_use]
    pub fn factorization(&self) -> &Factorization {
        &self.factorization
    }

    /// Consume the run and return only its mathematical result.
    #[must_use]
    pub fn into_factorization(self) -> Factorization {
        self.factorization
    }

    /// Concrete method attempts in recursive execution order.
    #[must_use]
    pub fn attempts(&self) -> &[FactorAttempt] {
        &self.attempts
    }
}

/// Factors `n` completely, using [`FactorMethod::Auto`].
///
/// One factors into the empty product. Zero is no product of primes, so it
/// comes back as a single unresolved part: [`Factorization::is_complete`] is
/// false and the parts still multiply back to zero.
///
/// Bounded rho runs first, then a sieve chosen by the cofactor's size. Force
/// a method or limit cores through [`FactorOptions`]; use
/// [`factor_run_with`] to get the selection trace as well.
///
/// ```
/// use factoring::factor;
/// use rump::BigUint;
///
/// let n = BigUint::from_u64(1_234_567_890);
/// let result = factor(&n);
/// assert!(result.is_complete() && result.recomposes(&n));
///
/// let shown: Vec<String> =
///     result.probable_prime_factors().iter().map(BigUint::to_string).collect();
/// assert_eq!(shown, ["2", "3", "3", "5", "3607", "3803"]);
/// ```
#[must_use]
pub fn factor(n: &BigUint) -> Factorization {
    factor_with(n, &FactorOptions::default())
}

/// [`factor`], with the caller choosing the policy.
///
/// Rho runs from the fixed default seed, so this is reproducible. To choose
/// the seed, use [`factor_with_rng`].
#[must_use]
pub fn factor_with(n: &BigUint, options: &FactorOptions) -> Factorization {
    factor_internal(
        n,
        options,
        &mut rng::seeded_rng(DEFAULT_SEED),
        false,
        &progress::Silent,
    )
    .into_factorization()
}

/// [`factor`], driven by a caller-supplied generator.
///
/// Any rump [`RandomSource`] will do. The seed selects the polynomials rho
/// tries, so a composite one seed fails to split usually yields to another:
/// use [`crate::rng::seeded_rng`] for a reproducible seed, or
/// [`crate::rng::os_seeded_rng`] for a fresh one.
#[must_use]
pub fn factor_with_rng(
    n: &BigUint,
    options: &FactorOptions,
    rng: &mut impl RandomSource,
) -> Factorization {
    factor_internal(n, options, rng, false, &progress::Silent).into_factorization()
}

/// Observable [`factor_with`]: factors with the fixed default seed, keeps the
/// ordered method-attempt trace, and reports sieve milestones to `observer`
/// while the run is still going.
///
/// Pass [`crate::progress::Silent`] when only the trace is wanted.
#[must_use]
pub fn factor_run_with(
    n: &BigUint,
    options: &FactorOptions,
    observer: &dyn progress::Observer,
) -> FactorRun {
    factor_internal(
        n,
        options,
        &mut rng::seeded_rng(DEFAULT_SEED),
        true,
        observer,
    )
}

/// Observable [`factor_with_rng`]: factors with caller-owned randomness,
/// keeps the ordered method-attempt trace, and reports sieve milestones to
/// `observer` while the run is still going.
#[must_use]
pub fn factor_run_with_rng(
    n: &BigUint,
    options: &FactorOptions,
    rng: &mut impl RandomSource,
    observer: &dyn progress::Observer,
) -> FactorRun {
    factor_internal(n, options, rng, true, observer)
}

/// Shared driver. Ordinary calls do not construct or clone trace records.
fn factor_internal(
    n: &BigUint,
    options: &FactorOptions,
    rng: &mut impl RandomSource,
    collect_trace: bool,
    observer: &dyn progress::Observer,
) -> FactorRun {
    let mut result = Factorization::default();
    let mut trace = collect_trace.then(Trace::default);
    if n.is_zero() {
        // Zero has no factorization; reporting it unresolved keeps the parts
        // multiplying back to n.
        result.composites.push(n.clone());
        return FactorRun::traced(result, trace);
    }
    if n.is_one() {
        return FactorRun::traced(result, trace);
    }

    // The answer a work directory keeps for `n` is admitted before anything
    // is done: its parts are taken on, a prime standing and a composite
    // factored, so a complete answer costs no search and a partial one only
    // its residual's.
    let mut driver = Driver {
        rng,
        options,
        trace: &mut trace,
        observer,
    };
    match admit_work(n, options, observer) {
        Ok(Admitted::Answer(parts)) => driver.take_on(parts, &mut result),
        Ok(Admitted::Resume(run)) => {
            driver.sieve_in_run(run, n, FactorAttemptReason::Resumed, &mut result);
        }
        Ok(Admitted::Nothing) => {
            let cofactor = trial_divide(n, &mut result.factors);
            driver.split(&cofactor, &mut result);
        }
        Err(why) => driver.refused(n, why, &mut result),
    }

    result.factors.sort();
    result.composites.sort();
    FactorRun::traced(result, trace)
}

/// Divides out every prime below [`TRIAL_LIMIT`], returning the cofactor.
///
/// Stops early once the trial prime squared exceeds what is left: at that
/// point no factor below the bound remains, so the cofactor is one or prime.
fn trial_divide(n: &BigUint, found: &mut Vec<BigUint>) -> BigUint {
    #[cfg(test)]
    TRIAL_DIVISIONS.with(|count| count.set(count.get() + 1));
    let mut remaining = n.clone();
    for &prime in small_primes() {
        // prime < 2^16, so its square fits a word and cannot exceed a
        // remaining cofactor that does not.
        if remaining.to_u64().is_some_and(|word| prime * prime > word) {
            break;
        }
        // The word-sized remainder is the cheap filter; `remove_factor` is
        // entered only on a hit.
        if remaining.rem_u64(prime) == 0 {
            let divisor = BigUint::from_u64(prime);
            let (cofactor, exponent) = remove_factor(&remaining, &divisor);
            remaining = cofactor;
            found.extend(std::iter::repeat_n(divisor, exponent));
        }
    }
    remaining
}

#[cfg(test)]
thread_local! {
    /// Trial divisions run on this thread, so that a test can count the
    /// preprocessing a kept answer costs: once a distinct part, and not
    /// again on its residual.
    static TRIAL_DIVISIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };

    /// Method attempts made on this thread, so that a test can count the
    /// searches a kept answer saves: none where the directory keeps the
    /// whole.
    static SEARCHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Trial divisions run on this thread so far.
#[cfg(test)]
pub(crate) fn trial_divisions() -> u64 {
    TRIAL_DIVISIONS.with(std::cell::Cell::get)
}

/// Method attempts made on this thread so far.
#[cfg(test)]
pub(crate) fn searches() -> u64 {
    SEARCHES.with(std::cell::Cell::get)
}

/// The driver of one factorization: what every step of it shares. The
/// caller's randomness, the policy, the trace where one is kept and the
/// observer; each step adds what it resolves to a [`Factorization`].
struct Driver<'a, R: RandomSource> {
    rng: &'a mut R,
    options: &'a FactorOptions,
    trace: &'a mut Option<Trace>,
    observer: &'a dyn progress::Observer,
}

impl<R: RandomSource> Driver<'_, R> {
    /// One attempt on the trace, where one is kept.
    fn record(
        &mut self,
        cofactor: &BigUint,
        method: FactorMethod,
        reason: FactorAttemptReason,
        outcome: FactorAttemptOutcome,
        failure: Option<String>,
    ) {
        if let Some(trace) = self.trace.as_mut() {
            trace.attempts.push(FactorAttempt {
                cofactor: cofactor.clone(),
                method,
                reason,
                outcome,
                failure,
            });
        }
    }

    /// A run's answer for `n` taken on: the run's attempt recorded first,
    /// then its parts taken on as a kept answer's are, with the pair and
    /// settings, which are `n`'s, cleared; or `n` left unresolved, when the
    /// run found no split or could not run, which the attempt tells apart.
    fn take_on_run(
        &mut self,
        n: &BigUint,
        parts: Result<Option<Vec<BigUint>>, String>,
        method: FactorMethod,
        reason: FactorAttemptReason,
        result: &mut Factorization,
    ) {
        let (parts, outcome, failure) = match parts {
            Ok(Some(parts)) => (Some(parts), FactorAttemptOutcome::ProperSplit, None),
            Ok(None) => (None, FactorAttemptOutcome::NoDivisor, None),
            Err(why) => (None, FactorAttemptOutcome::Failed, Some(why)),
        };
        self.record(n, method, reason, outcome, failure);
        match parts {
            Some(parts) => {
                let policy = FactorOptions {
                    polynomial: None,
                    sieve_overrides: SieveOverrides::default(),
                    ..self.options.clone()
                };
                Driver {
                    rng: &mut *self.rng,
                    options: &policy,
                    trace: &mut *self.trace,
                    observer: self.observer,
                }
                .take_on(parts, result);
            }
            None => result.composites.push(n.clone()),
        }
    }

    /// The work directory refused `n`: it holds a run the protocol does
    /// not take up for `n`, or a record it cannot read. Said to the
    /// observer, traced as a refusal, which is no method's, and `n` left
    /// composite; nothing is searched, since the directory refused would
    /// be the search's.
    fn refused(&mut self, n: &BigUint, why: String, result: &mut Factorization) {
        self.observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::WorkRefused {
                reason: why.clone(),
            },
        );
        if let Some(trace) = self.trace.as_mut() {
            trace.refusals.push(Refusal {
                cofactor: n.clone(),
                why,
            });
        }
        result.composites.push(n.clone());
    }

    /// The number field sieve on `n` by the run protocol in `run`'s
    /// directory, this process the coordinator, for `reason`: the answer
    /// the run reaches is taken on whole, and `n` is left unresolved
    /// where it found no split or could not run, which its attempt tells
    /// apart.
    fn sieve_in_run(
        &mut self,
        run: &RunOptions,
        n: &BigUint,
        reason: FactorAttemptReason,
        result: &mut Factorization,
    ) {
        let polynomial = self
            .options
            .polynomial
            .as_ref()
            .filter(|pair| pair.holds_for(n))
            .cloned();
        let parts = sieve_by_protocol(run, n, polynomial, self.options, self.observer);
        if let Err(why) = &parts {
            self.observer.observe(
                progress::Algorithm::NumberFieldSieve,
                progress::Milestone::RunFailed {
                    reason: why.clone(),
                },
            );
        }
        self.take_on_run(n, parts, FactorMethod::NumberFieldSieve, reason, result);
    }

    /// A kept answer's parts taken on under the policy: what each needs
    /// searched is searched once, by `resolved_parts`, and the result goes
    /// to `result`.
    fn take_on(&mut self, parts: Vec<BigUint>, result: &mut Factorization) {
        let resolved = resolved_parts(parts, |residual| {
            let mut one = Factorization::default();
            self.split(residual, &mut one);
            one
        });
        result.factors.extend(resolved.factors);
        result.composites.extend(resolved.composites);
    }
}

/// A kept answer's parts brought to primes with the least search: the
/// parts sorted and equal ones counted; each distinct part's small primes
/// divided out and kept as many times; what is left of the parts sorted
/// and equal residuals counted; and `resolve` run once for each distinct
/// residual, its result taken as many times as the residual recurs. A
/// split kept as `3 c c c c`, or as `3c 5c 7c 11c`, is one search of `c`,
/// as a fresh number's is after its small primes and its perfect power.
/// The grouping is two sorts, O(U log U) over U parts; no residual is
/// looked for among the others. Every part is less than the number kept,
/// so each search is progress.
fn resolved_parts(
    mut parts: Vec<BigUint>,
    mut resolve: impl FnMut(&BigUint) -> Factorization,
) -> Factorization {
    let mut result = Factorization::default();
    parts.sort();
    let mut residuals: Vec<(BigUint, usize)> = Vec::new();
    for same in parts.chunk_by(|a, b| a == b) {
        let mut small = Vec::new();
        let residual = trial_divide(&same[0], &mut small);
        for _ in 0..same.len() {
            result.factors.extend(small.iter().cloned());
        }
        if !residual.is_one() {
            residuals.push((residual, same.len()));
        }
    }
    residuals.sort();
    for same in residuals.chunk_by(|(a, _), (b, _)| a == b) {
        let times: usize = same.iter().map(|(_, times)| times).sum();
        let one = resolve(&same[0].0);
        for _ in 0..times {
            result.factors.extend(one.factors.iter().cloned());
            result.composites.extend(one.composites.iter().cloned());
        }
    }
    result.factors.sort();
    result.composites.sort();
    result
}

impl<R: RandomSource> Driver<'_, R> {
    /// Resolves `n` into primes under the policy.
    fn split(&mut self, n: &BigUint, result: &mut Factorization) {
        if n.is_one() {
            return;
        }
        if is_probable_prime_bpsw(n) {
            result.factors.push(n.clone());
            return;
        }
        // The order every cofactor is taken in: a prime stands; what the
        // work directory keeps for it is admitted before anything is
        // decomposed or searched, a perfect power included, since a kept
        // answer for the power is the root's search already done and a
        // crashed run for it is the search under way; then the power's
        // root once; then the methods.
        match admit_work(n, self.options, self.observer) {
            Ok(Admitted::Nothing) => {}
            Ok(Admitted::Answer(parts)) => return self.take_on(parts, result),
            Ok(Admitted::Resume(run)) => {
                return self.sieve_in_run(run, n, FactorAttemptReason::Resumed, result);
            }
            Err(why) => return self.refused(n, why, result),
        }
        if let Some((root, exponent)) = as_perfect_power(n) {
            // Factor the base once and take each of its primes `exponent`
            // times.
            let mut base = Factorization::default();
            self.split(&root, &mut base);
            for _ in 0..exponent {
                result.factors.extend(base.factors.iter().cloned());
                result.composites.extend(base.composites.iter().cloned());
            }
            return;
        }

        let (sieve, reason) = match self.options.method {
            FactorMethod::Auto => (
                automatic_sieve(n.bits()),
                FactorAttemptReason::AutomaticSizeSelection,
            ),
            forced => (forced, FactorAttemptReason::Forced),
        };
        let by_rho = (self.options.method == FactorMethod::Auto)
            .then(|| {
                self.attempt_method(
                    n,
                    FactorMethod::PollardRho,
                    FactorAttemptReason::AutomaticRhoInsurance,
                )
            })
            .flatten();
        // The number field sieve in a run answers whole: what the run
        // finished is taken as it is, and nothing of it is searched again.
        if by_rho.is_none() && sieve == FactorMethod::NumberFieldSieve {
            if let Some(run) = &self.options.run {
                return self.sieve_in_run(run, n, reason, result);
            }
        }
        let pair = by_rho.or_else(|| self.attempt_method(n, sieve, reason));

        match pair {
            Some((divisor, cofactor)) => {
                self.split(&divisor, result);
                self.split(&cofactor, result);
            }
            // The method declined or returned something that is not a
            // proper divisor: n stays unresolved.
            None => result.composites.push(n.clone()),
        }
    }

    /// Run one concrete method and validate its candidate at the recursion
    /// seam.
    fn attempt_method(
        &mut self,
        n: &BigUint,
        method: FactorMethod,
        reason: FactorAttemptReason,
    ) -> Option<(BigUint, BigUint)> {
        #[cfg(test)]
        SEARCHES.with(|count| count.set(count.get() + 1));
        let parallelism = self.options.parallelism;
        let candidate = match method {
            FactorMethod::Auto => unreachable!("Auto is a policy, not a concrete attempt"),
            FactorMethod::PollardRho => {
                pollard_rho_bounded(n, self.rng, rho_budget(n.digit_count(10)))
            }
            FactorMethod::QuadraticSieve => {
                quadratic_sieve_with(
                    n,
                    &QuadraticSieveOptions {
                        parallelism,
                        collect_timings: false,
                    },
                    self.observer,
                )
                .divisor
            }
            FactorMethod::NumberFieldSieve => {
                number_field_sieve_with(
                    n,
                    &NumberFieldSieveOptions {
                        parallelism,
                        overrides: self.options.sieve_overrides,
                        // The pair holds for the n it was built on, which
                        // is the one the caller named; a cofactor selects
                        // its own.
                        polynomial: self
                            .options
                            .polynomial
                            .as_ref()
                            .filter(|pair| pair.holds_for(n))
                            .cloned(),
                        ..NumberFieldSieveOptions::default()
                    },
                    self.observer,
                )
                .divisor
            }
        };

        let (outcome, pair) = match candidate {
            None => (FactorAttemptOutcome::NoDivisor, None),
            Some(divisor) => match proper_split(n, &divisor) {
                Some(cofactor) => (FactorAttemptOutcome::ProperSplit, Some((divisor, cofactor))),
                None => (FactorAttemptOutcome::RejectedCandidate, None),
            },
        };
        self.record(n, method, reason, outcome, None);
        pair
    }
}

/// The size-indexed automatic sieve decision.
///
/// The quadratic sieve through `AUTO_QS_VALIDATED_MAX_BITS`, the general
/// number field sieve above it.
fn automatic_sieve(bits: usize) -> FactorMethod {
    AUTO_SIEVE_PROFILE
        .iter()
        .find_map(|&(maximum_bits, method)| (bits <= maximum_bits).then_some(method))
        .expect("the automatic sieve profile ends at usize::MAX")
}

/// What the work directory holds for a number.
enum Admitted<'a> {
    /// No run: the number is taken as any is.
    Nothing,
    /// A run's answer for the number, its parts.
    Answer(Vec<BigUint>),
    /// The number's run, crashed, that `--resume` asks for: the sieve takes
    /// it up in these options' directory before any method sees the number.
    Resume(&'a RunOptions),
}

/// What the work directory holds for `n`, admitted before anything is
/// done with `n`, as RUN-PROTOCOL.md section 7 has it: nothing, so a run
/// may start there; the answer, its parts, the bulk retired as the
/// answering run retires it where no attempt is open and the bulk is not
/// kept, the answer standing whether or not the retirement could be made;
/// a crashed run, taken up only with `--resume`, and then by its own
/// coordinator, which holds the lock and journals what becomes of it; an
/// aborted run refused with why. A run on another number has no answer
/// for `n`: arithmetic may proceed, but the coordinator still refuses to
/// start a number field sieve in that directory. A journal
/// the protocol cannot read, not a file, not text, holding a line that is
/// not a record or no complete line, refuses as well: what cannot be read
/// authorizes nothing. A quick answer never bypasses a stopped or crashed
/// run on the same number. A directory with no
/// journal is nothing; a journal without a lock is still the run's
/// record, as a kept answer beside its parent's is.
fn admit_work<'a>(
    n: &BigUint,
    options: &'a FactorOptions,
    observer: &dyn progress::Observer,
) -> Result<Admitted<'a>, String> {
    use crate::run::coordinator::RunError;
    use crate::run::state::Phase;
    use crate::run::store::{directory_for, retire_answered, saved_run, StoreError};
    let Some(run) = options.run.as_ref() else {
        return Ok(Admitted::Nothing);
    };
    let directory = directory_for(&run.directory, n);
    let Some(state) = saved_run(&directory).map_err(|error| error.to_string())? else {
        return Ok(Admitted::Nothing);
    };
    if state.n != n.to_string() {
        return Ok(Admitted::Nothing);
    }
    match &state.phase {
        Phase::Answered(line) => {
            let parts = crate::run::record::kept_parts(line, n)
                .ok_or_else(|| format!("the run's answer `{line}` does not factor {n}"))?;
            observer.observe_run(&state);
            if !run.keep {
                match retire_answered(&directory) {
                    Ok(_) => {}
                    Err(StoreError::NotAStore(_)) => {}
                    Err(error) => {
                        eprintln!("factor: `{}` not cleared: {error}", directory.display())
                    }
                }
            }
            Ok(Admitted::Answer(parts))
        }
        Phase::Aborted => Err(RunError::Aborted(directory).to_string()),
        _ if run.resume => Ok(Admitted::Resume(run)),
        _ => Err(RunError::Unfinished(directory).to_string()),
    }
}

/// Where the plan of the run at `directory` comes from, a pair given on
/// the command line: the run's own where it keeps that pair as its plan
/// already; the pair, its parameters to be chosen by the coordinator once
/// the run is its own, where the directory is not a run yet or is a run
/// started on that pair whose parameters have not landed; refused where
/// the run is on another pair, or choosing its own, since a run sieves one
/// pair.
fn plan_given<'a>(
    directory: &Path,
    pair: &str,
    choose: Box<dyn FnOnce() -> Option<String> + 'a>,
) -> Result<crate::run::coordinator::Planning<'a>, String> {
    use crate::run::coordinator::{is_run, Planning};
    use crate::run::store::{given_pair, kept_pair};
    let same = |kept: &str| kept.trim() == pair.trim();
    let another = || {
        Err(format!(
            "`{}` is a run on another pair; name a work directory for this one",
            directory.display()
        ))
    };
    match kept_pair(directory) {
        Some(kept) if same(&kept) => return Ok(Planning::Run),
        Some(_) => return another(),
        None => {}
    }
    match given_pair(directory) {
        Some(given) if same(&given) => Ok(Planning::Pair(pair.to_owned(), choose)),
        Some(_) => another(),
        None if is_run(directory) => Err(format!(
            "`{}` is a run choosing its own pair; name a work directory for this one",
            directory.display()
        )),
        None => Ok(Planning::Pair(pair.to_owned(), choose)),
    }
}

/// How another host's worker is started: the lowest priority, so that a
/// host shared with others gives them what they ask for.
const REMOTE_PRIORITY: &str = "nice -n 19";

/// The number field sieve on `n` by the run protocol in `work`, this
/// process the coordinator and a worker, resumed where the directory is a
/// run's already: the parts of its answer, or `None` when it found no
/// split. The caller takes them on to primes. A pair given has its
/// parameters chosen by the coordinator once the run is its own, and is the
/// plan.
fn sieve_by_protocol(
    run: &RunOptions,
    n: &BigUint,
    polynomial: Option<PolynomialPair>,
    options: &FactorOptions,
    observer: &dyn progress::Observer,
) -> Result<Option<Vec<BigUint>>, String> {
    use crate::run::coordinator::{run_or_resume, Setup};
    let work = &crate::run::store::directory_for(&run.directory, n);
    let plan = match polynomial {
        Some(pair) => plan_given(
            work,
            &pair.to_cado(n),
            Box::new(move || {
                let chosen = crate::number_field_sieve_plan(
                    n,
                    &NumberFieldSieveOptions {
                        parallelism: options.parallelism,
                        overrides: options.sieve_overrides,
                        polynomial: Some(pair),
                        ..NumberFieldSieveOptions::default()
                    },
                    observer,
                )?;
                let mut settings = crate::run::plan::plan_settings(&chosen);
                if let Some(roots) = options.sieve_overrides.roots {
                    settings.push(format!("roots={roots}"));
                }
                if let Some(solver) = options.sieve_overrides.solver {
                    settings.push(format!(
                        "solver={}",
                        match solver {
                            crate::algorithms::number_field_sieve::Solver::Lanczos => "lanczos",
                            crate::algorithms::number_field_sieve::Solver::Wiedemann => "wiedemann",
                        }
                    ));
                }
                Some(format!("{}\n", settings.join("\n")))
            }),
        )?,
        // Settings are of a pair: a run on its own search has none to go by.
        None if options.sieve_overrides != SieveOverrides::default() => {
            return Err("--set wants --poly: a run with no pair chooses its own".to_owned());
        }
        None => crate::run::coordinator::Planning::Run,
    };
    let hosts = crate::run::coordinator::own_first(&run.hosts);
    let solver = solver_for(run.solver, hosts.len());
    let setup = Setup {
        observer,
        hosts,
        ssh: run.ssh.clone(),
        factor: if run.factor.is_empty() {
            let this = std::env::current_exe().unwrap_or_else(|_| "factor".into());
            format!(
                "{REMOTE_PRIORITY} {}",
                crate::run::session::shell_word(&this.to_string_lossy())
            )
        } else {
            run.factor.clone()
        },
        keep: run.keep,
        abandon: run.abandon.clone(),
        retry: false,
        resume: run.resume,
        plan,
        first_ask: 0,
        caps: (None, None),
        memory: run.memory,
        leading: None,
        solver,
        parallelism: options.parallelism,
    };
    let answer = run_or_resume(work, &n.to_string(), setup).map_err(|error| error.to_string())?;
    let Some(line) = answer else {
        return Ok(None);
    };
    crate::run::record::kept_parts(&line, n)
        .map(Some)
        .ok_or_else(|| format!("the run's answer `{line}` does not factor {n}"))
}

/// The most slices Wiedemann takes of itself, however many hosts a run is
/// given. The sequences divide among the slices, but the generators are
/// made on one host and cost more than in proportion to the slices, so
/// past a few the solve is the slower for more of them. A cap from one
/// comparison, not an optimum; a count forced, `wiedemann:K`, is taken as given.
const WIEDEMANN_SLICES_MOST: u64 = 8;

/// The solver a run uses: the one forced, Wiedemann with no slices being
/// a slice a host over `hosts` hosts, [`WIEDEMANN_SLICES_MOST`] at the
/// most; else Lanczos, which took less CPU and no more wall than
/// Wiedemann over three hosts on the one matrix compared; no crossover is measured.
fn solver_for(forced: Option<Solver>, hosts: usize) -> Solver {
    match forced {
        Some(Solver::Wiedemann { slices: 0 }) => Solver::Wiedemann {
            slices: (hosts as u64).min(WIEDEMANN_SLICES_MOST),
        },
        Some(solver) => solver,
        None => Solver::Lanczos,
    }
}

/// The cofactor `n / d`, or `None` if `d` is not a proper divisor of `n`.
///
/// Checked in every build, since this is where a method's candidate becomes
/// the published answer: one or `n` would recurse forever, zero would divide
/// by zero, and a non-divisor would lose part of `n`. The division is needed
/// anyway, so the check is nearly free.
fn proper_split(n: &BigUint, divisor: &BigUint) -> Option<BigUint> {
    if *divisor <= BigUint::one() || divisor >= n {
        return None;
    }
    let (cofactor, remainder) = n.div_rem(divisor);
    remainder.is_zero().then_some(cofactor)
}

/// Writes `n` as `mᵏ` for the smallest prime `k` that works, or `None` if `n`
/// is not a perfect power.
///
/// Only prime exponents are tried: `k = a·b` makes `n` an `a`-th power too,
/// and the recursion in [`Driver::split`] finishes the job. Trial division has removed
/// every factor below `2¹⁶`, so `k ≤ bits(n)/TRIAL_BITS`; for a 256-bit `n`
/// that leaves `k ∈ {2, 3, 5, 7, 11, 13}`.
fn as_perfect_power(n: &BigUint) -> Option<(BigUint, u32)> {
    // Squares are the common case, and residue filters make the test cheap.
    if n.is_square() {
        // Verified: `split` replicates the root's primes without
        // re-multiplying, so a wrong root would go uncaught.
        let root = n.sqrt_floor();
        if root.square() == *n {
            return Some((root, 2));
        }
    }
    // Every prime factor exceeds 2^TRIAL_BITS, so base^k ≥ 2^(k·TRIAL_BITS)
    // and k ≤ bits(n)/TRIAL_BITS: no exponent above this can produce n, and
    // none is skipped.
    let limit = n.bits() / TRIAL_BITS;
    let mut exponent = 3u32;
    while exponent as usize <= limit {
        if rump::number_theory::is_prime_u64(u64::from(exponent)) {
            let root = n.nth_root_floor(u64::from(exponent));
            if root.pow_u64(u64::from(exponent)) == *n {
                return Some((root, exponent));
            }
        }
        exponent += 2;
    }
    None
}

/// Every prime below [`TRIAL_LIMIT`], sieved once and reused.
fn small_primes() -> &'static [u64] {
    static PRIMES: OnceLock<Vec<u64>> = OnceLock::new();
    PRIMES.get_or_init(|| rump::number_theory::primes_below(TRIAL_LIMIT as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_solver_is_the_one_forced_wiedemann_a_slice_a_host() {
        assert_eq!(solver_for(None, 3), Solver::Lanczos);
        assert_eq!(
            solver_for(Some(Solver::Wiedemann { slices: 0 }), 3),
            Solver::Wiedemann { slices: 3 }
        );
        assert_eq!(
            solver_for(Some(Solver::Wiedemann { slices: 5 }), 3),
            Solver::Wiedemann { slices: 5 }
        );
        assert_eq!(solver_for(Some(Solver::Lanczos), 3), Solver::Lanczos);
        // Many hosts do not make many slices; a count forced stands.
        assert_eq!(
            solver_for(Some(Solver::Wiedemann { slices: 0 }), 1_000),
            Solver::Wiedemann {
                slices: WIEDEMANN_SLICES_MOST
            }
        );
        assert_eq!(
            solver_for(Some(Solver::Wiedemann { slices: 64 }), 1_000),
            Solver::Wiedemann { slices: 64 }
        );
    }

    #[test]
    fn a_pair_given_is_the_runs_or_chosen_once_it_is_or_refused() {
        use crate::run::coordinator::Planning;
        let root =
            std::env::temp_dir().join(format!("factoring-plan-given-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("made");
        let choose =
            || -> Box<dyn FnOnce() -> Option<String>> { Box::new(|| Some("p\n".to_owned())) };
        // Not a run yet: the pair, to be chosen for once the run is its own.
        assert!(matches!(
            plan_given(&root, "X\n", choose()),
            Ok(Planning::Pair(pair, _)) if pair == "X\n"
        ));
        // A run started on the pair, its parameters not landed: the same.
        let opening = "run 00000000000000000000000000000007 91 lanczos\n";
        std::fs::write(root.join("lock"), "").expect("written");
        std::fs::write(root.join("journal"), opening).expect("written");
        let given = root.join("outputs/0");
        std::fs::create_dir_all(&given).expect("made");
        std::fs::write(given.join(crate::run::plan::PAIR), "X\n").expect("written");
        assert!(matches!(
            plan_given(&root, "X\n", choose()),
            Ok(Planning::Pair(pair, _)) if pair == "X\n"
        ));
        assert!(plan_given(&root, "Y\n", choose()).is_err());
        // The run keeping the pair as its plan: the run's own, nothing chosen.
        let planned = format!("{opening}given 0.00 a 2\nplanned 0 8\n");
        std::fs::write(root.join("journal"), planned).expect("written");
        assert!(matches!(
            plan_given(&root, "X\n", choose()),
            Ok(Planning::Run)
        ));
        assert!(plan_given(&root, "Y\n", choose()).is_err());
        // A run choosing its own pair: refused.
        std::fs::remove_dir_all(&given).expect("removed");
        std::fs::write(root.join("journal"), opening).expect("written");
        assert!(plan_given(&root, "X\n", choose()).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }
    use std::num::NonZeroUsize;

    fn shown(n: &BigUint) -> Vec<String> {
        let result = factor(n);
        assert!(result.recomposes(n), "factors must multiply back to n");
        assert!(result.is_complete(), "expected a complete factorization");
        result.factors.iter().map(BigUint::to_string).collect()
    }

    fn parse(text: &str) -> BigUint {
        text.parse().expect("decimal digits")
    }

    fn single_threaded(method: FactorMethod) -> FactorOptions {
        FactorOptions {
            method,
            parallelism: Parallelism::Fixed(NonZeroUsize::new(1).expect("one is non-zero")),
            ..FactorOptions::default()
        }
    }

    #[test]
    fn the_sieve_is_right() {
        let primes = small_primes();
        assert_eq!(&primes[..6], &[2, 3, 5, 7, 11, 13]);
        // π(65536) = 6542.
        assert_eq!(primes.len(), 6_542);
        assert_eq!(*primes.last().expect("non-empty"), 65_521);
    }

    #[test]
    fn trial_division_crosses_word_and_square_boundaries() {
        let small = BigUint::from_u64(65_521);
        let above = BigUint::from_u64(65_537);
        for residual in [
            BigUint::one(),
            above.clone(),
            above.square(),
            parse("18446744073709551617"),
        ] {
            let n = BigUint::from_u64(2)
                .pow_u64(70)
                .mul(&small.square())
                .mul(&residual);
            let mut found = Vec::new();
            assert_eq!(trial_divide(&n, &mut found), residual);
            let expected: Vec<_> = std::iter::repeat_n(BigUint::from_u64(2), 70)
                .chain([small.clone(), small.clone()])
                .collect();
            assert_eq!(found, expected);
        }
    }

    #[test]
    fn factors_small_composites() {
        assert_eq!(shown(&BigUint::from_u64(2)), ["2"]);
        assert_eq!(shown(&BigUint::from_u64(12)), ["2", "2", "3"]);
        assert_eq!(shown(&BigUint::from_u64(65_537)), ["65537"]);
        // 10^6 = 2^6 · 5^6.
        assert_eq!(
            shown(&BigUint::from_u64(1_000_000)),
            ["2", "2", "2", "2", "2", "2", "5", "5", "5", "5", "5", "5"]
        );
    }

    #[test]
    fn zero_is_unresolved_and_one_is_the_empty_product() {
        let zero = factor(&BigUint::zero());
        assert!(!zero.is_complete(), "zero has no factorization to complete");
        assert!(
            zero.recomposes(&BigUint::zero()),
            "the parts still multiply back"
        );
        assert!(zero.factors.is_empty());
        assert_eq!(zero.composites, vec![BigUint::zero()]);

        let one = factor(&BigUint::one());
        assert_eq!(one, Factorization::default());
        assert!(one.is_complete() && one.factors.is_empty());
        assert!(one.recomposes(&BigUint::one()), "the empty product is one");
    }

    #[test]
    fn a_candidate_that_is_not_a_proper_divisor_is_refused() {
        let n = parse("1000003").mul(&parse("1000033"));

        // A genuine divisor is accepted and yields the true cofactor.
        assert_eq!(proper_split(&n, &parse("1000003")), Some(parse("1000033")));

        // Zero, one, n, a multiple of n, and a non-divisor are refused.
        assert_eq!(proper_split(&n, &BigUint::zero()), None);
        assert_eq!(proper_split(&n, &BigUint::one()), None);
        assert_eq!(proper_split(&n, &n), None);
        assert_eq!(proper_split(&n, &n.mul(&BigUint::from_u64(2))), None);
        assert_eq!(proper_split(&n, &parse("1000019")), None);
    }

    #[test]
    fn factors_a_semiprime_beyond_trial_division() {
        // Both factors exceed 2^16, so trial division cannot touch it.
        let p = BigUint::from_u64(1_000_003);
        let q = BigUint::from_u64(1_000_033);
        assert_eq!(shown(&p.mul(&q)), ["1000003", "1000033"]);
    }

    #[test]
    fn every_forced_method_is_a_complete_factorization_policy() {
        // All three factors survive trial division, so each method must split
        // twice, reapplying the forced policy to the composite cofactor.
        let n = BigUint::from_u64(104_729)
            .mul(&BigUint::from_u64(1_000_003))
            .mul(&BigUint::from_u64(15_485_863));
        for method in [
            FactorMethod::PollardRho,
            FactorMethod::QuadraticSieve,
            FactorMethod::NumberFieldSieve,
        ] {
            let run = factor_run_with(&n, &single_threaded(method), &progress::Silent);
            assert!(run.factorization().recomposes(&n), "{method:?}");
            assert!(run.factorization().is_complete(), "{method:?}");
            assert!(run.attempts().len() >= 2, "{method:?}");
            assert!(run.attempts().iter().all(|attempt| {
                attempt.method() == method && attempt.reason() == FactorAttemptReason::Forced
            }));
        }
    }

    #[test]
    fn automatic_policy_records_rho_then_the_size_selected_sieve() {
        // Balanced factors of this 24-digit n are beyond rho's budget, so Auto
        // must record rho's failure and then the size-selected sieve.
        let n = parse("403731070084942565945717");
        let run = factor_run_with(&n, &single_threaded(FactorMethod::Auto), &progress::Silent);
        assert!(run.factorization().recomposes(&n));
        assert!(run.factorization().is_complete());
        assert_eq!(run.attempts().len(), 2);
        assert_eq!(run.attempts()[0].method(), FactorMethod::PollardRho);
        assert_eq!(
            run.attempts()[0].reason(),
            FactorAttemptReason::AutomaticRhoInsurance
        );
        assert_eq!(run.attempts()[0].outcome(), FactorAttemptOutcome::NoDivisor);
        assert_eq!(run.attempts()[1].method(), automatic_sieve(n.bits()));
        assert_eq!(
            run.attempts()[1].reason(),
            FactorAttemptReason::AutomaticSizeSelection
        );
        assert_eq!(
            run.attempts()[1].outcome(),
            FactorAttemptOutcome::ProperSplit
        );
    }

    /// A work directory that is a file refuses before any method: the
    /// refusal is traced with why, no attempt is made, and the cofactor
    /// stands unresolved.
    #[test]
    fn a_directory_that_cannot_hold_a_run_is_a_refusal_with_why() {
        let n: BigUint = "7737210821380255499".parse().expect("decimal digits");
        let work = run_directory("not-a-directory");
        std::fs::write(&work, "a file where a run would be").expect("written");
        let options = FactorOptions {
            method: FactorMethod::NumberFieldSieve,
            ..in_run(&work)
        };
        let run = factor_run_with(&n, &options, &progress::Silent);
        assert!(!run.factorization().is_complete());
        assert!(run.attempts().is_empty(), "{:?}", run.attempts());
        let [refusal] = run.refusals() else {
            panic!("{:?}", run.refusals());
        };
        assert_eq!(refusal.cofactor(), &n);
        assert!(!refusal.why().is_empty());
        std::fs::remove_file(work).ok();
    }

    /// A run of `n` at `directory`, answered `parts`: the journal a run
    /// writes from its plan to its answer.
    fn run_keeping(directory: &Path, n: &BigUint, parts: &str) {
        use crate::run::protocol::{Solver, Store};
        let mut store =
            crate::run::store::Directory::start(directory, &n.to_string(), Solver::Lanczos)
                .expect("a run");
        for line in crate::run::state::tests::to_the_answer(&format!("{n}: {parts}")) {
            store.append(&line).expect("journalled");
        }
    }

    /// The directory `name` of this process's own, gone first.
    fn run_directory(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("factor-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// Options keeping the run in `directory`.
    fn in_run(directory: &Path) -> FactorOptions {
        FactorOptions {
            run: Some(RunOptions {
                directory: directory.to_path_buf(),
                ..RunOptions::default()
            }),
            ..single_threaded(FactorMethod::Auto)
        }
    }

    #[test]
    fn repeated_kept_parts_are_searched_once() {
        // `3 c c c c` kept: c is searched once and its primes taken four
        // times, as the fresh number's perfect power would be.
        let c = BigUint::from_u64(65_537 * 65_539);
        let n = BigUint::from_u64(3).mul(&c).mul(&c).mul(&c).mul(&c);
        let work = run_directory("kept-repeated");
        run_keeping(&work, &n, &format!("3 {c} {c} {c} {c}"));
        let options = in_run(&work);
        let run = factor_run_with(&n, &options, &progress::Silent);
        assert!(run.factorization().recomposes(&n));
        assert!(run.factorization().is_complete());
        assert_eq!(run.factorization().probable_prime_factors().len(), 9);
        let on_c: Vec<_> = run
            .attempts()
            .iter()
            .filter(|attempt| attempt.cofactor() == &c)
            .collect();
        assert_eq!(on_c.len(), 1, "{:?}", run.attempts());
        assert_eq!(on_c[0].method(), FactorMethod::PollardRho);
        std::fs::remove_dir_all(work).ok();
    }

    /// A run's fresh answer is taken on as a saved one is: the run's attempt
    /// first, then its parts' with the caller's randomness and trace. The
    /// parts of (65537·65539)(2⁸⁹ − 1)(2¹²⁷ − 1) are the composite c and two
    /// Mersenne primes; under two seeds, the fresh trace after the run's own
    /// attempt is the saved path's, and records c.
    #[test]
    fn a_fresh_answer_is_taken_on_as_a_saved_one_is() {
        let c = BigUint::from_u64(65_537 * 65_539);
        let mersenne = |k: usize| {
            let mut power = BigUint::one();
            power.shl_bits(k);
            power.sub(&BigUint::one())
        };
        let (m89, m127) = (mersenne(89), mersenne(127));
        let n = c.mul(&m89).mul(&m127);
        let parts = vec![c.clone(), m89.clone(), m127.clone()];
        let options = FactorOptions::default();
        for seed in [165u64, 90] {
            let (mut fresh, mut fresh_trace) = (Factorization::default(), Some(Trace::default()));
            Driver {
                rng: &mut rng::seeded_rng(seed),
                options: &options,
                trace: &mut fresh_trace,
                observer: &progress::Silent,
            }
            .take_on_run(
                &n,
                Ok(Some(parts.clone())),
                FactorMethod::NumberFieldSieve,
                FactorAttemptReason::AutomaticSizeSelection,
                &mut fresh,
            );
            let (mut saved, mut saved_trace) = (Factorization::default(), Some(Trace::default()));
            Driver {
                rng: &mut rng::seeded_rng(seed),
                options: &options,
                trace: &mut saved_trace,
                observer: &progress::Silent,
            }
            .take_on(parts.clone(), &mut saved);
            let (fresh_trace, saved_trace) = (
                fresh_trace.expect("kept").attempts,
                saved_trace.expect("kept").attempts,
            );
            assert_eq!(fresh_trace[0].cofactor(), &n, "the run's attempt first");
            assert_eq!(&fresh_trace[1..], &saved_trace[..], "seed {seed}");
            assert!(saved_trace.iter().any(|attempt| attempt.cofactor() == &c));
            assert_eq!(fresh, saved);
            assert!(fresh.composites.is_empty());
        }
    }

    #[test]
    fn resolved_parts_search_each_residual_once() {
        // 3c 5c 7c 11c c c 9: the small primes kept with their
        // multiplicities, the residual c resolved once and taken six times,
        // 9's residual of one not resolved at all.
        let c = BigUint::from_u64(65_537 * 65_539);
        let mut parts: Vec<BigUint> = [3u64, 5, 7, 11]
            .iter()
            .map(|&p| BigUint::from_u64(p).mul(&c))
            .collect();
        parts.extend([c.clone(), c.clone(), BigUint::from_u64(9)]);
        let mut resolved_for = Vec::new();
        let result = resolved_parts(parts, |residual| {
            resolved_for.push(residual.clone());
            let mut one = Factorization::default();
            one.composites.push(residual.clone());
            one
        });
        assert_eq!(resolved_for, vec![c.clone()]);
        assert_eq!(
            result.probable_prime_factors(),
            &[3u64, 3, 3, 5, 7, 11].map(BigUint::from_u64)
        );
        assert_eq!(result.unresolved_composites(), &vec![c; 6][..]);
    }

    #[test]
    fn a_kept_answer_for_a_power_is_admitted_before_its_root_is_searched() {
        // n = 3c² kept as `3 c²`, and c²'s own directory keeping `c²: p p q q`:
        // nothing is searched, the power's root least of all.
        let (p, q) = (BigUint::from_u64(65_537), BigUint::from_u64(65_539));
        let c = p.mul(&q);
        let square = c.mul(&c);
        let n = BigUint::from_u64(3).mul(&square);
        let work = run_directory("kept-power");
        run_keeping(&work, &n, &format!("3 {square}"));
        run_keeping(
            &work.join("cofactors").join(square.to_string()),
            &square,
            &format!("{p} {p} {q} {q}"),
        );
        let options = in_run(&work);
        let before = searches();
        let run = factor_run_with(&n, &options, &progress::Silent);
        assert_eq!(searches() - before, 0, "{:?}", run.attempts());
        assert!(run.attempts().is_empty());
        assert!(run.factorization().recomposes(&n));
        assert!(run.factorization().is_complete());
        std::fs::remove_dir_all(work).ok();
    }

    #[test]
    fn overlapping_parts_each_have_their_own_run() {
        // N = A·B with A | B: dividing B says nothing of which run is A's.
        // Either order, a part repeated, and two residuals with runs: each
        // is found under its own number and nothing is searched.
        let (p, q, r) = (
            BigUint::from_u64(65_537),
            BigUint::from_u64(65_539),
            BigUint::from_u64(65_543),
        );
        let a = p.mul(&q);
        let b = a.mul(&r);
        let n = a.mul(&b);
        for (name, parts) in [
            ("b-a", vec![b.clone(), a.clone()]),
            ("a-b", vec![a.clone(), b.clone()]),
            ("a-a-r", vec![a.clone(), a.clone(), r.clone()]),
        ] {
            let n = if name == "a-a-r" {
                b.mul(&a)
            } else {
                n.clone()
            };
            let work = run_directory(&format!("overlap-{name}"));
            let kept: Vec<String> = parts.iter().map(BigUint::to_string).collect();
            run_keeping(&work, &n, &kept.join(" "));
            let cofactors = work.join("cofactors");
            run_keeping(&cofactors.join(a.to_string()), &a, &format!("{p} {q}"));
            run_keeping(&cofactors.join(b.to_string()), &b, &format!("{a} {r}"));
            let before = searches();
            let run = factor_run_with(&n, &in_run(&work), &progress::Silent);
            assert_eq!(searches() - before, 0, "{name}: {:?}", run.attempts());
            assert!(run.factorization().is_complete(), "{name}");
            assert!(run.factorization().recomposes(&n), "{name}");
            std::fs::remove_dir_all(work).ok();
        }
    }

    #[test]
    fn kept_parts_are_trial_divided_once_each() {
        // 3c 5c 7c 11c kept: four trial divisions, one a distinct part, and
        // none again on the residual c.
        let c = BigUint::from_u64(65_537 * 65_539);
        let parts: Vec<BigUint> = [3u64, 5, 7, 11]
            .iter()
            .map(|&p| BigUint::from_u64(p).mul(&c))
            .collect();
        let n = parts.iter().fold(BigUint::one(), |n, part| n.mul(part));
        let kept = parts
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ");
        let work = run_directory("kept-trial");
        run_keeping(&work, &n, &kept);
        let options = in_run(&work);
        let before = trial_divisions();
        let run = factor_run_with(&n, &options, &progress::Silent);
        assert_eq!(trial_divisions() - before, 4);
        assert!(run.factorization().is_complete());
        std::fs::remove_dir_all(work).ok();
    }

    #[test]
    fn kept_parts_with_one_residual_are_searched_once() {
        // `3c 5c 7c 11c` kept: four distinct parts, one residual c after
        // their small primes, searched once; its primes taken four times.
        let c = BigUint::from_u64(65_537 * 65_539);
        let parts: Vec<BigUint> = [3u64, 5, 7, 11]
            .iter()
            .map(|&p| BigUint::from_u64(p).mul(&c))
            .collect();
        let n = parts.iter().fold(BigUint::one(), |n, part| n.mul(part));
        let kept = parts
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ");
        let work = run_directory("kept-residual");
        run_keeping(&work, &n, &kept);
        let options = in_run(&work);
        let run = factor_run_with(&n, &options, &progress::Silent);
        assert!(run.factorization().recomposes(&n));
        assert!(run.factorization().is_complete());
        assert_eq!(run.factorization().probable_prime_factors().len(), 12);
        let on_c = run
            .attempts()
            .iter()
            .filter(|attempt| attempt.cofactor() == &c)
            .count();
        assert_eq!(on_c, 1, "{:?}", run.attempts());
        std::fs::remove_dir_all(work).ok();
    }

    #[test]
    fn forced_rho_reports_an_unresolved_cofactor_instead_of_falling_through() {
        let n = parse("403731070084942565945717");
        let run = factor_run_with(
            &n,
            &single_threaded(FactorMethod::PollardRho),
            &progress::Silent,
        );
        assert!(run.factorization().recomposes(&n));
        assert!(!run.factorization().is_complete());
        assert_eq!(run.factorization().unresolved_composites(), &[n]);
        assert_eq!(run.attempts().len(), 1);
        assert_eq!(run.attempts()[0].method(), FactorMethod::PollardRho);
        assert_eq!(run.attempts()[0].reason(), FactorAttemptReason::Forced);
        assert_eq!(run.attempts()[0].outcome(), FactorAttemptOutcome::NoDivisor);
    }

    #[test]
    fn automatic_policy_is_reapplied_to_recursive_cofactors() {
        let n = BigUint::from_u64(104_729)
            .mul(&BigUint::from_u64(1_000_003))
            .mul(&BigUint::from_u64(15_485_863));
        let run = factor_run_with(&n, &single_threaded(FactorMethod::Auto), &progress::Silent);
        assert!(run.factorization().recomposes(&n));
        assert!(run.factorization().is_complete());

        assert!(run
            .attempts()
            .iter()
            .any(|attempt| attempt.cofactor() == &n));
        assert!(run
            .attempts()
            .iter()
            .any(|attempt| attempt.cofactor() != &n));
    }

    #[test]
    fn automatic_sieve_profile_is_total_and_boundary_exact() {
        // The largest balanced semiprime QS was measured to factor.
        let qs_ceiling =
            parse("306455205441744079498924945653183971794560859113043327688586499158027371");
        assert_eq!(
            qs_ceiling.bits(),
            AUTO_QS_VALIDATED_MAX_BITS,
            "the profile boundary must track the largest measured QS vector"
        );
        assert_eq!(automatic_sieve(0), FactorMethod::QuadraticSieve);
        assert_eq!(
            automatic_sieve(AUTO_QS_VALIDATED_MAX_BITS),
            FactorMethod::QuadraticSieve
        );
        assert_eq!(
            automatic_sieve(AUTO_QS_VALIDATED_MAX_BITS + 1),
            FactorMethod::NumberFieldSieve
        );
        assert_eq!(automatic_sieve(usize::MAX), FactorMethod::NumberFieldSieve);
        assert_eq!(
            AUTO_SIEVE_PROFILE.last().map(|row| row.0),
            Some(usize::MAX),
            "the profile must cover every cofactor size"
        );
        assert!(AUTO_SIEVE_PROFILE
            .windows(2)
            .all(|rows| rows[0].0 < rows[1].0));
    }

    #[test]
    fn factors_a_three_prime_composite() {
        // Requires recursing into a cofactor that is still composite.
        let n = BigUint::from_u64(104_729)
            .mul(&BigUint::from_u64(1_000_003))
            .mul(&BigUint::from_u64(15_485_863));
        assert_eq!(shown(&n), ["104729", "1000003", "15485863"]);
    }

    #[test]
    fn factors_prime_powers() {
        let p = BigUint::from_u64(1_000_003);
        // p^4, reached by the square path twice.
        assert_eq!(shown(&p.pow_u64(4)), ["1000003"; 4]);
        // p^3 and p^5 need the odd prime-exponent rungs.
        assert_eq!(shown(&p.pow_u64(3)), ["1000003"; 3]);
        assert_eq!(shown(&p.pow_u64(5)), ["1000003"; 5]);
    }

    #[test]
    fn factors_a_power_of_a_composite() {
        // (p·q)^3: the root is composite, so the perfect-power path has to
        // recurse rather than assume the base is prime.
        let base = BigUint::from_u64(1_000_003).mul(&BigUint::from_u64(1_000_033));
        assert_eq!(
            shown(&base.pow_u64(3)),
            ["1000003", "1000003", "1000003", "1000033", "1000033", "1000033"]
        );
    }

    #[test]
    fn factors_a_mixed_shape() {
        // 2^5 · 3 · 65537 · 1000003²: trial division, then a cofactor that
        // is a perfect square of a prime.
        let n = BigUint::from_u64(32)
            .mul(&BigUint::from_u64(3))
            .mul(&BigUint::from_u64(65_537))
            .mul(&BigUint::from_u64(1_000_003).square());
        assert_eq!(
            shown(&n),
            ["2", "2", "2", "2", "2", "3", "65537", "1000003", "1000003"]
        );
    }

    #[test]
    fn factors_an_rsa_style_semiprime() {
        // Two 32-bit primes: the balanced shape rho handles worst.
        let n = BigUint::from_u64(2_147_483_647) // 2^31 − 1
            .mul(&BigUint::from_u64(4_294_967_291)); // largest 32-bit prime
        assert_eq!(shown(&n), ["2147483647", "4294967291"]);
    }

    #[test]
    fn as_perfect_power_finds_prime_exponents() {
        let p = BigUint::from_u64(1_000_003);
        assert_eq!(as_perfect_power(&p.pow_u64(2)), Some((p.clone(), 2)));
        assert_eq!(as_perfect_power(&p.pow_u64(3)), Some((p.clone(), 3)));
        assert_eq!(as_perfect_power(&p.pow_u64(5)), Some((p.clone(), 5)));
        // A composite exponent resolves to its smallest prime rung: 6 = 2·3
        // is caught as a square, and the recursion handles the rest.
        assert_eq!(as_perfect_power(&p.pow_u64(6)), Some((p.pow_u64(3), 2)));
        assert_eq!(
            as_perfect_power(&p.mul(&BigUint::from_u64(1_000_033))),
            None
        );
    }

    #[test]
    fn the_power_search_has_no_hidden_ceiling() {
        // 65537^37 is 593 bits; the exponent search must reach 37.
        let base = BigUint::from_u64(65_537);
        let n = base.pow_u64(37);
        assert_eq!(as_perfect_power(&n), Some((base.clone(), 37)));
        assert_eq!(shown(&n), vec!["65537"; 37]);
    }

    #[test]
    fn the_default_seed_is_pinned_and_is_the_one_factor_uses() {
        // The seed fixes every search path, so it is pinned across releases.
        assert_eq!(DEFAULT_SEED, 0x5fac_7081_1234_5678);

        let n = parse("95890930756361037950786183");
        assert_eq!(
            factor(&n),
            factor_with_rng(
                &n,
                &FactorOptions::default(),
                &mut rng::seeded_rng(DEFAULT_SEED)
            ),
        );
    }
}
