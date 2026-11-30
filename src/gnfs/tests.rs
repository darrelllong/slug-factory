//! Tests of the whole method: plans, shares of a collection, gathers and runs.

use super::attempt::{
    attempt, dense_dependencies, first_split, read_relations, search, sieve_setup, Given,
    CHARACTERS, DENSE_SOLVER_LIMIT, KEPT_EXCESS,
};
use super::collector::Collector;
use super::finalists::race_finalists;
use super::parameters::Parameters;
use super::plan::{choose, sieve_plan, PairSource, ParametersSource, Plan, PlanRefused, SampleCap};
use super::*;
use crate::algorithms::number_field_sieve::KeptDependency;
use rump::gf2::{filter_merge, SparseMatrix};

#[test]
fn automatic_worker_profile_has_exact_boundaries() {
    assert_eq!(automatic_worker_limit(0), 64);
    assert_eq!(automatic_worker_limit(34), 64);
    assert_eq!(automatic_worker_limit(35), 128);
    assert_eq!(automatic_worker_limit(44), 128);
    assert_eq!(automatic_worker_limit(45), usize::MAX);
    assert_eq!(automatic_worker_limit(usize::MAX), usize::MAX);
}

/// Even when a caller permits top-ups, memory refusal must stop before
/// interpreting an unread harvest as a shortfall or widening the parameters.
#[test]
fn a_refused_gather_buffer_stops_before_top_up() {
    let (n, options) = kept_case();
    let pair = options.polynomial.expect("the case names its pair");
    let plan = Plan::given(&n, pair, options.overrides).unwrap();
    let harvest = harvest::Harvest::of_lines(&["#".repeat(1_024)]);
    let memory = crate::run::memory::Memory::of(1);
    let observer = Keeping::default();
    let result = attempt(
        &n,
        &plan,
        Parallelism::Fixed(std::num::NonZeroUsize::new(1).unwrap()),
        false,
        Given {
            carried: &harvest,
            kept: &[],
            gather_only: false,
            forecast_seed: 0,
            roots_only: false,
            observer: &observer,
            memory: Some(&memory),
        },
    );
    assert!(matches!(result, Err(attempt::AttemptError::Memory)));
    assert!(observer.reported(|milestone| matches!(
        milestone,
        progress::Milestone::MemoryRefused {
            stage: "harvest buffers",
            ..
        }
    )));
    assert!(!observer.reported(|milestone| matches!(
        milestone,
        progress::Milestone::HarvestUnreadable { .. }
            | progress::Milestone::RelationsImported { .. }
            | progress::Milestone::ShortfallTopUp { .. }
    )));
    assert_eq!(observer.rounds(), 0);
    assert_eq!(memory.standing().1, 0);
}

#[test]
fn an_empty_gather_needs_no_sieve_memory() {
    let (n, options) = kept_case();
    let pair = options.polynomial.expect("the case names its pair");
    let plan = Plan::given(&n, pair, options.overrides).unwrap();
    let harvest = harvest::Harvest::of_lines(&[]);
    let memory = crate::run::memory::Memory::of(0);
    let observer = Keeping::default();
    let result = attempt(
        &n,
        &plan,
        Parallelism::Fixed(std::num::NonZeroUsize::new(1).unwrap()),
        false,
        Given {
            carried: &harvest,
            kept: &[],
            gather_only: true,
            forecast_seed: 0,
            roots_only: false,
            observer: &observer,
            memory: Some(&memory),
        },
    );
    assert!(matches!(result, Ok(None)));
    assert!(!observer.reported(|milestone| matches!(
        milestone,
        progress::Milestone::MemoryRefused { .. } | progress::Milestone::MemoryAdmitted { .. }
    )));
    assert_eq!(observer.rounds(), 0);
    assert_eq!(memory.standing().1, 0);
}

/// The filtering is admitted against the memory: under an allowance
/// below its floor the run finds no divisor and says the filter was
/// refused, before the work and without widening; under one above it
/// the run factors, says what the filter stated and was admitted
/// against, and the charge is released with the matrix; with no
/// allowance it factors and says the filter ran unadmitted.
#[test]
fn the_filtering_is_admitted_against_the_memory() {
    use crate::run::memory::Memory;
    let (n, options) = kept_case();
    // An allowance of a byte refuses the first stage admitted, the
    // sieve, before any work.
    let refused = Keeping::default();
    let run = number_field_sieve_with(
        &n,
        &NumberFieldSieveOptions {
            memory: Some(Memory::of(1)),
            ..options.clone()
        },
        &refused,
    );
    assert_eq!(run.divisor, None);
    assert!(refused.reported(|milestone| matches!(
        milestone,
        progress::Milestone::MemoryRefused { stage: "sieve", refused }
            if refused.contains("of an allowance of 1")
    )));
    assert!(!refused.reported(|milestone| matches!(
        milestone,
        progress::Milestone::MemoryAdmitted { .. } | progress::Milestone::ShortfallTopUp { .. }
    )));
    // One worker's scratch and a byte more admits the sieve with one
    // worker and refuses the filter below its floor, without widening.
    let pair = options.polynomial.clone().expect("a pair");
    let skew = lattice_geometry::exact_skew(&pair).expect("a skew");
    let workers = workers_for(&n, options.parallelism);
    let (bases, plan) = sieve_setup(&pair, &skew, Parameters::of(&n, options.overrides), workers);
    let a_worker = lattice_sieve::scratch_bytes(&bases, plan.region) + 1;
    let refused = Keeping::default();
    let run = number_field_sieve_with(
        &n,
        &NumberFieldSieveOptions {
            memory: Some(Memory::of(a_worker)),
            ..options.clone()
        },
        &refused,
    );
    assert_eq!(run.divisor, None);
    assert!(refused.reported(|milestone| matches!(
        milestone,
        progress::Milestone::MemoryAdmitted { stage: "sieve", stated, .. }
            if *stated + 1 == a_worker
    )));
    assert!(refused.reported(|milestone| matches!(
        milestone,
        progress::Milestone::MemoryRefused { stage: "filter", refused }
            if refused.contains(&format!("of an allowance of {a_worker}"))
    )));
    assert!(!refused.reported(|milestone| matches!(
        milestone,
        progress::Milestone::MemoryAdmitted {
            stage: "filter",
            ..
        } | progress::Milestone::ShortfallTopUp { .. }
    )));
    let memory = Memory::of(u64::MAX);
    let admitted = Keeping::default();
    let run = number_field_sieve_with(
        &n,
        &NumberFieldSieveOptions {
            memory: Some(Arc::clone(&memory)),
            ..options.clone()
        },
        &admitted,
    );
    assert!(run.divisor.is_some());
    assert!(admitted.reported(|milestone| matches!(
        milestone,
        progress::Milestone::MemoryAdmitted {
            stage: "filter",
            stated,
            allowance: u64::MAX,
            charged,
        } if *stated > 0 && *charged > 0
    )));
    assert_eq!(
        memory.standing().1,
        0,
        "the charge is released with the matrix"
    );
    let unadmitted = Keeping::default();
    assert!(number_field_sieve_with(&n, &options, &unadmitted)
        .divisor
        .is_some());
    assert!(unadmitted.reported(|milestone| matches!(
        milestone,
        progress::Milestone::MemoryUnadmitted { stage: "filter", stated } if *stated > 0
    )));
}

#[test]
fn shares_of_a_collection_gather_into_the_same_factorization() {
    // The distributed contract: disjoint ranges of special `q`, sieved
    // apart under one pair and one set of parameters, gather into a run
    // that factors without sieving for itself.
    let (n, options) = kept_case();
    let whole = number_field_sieve(&n).expect("the undivided run factors it");

    let lower = Parameters::of(&n, options.overrides).q_lower();
    let middle = lower + 20_000;
    let mut lines = Vec::new();
    let mut per_share = Vec::new();
    for range in [
        QRange {
            from: lower,
            through: middle,
        },
        QRange {
            from: middle,
            through: middle + 200_000,
        },
    ] {
        let share = number_field_sieve_collect(&n, &options, range, &crate::progress::Silent);
        assert!(!share.is_empty(), "a share collected nothing");
        per_share.push(share.len());
        lines.extend(share);
    }

    let gathered = number_field_sieve_with(
        &n,
        &NumberFieldSieveOptions {
            relation_lines: lines,
            ..options
        },
        &crate::progress::Silent,
    )
    .divisor
    .expect("the gathered shares factor it");
    let (cofactor, remainder) = n.div_rem(&gathered);
    assert!(remainder.is_zero(), "the gathered divisor does not divide");
    assert!(gathered > BigUint::one() && gathered < n, "trivial divisor");
    assert!(
        gathered == whole || cofactor == whole,
        "the shares found a different factorization: {gathered} against {whole}"
    );
}

/// Keeps what a run hands over and reports, and calls the run off at the
/// milestone it is told to, if any.
#[derive(Default)]
struct Keeping {
    dependencies: std::sync::Mutex<Vec<Vec<(i128, i128)>>>,
    milestones: std::sync::Mutex<Vec<progress::Milestone>>,
    off_at: Option<fn(&progress::Milestone) -> bool>,
    off: std::sync::atomic::AtomicBool,
}

impl Keeping {
    fn called_off_at(milestone: fn(&progress::Milestone) -> bool) -> Self {
        Self {
            off_at: Some(milestone),
            ..Self::default()
        }
    }

    fn dependencies(&self) -> Vec<Vec<(i128, i128)>> {
        self.dependencies
            .lock()
            .expect("no panic holds this lock")
            .clone()
    }

    /// The rounds of lattices sieved.
    fn rounds(&self) -> usize {
        self.milestones
            .lock()
            .expect("no panic holds this lock")
            .iter()
            .filter(|milestone| matches!(milestone, progress::Milestone::LatticesSieved { .. }))
            .count()
    }

    fn reported(&self, milestone: impl Fn(&progress::Milestone) -> bool) -> bool {
        self.milestones
            .lock()
            .expect("no panic holds this lock")
            .iter()
            .any(milestone)
    }
}

impl progress::Observer for Keeping {
    fn observe(&self, _: progress::Algorithm, milestone: progress::Milestone) {
        if self.off_at.is_some_and(|at| at(&milestone)) {
            self.off.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.milestones
            .lock()
            .expect("no panic holds this lock")
            .push(milestone);
    }

    fn keep_dependency(&self, index: usize, pairs: &mut dyn Iterator<Item = (i128, i128)>) {
        let mut kept = self.dependencies.lock().expect("no panic holds this lock");
        assert_eq!(index, kept.len(), "the dependencies are not in order");
        kept.push(pairs.collect());
    }

    fn called_off(&self) -> bool {
        self.off.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// The thirty-four digit number of the tests below, and the options
/// that sieve it under a pair and bounds named, so nothing is raced.
fn kept_case() -> (BigUint, NumberFieldSieveOptions) {
    let text = "2653376516633118474876000170573281";
    let options = NumberFieldSieveOptions {
        overrides: SieveOverrides {
            rational_bound: Some(6_000),
            algebraic_bound: Some(4_000),
            region_bound: Some(256),
            ..SieveOverrides::default()
        },
        polynomial: Some(polynomial_selection::selected_pair(text)),
        ..NumberFieldSieveOptions::default()
    };
    (text.parse().expect("decimal digits"), options)
}

/// The special-`q` span past the first `q` whose relations factor
/// [`kept_case`].
const KEPT_CASE_SPAN: u64 = 220_000;

/// A harvest of [`kept_case`], enough to factor it.
fn kept_case_lines(n: &BigUint, options: &NumberFieldSieveOptions) -> Vec<String> {
    let lower = Parameters::of(n, options.overrides).q_lower();
    let range = QRange {
        from: lower,
        through: lower + KEPT_CASE_SPAN,
    };
    number_field_sieve_collect(n, options, range, &progress::Silent)
}

fn is_matrix(milestone: &progress::Milestone) -> bool {
    matches!(milestone, progress::Milestone::MatrixBuilt { .. })
}

fn is_square_root(milestone: &progress::Milestone) -> bool {
    matches!(milestone, progress::Milestone::SquareRootStarted { .. })
}

#[test]
fn dependencies_kept_go_to_the_square_root_without_a_matrix() {
    let (n, options) = kept_case();
    let splits = |divisor: &BigUint| {
        *divisor > BigUint::one() && *divisor < n && n.div_rem(divisor).1.is_zero()
    };
    let given = NumberFieldSieveOptions {
        gather_only: true,
        relation_lines: kept_case_lines(&n, &options),
        ..options
    };
    let keeper = Keeping::default();
    let first = number_field_sieve_with(&n, &given, &keeper).divisor;
    assert!(first.as_ref().is_some_and(splits), "the run did not factor");
    // The run says what it ran under, the settings it was given.
    assert!(
        keeper.reported(|milestone| matches!(
            milestone,
            progress::Milestone::ParametersTaken {
                region: 256,
                rational_bound: 6_000,
                algebraic_bound: 4_000,
                ..
            }
        )),
        "the run did not report the settings it was given"
    );
    let kept = keeper.dependencies();
    assert!(!kept.is_empty(), "the run handed over no dependency");
    assert!(
        kept.iter().all(|pairs| pairs.len() % 2 == 0),
        "a dependency of an odd count was handed over"
    );

    let watcher = Keeping::default();
    let again = number_field_sieve_with(
        &n,
        &NumberFieldSieveOptions {
            dependencies: kept.iter().cloned().map(KeptDependency::Pairs).collect(),
            ..given.clone()
        },
        &watcher,
    )
    .divisor;
    assert!(
        again.as_ref().is_some_and(splits),
        "the dependencies kept did not factor"
    );
    assert!(
        watcher.reported(|milestone| *milestone
            == progress::Milestone::DependenciesImported {
                dependencies: kept.len(),
            }),
        "the dependencies were not all read"
    );
    assert!(!watcher.reported(is_matrix), "a matrix was built even so");
    assert!(
        watcher.dependencies().is_empty(),
        "dependencies given were handed back"
    );

    // What is no dependency costs a square root at most, and the matrix
    // decides: pairs that are no square, and relations that make none.
    let first_two: Vec<(i128, i128)> = kept[0][..2].to_vec();
    let watcher = Keeping::default();
    let even_so = number_field_sieve_with(
        &n,
        &NumberFieldSieveOptions {
            dependencies: vec![
                KeptDependency::Pairs(vec![(1, 1), (2, 3)]),
                KeptDependency::Pairs(first_two),
            ],
            ..given
        },
        &watcher,
    )
    .divisor;
    assert!(
        even_so.as_ref().is_some_and(splits),
        "a false dependency stopped the run"
    );
    assert!(
        watcher
            .reported(|milestone| *milestone
                == progress::Milestone::DependenciesImported { dependencies: 2 }),
        "the false dependencies were not read"
    );
    assert!(watcher.reported(is_matrix), "no matrix was built");
}

/// `x³ + 2` at 7 is 345, and `f'(7) = 147` shares 3 with it, so the
/// square root's first step answers without any numerical work.
fn a_pair_with_an_early_factor() -> (BigUint, PolynomialPair) {
    let n = BigUint::from_u64(345);
    let pair = PolynomialPair::new(
        rump::polynomial::PolyZ::from_i64_slice(&[2, 0, 0, 1]),
        rump::polynomial::PolyZ::from_i64_slice(&[-7, 1]),
        &n,
        Some(1.0),
    )
    .expect("the pair holds for 345");
    (n, pair)
}

#[test]
fn a_call_off_at_the_square_root_decodes_nothing() {
    let (n, pair) = a_pair_with_an_early_factor();
    let keeper = Keeping::called_off_at(is_square_root);
    let decoded = std::sync::atomic::AtomicUsize::new(0);
    let expand = |(): &()| {
        decoded.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(vec![(2, 1), (3, 1)])
    };
    let one = Parallelism::Fixed(std::num::NonZeroUsize::MIN);
    let split = first_split(&n, &pair, &[()], expand, one, None, &keeper);
    assert_eq!(split, None);
    assert_eq!(decoded.load(std::sync::atomic::Ordering::Relaxed), 0);
}

#[test]
fn a_call_off_while_decoding_drops_the_dependency() {
    let (n, pair) = a_pair_with_an_early_factor();
    let one = Parallelism::Fixed(std::num::NonZeroUsize::MIN);
    let keeper = Keeping::called_off_at(|_| false);
    let expand = |(): &()| Ok(vec![(2, 1), (3, 1)]);
    assert_eq!(
        first_split(&n, &pair, &[()], expand, one, None, &keeper),
        Some(BigUint::from_u64(3)),
        "the control: not called off, the early factor stands"
    );
    let expand = |(): &()| {
        keeper.off.store(true, std::sync::atomic::Ordering::Relaxed);
        Ok(vec![(2, 1), (3, 1)])
    };
    assert_eq!(
        first_split(&n, &pair, &[()], expand, one, None, &keeper),
        None
    );
}

/// A race called off chooses nothing: called off before it begins, no
/// finalist is sieved; called off at the first finalist's report, the
/// round's reports are all it makes and there is no second round.
#[test]
fn a_race_called_off_chooses_nothing() {
    let (n, options) = kept_case();
    let pair = options
        .polynomial
        .clone()
        .expect("the kept case names its pair");
    let finalists = vec![(1.0, pair.clone()), (1.0, pair)];
    let one = Parallelism::Fixed(std::num::NonZeroUsize::MIN);
    let is_report = |milestone: &progress::Milestone| {
        matches!(milestone, progress::Milestone::FinalistSieved { .. })
    };

    let keeper = Keeping::called_off_at(|_| false);
    keeper.off.store(true, std::sync::atomic::Ordering::Relaxed);
    let raced = race_finalists(&n, finalists.clone(), options.overrides, one, &keeper);
    assert!(raced.is_none(), "a race called off chose {raced:?}");
    assert!(
        !keeper.reported(is_report),
        "a race called off sieved a finalist"
    );

    let keeper = Keeping::called_off_at(is_report);
    let raced = race_finalists(&n, finalists, options.overrides, one, &keeper);
    assert!(raced.is_none(), "a race called off chose {raced:?}");
    let reports = keeper
        .milestones
        .lock()
        .expect("no panic holds this lock")
        .iter()
        .filter(|milestone| is_report(milestone))
        .count();
    assert_eq!(reports, 2, "a race called off went on past its round");
}

/// With the pair given and the region, the bounds and the first special
/// `q` named, the plan is what was named: nothing is probed or counted
/// for it, and its provenance says so. With no first `q` named that one
/// is counted, the rest stands as named, and the provenance says that.
#[test]
fn a_plan_with_everything_named_is_taken_as_named() {
    let (n, options) = kept_case();
    let pair = options
        .polynomial
        .clone()
        .expect("the kept case names its pair");
    let keeper = Keeping::default();
    let one = Parallelism::Fixed(std::num::NonZeroUsize::MIN);
    let chosen = |overrides: SieveOverrides| {
        choose(
            &n,
            one,
            &keeper,
            SampleCap(None),
            overrides,
            Some(&pair),
            &[],
        )
        .expect("the pair holds")
    };
    let first_q = Parameters::of(&n, options.overrides).q_lower();
    let plan = chosen(SieveOverrides {
        q_lower: Some(first_q),
        ..options.overrides
    });
    let counted = chosen(options.overrides);
    assert_eq!(counted.parameters_from, ParametersSource::Counted);
    assert_eq!(counted.parameters.with_first_q(first_q), plan.parameters);
    assert_eq!(plan.pair, pair);
    assert_eq!(plan.pair_from, PairSource::Given);
    assert_eq!(plan.parameters_from, ParametersSource::Named);
    assert_eq!(
        plan.parameters.rational_bound,
        options.overrides.rational_bound.expect("named")
    );
    assert_eq!(
        plan.parameters.algebraic_bound,
        options.overrides.algebraic_bound.expect("named")
    );
    assert!(
        !keeper.reported(|milestone| matches!(
            milestone,
            progress::Milestone::FinalistSieved { .. }
                | progress::Milestone::ParametersProbed { .. }
                | progress::Milestone::LatticesSieved { .. }
        )),
        "a named plan was measured"
    );
    let widened = plan.clone().widened(1);
    assert_eq!(
        widened.parameters_from,
        ParametersSource::Widened { from: 1 }
    );
    assert_eq!(widened.parameters, plan.parameters.widened());
    assert_eq!(widened.pair, plan.pair);
    let sampled = plan.sampled(7);
    assert_eq!(sampled.parameters_from, ParametersSource::Sampled { q: 7 });
    assert_eq!(sampled.parameters.q_budget, 7);
}

/// Naming either base bound or the region keeps the schedule's other
/// settings too: scoring a partly named shape must not compact its
/// unnamed bounds or caps behind the caller's back.
#[test]
fn named_shapes_are_not_compacted_for_polynomial_selection() {
    let n: BigUint = format!(
        "1{}",
        "0".repeat(config::CONFIG.schedule.compact_from_digits)
    )
    .parse()
    .unwrap();
    let automatic = SieveOverrides::default();
    let row = Parameters::of(&n, automatic);
    let expected = plan::expected_parameters(&n, automatic);
    assert_ne!(expected, row);
    assert_eq!(expected, row.compact());
    for named in [
        SieveOverrides {
            rational_bound: Some(6_000),
            ..automatic
        },
        SieveOverrides {
            algebraic_bound: Some(4_000),
            ..automatic
        },
        SieveOverrides {
            region_bound: Some(256),
            ..automatic
        },
    ] {
        assert_eq!(
            plan::expected_parameters(&n, named),
            Parameters::of(&n, named),
            "a named shape was compacted before polynomial selection"
        );
    }
}

/// The dense fallback works over the live columns, not the width the
/// filtering kept: a matrix five thousand wide whose rows touch three
/// columns is within the dense limit, and the dependencies it finds
/// sum to zero over the original rows.
#[test]
fn the_dense_fallback_solves_over_the_live_columns() {
    let width = DENSE_SOLVER_LIMIT + 1_000;
    let rows: Vec<Vec<u32>> = vec![
        vec![1_000, 2_000],
        vec![2_000, 3_000],
        vec![1_000, 3_000],
        vec![1_000, 2_000],
        vec![2_000, 3_000],
    ];
    let original = rows.clone();
    let reduced = filter_merge(SparseMatrix::new(width, rows), 1, KEPT_EXCESS);
    assert!(reduced.columns() > DENSE_SOLVER_LIMIT);
    assert!(reduced.live_columns() <= 3);
    let dependencies = dense_dependencies(&reduced);
    assert!(
        !dependencies.is_empty(),
        "no dependency among five rows on three columns"
    );
    for dependency in &dependencies {
        let mut parity = vec![0u8; width];
        for &row in &reduced.expand(dependency) {
            for &column in &original[row] {
                parity[column as usize] ^= 1;
            }
        }
        assert!(
            parity.iter().all(|&bit| bit == 0),
            "a dependency that is none"
        );
    }
}

/// A pair built for another number is refused at the one boundary
/// every plan passes, before anything is measured: the plan, the
/// complete plan, the choice and the forecast all refuse it with the
/// same reason, and the choice and the forecast say so.
#[test]
fn a_pair_for_another_number_is_refused_at_every_entry() {
    // x² + 1 and x − 8 hold for 65 and for nothing else.
    let sixty_five = BigUint::from_u64(65);
    let pair = PolynomialPair::new(
        rump::polynomial::PolyZ::from_i64_slice(&[1, 0, 1]),
        rump::polynomial::PolyZ::from_i64_slice(&[-8, 1]),
        &sixty_five,
        Some(1.0),
    )
    .expect("the pair holds for 65");
    let other = BigUint::from_u64(1_022_117);
    let overrides = SieveOverrides::default();
    assert_eq!(
        Plan::given(&other, pair.clone(), overrides).map(|plan| plan.pair_from),
        Err(PlanRefused::OtherNumber)
    );
    assert_eq!(
        number_field_sieve_complete_plan(&other, pair.clone(), overrides).map(|_| ()),
        Err(PlanRefused::OtherNumber)
    );
    let one = Parallelism::Fixed(std::num::NonZeroUsize::MIN);
    let measured = |milestone: &progress::Milestone| {
        matches!(
            milestone,
            progress::Milestone::FinalistSieved { .. }
                | progress::Milestone::ParametersProbed { .. }
                | progress::Milestone::LatticesSieved { .. }
                | progress::Milestone::PolynomialChosen { .. }
        )
    };
    let keeper = Keeping::default();
    assert!(choose(
        &other,
        one,
        &keeper,
        SampleCap(None),
        overrides,
        Some(&pair),
        &[],
    )
    .is_none());
    assert!(
        keeper.reported(|milestone| matches!(
            milestone,
            progress::Milestone::RunFailed { reason } if reason.contains("another number")
        )),
        "the choice did not say why"
    );
    assert!(!keeper.reported(measured), "a refused pair was measured");
    let keeper = Keeping::default();
    let options = NumberFieldSieveOptions {
        polynomial: Some(pair.clone()),
        ..NumberFieldSieveOptions::default()
    };
    assert_eq!(number_field_sieve_forecast(&other, &options, &keeper), None);
    assert!(
        keeper.reported(|milestone| matches!(
            milestone,
            progress::Milestone::RunFailed { reason } if reason.contains("another number")
        )),
        "the forecast did not say why"
    );
    assert!(!keeper.reported(measured), "a refused pair was measured");
    // The positive control: for its own number the plan is admitted.
    assert!(Plan::given(&sixty_five, pair, overrides).is_ok());
}

/// A forecast is of a plan the run has: with no pair it forecasts
/// nothing and says so, and with one it searches, races and sieves
/// nothing.
#[test]
fn a_forecast_searches_and_sieves_nothing() {
    let (n, options) = kept_case();
    let measured = |milestone: &progress::Milestone| {
        matches!(
            milestone,
            progress::Milestone::FinalistSieved { .. }
                | progress::Milestone::ParametersProbed { .. }
                | progress::Milestone::LatticesSieved { .. }
                | progress::Milestone::PolynomialChosen { .. }
        )
    };
    let keeper = Keeping::default();
    let without = NumberFieldSieveOptions {
        polynomial: None,
        ..options.clone()
    };
    assert_eq!(number_field_sieve_forecast(&n, &without, &keeper), None);
    assert!(
        keeper.reported(|milestone| matches!(milestone, progress::Milestone::RunFailed { .. })),
        "the forecast did not say why"
    );
    assert!(
        !keeper.reported(measured),
        "a forecast with no pair searched"
    );
    let keeper = Keeping::default();
    let _ = number_field_sieve_forecast(&n, &options, &keeper);
    assert!(
        !keeper.reported(measured),
        "a forecast with its pair measured"
    );
}

#[test]
fn a_run_called_off_stops_and_reports_no_divisor() {
    let (n, options) = kept_case();

    // Before it begins: nothing is sieved.
    let keeper = Keeping::called_off_at(|_| true);
    assert_eq!(number_field_sieve_with(&n, &options, &keeper).divisor, None);
    assert_eq!(keeper.rounds(), 0, "a run called off sieved");

    // After its first round: no second.
    let keeper = Keeping::called_off_at(|milestone| {
        matches!(milestone, progress::Milestone::LatticesSieved { .. })
    });
    assert_eq!(number_field_sieve_with(&n, &options, &keeper).divisor, None);
    assert_eq!(keeper.rounds(), 1, "a run called off sieved on");
    assert!(
        !keeper.reported(is_matrix),
        "a run called off built a matrix"
    );

    // With its dependencies found: none is expanded or kept, and no
    // batch is called complete.
    let keeper = Keeping::called_off_at(|milestone| {
        matches!(milestone, progress::Milestone::DependenciesFound { .. })
    });
    assert_eq!(number_field_sieve_with(&n, &options, &keeper).divisor, None);
    assert!(
        keeper.dependencies().is_empty(),
        "a run called off kept a dependency"
    );
    assert!(
        !keeper.reported(is_square_root),
        "a run called off took a square root"
    );

    // With its matrix built: no square root, and no wider attempt.
    let keeper = Keeping::called_off_at(is_matrix);
    assert_eq!(number_field_sieve_with(&n, &options, &keeper).divisor, None);
    assert!(
        !keeper.reported(is_square_root),
        "a run called off took a square root"
    );
    assert!(
        !keeper.reported(|milestone| matches!(
            milestone,
            progress::Milestone::AttemptStarted { attempt: 2, .. }
        )),
        "a run called off widened"
    );
}

#[test]
fn a_plan_read_back_sieves_the_same_relations_in_the_same_order() {
    let (n, options) = kept_case();
    let pair = options.polynomial.clone().expect("the case names its pair");
    let read = PolynomialPair::parse_cado(&pair.to_cado(&n), &n).expect("read back");
    assert_eq!(read.skew().to_bits(), pair.skew().to_bits());
    let lower = Parameters::of(&n, options.overrides).q_lower();
    let range = QRange {
        from: lower,
        through: lower + 20_000,
    };
    let lines = |pair: PolynomialPair| {
        let options = NumberFieldSieveOptions {
            polynomial: Some(pair),
            ..options.clone()
        };
        number_field_sieve_collect(&n, &options, range, &progress::Silent)
    };
    let before = lines(pair);
    assert!(!before.is_empty());
    assert_eq!(before, lines(read));
}

#[test]
fn a_plan_keeps_every_schedule_through_its_settings() {
    let (_, options) = kept_case();
    let pair = options.polynomial.expect("the case names its pair");
    let rectangles = (30..=160)
        .map(Parameters::for_digits)
        .filter(|parameters| parameters.i_bound != parameters.j_bound)
        .count();
    assert!(rectangles > 0, "no schedule tries a rectangle");
    for digits in 30..=160 {
        let planned = Parameters::for_digits(digits);
        let plan = sieve_plan(pair.clone(), &planned);
        let mut overrides = SieveOverrides::default();
        for setting in crate::run::plan::plan_settings(&plan) {
            assert!(
                crate::run::plan::apply_override(&mut overrides, &setting),
                "{digits} digits: `{setting}`"
            );
        }
        assert_eq!(
            Parameters::for_digits(digits).with_overrides(overrides),
            Parameters {
                q_lower_override: Some(planned.q_lower()),
                ..planned
            },
            "{digits} digits"
        );
    }
}

#[test]
fn a_plan_is_everything_a_share_needs_and_nothing_it_can_derive() {
    // The plan is a measurement: the search is priced against the run's
    // own sieve, timed, so two calls need not agree — which is precisely
    // why it is taken once and told to every share rather than derived by
    // each.
    // What it must be is complete and usable.
    let text = "2653376516633118474876000170573281";
    let n: BigUint = text.parse().expect("decimal digits");
    let options = NumberFieldSieveOptions::default();
    let plan = number_field_sieve_plan(&n, &options, &crate::progress::Silent).expect("a plan");
    assert!(plan.pair.holds_for(&n), "the plan's pair is for another n");
    assert!(plan.rational_bound > 0 && plan.algebraic_bound > 0);
    assert!(plan.region > 0, "a share would sieve no positions");
    assert!(plan.q_lower > 0, "a share would start at nothing");

    // A share given the plan sieves it, rather than choosing again.
    let overrides = SieveOverrides {
        rational_bound: Some(plan.rational_bound),
        algebraic_bound: Some(plan.algebraic_bound),
        region_bound: Some(plan.region),
        rows: Some(plan.rows),
        ..SieveOverrides::default()
    };
    let share = number_field_sieve_collect(
        &n,
        &NumberFieldSieveOptions {
            overrides,
            polynomial: Some(plan.pair.clone()),
            ..options.clone()
        },
        QRange {
            from: plan.q_lower,
            through: plan.q_lower + 40_000,
        },
        &crate::progress::Silent,
    );
    assert!(
        !share.is_empty(),
        "a share of the plan's own range found nothing"
    );

    // Degenerate inputs have no plan rather than a meaningless one.
    for degenerate in [4u64, 1_000_000, 1_000_003] {
        assert!(
            number_field_sieve_plan(
                &BigUint::from_u64(degenerate),
                &options,
                &crate::progress::Silent
            )
            .is_none(),
            "{degenerate} was given a plan"
        );
    }
}

#[test]
fn candidates_are_raced_in_place_of_a_search() {
    // A search split across machines hands its slices' finalists to one
    // planner. Given candidates, the plan is one of them: the planner
    // races, and searches for nothing.
    let text = "2653376516633118474876000170573281";
    let n: BigUint = text.parse().expect("decimal digits");
    // Two base-m pairs, the monic cubic and a quartic with a small
    // leading coefficient: enough to race.
    let candidates: Vec<PolynomialPair> = [
        polynomial_selection::for_degree(&n, 3, Parallelism::Available),
        polynomial_selection::for_degree_with_leading(&n, 4, 6, Parallelism::Available)
            .map(|(_, pair)| pair),
    ]
    .into_iter()
    .flatten()
    .collect();
    assert!(candidates.len() > 1, "two candidates at least make a race");
    let plan = number_field_sieve_plan(
        &n,
        &NumberFieldSieveOptions {
            candidates: candidates.clone(),
            ..NumberFieldSieveOptions::default()
        },
        &crate::progress::Silent,
    )
    .expect("a plan");
    assert!(
        candidates.contains(&plan.pair),
        "the plan's pair is none of the candidates"
    );
    // Below the quartic band there is no search to slice: a slice hands
    // back nothing, and the planner given nothing falls back itself.
    assert!(
        number_field_sieve_finalists(
            &n,
            &NumberFieldSieveOptions::default(),
            &crate::progress::Silent
        )
        .expect("admitted")
        .is_empty(),
        "a slice below the search's band found finalists"
    );
}

/// A supplied pair's gather and root lane use the settings the collector
/// would use, including the scheduled first q when none is named. They
/// do not select a new starting point for relations already collected.
#[test]
fn gathers_and_root_lanes_keep_the_supplied_pairs_parameters() {
    let (n, options) = kept_case();
    assert!(options.overrides.q_lower.is_none());
    let lower = Parameters::of(&n, options.overrides).q_lower();
    for (gather_only, roots_only) in [(true, false), (false, true)] {
        let keeper = Keeping::default();
        let run = number_field_sieve_with(
            &n,
            &NumberFieldSieveOptions {
                gather_only,
                roots_only,
                ..options.clone()
            },
            &keeper,
        );
        assert!(run.divisor.is_none(), "no relations or dependencies given");
        assert!(
            keeper.reported(|milestone| matches!(
                milestone,
                progress::Milestone::ParametersTaken { first_q, provenance, .. }
                    if *first_q == lower && provenance == "the pair given, the parameters named"
            )),
            "the supplied pair's parameters were selected again"
        );
        assert_eq!(keeper.rounds(), 0);

        // The direct path still admits the supplied pair: another
        // number's pair must fail before any attempt consumes it.
        let refused = Keeping::default();
        let _ = number_field_sieve_with(
            &n,
            &NumberFieldSieveOptions {
                gather_only,
                roots_only,
                polynomial: Some(polynomial_selection::selected_pair(
                    "16460086406462558636263720979084051803025449",
                )),
                ..options.clone()
            },
            &refused,
        );
        assert!(refused.reported(|milestone| matches!(
            milestone,
            progress::Milestone::RunFailed { reason }
                if reason == &PlanRefused::OtherNumber.to_string()
        )));
        assert!(!refused
            .reported(|milestone| matches!(milestone, progress::Milestone::AttemptStarted { .. })));
    }
}

#[test]
fn a_gather_told_not_to_sieve_says_it_is_short_rather_than_sieving() {
    // A coordinator that has collected a round wants to know whether it
    // was enough. A run that quietly sieves the difference answers by
    // doing the work the other machines were there for — and then, if it
    // still falls short, widens and sieves from nothing at other bounds.
    let (n, case) = kept_case();
    let lower = Parameters::of(&n, case.overrides).q_lower();
    // A coordinator gives the gather the complete plan used to collect
    // its inputs, including the first q; nothing is selected again.
    let options = NumberFieldSieveOptions {
        overrides: SieveOverrides {
            q_lower: Some(lower),
            ..case.overrides
        },
        ..case
    };
    let share = number_field_sieve_collect(
        &n,
        &options,
        QRange {
            from: lower,
            through: lower + 40_000,
        },
        &crate::progress::Silent,
    );
    assert!(!share.is_empty(), "the share collected nothing to cut down");
    // Far too few to make a matrix. The gather's sample predicts a
    // shortfall, but an explicit gather must reach the actual filter.
    let scraps: Vec<String> = share.iter().take(20).cloned().collect();

    // Told not to sieve, the run sieves no round: counted, not inferred
    // from the absence of a divisor.
    let keeper = Keeping::default();
    assert!(
        number_field_sieve_with(
            &n,
            &NumberFieldSieveOptions {
                gather_only: true,
                relation_lines: scraps.clone(),
                ..options.clone()
            },
            &keeper,
        )
        .divisor
        .is_none(),
        "a gather told not to sieve factored it anyway"
    );
    assert_eq!(keeper.rounds(), 0, "a gather told not to sieve sieved");
    assert!(
        keeper.reported(|milestone| matches!(
            milestone,
            progress::Milestone::HarvestForecast { distinct, forecast, .. }
                if distinct < forecast
        )),
        "the gather's sample forecasts a shortfall"
    );
    assert!(
        keeper.reported(|milestone| matches!(
            milestone,
            progress::Milestone::RelationsImported { relations, .. }
                if *relations == scraps.len()
        )),
        "the short forecast did not veto the explicit gather"
    );
    assert!(
        keeper.reported(|milestone| matches!(
            milestone,
            progress::Milestone::ShortfallTopUp { rows, columns }
                if *rows <= *columns
        )),
        "the actual filtered matrix reports its shortfall"
    );

    // Reading past the forecast still requires the gather's memory
    // admission. A byte cannot admit its first pass, and no relations
    // are imported after that refusal.
    let refused = Keeping::default();
    let _ = number_field_sieve_with(
        &n,
        &NumberFieldSieveOptions {
            gather_only: true,
            relation_lines: scraps.clone(),
            memory: Some(crate::run::memory::Memory::of(1)),
            ..options.clone()
        },
        &refused,
    );
    assert!(refused.reported(|milestone| matches!(
        milestone,
        progress::Milestone::MemoryRefused {
            stage: "survivors",
            ..
        }
    )));
    assert!(!refused
        .reported(|milestone| matches!(milestone, progress::Milestone::RelationsImported { .. })));
    assert_eq!(refused.rounds(), 0);

    // The same scraps without the flag are allowed to sieve, with their
    // scratch charged just as for a harvest begun here.
    let memory = crate::run::memory::Memory::of(u64::MAX);
    let keeper = Keeping::default();
    assert!(
        number_field_sieve_with(
            &n,
            &NumberFieldSieveOptions {
                relation_lines: scraps,
                memory: Some(Arc::clone(&memory)),
                ..options
            },
            &keeper,
        )
        .divisor
        .is_some(),
        "without the flag the run should sieve the difference and finish"
    );
    assert!(keeper.rounds() > 0, "the difference was not sieved");
    assert!(
        keeper
            .milestones
            .lock()
            .unwrap()
            .iter()
            .take_while(|milestone| !matches!(
                milestone,
                progress::Milestone::LatticesSieved { .. }
            ))
            .any(|milestone| matches!(
                milestone, progress::Milestone::MemoryAdmitted { stage: "sieve", stated, .. }
                    if *stated > 0
            )),
        "the imported top-up must be charged before its first sieve round"
    );
    assert_eq!(memory.standing().1, 0, "the scratch charge was released");
}

#[test]
fn two_shares_of_a_range_find_what_one_share_of_it_finds() {
    // A share has no target, so the yield projection that stops a run
    // short must not stop it: otherwise the halves of a range stop at
    // different places and the parts between are never swept. Caught by
    // measurement — one host over a whole range collected 251,595
    // relations where four hosts over its quarters collected 314,822.
    let (n, options) = kept_case();
    let lower = Parameters::of(&n, options.overrides).q_lower();
    let (middle, top) = (lower + 30_000, lower + 60_000);
    let pairs = |lines: Vec<String>| -> std::collections::BTreeSet<String> {
        lines
            .iter()
            .filter_map(|line| line.split(':').next().map(str::to_owned))
            .collect()
    };
    let whole = pairs(number_field_sieve_collect(
        &n,
        &options,
        QRange {
            from: lower,
            through: top,
        },
        &crate::progress::Silent,
    ));
    let mut halves = pairs(number_field_sieve_collect(
        &n,
        &options,
        QRange {
            from: lower,
            through: middle,
        },
        &crate::progress::Silent,
    ));
    halves.extend(pairs(number_field_sieve_collect(
        &n,
        &options,
        QRange {
            from: middle,
            through: top,
        },
        &crate::progress::Silent,
    )));
    assert!(!whole.is_empty(), "the range yielded nothing to compare");
    assert_eq!(
        whole, halves,
        "the halves of a range do not sweep what the whole of it does"
    );
    // One collector over both halves in turn, its scratches carried from
    // the first to the second, makes the lines two collections make.
    let mut collector = Collector::new(&n, &options).expect("a pair to sieve");
    for (from, through) in [(lower, middle), (middle, top)] {
        let range = QRange { from, through };
        assert_eq!(
            collector.collect(range, &crate::progress::Silent),
            number_field_sieve_collect(&n, &options, range, &crate::progress::Silent),
            "a collector kept across ranges sieves {from}..{through} as a fresh one does"
        );
    }
}

#[test]
fn a_prime_on_a_share_boundary_belongs_to_the_share_it_opens() {
    // A range includes `from` and the supply starts strictly after its
    // cursor: passed unchanged, the cursor loses the prime on every cut,
    // from the share it opens and from the one it closes. One cut inside
    // the base, one above it, the ideals of each prime taken whole.
    let (n, base_options) = kept_case();
    let pair = base_options.polynomial.clone().expect("a named pair");
    let bases = factor_bases::build(&pair, 6_000, 4_000, CHARACTERS, Parallelism::Available);
    let pairs = |lines: Vec<String>| -> std::collections::BTreeSet<String> {
        lines
            .iter()
            .filter_map(|line| line.split(':').next().map(str::to_owned))
            .collect()
    };
    for workers in [1, 2] {
        let options = NumberFieldSieveOptions {
            parallelism: Parallelism::Fixed(
                std::num::NonZeroUsize::new(workers).expect("a worker"),
            ),
            ..base_options.clone()
        };
        let collect = |from, through| {
            pairs(number_field_sieve_collect(
                &n,
                &options,
                QRange { from, through },
                &crate::progress::Silent,
            ))
        };
        for past in [2_000, 8_000] {
            // The first prime past `past` whose lattices find a relation,
            // within the span whose relations factor the case.
            let mut lower = past;
            let (cut, alone) = loop {
                let cut = special_q::special_qs(pair.algebraic(), &bases, lower, 1)[0].prime;
                assert!(
                    cut <= past + KEPT_CASE_SPAN,
                    "no lattice of a q in ({past}, {cut}) found a relation"
                );
                let alone = collect(cut, cut + 1);
                if !alone.is_empty() {
                    break (cut, alone);
                }
                lower = cut + 1;
            };
            let (from, through) = (cut - 64, cut + 64);
            let mut halves = collect(from, cut);
            halves.extend(collect(cut, through));
            assert_eq!(collect(from, through), halves, "the cut at {cut} lost q");
            assert!(alone.is_subset(&halves));
        }
        // Nothing to draw: the bottom of the number line and an empty range.
        assert!(collect(0, 2).is_empty());
        assert!(collect(1, 2).is_empty());
        assert!(collect(5_003, 5_003).is_empty());
    }
}

#[test]
fn a_row_filtering_emptied_is_a_dependency() {
    // Two distinct pairs with one parity row: filtering merges them into
    // a row with no entries, a matrix of nothing, and that row is the
    // dependency. Their product is a square on both sides, 24² ≡ 11²
    // modulo 65, and the factors come with no sieving and no solver.
    let n = BigUint::from_u64(65);
    let pair = PolynomialPair::new(
        rump::polynomial::PolyZ::from_i64_slice(&[1, 0, 1]),
        rump::polynomial::PolyZ::from_i64_slice(&[-8, 1]),
        &n,
        Some(1.0),
    )
    .expect("the pair holds for 65");
    let one = Parallelism::Fixed(std::num::NonZeroUsize::MIN);
    let bases = factor_bases::build(&pair, 100, 100, CHARACTERS, one);
    let caps = confirmation::Leftovers::default();
    let lines = [(1, 1), (73, 17)]
        .map(|(a, b)| {
            let relation = confirmation::examine(&pair, &bases, a, b, None, caps, None)
                .expect("a smooth relation");
            relation_io::to_line(&relation, &bases)
        })
        .to_vec();
    let overrides = SieveOverrides {
        rational_bound: Some(100),
        algebraic_bound: Some(100),
        ..SieveOverrides::default()
    };
    let plan = Plan::given(&n, pair.clone(), overrides).expect("the pair holds");
    // Below the size a whole run accepts, so the attempt itself.
    let divisor = attempt(
        &n,
        &plan,
        one,
        false,
        Given {
            carried: &harvest::Harvest::of_lines(&lines),
            kept: &[],
            gather_only: false,
            forecast_seed: 0,
            roots_only: false,
            observer: &crate::progress::Silent,
            memory: None,
        },
    )
    .expect("the skew holds")
    .expect("the empty row's roots split 65");
    assert!(divisor == BigUint::from_u64(5) || divisor == BigUint::from_u64(13));
}

#[test]
fn a_pair_two_shares_both_found_enters_the_matrix_once() {
    // Neighbouring shares find the same pair under different `q` — a
    // sixth of them at seventy digits. Two identical rows sum to nothing,
    // so the duplicate must go, and the one kept must not depend on the
    // order the shares arrived in.
    //
    // The lines are a real relation's: one a run kept, and the same pair
    // as its other lattice would have written it, the special `q` and
    // one of its other ideals changing places.
    let (n, options) = kept_case();
    let lines = kept_case_lines(&n, &options);
    let pair = options.polynomial.clone().expect("the case names its pair");
    let bases = factor_bases::build(&pair, 6_000, 4_000, CHARACTERS, Parallelism::Available);
    let (one, other, first_q) = lines
        .iter()
        .find_map(|line| {
            let fields: Vec<&str> = line.split(':').collect();
            let special = fields[3];
            let ideal = fields[2]
                .split(',')
                .find(|ideal| !ideal.is_empty() && !ideal.contains('^'))?;
            if special.is_empty() || special.contains('^') {
                return None;
            }
            let prime = |name: &str| name.split('/').next()?.parse::<u64>().ok();
            let (q, p) = (prime(special)?, prime(ideal)?);
            if q == p {
                return None;
            }
            let others: Vec<&str> = fields[2]
                .split(',')
                .map(|name| if name == ideal { special } else { name })
                .collect();
            let swapped = format!("{}:{}:{}:{ideal}", fields[0], fields[1], others.join(","));
            Some((line.clone(), swapped, q.min(p)))
        })
        .expect("a relation with a second ideal to stand as its special q");
    let (forwards, unreadable) = read_relations(
        &[one.clone(), other.clone()],
        &bases,
        &pair,
        Parallelism::Available,
    )
    .expect("in-memory harvest reads");
    assert_eq!(unreadable, 0, "both lines are true of the pair");
    let (backwards, _) = read_relations(
        &[other.clone(), one.clone()],
        &bases,
        &pair,
        Parallelism::Available,
    )
    .expect("in-memory harvest reads");
    assert_eq!(forwards.len(), 1, "the duplicate pair stayed");
    assert_eq!(
        forwards, backwards,
        "which duplicate survives depends on the order the shares arrived"
    );
    // The swapped line names a base ideal as its special `q`, which is
    // read as the base entry it is: the line with no special `q` comes
    // first, and it is the one kept.
    assert!(first_q < 4_000, "the swapped ideal is in the base");
    assert_eq!(
        forwards[0].special_q, None,
        "the first in the matrix's order is the one kept"
    );
    let (_, unreadable) = read_relations(
        &["not a relation".to_owned()],
        &bases,
        &pair,
        Parallelism::Available,
    )
    .expect("in-memory harvest reads");
    assert_eq!(unreadable, 1, "a bad line is counted, not fatal");

    // The pair's line of the least q broken in its rational factors: it
    // is chosen and will not parse, and the pair's other line is kept
    // in its place, whichever order the shares arrived in.
    let special_of = |line: &str| {
        line.split(':')
            .nth(3)
            .and_then(|special| special.split('/').next())
            .and_then(|prime| prime.parse::<u64>().ok())
    };
    let (least, most) = if special_of(&one) == Some(first_q) {
        (one, other)
    } else {
        (other, one)
    };
    let mut fields: Vec<&str> = least.split(':').collect();
    fields[1] = "999999937";
    let broken = fields.join(":");
    for shares in [
        [broken.clone(), most.clone()],
        [most.clone(), broken.clone()],
    ] {
        let (kept, unreadable) = read_relations(&shares, &bases, &pair, Parallelism::Available)
            .expect("in-memory harvest reads");
        assert_eq!(
            (kept.len(), unreadable),
            (1, 1),
            "the broken winner gives way to the pair's other line"
        );
        assert_eq!(
            kept[0].special_q.as_ref().map(|q| q.prime),
            special_of(&most),
            "the other line is the one kept"
        );
    }
}

fn split_of(text: &str) -> (BigUint, BigUint) {
    let n: BigUint = text.parse().expect("decimal digits");
    let divisor = number_field_sieve(&n).unwrap_or_else(|| panic!("no factor for {text}"));
    assert!(divisor > BigUint::one(), "{text}: trivial");
    assert!(divisor < n, "{text}: improper");
    let (cofactor, remainder) = n.div_rem(&divisor);
    assert!(remainder.is_zero(), "{text}: does not divide");
    (divisor, cofactor)
}

#[test]
fn splits_a_nineteen_digit_semiprime() {
    let (a, b) = split_of("7737210821380255499");
    let mut pair = [a.to_string(), b.to_string()];
    pair.sort();
    assert_eq!(pair, ["2587415111", "2990324509"]);
}

/// Runs the sieve on an imported non-monic pair and checks the split.
fn split_with_pair(f: &[i64], g: &[i64]) {
    use rump::polynomial::PolyZ;
    let (pair, n) =
        polynomial_pair::from_resultant(PolyZ::from_i64_slice(f), PolyZ::from_i64_slice(g));
    assert!(!pair.is_monic(), "the point is a non-monic pair");
    assert!(
        polynomial_selection::is_worth_sieving(&n),
        "{n}: the resultant must be an odd composite non-square"
    );
    let divisor = search(
        &n,
        Parallelism::Available,
        SampleCap(None),
        SieveOverrides::default(),
        Some(&pair),
        &[],
        Given {
            carried: &harvest::Harvest::of_lines(&[]),
            kept: &[],
            gather_only: false,
            forecast_seed: 0,
            roots_only: false,
            observer: &progress::Silent,
            memory: None,
        },
    )
    .unwrap_or_else(|| panic!("no factor of {n} on the imported pair"));
    assert!(
        divisor > BigUint::one() && divisor < n,
        "{n}: improper divisor"
    );
    assert!(n.rem(&divisor).is_zero(), "{n}: {divisor} does not divide");
}

#[test]
fn splits_on_an_imported_non_monic_cubic_pair() {
    // f = 6x³ − 901438x² − 459918x + 339591, g = 13x + 471424,
    // n = |Res(f, g)|: projective roots on both sides (2, 3 on the
    // algebraic side, 13 on the rational), the leading-coefficient
    // correction in the square root, and the count column, at odd
    // degree, where a lifting prime q ≡ 3 (mod 4) gives a field of
    // order 3 (mod 4) and the root in one exponentiation, and q ≡ 1
    // gives Tonelli–Shanks; the scan takes both.
    split_with_pair(&[339591, -459918, -901438, 6], &[471424, 13]);
}

#[test]
fn splits_on_an_imported_non_monic_quartic_pair() {
    // Even degree: a lifting prime's field has order 1 (mod 4), so
    // Tonelli–Shanks takes the root in it before the lift.
    split_with_pair(&[-6659, -12893, 13296, -8647, 10], &[-59098, 21]);
}

#[test]
fn degenerate_inputs_are_declined() {
    assert_eq!(
        number_field_sieve(&BigUint::from_u64(1_000_000)),
        Some(BigUint::from_u64(2))
    );
    let p = BigUint::from_u64(1_000_003);
    assert_eq!(number_field_sieve(&p.square()), Some(p));
    // A prime has no proper divisor; the sieve must decline, not spin.
    assert_eq!(number_field_sieve(&BigUint::from_u64(1_000_003)), None);
}

/// The first pass's survivors hold every relation the exact rule keeps.
/// Over the kept case's harvest the parity rows of all its relations are
/// peeled over every column, and each relation left has its fingerprint
/// among the survivors found from the columns beyond the bases; some
/// relations do not survive; the harvest read again among the survivors
/// is those relations and no others; and with the surplus cliques removed
/// the survivors left are fewer and keep the excess the matrix needs.
#[test]
fn the_survivors_hold_every_row_of_the_exact_core() {
    let (n, options) = kept_case();
    let lines = kept_case_lines(&n, &options);
    let pair = options.polynomial.clone().expect("the case names its pair");
    let workers = Parallelism::Available;
    let bases = factor_bases::build(&pair, 6_000, 4_000, CHARACTERS, workers);
    let (relations, _) =
        read_relations(&lines, &bases, &pair, workers).expect("in-memory harvest reads");
    let layout = relation::Layout::of(&bases, &relations, workers);
    let rows: Vec<Vec<u32>> = relations
        .iter()
        .map(|relation| relation.parity_row(&bases, &layout))
        .collect();
    let mut kept = vec![true; rows.len()];
    loop {
        let mut weight = vec![0usize; layout.width()];
        for (row, _) in rows.iter().zip(&kept).filter(|(_, &kept)| kept) {
            for &column in row {
                weight[column as usize] += 1;
            }
        }
        let mut removed = false;
        for (row, kept) in rows.iter().zip(&mut kept) {
            if *kept && row.iter().any(|&column| weight[column as usize] == 1) {
                *kept = false;
                removed = true;
            }
        }
        if !removed {
            break;
        }
    }
    let key = |relation: &relation::Relation| harvest::fingerprint(relation.a, relation.b);
    let exact: Vec<u64> = relations
        .iter()
        .zip(&kept)
        .filter(|(_, &kept)| kept)
        .map(|(relation, _)| key(relation))
        .collect();
    assert!(!exact.is_empty(), "the case's harvest has a core");
    let surviving = || {
        let mut left_out = Vec::new();
        let sparse = relations
            .iter()
            .map(|relation| survivors::Sparse::of(relation, &mut left_out))
            .collect();
        assert!(
            left_out.is_empty(),
            "a relation has at most five such columns"
        );
        survivors::survivors(sparse, &left_out, workers)
    };
    let keys = surviving().into_keys();
    assert!(
        exact.iter().all(|key| keys.binary_search(key).is_ok()),
        "a row of the core is not among the survivors"
    );
    assert!(
        keys.len() < relations.len(),
        "nothing was removed of {}",
        relations.len()
    );
    let harvest = harvest::Harvest::of_lines(&lines);
    let (again, unreadable) = harvest::distinct_relations(
        &harvest,
        &bases,
        &pair,
        workers,
        keys.len(),
        Some(&keys),
        None,
        |relation| relation,
    )
    .expect("lines in hand read");
    assert_eq!(unreadable, 0);
    let mut read: Vec<u64> = again.iter().map(key).collect();
    read.sort_unstable();
    assert_eq!(read, keys);
    // With the cliques removed what is left is of the survivors, fewer,
    // and still has the excess the matrix keeps, over every column its
    // rows set.
    let excess = |keys: &[u64]| {
        let mut columns = std::collections::HashSet::new();
        let mut count = 0i64;
        for (relation, row) in relations.iter().zip(&rows) {
            if keys.binary_search(&key(relation)).is_ok() {
                columns.extend(row.iter().copied());
                count += 1;
            }
        }
        count - columns.len() as i64
    };
    let without = surviving().without_cliques(KEPT_EXCESS + bases.columns());
    assert!(without.iter().all(|key| keys.binary_search(key).is_ok()));
    assert!(without.len() < keys.len(), "no clique was removed");
    assert!(excess(&keys) > KEPT_EXCESS as i64);
    assert!(
        excess(&without) >= KEPT_EXCESS as i64,
        "the excess left is {}",
        excess(&without)
    );
    println!(
        "{} relations, {} survive the singletons, {} the exact rule, {} the cliques (excess {} then {})",
        relations.len(),
        keys.len(),
        exact.len(),
        without.len(),
        excess(&keys),
        excess(&without)
    );
}
