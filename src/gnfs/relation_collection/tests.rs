//! Tests of a collection: its rounds, its count of what survives, and when it stops.

use super::crew::{Crew, Earliest, Fall};
use super::singleton_count::SingletonCount;
use super::*;
use crate::gnfs::confirmation::Leftovers;
use crate::gnfs::factor_bases;
use crate::gnfs::lattice_geometry::exact_skew;
use crate::gnfs::lattice_sieve::STEP_BATCH;
use crate::gnfs::lattice_sieve::{sieve_lattice, Region};
use crate::gnfs::polynomial_selection::selected_pair as setup;
use crate::gnfs::skew::Skew;
use crate::gnfs::special_q::{special_qs, special_qs_below};

fn no_bases() -> Bases {
    Bases {
        rational: vec![],
        algebraic: vec![],
        rational_confirmation: vec![],
        algebraic_confirmation: vec![],
        characters: vec![],
        rational_powers: vec![],
        algebraic_powers: vec![],
        rational_logs: vec![],
        algebraic_logs: vec![],
        rational_power_logs: vec![],
        algebraic_power_logs: vec![],
    }
}

fn bare() -> Relation {
    Relation {
        a: 1,
        b: 1,
        rational_negative: false,
        norm_negative: false,
        rational: vec![],
        algebraic: vec![],
        large_rationals: vec![],
        large_algebraics: vec![],
        special_q: None,
    }
}

/// A smooth row, a square leftover `[101, 101]` and an even special-`q`
/// valuation make the same parity row, and none is peeled as a singleton.
#[test]
fn even_powers_beyond_the_base_are_not_incidences() {
    use crate::gnfs::relation::{Layout, SpecialQ};
    let bases = no_bases();
    let smooth = bare();
    let square = Relation {
        large_rationals: vec![101, 101],
        ..bare()
    };
    let even_q = Relation {
        special_q: Some(SpecialQ {
            prime: 101,
            root: 1,
            exponent: 2,
        }),
        ..bare()
    };
    let relations = [smooth.clone(), square.clone(), even_q.clone()];
    let layout = Layout::of(&bases, &relations, crate::Parallelism::Available);
    let smooth_row = smooth.parity_row(&bases, &layout);
    assert_eq!(square.parity_row(&bases, &layout), smooth_row);
    assert_eq!(even_q.parity_row(&bases, &layout), smooth_row);
    for relation in &relations {
        assert_eq!(counted(std::slice::from_ref(relation)), (1, 0));
    }
}

/// The ideal `(101, 1)` as the special `q` of one relation and a
/// leftover of another is one column, so neither relation is peeled.
#[test]
fn one_ideal_is_one_column_as_special_q_or_leftover() {
    use crate::gnfs::relation::{Layout, SpecialQ};
    let bases = no_bases();
    let as_q = Relation {
        special_q: Some(SpecialQ {
            prime: 101,
            root: 1,
            exponent: 1,
        }),
        ..bare()
    };
    let as_leftover = Relation {
        large_algebraics: vec![AlgebraicPrime {
            prime: 101,
            root: 1,
        }],
        ..bare()
    };
    let relations = [as_q.clone(), as_leftover.clone()];
    let layout = Layout::of(&bases, &relations, crate::Parallelism::Available);
    assert_eq!(layout.width(), bases.columns() + 1);
    assert_eq!(
        as_q.parity_row(&bases, &layout),
        as_leftover.parity_row(&bases, &layout)
    );
    assert_eq!(counted(&relations), (2, 1));
}

/// Singleton removal from scratch: the oracle for the kept count.
fn singleton_filtered(relations: &[Relation]) -> (usize, usize) {
    use std::collections::HashMap;
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    enum Column {
        Ideal(u64, u64),
        Rational(u64),
    }
    let mut ids: HashMap<Column, usize> = HashMap::with_capacity(relations.len() * 2);
    let mut carriers: Vec<Vec<usize>> = Vec::new();
    let mut rows: Vec<Vec<usize>> = Vec::with_capacity(relations.len());
    for (index, relation) in relations.iter().enumerate() {
        let columns = relation
            .odd_ideals()
            .into_iter()
            .map(|(prime, root)| Column::Ideal(prime, root))
            .chain(
                relation
                    .odd_large_rationals()
                    .into_iter()
                    .map(Column::Rational),
            );
        let mut row = Vec::new();
        for column in columns {
            let id = *ids.entry(column).or_insert_with(|| {
                carriers.push(Vec::new());
                carriers.len() - 1
            });
            carriers[id].push(index);
            row.push(id);
        }
        rows.push(row);
    }
    let mut live_carriers: Vec<usize> = carriers.iter().map(Vec::len).collect();
    let mut live = vec![true; relations.len()];
    let mut doomed: Vec<usize> = (0..relations.len())
        .filter(|&index| rows[index].iter().any(|&id| live_carriers[id] < 2))
        .collect();
    while let Some(index) = doomed.pop() {
        if !live[index] {
            continue;
        }
        live[index] = false;
        for &id in &rows[index] {
            live_carriers[id] -= 1;
            if live_carriers[id] == 1 {
                if let Some(&last) = carriers[id].iter().find(|&&carrier| live[carrier]) {
                    doomed.push(last);
                }
            }
        }
    }
    let survivors = live.iter().filter(|&&alive| alive).count();
    let live_columns = live_carriers.iter().filter(|&&count| count > 0).count();
    (survivors, live_columns)
}

/// The kept count of a harvest taken in at once.
fn counted(relations: &[Relation]) -> (usize, usize) {
    let mut count = SingletonCount::matrix();
    count.extend(relations);
    count.count()
}

/// The count kept across batches is the count from scratch after every
/// batch of a harvest whose leftovers collide and cascade: batches of
/// uneven size, squares and even special q among them, and relations
/// peeled after one batch alive after a later one.
#[test]
fn the_count_kept_across_batches_is_the_count_from_scratch() {
    use crate::gnfs::relation::SpecialQ;
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };
    let relations: Vec<Relation> = (0..3_000)
        .map(|_| Relation {
            large_rationals: (0..next(3)).map(|_| 1_000 + next(400)).collect(),
            large_algebraics: (0..next(2))
                .map(|_| AlgebraicPrime {
                    prime: 2_000 + next(300),
                    root: next(3),
                })
                .collect(),
            special_q: (next(4) == 0).then(|| SpecialQ {
                prime: 2_000 + next(300),
                root: next(3),
                exponent: if next(2) == 0 { 1 } else { 2 },
            }),
            ..bare()
        })
        .collect();
    let mut kept = SingletonCount::matrix();
    let (mut end, mut batches, mut revived, mut survived) = (0, 0, false, 0);
    while end < relations.len() {
        let start = end;
        end = (end + 1 + next(400) as usize).min(relations.len());
        kept.extend(&relations[..end]);
        let count = kept.count();
        assert_eq!(
            count,
            singleton_filtered(&relations[..end]),
            "after {end} relations"
        );
        revived |= count.0 > survived + (end - start);
        survived = count.0;
        batches += 1;
    }
    assert!(batches >= 8, "{batches} batches");
    assert!(
        revived,
        "no batch revived a relation an earlier one had peeled"
    );
}

/// Twenty rows with no leftovers and one odd special `q` each, `group`
/// rows to a `q`: the matrix count peels a lone `q` and keeps a shared one
/// as a column.
#[test]
fn the_matrix_count_peels_a_lone_special_q_and_keeps_a_shared_one() {
    use crate::gnfs::relation::SpecialQ;
    let primes: Vec<u64> = rump::number_theory::primes_past(101).take(20).collect();
    for (group, matrix) in [(1, (0, 0)), (2, (20, 10)), (5, (20, 4))] {
        let relations: Vec<Relation> = (0..20)
            .map(|i| Relation {
                a: i as i128 + 2,
                special_q: Some(SpecialQ {
                    prime: primes[i / group],
                    root: 1,
                    exponent: 1,
                }),
                ..bare()
            })
            .collect();
        assert_eq!(counted(&relations), matrix, "group {group}");
    }
}

/// A relation carrying the given rational leftovers.
fn carrying(rationals: &[u64]) -> Relation {
    Relation {
        large_rationals: rationals.to_vec(),
        ..bare()
    }
}

/// The kept count after each batch against a peel from scratch.
fn agrees_batch_by_batch(relations: &[Relation], batches: &[usize]) {
    let mut kept = SingletonCount::matrix();
    for &end in batches {
        kept.extend(&relations[..end]);
        assert_eq!(
            kept.count(),
            singleton_filtered(&relations[..end]),
            "after {end}"
        );
    }
}

/// n rows {p0, pᵢ} share p0 and each has its own singleton: one extension
/// scans p0's carriers once, so the work is linear, not n² + n.
#[test]
fn a_shared_column_is_scanned_once_per_extension() {
    for n in [128usize, 1_024] {
        let relations: Vec<Relation> = (0..n as u64).map(|i| carrying(&[7, 1_000 + i])).collect();
        let mut kept = SingletonCount::matrix();
        kept.extend(&relations);
        assert_eq!(kept.count(), (0, 0));
        assert!(
            kept.visits <= 2 * n,
            "{n} rows: {} carrier visits",
            kept.visits
        );
    }
}

/// Chains closed into a cycle only by the last batch, a star revived by
/// its partners, empty rows, and squared leftovers, each checked against a
/// peel from scratch after every batch.
#[test]
fn revival_matches_a_peel_from_scratch_on_structured_graphs() {
    // A chain p0-p1-...-p9 by rows {pᵢ, pᵢ₊₁}, closed by {p9, p0} last.
    let mut chain: Vec<Relation> = (0..9).map(|i| carrying(&[100 + i, 101 + i])).collect();
    chain.push(carrying(&[109, 100]));
    agrees_batch_by_batch(&chain, &[3, 6, 9, 10]);
    // A star whose singletons gain partners one batch at a time.
    let mut star: Vec<Relation> = (0..6).map(|i| carrying(&[7, 200 + i])).collect();
    star.extend((0..6).map(|i| carrying(&[200 + i])));
    agrees_batch_by_batch(&star, &[6, 7, 9, 12]);
    // Empty rows and a squared leftover, which is no incidence.
    let mixed = vec![
        bare(),
        carrying(&[300, 300]),
        carrying(&[301]),
        bare(),
        carrying(&[301]),
    ];
    agrees_batch_by_batch(&mixed, &[1, 2, 3, 5]);
}

#[test]
fn singleton_removal_cascades_to_a_fixed_point() {
    // 17 is a singleton, which kills the third; then 13, the second;
    // then 11, the first. The two sharing 19 survive.
    let relations = [
        carrying(&[11]),
        carrying(&[11, 13]),
        carrying(&[13, 17]),
        carrying(&[19]),
        carrying(&[19]),
    ];
    assert_eq!(counted(&relations), (2, 1));
}
use rump::BigInt;
use rump::BigUint;
use std::num::NonZeroUsize;

/// A representative exact skew for the tests.
fn skew_probe() -> Skew {
    Skew::approximating(150.0).expect("150 is a representable skew")
}

fn fixed(count: usize) -> Parallelism {
    Parallelism::Fixed(NonZeroUsize::new(count).expect("positive worker count"))
}

/// Leftovers that permit none: a cap of zero, not a cap at the bound.
fn strict() -> Leftovers {
    Leftovers::default()
}

#[test]
fn the_built_lattice_is_reduced_and_generates_what_it_should() {
    // The basis `build` returns has determinant ±q, so it generates the
    // q-lattice, and is reduced under the exact skewed metric; both
    // checked in integers.
    let weights = skew_probe();
    let [wa, wb] = weights.word_weights().expect("a word skew");
    let (wa, wb) = (i128::from(wa.get()), i128::from(wb.get()));
    let norm_sq = |v: (i128, i128)| {
        let (x, y) = (wa * v.0, wb * v.1);
        x * x + y * y
    };
    let dot = |u: (i128, i128), v: (i128, i128)| (wa * u.0) * (wa * v.0) + (wb * u.1) * (wb * v.1);

    for (q, r) in [(101u64, 37u64), (65537, 12345), (1_000_003, 999_999)] {
        let lattice = build(q, r, &skew_probe()).expect("q >= 2 and the skew is usable");
        let (u, v) = (lattice.u, lattice.v);
        assert_eq!(
            (u.0 * v.1 - u.1 * v.0).abs(),
            i128::from(q),
            "the reduced basis no longer generates the q-lattice for q = {q}"
        );
        // Reduced: no multiple of `u` shortens `v`.
        assert!(2 * dot(u, v).abs() <= norm_sq(u), "not reduced for q = {q}");
    }
}

#[test]
fn the_board_has_room_for_three_rounds_however_a_straggler_lags() {
    let crew = Crew::default();
    let ideal = AlgebraicPrime { prime: 7, root: 1 };
    assert!(crew.wants_round(0, false), "an empty board");
    for ahead in 1..=CONFIG.collection.most_rounds {
        crew.take_on(vec![ideal], 1);
        assert!(!crew.wants_round(ahead, false), "one is unbegun");
        assert!(crew.next(&crate::progress::Silent).is_some());
        assert_eq!(
            crew.wants_round(ahead, false),
            ahead < CONFIG.collection.most_rounds,
            "{ahead} rounds, every one begun"
        );
    }
    assert!(!crew.wants_round(1, true), "a dry supply");
}

/// A sieving thread that panics is reported to the harvest, which
/// fails on it, and the crew is still dismissed: the board is read
/// after the failure, poisoned or not, and neither the report nor the
/// dismissal panics a second time.
#[test]
fn a_fallen_thread_fails_the_harvest_and_the_crew_is_still_dismissed() {
    let crew = Crew::default();
    crew.take_on(vec![AlgebraicPrime { prime: 23, root: 6 }], 1);
    let fell = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _fall = Fall(&crew);
                panic!("injected");
            });
        });
    }));
    assert!(fell.is_err(), "the scope propagates the thread's panic");
    assert!(crew.board().fallen, "the fall was recorded");
    let reported = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| crew.round(false)));
    assert!(reported.is_err(), "the harvest fails on a fallen thread");
    // The dismissal and the board after it, as the unwind would use
    // them.
    crew.dismiss();
    assert!(crew.board().dismissed);
}

struct Off(std::sync::atomic::AtomicBool);
impl Observer for Off {
    fn observe(&self, _: Algorithm, _: Milestone) {}
    fn called_off(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Called off, the crew's unit of work is the share a thread holds:
/// the thread finishes it, at most [`STEP_BATCH`] lattices, takes no
/// more and dismisses the crew; the harvest asking for the round is
/// told none will be whole; and what the share built is on the board
/// as the dropped work the harvest reports.
#[test]
fn a_call_off_ends_the_crew_at_the_share_each_thread_holds() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let batch: Vec<AlgebraicPrime> = (0..64)
        .map(|index| AlgebraicPrime {
            prime: 101 + 2 * index,
            root: 1,
        })
        .collect();
    let crew = Crew::default();
    crew.take_on(batch, 1);
    let off = Off(AtomicBool::new(false));
    let shares = AtomicUsize::new(0);
    let earliest = std::thread::scope(|scope| {
        scope.spawn(|| {
            let _fall = Fall(&crew);
            while let Some((number, first, group)) = crew.next(&off) {
                shares.fetch_add(1, Ordering::Relaxed);
                // Called off while the share is held.
                off.0.store(true, Ordering::Relaxed);
                let outcomes = group
                    .iter()
                    .map(|_| LatticeOutcome::Built(Vec::new()))
                    .collect();
                crew.finish(number, first, outcomes);
            }
        });
        crew.round(false)
    });
    assert!(
        matches!(earliest, Earliest::Off),
        "the harvest was not told"
    );
    assert_eq!(
        shares.load(Ordering::Relaxed),
        1,
        "a share was taken past the call-off"
    );
    let board = crew.board();
    assert!(board.dismissed && board.called_off);
    let round = &board.rounds[0];
    assert_eq!(round.handed, STEP_BATCH);
    assert_eq!(round.pending, 64 - STEP_BATCH);
    let dropped: usize = board
        .rounds
        .iter()
        .map(|round| round.outcomes.iter().flatten().count())
        .sum();
    assert_eq!(
        dropped, STEP_BATCH,
        "the share held is finished and dropped"
    );
}

/// A thread waiting for a round asks again when it wakes: called off
/// before the round is given, it takes no share of it. A round whole
/// when the harvest asks for it is merged, called off or not.
#[test]
fn a_call_off_is_seen_on_waking_and_a_whole_round_is_still_merged() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let batch = |count: u64| -> Vec<AlgebraicPrime> {
        (0..count)
            .map(|index| AlgebraicPrime {
                prime: 101 + 2 * index,
                root: 1,
            })
            .collect()
    };

    // Idle at the call-off: the thread is in its wait for a round, the
    // run is called off, the round comes, and the thread takes none
    // of it.
    let crew = Crew::default();
    let off = Off(AtomicBool::new(false));
    let taken = std::thread::scope(|scope| {
        let waiting = scope.spawn(|| {
            let _fall = Fall(&crew);
            crew.next(&off)
        });
        // The count is written under the lock before the wait releases
        // it, so a count seen under the lock is a thread in the wait.
        while crew.board().waiting == 0 {
            std::thread::yield_now();
        }
        off.0.store(true, Ordering::Relaxed);
        crew.take_on(batch(STEP_BATCH as u64), 1);
        waiting.join().expect("the thread returns")
    });
    assert!(taken.is_none(), "a share was taken past the call-off");
    {
        let board = crew.board();
        assert!(board.called_off && board.dismissed);
        assert_eq!(board.rounds[0].handed, 0);
    }

    // Whole at the call-off: the one share is finished after the
    // call-off, the round is whole, and the harvest merges it.
    let crew = Crew::default();
    crew.take_on(batch(STEP_BATCH as u64), 1);
    let off = Off(AtomicBool::new(false));
    let earliest = std::thread::scope(|scope| {
        scope.spawn(|| {
            let _fall = Fall(&crew);
            while let Some((number, first, group)) = crew.next(&off) {
                off.0.store(true, Ordering::Relaxed);
                let outcomes = group
                    .iter()
                    .map(|_| LatticeOutcome::Built(Vec::new()))
                    .collect();
                crew.finish(number, first, outcomes);
            }
        });
        crew.round(false)
    });
    let Earliest::Whole(outcomes) = earliest else {
        panic!("a whole round was not merged");
    };
    assert_eq!(outcomes.len(), STEP_BATCH);
    assert!(
        crew.board().called_off,
        "the thread did not see the call-off"
    );
}

/// A prior with a pair twice is admitted once: the tally keeps the
/// first, and the counts the harvest starts from are of one.
#[test]
fn a_prior_pair_given_twice_is_kept_once() {
    let relation = bare();
    let tally = Tally::starting(vec![relation.clone(), relation], 0);
    assert_eq!(tally.relations.len(), 1);
    assert_eq!(tally.seen.len(), 1);
}

/// A supply that names an ideal twice is refused before it is sieved;
/// so is one that goes back, one whose batch begins at or below the
/// `lower` it was asked past, and so one that splits a prime across
/// batches; distinct roots of one prime in one batch are taken.
#[test]
fn the_supply_is_ascending_whole_and_names_an_ideal_once() {
    let q = |prime, root| AlgebraicPrime { prime, root };
    let mut frontier = Frontier::at(20);
    frontier.admit(20, &[q(23, 6), q(23, 9), q(29, 1)]);
    frontier.admit(29, &[q(31, 2)]);
    let refused = |batches: &[(u64, Vec<AlgebraicPrime>)]| {
        let batches = batches.to_vec();
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let mut frontier = Frontier::at(20);
            for (lower, batch) in &batches {
                frontier.admit(*lower, batch);
            }
        }))
        .is_err()
    };
    assert!(refused(&[(20, vec![q(23, 6), q(23, 6)])]), "an ideal twice");
    assert!(refused(&[(20, vec![q(29, 1), q(23, 6)])]), "going back");
    assert!(refused(&[(23, vec![q(23, 6)])]), "at the lower asked past");
    assert!(
        refused(&[(22, vec![q(23, 6)]), (23, vec![q(23, 16)])]),
        "a prime split across batches"
    );
}

/// A sweep given a repeated ideal refuses it before a lattice is
/// built: (23, 6) three times.
#[test]
#[should_panic(expected = "twice")]
fn a_sweep_refuses_a_repeated_ideal() {
    let setup = setup("2653376516633118474876000170573281");
    let bases = factor_bases::build(&setup, 4_000, 8_000, 32, fixed(1));
    let plan = LatticeSievePlan {
        region: Region::of(64, 64),
        skew: exact_skew(&setup).expect("a representable skew"),
        leftovers: strict(),
    };
    let mut calls = 0;
    let draw = |_lower, _wanted| {
        calls += 1;
        if calls == 1 {
            vec![AlgebraicPrime { prime: 23, root: 6 }; 3]
        } else {
            Vec::new()
        }
    };
    let mut scratches = Vec::new();
    let _ = sweep(
        &setup,
        &bases,
        &plan,
        20,
        fixed(1),
        draw,
        &crate::progress::Silent,
        &mut scratches,
    );
}

#[test]
fn a_sweep_takes_every_q_its_supply_holds() {
    // Late in a long range a whole round can be pairs found under a
    // lower `q`, a sixth of them at seventy digits, and the range still
    // has to be finished, or its rest is left to nobody. A sweep has no
    // rule that could stop it.
    let setup = setup("2653376516633118474876000170573281");
    let bases = factor_bases::build(&setup, 4_000, 8_000, 32, fixed(1));
    let plan = LatticeSievePlan {
        region: Region::of(64, 64),
        skew: exact_skew(&setup).expect("a representable skew"),
        leftovers: strict(),
    };
    let draw = |lower, wanted| special_qs_below(setup.algebraic(), &bases, lower, 40_000, wanted);
    let mut scratches = Vec::new();
    let silent = &crate::progress::Silent;
    let swept = sweep(
        &setup,
        &bases,
        &plan,
        8_000,
        fixed(1),
        draw,
        silent,
        &mut scratches,
    );
    let supply = special_qs_below(setup.algebraic(), &bases, 8_000, 40_000, usize::MAX);
    assert_eq!(swept.attempted, supply.len());
    assert_eq!(swept.highest_q, supply.last().expect("a supply").prime);

    // The workers choose nothing, and a harvest keeps the sweep's
    // relations in the same order, as far as its stopping rules let it go.
    let wide = sweep(
        &setup,
        &bases,
        &plan,
        8_000,
        fixed(4),
        draw,
        silent,
        &mut scratches,
    );
    let aimed = collect(
        &setup,
        &bases,
        &plan,
        8_000,
        supply.len(),
        Vec::new(),
        usize::MAX / 2,
        fixed(1),
        draw,
        silent,
        &mut scratches,
    );
    let lines = |run: &LatticeSieveRun| -> Vec<String> {
        let relations = run.relations.iter();
        relations
            .map(|relation| super::super::relation_io::to_line(relation, &bases))
            .collect()
    };
    assert!(!swept.relations.is_empty());
    assert_eq!(lines(&swept), lines(&wide));
    let aimed = lines(&aimed);
    assert!(!aimed.is_empty());
    assert_eq!(lines(&swept)[..aimed.len()], aimed);
}

#[test]
fn the_first_qs_of_a_supply_are_whole_primes() {
    let primes = |lower: u64, wanted: usize| {
        (lower + 1..lower + 1 + wanted as u64)
            .flat_map(|prime| {
                [
                    AlgebraicPrime { prime, root: 0 },
                    AlgebraicPrime { prime, root: 1 },
                ]
            })
            .collect::<Vec<_>>()
    };
    let mut first = first_qs(5, primes);
    assert_eq!(
        first(0, 3).len(),
        6,
        "the budget is passed by a prime's roots"
    );
    assert!(first(3, 3).is_empty(), "and then the supply is dry");
}

#[test]
fn special_qs_are_above_the_base_unramified_and_distinct() {
    let setup = setup("2653376516633118474876000170573281");
    let lower = 5_000;
    // Thirty-two characters above the bound the special q start at.
    let bases = factor_bases::build(&setup, 2_500, lower, 32, crate::Parallelism::Available);
    let qs = special_qs(setup.algebraic(), &bases, lower, 40);
    // At least the count asked for, and at most one prime's roots more:
    // the supply returns whole primes.
    assert!(qs.len() >= 40, "asked for 40 ideals, got {}", qs.len());
    assert!(
        qs.len() < 40 + 4,
        "overshoot should be bounded by the roots of one prime, got {}",
        qs.len()
    );
    // Characters start at CONFIG.bases.character_window times the bound, leaving the
    // most productive lattices, just above the base, to the sieve.
    let highest_character = bases
        .characters
        .iter()
        .map(|c| c.prime)
        .max()
        .expect("characters");
    assert!(
        bases.characters.iter().all(|c| c.prime > lower),
        "characters must come from above the bound, or they are base primes"
    );
    assert!(
        qs[0].prime < highest_character,
        "the first special q ({}) is above the last character ({}): the \
         characters have taken the band the sieve wants",
        qs[0].prime,
        highest_character
    );

    for q in &qs {
        assert!(
            !bases.is_character(q.prime, q.root),
            "({}, {}) carries a quadratic character: on that lattice \
             a − b·r ≡ 0 (mod q) everywhere, so the character is defined \
             at no point and every relation is dropped",
            q.prime,
            q.root
        );
    }

    let discriminant = setup.algebraic().discriminant().magnitude().clone();
    let mut seen = Vec::new();
    for q in &qs {
        assert!(q.prime > lower, "{} is not above the base", q.prime);
        assert_ne!(discriminant.rem_u64(q.prime), 0, "{} is ramified", q.prime);
        // And it really is a root.
        let modulus = BigUint::from_u64(q.prime);
        let value = setup
            .algebraic()
            .evaluate(&BigInt::from_biguint(BigUint::from_u64(q.root)))
            .rem_euclid(&modulus);
        assert!(value.is_zero(), "f({}) ≢ 0 mod {}", q.root, q.prime);
        seen.push((q.prime, q.root));
    }
    let before = seen.len();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(before, seen.len(), "duplicate special q");
}

#[test]
fn workers_do_not_choose_the_retained_relation_prefix() {
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 4_000, 8_000, 32, fixed(1));
    let plan = LatticeSievePlan {
        region: Region::of(256, 256),
        skew: exact_skew(&setup).expect("a representable skew"),
        leftovers: strict(),
    };
    let run = |workers| {
        collect(
            &setup,
            &bases,
            &plan,
            8_000,
            200_000,
            Vec::new(),
            64,
            workers,
            |lower, wanted| special_qs(setup.algebraic(), &bases, lower, wanted),
            &crate::progress::Silent,
            &mut Vec::new(),
        )
    };
    let sequential = run(fixed(1));
    let parallel = run(fixed(8));
    assert!(sequential.refusals.is_empty());
    assert!(parallel.refusals.is_empty());
    assert_eq!(sequential.relations, parallel.relations);
}

#[test]
fn a_region_that_finds_nothing_at_all_gives_up_too() {
    // With no relations there is no yield to project from, so this needs
    // its own exit rather than walking the whole budget. Two points a
    // lattice at 44 digits finds next to nothing; how much depends on the
    // worker count.
    let setup = setup("16460086406462558636263720979084051803025449");
    let bases = factor_bases::build(&setup, 8_000, 16_000, 32, crate::Parallelism::Available);
    let plan = LatticeSievePlan {
        // i ∈ {−1, 0}, j ∈ {1}: two points per lattice.
        region: Region::of(1, 1),
        skew: exact_skew(&setup).expect("a representable skew"),
        leftovers: strict(),
    };

    let mut first_batch = None;
    let run = collect(
        &setup,
        &bases,
        &plan,
        16_000,
        200_000,
        Vec::new(),
        32,
        Parallelism::Available,
        |lower, wanted| {
            let batch = special_qs(setup.algebraic(), &bases, lower, wanted);
            first_batch.get_or_insert(batch.len());
            batch
        },
        &crate::progress::Silent,
        &mut Vec::new(),
    );

    assert!(
        run.relations.len() < 8,
        "two points a lattice should find next to nothing at 44 digits, \
         but found {}",
        run.relations.len()
    );
    // An empty harvest, not refusals.
    assert!(
        run.refusals.is_empty(),
        "44 digits refused {} lattices: {:?}",
        run.refusals.len(),
        run.refusals
    );
    assert_eq!(run.attempted, run.built, "an attempted q was not accounted");
    assert_eq!(
        Some(run.attempted),
        first_batch,
        "the empty harvest should stop after its first merged batch"
    );
}

#[test]
fn a_hopeless_region_gives_up_instead_of_spending_the_budget() {
    // A yield at or below one relation per column-costing q never closes
    // the gap; `collect` must see that from the first batch rather than
    // walk the whole budget.
    let setup = setup("2653376516633118474876000170573281");
    let bases = factor_bases::build(&setup, 8_000, 16_000, 32, crate::Parallelism::Available);
    let plan = LatticeSievePlan {
        // Two points per lattice, `i` in `[−1, 1)` on the one row:
        // nothing can come of it.
        region: Region::of(1, 1),
        skew: exact_skew(&setup).expect("a representable skew"),
        leftovers: strict(),
    };

    let mut first_batch = None;
    let run = collect(
        &setup,
        &bases,
        &plan,
        16_000,
        200_000,
        Vec::new(),
        32,
        Parallelism::Available,
        |lower, wanted| {
            let batch = special_qs(setup.algebraic(), &bases, lower, wanted);
            first_batch.get_or_insert(batch.len());
            batch
        },
        &crate::progress::Silent,
        &mut Vec::new(),
    );

    assert!(
        run.relations.len() <= bases.columns(),
        "the region was too small to fill the matrix, so collect should \
         have come back short"
    );
    assert_eq!(
        Some(run.attempted),
        first_batch,
        "the hopeless harvest should stop after its first merged batch"
    );
}

/// A top-up continues the prior harvest: no pair is kept twice and the
/// prior relations stay a prefix.
#[test]
fn a_resumed_harvest_keeps_its_pairs_and_adds_none_twice() {
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let plan = LatticeSievePlan {
        region: Region::of(32, 32),
        skew: exact_skew(&setup).expect("a representable skew"),
        leftovers: strict(),
    };
    let draw = |lower, wanted| special_qs(setup.algebraic(), &bases, lower, wanted);
    let first = collect(
        &setup,
        &bases,
        &plan,
        4_000,
        64,
        Vec::new(),
        usize::MAX / 2,
        Parallelism::Available,
        draw,
        &crate::progress::Silent,
        &mut Vec::new(),
    );
    assert!(
        !first.relations.is_empty(),
        "the first harvest found nothing"
    );

    // The same special q again, on top of the first harvest: every pair
    // it finds is already held.
    let again = collect(
        &setup,
        &bases,
        &plan,
        4_000,
        64,
        first.relations.clone(),
        usize::MAX / 2,
        Parallelism::Available,
        draw,
        &crate::progress::Silent,
        &mut Vec::new(),
    );
    assert_eq!(
        again.relations, first.relations,
        "re-sieving the same q added pairs the harvest already held"
    );

    // Further on, the combined harvest grows, keeps the first as its
    // prefix, and holds each pair once.
    let more = collect(
        &setup,
        &bases,
        &plan,
        first.highest_q + 1,
        64,
        first.relations.clone(),
        usize::MAX / 2,
        Parallelism::Available,
        draw,
        &crate::progress::Silent,
        &mut Vec::new(),
    );
    assert!(more.relations.len() > first.relations.len());
    assert_eq!(
        &more.relations[..first.relations.len()],
        &first.relations[..]
    );
    let pairs: HashSet<(i128, i128)> = more
        .relations
        .iter()
        .map(|relation| (relation.a, relation.b))
        .collect();
    assert_eq!(pairs.len(), more.relations.len(), "a pair is held twice");
}

/// A harvest continued is asked for a surplus past the excess it came
/// with, and is not done at the surplus alone.
#[test]
fn a_continued_harvest_gains_its_surplus_past_what_it_had() {
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let plan = LatticeSievePlan {
        region: Region::of(64, 64),
        skew: exact_skew(&setup).expect("a representable skew"),
        leftovers: strict(),
    };
    let draw = |lower, wanted| special_qs(setup.algebraic(), &bases, lower, wanted);
    let excess = |relations: &[Relation]| {
        let mut singletons = SingletonCount::matrix();
        singletons.extend(relations);
        let (survivors, live) = singletons.count();
        survivors.saturating_sub(bases.columns() + live)
    };
    const SURPLUS: usize = 400;
    let first = collect(
        &setup,
        &bases,
        &plan,
        4_000,
        1 << 16,
        Vec::new(),
        SURPLUS,
        Parallelism::Available,
        draw,
        &crate::progress::Silent,
        &mut Vec::new(),
    );
    let had = excess(&first.relations);
    assert!(had >= SURPLUS, "the first harvest fell short: {had}");
    let more = collect(
        &setup,
        &bases,
        &plan,
        first.highest_q + 1,
        1 << 16,
        first.relations,
        SURPLUS,
        Parallelism::Available,
        draw,
        &crate::progress::Silent,
        &mut Vec::new(),
    );
    let has = excess(&more.relations);
    assert!(
        has >= had + SURPLUS,
        "an excess of {had} was continued for {SURPLUS} more and ended at {has}"
    );
}

#[test]
fn every_attempted_special_q_is_built_or_named() {
    // At a small region many lattices build and find nothing; the
    // identity must still hold, with no refusals.
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let plan = LatticeSievePlan {
        region: Region::of(32, 32),
        skew: exact_skew(&setup).expect("a representable skew"),
        leftovers: strict(),
    };
    let run = collect(
        &setup,
        &bases,
        &plan,
        4_000,
        256,
        Vec::new(),
        32,
        Parallelism::Available,
        |lower, wanted| special_qs(setup.algebraic(), &bases, lower, wanted),
        &crate::progress::Silent,
        &mut Vec::new(),
    );
    assert_eq!(
        run.attempted,
        run.built + run.refusals.len(),
        "a special q was neither built nor named"
    );
    assert!(
        run.refusals.is_empty(),
        "nothing here is out of range, so nothing should be refused: {:?}",
        run.refusals
    );
    assert!(run.attempted > 0, "the run took no work at all");
    // Lattices were built, so the identity is not vacuous.
    assert!(
        run.built > 0,
        "no lattice was built, so the empty-versus-refused case was not exercised"
    );
}

#[test]
fn a_refused_lattice_is_named_rather_than_skipped() {
    // The supply is handed in: q below two is refused, and `special_qs`
    // would never draw one. The supply keeps the draw's contract, its
    // one q above the lower of zero it is asked past.
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let plan = LatticeSievePlan {
        region: Region::of(8, 8),
        skew: skew_probe(),
        leftovers: strict(),
    };
    let run = collect(
        &setup,
        &bases,
        &plan,
        0,
        2,
        Vec::new(),
        32,
        Parallelism::Available,
        |lower, _| {
            if lower == 0 {
                vec![AlgebraicPrime { prime: 1, root: 0 }]
            } else {
                Vec::new()
            }
        },
        &crate::progress::Silent,
        &mut Vec::new(),
    );
    assert!(
        run.relations.is_empty(),
        "nothing can be sieved when every lattice is refused"
    );
    assert!(
        !run.refusals.is_empty(),
        "every special q here is past the range rail, so the run must \
         report refusals rather than an empty harvest"
    );
    assert_eq!(run.built, 0, "no lattice should have been built");
    assert_eq!(
        run.attempted,
        run.refusals.len(),
        "every attempted q must be accounted for as a refusal"
    );
    for &(q, _, error) in &run.refusals {
        assert!(
            matches!(error, QLatticeError::InvalidSpecialQ { .. }),
            "q = {q} refused for the wrong reason: {error:?}"
        );
    }
}

#[test]
#[should_panic(expected = "neither built nor named")]
fn the_accounting_refuses_to_lose_a_lattice() {
    // The guard must fire in release builds too.
    LatticeSieveRun {
        relations: Vec::new(),
        attempted: 3,
        built: 2,
        refusals: Vec::new(),
        highest_q: 0,
    }
    .accounted();
}

#[test]
fn a_full_character_set_does_not_extinguish_the_yield() {
    // A character on (q, r) would reject every pair on that lattice,
    // since a − b·r ≡ 0 (mod q) there; more characters must not reach
    // the special q.
    let setup = setup("7737210821380255499");
    let region = Region::of(256, 256);
    let mut counts = Vec::new();
    for characters in [8usize, 32] {
        let bases = factor_bases::build(
            &setup,
            2_000,
            4_000,
            characters,
            crate::Parallelism::Available,
        );
        assert_eq!(
            bases.characters.len(),
            characters,
            "characters not supplied"
        );
        let skew = exact_skew(&setup).expect("a representable skew");
        let mut found = 0usize;
        for q in special_qs(setup.algebraic(), &bases, 4_000, 4) {
            let lattice = build(q.prime, q.root, &skew).expect("valid q");
            let mut out = Vec::new();
            sieve_lattice(
                &setup,
                &bases,
                &lattice,
                region,
                strict(),
                &mut out,
                &mut Scratch::default(),
            );
            found += out.len();
        }
        assert!(
            found > 50,
            "{characters} characters yielded only {found} relations over four lattices"
        );
        counts.push(found);
    }
    // More characters cost a few pairs to undefined symbols, not the lot.
    assert!(
        counts[1] * 2 > counts[0],
        "thirty-two characters lost more than half the yield of eight: \
         {} against {}",
        counts[1],
        counts[0]
    );
}
