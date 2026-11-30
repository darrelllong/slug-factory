//! Tests of the sweep whole: what it finds against exhaustive scans, and its parts
//! against one another.

use super::super::polynomial_pair;
use super::buckets::{BlockBuckets, HitShape};
use super::patterns::{lay_patterns, lead_with_patterned};
use super::stride::{divides, prepare_side, RowStarts, Stride, WordBasis, UNPREPARED};
use super::threshold::{RationalForm, Unit};
use super::walk::StripWalk;
use super::*;
use crate::gnfs::confirmation;
use crate::gnfs::factor_bases;
use crate::gnfs::lattice_geometry::{build, exact_skew};
use crate::gnfs::polynomial_selection::selected_pair as setup;
use crate::gnfs::relation;
use crate::gnfs::skew::Skew;
use crate::gnfs::special_q::special_qs;
use rump::BigUint;

/// The scratch's statement bounds what a worker's scratch holds after
/// sweeping, within a factor of two of it.
#[test]
fn the_scratch_statement_bounds_what_a_worker_holds() {
    let pair = setup("7737210821380255499");
    let bases = factor_bases::build(&pair, 1_000, 1_000, 10, crate::Parallelism::Available);
    let region = Region::of(256, 256);
    let skew = exact_skew(&pair).expect("a selected pair has a skew");
    let lower = bases.algebraic[bases.algebraic.len() / 2].prime;
    let mut scratch = Scratch::default();
    for q in special_qs(pair.algebraic(), &bases, lower, 4) {
        let lattice = build(q.prime, q.root, &skew).expect("a base prime is a valid q");
        let mut candidates = Vec::new();
        sieve_lattice(
            &pair,
            &bases,
            &lattice,
            region,
            Leftovers::default(),
            &mut candidates,
            &mut scratch,
        );
    }
    let held = scratch.bytes_held();
    let stated = scratch_bytes(&bases, region);
    assert!(
        held > 0 && held <= stated && stated <= 2 * held,
        "held {held}, stated {stated}"
    );
}

/// A representative skew for the tests.
fn skew_probe() -> Skew {
    Skew::approximating(2000.0).expect("2000 is a representable skew")
}

/// A position the scan visited: lattice `(i, j)` and the pair `(a, b)`.
type Place = (i64, i64, i128, i128);

/// No leftovers on either side: every relation must be smooth outright.
/// A cap of zero, not a cap at the base bound, which would still admit
/// primes between the largest base prime and the bound.
fn strict() -> Leftovers {
    Leftovers::default()
}

/// The buckets hand back, strip by strip and slice by slice, the offset,
/// weight and base entry every walk put in: over every block of a
/// lattice, with weights in runs and entries spread past a slice's reach,
/// and a tail of walks that add to no entry.
#[test]
fn bucket_slices_return_what_the_walks_put_in() {
    buckets_return_what_the_walks_put_in(false);
}

/// The same with the buckets' room for one hit a strip, so that every
/// block overflows and is filled again, doubling, until it fits.
#[test]
fn a_bucket_that_overflows_is_filled_again_with_twice_the_room() {
    buckets_return_what_the_walks_put_in(true);
}

fn buckets_return_what_the_walks_put_in(cramped: bool) {
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let q = special_qs(setup.algebraic(), &bases, 4_000, 1)[0];
    let lattice = build(q.prime, q.root, &skew_probe()).expect("valid q");
    let region = Region::of(64, 700);
    let width = 2 * region.i_bound;
    let strip_rows = STRIP_ROWS;
    let walked_stride =
        |stride: &Stride| stride.modulus > width && !stride.degenerate && stride.step != 0;
    let mut walked: Vec<Stride> = bases
        .algebraic
        .iter()
        .enumerate()
        .map(|(k, entry)| {
            let weight = 1 + (k / 8 % 5) as u8;
            // Entries in threes, each three a reach and a half past the
            // last at this strip's shape, so slices break on the reach
            // between threes and the places within a three are not zero.
            let reach = HitShape::new((strip_rows * width) as u64).reach() as usize;
            let index = (k % 3) * 97 + (k / 3) * (reach / 2 * 3);
            Stride::with_weight(&lattice, entry.prime, entry.root, weight, index as u32)
        })
        .filter(walked_stride)
        .collect();
    let tail: Vec<Stride> = bases
        .algebraic
        .iter()
        .rev()
        .take(12)
        .map(|entry| Stride::with_weight(&lattice, entry.prime, entry.root, 9, NO_HINT))
        .filter(walked_stride)
        .collect();
    walked.extend(tail);
    // The wide word: the narrow is the region's own, and the lattice
    // tests sweep it.
    let mut buckets = BlockBuckets::<u64>::new(
        &walked,
        width,
        region,
        strip_rows,
        256,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    assert!(
        buckets.slices.len() > 10,
        "slices broken on weight and reach: {}",
        buckets.slices.len()
    );
    let reach = buckets.shape.reach();
    assert!(
        buckets.slices.windows(2).any(|pair| {
            pair[0].base != NO_HINT
                && pair[1].base != NO_HINT
                && pair[0].weight == pair[1].weight
                && pair[1].base - pair[0].base > reach
        }),
        "no slice broke on the reach alone"
    );
    assert!(
        buckets
            .places
            .iter()
            .any(|&place| place > 0 && place <= reach),
        "no place within a slice"
    );
    if cramped {
        buckets.capacity = 1;
        buckets.make_room();
    }
    let room = buckets.capacity;
    let mut expected: std::collections::BTreeMap<i64, Vec<(usize, u8, u32)>> =
        std::collections::BTreeMap::new();
    for stride in &walked {
        let Some(mut walk) = StripWalk::<u32>::new(
            stride.modulus,
            stride.step,
            region.i_bound,
            width,
            region.j_bound,
        ) else {
            continue;
        };
        while let Some((row, offset)) = walk.next_hit(width as u32, region.j_bound as u32) {
            // Off the even sublattice, as the fill keeps them.
            if row & 1 == 0 && (offset + region.i_bound) & 1 == 0 {
                continue;
            }
            let strip_start = 1 + (row - 1) / strip_rows * strip_rows;
            let within = ((row - strip_start) * width + offset) as usize;
            expected
                .entry(strip_start)
                .or_default()
                .push((within, stride.weight, stride.index));
        }
    }
    let mut compared = 0;
    let mut strip_start = 1;
    while strip_start <= region.j_bound {
        let hits = buckets.strip(strip_start);
        let shape = hits.shape;
        let mut got: Vec<(usize, u8, u32)> = hits
            .by_slice()
            .flat_map(|(slice, run)| {
                run.iter().map(move |&hit| {
                    let entry = if slice.base == NO_HINT {
                        NO_HINT
                    } else {
                        slice.base + shape.place(hit)
                    };
                    (shape.offset(hit), slice.weight, entry)
                })
            })
            .collect();
        let mut want = expected.remove(&strip_start).unwrap_or_default();
        got.sort_unstable();
        want.sort_unstable();
        compared += want.len();
        assert_eq!(got, want, "strip from row {strip_start}");
        strip_start += strip_rows;
    }
    assert!(expected.is_empty(), "hits past the last strip");
    assert!(compared > 1_000, "only {compared} hits compared");
    if cramped {
        assert!(buckets.capacity > room, "no block was filled again");
    } else {
        assert_eq!(
            buckets.capacity, room,
            "a block overflowed its expected room"
        );
    }
}

/// The shape admission holds every width the sweep's words need: a row
/// count past `u32` less one, a floor past `i64` and a base prime past
/// `i64` are refused before anything is prepared, and the shapes the
/// runs use are admitted.
#[test]
fn the_shape_admission_covers_rows_floor_and_primes() {
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    assert!(sweep_in_range(&bases, Region::of(1 << 12, 4_096)));
    assert!(sweep_in_range(
        &bases,
        Region::of(1 << 12, i64::from(u32::MAX) - 1)
    ));
    assert!(
        !sweep_in_range(&bases, Region::of(1 << 12, i64::from(u32::MAX))),
        "the walks need one row to spare"
    );
    assert!(!sweep_in_range(&bases, Region::of(1 << 12, i64::MAX)));
    assert!(!sweep_in_range(
        &bases,
        Region {
            floor: u64::MAX,
            ..Region::of(1 << 12, 64)
        }
    ));
    assert!(
        !sweep_in_range(&bases, Region::of(3 << 10, 64)),
        "not a power of two"
    );
    assert!(!sweep_in_range(&bases, Region::of(WIDEST_ROW / 2, 64)));
}

/// Two sweeps of one lattice hand over the same candidates, the second
/// on the scratch the first left.
#[test]
fn a_sweep_is_repeatable_on_a_used_scratch() {
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let region = Region::of(256, 1_024);
    let leftovers = Leftovers::default();
    let qs = special_qs(setup.algebraic(), &bases, 4_000, 4);
    assert!(!qs.is_empty(), "no special q found");
    let mut scratch = Scratch::default();
    for q in qs {
        let lattice = build(q.prime, q.root, &skew_probe()).expect("valid q");
        let sweep = |scratch: &mut Scratch| {
            let mut candidates = Vec::new();
            sieve_lattice(
                &setup,
                &bases,
                &lattice,
                region,
                leftovers,
                &mut candidates,
                scratch,
            );
            candidates
                .iter()
                .map(|candidate| (candidate.a, candidate.b))
                .collect::<Vec<_>>()
        };
        assert_eq!(sweep(&mut scratch), sweep(&mut scratch), "q = {}", q.prime);
    }
}

#[test]
fn steps_prepared_together_are_the_steps_found_alone() {
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    // Special q inside the base, so that each lattice has an entry, its
    // own, whose α vanishes; and one more than fills the groups, so the
    // last group is short.
    let lattices: Vec<QLattice> = special_qs(setup.algebraic(), &bases, 1_000, 2 * STEP_BATCH + 1)
        .iter()
        .take(2 * STEP_BATCH + 1)
        .map(|q| build(q.prime, q.root, &skew_probe()).expect("valid q"))
        .collect();
    assert_eq!(lattices.len(), 2 * STEP_BATCH + 1, "too few special q");
    let (mut prepared, mut left) = (0usize, 0usize);
    for group in lattices.chunks(STEP_BATCH) {
        let word_bases: Vec<_> = group.iter().map(WordBasis::of).collect();
        assert!(
            word_bases.iter().all(Option::is_some),
            "a basis left the word"
        );
        let rational: Vec<(u64, u64)> = bases.rational.iter().map(|e| (e.prime, e.root)).collect();
        let algebraic: Vec<(u64, u64)> =
            bases.algebraic.iter().map(|e| (e.prime, e.root)).collect();
        for entries in [rational, algebraic] {
            let mut steps = vec![Vec::new(); group.len()];
            prepare_side(&word_bases, entries.iter().copied(), &mut steps);
            for (lattice, steps) in group.iter().zip(&steps) {
                assert_eq!(steps.len(), entries.len());
                for (&(prime, root), &step) in entries.iter().zip(steps) {
                    let alone = Stride::with_weight(lattice, prime, root, 1, 0);
                    if step == UNPREPARED {
                        assert!(alone.degenerate, "({prime}, {root}) was left unprepared");
                        left += 1;
                    } else {
                        assert!(!alone.degenerate, "({prime}, {root}) is degenerate");
                        assert_eq!(i64::from(step), alone.step, "({prime}, {root})");
                        prepared += 1;
                    }
                }
            }
        }
    }
    assert!(left >= lattices.len(), "no special q met its own entry");
    assert!(prepared > 100 * left, "the preparation prepared little");
}

/// Affine, projective and reversed strides agree with the integer forms
/// on both sides of the word boundaries, including product and difference
/// overflow. These synthetic bases exercise arithmetic, not q reduction.
#[test]
fn stride_forms_agree_at_word_boundaries() {
    use rump::BigInt;
    let edge = i128::from(i64::MAX);
    let vectors = [
        (0, 0),
        (1 << 45, 1),
        (1, 1 << 45),
        (-edge, 1),
        (edge, -1),
        (0, edge),
        (0, i128::from(i64::MIN)),
        (edge + 1, 1),
        (1, -edge - 2),
        ((1 << 70) + 1, -(1 << 70)),
        (i128::MIN, 1),
        (i128::MAX, i128::MIN),
    ];
    for u in vectors {
        let lattice = QLattice {
            u,
            v: (u.1, u.0),
            q: 3,
            root: 0,
        };
        for (modulus, root) in [
            (97, 3),
            (97, 97),
            (1 << 24, (1 << 22) + 1),
            (1 << 62, (1 << 61) + 1),
        ] {
            for reversed in [false, true] {
                let stride = if reversed {
                    Stride::reversed(&lattice, modulus, root, 1)
                } else {
                    Stride::with_weight(&lattice, modulus, root, 1, NO_HINT)
                };
                for j in -5..=5 {
                    for i in -8..=8 {
                        let coordinate = |u, v| {
                            BigInt::from_i128(u)
                                .mul(&BigInt::from_i64(i))
                                .add(&BigInt::from_i128(v).mul(&BigInt::from_i64(j)))
                        };
                        let a = coordinate(lattice.u.0, lattice.v.0);
                        let b = coordinate(lattice.u.1, lattice.v.1);
                        let root_word = BigInt::from_i128(i128::from(root));
                        let form = if reversed {
                            b.sub(&root_word.mul(&a))
                        } else if polynomial_pair::is_projective(modulus, root) {
                            b
                        } else {
                            a.sub(&root_word.mul(&b))
                        };
                        assert_eq!(
                            stride.hits((i + 8) as usize, 8, j),
                            form.rem_euclid(&BigUint::from_u64(modulus)).is_zero(),
                            "{lattice:?}, modulus {modulus}, root {root}, reversed {reversed}, ({i}, {j})"
                        );
                    }
                }
            }
        }
    }
}

/// A region is shaped by the ratio `ρ = J|v|/(I|u|)`: its row doubled and
/// its rows halved `k` times for the greatest `k` with `16ᵏ ≤ 4ρ²`, at the
/// powers of four of `ρ` and at the ties between them, the area and the
/// rest of the region kept; and no further than leaves a strip a row, the
/// region a row and the row within the widest.
#[test]
fn a_region_is_shaped_to_its_lattice() {
    let unit = Skew::approximating(1.0).expect("one is a representable skew");
    // `u = (2, 0)` and `v = (0, v)` under the unit skew: `ρ = v/2` where
    // the region is as tall as half its row.
    let lattice = |v: i128| QLattice {
        u: (2, 0),
        v: (0, v),
        q: (2 * v) as u64,
        root: 0,
    };
    let region = Region::of(64, 64);
    for (v, doublings) in [
        (2, 0),
        (3, 0),
        (4, 1),
        (15, 1),
        (16, 2),
        (63, 2),
        (64, 3),
        (1 << 20, 3),
    ] {
        let shaped = region.shaped(&lattice(v), &unit);
        assert_eq!(shaped.doublings, doublings, "v = {v}");
        assert_eq!(
            shaped.region(),
            Region {
                i_bound: 64 << doublings,
                j_bound: 64 >> doublings,
                ..region
            },
            "v = {v}"
        );
    }
    assert_eq!(STRIP_ROWS.trailing_zeros(), 3, "the most doublings above");
    // A region of two rows is left one, and a row already half the widest
    // is not doubled.
    let far = lattice(1 << 20);
    assert_eq!(
        Region::of(64, 2).shaped(&far, &unit).region(),
        Region::of(128, 1)
    );
    let widest = Region::of(WIDEST_ROW / 4, 64);
    assert_eq!(widest.shaped(&far, &unit).region(), widest);
}

#[test]
fn lattices_sieved_together_yield_what_each_yields_alone() {
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let lattices: Vec<QLattice> = special_qs(setup.algebraic(), &bases, 4_000, STEP_BATCH + 2)
        .iter()
        .take(STEP_BATCH + 2)
        .map(|q| build(q.prime, q.root, &skew_probe()).expect("valid q"))
        .collect();
    let region = Region::of(128, 64);
    let mut scratch = Scratch::default();
    let skew = skew_probe();
    let together = sieve_lattices(
        &setup,
        &bases,
        &lattices,
        region,
        &skew,
        strict(),
        &mut scratch,
    );
    assert_eq!(together.len(), lattices.len());
    let pairs = |found: &[Candidate]| found.iter().map(|c| (c.a, c.b)).collect::<Vec<_>>();
    let mut total = 0;
    for (lattice, found) in lattices.iter().zip(&together) {
        // Alone over the lattice's own region, in the run's strips: the
        // shaped sweep's fewer rows a strip find the same.
        let mut alone = Vec::new();
        sieve_lattice(
            &setup,
            &bases,
            lattice,
            region.shaped(lattice, &skew).region(),
            strict(),
            &mut alone,
            &mut Scratch::default(),
        );
        assert_eq!(pairs(found), pairs(&alone), "q = {}", lattice.q);
        total += alone.len();
    }
    assert!(total > 0, "nothing was found, so nothing was compared");
}

#[test]
fn patterns_leave_the_logs_the_strides_leave_one_by_one() {
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let rows = STRIP_ROWS as usize;
    let q = special_qs(setup.algebraic(), &bases, 4_000, 1)[0];
    let lattice = build(q.prime, q.root, &skew_probe()).expect("valid q");
    // A row narrower than a pattern, one a few patterns long, and one
    // that ends inside a pattern, including an odd half-width for parity.
    for i_bound in [4i64, 5, 64, 1_024] {
        let width = (2 * i_bound) as usize;
        let entries = bases.algebraic.iter().map(|e| (e.prime, e.root));
        let powers = bases.algebraic_powers.iter().map(|e| (e.modulus, e.root));
        let mut strides: Vec<Stride> = entries
            .chain(powers)
            .enumerate()
            .map(|(k, (modulus, root))| {
                Stride::with_weight(&lattice, modulus, root, 1 + (k % 90) as u8, NO_HINT)
            })
            .filter(|stride| stride.modulus <= width as i64)
            .collect();
        let patterned = lead_with_patterned(&mut strides);
        let primes: Vec<i64> = strides[..patterned]
            .iter()
            .filter_map(super::patterns::patterned)
            .collect();
        assert!(
            primes.contains(&2) && primes.contains(&3) && patterned > primes.len() / 2,
            "too few patterned strides to compare: {primes:?}"
        );
        assert!(strides[patterned..]
            .iter()
            .all(|s| super::patterns::patterned(s).is_none()));
        for first in [1i64, 9, 1_000] {
            let standing_at: Vec<u32> = strides[..patterned]
                .iter()
                .map(|s| s.standing_at(i_bound, first))
                .collect();
            // Logs already near the top, so that the adds saturate.
            let mut singly = vec![200u8; width * rows];
            let mut singly_starts = vec![0u32; patterned * rows];
            let mut singly_standing = standing_at.clone();
            for ((stride, starts), standing) in strides[..patterned]
                .iter()
                .zip(singly_starts.chunks_exact_mut(rows))
                .zip(singly_standing.iter_mut())
            {
                stride.apply_strip(&mut singly, i_bound, first, rows as i64, starts, standing);
            }
            let mut laid = vec![200u8; width * rows];
            let mut laid_starts = vec![0u32; patterned * rows];
            let mut laid_standing = standing_at;
            lay_patterns(
                &strides[..patterned],
                &mut laid,
                width,
                first..first + rows as i64,
                &mut laid_starts,
                rows,
                &mut laid_standing,
            );
            assert!(
                laid == singly,
                "the logs differ at width {width}, row {first}"
            );
            assert_eq!(laid_starts, singly_starts, "width {width}, row {first}");
            assert_eq!(laid_standing, singly_standing, "width {width}, row {first}");
        }
    }
}

/// The divisibility multiplier agrees with the remainder, and recorded
/// starts with the stride's congruence at every position of every row.
#[test]
fn recorded_starts_find_the_hits_the_congruence_finds() {
    for n in 0..10_000u32 {
        for d in [2u32, 3, 4, 7, 8, 1_021, 8_191, 999_983] {
            assert_eq!(
                divides(n, u64::MAX / u64::from(d) + 1),
                n % d == 0,
                "{n} by {d}"
            );
        }
        assert!(
            divides(n, 0),
            "a degenerate stride's multiplier passes everything"
        );
    }
    for (n, d) in [
        (u32::MAX, 3u32),
        (u32::MAX - 2, 5),
        (u32::MAX, u32::MAX),
        (u32::MAX - 1, u32::MAX),
    ] {
        assert_eq!(
            divides(n, u64::MAX / u64::from(d) + 1),
            n % d == 0,
            "{n} by {d}"
        );
    }

    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let i_bound = 64i64;
    let width = (2 * i_bound) as usize;
    let rows = STRIP_ROWS;
    let mut logs = vec![0u8; width * rows as usize];
    let mut starts = vec![0u32; rows as usize];
    let qs = special_qs(setup.algebraic(), &bases, 4_000, 3);
    assert!(!qs.is_empty(), "no special q found");
    for q in qs {
        let lattice = build(q.prime, q.root, &skew_probe()).expect("valid q");
        let strides: Vec<Stride> = bases
            .algebraic
            .iter()
            .enumerate()
            .map(|(k, entry)| Stride::with_weight(&lattice, entry.prime, entry.root, 1, k as u32))
            .collect();
        assert!(!strides.is_empty(), "no strides built");
        for first in [1i64, 9, 1_000] {
            for stride in &strides {
                let mut standing = stride.standing_at(i_bound, first);
                stride.apply_strip(&mut logs, i_bound, first, rows, &mut starts, &mut standing);
                let reciprocal = stride.divisibility_reciprocal();
                for row in 0..rows {
                    let start = starts[row as usize];
                    for offset in 0..width {
                        let fast =
                            offset as u32 >= start && divides(offset as u32 - start, reciprocal);
                        assert_eq!(
                            fast,
                            stride.hits(offset, i_bound, first + row),
                            "p = {}, row {}, offset {offset}",
                            stride.modulus,
                            first + row
                        );
                    }
                }
            }
        }
    }
}

/// Every prime power has a stride, and it hits exactly where the power
/// divides its form, in the lattices where the row coefficient is a unit
/// modulo the power and in those where it is not.
#[test]
fn a_power_is_sieved_where_its_coefficient_shares_a_factor_with_it() {
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let i_bound = 32i64;
    let width = (2 * i_bound) as usize;
    let rows = 3 * STRIP_ROWS;
    let first = 7i64;
    let mut logs = vec![0u8; width * rows as usize];
    let mut starts = vec![0u32; rows as usize];
    let mut restricted = 0usize;
    let qs = special_qs(setup.algebraic(), &bases, 4_000, 6);
    assert!(!qs.is_empty(), "no special q found");
    for q in qs {
        let lattice = build(q.prime, q.root, &skew_probe()).expect("valid q");
        for entry in &bases.algebraic_powers {
            let stride = if entry.reversed {
                Stride::reversed(&lattice, entry.modulus, entry.root, 1)
            } else {
                Stride::with_weight(&lattice, entry.modulus, entry.root, 1, NO_HINT)
            };
            restricted += usize::from(stride.row_period > 1);
            let modulus = i128::from(entry.modulus);
            let root = i128::from(entry.root);
            let projective = polynomial_pair::is_projective(entry.modulus, entry.root);
            logs.fill(0);
            let mut standing = stride.standing_at(i_bound, first);
            stride.apply_strip(&mut logs, i_bound, first, rows, &mut starts, &mut standing);
            for row in 0..rows {
                let j = first + row;
                for i in -i_bound..i_bound {
                    let a = i128::from(i) * lattice.u.0 + i128::from(j) * lattice.v.0;
                    let b = i128::from(i) * lattice.u.1 + i128::from(j) * lattice.v.1;
                    let form = if entry.reversed {
                        b - root * a
                    } else if projective {
                        b
                    } else {
                        a - root * b
                    };
                    let divides = form.rem_euclid(modulus) == 0;
                    let offset = (i + i_bound) as usize;
                    assert_eq!(
                        stride.hits(offset, i_bound, j),
                        divides,
                        "q {} power {} root {} at ({i}, {j})",
                        q.prime,
                        entry.modulus,
                        entry.root
                    );
                    // The even sublattice, `i` and `j` both even, is
                    // left unsieved: no relation lies on it.
                    let sieved = divides && !(i & 1 == 0 && j & 1 == 0);
                    assert_eq!(
                        logs[row as usize * width + offset] == 1,
                        sieved,
                        "q {} power {} root {} added at ({i}, {j})",
                        q.prime,
                        entry.modulus,
                        entry.root
                    );
                }
            }
        }
    }
    assert!(restricted > 0, "no restricted power stride met");
}

/// A power whose step shares a factor at least as wide as the strip has
/// no walk. Its scores must still reach the sieve through the row strides.
#[test]
fn a_power_without_a_walk_still_scores_its_hits() {
    for (modulus, step, width) in [
        (81, 27, 16),
        (729, 27, 16),
        (256, 16, 16),
        (1 << 20, 1 << 17, 1 << 15),
        // A shared factor below the width still admits a walk.
        (81, 9, 16),
    ] {
        let region = Region::of(width / 2, 75);
        let stride = Stride {
            modulus,
            step,
            weight: 3,
            index: NO_HINT,
            degenerate: false,
            row_period: 1,
        };
        let (mut row, mut walked) = (Vec::new(), Vec::new());
        split_by_reach(std::iter::once(stride), width, &mut row, &mut walked);
        let side = Side {
            row: &row,
            patterned: 0,
            walked: &walked,
        };
        let mut sweep = SideSweep::default();
        let strip_rows = 8;
        sweep.begin(&side, region, width as usize, strip_rows);
        sweep.walk(&side, region, width as usize, strip_rows, 32);
        let mut scored = 0;
        for first in (1..=region.j_bound).step_by(strip_rows as usize) {
            let rows = strip_rows.min(region.j_bound - first + 1);
            sweep.apply(
                &side,
                region,
                width as usize,
                strip_rows as usize,
                first,
                rows,
            );
            sweep.add_walked(first);
            for row in 0..rows {
                let j = first + row;
                for offset in 0..width {
                    let i = offset - region.i_bound;
                    let hits = (i - j * step).rem_euclid(modulus) == 0;
                    let expected = if hits && (i & 1 != 0 || j & 1 != 0) {
                        3
                    } else {
                        0
                    };
                    assert_eq!(
                        sweep.logs[(row * width + offset) as usize],
                        expected,
                        "modulus {modulus}, step {step}, width {width}, at ({i}, {j})"
                    );
                    scored += usize::from(expected != 0);
                }
            }
        }
        if modulus & 1 != 0 {
            assert!(scored > 0, "the odd power must contribute scores");
        }
        let has_walk =
            StripWalk::<u64>::new(modulus, step, region.i_bound, width, region.j_bound).is_some();
        assert_eq!(walked.len(), usize::from(has_walk));
        assert_eq!(row.len(), usize::from(!has_walk));
    }
}

/// Row hints match the congruence whether a stride is walked or tested,
/// from one candidate per strip to a candidate at every position.
#[test]
fn resieved_row_hints_match_the_congruence() {
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let i_bound = 64i64;
    let width = (2 * i_bound) as usize;
    let rows = STRIP_ROWS as usize;
    let mut logs = vec![0u8; width * rows];
    let (mut walked, mut tested) = (0usize, 0usize);
    let qs = special_qs(setup.algebraic(), &bases, 4_000, 3);
    assert!(!qs.is_empty(), "no special q found");
    for q in qs {
        let lattice = build(q.prime, q.root, &skew_probe()).expect("valid q");
        let strides: Vec<Stride> = bases
            .algebraic
            .iter()
            .enumerate()
            .map(|(k, entry)| Stride::with_weight(&lattice, entry.prime, entry.root, 1, k as u32))
            .collect();
        let reciprocals: Vec<u64> = strides
            .iter()
            .map(Stride::divisibility_reciprocal)
            .collect();
        for first in [1i64, 1_000] {
            let mut starts = vec![0u32; strides.len() * rows];
            for (stride, recorded) in strides.iter().zip(starts.chunks_exact_mut(rows)) {
                let mut standing = stride.standing_at(i_bound, first);
                stride.apply_strip(
                    &mut logs,
                    i_bound,
                    first,
                    rows as i64,
                    recorded,
                    &mut standing,
                );
            }
            let row_starts = RowStarts {
                strides: &strides,
                starts: &starts,
                reciprocals: &reciprocals,
                recorded_rows: rows,
            };
            for spacing in [1usize, 5, 97, width * rows] {
                let candidates: Vec<StripCandidate> = (0..width * rows)
                    .step_by(spacing)
                    .map(|offset| StripCandidate {
                        offset,
                        row: first + (offset / width) as i64,
                        a: 0,
                        b: 0,
                    })
                    .collect();
                let mut bits = vec![0u64; (width * rows).div_ceil(64)];
                for candidate in &candidates {
                    bits[candidate.offset >> 6] |= 1 << (candidate.offset & 63);
                }
                let mut hints = vec![Vec::new(); candidates.len()];
                let mut checked = Vec::new();
                row_starts.resieve(rows, width, &candidates, &bits, &mut hints, &mut checked);
                tested += checked.len();
                walked += strides.len() - checked.len();
                for (which, candidate) in candidates.iter().enumerate() {
                    let (offset, j) = (candidate.offset, candidate.row);
                    row_starts.check(
                        &checked,
                        offset / width,
                        (offset % width) as u32,
                        &mut hints[which],
                    );
                    let expected: Vec<u32> = strides
                        .iter()
                        .filter(|stride| stride.hits(offset % width, i_bound, j))
                        .map(|stride| stride.index)
                        .collect();
                    assert_eq!(
                        hints[which],
                        expected,
                        "q = {}, row {j}, offset {}, spacing {spacing}",
                        q.prime,
                        offset % width
                    );
                }
            }
        }
    }
    assert!(
        walked > 0 && tested > 0,
        "both ways ran: {walked} strides walked, {tested} tested"
    );
}

#[test]
fn every_lattice_point_has_q_dividing_the_norm() {
    // The property the method rests on, checked against the exact norm.
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 500, 1_000, 8, crate::Parallelism::Available);
    let qs = special_qs(setup.algebraic(), &bases, 2_000, 6);
    assert!(!qs.is_empty(), "no special q found");

    for q in &qs {
        assert!(q.prime > 2_000, "special q must be above the base");
        let lattice = build(q.prime, q.root, &skew_probe()).expect("valid q");
        for i in -25i64..=25 {
            for j in 1i64..=25 {
                let (a, b) = lattice.point(i, j).expect("no overflow");
                if b == 0 {
                    continue;
                }
                let norm = setup.algebraic_norm(a, b);
                assert_eq!(
                    norm.magnitude().rem_u64(q.prime),
                    0,
                    "q = {} does not divide N({a}, {b})",
                    q.prime
                );
            }
        }
    }
}

#[test]
fn the_transformed_norm_agrees_with_the_real_one() {
    // N(i·u + j·v) must equal G at (i, j); the thresholds are built on it.
    let setup = setup("49650422165633017980590555563");
    let bases = factor_bases::build(&setup, 500, 1_000, 8, crate::Parallelism::Available);
    let qs = special_qs(setup.algebraic(), &bases, 3_000, 3);
    let degree = setup.degree();

    for q in &qs {
        let lattice = build(q.prime, q.root, &skew_probe()).expect("valid q");
        let g = transformed_norm(setup.algebraic(), &lattice);
        assert_eq!(g.degree(), Some(degree), "G lost its degree");

        for i in [-40i64, -7, -1, 0, 1, 7, 40] {
            for j in [1i64, 2, 9, 31] {
                let (a, b) = lattice.point(i, j).expect("no overflow");
                let direct = setup.algebraic_norm(a, b);
                // The homogeneous form of G at (i, j), which is
                // N at the corresponding (a, b) up to the sign flip
                // `point` applies when b < 0.
                let through_g =
                    polynomial_pair::homogeneous_value(&g, i128::from(i), i128::from(j));
                assert_eq!(
                    direct.magnitude(),
                    through_g.magnitude(),
                    "G disagrees at (i, j) = ({i}, {j})"
                );
            }
        }
    }
}

#[test]
fn the_model_finds_the_dips_of_the_transformed_norm() {
    // G's real roots are where the row dips, which the per-position threshold
    // relies on.
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 500, 1_000, 8, crate::Parallelism::Available);
    let qs = special_qs(setup.algebraic(), &bases, 2_000, 3);

    for q in &qs {
        let lattice = build(q.prime, q.root, &skew_probe()).expect("valid q");
        let g = transformed_norm(setup.algebraic(), &lattice);
        let roots = norm_model::real_roots(&g);
        for root in &roots {
            for j in [1i64, 5, 50] {
                let dip = (j as f64 * root).round() as i64;
                if dip.abs() > 100_000 {
                    continue;
                }
                let at_dip = polynomial_pair::homogeneous_value(&g, i128::from(dip), i128::from(j))
                    .magnitude()
                    .bits();
                let away =
                    polynomial_pair::homogeneous_value(&g, i128::from(dip + 5_000), i128::from(j))
                        .magnitude()
                        .bits()
                        .min(
                            polynomial_pair::homogeneous_value(
                                &g,
                                i128::from(dip - 5_000),
                                i128::from(j),
                            )
                            .magnitude()
                            .bits(),
                        );
                assert!(
                    at_dip <= away,
                    "no dip at i = {dip} on row {j}: {at_dip} bits against {away}"
                );
            }
        }
    }
}

#[test]
fn the_transformed_norm_is_modelled_not_declined() {
    // G is not monic, and the model's log2_norm omits the leading
    // coefficient. The model must still accept G, or `AlgebraicThreshold`
    // evaluates an exact norm at every position; a silent slowdown.
    for (text, rb, ab) in [
        ("7737210821380255499", 2_000u64, 4_000u64),
        ("2653376516633118474876000170573281", 8_000, 16_000),
        (
            "16460086406462558636263720979084051803025449",
            8_000,
            16_000,
        ),
    ] {
        let setup = setup(text);
        let bases = factor_bases::build(&setup, rb, ab, 32, crate::Parallelism::Available);
        let skew = exact_skew(&setup).expect("a representable skew");
        let q = special_qs(setup.algebraic(), &bases, ab, 1)[0];
        let lattice = build(q.prime, q.root, &skew).expect("valid q");
        let g = transformed_norm(setup.algebraic(), &lattice);

        let leading = g.leading_coefficient().magnitude().bits();
        assert!(
            leading > 8,
            "{}-digit G has a {leading}-bit leading coefficient, so it is \
             nearly monic and cannot exercise the defect",
            text.len()
        );

        let factored = norm_model::build(&g, 4_096, 4_096);
        assert!(
            !factored.is_empty(),
            "{}-digit G was declined by the model, so every position pays \
             for an exact norm",
            text.len()
        );

        // With the leading coefficient added back, the model tracks the
        // norm.
        let leading_bits = leading as f64;
        for (i, j) in [(1i64, 1i64), (37, 5), (-91, 13), (1_000, 7)] {
            let exact = polynomial_pair::homogeneous_value(&g, i128::from(i), i128::from(j))
                .magnitude()
                .bits() as f64;
            let modelled = factored.log2_norm(i, j) + leading_bits;
            assert!(
                (modelled - exact).abs() < 4.0,
                "{}-digit G at ({i}, {j}): model says {modelled:.1} bits, \
                 truth is {exact} bits",
                text.len()
            );
        }
    }
}

#[test]
fn one_prime_with_two_roots_gets_two_columns() {
    // (q, r₁) and (q, r₂) are distinct prime ideals of the same norm.
    // Merged into one column, a dependency could pair them into a false
    // square and the algebraic square root would fail.
    let setup = setup("49650422165633017980590555563");
    let bases = factor_bases::build(&setup, 3_000, 6_000, 32, crate::Parallelism::Available);
    let skew = exact_skew(&setup).expect("a representable skew");
    let region = Region::of(256, 256);

    // A prime carrying at least two roots, which is what makes the
    // distinction observable at all.
    let candidates = special_qs(setup.algebraic(), &bases, 6_000, 200);
    let shared = candidates
        .iter()
        .find(|first| {
            candidates
                .iter()
                .any(|other| other.prime == first.prime && other.root != first.root)
        })
        .copied()
        .expect("no prime with two roots: the test cannot exercise the defect");
    let roots: Vec<u64> = candidates
        .iter()
        .filter(|q| q.prime == shared.prime)
        .map(|q| q.root)
        .collect();

    let mut relations = Vec::new();
    let mut scratch = Scratch::default();
    for &root in &roots {
        let lattice = build(shared.prime, root, &skew).expect("valid q");
        let mut candidates = Vec::new();
        sieve_lattice(
            &setup,
            &bases,
            &lattice,
            region,
            strict(),
            &mut candidates,
            &mut scratch,
        );
        relations.extend(candidates.into_iter().filter_map(|candidate| {
            confirmation::examine(
                &setup,
                &bases,
                candidate.a,
                candidate.b,
                candidate.special,
                strict(),
                Some(confirmation::Hints {
                    rational: &candidate.rational_hints,
                    algebraic: &candidate.algebraic_hints,
                    floor: region.floor,
                }),
            )
        }));
    }
    assert!(
        roots.iter().all(|&root| relations
            .iter()
            .any(|r| r.special_q.is_some_and(|q| q.root == root))),
        "not every root produced a relation, so the columns cannot be compared"
    );

    let layout = relation::Layout::of(&bases, &relations, crate::Parallelism::Available);
    let columns: std::collections::HashSet<usize> = roots
        .iter()
        .map(|&root| {
            layout
                .ideal_column(shared.prime, root)
                .expect("every q used has a column")
        })
        .collect();
    assert_eq!(
        columns.len(),
        roots.len(),
        "the {} ideals above q = {} share {} column(s): distinct prime \
         ideals must not be merged",
        roots.len(),
        shared.prime,
        columns.len()
    );
}

#[test]
#[should_panic(expected = "lattice region out of range")]
fn a_row_wider_than_the_sweep_addresses_is_refused() {
    // A wider row would silently add to the wrong positions, so
    // `sweep_in_range` must refuse it.
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let q = special_qs(setup.algebraic(), &bases, 4_000, 1)
        .into_iter()
        .next()
        .expect("a special q");
    let lattice = build(q.prime, q.root, &skew_probe()).expect("valid q");
    // A row of `WIDEST_ROW` positions: a strip of one row would not
    // fit a bucket entry.
    let region = Region::of(WIDEST_ROW / 2, 1);
    let mut out = Vec::new();
    sieve_lattice(
        &setup,
        &bases,
        &lattice,
        region,
        Leftovers::default(),
        &mut out,
        &mut Scratch::default(),
    );
}

#[test]
fn the_sieve_finds_everything_an_exhaustive_scan_finds() {
    // With the floor down, the sieve must not miss a relation an
    // exhaustive scan of the same rectangle finds; an under-scored
    // stride or a misplaced threshold loses relations no other test sees.
    // Two sizes, because the rounding shortfall the tolerance absorbs
    // grows with the base; the larger case sieves more, bigger lattices
    // so enough relations are compared.
    check_completeness("7737210821380255499", 2_000, 4_000, 4_100, 3, 256, 100, 0);
    check_completeness(
        "2653376516633118474876000170573281",
        8_000,
        16_000,
        16_100,
        12,
        512,
        25,
        0,
    );
}

#[test]
fn the_sieve_floor_costs_a_bounded_share_of_the_yield() {
    // The test above holds the thresholds exact with the floor down, so what
    // is missed here is the floor's cost. A fiftieth leaves margin over
    // the loss observed on these two fixtures while catching a floor that
    // costs real relations; it is a bound for them, not for every input.
    for (text, rb, ab, qlow, qs, bound, least) in [
        (
            "7737210821380255499",
            2_000u64,
            4_000u64,
            4_100u64,
            3,
            256i64,
            100usize,
        ),
        (
            "2653376516633118474876000170573281",
            8_000,
            16_000,
            16_100,
            12,
            512,
            25,
        ),
    ] {
        let (found, missed) = check_completeness(
            text,
            rb,
            ab,
            qlow,
            qs,
            bound,
            least,
            CONFIG.region.sieve_floor,
        );
        assert!(
            missed * 50 < found,
            "{text}: the floor cost {missed} of {found} relations, over a fiftieth"
        );
    }
}

/// Sieves the region and scans it exhaustively, returning
/// `(relations the scan found, relations the sieve missed)`.
#[allow(clippy::too_many_arguments)]
fn check_completeness(
    text: &str,
    rb: u64,
    ab: u64,
    qlow: u64,
    wanted_qs: usize,
    bound: i64,
    least_relations: usize,
    floor: u64,
) -> (usize, usize) {
    let setup = setup(text);
    let bases = factor_bases::build(&setup, rb, ab, 8, crate::Parallelism::Available);
    let qs = special_qs(setup.algebraic(), &bases, qlow, wanted_qs);
    assert!(!qs.is_empty(), "no special q");

    let region = Region {
        floor,
        ..Region::of(bound, bound)
    };

    let skew = exact_skew(&setup).expect("a representable skew");
    let mut total_found = 0usize;
    let mut total_missed = 0usize;
    let mut total_excused = 0usize;
    let mut scratch = Scratch::default();
    for q in &qs {
        let lattice = build(q.prime, q.root, &skew).expect("valid q");

        let mut sieved = Vec::new();
        sieve_lattice(
            &setup,
            &bases,
            &lattice,
            region,
            strict(),
            &mut sieved,
            &mut scratch,
        );
        let found: std::collections::HashSet<(i128, i128)> =
            sieved.iter().map(|r| (r.a, r.b)).collect();

        let mut missed: Vec<Place> = Vec::new();
        let mut exhaustive = 0usize;
        for j in 1..=region.j_bound {
            for i in -region.i_bound..region.i_bound {
                let Some((a, b)) = lattice.point(i, j) else {
                    continue;
                };
                if b == 0 || !crate::coprime(a, b) {
                    continue;
                }
                if confirmation::examine(&setup, &bases, a, b, Some(*q), strict(), None).is_some() {
                    exhaustive += 1;
                    if !found.contains(&(a, b)) {
                        missed.push((i, j, a, b));
                    }
                }
            }
        }

        // One exception: the threshold drops by one power of `q`, so where `q²`
        // divides the norm the position is barred. Excused by recomputing
        // the valuation; any other miss with the floor down fails.
        let modulus = BigUint::from_u64(q.prime);
        let (excused, genuine): (Vec<Place>, Vec<Place>) =
            missed.iter().copied().partition(|&(_, _, a, b)| {
                let norm = setup.algebraic_norm(a, b);
                !norm.is_zero()
                    && rump::number_theory::remove_factor(norm.magnitude(), &modulus).1 >= 2
            });
        if floor == 0 {
            assert!(
                genuine.is_empty(),
                "q = {}: sieve missed {} of {exhaustive} relations with the \
                 floor down, none of them to the q² exception: {:?}",
                q.prime,
                genuine.len(),
                &genuine[..genuine.len().min(5)]
            );
        }
        total_found += exhaustive;
        total_missed += genuine.len();
        total_excused += excused.len();
    }
    assert!(
        total_found > least_relations,
        "{text}: only {total_found} relations to compare against, wanted \
         more than {least_relations} — too few to distinguish a complete \
         sieve from a lucky one"
    );
    // The `q²` exception costs order `1/q`; a large share means another
    // defect.
    assert!(
        total_excused * 8 <= total_found,
        "{text}: {total_excused} of {total_found} relations excused to the \
         q² exception, which is far more than the 1/q it should cost"
    );
    (total_found, total_missed)
}

#[test]
fn both_sides_are_thresholded_independently() {
    // The rational threshold comes from the rational form alone: the form must
    // reproduce a − bm, and its threshold must track the truth per position.
    let setup = setup("49650422165633017980590555563");
    let bases = factor_bases::build(&setup, 2_000, 4_000, 8, crate::Parallelism::Available);
    let q = special_qs(setup.algebraic(), &bases, 4_000, 1)[0];
    let lattice = build(q.prime, q.root, &skew_probe()).expect("valid q");
    let form = RationalForm::new(&lattice, setup.rational());

    // The rational form must reproduce a − bm exactly.
    for i in [-50i64, -3, 0, 7, 50] {
        for j in [1i64, 4, 19] {
            let (a, b) = lattice.point(i, j).expect("no overflow");
            let direct = setup.rational_norm(a, b).magnitude().bits();
            assert_eq!(
                form.bits(i, j),
                direct,
                "rational form disagrees at ({i}, {j})"
            );
        }
    }

    // The threshold must never exceed the true bit-length, or a relation is
    // skipped, and must not be flat, or the filter stops filtering.
    let i_bound = 300i64;
    for j in [1i64, 5, 23] {
        let mut seen = std::collections::HashSet::new();
        for i in -i_bound..i_bound {
            let threshold = form.threshold_at(i, j, 0.0, Unit::for_thresholds(0.0));
            let truth = form.bits(i, j);
            assert!(
                u32::from(threshold) <= truth as u32,
                "row {j}, i = {i}: threshold {threshold} above the true {truth} bits, \
                 which skips the relation"
            );
            assert!(
                truth as u32 <= u32::from(threshold) + 1,
                "row {j}, i = {i}: threshold {threshold} is {} bits below the true \
                 {truth}, which is slack the tolerance should be setting",
                truth as u32 - u32::from(threshold)
            );
            seen.insert(threshold);
        }
        assert!(
            seen.len() > 4,
            "row {j}: the threshold takes only {} distinct values over {} \
             positions — it is flat, so every position on a row whose \
             rational value vanishes goes to trial division",
            seen.len(),
            2 * i_bound
        );
    }
}

#[test]
fn points_normalise_to_positive_b() {
    let setup = setup("7737210821380255499");
    let bases = factor_bases::build(&setup, 500, 1_000, 8, crate::Parallelism::Available);
    let q = special_qs(setup.algebraic(), &bases, 2_000, 1)[0];
    let lattice = build(q.prime, q.root, &skew_probe()).expect("valid q");
    for i in -30i64..=30 {
        for j in 1i64..=30 {
            let (_, b) = lattice.point(i, j).expect("no overflow");
            assert!(b >= 0, "b must be normalised non-negative");
        }
    }
}

#[test]
#[should_panic(expected = "stride modulus exceeds i64")]
fn a_prime_power_outside_the_stride_word_is_refused() {
    let lattice = QLattice {
        u: (1, 0),
        v: (0, 1),
        q: 3,
        root: 0,
    };
    let _ = Stride::with_weight(&lattice, 1 << 63, 1, 1, NO_HINT);
}

#[test]
#[should_panic(expected = "row stride residue exceeds u32")]
fn a_row_residue_that_would_truncate_to_zero_is_refused() {
    let stride = Stride {
        modulus: 3_i64.pow(21),
        step: 1 << 32,
        weight: 1,
        index: NO_HINT,
        degenerate: true,
        row_period: 1,
    };
    split_by_reach(
        std::iter::once(stride),
        16,
        &mut Vec::new(),
        &mut Vec::new(),
    );
}

#[test]
fn row_residues_fit_at_the_endpoint_and_wide_walks_remain_available() {
    let stride = Stride {
        modulus: 1 << 32,
        step: (1 << 32) - 1,
        weight: 1,
        index: NO_HINT,
        degenerate: true,
        row_period: 1,
    };
    let (mut row, mut walked) = (Vec::new(), Vec::new());
    split_by_reach(std::iter::once(stride), 16, &mut row, &mut walked);
    assert_eq!(row.len(), 1);
    assert_eq!(row[0].standing_at(8, 1), u32::MAX);
    assert!(walked.is_empty());

    let mut stride = row.pop().unwrap();
    stride.modulus = 1 << 40;
    stride.step = 1;
    stride.degenerate = false;
    split_by_reach(std::iter::once(stride), 16, &mut row, &mut walked);
    assert!(row.is_empty());
    assert_eq!(walked.len(), 1);
}
