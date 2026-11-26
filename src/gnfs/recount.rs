//! The first special `q` of a run, by count.
//!
//! A run under given parameters may begin at any special `q`. Lattices of
//! a small `q` find more relations each, and more of what they find is
//! found again by later lattices. So the lattices a run needs depend on
//! where it begins, and the plan begins where they are fewest
//! ([`least_first_q`]): places along `q` are swept under the plan's own
//! parameters, and the relations found there, those of them no earlier
//! lattice of the run would have found, and the relations the run needs
//! are counted on them. The choice is an estimate: the least among the
//! first `q` tried, with the relations needed the forecast's, the
//! lattices between two places counted inside the base and taken by the
//! primes' density past it ([`lattices_to`]), and what a lattice finds
//! between two places read as linear ([`lattices_to_need`]).

use super::config::CONFIG;
use super::factor_bases::{AlgebraicPrime, Bases};
use super::lattice_sieve::{Region, STEP_BATCH};
use super::parameters::Parameters;
use super::polynomial_pair::PolynomialPair;
use super::probe::{fresh_among, relation_target};
use super::relation::Relation;
use super::relation_need::Need;
use super::skew::Skew;
use super::{relation_collection, special_q};
use crate::progress;
use crate::Parallelism;

/// How many of `found`, a place's relations, no lattice of a `q` in
/// `earlier` would have found under `parameters` ([`fresh_among`]): what
/// the place adds to a run that has sieved `earlier`.
fn fresh(
    found: &[Relation],
    parameters: Parameters,
    bases: &Bases,
    skew: &Skew,
    region: Region,
    earlier: std::ops::Range<u64>,
) -> usize {
    let top = bases.algebraic.last().map_or(0, |ideal| ideal.prime);
    fresh_among(found, parameters, bases, top, skew, region, earlier)
}

/// The lattices of the special `q` past `lower` up to `q`, as the probe's `q_after`
/// counts them: the base's affine ideals there, and past its top one to
/// about `ln` of the top integers.
fn lattices_to(bases: &Bases, lower: u64, q: u64) -> f64 {
    let entries = &bases.algebraic;
    let start = entries.partition_point(|entry| entry.prime <= lower);
    let end = entries.partition_point(|entry| entry.prime <= q).max(start);
    let inside = entries[start..end]
        .iter()
        .filter(|entry| entry.root != entry.prime)
        .count() as f64;
    let top = entries.last().map_or(lower, |entry| entry.prime).max(lower);
    if q <= top {
        inside
    } else {
        inside + (q - top) as f64 / (top as f64).max(CONFIG.probe.least_log_argument).ln()
    }
}

/// A sample at one place along `q`: the lattices swept there, ascending
/// by prime and root, and the relations found on them, each pair once.
struct Place {
    /// The lattices swept.
    lattices: Vec<AlgebraicPrime>,
    /// The relations found on them.
    relations: Vec<Relation>,
}

/// What a candidate finds at a place of a sample.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Found {
    /// The lattices a run under the candidate sieves before the place.
    before: f64,
    /// The relations a lattice at the place that the run had not found
    /// before it.
    fresh: f64,
}

/// A run under `candidate` on `places`, ascending in `q` and swept under
/// `candidate`'s own bounds, caps and region on `bases`: what it finds at
/// each place past its first `q`, how much of that is new ([`fresh`]),
/// and the relations it needs, from all it finds there
/// ([`relation_target`]). Where lattices lie between its first `q` and the
/// first such place, what it finds at its opening comes first: the relations a
/// lattice there, read between the place below its first `q` and the
/// place past it as linear in the lattices between them, or as the place
/// past it finds where none is below; all of them new, nothing being
/// sieved before. Empty, with no finite need, where no place is past its
/// first `q`.
fn surveyed(
    places: &[Place],
    candidate: Parameters,
    bases: &Bases,
    skew: &Skew,
) -> (Vec<Found>, Need) {
    let region = candidate.lattice_plan(skew.clone()).region;
    let lower = candidate.q_lower();
    let (mut found, mut all, mut spent) = (Vec::new(), Vec::new(), 0usize);
    // The last place at or below the first `q`: its first prime and the
    // relations a lattice the candidate finds there.
    let mut below: Option<(u64, f64)> = None;
    for place in places {
        let Some(first) = place.lattices.first().map(|lattice| lattice.prime) else {
            continue;
        };
        let lattices = place.lattices.len() as f64;
        let relations = place.relations.len() as f64 / lattices;
        if first <= lower {
            below = Some((first, relations));
            continue;
        }
        let before = lattices_to(bases, lower, first - 1);
        if found.is_empty() && before > 0.0 {
            let opening = below.map_or(relations, |(under, there)| {
                let between = lattices_to(bases, under - 1, first - 1);
                let passed = lattices_to(bases, under - 1, lower);
                there + (relations - there) * passed / between
            });
            found.push(Found {
                before: 0.0,
                fresh: opening,
            });
        }
        let new = fresh(
            &place.relations,
            candidate,
            bases,
            skew,
            region,
            lower..first,
        );
        found.push(Found {
            before,
            fresh: new as f64 / lattices,
        });
        spent += place.lattices.len();
        all.extend(place.relations.iter().cloned());
    }
    let needed = if found.is_empty() {
        Need::NONE
    } else {
        relation_target(candidate, bases, &all, spent)
    };
    (found, needed)
}

/// The lattices a run sieves until its fresh relations reach `need`:
/// the fresh relations a lattice are read at the places of `found` and
/// taken between two places as linear in the lattices between them.
/// `None` where the places end before the need is met: the sample is too
/// short to say, and nothing is carried past it.
fn lattices_to_need(found: &[Found], need: f64) -> Option<f64> {
    let mut gathered = 0.0;
    for pair in found.windows(2) {
        let (here, next) = (pair[0], pair[1]);
        let span = next.before - here.before;
        let segment = span * (here.fresh + next.fresh) / 2.0;
        if gathered + segment >= need {
            // gathered + here.fresh·x + slope·x²/2 = need, for x in the
            // span: its root written with the sum under the bar, since the
            // difference `√(fresh² + 2·slope·short) − fresh` loses every
            // digit where the slope is slight. Nothing short is no
            // lattice, whatever the yield there, nought included.
            let (slope, short) = ((next.fresh - here.fresh) / span, need - gathered);
            let x = if short == 0.0 {
                0.0
            } else if slope == 0.0 {
                short / here.fresh
            } else {
                2.0 * short / ((here.fresh * here.fresh + 2.0 * slope * short).sqrt() + here.fresh)
            };
            return Some(here.before + x);
        }
        gathered += segment;
    }
    None
}

/// `lattices`, ascending, as a sweep's supply of special `q`: asked for
/// the ideals past a prime, the next primes' ideals, each prime's whole.
fn given(lattices: &[AlgebraicPrime]) -> impl FnMut(u64, usize) -> Vec<AlgebraicPrime> + '_ {
    move |lower, wanted| {
        let past = lattices.partition_point(|lattice| lattice.prime <= lower);
        let last = lattices[past..]
            .get(wanted.saturating_sub(1))
            .map(|lattice| lattice.prime);
        lattices[past..]
            .iter()
            .take_while(|lattice| last.is_none_or(|last| lattice.prime <= last))
            .copied()
            .collect()
    }
}

/// The lattices of one place, a share of [`STEP_BATCH`] special `q` past
/// `q` and their primes' other roots, swept under `parameters` on `bases`,
/// with the relations found, each pair once; `None` where no special `q`
/// lies past `q`. The sweep stops where `observer` calls the run off, and
/// tells it nothing else.
fn place_past(
    pair: &PolynomialPair,
    bases: &Bases,
    parameters: Parameters,
    skew: &Skew,
    q: u64,
    workers: Parallelism,
    observer: &dyn progress::Observer,
) -> Option<Place> {
    let lattices = special_q::special_qs(pair.algebraic(), bases, q, STEP_BATCH);
    if lattices.is_empty() {
        return None;
    }
    let run = relation_collection::sweep(
        pair,
        bases,
        &parameters.lattice_plan(skew.clone()),
        q,
        workers,
        relation_collection::first_qs(lattices.len(), given(&lattices)),
        &progress::CallOff(observer),
        &mut Vec::new(),
    );
    Some(Place {
        lattices,
        relations: run.relations,
    })
}

/// The first special `q` for a run under `parameters`, whose bounds
/// `bases` were built to: the one from which the run is estimated to
/// need the fewest lattices to its relations, among `parameters`' own
/// first `q`, its halvings while they need fewer, and where none does
/// its doublings while they do.
///
/// The lattices needed are an estimate, read on places sieved under
/// `parameters` themselves ([`surveyed`], [`lattices_to_need`]): one at
/// each first `q` tried, and one at each doubling of the start until the
/// need is met within them. The relations needed are the forecast's, by
/// its model of the large primes' mix, and the new relations a lattice
/// are read at the places and taken as linear between them. Two first
/// `q` are compared on the same places. The sweep's work on a lattice is
/// the same from any first `q`, the bounds and the region being the same;
/// the candidates a lattice leaves and their confirmation are not, a
/// lattice at a lower `q` finding more, and the estimate does not count
/// them, nor the reading of the relations more than one lattice finds.
/// At 100 digits the least was at a thirty-seventh of the schedule's
/// first `q`, and whole runs from there and from twice it took 22 per
/// cent less.
///
/// `parameters`' own first `q` where nothing can be estimated from it: no
/// special `q` past it, a need not met within the special `q` the run
/// may sieve, or the run called off.
pub(super) fn least_first_q(
    pair: &PolynomialPair,
    bases: &Bases,
    parameters: Parameters,
    skew: &Skew,
    workers: Parallelism,
    observer: &dyn progress::Observer,
) -> u64 {
    let start = parameters.q_lower();
    let place = |q: u64| {
        (!observer.called_off())
            .then(|| place_past(pair, bases, parameters, skew, q, workers, observer))
            .flatten()
    };
    let needed = |places: &[Place], q: u64| {
        let (found, need) = surveyed(places, parameters.with_first_q(q), bases, skew);
        need.relations
            .is_finite()
            .then(|| lattices_to_need(&found, need.relations))
            .flatten()
    };
    // A place at `top`'s doubling, where that is past `top` and the
    // special `q` from `from` to `top` are within what the run may sieve.
    let further = |from: u64, top: u64| {
        (lattices_to(bases, from, top) <= parameters.q_budget as f64)
            .then(|| top.checked_mul(2))
            .flatten()
            .filter(|&q| q > top)
            .and_then(|q| place(q).map(|place| (q, place)))
    };
    // Whether the need from `q` is met within the places, more of them
    // added past `top` until it is or no more can be.
    let reached = |places: &mut Vec<Place>, top: &mut u64, q: u64| loop {
        if needed(places, q).is_some() {
            return true;
        }
        let Some((next, place)) = further(q, *top) else {
            return false;
        };
        *top = next;
        places.push(place);
    };
    // Whether a run from `q` needs fewer lattices than one from `than`,
    // both read on the places as they stand.
    let fewer =
        |places: &[Place], q: u64, than: u64| match (needed(places, q), needed(places, than)) {
            (Some(lattices), Some(standing)) => lattices < standing,
            _ => false,
        };
    let Some(first) = place(start) else {
        return start;
    };
    let (mut places, mut top) = (vec![first], start);
    if !reached(&mut places, &mut top, start) {
        return start;
    }
    let mut best = start;
    // Down while a halving needs fewer lattices.
    while let Some(lower) = (best >= 2).then_some(best / 2) {
        let Some(below) = place(lower) else {
            break;
        };
        places.insert(0, below);
        if !fewer(&places, lower, best) {
            break;
        }
        best = lower;
    }
    if best != start {
        return best;
    }
    // Up while a doubling does.
    while let Some(higher) = best.checked_mul(2).filter(|&higher| higher > best) {
        while top < higher {
            let Some((next, place)) = further(higher, top) else {
                return best;
            };
            top = next;
            places.push(place);
        }
        if !reached(&mut places, &mut top, higher) || !fewer(&places, higher, best) {
            break;
        }
        best = higher;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::super::confirmation::Leftovers;
    use super::super::parameters::leftovers;
    use super::super::relation::SpecialQ;
    use super::super::{factor_bases, lattice_geometry, polynomial_selection};
    use super::*;

    /// A region with slack enough, and every prime sieved, that a sweep
    /// finds every relation in it.
    fn whole(side: i64) -> Region {
        Region {
            i_bound: side,
            j_bound: side,
            tolerance: 16,
            floor: 0,
        }
    }

    /// The relations of the sweep of `lattices` under `bases`, `region`
    /// and `leftovers`.
    fn swept(
        pair: &super::super::polynomial_pair::PolynomialPair,
        bases: &Bases,
        region: Region,
        leftovers: Leftovers,
        lattices: &[AlgebraicPrime],
    ) -> Vec<Relation> {
        let plan = relation_collection::LatticeSievePlan {
            region,
            skew: lattice_geometry::exact_skew(pair).expect("a skew"),
            leftovers,
        };
        let lower = lattices.first().map_or(0, |lattice| lattice.prime - 1);
        relation_collection::sweep(
            pair,
            bases,
            &plan,
            lower,
            Parallelism::Available,
            relation_collection::first_qs(lattices.len(), given(lattices)),
            &progress::Silent,
            &mut Vec::new(),
        )
        .relations
    }

    /// What two sieves are compared by: a relation's pair, its leftover
    /// rational primes, its leftover ideals, and its special `q`.
    type Told = ((i128, i128), Vec<u64>, Vec<(u64, u64)>, Option<SpecialQ>);

    /// A relation's pair and its leftovers, for comparing two sieves'.
    fn told(relation: &Relation) -> Told {
        let mut rationals = relation.large_rationals.clone();
        rationals.sort_unstable();
        let mut algebraics: Vec<(u64, u64)> = relation
            .large_algebraics
            .iter()
            .map(|ideal| (ideal.prime, ideal.root))
            .collect();
        algebraics.sort_unstable();
        (
            (relation.a, relation.b),
            rationals,
            algebraics,
            relation.special_q,
        )
    }

    /// The lattices to a need: by a constant yield the need over it; by a
    /// falling one the root of the quadratic its trapezoid makes, to the
    /// last digit where the yield barely moves; no lattice for a need
    /// already met, a yield of nought there included; and nothing where
    /// the places end first.
    #[test]
    fn the_lattices_to_a_need_are_read_between_the_places() {
        let at = |before, fresh| Found { before, fresh };
        let level = [at(0.0, 10.0), at(100.0, 10.0), at(300.0, 10.0)];
        assert_eq!(lattices_to_need(&level, 250.0), Some(25.0));
        assert_eq!(lattices_to_need(&level, 2_500.0), Some(250.0));
        assert_eq!(lattices_to_need(&level, 3_001.0), None);
        // From 10 a lattice to 6 over a hundred lattices: 800 in all, and
        // half of them by x with 10x − x²/50 = 400.
        let falling = [at(0.0, 10.0), at(100.0, 6.0)];
        let half = lattices_to_need(&falling, 400.0).expect("within the places");
        assert!(
            (10.0 * half - half * half / 50.0 - 400.0).abs() < 1e-9,
            "{half}"
        );
        assert!((lattices_to_need(&falling, 800.0).expect("the whole") - 100.0).abs() < 1e-9);
        assert_eq!(lattices_to_need(&falling, 801.0), None);
        assert_eq!(lattices_to_need(&[], 1.0), None);
        // A nearly constant yield causes cancellation in the difference
        // form of the quadratic root.
        let barely = [at(0.0, 1.0), at(1.0, 1.0 + f64::EPSILON)];
        assert_eq!(lattices_to_need(&barely, 0.5), Some(0.5));
        let long = [at(0.0, 1_000.0), at(1.0e9, 1_000.0 + 1.0 / 48.0)];
        let one = lattices_to_need(&long, 1.0).expect("within the places");
        assert!((one / 0.001 - 1.0).abs() < 1e-12, "{one}");
        // A need already met takes no lattice past the place.
        let rising = [at(0.0, 0.0), at(10.0, 4.0), at(20.0, 4.0)];
        assert_eq!(lattices_to_need(&rising, 0.0), Some(0.0));
        assert_eq!(lattices_to_need(&rising, 20.0), Some(10.0));
        assert_eq!(lattices_to_need(&rising[1..], 0.0), Some(10.0));
        let none = [at(0.0, 0.0), at(10.0, 0.0)];
        assert_eq!(lattices_to_need(&none, 0.0), Some(0.0));
        assert_eq!(lattices_to_need(&none, 1.0), None);
    }

    /// A run surveyed on two places swept under its own parameters: the
    /// first place has nothing before it and all it finds is new, and the
    /// fresh at the second are fewer than it finds. A
    /// run that begins between the places opens with what it finds a
    /// lattice there, all of it new and read between the two places'
    /// counts, and then the place past it.
    #[test]
    fn a_run_is_surveyed_on_the_places_past_its_first_q() {
        let pair =
            polynomial_selection::selected_pair("16460086406462558636263720979084051803025449");
        let skew = lattice_geometry::exact_skew(&pair).expect("a skew");
        let bases = factor_bases::build(&pair, 16_000, 32_000, 32, Parallelism::Available);
        let from = |first: u64| Parameters {
            rational_bound: 16_000,
            algebraic_bound: 32_000,
            i_bound: 256,
            j_bound: 256,
            rational_cap: 256_000,
            algebraic_cap: 512_000,
            pair_bits: 12,
            q_lower_override: Some(first),
            tolerance: 16,
            floor: 0,
            ..Parameters::for_digits(44)
        };
        let region = from(0).lattice_plan(skew.clone()).region;
        let places: Vec<Place> = [16_001, 32_003]
            .into_iter()
            .map(|first| {
                let lattices = special_q::special_qs(pair.algebraic(), &bases, first, 48);
                let relations = swept(&pair, &bases, region, leftovers(from(0)), &lattices);
                Place {
                    lattices,
                    relations,
                }
            })
            .collect();
        // From just below the first place's first lattice, so that the
        // run has sieved nothing before it.
        let opening = places[0].lattices[0].prime - 1;
        let (found, needed) = surveyed(&places, from(opening), &bases, &skew);
        // The relations a lattice a place found, new or not.
        let rate = |place: &Place| place.relations.len() as f64 / place.lattices.len() as f64;
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].before, 0.0);
        assert_eq!(
            found[0].fresh,
            rate(&places[0]),
            "nothing sieved before the first"
        );
        assert!(found[1].before > 48.0, "{:?}", found[1]);
        assert!(
            found[1].fresh > 0.0 && found[1].fresh < rate(&places[1]),
            "{:?}",
            found[1]
        );
        assert!(needed.relations.is_finite());
        for place in &places {
            assert!(place.relations.len() > 100);
        }
        let (later, _) = surveyed(&places, from(20_000), &bases, &skew);
        assert_eq!(later.len(), 2, "its opening and the place past it");
        let second = places[1].lattices[0].prime;
        assert_eq!(later[1].before, lattices_to(&bases, 20_000, second - 1));
        assert_eq!(later[0].before, 0.0);
        let (low, high) = (
            rate(&places[0]).min(rate(&places[1])),
            rate(&places[0]).max(rate(&places[1])),
        );
        assert!(
            low < later[0].fresh && later[0].fresh < high,
            "{:?} between {low} and {high}",
            later[0]
        );
        // With no place below its first `q`, a run opens with what the
        // place past it finds.
        let (alone, _) = surveyed(&places[1..], from(20_000), &bases, &skew);
        assert_eq!(alone.len(), 2);
        assert_eq!(alone[0].fresh, rate(&places[1]));
    }

    /// The first `q` chosen is the start halved or doubled some number
    /// of times; it needs no more lattices than the start; and its own
    /// halving does not need fewer, counted on the same places. A start
    /// of nought, which no doubling moves, is returned as it is.
    #[test]
    fn the_first_q_chosen_needs_the_fewest_lattices_along_its_halvings() {
        let pair =
            polynomial_selection::selected_pair("16460086406462558636263720979084051803025449");
        let skew = lattice_geometry::exact_skew(&pair).expect("a skew");
        let workers = Parallelism::Available;
        let bases = factor_bases::build(&pair, 16_000, 32_000, 32, workers);
        let start = 32_000;
        let parameters = Parameters {
            rational_bound: 16_000,
            algebraic_bound: 32_000,
            i_bound: 256,
            j_bound: 256,
            rational_cap: 256_000,
            algebraic_cap: 512_000,
            pair_bits: 0,
            q_lower_override: Some(start),
            tolerance: 0,
            floor: 2,
            ..Parameters::for_digits(44)
        };
        let silent = &progress::Silent;
        let chosen = least_first_q(&pair, &bases, parameters, &skew, workers, silent);
        let (low, high) = (chosen.min(start), chosen.max(start));
        assert!(
            high % low == 0 && (high / low).is_power_of_two(),
            "{chosen} from {start}"
        );
        // The places the choice read: from the chosen's halving up by
        // doublings until the start's need, and the chosen's, is met.
        let needed = |places: &[Place], q: u64| {
            let (found, need) = surveyed(places, parameters.with_first_q(q), &bases, &skew);
            lattices_to_need(&found, need.relations)
        };
        let mut places = Vec::new();
        let mut q = chosen / 2;
        while q <= high || needed(&places, start).is_none() || needed(&places, chosen).is_none() {
            places.push(
                place_past(&pair, &bases, parameters, &skew, q, workers, silent).expect("lattices"),
            );
            q *= 2;
        }
        let at = |q: u64| needed(&places, q).expect("within the places");
        assert!(at(chosen) <= at(start), "{chosen} against the start");
        assert!(
            at(chosen / 2) >= at(chosen),
            "{chosen}: its halving needs fewer"
        );
        // A zero starting value cannot grow by doubling; retain the start.
        let nought = parameters.with_first_q(0);
        assert_eq!(
            least_first_q(&pair, &bases, nought, &skew, workers, silent),
            0
        );
    }

    /// A product bound past the cap squared admits no pair the cap
    /// squared does not: where the region has slack to find everything
    /// the two sweeps find the same relations, and with no slack the
    /// sweep under the cap squared finds none the other does not.
    #[test]
    fn a_product_bound_past_the_cap_squared_admits_nothing_more() {
        let pair =
            polynomial_selection::selected_pair("16460086406462558636263720979084051803025449");
        let large = factor_bases::build(&pair, 16_000, 32_000, 32, Parallelism::Available);
        let lattices = special_q::special_qs(pair.algebraic(), &large, 32_003, 48);
        let squared = Leftovers {
            rational: 256_000,
            algebraic: 512_000,
            rational_product: 256_000 * 256_000,
            algebraic_product: 512_000 * 512_000,
        };
        let past = Leftovers {
            rational_product: u128::MAX,
            algebraic_product: u128::MAX,
            ..squared
        };
        let bare = Region {
            tolerance: 0,
            ..whole(256)
        };
        for (label, region) in [("with slack", whole(256)), ("with none", bare)] {
            let found = |leftovers| {
                let mut found: Vec<Told> = swept(&pair, &large, region, leftovers, &lattices)
                    .iter()
                    .map(told)
                    .collect();
                found.sort_unstable();
                found
            };
            let (within, beyond) = (found(squared), found(past));
            assert!(within.len() > 100, "{label}: {}", within.len());
            assert!(
                within
                    .iter()
                    .all(|relation| beyond.binary_search(relation).is_ok()),
                "{label}"
            );
            if region.tolerance > 0 {
                assert_eq!(within, beyond, "{label}");
            }
        }
    }
}
