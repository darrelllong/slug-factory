//! The probe: a configuration sampled on a few special `q` and projected
//! to a whole sieve, and the counts a projection is made of.

use super::attempt::{extra_relations, CHARACTERS};
use super::config::CONFIG;
use super::parameters::{leftovers, Parameters};
use super::polynomial_pair::PolynomialPair;
use super::skew::Skew;
use super::{
    factor_bases, lattice_geometry, lattice_sieve, relation, relation_collection, relation_need,
    special_q,
};
use crate::progress;
use crate::run::clock::user_seconds;
use crate::Parallelism;

/// One sample of a configuration: lattices from
/// its first `q` until the relations suffice to read a rate or the
/// sample's `q` budget is spent.
struct Sample {
    /// The relations found, in special-`q` order.
    relations: Vec<relation::Relation>,
    /// The process's user seconds over the sample, every thread's summed:
    /// CPU time and no clock's reading. It does not count a thread's
    /// waiting, as a clock would; contention for caches and memory on a
    /// loaded host still changes what the same work costs in it.
    seconds: f64,
    /// Special `q` attempted, which can pass the budget by a prime's
    /// remaining roots.
    spent: usize,
}

/// A probe's context: the pair and skew probed, the workers and the
/// observer. Its observations are methods with named results.
struct Prober<'a> {
    pair: &'a PolynomialPair,
    skew: &'a Skew,
    workers: Parallelism,
    observer: &'a dyn progress::Observer,
}

impl Prober<'_> {
    /// One sample of `candidate` from `q_lower` on `bases`.
    fn sample(
        &self,
        candidate: Parameters,
        bases: &factor_bases::Bases,
        q_lower: u64,
        scratches: &mut Vec<lattice_sieve::Scratch>,
    ) -> Sample {
        let (pair, workers) = (self.pair, self.workers);
        let began = user_seconds();
        let mut tally = relation_collection::Tally::starting(Vec::new(), q_lower);
        let mut lower = q_lower;
        let plan = candidate.lattice_plan(self.skew.clone());
        // At least a lattice per worker, so that the sample's rate is
        // the throughput a run's batches have.
        let budget = CONFIG
            .probe
            .q
            .max(workers.count() * CONFIG.probe.lattices_per_worker);
        while !self.observer.called_off()
            && tally.relations.len() < CONFIG.probe.relations
            && tally.attempted < CONFIG.probe.most_q
        {
            let before = tally.attempted;
            tally.sweep(
                pair,
                bases,
                &plan,
                lower,
                workers,
                relation_collection::first_qs(budget, |lower, wanted| {
                    special_q::special_qs(pair.algebraic(), bases, lower, wanted)
                }),
                &progress::CallOff(self.observer),
                scratches,
            );
            if tally.attempted == before {
                break;
            }
            lower = tally.highest_q.saturating_add(1);
        }
        let run = tally.run();
        let seconds = user_seconds() - began;
        Sample {
            relations: run.relations,
            seconds,
            spent: run.attempted,
        }
    }

    /// How many relations of `sample` were not already found on an
    /// earlier lattice: no other ideal with prime in `earlier` has the
    /// pair inside its lattice's region ([`in_region`]), on a lattice whose
    /// sieve would have kept it (`kept_under`).
    fn fresh_among(
        &self,
        sample: &[relation::Relation],
        candidate: Parameters,
        bases: &factor_bases::Bases,
        earlier: std::ops::Range<u64>,
    ) -> usize {
        let top = bases.algebraic.last().map_or(0, |entry| entry.prime);
        let region = candidate.lattice_plan(self.skew.clone()).region;
        fresh_among(sample, candidate, bases, top, self.skew, region, earlier)
    }

    /// The projected seconds of the sieve to `candidate`'s relation
    /// target, from samples at its first `q` and at the middle of its
    /// reach. Observed as
    /// [`progress::Milestone::ParametersProbed`].
    fn probe_parts(
        &self,
        candidate: Parameters,
        bases: &factor_bases::Bases,
        scratches: &mut Vec<lattice_sieve::Scratch>,
    ) -> f64 {
        let q_lower = candidate.q_lower();
        let Sample {
            relations: mut sampled,
            seconds: opening_seconds,
            spent: mut sampled_q,
        } = self.sample(candidate, bases, q_lower, scratches);
        let spent = sampled_q;
        // The target from the samples' own mix of large primes
        // (`relation_need`), recomputed as each middle sample adds to it,
        // and the sieve's time to it.
        let mut target = relation_target(candidate, bases, &sampled, sampled_q);
        // The rate is read in the middle of the run's reach, not at its
        // opening: the yield per q falls as q rises, and falls further on a
        // smaller base, which spends more q, so an opening rate favours small
        // bases. The reach is the q the target takes at the yield last read;
        // when a middle's own yield puts the reach a quarter further, the
        // middle of the longer reach is sampled instead. A reach past the run's
        // q budget cannot finish.
        let (mut relations, mut seconds) = (sampled.len(), opening_seconds);
        let mut yield_per_q = relations as f64 / spent.max(1) as f64;
        let mut last_spent = spent;
        for _ in 0..CONFIG.probe.middle_samples {
            if relations == 0 {
                break;
            }
            let reach = target.relations / yield_per_q;
            if reach.is_nan() || reach > candidate.q_budget as f64 {
                relations = 0;
                break;
            }
            let middle = reach / 2.0;
            let middle_q = q_after(bases, q_lower, middle);
            let Sample {
                relations: midway,
                seconds: midway_seconds,
                spent: midway_spent,
            } = self.sample(candidate, bases, middle_q, scratches);
            let fresh = self.fresh_among(
                &midway,
                candidate,
                bases,
                q_lower..middle_q.saturating_add(1),
            );
            last_spent = midway_spent;
            (relations, seconds) = (fresh, midway_seconds);
            let midway_yield = relations as f64 / midway_spent.max(1) as f64;
            sampled.extend(midway);
            sampled_q += midway_spent;
            target = relation_target(candidate, bases, &sampled, sampled_q);
            if relations == 0
                || target.relations / midway_yield / 2.0 < middle * CONFIG.probe.reach_resampled
            {
                break;
            }
            yield_per_q = midway_yield;
        }
        // Seconds and new relations per `q` at the place last sampled;
        // time to the target is their ratio times the target.
        let (cost_per_q, new_per_q) = (
            seconds / last_spent.max(1) as f64,
            relations as f64 / last_spent.max(1) as f64,
        );
        let mut sieve_seconds = if relations == 0 || new_per_q <= 0.0 {
            f64::INFINITY
        } else {
            target.relations * cost_per_q / new_per_q
        };
        // A reach that runs past the base's top is read on each side of it.
        // A `q` above the base is not one of a relation's base primes, so
        // fewer of its relations were found under an earlier `q`, and the
        // yield steps up there; a middle below the top does not see it.
        let top = base_reach(bases, q_lower) as f64;
        if sieve_seconds.is_finite() && target.relations / new_per_q > top {
            let mut side = |index: f64| {
                let side_q = q_after(bases, q_lower, index);
                let Sample {
                    relations: found,
                    seconds: side_seconds,
                    spent: side_spent,
                } = self.sample(candidate, bases, side_q, scratches);
                let fresh =
                    self.fresh_among(&found, candidate, bases, q_lower..side_q.saturating_add(1));
                sampled.extend(found);
                sampled_q += side_spent;
                (fresh, side_seconds, side_spent.max(1) as f64)
            };
            let (below, below_seconds, below_spent) = side(top / 2.0);
            let below_yield = below as f64 / below_spent;
            let rest = (target.relations - below_yield * top) / below_yield;
            if below == 0 {
                (relations, sieve_seconds) = (0, f64::INFINITY);
            } else if rest > 0.0 {
                let (above, above_seconds, _) = side(top + rest / 2.0);
                target = relation_target(candidate, bases, &sampled, sampled_q);
                (relations, seconds) = (above, above_seconds);
                sieve_seconds = if above == 0 {
                    f64::INFINITY
                } else {
                    top * below_seconds / below_spent
                        + (target.relations - below_yield * top).max(0.0) * above_seconds
                            / above as f64
                };
            } else {
                target = relation_target(candidate, bases, &sampled, sampled_q);
                (relations, seconds) = (below, below_seconds);
                sieve_seconds = target.relations * below_seconds / below as f64;
            }
        }
        self.observer.observe(
            progress::Algorithm::NumberFieldSieve,
            progress::Milestone::ParametersProbed {
                region: candidate.i_bound,
                rows: candidate.j_bound,
                rational_bound: candidate.rational_bound,
                algebraic_bound: candidate.algebraic_bound,
                caps: {
                    let caps = leftovers(candidate);
                    (caps.rational, caps.algebraic)
                },
                pair_bits: candidate.pair_bits,
                first_q: q_lower,
                target: target.relations,
                columns: target.columns,
                relations,
                seconds,
                estimate: sieve_seconds,
            },
        );
        sieve_seconds
    }
}

/// The sieve of `pair` at `parameters`, projected by one probe
/// ([`Prober::probe_parts`]): seconds on `workers` to the relations the
/// run needs. It is what a search's pool is priced against before the
/// pair is chosen ([`super::polynomial_selection::Pool::priced`]).
pub(super) fn projected_sieve(
    pair: &PolynomialPair,
    skew: &Skew,
    parameters: Parameters,
    workers: Parallelism,
    observer: &dyn progress::Observer,
) -> f64 {
    let bases = factor_bases::build(
        pair,
        parameters.rational_bound,
        parameters.algebraic_bound,
        CHARACTERS,
        workers,
    );
    let prober = Prober {
        pair,
        skew,
        workers,
        observer,
    };
    prober.probe_parts(parameters, &bases, &mut Vec::new())
}

/// How many relations of `sample`, found under `candidate`, no lattice of
/// a `q` in `earlier` would have found: no other of a relation's ideals
/// with prime there keeps it (`kept_under`, the algebraic base ending at
/// `top`) with the pair inside its lattice's `region` ([`in_region`]).
/// The relations' base indices are `bases`'.
pub(super) fn fresh_among(
    sample: &[relation::Relation],
    candidate: Parameters,
    bases: &factor_bases::Bases,
    top: u64,
    skew: &Skew,
    region: lattice_sieve::Region,
    earlier: std::ops::Range<u64>,
) -> usize {
    let policy = leftovers(candidate);
    sample
        .iter()
        .filter(|relation| {
            !ideals(relation, bases)
                .filter(|ideal| ideal.prime > earlier.start && ideal.prime < earlier.end)
                .filter(|ideal| kept_under(relation, ideal, top, policy))
                .any(|ideal| in_region(relation, ideal, skew, region))
        })
        .count()
}

/// The affine ideals of a relation's algebraic side, base and leftover.
fn ideals<'a>(
    relation: &'a relation::Relation,
    bases: &'a factor_bases::Bases,
) -> impl Iterator<Item = &'a factor_bases::AlgebraicPrime> {
    relation
        .algebraic
        .iter()
        .map(|&(index, _)| &bases.algebraic[index as usize])
        .chain(relation.large_algebraics.iter())
        .filter(|ideal| ideal.root != ideal.prime)
}

/// Whether the sieve of `ideal`'s lattice would have kept `relation`. There
/// the relation's own special `q`, when above the base's `top`, is a
/// leftover beside its others, counted with multiplicity. Each must fit
/// the algebraic cap; two must also fit the product bound, more never.
fn kept_under(
    relation: &relation::Relation,
    ideal: &factor_bases::AlgebraicPrime,
    top: u64,
    policy: super::confirmation::Leftovers,
) -> bool {
    let own = relation
        .special_q
        .iter()
        .filter(|q| q.prime > top)
        .map(|q| (q.prime, q.root, q.exponent));
    let mut left = relation
        .large_algebraics
        .iter()
        .map(|leftover| (leftover.prime, leftover.root, 1))
        .chain(own)
        .filter(|&(prime, root, _)| (prime, root) != (ideal.prime, ideal.root))
        .flat_map(|(prime, _, exponent)| std::iter::repeat_n(prime, exponent as usize));
    match (left.next(), left.next(), left.next()) {
        (None, None, None) => true,
        (Some(one), None, None) => one <= policy.algebraic,
        (Some(one), Some(other), None) => {
            one <= policy.algebraic
                && other <= policy.algebraic
                && u128::from(one) * u128::from(other) <= policy.algebraic_product
        }
        _ => false,
    }
}

/// Whether the sieve of the lattice of one of a relation's ideals reaches
/// the relation's pair: the pair lies in `region` as shaped to that lattice
/// ([`lattice_sieve::Region::shaped`]), `1 ≤ j ≤ j_bound` and
/// `−i_bound ≤ i < i_bound` there, `(i, j)` and `(−i, −j)` being one pair.
/// `false` where the lattice cannot be built or the arithmetic overflows.
fn in_region(
    relation: &relation::Relation,
    ideal: &factor_bases::AlgebraicPrime,
    skew: &Skew,
    region: lattice_sieve::Region,
) -> bool {
    let Ok(lattice) = lattice_geometry::build(ideal.prime, ideal.root, skew) else {
        return false;
    };
    let region = region.shaped(&lattice, skew).region();
    lattice_coordinates(relation, &lattice).is_some_and(|(i, j)| {
        let (i, j) = if j < 0 { (-i, -j) } else { (i, j) };
        (1..=i128::from(region.j_bound)).contains(&j)
            && (-i128::from(region.i_bound)..i128::from(region.i_bound)).contains(&i)
    })
}

/// A relation's coordinates `(i, j)` on a lattice of one of its ideals:
/// with reduced basis `(u, v)` of determinant `±q`, `(a, b) = i·u + j·v`.
/// `None` when the arithmetic overflows.
fn lattice_coordinates(
    relation: &relation::Relation,
    lattice: &lattice_geometry::QLattice,
) -> Option<(i128, i128)> {
    let (u, v) = (lattice.u, lattice.v);
    let det = u.0.checked_mul(v.1)?.checked_sub(u.1.checked_mul(v.0)?)?;
    if det == 0 {
        return None;
    }
    let i = relation
        .a
        .checked_mul(v.1)?
        .checked_sub(relation.b.checked_mul(v.0)?)?;
    let j =
        u.0.checked_mul(relation.b)?
            .checked_sub(u.1.checked_mul(relation.a)?)?;
    Some((i / det, j / det))
}

/// The relations a run needs: the least count whose survivors of the
/// singleton filter cover the columns — the bases', the shared large
/// primes', the special `q`'s — by the excess filtering keeps, from the
/// sample's own mix of large primes ([`relation_need`]).
pub(super) fn relation_target(
    parameters: Parameters,
    bases: &factor_bases::Bases,
    sampled: &[relation::Relation],
    q_spent: usize,
) -> relation_need::Need {
    // The lattices whose q lies inside the base cost no column, since their
    // relations carry no special q, and the run spends them first: one per
    // affine ideal from the first q to the base's last prime. The quadratic
    // characters sit above the bound, so none of these ideals is one.
    let lower = parameters.q_lower();
    let first = bases
        .algebraic
        .partition_point(|ideal| ideal.prime <= lower);
    let in_base_lattices = bases.algebraic[first..]
        .iter()
        .filter(|ideal| ideal.root != ideal.prime)
        .count();
    let columns = bases.columns();
    let leftovers = leftovers(parameters);
    let windows = [
        relation_need::Window {
            bound: parameters.rational_bound as f64,
            cap: leftovers.rational as f64,
        },
        relation_need::Window {
            bound: parameters.algebraic_bound as f64,
            cap: leftovers.algebraic as f64,
        },
    ];
    // Imports under smaller bases can carry more than two large primes a
    // side. The model cannot forecast those rows; keep the whole sample
    // for the caller's storage estimates.
    let Ok(mix) = relation_need::Mix::of(sampled) else {
        return relation_need::Need::NONE;
    };
    let per_q = sampled.len() as f64 / q_spent.max(1) as f64;
    let measured = [
        relation_need::Frequencies::of(
            sampled
                .iter()
                .flat_map(relation::Relation::odd_large_rationals),
            windows[0],
        ),
        relation_need::Frequencies::of(
            sampled
                .iter()
                .flat_map(|r| r.odd_large_algebraics().into_iter().map(|(p, _)| p)),
            windows[1],
        ),
    ];
    relation_need::need(&relation_need::Demand {
        columns: columns as f64,
        extra: extra_relations(columns) as f64,
        windows,
        mix: &mix,
        relations_per_q: per_q,
        in_base_lattices: in_base_lattices as f64,
        frequencies: Some(&measured),
    })
}

/// The special `q` about `index` ideals past `lower`, as the collection
/// reaches it: read off the base's affine ideals while the base lasts, and
/// past its top at one ideal to about `ln q` integers, since a prime has one
/// root of `f` on average (Chebotarev's density theorem). The ramified and
/// character ideals the collection also skips are a handful and are not
/// counted.
fn q_after(bases: &factor_bases::Bases, lower: u64, index: f64) -> u64 {
    let entries = &bases.algebraic;
    let start = entries.partition_point(|entry| entry.prime <= lower);
    let mut remaining = index.max(0.0);
    for entry in &entries[start..] {
        if entry.root == entry.prime {
            continue;
        }
        if remaining < 1.0 {
            return entry.prime;
        }
        remaining -= 1.0;
    }
    let top = entries.last().map_or(lower, |entry| entry.prime).max(lower) as f64;
    (top + remaining * top.max(CONFIG.probe.least_log_argument).ln()) as u64
}

/// The special `q` the base holds above `lower`: the count of `q` at which
/// a run from `lower` passes the base's top. Counted as [`q_after`] counts.
fn base_reach(bases: &factor_bases::Bases, lower: u64) -> usize {
    let entries = &bases.algebraic;
    let start = entries.partition_point(|entry| entry.prime <= lower);
    entries[start..]
        .iter()
        .filter(|entry| entry.root != entry.prime)
        .count()
}

#[cfg(test)]
mod tests {
    use super::super::polynomial_selection;
    use super::*;

    #[test]
    fn an_imported_relation_outside_the_model_has_no_forecast() {
        let pair = PolynomialPair::new(
            rump::polynomial::PolyZ::from_i64_slice(&[1, 0, 1]),
            rump::polynomial::PolyZ::from_i64_slice(&[-105, 1]),
            &rump::BigUint::from_u64(11026),
            Some(1.0),
        )
        .expect("105 squared plus one");
        let bases = factor_bases::build(&pair, 2, 2, 0, Parallelism::Available);
        let relation = super::super::relation_io::from_line("0,1:3,5,7::", &bases, &pair)
            .expect("a valid imported relation with three rational large primes");
        assert_eq!(relation.large_rationals, vec![3, 5, 7]);
        assert_eq!(
            relation_target(Parameters::for_digits(5), &bases, &[relation], 1),
            relation_need::Need::NONE
        );
    }

    #[test]
    fn a_probe_stops_when_no_special_q_remains() {
        let pair = polynomial_selection::selected_pair("7737210821380255499");
        let workers = Parallelism::Fixed(std::num::NonZeroUsize::new(1).unwrap());
        let parameters = Parameters::for_digits(19);
        let bases = factor_bases::build(
            &pair,
            parameters.rational_bound,
            parameters.algebraic_bound,
            CHARACTERS,
            workers,
        );
        let skew = lattice_geometry::exact_skew(&pair).unwrap();
        let prober = Prober {
            pair: &pair,
            skew: &skew,
            workers,
            observer: &progress::Silent,
        };
        let sample = prober.sample(parameters, &bases, u64::MAX, &mut Vec::new());
        assert_eq!(sample.spent, 0);
        assert!(sample.relations.is_empty());
    }

    #[test]
    fn sweep_boundaries_do_not_duplicate_a_probe_sample() {
        let pair = polynomial_selection::selected_pair("7737210821380255499");
        let workers = Parallelism::Fixed(std::num::NonZeroUsize::new(1).unwrap());
        let mut parameters = Parameters::for_digits(19);
        parameters.i_bound = 4;
        parameters.j_bound = 4;
        let bases = factor_bases::build(
            &pair,
            parameters.rational_bound,
            parameters.algebraic_bound,
            CHARACTERS,
            workers,
        );
        let skew = lattice_geometry::exact_skew(&pair).unwrap();
        let prober = Prober {
            pair: &pair,
            skew: &skew,
            workers,
            observer: &progress::Silent,
        };
        let mut scratches = Vec::new();
        let sample = prober.sample(parameters, &bases, parameters.q_lower(), &mut scratches);
        let first = special_q::special_qs(
            pair.algebraic(),
            &bases,
            parameters.q_lower(),
            CONFIG.probe.q.max(CONFIG.probe.lattices_per_worker),
        );
        assert!(
            sample.spent > first.len(),
            "the fixture must cross a sweep boundary"
        );
        // The same q prefix in one sweep must keep exactly the same pairs,
        // in first-seen order, as the sample's several sweeps.
        let whole = relation_collection::sweep(
            &pair,
            &bases,
            &parameters.lattice_plan(skew.clone()),
            parameters.q_lower(),
            workers,
            relation_collection::first_qs(sample.spent, |lower, wanted| {
                special_q::special_qs(pair.algebraic(), &bases, lower, wanted)
            }),
            &progress::Silent,
            &mut scratches,
        );
        assert_eq!(sample.spent, whole.attempted);
        assert_eq!(sample.relations, whole.relations);
    }

    #[test]
    fn a_probe_forwards_cancellation_into_its_sample() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CancelAfterEntry(AtomicUsize);
        impl progress::Observer for CancelAfterEntry {
            fn observe(&self, _: progress::Algorithm, _: progress::Milestone) {
                panic!("a probe's sample must keep its milestones silent");
            }

            fn called_off(&self) -> bool {
                // Enter the sample, then cancel at the sieve's next poll.
                self.0.fetch_add(1, Ordering::SeqCst) > 0
            }
        }

        let pair = polynomial_selection::selected_pair("7737210821380255499");
        let workers = Parallelism::Fixed(std::num::NonZeroUsize::new(1).unwrap());
        let mut parameters = Parameters::for_digits(19);
        parameters.i_bound = 1;
        parameters.j_bound = 1;
        let bases = factor_bases::build(
            &pair,
            parameters.rational_bound,
            parameters.algebraic_bound,
            CHARACTERS,
            workers,
        );
        let skew = lattice_geometry::exact_skew(&pair).unwrap();
        let observer = CancelAfterEntry(AtomicUsize::new(0));
        let prober = Prober {
            pair: &pair,
            skew: &skew,
            workers,
            observer: &observer,
        };
        let mut scratches = Vec::new();
        let sample = prober.sample(parameters, &bases, parameters.q_lower(), &mut scratches);

        assert!(!scratches.is_empty(), "the sample entered its sieve");
        assert_eq!(sample.spent, 0, "cancelled before any lattice was taken");
        assert!(sample.relations.is_empty());
    }

    /// A relation counts as found on an earlier lattice only if that
    /// lattice's sieve would have kept it with its own `q` as a leftover.
    #[test]
    fn an_earlier_lattice_keeps_only_what_its_leftovers_allow() {
        let ideal = |prime, root| factor_bases::AlgebraicPrime { prime, root };
        let relation = |q: u64, leftovers: &[u64]| relation::Relation {
            a: 1,
            b: 1,
            rational_negative: false,
            norm_negative: false,
            rational: Vec::new(),
            algebraic: Vec::new(),
            large_rationals: Vec::new(),
            large_algebraics: leftovers.iter().map(|&prime| ideal(prime, 1)).collect(),
            special_q: Some(relation::SpecialQ {
                prime: q,
                root: 1,
                exponent: 1,
            }),
        };
        let (top, earlier) = (1_000, ideal(701, 3));
        let policy = super::super::confirmation::Leftovers {
            algebraic: 3_000,
            algebraic_product: 2_000 * 3_000,
            ..Default::default()
        };
        // A q inside the base is no leftover: the relation's own decide.
        assert!(kept_under(&relation(907, &[]), &earlier, top, policy));
        assert!(kept_under(
            &relation(907, &[1_009, 1_013]),
            &earlier,
            top,
            policy
        ));
        // A q above the base is one more leftover on the earlier lattice.
        assert!(kept_under(&relation(1_009, &[]), &earlier, top, policy));
        assert!(kept_under(
            &relation(1_009, &[1_013]),
            &earlier,
            top,
            policy
        ));
        assert!(!kept_under(
            &relation(1_009, &[1_013, 1_019]),
            &earlier,
            top,
            policy
        ));
        assert!(!kept_under(
            &relation(2_503, &[2_999]),
            &earlier,
            top,
            policy
        ));
        // The earlier lattice's own q is not a leftover on it.
        assert!(kept_under(
            &relation(1_009, &[1_013, 1_019]),
            &ideal(1_013, 1),
            top,
            policy
        ));
        assert!(!kept_under(&relation(3_001, &[]), &earlier, top, policy));
        let smooth_only = super::super::confirmation::Leftovers::default();
        assert!(kept_under(&relation(907, &[]), &earlier, top, smooth_only));
        assert!(!kept_under(
            &relation(1_009, &[]),
            &earlier,
            top,
            smooth_only
        ));
        let mut powered = relation(1_009, &[]);
        powered.special_q.as_mut().unwrap().exponent = 2;
        assert!(kept_under(&powered, &earlier, top, policy));
        powered.large_algebraics.push(ideal(1_013, 1));
        assert!(!kept_under(&powered, &earlier, top, policy));
        powered.large_algebraics.clear();
        powered.special_q.as_mut().unwrap().exponent = 3;
        assert!(!kept_under(&powered, &earlier, top, policy));
        assert!(kept_under(&powered, &ideal(1_009, 1), top, policy));
    }

    #[test]
    fn the_lower_q_boundary_has_not_been_sieved() {
        let pair = polynomial_selection::selected_pair("7737210821380255499");
        let bases = factor_bases::build(&pair, 200, 200, 4, Parallelism::Available);
        let eligible = special_q::special_qs(pair.algebraic(), &bases, 4, 1);
        let ideal = &eligible[0];
        let index = bases
            .algebraic
            .iter()
            .position(|entry| entry == ideal)
            .unwrap();
        let skew = lattice_geometry::exact_skew(&pair).unwrap();
        let region = lattice_sieve::Region::of(256, 256);
        let lattice = lattice_geometry::build(ideal.prime, ideal.root, &skew).unwrap();
        let (a, b) = lattice.point(1, 1).unwrap();
        let relation = relation::Relation {
            a,
            b,
            rational_negative: false,
            norm_negative: false,
            rational: Vec::new(),
            algebraic: vec![(index as u32, 1)],
            large_rationals: Vec::new(),
            large_algebraics: Vec::new(),
            special_q: None,
        };
        assert!(in_region(&relation, ideal, &skew, region));
        let sample = [relation];
        let parameters = Parameters::for_digits(19);
        let top = bases.algebraic.last().unwrap().prime;
        let q = ideal.prime;
        assert_eq!(
            fresh_among(&sample, parameters, &bases, top, &skew, region, q..q + 1),
            1
        );
        assert_eq!(
            fresh_among(
                &sample,
                parameters,
                &bases,
                top,
                &skew,
                region,
                q - 1..q + 1
            ),
            0
        );
        assert_eq!(
            fresh_among(&sample, parameters, &bases, top, &skew, region, q - 1..q),
            1
        );
    }

    /// A probe places its middle sample where the collection's special q
    /// reach: within a fiftieth of the enumerated q inside the base, and
    /// within a fifth past its top.
    #[test]
    fn a_probe_places_its_middle_where_the_collection_reaches() {
        let pair = polynomial_selection::selected_pair("7737210821380255499");
        let bases = factor_bases::build(&pair, 2_000, 4_000, CHARACTERS, Parallelism::Available);
        let lower = 1_000;
        let enumerated = special_q::special_qs(pair.algebraic(), &bases, lower, 1_200);
        assert!(
            enumerated.len() >= 1_200,
            "the collection's q, whole primes at a time"
        );
        let ceiling = bases.algebraic.last().expect("a base").prime;
        let (mut inside, mut past) = (0, 0);
        for index in [0usize, 10, 100, 250, 600, 1_000, 1_199] {
            let reached = enumerated[index].prime as f64;
            let placed = q_after(&bases, lower, index as f64) as f64;
            let ratio = placed / reached;
            if enumerated[index].prime <= ceiling {
                assert!(
                    (0.98..1.02).contains(&ratio),
                    "index {index} inside the base: placed {placed}, reached {reached}"
                );
                inside += 1;
            } else {
                assert!(
                    (0.8..1.25).contains(&ratio),
                    "index {index} past the base: placed {placed}, reached {reached}"
                );
                past += 1;
            }
        }
        assert!(inside > 0 && past > 0, "{inside} inside and {past} past");
    }
}
