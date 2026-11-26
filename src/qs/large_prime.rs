//! The single large-prime variation: partial relations, and the matrix rows
//! they make.
//!
//! A partial relation is a value of `g` that factors over the base except for
//! one prime `q` above the bound. It cannot enter the matrix alone, because
//! `q` has no column. Two partials with the same `q` can: their product has
//! `q²`, a square, so over the base it is an ordinary relation, and `q` goes
//! into the square root whole. This is the variation Pomerance describes in
//! *The quadratic sieve factoring algorithm* (EUROCRYPT '84, LNCS 209,
//! 169–182) and Lenstra & Manasse analyse in *Factoring with two large
//! primes* (Math. Comp. 63 (1994), 785–798).
//!
//! # Which pairs
//!
//! For a prime seen in `m` partials, the relations in which it cancels form a
//! space of dimension `m − 1`, and any spanning tree over the `m` partials is
//! a basis of it. Disjoint pairs would give only `⌊m/2⌋`. The tree here is a
//! star: the first partial with `q`, in collection order, paired with each
//! later one. Every row is then the first partial and one other, so the rows
//! are independent as sets of relations, each naming a partial no other
//! names, and a dependency among them expands to a nonempty set of original
//! relations. Their parity rows, the exponents' projection the solver works
//! over, need not be independent: a dependency among those is what the
//! solver finds.
//!
//! # Expansion
//!
//! A dependency is a set of rows. Its original relations are the symmetric
//! difference of the rows' members: a partial used an even number of times
//! contributes squares on both sides of the congruence and nothing to either
//! parity, so dropping the pair changes neither. After that every base
//! exponent and every large prime has an even total over the set, which is
//! what [`super::extract`] checks before taking the square root.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use super::relation::Relation;

/// A matrix row: one full relation, or two partials sharing a large prime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    /// The relation, or the first partial of the pair.
    pub first: usize,
    /// The other partial, for a pair.
    pub second: Option<usize>,
}

impl Row {
    /// The row's odd columns, ascending: the symmetric difference of its
    /// members'. The large prime of a pair is squared and has no column.
    #[must_use]
    pub fn odd_columns(&self, relations: &[Relation]) -> Vec<u32> {
        let first = relations[self.first].odd_columns();
        let Some(second) = self.second else {
            return first;
        };
        let second = relations[second].odd_columns();
        let (mut i, mut j) = (0, 0);
        let mut row = Vec::with_capacity(first.len() + second.len());
        while i < first.len() && j < second.len() {
            match first[i].cmp(&second[j]) {
                std::cmp::Ordering::Less => {
                    row.push(first[i]);
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    row.push(second[j]);
                    j += 1;
                }
                std::cmp::Ordering::Equal => {
                    i += 1;
                    j += 1;
                }
            }
        }
        row.extend_from_slice(&first[i..]);
        row.extend_from_slice(&second[j..]);
        row
    }
}

/// The rows the relations make, in collection order: each full relation as
/// itself, and for each large prime the star pairing its first partial with
/// every later one. Partials whose prime is seen once make no row.
#[must_use]
pub fn rows(relations: &[Relation]) -> Vec<Row> {
    let mut first_with: HashMap<u64, usize> = HashMap::new();
    let mut rows = Vec::new();
    for (index, relation) in relations.iter().enumerate() {
        if relation.is_full() {
            rows.push(Row {
                first: index,
                second: None,
            });
            continue;
        }
        match first_with.get(&relation.large_prime) {
            Some(&first) => rows.push(Row {
                first,
                second: Some(index),
            }),
            None => {
                first_with.insert(relation.large_prime, index);
            }
        }
    }
    rows
}

/// The original relations of a dependency over `rows`: the symmetric
/// difference of the rows' members, ascending.
#[must_use]
pub fn expand(rows: &[Row], dependency: &[usize]) -> Vec<usize> {
    let mut odd: HashMap<usize, bool> = HashMap::new();
    for &index in dependency {
        let row = rows[index];
        for member in std::iter::once(row.first).chain(row.second) {
            let entry = odd.entry(member).or_insert(false);
            *entry = !*entry;
        }
    }
    let mut members: Vec<usize> = odd
        .into_iter()
        .filter_map(|(member, odd)| odd.then_some(member))
        .collect();
    members.sort_unstable();
    members
}

/// How many rows a stream of relations will make, kept as it arrives.
///
/// Full relations count one each; partials count one each less one per
/// distinct large prime, which is `Σ (m_q − 1)` over the primes seen. Adding a
/// relation never lowers the count, so a sieve that counts as it goes can stop
/// the moment the count reaches its target and know the row that reached it
/// lies inside what it swept.
///
/// Each congruence is counted once. Two polynomials can find the same
/// `u = Ax + B`, and so the same `Q = u² − kN`; the second report is the same
/// congruence and makes no row. A congruence is identified by its sign, its
/// exponent vector and its large prime ([`Identity`]): together they are `Q`
/// exactly, and `Q` determines `|u|` since `u² = Q + kN`. That holds for one
/// `kN` and one factor base, with exponent vectors in confirmation's
/// canonical form (ascending base index, no zero exponents); a tally is not
/// shared across either. Being a set, the count does not depend on the order
/// relations arrive in. It holds `O(D + S)` for `D` congruences and `S`
/// exponent entries.
#[derive(Debug, Default)]
pub struct Tally {
    fulls: usize,
    partials: usize,
    /// Only distinct labels matter: partials already counts multiplicities.
    primes: HashSet<u64>,
    seen: HashSet<Identity<'static>>,
}

/// A congruence's exact identity: the sign of `Q`, its exponent vector and
/// its large prime, which multiply back to `Q`. Sets own the exponent vectors;
/// a borrowed slice queries the same key without copying it.
type Identity<'a> = (bool, Cow<'a, [(u32, u32)]>, u64);

impl Tally {
    /// A batch's stop count, borrowing the preceding batches' identities.
    /// The coordinator keeps this tally unchanged until the batch joins.
    pub(super) fn batch(&self) -> BatchTally<'_> {
        BatchTally {
            prior: self,
            seen: HashSet::new(),
            primes: HashSet::new(),
            rows: self.rows(),
        }
    }

    /// Counts one more relation, unless its congruence has been counted;
    /// whether it was new.
    pub fn add(&mut self, relation: &Relation) -> bool {
        let identity = (
            relation.negative,
            Cow::Owned(relation.factors.clone()),
            relation.large_prime,
        );
        if !self.seen.insert(identity) {
            return false;
        }
        if relation.is_full() {
            self.fulls += 1;
        } else {
            self.partials += 1;
            self.primes.insert(relation.large_prime);
        }
        true
    }

    /// The rows [`rows`] would make from everything counted so far.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.fulls + self.partials - self.primes.len()
    }
}

/// The row count of the union of a fixed prior tally and a batch's reports.
///
/// Only identities absent from `prior` are owned here. For a new partial,
/// its prime already in either set makes one row; a prime first seen in this
/// batch makes none until its next distinct partial. The total is monotone
/// and independent of completion order, just as [`Tally::rows`] is.
///
/// The prior's identities and exponent entries remain borrowed for this
/// batch's lifetime. Each report is looked up in the prior by its borrowed
/// exponent slice; only reports absent there need an owned copy for the
/// batch set. Repeats within the batch still copy before insertion. Both
/// batch-owned sets are dropped before the coordinator's ordered pass.
pub(super) struct BatchTally<'a> {
    prior: &'a Tally,
    seen: HashSet<Identity<'static>>,
    /// Large primes first seen in this batch, absent from `prior`.
    primes: HashSet<u64>,
    rows: usize,
}

impl BatchTally<'_> {
    /// Counts a relation only if neither the prior nor this batch has it.
    pub(super) fn add(&mut self, relation: &Relation) -> bool {
        let borrowed = (
            relation.negative,
            Cow::Borrowed(relation.factors.as_slice()),
            relation.large_prime,
        );
        if self.prior.seen.contains(&borrowed) {
            return false;
        }
        let identity = (
            relation.negative,
            Cow::Owned(relation.factors.clone()),
            relation.large_prime,
        );
        if !self.seen.insert(identity) {
            return false;
        }
        if relation.is_full()
            || self.prior.primes.contains(&relation.large_prime)
            || !self.primes.insert(relation.large_prime)
        {
            self.rows += 1;
        }
        true
    }

    /// The rows made by all distinct congruences in the prior and batch.
    pub(super) fn rows(&self) -> usize {
        self.rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn relation(large_prime: u64) -> Relation {
        Relation {
            x: 0,
            polynomial: 0,
            negative: false,
            factors: Vec::new(),
            large_prime,
        }
    }

    /// The `index`th of a list of distinct congruences: its own exponent
    /// vector, so that no two are the same `Q`.
    fn distinct(index: usize, large_prime: u64) -> Relation {
        Relation {
            factors: vec![(index as u32, 1)],
            ..relation(large_prime)
        }
    }

    /// A congruence counted again makes no row: a full adds nothing, and a
    /// partial does not pair with its own copy.
    #[test]
    fn the_same_congruence_twice_is_counted_once() {
        let mut tally = Tally::default();
        assert!(tally.add(&relation(1)));
        assert!(!tally.add(&relation(1)));
        assert_eq!(tally.rows(), 1);
        assert!(tally.add(&relation(101)));
        assert!(!tally.add(&relation(101)), "the same partial twice");
        assert_eq!(tally.rows(), 1, "a partial does not pair with its copy");
        let other = Relation {
            factors: vec![(0, 1)],
            ..relation(101)
        };
        assert!(tally.add(&other), "another congruence with the same prime");
        assert_eq!(tally.rows(), 2);
    }

    #[test]
    fn borrowed_identity_checks_keep_full_exponents_and_own_admitted_keys() {
        let original = Relation {
            factors: vec![(0, 2)],
            ..relation(101)
        };
        let mut prior = Tally::default();
        assert!(prior.add(&original));
        let mut batch = prior.batch();
        let mut rediscovered = original.clone();
        rediscovered.x = 17;
        rediscovered.polynomial = 9;
        assert!(
            !batch.add(&rediscovered),
            "coordinates are not the identity"
        );

        // Equal parity is not equal Q: the full exponent belongs to the key.
        rediscovered.factors[0].1 = 4;
        assert!(batch.add(&rediscovered));
        rediscovered.negative = true;
        assert!(batch.add(&rediscovered), "the sign belongs to the key");
        rediscovered.factors[0].0 = 1;
        assert!(
            batch.add(&rediscovered),
            "the prime index belongs to the key"
        );
        rediscovered.large_prime = 103;
        assert!(
            batch.add(&rediscovered),
            "the large prime belongs to the key"
        );
        assert_eq!(batch.rows(), 3, "the first partial at 103 makes no row");

        // Neither tally may retain a borrowed query's mutable storage.
        drop(rediscovered);
        drop(original);
        let again = Relation {
            factors: vec![(0, 4)],
            ..relation(101)
        };
        assert!(!batch.add(&again));
        let again = Relation {
            factors: vec![(0, 2)],
            ..relation(101)
        };
        assert!(!batch.add(&again));
        assert_eq!(batch.rows(), 3);
    }

    #[test]
    fn a_prime_seen_m_times_makes_m_minus_one_rows_as_a_star() {
        // fulls at 0 and 3; q = 101 at 1, 4, 6 (a triple); q = 103 at 2, 5
        // (a pair); q = 107 at 7 (alone, no row).
        let relations: Vec<Relation> = [1, 101, 103, 1, 101, 103, 101, 107]
            .into_iter()
            .enumerate()
            .map(|(index, prime)| distinct(index, prime))
            .collect();
        let made = rows(&relations);
        let pair = |first, second| Row {
            first,
            second: Some(second),
        };
        let full = |first| Row {
            first,
            second: None,
        };
        assert_eq!(
            made,
            vec![full(0), full(3), pair(1, 4), pair(2, 5), pair(1, 6)]
        );
        let mut tally = Tally::default();
        for relation in &relations {
            tally.add(relation);
        }
        assert_eq!(tally.rows(), made.len());
    }

    #[test]
    fn the_tally_never_decreases_and_matches_the_rows_at_every_prefix() {
        let primes = [7u64, 1, 7, 11, 7, 1, 11, 13, 13, 13, 1, 17];
        let relations: Vec<Relation> = primes
            .into_iter()
            .enumerate()
            .map(|(index, prime)| distinct(index, prime))
            .collect();
        let mut tally = Tally::default();
        let mut previous = 0;
        for (index, relation) in relations.iter().enumerate() {
            tally.add(relation);
            assert!(tally.rows() >= previous);
            previous = tally.rows();
            assert_eq!(tally.rows(), rows(&relations[..=index]).len());
        }
    }

    /// Every split between prior and batch, in every completion order. The
    /// explicit star rows are an oracle independent of the batch counters.
    #[test]
    fn a_borrowed_prior_counts_the_same_union_in_every_order() {
        fn check_orders(order: &mut [usize], at: usize, relations: &[Relation]) {
            if at < order.len() {
                for next in at..order.len() {
                    order.swap(at, next);
                    check_orders(order, at + 1, relations);
                    order.swap(at, next);
                }
                return;
            }
            for split in 0..=relations.len() {
                let mut prior = Tally::default();
                for relation in &relations[..split] {
                    prior.add(relation);
                }
                let mut batch = prior.batch();
                let mut seen = vec![false; relations.len()];
                seen[..split].fill(true);
                let mut union = relations[..split].to_vec();
                assert_eq!(batch.rows(), rows(&union).len());
                for &index in order.iter() {
                    let before = batch.rows();
                    assert_eq!(batch.add(&relations[index]), !seen[index]);
                    if !seen[index] {
                        seen[index] = true;
                        union.push(relations[index].clone());
                    }
                    assert_eq!(batch.rows(), rows(&union).len());
                    assert!(batch.rows() >= before);
                    assert!(!batch.add(&relations[index]), "a repeated batch report");
                    assert_eq!(batch.rows(), rows(&union).len());
                }
            }
        }
        let relations: Vec<Relation> = [1, 101, 103, 101, 1, 103]
            .into_iter()
            .enumerate()
            .map(|(index, prime)| distinct(index, prime))
            .collect();
        check_orders(&mut [0, 1, 2, 3, 4, 5], 0, &relations);
    }

    #[test]
    fn a_pair_row_is_the_symmetric_difference_of_its_members() {
        let with = |negative, factors: Vec<(u32, u32)>| Relation {
            negative,
            factors,
            ..relation(101)
        };
        let relations = vec![
            with(true, vec![(0, 1), (2, 2), (3, 1), (7, 3)]),
            with(true, vec![(1, 1), (3, 1), (7, 2), (9, 1)]),
        ];
        let pair = Row {
            first: 0,
            second: Some(1),
        };
        assert_eq!(relations[0].odd_columns(), vec![0, 1, 4, 8]);
        assert_eq!(relations[1].odd_columns(), vec![0, 2, 4, 10]);
        assert_eq!(pair.odd_columns(&relations), vec![1, 2, 8, 10]);
    }

    #[test]
    fn expansion_cancels_a_partial_used_twice() {
        // Rows (1,4) and (1,6) share the first partial: together they are the
        // pair (4,6), the other edge of the triangle.
        let rows = vec![
            Row {
                first: 1,
                second: Some(4),
            },
            Row {
                first: 1,
                second: Some(6),
            },
            Row {
                first: 0,
                second: None,
            },
        ];
        assert_eq!(expand(&rows, &[0, 1]), vec![4, 6]);
        assert_eq!(expand(&rows, &[0, 1, 2]), vec![0, 4, 6]);
        assert_eq!(expand(&rows, &[2]), vec![0]);
    }
}
