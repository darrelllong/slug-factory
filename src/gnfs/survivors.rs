//! Which relations of a harvest can be rows of its matrix: those left when
//! every relation holding a column no other holds is taken away, and again
//! until none is.
//!
//! A relation whose column no other relation sets is in no dependency, and
//! with it gone its other columns are lighter by one, so the removal runs to
//! a fixed point. What is left does not depend on the order of removal.
//!
//! Only the columns beyond the factor bases are looked at: the special
//! `q` where it is above the base, and the leftover primes and ideals. They
//! are where the singletons are, each a prime of a window of hundreds of
//! millions that few relations share, and a relation has at most five of
//! them: one special `q` and two leftovers a side. A column of the bases is
//! left to the exact filter that follows.
//!
//! A column left out is left out of every relation: that is what makes
//! leaving it out safe. Over the columns that remain each weight is the
//! true one, so a relation removed here holds a column no other relation
//! still kept holds, and the exact rule removes it too. The survivors
//! therefore contain every relation the exact filter keeps, and the filter
//! that follows on their whole rows is the exact one; what the columns left
//! out cost is the relations it then removes, those alone in a column of
//! the bases and what falls with them. A column left out of one relation
//! and counted in another would break this, the other seeming alone in it;
//! so a column a relation has no room for is left out of all
//! ([`Sparse::of`]).
//!
//! With no explicitly omitted columns, surplus relations are removed here
//! too, before any is placed
//! ([`Survivors::without_cliques`]). Two relations that alone share a
//! column go together or not at all, and Cavallar removes whole groups so
//! bound, the heaviest first, each costing one unit of the surplus
//! (*Strategies in filtering in the number field sieve*, ANTS-IV, 2000).
//! The columns that bind are columns beyond the bases, so the groups are
//! found on the same columns, by rump's filter. Removing a relation cannot
//! make a wrong dependency, a dependency of the relations kept being one of
//! them all. The surplus calculation uses the represented column names and
//! allows every column of the bases to be live. Explicitly omitted columns
//! invalidate that count, so their singleton survivors all pass to the full
//! filter. Undetected name collisions remain a separate limitation.
//!
//! This is the first pass of a gather. A relation is kept as its pair's
//! fingerprint and these columns ([`Sparse`]), where its row placed for the
//! matrix holds every column it sets, and only the survivors are placed.

use super::harvest::{self, Harvested, Order};
use super::relation::Relation;
use crate::Parallelism;
use rump::gf2::{filter_floor, filter_merge, SparseMatrix};

/// A [`Sparse`] holds at most five columns: one special `q` and two
/// leftovers a side, which is every column beyond the bases that a relation
/// of this crate has. A relation read with more keeps those of the largest
/// primes, and the rest are left out of every relation.
const COLUMNS_MOST: usize = 5;

/// The value in a place of a [`Sparse`] that holds no column. A column
/// whose name equals it is passed over in every relation alike, so it is a
/// column left out.
const NONE: u64 = u64::MAX;

/// A relation as the first pass keeps it: its pair's fingerprint and its
/// columns beyond the bases, each by a name that is equal for equal
/// columns. It is 48 bytes.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sparse {
    /// The pair's fingerprint, the harvest's key for it.
    pub(super) key: u64,
    /// The columns' names from the front, and [`NONE`] in the places after
    /// them. Once [`survivors`] has numbered the names, their numbers.
    columns: [u64; COLUMNS_MOST],
}

const _: () = assert!(std::mem::size_of::<Sparse>() == 48);

/// A column's name: the kind of column and what tells it from the others of
/// its kind, mixed to a word. Two columns of one name are taken for one,
/// which can only keep a relation the exact rule would remove.
fn name(kind: u64, first: u64, second: u64) -> u64 {
    // SplitMix64's finalizer (Steele, Lea and Flood, OOPSLA 2014).
    fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    [kind, first, second]
        .into_iter()
        .fold(0x9e37_79b9_7f4a_7c15, |hash, word| mix(hash ^ word))
}

/// The first pass keeps no order: every relation ranks alike, and the
/// reader's sort leaves them as they came.
impl Harvested for Sparse {
    fn order(&self) -> Order {
        (None, 0, 0)
    }
}

impl Sparse {
    /// `relation` with its columns beyond the bases: the ideals of odd
    /// multiplicity, the special `q` among them, and the leftover rational
    /// primes of odd multiplicity. Its key is its pair's
    /// [`harvest::fingerprint`], the reader's own key for its line, a
    /// relation's pair being its line's.
    ///
    /// The names of the columns it has no room for are added to
    /// `left_out`, for [`survivors`] to leave out of every relation.
    pub(super) fn of(relation: &Relation, left_out: &mut Vec<u64>) -> Self {
        let ideals = relation
            .odd_ideals()
            .into_iter()
            .map(|(prime, root)| (prime, name(0, prime, root)));
        let rationals = relation
            .odd_large_rationals()
            .into_iter()
            .map(|prime| (prime, name(1, prime, 0)));
        let mut columns: Vec<(u64, u64)> = ideals.chain(rationals).collect();
        // Omit the reserved name before selecting the dense prefix;
        // packing it would hide unrelated names after it.
        columns.retain(|&(_, column)| {
            if column == NONE {
                left_out.push(column);
                false
            } else {
                true
            }
        });
        if columns.len() > COLUMNS_MOST {
            columns.sort_unstable_by(|x, y| y.cmp(x));
            left_out.extend(columns.drain(COLUMNS_MOST..).map(|(_, name)| name));
        }
        let mut held = [NONE; COLUMNS_MOST];
        for (place, &(_, name)) in held.iter_mut().zip(&columns) {
            *place = name;
        }
        Self {
            key: harvest::fingerprint(relation.a, relation.b),
            columns: held,
        }
    }

    /// The columns held, as names, or as numbers once [`survivors`] has
    /// numbered them.
    fn columns(&self) -> impl Iterator<Item = u64> + '_ {
        self.columns
            .iter()
            .copied()
            .take_while(|&column| column != NONE)
    }
}

/// The relations of `sparse` that survive the removal of singletons, no
/// column named in `left_out` being looked at.
///
/// The names are numbered by their place among the distinct names, sorted.
/// Each column has its weight, counted in a byte that stays at 255 once it
/// reaches it, and the exclusive-or of the places of the relations that
/// hold it, which is the one relation's place when the weight is one. A
/// column at 255 is not followed down, in any relation, and a column left
/// out is given that weight. The relations alone in a column are taken off
/// a stack one at a time: each is removed, its place taken out of its
/// columns, and any column that leaves at weight one puts its last holder
/// on the stack. Every relation is removed at most once and its columns
/// touched then, so the work is in proportion to the columns held and not
/// to the rounds a removal takes to run its course.
///
/// # Panics
///
/// Panics if there are more than `u32::MAX` relations, a place being 32
/// bits here.
#[must_use]
pub(super) fn survivors(
    mut sparse: Vec<Sparse>,
    left_out: &[u64],
    workers: Parallelism,
) -> Survivors {
    assert!(
        u32::try_from(sparse.len()).is_ok(),
        "a relation's place is 32 bits"
    );
    let names: Vec<u64> = workers.sorted_distinct(&sparse, |relation, names| {
        names.extend(relation.columns());
    });
    workers.for_each_mut(&mut sparse, |relation| {
        for column in relation.columns.iter_mut().take_while(|c| **c != NONE) {
            *column = names
                .binary_search(column)
                .expect("every name was among the names sorted") as u64;
        }
    });
    let mut weights = vec![0u8; names.len()];
    let mut out: Vec<u64> = Vec::new();
    for name in left_out {
        if let Ok(column) = names.binary_search(name) {
            weights[column] = u8::MAX;
            out.push(column as u64);
        }
    }
    out.sort_unstable();
    out.dedup();
    let mut holders = vec![0u32; names.len()];
    drop(names);
    for (place, relation) in sparse.iter().enumerate() {
        for column in relation.columns() {
            let weight = &mut weights[column as usize];
            *weight = weight.saturating_add(1);
            holders[column as usize] ^= place as u32;
        }
    }
    let mut alone: Vec<u32> = weights
        .iter()
        .zip(&holders)
        .filter(|(&weight, _)| weight == 1)
        .map(|(_, &holder)| holder)
        .collect();
    let mut kept = vec![true; sparse.len()];
    while let Some(place) = alone.pop() {
        if !std::mem::take(&mut kept[place as usize]) {
            continue;
        }
        for column in sparse[place as usize].columns() {
            let weight = &mut weights[column as usize];
            if *weight == u8::MAX {
                continue;
            }
            *weight -= 1;
            holders[column as usize] ^= place;
            if *weight == 1 {
                alone.push(holders[column as usize]);
            }
        }
    }
    // The columns some survivor still holds, numbered in order; a column
    // left out is no column of the matrix either.
    let mut number = holders;
    let mut columns = 0u32;
    for (column, &weight) in weights.iter().enumerate() {
        if weight > 0 && out.binary_search(&(column as u64)).is_err() {
            // `u32::MAX` is the missing-column sentinel below, so a real
            // column must never take it. The row count is asserted 32-bit
            // above, but columns are not bounded by it: with up to five a
            // relation and each kept one held at least twice, columns can
            // reach 5/2 the rows. Refuse past the sentinel rather than wrap.
            assert!(
                columns != u32::MAX,
                "a survivor's column reached u32::MAX: the matrix is indexed in thirty-two bits"
            );
            number[column] = columns;
            columns += 1;
        } else {
            number[column] = u32::MAX;
        }
    }
    drop(weights);
    // The survivors in the order of their fingerprints, whatever order the
    // reader kept them in: the clique removal chooses among equals by a
    // row's place, and the reader's order follows its parts and so its
    // threads.
    let mut ordered: Vec<(u64, Vec<u32>)> = sparse
        .iter()
        .zip(&kept)
        .filter(|(_, &kept)| kept)
        .map(|(relation, _)| {
            let mut row: Vec<u32> = relation
                .columns()
                .map(|column| number[column as usize])
                .filter(|&column| column != u32::MAX)
                .collect();
            row.sort_unstable();
            row.dedup();
            (relation.key, row)
        })
        .collect();
    drop(sparse);
    ordered.sort_unstable_by_key(|&(key, _)| key);
    let (mut keys, mut rows, mut free) = (Vec::new(), Vec::new(), Vec::new());
    for (key, row) in ordered {
        if row.is_empty() {
            free.push(key);
        } else {
            keys.push(key);
            rows.push(row);
        }
    }
    keys.extend(free);
    Survivors {
        keys,
        bound: SparseMatrix::new(columns as usize, rows),
        omitted: !left_out.is_empty(),
    }
}

/// What the removal of singletons leaves of a harvest.
pub(super) struct Survivors {
    /// The survivors' fingerprints: first those of the matrix's rows, in
    /// the rows' order, then those of the survivors that hold no column
    /// beyond the bases.
    keys: Vec<u64>,
    /// The survivors that hold a column beyond the bases, a row each, over
    /// the columns still held.
    bound: SparseMatrix,
    /// Some columns were explicitly omitted, so this projection cannot
    /// establish how much surplus the full matrix has.
    omitted: bool,
}

impl Survivors {
    /// How many relations survive.
    pub(super) fn len(&self) -> usize {
        self.keys.len()
    }

    /// The fingerprints of the survivors, ascending.
    #[cfg(test)]
    #[must_use]
    pub(super) fn into_keys(mut self) -> Vec<u64> {
        self.keys.sort_unstable();
        self.keys
    }

    /// The surplus the survivors that hold a column are to be brought down
    /// to, for a matrix that needs `needed` rows beyond its columns beyond
    /// the bases: the survivors that hold no such column count toward the
    /// need and are none of the matrix here.
    fn surplus(&self, needed: usize) -> usize {
        needed.saturating_sub(self.keys.len() - self.bound.rows().len())
    }

    /// The conservative filtering allowance for [`Self::without_cliques`]
    /// on `threads` threads, beside the survivors' keys; `None` where it
    /// passes `u64`. The same where columns were omitted and no clique is
    /// removed: the caller resizes its charge while `bound` is live.
    #[must_use]
    pub(super) fn clique_bytes(&self, needed: usize, threads: usize) -> Option<u64> {
        filter_floor(&self.bound, 1, self.surplus(needed), threads)
    }

    /// The fingerprints, ascending, of the survivors left when whole
    /// cliques are removed, heaviest first, until the survivors are
    /// `needed` more than their columns beyond the bases, or none is left
    /// to remove. `needed` is the columns of the bases and the excess the
    /// matrix keeps. That excess argument requires distinct names for the
    /// full set of beyond-base columns. If any were explicitly
    /// omitted, keep every singleton survivor for the full-row filter.
    /// A survivor with no represented column is never removed here.
    #[must_use]
    pub(super) fn without_cliques(self, needed: usize) -> Vec<u64> {
        if self.omitted {
            let mut keys = self.keys;
            drop(self.bound);
            keys.sort_unstable();
            return keys;
        }
        let surplus = self.surplus(needed);
        let rows = self.bound.rows().len();
        let reduced = filter_merge(self.bound, 1, surplus);
        let mut keys: Vec<u64> = (0..reduced.rows().len())
            .map(|row| self.keys[reduced.composition(row)[0]])
            .chain(self.keys[rows..].iter().copied())
            .collect();
        keys.sort_unstable();
        keys
    }
}

/// The bytes [`survivors`] holds at its peak over `relations` relations,
/// beside the relations themselves. That is their names twice over while
/// they are sorted, as the sample sort holds them, at most
/// [`COLUMNS_MOST`] names a relation. What it holds after the sort, five
/// bytes a name and five a relation, is less.
#[must_use]
pub(super) fn sorting_bytes(relations: usize) -> u64 {
    (relations as u64) * (2 * COLUMNS_MOST * std::mem::size_of::<u64>()) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sparse(key: u64, columns: &[u64]) -> Sparse {
        let mut held = [NONE; COLUMNS_MOST];
        held[..columns.len()].copy_from_slice(columns);
        Sparse { key, columns: held }
    }

    /// The exact rule over the same columns, by counting afresh each round.
    fn peeled(rows: &[(u64, Vec<u64>)]) -> Vec<u64> {
        let mut rows: Vec<(u64, Vec<u64>)> = rows.to_vec();
        loop {
            let mut weight = std::collections::HashMap::new();
            for (_, columns) in &rows {
                for &column in columns {
                    *weight.entry(column).or_insert(0usize) += 1;
                }
            }
            let before = rows.len();
            rows.retain(|(_, columns)| columns.iter().all(|column| weight[column] != 1));
            if rows.len() == before {
                break;
            }
        }
        let mut keys: Vec<u64> = rows.into_iter().map(|(key, _)| key).collect();
        keys.sort_unstable();
        keys
    }

    /// A valid imported relation can name the reserved hash and another column.
    #[test]
    fn a_reserved_name_does_not_hide_later_columns() {
        use super::super::{factor_bases, polynomial_pair::PolynomialPair, relation_io};
        use rump::polynomial::PolyZ;
        use rump::{BigInt, BigUint};

        let prime = 18_446_744_073_709_551_557u64;
        let root = 8_509_686_818_662_583_631u64;
        let rational = 7_919u64;
        assert!(rump::number_theory::is_prime_u64(prime));
        assert!(root < prime);
        assert_eq!(name(0, prime, root), NONE);
        let r = BigUint::from_u64(root);
        let p = BigUint::from_u64(prime);
        // f=(x-r)^2+p, g=x-(r-7919), n=f(r-7919)=p+7919^2.
        let f = PolyZ::new(vec![
            BigInt::from_biguint(r.square().add(&p)),
            BigInt::from_biguint(r.mul(&BigUint::from_u64(2))).negated(),
            BigInt::one(),
        ]);
        let g = PolyZ::new(vec![
            BigInt::from_biguint(r.sub(&BigUint::from_u64(rational))).negated(),
            BigInt::one(),
        ]);
        let n = p.add(&BigUint::from_u64(rational).square());
        let pair = PolynomialPair::new(f, g, &n, Some(1.0)).expect("a certified pair");
        let workers = Parallelism::Fixed(std::num::NonZeroUsize::new(1).unwrap());
        let bases = factor_bases::build(&pair, 8, 8, 0, workers);
        let line = format!("{root},1:{rational}:{prime}/{root}:");
        let relation = relation_io::from_line(&line, &bases, &pair)
            .expect("the norms, primes and ideal are checked by the actual reader");
        let mut left_out = Vec::new();
        let sparse = Sparse::of(&relation, &mut left_out);
        assert_eq!(left_out, [NONE], "record the omitted constraint");
        let expected = vec![name(1, rational, 0)];
        let held: Vec<u64> = sparse.columns().collect();
        assert_eq!(held, expected, "only the reserved name may be omitted");

        // Column-only fixtures exercise the filter through the constructor;
        // their modified factors are not claimed to match the same norms.
        let column_row = |key: u64, keep_ideal: bool, rationals: &[u64]| {
            let mut fixture = relation.clone();
            if !keep_ideal {
                fixture.large_algebraics.clear();
            }
            fixture.large_rationals = rationals.to_vec();
            let mut omitted = Vec::new();
            let mut row = Sparse::of(&fixture, &mut omitted);
            assert_eq!(omitted, if keep_ideal { vec![NONE] } else { vec![] });
            row.key = key;
            row
        };
        let rows = vec![
            column_row(1, true, &[rational]),
            column_row(2, true, &[]),
            column_row(3, false, &[rational]),
        ];
        assert_eq!(survivors(rows, &[NONE], workers).into_keys(), [1, 2, 3]);

        // The reserved name must not consume one of the five live slots.
        let rationals = [7_919, 7_927, 7_933, 7_937, 7_949];
        let packed = column_row(4, true, &rationals);
        let mut held: Vec<_> = packed.columns().collect();
        let mut expected: Vec<_> = rationals.iter().map(|&p| name(1, p, 0)).collect();
        held.sort_unstable();
        expected.sort_unstable();
        assert_eq!(held, expected);
    }

    /// A chain falls from its loose end to the last link, a cycle stands,
    /// and a relation with no column stands.
    #[test]
    fn removal_runs_to_the_fixed_point() {
        let rows = vec![
            (1, vec![10]),
            (2, vec![10, 11]),
            (3, vec![11, 12]),
            (4, vec![20, 21]),
            (5, vec![21, 22]),
            (6, vec![22, 20]),
            (7, vec![]),
        ];
        let given: Vec<Sparse> = rows.iter().map(|(key, c)| sparse(*key, c)).collect();
        let kept = survivors(given.clone(), &[], Parallelism::Available).into_keys();
        assert_eq!(kept, [4, 5, 6, 7]);
        assert_eq!(kept, peeled(&rows));
        // With the chain's first column left out the relation that holds
        // only it stands; the rest still falls, from the other end.
        let kept = survivors(given, &[10], Parallelism::Available).into_keys();
        assert_eq!(kept, [1, 4, 5, 6, 7]);
    }

    /// Over pseudorandom rows of one to four columns drawn from a few
    /// hundred, the survivors are the exact rule's at any worker count.
    #[test]
    fn the_survivors_are_the_exact_rules() {
        let mut state = 0x5eed_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state >> 33
        };
        for columns in [40, 300, 2_000] {
            let rows: Vec<(u64, Vec<u64>)> = (0..600)
                .map(|key| {
                    let count = 1 + next() % 4;
                    let mut row: Vec<u64> = (0..count).map(|_| next() % columns).collect();
                    row.sort_unstable();
                    row.dedup();
                    (key, row)
                })
                .collect();
            let given: Vec<Sparse> = rows.iter().map(|(key, c)| sparse(*key, c)).collect();
            let expected = peeled(&rows);
            for count in [1, 3] {
                let workers = Parallelism::Fixed(std::num::NonZeroUsize::new(count).unwrap());
                assert_eq!(
                    survivors(given.clone(), &[], workers).into_keys(),
                    expected,
                    "{columns} columns"
                );
            }
        }
    }

    /// A sparse relation holds its columns beyond the bases of odd
    /// multiplicity and no others: a leftover squared and a special `q`
    /// squared set nothing, a base prime is not looked at, and of more
    /// columns than it holds those of the largest primes stay, the rest
    /// named to be left out of every relation.
    #[test]
    fn a_sparse_relation_is_its_odd_columns_beyond_the_bases() {
        use super::super::factor_bases::AlgebraicPrime;
        use super::super::relation::SpecialQ;
        let ideal = |prime, root| AlgebraicPrime { prime, root };
        let relation = Relation {
            a: 5,
            b: 3,
            rational_negative: false,
            norm_negative: true,
            rational: vec![(1, 1), (40, 3)],
            algebraic: vec![(0, 1)],
            large_rationals: vec![7_919, 10_007, 10_007],
            large_algebraics: vec![ideal(10_009, 4), ideal(10_009, 5)],
            special_q: Some(SpecialQ {
                prime: 10_037,
                root: 9,
                exponent: 2,
            }),
        };
        let sorted = |mut names: Vec<u64>| {
            names.sort_unstable();
            names
        };
        let mut left_out = Vec::new();
        let sparse = Sparse::of(&relation, &mut left_out);
        assert!(left_out.is_empty());
        assert_eq!(sparse.key, harvest::fingerprint(5, 3));
        // The leftover met once and the two ideals over one prime.
        assert_eq!(
            sorted(sparse.columns().collect()),
            sorted(vec![
                name(1, 7_919, 0),
                name(0, 10_009, 4),
                name(0, 10_009, 5)
            ])
        );
        // The special q to an odd power is a column; met again as a
        // leftover it is to an even power, and none.
        let odd = Relation {
            special_q: Some(SpecialQ {
                prime: 10_037,
                root: 9,
                exponent: 1,
            }),
            ..relation.clone()
        };
        let q = name(0, 10_037, 9);
        assert!(Sparse::of(&odd, &mut left_out).columns().any(|c| c == q));
        let met = Relation {
            large_algebraics: vec![ideal(10_037, 9)],
            ..odd
        };
        assert!(Sparse::of(&met, &mut left_out).columns().all(|c| c != q));
        assert!(left_out.is_empty());
        // Eight leftovers: the five largest are kept, and the three
        // smallest are named to be left out of every relation.
        let many = Relation {
            large_rationals: (0..8).map(|k| 10_000 + 2 * k + 1).collect(),
            large_algebraics: Vec::new(),
            special_q: None,
            ..relation
        };
        assert_eq!(
            sorted(Sparse::of(&many, &mut left_out).columns().collect()),
            sorted((3..8).map(|k| name(1, 10_000 + 2 * k + 1, 0)).collect())
        );
        assert_eq!(
            sorted(left_out),
            sorted((0..3).map(|k| name(1, 10_000 + 2 * k + 1, 0)).collect())
        );
    }

    /// Three relations bound in a chain through columns two of them hold
    /// are one clique, the heaviest, and go together when one unit of
    /// surplus is to go; the relations left keep the excess asked. A
    /// relation with no column counts toward the need and stays.
    #[test]
    fn the_heaviest_clique_goes_whole() {
        // Columns 1 and 2 bind relations 1, 2 and 3; 10, 11 and 12 are
        // held by three or four relations and bind none.
        let rows: Vec<(u64, Vec<u64>)> = vec![
            (1, vec![1, 10]),
            (2, vec![1, 2]),
            (3, vec![2, 10]),
            (4, vec![10, 11]),
            (5, vec![10, 11]),
            (6, vec![11, 12]),
            (7, vec![11, 12]),
            (8, vec![12]),
            (9, vec![]),
        ];
        let given = || -> Vec<Sparse> { rows.iter().map(|(key, c)| sparse(*key, c)).collect() };
        let all = survivors(given(), &[], Parallelism::Available);
        assert_eq!(all.len(), 9);
        // Nine relations over five columns: four beyond their columns. To
        // keep three the clique goes, two of its columns with it, and six
        // relations are left over three columns.
        assert_eq!(all.without_cliques(3), [4, 5, 6, 7, 8, 9]);
        // To keep four, or more than there are, nothing goes.
        for needed in [4, 40] {
            let all = survivors(given(), &[], Parallelism::Available);
            assert_eq!(all.without_cliques(needed), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
        }
    }

    /// What the clique removal leaves does not depend on the order the
    /// relations are given in. Forty pairs of relations, each pair a
    /// clique of the same weight, are more than are needed, and which
    /// pairs go is the same with the relations reversed and interleaved.
    #[test]
    fn the_cliques_removed_do_not_depend_on_the_relations_order() {
        // Pair `k` is relations `2k` and `2k + 1`, bound by column `k`;
        // every relation also holds column 1 000, which binds none.
        let rows: Vec<(u64, Vec<u64>)> =
            (0..80u64).map(|key| (key, vec![key / 2, 1_000])).collect();
        let of = |rows: &[(u64, Vec<u64>)]| -> Vec<u64> {
            let given: Vec<Sparse> = rows.iter().map(|(key, c)| sparse(*key, c)).collect();
            survivors(given, &[], Parallelism::Available).without_cliques(20)
        };
        let forwards = of(&rows);
        assert!(forwards.len() < rows.len() && forwards.len() >= 20 + 11);
        let reversed: Vec<_> = rows.iter().rev().cloned().collect();
        assert_eq!(of(&reversed), forwards);
        let interleaved: Vec<_> = (0..80)
            .map(|index| rows[(index * 37) % 80].clone())
            .collect();
        assert_eq!(of(&interleaved), forwards);
    }

    /// A column heavier than a byte counts is never followed down, so its
    /// relations stand though all but one of them fall away otherwise.
    #[test]
    fn a_column_past_the_count_keeps_its_relations() {
        let mut rows: Vec<Sparse> = (0..300).map(|key| sparse(key, &[7, 1_000 + key])).collect();
        rows.push(sparse(300, &[7]));
        // Each of the first three hundred has a column of its own and
        // falls; the last has only the heavy column, which stays at its
        // ceiling, and stands.
        assert_eq!(
            survivors(rows, &[], Parallelism::Available).into_keys(),
            [300]
        );
    }

    /// Synthetic parity rows, not a complete GNFS harvest. Globally omitted
    /// columns are safe for peeling but cannot be treated as absent constraints
    /// when counting the surplus available for clique removal.
    #[test]
    fn omitted_columns_must_not_inflate_clique_surplus() {
        let needed = super::super::attempt::KEPT_EXCESS;
        // These four row types span rank three; each occurs at least 32 times.
        let patterns = [vec![0u32], vec![0, 1], vec![0, 2], vec![0, 1, 2]];
        let full: Vec<(u64, Vec<u32>)> = (0..needed + 3)
            .map(|index| (index as u64 + 1, patterns[index % patterns.len()].clone()))
            .collect();
        let nullity = |keys: &[u64]| {
            let rows = full
                .iter()
                .filter(|(key, _)| keys.binary_search(key).is_ok())
                .map(|(_, row)| row.clone())
                .collect();
            let matrix = SparseMatrix::new(3, rows);
            rump::gf2::dense_null_space(&matrix.packed_rows(), 3).len()
        };
        let all_keys: Vec<_> = full.iter().map(|(key, _)| *key).collect();
        assert_eq!(nullity(&all_keys), needed);
        let sparse = full
            .iter()
            .map(|(key, row)| {
                let mut columns = [NONE; COLUMNS_MOST];
                for (place, &column) in columns.iter_mut().zip(row) {
                    *place = u64::from(column);
                }
                Sparse { key: *key, columns }
            })
            .collect();
        let workers = Parallelism::Fixed(std::num::NonZeroUsize::new(1).unwrap());
        let projected = survivors(sparse, &[1, 2], workers);
        assert_eq!(projected.len(), all_keys.len(), "peeling is conservative");
        let kept = projected.without_cliques(needed);
        let remaining = nullity(&kept);
        assert!(
            remaining >= needed,
            "omitted constraints cannot be spent as removable surplus"
        );
    }
}
