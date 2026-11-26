//! What a GNFS relation is: both sides factored, and the matrix layout.
//!
//! [`Relation`], the special `q` it may carry, the parity row it becomes,
//! and [`Layout`], which assigns every part a matrix column. Nothing here
//! sieves or divides: candidates come from [`super::lattice_sieve`] and are
//! decided by [`super::confirmation`].

use super::factor_bases::{self, AlgebraicPrime, Bases, PREFIX_COLUMNS};

/// A pair whose two sides both factored over the bases.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Relation {
    /// The pair's `a`.
    pub a: i128,
    /// The pair's `b`. Always positive; `b = 0` carries no information and negative
    /// `b` duplicates positive `b` with `a` negated.
    pub b: i128,
    /// Whether `G(a, b)` was negative.
    pub rational_negative: bool,
    /// Whether `F(a, b)` was negative.
    pub norm_negative: bool,
    /// `(rational base index, exponent)`, ascending, exponents non-zero.
    pub rational: Vec<(u32, u32)>,
    /// `(algebraic base index, exponent)`, ascending, exponents non-zero.
    pub algebraic: Vec<(u32, u32)>,
    /// Primes above the rational bound left over after the base divided out.
    ///
    /// The large-prime variation: each such prime gets a matrix column, so a
    /// dependency must use it an even number of times. Relations whose large
    /// prime appears nowhere else are removed by
    /// [`rump::gf2::prune_singletons`] before the solver sees them.
    pub large_rationals: Vec<u64>,
    /// Leftover algebraic ideals above the base, a multiset of at most two.
    ///
    /// Ideals, not just primes: `p | F(a, b)` with `gcd(a, b) = 1` forces
    /// `(a : b) ≡ r (mod p)` for exactly one point `r` of `ℙ¹(𝔽_p)`, so the
    /// pair names it.
    ///
    /// Empty for a smooth norm; one entry for a single large prime; two for a
    /// split composite cofactor (Lenstra and Manasse, *Factoring with two
    /// large primes*, Math. Comp. 63 (1994)). Two equal entries are the square
    /// of one prime and set no column bit.
    pub large_algebraics: Vec<AlgebraicPrime>,
    /// The special `q` this relation came from, when the lattice sieve
    /// produced it.
    ///
    /// `q` lies above the algebraic base, so it never divides out over the
    /// base; the matrix carries it as a column of its own, which every
    /// relation from one lattice with `q` to an odd power enters.
    pub special_q: Option<SpecialQ>,
}

/// The special `q` a lattice relation came from.
///
/// The root is part of the identity. What divides `a − bα` is the prime ideal
/// `(q, r)`, and a cubic commonly has three roots modulo `q`, giving three
/// distinct ideals of the same norm. Keying the column by the prime alone
/// merges them, and dependencies then pair ideals whose product is not a
/// square, so no algebraic square root exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SpecialQ {
    /// The rational prime.
    pub prime: u64,
    /// The root of `f` modulo it that names the ideal.
    pub root: u64,
    /// Its multiplicity in the norm, which is the ideal's valuation.
    pub exponent: u32,
}

/// The values that occur an odd number of times, ascending: the parity of a
/// multiset, which is all a matrix column records.
fn odd_multiplicity<T: Ord + Copy>(values: impl IntoIterator<Item = T>) -> Vec<T> {
    let mut sorted: Vec<T> = values.into_iter().collect();
    sorted.sort_unstable();
    sorted
        .chunk_by(|x, y| x == y)
        .filter(|run| run.len() % 2 == 1)
        .map(|run| run[0])
        .collect()
}

impl Relation {
    /// The leftover rational primes carried to an odd power, ascending: the
    /// rational columns this relation sets beyond the base. Two equal
    /// leftovers are the square of one prime and set nothing.
    #[must_use]
    pub fn odd_large_rationals(&self) -> Vec<u64> {
        odd_multiplicity(self.large_rationals.iter().copied())
    }

    /// The leftover algebraic ideals carried to an odd power, ascending, as
    /// `(prime, root)`; the special `q` is not among them.
    #[must_use]
    pub fn odd_large_algebraics(&self) -> Vec<(u64, u64)> {
        odd_multiplicity(
            self.large_algebraics
                .iter()
                .map(|ideal| (ideal.prime, ideal.root)),
        )
    }

    /// Every ideal above the base carried to an odd power, ascending: the
    /// special `q` and the leftover ideals as one multiset, since one ideal
    /// is one column in either role.
    #[must_use]
    pub fn odd_ideals(&self) -> Vec<(u64, u64)> {
        let special = self
            .special_q
            .filter(|q| q.exponent % 2 == 1)
            .map(|q| (q.prime, q.root));
        let leftovers = self
            .large_algebraics
            .iter()
            .map(|ideal| (ideal.prime, ideal.root));
        odd_multiplicity(special.into_iter().chain(leftovers))
    }

    /// The exponent vector reduced modulo two: the columns of odd exponent,
    /// as sorted indices.
    ///
    /// Column layout: the two sign columns and the count column, then the
    /// rational primes, then the algebraic ideals, then the quadratic
    /// characters — and after all of those, the columns beyond the base that
    /// [`Layout`] lays out: one per ideal above the base, then one per
    /// leftover rational prime.
    #[must_use]
    pub fn parity_row(&self, bases: &Bases, layout: &Layout) -> Vec<u32> {
        // Checked in every build: nothing ties `layout` to `bases`, and a
        // mismatch would collide the columns beyond the base with the
        // character columns or write past the row. Equal widths do not
        // prove the layout was built from these bases, two bases of one
        // width partitioned otherwise passing it; the caller, which builds
        // the layout from the bases it passes, owns that.
        assert_eq!(
            layout.fixed,
            bases.columns(),
            "layout built against bases of another width"
        );
        let mut row = self.base_row(bases);
        layout.extend_beyond(&mut row, &self.odd_ideals(), &self.odd_large_rationals());
        sorted_row(row)
    }

    /// The columns within the bases this relation sets, in the order they
    /// are found: the signs, the count, the base primes of odd exponent and
    /// the characters. The columns beyond the base wait for a [`Layout`],
    /// and [`sorted_row`] finishes the row.
    fn base_row(&self, bases: &Bases) -> Vec<u32> {
        let columns = bases.columns();
        // Each factor entry and character sets at most one column; the
        // signs and count occupy at most PREFIX_COLUMNS more.
        let mut row: Vec<u32> = Vec::with_capacity(
            self.rational.len() + self.algebraic.len() + PREFIX_COLUMNS + bases.characters.len(),
        );
        let mut set = |column: usize| {
            assert!(
                column < columns,
                "column {column} beyond the bases' {columns}"
            );
            row.push(column as u32);
        };

        if self.rational_negative {
            set(0);
        }
        if self.norm_negative {
            set(1);
        }
        // Every relation counts one: a dependency must use an even number
        // of them. See [`PREFIX_COLUMNS`].
        set(2);
        let rational_base = PREFIX_COLUMNS;
        // Each index within its own base's section, not merely the width.
        for &(index, exponent) in &self.rational {
            assert!(
                (index as usize) < bases.rational.len(),
                "rational index {index} beyond the base"
            );
            if exponent % 2 == 1 {
                set(rational_base + index as usize);
            }
        }
        let algebraic_base = rational_base + bases.rational.len();
        for &(index, exponent) in &self.algebraic {
            assert!(
                (index as usize) < bases.algebraic.len(),
                "algebraic index {index} beyond the base"
            );
            if exponent % 2 == 1 {
                set(algebraic_base + index as usize);
            }
        }
        let character_base = algebraic_base + bases.algebraic.len();
        for (offset, character) in bases.characters.iter().enumerate() {
            if factor_bases::character_bit(*character, self.a, self.b) == 1 {
                set(character_base + offset);
            }
        }
        row
    }
}

/// `row` as the filter and solver take it: ascending column indices, none
/// repeated, so that a column set twice is set once.
fn sorted_row(mut row: Vec<u32>) -> Vec<u32> {
    row.sort_unstable();
    row.dedup();
    row
}

/// A relation placed for the matrix and nothing more: its pair, the
/// columns it sets within the bases, and the ideals and leftover primes it
/// carries beyond them, by name until a [`Layout`] gives them columns
/// ([`Placed::finish`]). Once the rows are built a run reads only the
/// pairs of its relations, for the dependencies and the hand-off, so a
/// gather holds these and not the parsed relations, and states its bytes
/// from a sample of them ([`Placed::bytes`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placed {
    /// The pair's `a`.
    pub a: i128,
    /// The pair's `b`.
    pub b: i128,
    /// The special `q` as `(prime, root)`, for the harvest's order and the
    /// highest `q` a harvest reaches.
    pub special_q: Option<(u64, u64)>,
    /// The columns within the bases, as [`Relation::base_row`] makes them;
    /// the whole row, sorted, once finished.
    row: Vec<u32>,
    /// Every ideal above the base as the relation carries it, the special
    /// `q` once a power: a multiset, whose parity the finished row sets as
    /// [`Relation::odd_ideals`] does, and whose distinct members the
    /// layout lays out as [`Layout::of`] does.
    ideals: Vec<(u64, u64)>,
    /// Every leftover rational prime, as carried.
    large_rationals: Vec<u64>,
}

impl Placed {
    /// `relation` placed against `bases`, which it is factored over.
    #[must_use]
    pub fn of(relation: Relation, bases: &Bases) -> Self {
        let row = relation.base_row(bases);
        let special = relation.special_q.map(|q| (q.prime, q.root));
        let ideals = relation
            .special_q
            .iter()
            .flat_map(|q| std::iter::repeat_n((q.prime, q.root), q.exponent as usize))
            .chain(
                relation
                    .large_algebraics
                    .iter()
                    .map(|ideal| (ideal.prime, ideal.root)),
            )
            .collect();
        Self {
            a: relation.a,
            b: relation.b,
            special_q: special,
            row,
            ideals,
            large_rationals: relation.large_rationals,
        }
    }

    /// The row finished under `layout`, built from these placed relations
    /// against the bases they were placed against: the columns beyond the
    /// base for the ideals and leftovers of odd multiplicity, and the row
    /// sorted. The names are dropped.
    pub fn finish(&mut self, layout: &Layout) {
        let ideals = odd_multiplicity(std::mem::take(&mut self.ideals));
        let large_rationals = odd_multiplicity(std::mem::take(&mut self.large_rationals));
        layout.extend_beyond(&mut self.row, &ideals, &large_rationals);
        self.row = sorted_row(std::mem::take(&mut self.row));
    }

    /// The finished row, the placed relation's pair being its `a` and `b`.
    #[must_use]
    pub fn into_row(self) -> Vec<u32> {
        self.row
    }

    /// The names beyond the base this carries, ideals and leftovers, which
    /// the layout sorts and makes distinct.
    #[must_use]
    pub fn names(&self) -> usize {
        self.ideals.len() + self.large_rationals.len()
    }

    /// The bytes this holds, in place and on the heap.
    #[must_use]
    pub fn bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.row.capacity() * std::mem::size_of::<u32>()
            + self.ideals.capacity() * std::mem::size_of::<(u64, u64)>()
            + self.large_rationals.capacity() * std::mem::size_of::<u64>()
    }
}

/// The column layout of the parity matrix.
///
/// The fixed columns come from the bases; after them sits one column per
/// distinct ideal above the base, then one per distinct leftover rational
/// prime. An ideal above the base is a special `q` or a leftover ideal, and
/// one ideal is one column in either role: `(q, r)` as the special `q` of
/// one relation and a leftover of another cancels like any other column.
/// None of these columns can be derived from the bases alone, and which are
/// used is known only once sieving has finished. Building the layout from
/// the relations keeps the width and bit positions in one place, so the
/// matrix builder and [`Relation::parity_row`] cannot disagree.
#[derive(Clone, Debug)]
pub struct Layout {
    /// Distinct ideals above the base as `(prime, root)`, ascending: every
    /// special `q` and every leftover ideal the relations carry. Each
    /// occupies one column at `fixed + index`. Keyed by the pair because the
    /// pair names the prime ideal; see [`SpecialQ`].
    ideals: Vec<(u64, u64)>,
    /// Distinct leftover rational primes, ascending, after the ideals.
    large_rationals: Vec<u64>,
    /// `bases.columns()`, the first column this type supplies.
    fixed: usize,
}

impl Layout {
    /// The layout for `relations` factored over `bases`, its ideals and its
    /// leftovers sorted on `workers`.
    #[must_use]
    pub fn of(bases: &Bases, relations: &[Relation], workers: crate::Parallelism) -> Self {
        Self::over(
            bases,
            relations,
            workers,
            |relation, ideals| {
                ideals.extend(relation.special_q.map(|q| (q.prime, q.root)));
                ideals.extend(
                    relation
                        .large_algebraics
                        .iter()
                        .map(|ideal| (ideal.prime, ideal.root)),
                );
            },
            |relation, primes| primes.extend_from_slice(&relation.large_rationals),
        )
    }

    /// The layout for relations placed against `bases`: the same layout
    /// [`Self::of`] gives the relations they were placed from.
    #[must_use]
    pub fn of_placed(bases: &Bases, placed: &[Placed], workers: crate::Parallelism) -> Self {
        Self::over(
            bases,
            placed,
            workers,
            |item, ideals| ideals.extend_from_slice(&item.ideals),
            |item, primes| primes.extend_from_slice(&item.large_rationals),
        )
    }

    /// The layout over `sources`, each naming its ideals above the base to
    /// `ideals_of` and its leftover rational primes to `rationals_of`.
    fn over<S: Sync>(
        bases: &Bases,
        sources: &[S],
        workers: crate::Parallelism,
        ideals_of: impl Fn(&S, &mut Vec<(u64, u64)>) + Sync,
        rationals_of: impl Fn(&S, &mut Vec<u64>) + Sync,
    ) -> Self {
        let ideals = workers.sorted_distinct(sources, ideals_of);
        let large_rationals = workers.sorted_distinct(sources, rationals_of);
        Self {
            ideals,
            large_rationals,
            fixed: bases.columns(),
        }
    }

    /// The columns beyond the base of `ideals` and `rationals`, each an
    /// ideal or a leftover this layout was built from, pushed onto `row`.
    fn extend_beyond(&self, row: &mut Vec<u32>, ideals: &[(u64, u64)], rationals: &[u64]) {
        let columns = self.width();
        // The filter and solver index columns in 32 bits; refuse a wider
        // matrix rather than wrap into a wrong one.
        assert!(
            u32::try_from(columns).is_ok(),
            "{columns} columns: the matrix is indexed in thirty-two bits"
        );
        for &(prime, root) in ideals {
            let column = self
                .ideal_column(prime, root)
                .expect("layout built from these relations knows every ideal");
            row.push(column as u32);
        }
        for &prime in rationals {
            let column = self
                .large_rational_column(prime)
                .expect("layout built from these relations knows every leftover");
            row.push(column as u32);
        }
    }

    /// The total number of columns.
    #[must_use]
    pub fn width(&self) -> usize {
        self.fixed + self.ideals.len() + self.large_rationals.len()
    }

    /// The column carrying the ideal `(prime, root)` above the base, whether
    /// it arrived as a special `q` or as a leftover.
    #[must_use]
    pub fn ideal_column(&self, prime: u64, root: u64) -> Option<usize> {
        self.ideals
            .binary_search(&(prime, root))
            .ok()
            .map(|index| self.fixed + index)
    }

    /// The column carrying a leftover rational prime.
    #[must_use]
    pub fn large_rational_column(&self, prime: u64) -> Option<usize> {
        self.large_rationals
            .binary_search(&prime)
            .ok()
            .map(|index| self.fixed + self.ideals.len() + index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gnfs::factor_bases;
    use crate::gnfs::lattice_sieve::sample_relations;
    use crate::gnfs::polynomial_selection::selected_pair as setup;

    #[test]
    #[should_panic(expected = "layout built against bases of another width")]
    fn a_layout_from_other_bases_is_refused() {
        // The guard must hold in release builds too.
        let setup = setup("7737210821380255499");
        let bases = factor_bases::build(&setup, 1_000, 1_000, 10, crate::Parallelism::Available);
        let relations = sample_relations(&setup, &bases, 8);
        assert!(!relations.is_empty());

        // Wider bases, so `columns()` differs and every offset moves.
        let wider = factor_bases::build(&setup, 2_000, 2_000, 16, crate::Parallelism::Available);
        assert_ne!(bases.columns(), wider.columns(), "the two must differ");
        let layout = Layout::of(&bases, &relations, crate::Parallelism::Available);
        let _ = relations[0].parity_row(&wider, &layout);
    }

    #[test]
    fn parity_rows_place_every_column_correctly() {
        let setup = setup("7737210821380255499");
        let bases = factor_bases::build(&setup, 1_000, 1_000, 10, crate::Parallelism::Available);
        let relations = sample_relations(&setup, &bases, 8);
        assert!(!relations.is_empty());
        let layout = Layout::of(&bases, &relations, crate::Parallelism::Available);

        let read =
            |row: &[u32], column: usize| u64::from(row.binary_search(&(column as u32)).is_ok());
        for relation in &relations {
            let row = relation.parity_row(&bases, &layout);
            assert_eq!(read(&row, 0), u64::from(relation.rational_negative));
            assert_eq!(read(&row, 1), u64::from(relation.norm_negative));
            assert_eq!(read(&row, 2), 1, "the count column is set on every row");
            for &(index, exponent) in &relation.rational {
                assert_eq!(read(&row, 3 + index as usize), u64::from(exponent % 2));
            }
            let algebraic_base = 3 + bases.rational.len();
            for &(index, exponent) in &relation.algebraic {
                assert_eq!(
                    read(&row, algebraic_base + index as usize),
                    u64::from(exponent % 2)
                );
            }
        }
    }

    #[test]
    fn the_row_never_writes_past_the_declared_width() {
        // `columns()` must count every column `parity_row` writes.
        let setup = setup("7737210821380255499");
        let bases = factor_bases::build(&setup, 500, 500, 5, crate::Parallelism::Available);
        let columns = bases.columns();

        assert_eq!(
            columns,
            3 + bases.rational.len() + bases.algebraic.len() + bases.characters.len(),
            "declared width does not match the layout"
        );

        let relations = sample_relations(&setup, &bases, 6);
        assert!(!relations.is_empty(), "no relations to check");
        let layout = Layout::of(&bases, &relations, crate::Parallelism::Available);
        assert_eq!(layout.width(), columns, "in-base q adds no columns");

        for relation in &relations {
            let row = relation.parity_row(&bases, &layout);
            assert!(
                row.windows(2).all(|pair| pair[0] < pair[1]),
                "a row is not strictly ascending"
            );
            if let Some(&top) = row.last() {
                assert!(
                    (top as usize) < columns,
                    "column {top} at or beyond the width {columns}"
                );
            }
        }
    }

    /// A placed relation finishes to the parity row of the relation it was
    /// placed from, under a layout equal to the relations' own; a special
    /// `q` to an even power sets no column in either, and has one.
    #[test]
    fn placed_relations_finish_to_their_parity_rows() {
        let setup = setup("7737210821380255499");
        let bases = factor_bases::build(&setup, 1_000, 1_000, 10, crate::Parallelism::Available);
        let mut relations = sample_relations(&setup, &bases, 8);
        assert!(!relations.is_empty());
        relations.push(Relation {
            a: 5,
            b: 2,
            rational_negative: false,
            norm_negative: true,
            rational: vec![(1, 2), (3, 1)],
            algebraic: vec![(2, 1)],
            large_rationals: vec![1_000_003, 1_000_003, 1_000_033],
            large_algebraics: vec![AlgebraicPrime {
                prime: 1_000_037,
                root: 11,
            }],
            special_q: Some(SpecialQ {
                prime: 1_000_039,
                root: 7,
                exponent: 2,
            }),
        });
        let layout = Layout::of(&bases, &relations, crate::Parallelism::Available);
        let mut placed: Vec<Placed> = relations
            .iter()
            .cloned()
            .map(|relation| Placed::of(relation, &bases))
            .collect();
        let placed_layout = Layout::of_placed(&bases, &placed, crate::Parallelism::Available);
        assert_eq!(
            (
                &placed_layout.ideals,
                &placed_layout.large_rationals,
                placed_layout.width()
            ),
            (&layout.ideals, &layout.large_rationals, layout.width())
        );
        assert!(
            layout.ideal_column(1_000_039, 7).is_some(),
            "a column, set by none"
        );
        for (item, relation) in placed.iter_mut().zip(&relations) {
            assert!(item.bytes() > std::mem::size_of::<Placed>());
            let (a, b) = (item.a, item.b);
            item.finish(&layout);
            let row = item.clone().into_row();
            assert_eq!((a, b), (relation.a, relation.b));
            assert_eq!(row, relation.parity_row(&bases, &layout));
            let even = layout.ideal_column(1_000_039, 7).unwrap() as u32;
            assert!(row.binary_search(&even).is_err(), "set by no row");
        }
    }
}
