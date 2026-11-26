//! A count, kept as relations arrive, of the relations that would survive
//! singleton removal and of the columns beyond the base they would leave.

use super::super::relation::Relation;

/// A column beyond the base, as the singleton count names it.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Column {
    Ideal(u64, u64),
    Rational(u64),
}

/// Singleton removal over the relations so far: how many survive, and how
/// many columns beyond the base are still present among them.
///
/// A column carried by exactly one live relation cannot be cancelled, so
/// that relation is dead, and its other columns may then be singletons in
/// turn; the removal iterates to a fixed point, as Cavallar's filtering
/// does (*Strategies in filtering in the number field sieve*, ANTS-IV,
/// LNCS 1838, 2000, 209–231). Base columns are not counted: every base
/// prime is expected in many relations and the matrix carries all of
/// them regardless.
///
/// The columns are the parity row's own: a leftover or special `q` to an
/// even power is no incidence, and one ideal is one column whether it
/// arrives as a special `q` or a leftover. The removal runs from a work
/// list, so each incidence is visited a bounded number of times.
///
/// Kept across a harvest's batches: the relations only grow, so each
/// relation's columns are named once, as it arrives, and only the removal
/// runs over the whole harvest.
pub(super) struct SingletonCount {
    /// Each column's index.
    ids: std::collections::HashMap<Column, usize>,
    /// Each column's carriers, by relation index.
    carriers: Vec<Vec<usize>>,
    /// Each relation's columns, by column index.
    rows: Vec<Vec<usize>>,
    /// Whether each relation survives the removal.
    live: Vec<bool>,
    /// Each column's live carriers.
    live_carriers: Vec<usize>,
    /// Live relations.
    survivors: usize,
    /// Columns with a live carrier.
    live_columns: usize,
    /// The extension in which each column's carriers were last scanned.
    scanned: Vec<u64>,
    /// Extensions so far.
    generation: u64,
    /// Carrier entries scanned for reachability, for the tests' work bound.
    #[cfg(test)]
    pub(super) visits: usize,
}

impl SingletonCount {
    /// The count the matrix sees: special `q` and leftovers as one column per
    /// ideal.
    pub(super) fn matrix() -> Self {
        Self {
            ids: std::collections::HashMap::new(),
            carriers: Vec::new(),
            rows: Vec::new(),
            live: Vec::new(),
            live_carriers: Vec::new(),
            survivors: 0,
            live_columns: 0,
            scanned: Vec::new(),
            generation: 0,
            #[cfg(test)]
            visits: 0,
        }
    }

    /// Takes in the relations of `harvest` past those already taken in: the
    /// harvest is the one taken in before, grown at its end.
    ///
    /// The surviving set is the largest in which every column has two live
    /// carriers, and adding relations only enlarges it. A relation outside it
    /// can join only if one of its columns gains a carrier, so only dead
    /// relations reachable from the new ones through shared columns are
    /// reconsidered: all of those are made live, and the removal runs over
    /// them alone. A relation that survived before keeps at least the
    /// carriers it had, so it is never removed again.
    ///
    /// The work of one extension: each column reached is scanned once, its
    /// carriers visited, and each relation reconsidered has its columns'
    /// carrier counts read and, in the removal, its columns peeled; a
    /// component dead across many extensions may be reached again by each,
    /// so no bound linear in the harvest holds over a sequence of
    /// extensions, only over one. The tests' counter counts carrier visits
    /// in the reachability pass alone.
    pub(super) fn extend(&mut self, harvest: &[Relation]) {
        let start = self.rows.len();
        for relation in &harvest[start..] {
            let index = self.rows.len();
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
                let id = *self.ids.entry(column).or_insert_with(|| {
                    self.carriers.push(Vec::new());
                    self.live_carriers.push(0);
                    self.scanned.push(0);
                    self.carriers.len() - 1
                });
                self.carriers[id].push(index);
                row.push(id);
            }
            self.rows.push(row);
            self.live.push(false);
        }

        // The new relations and every dead relation reachable from them. Each
        // column's carriers are scanned once per extension. A dead relation
        // with a column no other relation carries cannot rejoin, and is not
        // reconsidered: if a new relation shared that column, the scan from
        // the new relation would see two carriers.
        self.generation += 1;
        let mut reconsidered: Vec<usize> = (start..self.rows.len()).collect();
        let mut seen: std::collections::HashSet<usize> = reconsidered.iter().copied().collect();
        let mut next = 0;
        while next < reconsidered.len() {
            let index = reconsidered[next];
            next += 1;
            for &id in &self.rows[index] {
                if self.scanned[id] == self.generation {
                    continue;
                }
                self.scanned[id] = self.generation;
                for &carrier in &self.carriers[id] {
                    #[cfg(test)]
                    {
                        self.visits += 1;
                    }
                    if self.live[carrier] || seen.contains(&carrier) {
                        continue;
                    }
                    if self.rows[carrier]
                        .iter()
                        .any(|&other| self.carriers[other].len() < 2)
                    {
                        continue;
                    }
                    seen.insert(carrier);
                    reconsidered.push(carrier);
                }
            }
        }
        for &index in &reconsidered {
            self.live[index] = true;
            self.survivors += 1;
            for &id in &self.rows[index] {
                if self.live_carriers[id] == 0 {
                    self.live_columns += 1;
                }
                self.live_carriers[id] += 1;
            }
        }

        let mut doomed: Vec<usize> = reconsidered
            .into_iter()
            .filter(|&index| {
                self.rows[index]
                    .iter()
                    .any(|&id| self.live_carriers[id] < 2)
            })
            .collect();
        while let Some(index) = doomed.pop() {
            if !self.live[index] {
                continue;
            }
            self.live[index] = false;
            self.survivors -= 1;
            for &id in &self.rows[index] {
                self.live_carriers[id] -= 1;
                match self.live_carriers[id] {
                    0 => self.live_columns -= 1,
                    1 => {
                        if let Some(&last) = self.carriers[id]
                            .iter()
                            .find(|&&carrier| self.live[carrier])
                        {
                            doomed.push(last);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// How many relations taken in survive the removal, and how many columns
    /// beyond the base are live among them.
    pub(super) fn count(&self) -> (usize, usize) {
        (self.survivors, self.live_columns)
    }
}
