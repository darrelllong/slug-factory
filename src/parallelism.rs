//! Worker ceilings for the factoring algorithms.
//!
//! Convenience entry points use [`Parallelism::Available`], which each sieve
//! can cap by input size. An explicit ceiling lets callers reserve CPUs.
//! Worker count affects batch widths and can affect measured plan selection.
//! Ordered result collection prevents thread completion order alone from
//! choosing the matrix.

use std::num::NonZeroUsize;

/// How many threads an algorithm may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Parallelism {
    /// Let the algorithm choose from the cores the machine reports.
    ///
    /// Each sieve may cap this by input size; [`Parallelism::Fixed`]
    /// bypasses that cap. The default.
    #[default]
    Available,
    /// At most this many.
    ///
    /// A ceiling, not a quota: a batch of three items runs at most three
    /// threads. The effective count also never exceeds the CPUs the operating
    /// system reports.
    Fixed(NonZeroUsize),
}

/// Values sampled a part when a sample sort's splitters are cut. A part's
/// share of the whole is its share of the sample, off by about one over the
/// square root of the values sampled a part when the sources' values are
/// alike in distribution and count: at 64, an eighth, so the largest of 256
/// parts is a few eighths over the mean. A heuristic, not a bound: a few
/// sources holding most of the values, or the sampled sources unlike the
/// rest, skew the parts as much as they are unlike.
const SAMPLES_PER_PART: usize = 64;

impl Parallelism {
    /// The ceiling on threads to spawn.
    ///
    /// Callers narrow it further to the work they have. See
    /// [`Parallelism::Fixed`].
    pub(crate) fn count(self) -> usize {
        let available = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        self.count_with_available(available)
    }

    /// Resolve the effective count against a supplied machine size.
    ///
    /// Separate from [`Self::count`] so tests need not depend on the host.
    fn count_with_available(self, available: usize) -> usize {
        match self {
            Self::Available => available,
            Self::Fixed(count) => count.get().min(available),
        }
    }

    /// Resolve [`Parallelism::Available`] to a fixed count no larger than
    /// `automatic_limit`; an explicit [`Parallelism::Fixed`] is unchanged.
    /// The count resolved is the whole attempt's ceiling: the quadratic
    /// sieve's filter and solver run under it as rump's budget, not under
    /// the thread's.
    pub(crate) fn resolve_available(self, automatic_limit: usize) -> Self {
        match self {
            Self::Available => {
                let count = self.count().min(automatic_limit.max(1));
                Self::Fixed(NonZeroUsize::new(count).expect("worker count is at least one"))
            }
            Self::Fixed(_) => self,
        }
    }

    /// Fans `map` out over `items` and gathers the results in input order:
    /// rump's [`map_ordered`](rump::parallelism::map_ordered) on this
    /// count, under this count as the budget, so what rump fans out inside
    /// `map` stays within it too. The result is identical to
    /// `items.iter().enumerate().map(..).collect()` whatever the schedule,
    /// provided `map` does not depend on shared mutable state; one worker,
    /// or fewer than two items, runs inline.
    pub(crate) fn map_ordered<T, R, F>(self, items: &[T], map: F) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T) -> R + Sync,
    {
        let count = self.count();
        rump::parallelism::with_budget(count, || rump::parallelism::map_ordered(items, count, map))
    }

    /// Runs `each` over every item of `items` in place, the items in runs
    /// of about equal length, one a worker on a scoped thread, with nested
    /// arithmetic kept on that worker; one worker, or fewer than two items,
    /// runs inline under a budget of one. `each` must not depend on the order
    /// the items are visited in, which is no order.
    pub(crate) fn for_each_mut<T, F>(self, items: &mut [T], each: F)
    where
        T: Send,
        F: Fn(&mut T) + Sync,
    {
        let count = self.count().min(items.len()).max(1);
        if count == 1 {
            rump::parallelism::with_budget(1, || items.iter_mut().for_each(&each));
            return;
        }
        let run = items.len().div_ceil(count);
        std::thread::scope(|scope| {
            for chunk in items.chunks_mut(run) {
                scope.spawn(|| {
                    rump::parallelism::with_budget(1, || chunk.iter_mut().for_each(&each))
                });
            }
        });
    }

    /// The values `make` gives each of `sources`, sorted and each once: a
    /// sample sort. Splitters are cut from the values of a sample of the
    /// sources; each worker deals the values of a run of sources into a
    /// bucket a part; each part's buckets are joined, sorted and made
    /// distinct on a worker, and the parts in turn are the whole. Equal
    /// values fall in one part, so no value is left twice.
    ///
    /// `make` must give a source the same values each time: it runs once on
    /// every source and once more on each sampled source, one in `stride`.
    /// Live at the peak are the dealt buckets, every value once, and the
    /// parts being joined, those values again: about two copies of the
    /// output; the sample is dropped once the splitters are cut, and the
    /// buckets before the parts are joined into one.
    pub(crate) fn sorted_distinct<S, T, F>(self, sources: &[S], make: F) -> Vec<T>
    where
        S: Sync,
        T: Ord + Copy + Send + Sync,
        F: Fn(&S, &mut Vec<T>) + Sync,
    {
        let parts = self.count();
        let stride = (sources.len() / (parts * SAMPLES_PER_PART)).max(1);
        let mut sample = Vec::new();
        for source in sources.iter().step_by(stride) {
            make(source, &mut sample);
        }
        sample.sort_unstable();
        sample.dedup();
        let splitters: Vec<T> = (1..parts)
            .filter_map(|k| sample.get(k * sample.len() / parts).copied())
            .collect();
        drop(sample);
        let runs: Vec<&[S]> = sources
            .chunks(sources.len().div_ceil(parts).max(1))
            .collect();
        let dealt: Vec<Vec<Vec<T>>> = self.map_ordered(&runs, |_, run| {
            let mut buckets: Vec<Vec<T>> = vec![Vec::new(); splitters.len() + 1];
            let mut values = Vec::new();
            for source in *run {
                values.clear();
                make(source, &mut values);
                for &value in &values {
                    buckets[splitters.partition_point(|splitter| *splitter <= value)].push(value);
                }
            }
            buckets
        });
        let mut by_part: Vec<Vec<Vec<T>>> = (0..=splitters.len())
            .map(|_| Vec::with_capacity(dealt.len()))
            .collect();
        for buckets in dealt {
            for (part, bucket) in buckets.into_iter().enumerate() {
                by_part[part].push(bucket);
            }
        }
        let sorted: Vec<Vec<T>> = self.map_ordered(&by_part, |_, pieces| {
            let mut part: Vec<T> = Vec::with_capacity(pieces.iter().map(Vec::len).sum());
            for piece in pieces {
                part.extend_from_slice(piece);
            }
            part.sort_unstable();
            part.dedup();
            part
        });
        drop(by_part);
        sorted.concat()
    }

    /// The first `Some` in input order that `find` makes of `items`, fanned
    /// out as [`Self::map_ordered`] does.
    ///
    /// `find` is handed a question, "has an earlier item found something?".
    /// Once the answer is yes its own result cannot be the one returned, and
    /// it may stop and return `None`. An item is not started once an earlier
    /// one has found. Items before the earliest find run to their end, so the
    /// answer is the serial search's whatever the schedule. Every item's
    /// result is kept and ordered as [`Self::map_ordered`] keeps them, `None`
    /// for the stopped ones: `O(items)` of them until the first is taken.
    pub(crate) fn find_ordered<T, R, F>(self, items: &[T], find: F) -> Option<R>
    where
        T: Sync,
        R: Send,
        F: Fn(&T, &dyn Fn() -> bool) -> Option<R> + Sync,
    {
        use std::sync::atomic::{AtomicUsize, Ordering};
        // The least index to have found; `usize::MAX` while none has.
        let earliest = AtomicUsize::new(usize::MAX);
        self.map_ordered(items, |index, item| {
            let beaten = || earliest.load(Ordering::Relaxed) < index;
            if beaten() {
                return None;
            }
            let found = find(item, &beaten);
            if found.is_some() {
                earliest.fetch_min(index, Ordering::Relaxed);
            }
            found
        })
        .into_iter()
        .flatten()
        .next()
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn the_sample_sort_is_the_sort_at_any_worker_count() {
        // A linear congruential walk on Knuth's MMIX multiplier: values with
        // many repeats and sources of several values, reproducibly.
        let mut state: u64 = 1;
        let mut walk = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state >> 33
        };
        let sources: Vec<Vec<u64>> = (0..5_000)
            .map(|_| (0..walk() % 4).map(|_| walk() % 3_000).collect())
            .collect();
        let mut expected: Vec<u64> = sources.iter().flatten().copied().collect();
        assert!(expected.len() > 5_000, "{} values", expected.len());
        assert!(
            sources.iter().filter(|source| source.len() > 1).count() > 1_000,
            "sources of several values"
        );
        expected.sort_unstable();
        expected.dedup();
        assert!(expected.len() > 1_000, "{} distinct", expected.len());
        for workers in [1, 2, 3, 8, 64, 300] {
            let workers = fixed(workers);
            let sorted = workers.sorted_distinct(&sources, |source, values| {
                values.extend_from_slice(source);
            });
            assert_eq!(sorted, expected, "{workers:?}");
        }
        let none: Vec<Vec<u64>> = Vec::new();
        assert!(Parallelism::Available
            .sorted_distinct(&none, |source, values| values.extend_from_slice(source))
            .is_empty());
        // One source holding nearly everything: the parts are skewed, the
        // sort is the sort.
        let mut skewed: Vec<Vec<u64>> = (0..2_000).map(|_| vec![walk() % 100]).collect();
        skewed[1_000] = (0..20_000).map(|_| walk() % 50_000).collect();
        let mut expected: Vec<u64> = skewed.iter().flatten().copied().collect();
        expected.sort_unstable();
        expected.dedup();
        for workers in [1, 3, 64] {
            let workers = fixed(workers);
            let sorted = workers.sorted_distinct(&skewed, |source, values| {
                values.extend_from_slice(source);
            });
            assert_eq!(sorted, expected, "{workers:?}");
        }
    }

    use super::*;

    /// A fixed count.
    fn fixed(count: usize) -> Parallelism {
        Parallelism::Fixed(NonZeroUsize::new(count).expect("count is not zero"))
    }

    #[test]
    fn map_ordered_is_the_identity_over_map_whatever_the_worker_count() {
        // Identical to the serial map at one worker (inline), a few, and more
        // workers than items.
        let items: Vec<u64> = (0..97).map(|v| v * v + 1).collect();
        let serial: Vec<u64> = items.iter().map(|v| v.wrapping_mul(2654435761)).collect();
        for workers in [1usize, 2, 3, 12, 200] {
            let parallelism = fixed(workers);
            let mapped = parallelism.map_ordered(&items, |_, v| v.wrapping_mul(2654435761));
            assert_eq!(mapped, serial, "workers = {workers}");
        }
    }

    #[test]
    fn map_ordered_hands_each_index_exactly_once() {
        // No index skipped and none mapped twice, counted by side effect.
        use std::sync::atomic::{AtomicUsize, Ordering};
        let items: Vec<usize> = (0..500).collect();
        let calls: Vec<AtomicUsize> = (0..items.len()).map(|_| AtomicUsize::new(0)).collect();
        let parallelism = fixed(8);
        let echoed = parallelism.map_ordered(&items, |index, &item| {
            calls[index].fetch_add(1, Ordering::Relaxed);
            item
        });
        assert_eq!(echoed, items);
        for (index, count) in calls.iter().enumerate() {
            assert_eq!(count.load(Ordering::Relaxed), 1, "index {index}");
        }
    }

    #[test]
    fn for_each_mut_visits_every_item_once_whatever_the_worker_count() {
        for count in [1usize, 2, 3, 7, 64] {
            let workers = fixed(count);
            for length in [0usize, 1, 2, 5, 100] {
                let mut items: Vec<usize> = (0..length).collect();
                let budget = rump::parallelism::budget();
                workers.for_each_mut(&mut items, |item| {
                    assert_eq!(rump::parallelism::budget(), 1);
                    *item = *item * 2 + 1;
                });
                assert_eq!(rump::parallelism::budget(), budget);
                assert!(items
                    .iter()
                    .enumerate()
                    .all(|(index, &item)| item == index * 2 + 1));
            }
        }
    }

    #[test]
    fn map_ordered_on_empty_and_single_item_lists() {
        let parallelism = fixed(4);
        let empty: Vec<i32> = parallelism.map_ordered(&[], |_, v: &i32| *v);
        assert!(empty.is_empty());
        assert_eq!(parallelism.map_ordered(&[7], |_, v| v + 1), vec![8]);
    }

    #[test]
    fn find_ordered_returns_the_serial_search_whatever_the_worker_count() {
        // Finds at 5, 9 and 40: the answer is the one at 5.
        let items: Vec<usize> = (0..64).collect();
        for workers in [1usize, 2, 8, 200] {
            let found = fixed(workers).find_ordered(&items, |&item, _| {
                [5, 9, 40].contains(&item).then_some(item * 10)
            });
            assert_eq!(found, Some(50), "workers = {workers}");
        }
        let none: Option<usize> = fixed(8).find_ordered(&items, |_, _| None);
        assert_eq!(none, None);
    }

    #[test]
    fn find_ordered_calls_off_the_items_after_a_find() {
        // Item 2 finds at once. Every later item waits to be told so, and
        // the search ends only if each is; the earlier ones are never told.
        let items: Vec<usize> = (0..8).collect();
        let found = fixed(8).find_ordered(&items, |&item, beaten| match item {
            2 => Some(item),
            0 | 1 => {
                assert!(!beaten(), "item {item} precedes the find");
                None
            }
            _ => {
                while !beaten() {
                    std::thread::yield_now();
                }
                None
            }
        });
        assert_eq!(found, Some(2));
    }

    #[test]
    fn find_ordered_starts_nothing_after_a_find_on_one_worker() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let items: Vec<usize> = (0..8).collect();
        let started = AtomicUsize::new(0);
        let found = fixed(1).find_ordered(&items, |&item, _| {
            started.fetch_add(1, Ordering::Relaxed);
            (item == 2).then_some(item)
        });
        assert_eq!(found, Some(2));
        assert_eq!(started.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn a_fixed_count_is_honoured() {
        assert_eq!(fixed(7).count_with_available(12), 7);
        assert_eq!(fixed(1).count_with_available(12), 1);
    }

    #[test]
    fn a_fixed_count_never_exceeds_the_machine() {
        assert_eq!(fixed(200).count_with_available(8), 8);
        assert_eq!(Parallelism::Available.count_with_available(8), 8);
        assert_eq!(
            fixed(usize::MAX).count_with_available(usize::MAX),
            usize::MAX
        );
    }

    #[test]
    fn the_default_is_at_least_one() {
        assert_eq!(Parallelism::default(), Parallelism::Available);
        assert!(Parallelism::Available.count() >= 1);
    }

    #[test]
    fn only_available_is_narrowed_by_an_automatic_profile() {
        assert_eq!(Parallelism::Available.resolve_available(1).count(), 1);
        assert_eq!(fixed(7).resolve_available(1).count_with_available(12), 7);
    }
}
