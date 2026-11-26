//! The store's allowance (RUN-PROTOCOL.md, section 6): what is held
//! plus what is admitted and not finished never exceeds it, each byte
//! charged once.

/// The store's allowance divided between results (`R` held under cap `B`)
/// and the rest (`O` under `G`); an admitted payload counts as held from
/// its admission, the temporary it lands in becoming the file by rename.
/// The counts are the run's (`state/fold.rs`), which alone moves them; this
/// is the admission over them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Space {
    /// Bytes of results held and admitted, `R`.
    pub results: u64,
    /// Bytes of everything else held and admitted, `O`.
    pub other: u64,
    /// The cap on results, `B`.
    pub results_cap: u64,
    /// The cap on the rest, `G`.
    pub other_cap: u64,
}

/// Why an operator's cap is refused.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CapError(pub String);

impl std::fmt::Display for CapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CapError {}

impl Space {
    /// The caps from what is held and the free space the file system
    /// reports: the headroom is the free space less a tenth, divided seven
    /// to one between results and the rest, the share one whole run showed
    /// and a heuristic for others; the rest's
    /// share is rounded up, so a headroom too small to divide still admits
    /// the journal's lines. What is held and free share one store, so the
    /// free space counted is at most what fits beside what is held in the
    /// allowance's `u64`.
    #[must_use]
    pub fn from_held(results: u64, other: u64, free: u64) -> Self {
        let free = free.min(u64::MAX - results.saturating_add(other));
        let headroom = free - free / 10;
        let rest = headroom.div_ceil(8);
        Self {
            results,
            other,
            results_cap: results + (headroom - rest),
            other_cap: other + rest,
        }
    }

    /// The operator's caps over the division, each refused below what is
    /// held or where the two together pass the allowance.
    ///
    /// # Errors
    ///
    /// A cap below what is held, or the two caps above `U + F`.
    pub fn with_caps(
        self,
        results_cap: Option<u64>,
        other_cap: Option<u64>,
    ) -> Result<Self, CapError> {
        let allowance = self.allowance();
        let wanted = Self {
            results_cap: results_cap.unwrap_or(self.results_cap),
            other_cap: other_cap.unwrap_or(self.other_cap),
            ..self
        };
        if wanted.results_cap < self.results {
            return Err(CapError(format!(
                "B {} is below the {} bytes of results held",
                wanted.results_cap, self.results
            )));
        }
        if wanted.other_cap < self.other {
            return Err(CapError(format!(
                "G {} is below the {} bytes held beside the results",
                wanted.other_cap, self.other
            )));
        }
        if !fits(&[wanted.results_cap, wanted.other_cap], allowance) {
            return Err(CapError(format!(
                "B {} and G {} pass the allowance of {allowance} bytes",
                wanted.results_cap, wanted.other_cap
            )));
        }
        Ok(wanted)
    }

    /// `U + F`: the bytes the store may hold at most, past `u64` as much
    /// as `u64` holds, so caps that pass it are refused by [`Self::with_caps`].
    #[must_use]
    pub fn allowance(&self) -> u64 {
        self.results_cap.saturating_add(self.other_cap)
    }

    /// Whether a result of `bytes` passes both checks, with `pending` the
    /// estimates of the intervals assigned and not yet taken.
    #[must_use]
    pub fn admits_result(&self, bytes: u64, pending: u64) -> bool {
        fits(&[self.results, pending, bytes], self.results_cap) && self.admits(bytes)
    }

    /// Whether `bytes` of anything pass the whole allowance.
    #[must_use]
    pub fn admits(&self, bytes: u64) -> bool {
        fits(&[self.results, self.other, bytes], self.allowance())
    }
}

/// Whether `parts` sum to at most `cap`; a sum past `u64` does not.
pub(super) fn fits(parts: &[u64], cap: u64) -> bool {
    parts
        .iter()
        .try_fold(0u64, |sum, part| sum.checked_add(*part))
        .is_some_and(|sum| sum <= cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_division_keeps_what_is_held_and_splits_the_headroom_seven_to_one() {
        // 900 of results, nothing else, 50 free.
        let space = Space::from_held(900, 0, 50);
        assert_eq!((space.results_cap, space.other_cap), (939, 6));
        assert!(space.admits_result(36, 0));
        assert!(!space.admits_result(40, 0));
        // No free space at all: what is held is the cap, the journal's
        // bytes admitted by nothing.
        let full = Space::from_held(10, 2, 0);
        assert_eq!((full.results_cap, full.other_cap), (10, 2));
        assert!(!full.admits(1));
    }

    #[test]
    fn both_checks_hold() {
        // R 60, O 90, B 100, G 50; a result of 20 passes the first check
        // and fails the second.
        let space = Space {
            results: 60,
            other: 90,
            results_cap: 100,
            other_cap: 50,
        };
        assert!(space.results + 20 <= space.results_cap);
        assert!(!space.admits_result(20, 0));
        // Pending estimates count toward the first check only.
        let roomy = Space { other: 0, ..space };
        assert!(roomy.admits_result(20, 20));
        assert!(!roomy.admits_result(20, 21));
    }

    #[test]
    fn caps_fit_the_allowance() {
        let space = Space::from_held(900, 10, 100);
        assert_eq!(space.allowance(), 1000);
        assert!(space.with_caps(Some(899), None).is_err());
        assert!(space.with_caps(None, Some(9)).is_err());
        assert!(space.with_caps(Some(990), Some(11)).is_err());
        let set = space
            .with_caps(Some(950), Some(20))
            .expect("within the allowance");
        assert_eq!((set.results_cap, set.other_cap), (950, 20));
        assert_eq!(space.with_caps(None, None), Ok(space));
    }

    #[test]
    fn the_arithmetic_is_exact_at_the_end_of_u64() {
        let small = Space::from_held(0, 0, 100);
        assert!(small.with_caps(Some(u64::MAX), Some(1)).is_err());
        assert!(small.with_caps(Some(u64::MAX), Some(0)).is_err());
        let held = Space::from_held(u64::MAX, 0, 0);
        assert!(held.with_caps(Some(u64::MAX), Some(1)).is_err());
        assert!(!small.admits(u64::MAX));
        assert!(!small.admits_result(1, u64::MAX));

        let huge = Space::from_held(0, 0, u64::MAX);
        let allowance = huge.allowance();
        assert!(allowance < u64::MAX);
        assert!(huge.admits(allowance));
        assert!(!huge.admits(allowance + 1));
        assert!(huge.with_caps(Some(u64::MAX), None).is_err());

        // A claim of more than a `u64` held admits nothing and does not trap.
        let full = Space::from_held(u64::MAX, 1, u64::MAX);
        assert_eq!(full.allowance(), u64::MAX);
        assert!(!full.admits(1));
    }
}
