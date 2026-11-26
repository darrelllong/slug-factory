//! The run's memory allowance: one number the ledger owns for the process,
//! against which a
//! stage's stated peak is charged from its admission until its holders
//! drop, each byte once. Nothing the system reports later credits a live
//! holder, since an allocation is not resident until it is touched; the
//! allowance is revised downward only, to what is charged plus what the
//! system then reports available: at each reservation where the allowance
//! is the system's figure, since what the stages before it hold unstated
//! is in that figure and in nothing else, and never where it is an
//! expert's.
//!
//! The allowance is an expert's `--memory`, or else the system's available
//! memory read once at the start: `MemAvailable` of `/proc/meminfo` on
//! Linux, the kernel's own estimate of what can be allocated without
//! swapping; on macOS the free and inactive pages of `vm_stat`, which is
//! proposed and not verified against a touched allocation. Where neither
//! can be read there is no allowance, and a stage runs unadmitted and
//! says so.

use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

/// The ledger: the allowance and what is charged against it.
#[derive(Debug)]
pub struct Memory {
    /// `(allowance, charged)`, one value under one lock, so that a
    /// reservation's check and its charge are one step.
    state: Mutex<(u64, u64)>,
    /// Whether the allowance is the system's figure, lowered at each
    /// reservation to what is charged plus what the system reports then;
    /// an expert's figure stands.
    revised: bool,
}

/// A charge against the ledger, released when it drops: a holder's
/// lifetime and its charge are one when the holder carries this.
#[derive(Debug)]
pub struct Reservation {
    memory: Arc<Memory>,
    bytes: u64,
}

/// A reservation that does not fit: what was asked, what is charged, and
/// the allowance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refused {
    /// The bytes asked for.
    pub needed: u64,
    /// The bytes charged already.
    pub charged: u64,
    /// The allowance.
    pub allowance: u64,
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} bytes of memory needed with {} charged of an allowance of {}",
            self.needed, self.charged, self.allowance
        )
    }
}

impl std::error::Error for Refused {}

/// Two ledgers are equal in their allowance and their charge.
impl PartialEq for Memory {
    fn eq(&self, other: &Self) -> bool {
        self.standing() == other.standing()
    }
}

impl Memory {
    /// A ledger with `allowance` bytes, an expert's figure, which stands.
    #[must_use]
    pub fn of(allowance: u64) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new((allowance, 0)),
            revised: false,
        })
    }

    /// A ledger with `allowance` bytes as the system's figure, lowered at
    /// each reservation to what is charged plus what the system reports
    /// then.
    #[must_use]
    pub fn revised(allowance: u64) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new((allowance, 0)),
            revised: true,
        })
    }

    /// The allowance and the bytes charged now.
    #[must_use]
    pub fn standing(&self) -> (u64, u64) {
        *self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `bytes` charged, or refused where they would pass the allowance
    /// beside what is charged.
    ///
    /// # Errors
    ///
    /// [`Refused`] with the three figures.
    pub fn reserve(self: &Arc<Self>, bytes: u64) -> Result<Reservation, Refused> {
        // The system's figure, read before the lock is taken.
        let available = if self.revised {
            Self::available()
        } else {
            None
        };
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(available) = available {
            state.0 = state.0.min(state.1.saturating_add(available));
        }
        let (allowance, charged) = *state;
        match charged.checked_add(bytes) {
            Some(total) if total <= allowance => {
                state.1 = total;
                Ok(Reservation {
                    memory: Arc::clone(self),
                    bytes,
                })
            }
            _ => Err(Refused {
                needed: bytes,
                charged,
                allowance,
            }),
        }
    }

    /// All the allowance leaves beside what is charged, reserved as one
    /// step where that is at least `floor`, the revision of a system's
    /// figure included; refused with the floor as the need where it is
    /// less. What is left is read and charged under one lock, since a
    /// system's allowance read and then reserved can fall between.
    ///
    /// # Errors
    ///
    /// [`Refused`] with the floor as the need.
    pub fn reserve_rest(self: &Arc<Self>, floor: u64) -> Result<Reservation, Refused> {
        let available = if self.revised {
            Self::available()
        } else {
            None
        };
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(available) = available {
            state.0 = state.0.min(state.1.saturating_add(available));
        }
        let (allowance, charged) = *state;
        let left = allowance.saturating_sub(charged);
        if left < floor {
            return Err(Refused {
                needed: floor,
                charged,
                allowance,
            });
        }
        state.1 = allowance;
        Ok(Reservation {
            memory: Arc::clone(self),
            bytes: left,
        })
    }

    /// The system's available memory, in bytes, read now; `None` where
    /// this system does not say.
    #[must_use]
    pub fn available() -> Option<u64> {
        if cfg!(target_os = "linux") {
            let text = std::fs::read_to_string("/proc/meminfo").ok()?;
            return parse_meminfo(&text);
        }
        if cfg!(target_os = "macos") {
            let output = std::process::Command::new("vm_stat").output().ok()?;
            if !output.status.success() {
                return None;
            }
            return parse_vm_stat(&String::from_utf8_lossy(&output.stdout));
        }
        None
    }
}

impl Reservation {
    /// The bytes this charges.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Grow this charge to `bytes`, reserving only the increase. A refusal
    /// leaves this reservation unchanged; asking for fewer bytes does nothing.
    ///
    /// # Errors
    ///
    /// [`Refused`] describes the additional bytes and the ledger at refusal.
    pub(crate) fn grow_to(&mut self, bytes: u64) -> Result<(), Refused> {
        if bytes > self.bytes {
            let mut added = self.memory.reserve(bytes - self.bytes)?;
            self.bytes = bytes;
            // Transfer the added charge without releasing it on drop.
            added.bytes = 0;
        }
        Ok(())
    }

    /// The charge lowered to `bytes`, where that is less: a stage that
    /// took room for its work keeps what its result holds.
    pub fn shrink_to(&mut self, bytes: u64) {
        if bytes >= self.bytes {
            return;
        }
        let mut state = self
            .memory
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.1 = state.1.saturating_sub(self.bytes - bytes);
        self.bytes = bytes;
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut state = self
            .memory
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.1 = state.1.saturating_sub(self.bytes);
    }
}

/// `MemAvailable` of `/proc/meminfo`, in bytes: the line `MemAvailable:
/// N kB`.
fn parse_meminfo(text: &str) -> Option<u64> {
    let line = text
        .lines()
        .find(|line| line.starts_with("MemAvailable:"))?;
    let kilobytes: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kilobytes.checked_mul(1024)
}

/// The free and inactive pages of `vm_stat`, in bytes: the page size from
/// its first line, `Mach Virtual Memory Statistics: (page size of N
/// bytes)`, and the counts of `Pages free:` and `Pages inactive:`.
fn parse_vm_stat(text: &str) -> Option<u64> {
    let page: u64 = text
        .lines()
        .next()?
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let count = |name: &str| -> Option<u64> {
        let line = text.lines().find(|line| line.starts_with(name))?;
        line.rsplit(':')
            .next()?
            .trim()
            .trim_end_matches('.')
            .parse()
            .ok()
    };
    let pages = count("Pages free:")?.checked_add(count("Pages inactive:")?)?;
    pages.checked_mul(page)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reservation is charged until it drops, two that pass the
    /// allowance are not both admitted, and the refusal says the three
    /// figures.
    #[test]
    fn reservations_are_charged_until_they_drop() {
        let memory = Memory::of(100);
        let first = memory.reserve(60).expect("fits");
        assert_eq!(memory.standing(), (100, 60));
        let refused = memory.reserve(50).expect_err("passes");
        assert_eq!(
            refused,
            Refused {
                needed: 50,
                charged: 60,
                allowance: 100
            }
        );
        assert_eq!(
            refused.to_string(),
            "50 bytes of memory needed with 60 charged of an allowance of 100"
        );
        let second = memory.reserve(40).expect("fits exactly");
        assert_eq!(memory.standing(), (100, 100));
        drop(first);
        assert_eq!(memory.standing(), (100, 40));
        drop(second);
        assert_eq!(memory.standing(), (100, 0));
        assert!(memory.reserve(u64::MAX).is_err());
        let mut whole = memory.reserve(100).expect("all of it");
        whole.shrink_to(150);
        assert_eq!(memory.standing(), (100, 100), "never grown");
        whole.shrink_to(30);
        assert_eq!((whole.bytes(), memory.standing()), (30, (100, 30)));
        drop(whole);
        assert_eq!(memory.standing(), (100, 0));
        let third = memory.reserve(30).expect("fits");
        let rest = memory.reserve_rest(70).expect("exactly what is left");
        assert_eq!((rest.bytes(), memory.standing()), (70, (100, 100)));
        drop(rest);
        assert_eq!(
            memory.reserve_rest(71).expect_err("more than is left"),
            Refused {
                needed: 71,
                charged: 30,
                allowance: 100
            }
        );
        drop(third);
    }

    #[test]
    fn growing_a_reservation_preserves_the_old_charge_on_refusal() {
        let memory = Memory::of(100);
        let other = memory.reserve(20).expect("another holder");
        let mut held = memory.reserve(30).expect("initial payload");
        held.grow_to(80).expect("only the increase is charged");
        assert_eq!((held.bytes(), memory.standing()), (80, (100, 100)));
        assert_eq!(
            held.grow_to(81).expect_err("one byte too many"),
            Refused {
                needed: 1,
                charged: 100,
                allowance: 100
            }
        );
        assert_eq!((held.bytes(), memory.standing()), (80, (100, 100)));
        held.grow_to(1).expect("never shrinks");
        assert_eq!(held.bytes(), 80);
        held.shrink_to(40);
        assert_eq!(memory.standing(), (100, 60));
        drop(held);
        assert_eq!(memory.standing(), (100, 20));
        drop(other);
        assert_eq!(memory.standing(), (100, 0));
    }

    #[test]
    fn the_systems_figures_are_read_from_their_texts() {
        let meminfo = "MemTotal:       16000000 kB\nMemFree:         1000000 kB\nMemAvailable:    8000000 kB\n";
        assert_eq!(parse_meminfo(meminfo), Some(8_000_000 * 1024));
        assert_eq!(parse_meminfo("MemTotal: 1 kB\n"), None);
        let vm_stat = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                               10000.\nPages active:                            200000.\nPages inactive:                           50000.\n";
        assert_eq!(parse_vm_stat(vm_stat), Some(60_000 * 16384));
        assert_eq!(parse_vm_stat("nothing"), None);
    }

    /// A ledger of the system's figure lowers its allowance at each
    /// reservation to what the system reports then, so a reservation
    /// beyond the machine is refused whatever the figure it began with;
    /// an expert's stands.
    #[test]
    fn the_systems_allowance_is_revised_at_each_reservation() {
        let system = Memory::revised(u64::MAX);
        let expert = Memory::of(u64::MAX);
        let held = system.reserve(1).expect("a byte fits");
        if cfg!(any(target_os = "linux", target_os = "macos")) {
            assert!(system.standing().0 < u64::MAX, "lowered to the machine");
            assert!(system.reserve(u64::MAX / 2).is_err());
        }
        assert!(expert.reserve(u64::MAX / 2).is_ok());
        drop(held);
    }

    /// On this machine the system says something, or says nothing where
    /// it has no way to.
    #[test]
    fn the_system_is_asked_once() {
        let available = Memory::available();
        if cfg!(any(target_os = "linux", target_os = "macos")) {
            assert!(available.is_some_and(|bytes| bytes > 0));
        } else {
            assert!(available.is_none());
        }
    }
}
