//! A run as a fold (RUN-PROTOCOL.md, section 3): [`Run`] is what the journal's
//! lines come to under [`Run::apply`], [`Live`] what is true only while the
//! process lives, and [`Turn::next`] the one thing to do next, a function of
//! the two. Nothing here touches a store or a session, so that a resume is
//! the same fold as the run it follows, and what failed is done again by
//! being what is next: nothing is owed anywhere else.
//!
//! The three are the modules `fold`, `live` and `turn`. What they share is
//! here: the run's phase, an attempt's record and its fate, the operator's
//! options, and the constants of the protocol.

use super::record::{Attempt, Ending, Header, Job};
use crate::gnfs::config::CONFIG;

mod fold;
mod live;
mod turn;

pub use fold::{Cost, Rejected, Run};
pub use live::{Host, Live, Offer};
pub use turn::{stranded, Action, Turn};

/// The ranges a run is divided into, at the least: the configuration's
/// `run.ranges`, under the name callers know.
pub const RANGES: u64 = CONFIG.run.ranges;

/// The ranges a host sieves of a run, at the least: the configuration's
/// `run.ranges_a_host`, under the name callers know.
pub const RANGES_A_HOST: u64 = CONFIG.run.ranges_a_host;

/// How many times one job may be lost before it is held for the operator:
/// the configuration's `run.losses_allowed`, under the name callers know.
pub const LOSSES_ALLOWED: usize = CONFIG.run.losses_allowed;

/// The directory under a run's holding the outputs, each by its attempt.
pub const OUTPUTS: &str = "outputs";

/// The file of a result under its output's directory.
pub const RESULT: &str = "out.rel";

/// What the operator sets at start or resume.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Options {
    /// The width of the first intervals, or 0 for a span across the hosts
    /// of a quarter of the first `q`.
    pub width: u64,
    /// Relations before the first forecast is worth running.
    pub first_ask: u64,
    /// The operator's `B`, if set.
    pub results_cap: Option<u64>,
    /// The operator's `G`, if set.
    pub other_cap: Option<u64>,
    /// The largest leading coefficient searched, the whole range the
    /// slices divide.
    pub leading: u64,
    /// The sieve ranges a host has in hand at the most:
    /// `CONFIG.run.ranges_in_hand` in a run, one in the tests that are of
    /// one job a host.
    pub in_hand: u64,
}

/// Where a run is.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub enum Phase {
    /// Search slices, then the race, until a plan.
    #[default]
    Planning,
    /// Ranges and forecasts.
    Sieving,
    /// The forecast `forecast` said enough: its gather.
    Gathering {
        /// The forecast's attempt.
        forecast: Attempt,
    },
    /// The matrix of attempt `matrix` solved in stages, the sequences to
    /// `target` terms, 0 for the stage's own first length.
    Solving {
        /// The gather's attempt.
        matrix: Attempt,
        /// The terms.
        target: u64,
    },
    /// The lanes over the dependencies in attempt `batch`.
    Rooting {
        /// The attempt.
        batch: Attempt,
    },
    /// The factors.
    Answered(String),
    /// Stopped by the operator. Nothing follows it, and nothing resumes it.
    Aborted,
}

/// What became of an attempt.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Fate {
    /// Sent to its host.
    Assigned,
    /// Its take is committed and its rename not known done.
    Taking,
    /// Its output is in the store.
    Kept,
    /// Its output was kept and is gone, its record standing.
    Retired,
    /// Ended without a kept output.
    Ended(Ending),
    /// Its session ended and the next offered nothing of it.
    Lost,
    /// Its host was given up, on the operator's word, with nothing of it
    /// there; its grant is released on that word.
    Abandoned,
}

/// One attempt.
#[derive(Clone, PartialEq, Debug)]
pub struct Record {
    /// The job.
    pub job: Job,
    /// Where it was sent.
    pub host: String,
    /// The bytes its output was given.
    pub room: u64,
    /// What became of it.
    pub fate: Fate,
    /// Its kept output's bytes.
    pub bytes: u64,
    /// User seconds it cost, where that is known.
    pub seconds: f64,
    /// Its kept output's lines: see [`Header::lines`].
    pub lines: u64,
}

/// The directory of attempt `k`'s output, from the run's directory.
#[must_use]
pub fn output(k: Attempt) -> String {
    format!("{OUTPUTS}/{k}")
}

/// Whether what `host` left for `attempt` under `header` is that attempt's.
#[must_use]
pub fn is_own(run: &Run, attempt: Attempt, header: &Header) -> bool {
    Some(header.run) == run.id
        && header.n == run.n
        && header.attempt == attempt
        && run
            .attempts()
            .get(&attempt)
            .is_some_and(|record| record.job == header.job)
}

#[cfg(test)]
pub(crate) mod tests;
