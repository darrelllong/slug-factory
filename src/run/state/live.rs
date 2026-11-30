//! What is true only while the coordinator's process lives: the sessions,
//! the outputs offered, and what was heard and is not yet journalled.

use std::collections::{BTreeMap, VecDeque};
use std::time::Duration;

use super::super::protocol::Said;
use super::super::record::{is_cost, Attempt, Ending, Header, Line};
use super::fold::Run;
use super::Fate;

/// An output complete on its host.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Offer {
    /// Its bytes.
    pub bytes: u64,
    /// User seconds it cost.
    pub seconds: f64,
    /// See [`Header::lines`].
    pub lines: u64,
}

/// A host's session.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Host {
    /// Sessions started, counted from one; an attempt assigned in an
    /// earlier session than the current is decided by this one's offers.
    pub session: u64,
    /// Whether the session is up.
    pub alive: bool,
    /// Offers heard and the session's `ready` not yet.
    pub offering: bool,
    /// The attempt in hand.
    pub busy: Option<Attempt>,
    /// The sieve ranges said to the host after the one in hand, in the
    /// order said, which is the order it does them in.
    pub ahead: VecDeque<Attempt>,
    /// Whether this session has heard the plan.
    pub told: bool,
    /// When `stop` was said to the session.
    pub stopped_at: Option<Duration>,
}

/// What is true only while this process lives.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Live {
    /// The hosts, the coordinator's own first.
    pub order: Vec<String>,
    /// Their sessions.
    pub hosts: BTreeMap<String, Host>,
    /// Outputs complete on their hosts, undecided.
    pub offers: BTreeMap<Attempt, Offer>,
    /// Lines heard that the journal has not yet taken, oldest first.
    pub reports: VecDeque<Line>,
    /// `drop` owed to a host for an output the store already holds.
    pub drops: VecDeque<(String, Attempt)>,
    /// The session each attempt assigned here was sent in.
    pub sent_in: BTreeMap<Attempt, u64>,
    /// Whether `stop` was said.
    pub stopping: bool,
}

impl Live {
    /// `hosts`, the coordinator's own first, none yet started.
    #[must_use]
    pub fn new(hosts: &[String]) -> Self {
        Self {
            order: hosts.to_vec(),
            hosts: hosts
                .iter()
                .map(|host| (host.clone(), Host::default()))
                .collect(),
            ..Self::default()
        }
    }

    /// A session began on `host`.
    pub fn started(&mut self, host: &str) {
        let state = self.hosts.get_mut(host).expect("a host of the run");
        state.alive = true;
        state.offering = true;
        state.session += 1;
        state.busy = None;
        state.ahead.clear();
        state.told = false;
        state.stopped_at = None;
    }

    /// The session on `host` ended.
    pub fn ended(&mut self, host: &str) {
        let state = self.hosts.get_mut(host).expect("a host of the run");
        state.alive = false;
        state.busy = None;
        state.ahead.clear();
    }

    /// `k` was said to `host`: in hand, or after what is.
    pub fn sent(&mut self, host: &str, k: Attempt) {
        let state = self.hosts.get_mut(host).expect("a host of the run");
        if state.busy.is_none() {
            state.busy = Some(k);
        } else {
            state.ahead.push_back(k);
        }
        self.sent_in.insert(k, state.session);
    }

    /// `host` has no attempt `k` in hand any more, and the next it was
    /// told is the one in hand.
    fn idle(&mut self, host: &str, k: Attempt) {
        let state = self.hosts.get_mut(host).expect("a host of the run");
        if state.busy == Some(k) {
            state.busy = state.ahead.pop_front();
        } else {
            state.ahead.retain(|ahead| *ahead != k);
        }
    }

    /// What `host` said, taken in. Only a host's own attempt moves, and
    /// only one still open: anything else is a late word of no effect.
    pub fn hear(&mut self, run: &Run, host: &str, said: Said) {
        match said {
            Said::Have { header, bytes } => self.offered(run, host, &header, bytes),
            Said::Ready => {
                self.hosts
                    .get_mut(host)
                    .expect("a host of the run")
                    .offering = false;
            }
            Said::Done {
                k,
                bytes,
                seconds,
                lines,
            } => {
                if open_on(run, host, k) {
                    self.offers.insert(
                        k,
                        Offer {
                            bytes,
                            seconds,
                            lines,
                        },
                    );
                }
                self.idle(host, k);
            }
            Said::WantsMore {
                k,
                bytes,
                seconds,
                terms,
            } => {
                if open_on(run, host, k) {
                    self.offers.insert(
                        k,
                        Offer {
                            bytes,
                            seconds,
                            lines: terms,
                        },
                    );
                }
                self.idle(host, k);
            }
            Said::Ended { k, seconds, ending } => {
                if open_on(run, host, k) {
                    self.reports.push_back(report_line(
                        run,
                        k,
                        seconds,
                        Line::Ended {
                            attempt: k,
                            seconds,
                            ending,
                        },
                    ));
                }
                self.idle(host, k);
            }
            Said::Answer { k, line, seconds } => {
                if open_on(run, host, k) {
                    self.reports.push_back(report_line(
                        run,
                        k,
                        seconds,
                        Line::Answer {
                            attempt: k,
                            seconds,
                            line,
                        },
                    ));
                }
                self.idle(host, k);
            }
            Said::Closed => self.ended(host),
        }
    }

    /// An offer at a session's start: recorded where it is this run's, of
    /// an attempt the journal gave this host and open; answered `drop`
    /// where the store already holds it, a lost acknowledgement replaying,
    /// or the attempt is over; else left as it is.
    fn offered(&mut self, run: &Run, host: &str, header: &Header, bytes: u64) {
        if Some(header.run) != run.id || header.n != run.n {
            return;
        }
        let Some(record) = run.attempts().get(&header.attempt) else {
            return;
        };
        if record.host != host || record.job != header.job {
            return;
        }
        match record.fate {
            Fate::Assigned | Fate::Lost => {
                self.offers.insert(
                    header.attempt,
                    Offer {
                        bytes,
                        seconds: header.seconds,
                        lines: header.lines,
                    },
                );
            }
            Fate::Taking | Fate::Abandoned => {}
            Fate::Kept | Fate::Retired | Fate::Ended(_) => {
                self.drops.push_back((host.to_owned(), header.attempt));
            }
        }
    }
}

/// Whether attempt `k` is `host`'s and still open.
fn open_on(run: &Run, host: &str, k: Attempt) -> bool {
    run.attempts().get(&k).is_some_and(|record| {
        record.host == host && matches!(record.fate, Fate::Assigned | Fate::Lost)
    })
}

/// An admitted worker report, or a failure of the same attempt.
fn report_line(run: &Run, k: Attempt, seconds: f64, line: Line) -> Line {
    match run.admits(&line) {
        Ok(()) => line,
        Err(why) => Line::Ended {
            attempt: k,
            seconds: if is_cost(seconds) { seconds } else { f64::NAN },
            ending: Ending::Failed { why },
        },
    }
}
