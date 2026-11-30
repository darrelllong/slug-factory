//! The coordinator (RUN-PROTOCOL.md, sections 3 to 7): the fold and the
//! turn of `state/` driven over a store and sessions behind traits, so that
//! `cargo test` drives it with scripted workers and a store that refuses or
//! stops, no hosts and no sleeping. Every line is journalled, synced,
//! before its effect; an output is dropped from a host only after the store
//! holds it durably or the run no longer wants it.

use crate::gnfs::config::CONFIG;
use std::time::Duration;

use super::budget::Space;
use super::record::{Attempt, Ending, Header, Job, Line, RunId};
use super::state::{is_own, stranded, Action, Fate, Live, Offer, Options, Run, Turn};

pub use super::record::Solver;
pub use super::state::{Cost, RANGES};

/// The longest the coordinator waits between polls when no worker speaks:
/// the configuration's `run.poll`, under the name callers know.
pub const POLL: Duration = CONFIG.run.poll;

/// The wait between tries of a write the store refused: the configuration's
/// `run.retry_wait`, under the name callers know.
pub const RETRY_WAIT: Duration = CONFIG.run.retry_wait;

/// A write the store refused, with the reason.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Refused(pub String);

/// The store as the coordinator sees it: the journal is its memory, and
/// the rest moves bytes the journal has named.
pub trait Store {
    /// The run the journal's complete lines come to, read once.
    fn run(&self) -> Run;
    /// Free bytes the file system reports, read once.
    fn free(&self) -> u64;
    /// The first special `q` the plan in `attempt` names.
    ///
    /// # Errors
    ///
    /// The plan could not be read.
    fn first_q(&self, attempt: Attempt) -> Result<u64, Refused>;
    /// A line appended and synced.
    ///
    /// # Errors
    ///
    /// The run the journal holds does not admit the line, or the store
    /// refused the write.
    fn append(&mut self, line: &Line) -> Result<(), Refused>;
    /// Whether `attempt`'s output on `host` is whole, `bytes` the bytes its
    /// worker said.
    ///
    /// # Errors
    ///
    /// It is not there, or holds other than `bytes`.
    fn check(&self, host: &str, attempt: Attempt, bytes: u64) -> Result<(), Refused>;
    /// `attempt`'s output moved from `host`'s directory into the store, by
    /// one rename, or found there already, and the outputs directory
    /// synced.
    ///
    /// # Errors
    ///
    /// The store refused: the output is where it was when the rename did
    /// not happen, and at its target when the sync after it failed. Either
    /// way nothing is taken, and the next `publish` finds the output where
    /// it is and does what is left, so a refusal is retried in place.
    fn publish(&mut self, host: &str, attempt: Attempt) -> Result<(), Refused>;
    /// The complete output `host` left for `attempt`, read from the store's
    /// worker directories with no session there: its header and bytes, or
    /// `None` where nothing complete is there.
    ///
    /// # Errors
    ///
    /// What is there could not be read, which says nothing of whether it
    /// is complete.
    fn left_by(&self, host: &str, attempt: Attempt) -> Result<Option<(Header, u64)>, Refused>;
    /// What `host` left for `attempt` removed, its session being gone and
    /// nothing wanting it.
    ///
    /// # Errors
    ///
    /// It could not be removed, and its bytes are still there.
    fn discard_left(&mut self, host: &str, attempt: Attempt) -> Result<(), Refused>;
    /// The output of `attempt` removed: nothing will read it again.
    ///
    /// # Errors
    ///
    /// It could not be removed.
    fn retire(&mut self, attempt: Attempt) -> Result<(), Refused>;
}

/// What the coordinator says down a pipe.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Say {
    /// Run a job over the inputs.
    Job {
        /// The attempt.
        k: Attempt,
        /// The job.
        job: Job,
        /// The bytes its output may take.
        room: u64,
        /// The inputs, by path from the store's directory.
        inputs: Vec<String>,
    },
    /// Remove what is left of `k`.
    Drop(Attempt),
    /// Finish what is in hand, keep it, exit.
    Stop,
    /// The plan, by the paths of its files from the store's directory. Said
    /// when a session is ready and a plan exists, and to every session when
    /// the plan lands. No reply.
    Plan(Vec<String>),
}

/// What a worker said up the pipe, as the session layer frames it.
#[derive(Clone, PartialEq, Debug)]
pub enum Said {
    /// An output held from before, offered at the session's start.
    Have {
        /// Its header.
        header: Header,
        /// Its bytes.
        bytes: u64,
    },
    /// The offers are done: the session is ready.
    Ready,
    /// Attempt `k` has its output on the host.
    Done {
        /// The attempt.
        k: Attempt,
        /// The output's bytes.
        bytes: u64,
        /// User seconds spent.
        seconds: f64,
        /// Lines of the output.
        lines: u64,
    },
    /// Attempt `k` ended without an output.
    Ended {
        /// The attempt.
        k: Attempt,
        /// User seconds spent.
        seconds: f64,
        /// How.
        ending: Ending,
    },
    /// The generators of attempt `k` want longer sequences: the output is
    /// their iteration so far, offered, and `terms` what the sequences must
    /// reach.
    WantsMore {
        /// The attempt.
        k: Attempt,
        /// The iteration's bytes.
        bytes: u64,
        /// User seconds spent.
        seconds: f64,
        /// The terms wanted.
        terms: u64,
    },
    /// A lane split the number: the answer's line.
    Answer {
        /// The attempt.
        k: Attempt,
        /// `n: p q ...`.
        line: String,
        /// User seconds spent.
        seconds: f64,
    },
    /// The session ended.
    Closed,
}

/// The sessions, one a host, behind the pipes the execution layer holds.
pub trait Sessions {
    /// A session started on `host` for `run`; its offers and `ready` come
    /// through `heard`. `false`: it could not be started now.
    fn start(&mut self, host: &str, run: RunId) -> bool;
    /// What the host said since the last poll.
    fn heard(&mut self, host: &str) -> Vec<Said>;
    /// A line down the pipe; `false`: the pipe is closed.
    fn say(&mut self, host: &str, what: &Say) -> bool;
    /// The pipe closed from this end.
    fn close(&mut self, host: &str);
}

/// What a poll came to.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Progress {
    /// The run goes on.
    Running,
    /// Every session has ended after `stop`.
    Stopped,
    /// A lane's answer is in the store: the factors' line.
    Answered(String),
}

/// The coordinator.
pub struct Coordinator {
    run: Run,
    live: Live,
    options: Options,
    /// The caps on results and on the rest; what is held is the run's.
    caps: (u64, u64),
    /// The refusal the store is in: the time of it, or of its last retry,
    /// and why.
    refusing: Option<(Duration, String)>,
    /// The time of the poll in hand, since the run's start.
    now: Duration,
}

impl Coordinator {
    /// The coordinator over `store`, read once, for `hosts` (the store's
    /// own first): a start or a resume alike, the fold of its journal, the
    /// allowances set from what is held and what is free.
    ///
    /// # Errors
    ///
    /// The operator's caps do not fit the allowance.
    pub fn open(
        store: &dyn Store,
        hosts: &[String],
        options: Options,
    ) -> Result<Self, super::budget::CapError> {
        let run = store.run();
        let space = Space::from_held(run.results, run.other, store.free())
            .with_caps(options.results_cap, options.other_cap)?;
        Ok(Self {
            live: Live::new(hosts),
            caps: (space.results_cap, space.other_cap),
            run,
            options,
            refusing: None,
            now: Duration::ZERO,
        })
    }

    fn turn(&self) -> Turn<'_> {
        Turn {
            run: &self.run,
            live: &self.live,
            options: &self.options,
            space: Space {
                results: self.run.results,
                other: self.run.other,
                results_cap: self.caps.0,
                other_cap: self.caps.1,
            },
        }
    }

    /// `stop`: said to every session; the run ends when all have ended.
    pub fn stop(&mut self, sessions: &mut dyn Sessions, now: Duration) {
        self.now = now;
        self.live.stopping = true;
        for host in self.live.order.clone() {
            let state = self.live.hosts.get_mut(&host).expect("a host of the run");
            if state.alive && state.stopped_at.is_none() {
                state.stopped_at = Some(self.now);
                if !sessions.say(&host, &Say::Stop) {
                    state.alive = false;
                }
            }
        }
    }

    /// One poll at `now`, the time since the run's start: what the workers
    /// said, then what is next until nothing is.
    pub fn poll(
        &mut self,
        store: &mut dyn Store,
        sessions: &mut dyn Sessions,
        now: Duration,
    ) -> Progress {
        self.now = now;
        for host in self.live.order.clone() {
            self.hear(&host, sessions);
        }
        if self
            .refusing
            .as_ref()
            .is_none_or(|(since, _)| now >= *since + CONFIG.run.retry_wait)
        {
            self.advance(store, sessions);
        }
        if let super::state::Phase::Answered(line) = &self.run.phase {
            return Progress::Answered(line.clone());
        }
        if self.live.stopping {
            for host in self.live.order.clone() {
                let state = self.live.hosts.get_mut(&host).expect("a host of the run");
                if state.alive
                    && state
                        .stopped_at
                        .is_some_and(|at| now > at + CONFIG.run.poll)
                {
                    sessions.close(&host);
                    state.alive = false;
                }
            }
            if self.live.hosts.values().all(|state| !state.alive) {
                return Progress::Stopped;
            }
        }
        Progress::Running
    }

    /// `host`'s session started where it is down, and what it said since
    /// the last poll taken in.
    fn hear(&mut self, host: &str, sessions: &mut dyn Sessions) {
        if !self.live.hosts[host].alive && !self.live.stopping {
            if !sessions.start(host, self.run.id.expect("a run has an identity")) {
                return;
            }
            self.live.started(host);
        }
        for said in sessions.heard(host) {
            self.live.hear(&self.run, host, said);
        }
    }

    /// What is next, done, until nothing is; a refusal holds the run until
    /// the wait has passed, and the same thing is next then, the reason
    /// kept for [`Self::refusal`].
    fn advance(&mut self, store: &mut dyn Store, sessions: &mut dyn Sessions) {
        while let Some(action) = self.turn().next() {
            if let Err(Refused(why)) = self.act(action, store, sessions) {
                self.refusing = Some((self.now, why));
                return;
            }
            self.refusing = None;
        }
    }

    /// Why the store refused the last write, while the run waits to try it
    /// again; `None` where it is not waiting.
    #[must_use]
    pub fn refusal(&self) -> Option<&str> {
        self.refusing.as_ref().map(|(_, why)| why.as_str())
    }

    /// A line journalled, then the run's.
    fn commit(&mut self, store: &mut dyn Store, line: &Line) -> Result<(), Refused> {
        store.append(line)?;
        self.run
            .apply(line)
            .map_err(|why| Refused(format!("`{line}` journalled is not admitted: {why}")))
    }

    fn say(&mut self, host: &str, what: &Say, sessions: &mut dyn Sessions) {
        if !sessions.say(host, what) {
            self.live.ended(host);
        }
    }

    /// An output's worker told it is finished with: a session's by `drop`,
    /// a host given up's by removing what it left.
    fn release(
        &mut self,
        host: &str,
        attempt: Attempt,
        store: &mut dyn Store,
        sessions: &mut dyn Sessions,
    ) -> Result<(), Refused> {
        if self.live.hosts.contains_key(host) {
            self.say(host, &Say::Drop(attempt), sessions);
            return Ok(());
        }
        store.discard_left(host, attempt)
    }

    fn host_of(&self, attempt: Attempt) -> String {
        self.run.attempts()[&attempt].host.clone()
    }

    fn act(
        &mut self,
        action: Action,
        store: &mut dyn Store,
        sessions: &mut dyn Sessions,
    ) -> Result<(), Refused> {
        match action {
            Action::SayDrop { host, attempt } => {
                self.live.drops.pop_front();
                self.release(&host, attempt, store, sessions)?;
            }
            Action::Commit(line) => {
                // An earlier report can have already decided the attempt.
                if self.run.admits(&line).is_ok() {
                    self.commit(store, &line)?;
                }
                self.live.reports.pop_front();
            }
            Action::Plan { attempt } => {
                let first_q = store.first_q(attempt)?;
                self.commit(store, &Line::Planned { attempt, first_q })?;
            }
            Action::Publish { attempt } => {
                let host = self.host_of(attempt);
                store.publish(&host, attempt)?;
                self.commit(store, &Line::Taken { attempt })?;
                self.release(&host, attempt, store, sessions)?;
            }
            Action::Retire { attempt } => {
                store.retire(attempt)?;
                self.commit(store, &Line::Retired { attempt })?;
            }
            Action::Lose { attempt } => self.commit(store, &Line::Lost { attempt })?,
            Action::Drop { attempt } => {
                let host = self.host_of(attempt);
                let offer = self.live.offers[&attempt];
                let line = Line::Ended {
                    attempt,
                    seconds: offer.seconds,
                    ending: Ending::Dropped,
                };
                // Removed before the line where no session will: the bytes
                // are the run's to count until they are gone.
                if !self.live.hosts.contains_key(&host) {
                    store.discard_left(&host, attempt)?;
                }
                self.commit(store, &line)?;
                self.live.offers.remove(&attempt);
                if self.live.hosts.contains_key(&host) {
                    self.say(&host, &Say::Drop(attempt), sessions);
                }
            }
            Action::Take { attempt } => {
                let host = self.host_of(attempt);
                let offer = self.live.offers[&attempt];
                store.check(&host, attempt, offer.bytes)?;
                self.commit(
                    store,
                    &Line::Taking {
                        attempt,
                        bytes: offer.bytes,
                        seconds: offer.seconds,
                        lines: offer.lines,
                    },
                )?;
                self.live.offers.remove(&attempt);
            }
            Action::Tell { host } => {
                let plan = super::state::output(self.run.plan.expect("told only of a plan"));
                self.live.hosts.get_mut(&host).expect("a host").told = true;
                let files = [crate::run::plan::PAIR, crate::run::plan::PARAMETERS]
                    .map(|name| format!("{plan}/{name}"))
                    .to_vec();
                self.say(&host, &Say::Plan(files), sessions);
            }
            Action::Assign {
                host,
                job,
                room,
                inputs,
            } => {
                let k = self.run.next_attempt();
                self.commit(
                    store,
                    &Line::Assigned {
                        attempt: k,
                        job,
                        host: host.clone(),
                        room,
                    },
                )?;
                self.live.sent(&host, k);
                self.say(
                    &host,
                    &Say::Job {
                        k,
                        job,
                        room,
                        inputs,
                    },
                    sessions,
                );
            }
        }
        Ok(())
    }

    /// The run's cost.
    #[must_use]
    pub fn cost(&self) -> Cost {
        self.run.cost()
    }

    /// The jobs held for the operator released, each with why it was
    /// held, on the operator's word that the cause is mended: a job that
    /// fails or is lost again is held again. Nothing is journalled; the
    /// hold is the journal's reading and comes back at the next fold.
    pub fn retry_held(&mut self) -> Vec<(Job, String)> {
        self.run.release_held()
    }

    /// The attempts undecided on hosts this start was not given.
    #[must_use]
    pub fn stranded(&self) -> Vec<(Attempt, String)> {
        stranded(&self.run, &self.live)
    }

    /// The hosts a writer of the run may be alive on with no session to
    /// wait for: each has an attempt assigned or abandoned, its output not
    /// offered, and no session up, its last closed from the far side or
    /// never started. A worker holds its host's lock for its life, so a
    /// later session on the host is evidence the earlier worker is gone,
    /// and an attempt it did not offer is journalled lost; one without
    /// that session is unknown, as a given-up host's is. Ascending, once
    /// each.
    #[must_use]
    pub fn unknown_writers(&self) -> Vec<String> {
        let mut hosts: Vec<String> = self
            .run
            .attempts()
            .iter()
            .filter(|(k, record)| {
                matches!(record.fate, Fate::Assigned | Fate::Abandoned)
                    && !self.live.offers.contains_key(k)
                    && !self
                        .live
                        .hosts
                        .get(&record.host)
                        .is_some_and(|host| host.alive)
            })
            .map(|(_, record)| record.host.clone())
            .collect();
        hosts.sort();
        hosts.dedup();
        hosts
    }

    /// `host` given up: each undecided attempt's complete output, where it
    /// left one in the shared directory, offered as any output is, so that
    /// nothing is computed again; the rest journalled as abandoned, losses
    /// of unknown cost, their work open again.
    ///
    /// # Errors
    ///
    /// What a host left cannot be read, is not this attempt's, or has no
    /// room, or the store refused: the attempt stays undecided, so that
    /// trying again takes the same output.
    pub fn abandon(&mut self, host: &str, store: &mut dyn Store) -> Result<(), Refused> {
        for (k, _) in self.stranded().into_iter().filter(|(_, on)| on == host) {
            let Some((header, bytes)) = store.left_by(host, k)? else {
                self.commit(
                    store,
                    &Line::Ended {
                        attempt: k,
                        seconds: f64::NAN,
                        ending: Ending::Abandoned,
                    },
                )?;
                continue;
            };
            if !is_own(&self.run, k, &header) {
                return Err(Refused(format!(
                    "attempt {k} on {host} holds a header that is not its own"
                )));
            }
            if self.turn().stays(k, bytes) {
                return Err(Refused(format!(
                    "attempt {k} on {host} left {bytes} bytes the store has no room for"
                )));
            }
            self.live.offers.insert(
                k,
                Offer {
                    bytes,
                    seconds: header.seconds,
                    lines: header.lines,
                },
            );
        }
        Ok(())
    }

    /// How the matrix is solved.
    #[must_use]
    pub fn solver(&self) -> Solver {
        self.run.solver
    }

    /// The highest `q` assigned.
    #[must_use]
    pub fn highest(&self) -> u64 {
        self.run.highest
    }

    /// Whether the sieve is held.
    #[must_use]
    pub fn holding(&self) -> bool {
        self.run.holding()
    }
}

#[cfg(test)]
mod tests;
