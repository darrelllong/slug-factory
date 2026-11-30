//! What the journal's lines come to: [`Run`], which only [`Run::apply`]
//! changes.
//!
//! A run on many hosts has many attempts, most of them ranges sieved and
//! kept, and a turn comes at every event. Beside the attempts the fold
//! therefore keeps what a turn asks of them: each job's attempts, the
//! attempts assigned, those being taken, the intervals to sieve again and
//! the attempts that are not intervals. An attempt is added by
//! `Run::enter` and its fate changed by `Run::decide`, nowhere else, and
//! these keep the sets, which nothing outside this module can reach. A
//! turn then looks at the hosts, at the attempts undecided and at the
//! stages; it passes over every range only to name the results a forecast
//! or a gather reads.

use crate::gnfs::config::CONFIG;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use rump::BigUint;

use super::super::record::{is_cost, kept_parts, Attempt, Ending, Job, Kind, Line, RunId, Solver};
use super::{Fate, Phase, Record};

/// The forecast's last numbers: distinct relations found and needed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Forecast {
    seen: u64,
    found: u64,
    pub(super) needed: u64,
}

/// When to ask whether the harvest is enough.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(in crate::run) struct Ask {
    pub(super) forecast: Option<Forecast>,
    /// Relations at the last forecast.
    pub(in crate::run) asked: u64,
    /// Relations at which the next forecast is due.
    pub(in crate::run) predicted: u64,
    /// Whether `predicted` is an optimistic target and not where enough
    /// is expected: the forecast's own shortfall in lines, no growth
    /// having been read between two forecasts. The forecast is asked
    /// there, and no range is held back for it.
    pub(in crate::run) optimistic: bool,
    /// Relations in the results when the last gather was assigned.
    pub(super) gathered: u64,
    /// After a gather that made no answer, the relations before which no
    /// forecast is asked; nought until one.
    pub(in crate::run) retry: u64,
}

/// A line of a journal the run refuses: the journal is not a run's record.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Rejected {
    /// The line, counted from one.
    pub line: usize,
    /// Its text.
    pub text: String,
    /// Why.
    pub why: String,
}

impl fmt::Display for Rejected {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}, `{}`: {}", self.line, self.text, self.why)
    }
}

/// What the journal's lines come to.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Run {
    /// The run's identity.
    pub id: Option<RunId>,
    /// The number.
    pub n: String,
    /// How its matrix is solved.
    pub solver: Solver,
    /// Where it is.
    pub phase: Phase,
    /// The attempt holding the plan.
    pub plan: Option<Attempt>,
    /// Every attempt.
    attempts: BTreeMap<Attempt, Record>,
    /// Each job's attempts, in the order assigned.
    of_job: BTreeMap<Job, Vec<Attempt>>,
    /// The attempts assigned and undecided.
    assigned: BTreeSet<Attempt>,
    /// The attempts whose take is committed and whose rename is not known
    /// done.
    taking: BTreeSet<Attempt>,
    /// The intervals to sieve again: assigned once, and none of their
    /// attempts assigned, being taken or kept now.
    holes: BTreeSet<Job>,
    /// The attempts that are not intervals: searches, the race, forecasts,
    /// gathers, the solve's stages and the lanes.
    stages: BTreeSet<Attempt>,
    /// Jobs held for the operator, with why.
    pub held: BTreeMap<Job, String>,
    /// Bytes of results held.
    pub results: u64,
    /// Bytes of the other outputs held.
    pub other: u64,
    /// The highest `q` assigned.
    pub highest: u64,
    pub(super) first_q: u64,
    /// Relations in the results kept.
    pub(in crate::run) lines: u64,
    /// Bytes per `q` of the last result taken that had relations, for
    /// estimates.
    pub(in crate::run) bytes_per_q: u64,
    /// Width of the last result taken that had relations and its lines,
    /// which are not zero, for the next width.
    pub(super) last_result: Option<(u64, u64)>,
    pub(in crate::run) ask: Ask,
    /// `(host, job)` ended `no-space` under `room`.
    pub(super) no_space: BTreeMap<(String, Job), u64>,
    /// Jobs released from a hold: one more attempt each, held again at its
    /// first loss or failure. A retry assignment also releases the hold
    /// when the journal is replayed.
    released: BTreeSet<Job>,
}

/// Whether an attempt of this fate holds its job: assigned, being taken
/// or kept, so that the job is not given again.
pub(super) fn holds(fate: &Fate) -> bool {
    matches!(fate, Fate::Assigned | Fate::Taking | Fate::Kept)
}

/// `item` put into `set` or taken out of it.
fn keep<T: Ord>(set: &mut BTreeSet<T>, item: T, member: bool) {
    if member {
        set.insert(item);
    } else {
        set.remove(&item);
    }
}

impl Run {
    /// Every attempt, by its number.
    #[must_use]
    pub fn attempts(&self) -> &BTreeMap<Attempt, Record> {
        &self.attempts
    }

    /// The attempts of `job`, in the order assigned.
    pub(super) fn attempts_of(&self, job: Job) -> impl Iterator<Item = (Attempt, &Record)> {
        self.of_job
            .get(&job)
            .into_iter()
            .flatten()
            .map(|k| (*k, &self.attempts[k]))
    }

    /// The attempts assigned and undecided, ascending.
    pub(in crate::run) fn assigned(&self) -> impl Iterator<Item = (Attempt, &Record)> {
        self.assigned.iter().map(|k| (*k, &self.attempts[k]))
    }

    /// The attempts that are not intervals, ascending.
    pub(super) fn stages(&self) -> impl Iterator<Item = (Attempt, &Record)> {
        self.stages.iter().map(|k| (*k, &self.attempts[k]))
    }

    /// The first attempt whose take is committed and whose rename is not
    /// known done.
    pub(super) fn being_taken(&self) -> Option<Attempt> {
        self.taking.first().copied()
    }

    /// The intervals to sieve again, in the order of their intervals.
    pub(super) fn holes(&self) -> impl Iterator<Item = Job> + '_ {
        self.holes.iter().copied()
    }

    /// An attempt added, with its place in what is kept beside the attempts.
    fn enter(&mut self, attempt: Attempt, record: Record) {
        let job = record.job;
        self.attempts.insert(attempt, record);
        self.of_job.entry(job).or_default().push(attempt);
        if job.kind.interval().is_none() {
            self.stages.insert(attempt);
        }
        self.placed(attempt, job);
    }

    /// Attempt `attempt`'s fate changed, the only way one changes: its
    /// record, for what else the line says of it.
    fn decide(&mut self, attempt: Attempt, fate: Fate) -> &mut Record {
        let record = self.attempt(attempt);
        record.fate = fate;
        let job = record.job;
        self.placed(attempt, job);
        self.attempt(attempt)
    }

    /// `attempt` of `job` put where its fate says: among the assigned,
    /// among those being taken, and its interval among the holes or not.
    fn placed(&mut self, attempt: Attempt, job: Job) {
        let fate = &self.attempts[&attempt].fate;
        let (assigned, taking) = (*fate == Fate::Assigned, *fate == Fate::Taking);
        keep(&mut self.assigned, attempt, assigned);
        keep(&mut self.taking, attempt, taking);
        if job.kind.interval().is_some() {
            let held = self.attempts_of(job).any(|(_, record)| holds(&record.fate));
            keep(&mut self.holes, job, !held);
        }
    }

    /// What is kept beside the attempts is what the attempts come to:
    /// each job's attempts in order, those assigned, those being taken,
    /// the intervals none of whose attempts holds them, and the attempts
    /// that are not intervals.
    #[cfg(test)]
    pub(crate) fn kept_beside_agrees(&self) {
        let mut of_job: BTreeMap<Job, Vec<Attempt>> = BTreeMap::new();
        let with = |fate: fn(&Record) -> bool| -> BTreeSet<Attempt> {
            let chosen = self.attempts.iter().filter(|(_, record)| fate(record));
            chosen.map(|(k, _)| *k).collect()
        };
        let assigned = with(|record| record.fate == Fate::Assigned);
        let taking = with(|record| record.fate == Fate::Taking);
        let stages = with(|record| record.job.kind.interval().is_none());
        for (k, record) in &self.attempts {
            of_job.entry(record.job).or_default().push(*k);
        }
        let holes: BTreeSet<Job> = of_job
            .iter()
            .filter(|(job, _)| job.kind.interval().is_some())
            .filter(|(_, attempts)| !attempts.iter().any(|k| holds(&self.attempts[k].fate)))
            .map(|(job, _)| *job)
            .collect();
        assert_eq!(self.of_job, of_job, "each job's attempts");
        assert_eq!(self.assigned, assigned, "the attempts assigned");
        assert_eq!(self.taking, taking, "the attempts being taken");
        assert_eq!(self.stages, stages, "the attempts that are not intervals");
        assert_eq!(self.holes, holes, "the intervals to sieve again");
    }

    /// What `lines` come to, or the first line the run refuses.
    ///
    /// # Errors
    ///
    /// The line and why.
    pub fn fold(lines: &[Line]) -> Result<Self, Rejected> {
        let mut run = Self::default();
        for (index, line) in lines.iter().enumerate() {
            run.apply(line).map_err(|why| Rejected {
                line: index + 1,
                text: line.to_string(),
                why,
            })?;
        }
        Ok(run)
    }

    /// One line: the only way a run changes. Refused, the run is as it was.
    ///
    /// # Errors
    ///
    /// Why the line cannot follow what the journal says so far.
    pub fn apply(&mut self, line: &Line) -> Result<(), String> {
        self.admits(line)?;
        self.effect(line);
        Ok(())
    }

    /// Whether `line` may follow what the journal says so far: the run's
    /// line first and once; then, until the run has ended, each line on an
    /// attempt in the state it moves from, a job over the attempt it
    /// derives from, a cost that is a count or unknown, and bytes that
    /// fit a `u64`.
    ///
    /// # Errors
    ///
    /// Why not.
    pub fn admits(&self, line: &Line) -> Result<(), String> {
        let ended = matches!(self.phase, Phase::Answered(_) | Phase::Aborted);
        match (line, self.id) {
            (Line::Run { .. }, Some(_)) => return Err("the run began already".to_owned()),
            (Line::Run { .. }, None) => {}
            (_, None) => return Err("before the run's line".to_owned()),
            (_, Some(_)) if ended => return Err("the run has ended".to_owned()),
            (_, Some(_)) => {}
        }
        let cost = |seconds: f64| {
            is_cost(seconds)
                .then_some(())
                .ok_or_else(|| "a cost is a count or unknown".to_owned())
        };
        let held = |held: u64, bytes: u64| {
            held.checked_add(bytes)
                .map(|_| ())
                .ok_or_else(|| "the bytes held pass a u64".to_owned())
        };
        match line {
            Line::Run { n, solver, .. } => {
                if n.parse::<BigUint>()
                    .ok()
                    .is_none_or(|n| n <= BigUint::one())
                {
                    return Err(format!("`{n}` is not a number to factor"));
                }
                solver.check().map_err(str::to_owned)
            }
            Line::Given {
                seconds,
                host,
                bytes,
            } => {
                cost(*seconds)?;
                super::super::attempts::host_name(host).map_err(|error| error.to_string())?;
                if !self.attempts.is_empty() {
                    return Err("a plan can only be given before work starts".to_owned());
                }
                held(self.other, *bytes)
            }
            Line::Planned { attempt, .. } => {
                if self.plan.is_some() {
                    return Err("the run has its plan".to_owned());
                }
                let record = self.record(*attempt)?;
                if record.job.kind != Kind::Race || record.fate != Fate::Kept {
                    return Err(format!("attempt {attempt} is not a kept race"));
                }
                Ok(())
            }
            Line::Assigned {
                attempt, job, host, ..
            } => {
                let next = self.next_attempt();
                if *attempt != next {
                    return Err(format!(
                        "attempt {attempt} is out of order, {next} being next"
                    ));
                }
                super::super::attempts::host_name(host).map_err(|error| error.to_string())?;
                job.kind.check().map_err(str::to_owned)?;
                self.derived(*job)
            }
            Line::Taking {
                attempt,
                bytes,
                seconds,
                lines,
            } => {
                cost(*seconds)?;
                let record = self.open(*attempt)?;
                if record.job.kind.is_result() {
                    held(self.results, *bytes)?;
                    held(self.lines, *lines)
                } else {
                    held(self.other, *bytes)
                }
            }
            Line::Taken { attempt } => (self.record(*attempt)?.fate == Fate::Taking)
                .then_some(())
                .ok_or_else(|| format!("attempt {attempt} is not being taken")),
            Line::Ended {
                attempt,
                seconds,
                ending,
            } => {
                cost(*seconds)?;
                let kind = self.open(*attempt)?.job.kind;
                match (ending, kind) {
                    (Ending::Forecast { .. }, Kind::Forecast { .. })
                    | (Ending::NotEnough, Kind::Gather | Kind::Lane { .. })
                    | (Ending::Shortfall { .. }, Kind::Gather) => Ok(()),
                    (Ending::Forecast { .. }, _) => {
                        Err(format!("a forecast's numbers from a {}", kind.name()))
                    }
                    (Ending::NotEnough, _) => Err(format!("not-enough from a {}", kind.name())),
                    (Ending::Shortfall { .. }, _) => {
                        Err(format!("a shortfall from a {}", kind.name()))
                    }
                    _ => Ok(()),
                }
            }
            Line::Lost { attempt } => (self.record(*attempt)?.fate == Fate::Assigned)
                .then_some(())
                .ok_or_else(|| format!("attempt {attempt} is not assigned")),
            Line::Retired { attempt } => {
                if self.record(*attempt)?.fate != Fate::Kept {
                    return Err(format!("attempt {attempt} is not kept"));
                }
                if Some(*attempt) == self.plan {
                    return Err("the plan is not retired".to_owned());
                }
                Ok(())
            }
            Line::Answer {
                attempt,
                seconds,
                line,
            } => {
                cost(*seconds)?;
                if line.contains(['\n', '\r']) {
                    return Err("an answer is one line".to_owned());
                }
                let kind = self.open(*attempt)?.job.kind;
                if !matches!(kind, Kind::Lane { .. }) {
                    return Err(format!("an answer from a {}", kind.name()));
                }
                let n = self
                    .n
                    .parse::<BigUint>()
                    .map_err(|_| "n is not a number".to_owned())?;
                kept_parts(line, &n)
                    .map(|_| ())
                    .ok_or_else(|| "the answer does not multiply to n".to_owned())
            }
            Line::Aborted => Ok(()),
        }
    }

    /// Attempt `attempt`'s record, where the journal assigned it.
    fn record(&self, attempt: Attempt) -> Result<&Record, String> {
        self.attempts
            .get(&attempt)
            .ok_or_else(|| format!("attempt {attempt} was never assigned"))
    }

    /// Attempt `attempt`'s record, where it is open: assigned, or lost and
    /// offered again by a later session.
    fn open(&self, attempt: Attempt) -> Result<&Record, String> {
        let record = self.record(attempt)?;
        if matches!(record.fate, Fate::Assigned | Fate::Lost) {
            return Ok(record);
        }
        Err(format!("attempt {attempt} is decided"))
    }

    /// Whether `job` derives from what its kind derives from: the race
    /// from no attempt; a search and a pricing from none, or from the kept
    /// pricing that asked for more search; a sieve and a forecast from the
    /// plan; a
    /// gather from a forecast that ended with its numbers; the solve's
    /// stages from a kept gather; a lane from the kept batch, or from the
    /// kept gather that produced dependencies (including legacy Lanczos
    /// gathers, whose headers did not record the dependency count).
    fn derived(&self, job: Job) -> Result<(), String> {
        let source = self.attempts.get(&job.over);
        let kept = |kind: Kind| {
            source.is_some_and(|record| record.job.kind == kind && record.fate == Fate::Kept)
        };
        let right = match job.kind {
            Kind::Race => job.over == 0,
            Kind::Search { .. } | Kind::Price => {
                job.over == 0
                    || source.is_some_and(|record| {
                        record.job.kind == Kind::Price
                            && record.fate == Fate::Kept
                            && record.lines > 0
                    })
            }
            Kind::Sieve { .. } | Kind::Forecast { .. } => Some(job.over) == self.plan,
            Kind::Gather => source.is_some_and(|record| {
                matches!(record.job.kind, Kind::Forecast { .. })
                    && matches!(record.fate, Fate::Ended(Ending::Forecast { .. }))
            }),
            Kind::Sequence { .. }
            | Kind::Generators { .. }
            | Kind::Solution { .. }
            | Kind::Batch => kept(Kind::Gather) && source.is_some_and(|record| record.lines == 0),
            Kind::Lane { .. } => match self.solver {
                Solver::Lanczos => kept(Kind::Gather),
                Solver::Wiedemann { .. } => {
                    kept(Kind::Batch)
                        || (kept(Kind::Gather) && source.is_some_and(|record| record.lines > 0))
                }
            },
        };
        right.then_some(()).ok_or_else(|| {
            format!(
                "a {} does not derive from attempt {}",
                job.kind.name(),
                job.over
            )
        })
    }

    /// `line`'s effect, admitted: the store, which admits a line before it
    /// writes it, applies the effect after.
    pub(in crate::run) fn effect(&mut self, line: &Line) {
        match line {
            Line::Run { id, n, solver } => {
                self.id = Some(*id);
                n.clone_into(&mut self.n);
                self.solver = *solver;
            }
            Line::Given {
                seconds,
                host,
                bytes,
            } => {
                self.other += bytes;
                self.enter(
                    0,
                    Record {
                        job: Job {
                            kind: Kind::Race,
                            over: 0,
                        },
                        host: host.clone(),
                        room: 0,
                        fate: Fate::Kept,
                        bytes: *bytes,
                        seconds: *seconds,
                        lines: 0,
                    },
                );
            }
            Line::Planned { attempt, first_q } => {
                self.plan = Some(*attempt);
                self.first_q = *first_q;
                self.highest = self.highest.max(*first_q);
                self.phase = Phase::Sieving;
            }
            Line::Assigned {
                attempt,
                job,
                host,
                room,
            } => {
                let retry_of = |prior: &Job| {
                    prior == job
                        || (prior.over == job.over
                            && matches!(
                                (prior.kind, job.kind),
                                (Kind::Forecast { .. }, Kind::Forecast { .. })
                            ))
                };
                let retried = if matches!(job.kind, Kind::Forecast { .. }) {
                    self.held.keys().any(retry_of) || self.released.iter().any(retry_of)
                } else {
                    self.held.contains_key(job)
                };
                if retried {
                    self.held.retain(|prior, _| !retry_of(prior));
                    self.released.retain(|prior| !retry_of(prior));
                    self.released.insert(*job);
                }
                self.enter(
                    *attempt,
                    Record {
                        job: *job,
                        host: host.clone(),
                        room: *room,
                        fate: Fate::Assigned,
                        bytes: 0,
                        seconds: 0.0,
                        lines: 0,
                    },
                );
                if let Some((_, b)) = job.kind.interval() {
                    self.highest = self.highest.max(b);
                }
                if job.kind == Kind::Gather {
                    self.ask.gathered = self.lines;
                }
            }
            Line::Taking {
                attempt,
                bytes,
                seconds,
                lines,
            } => self.taking(*attempt, *bytes, *seconds, *lines),
            Line::Taken { attempt } => self.taken(*attempt),
            Line::Ended {
                attempt,
                seconds,
                ending,
            } => self.ended(*attempt, *seconds, ending),
            Line::Lost { attempt } => {
                let job = self.decide(*attempt, Fate::Lost).job;
                let losses = self
                    .attempts_of(job)
                    .filter(|(_, record)| record.fate == Fate::Lost)
                    .count();
                if losses >= CONFIG.run.losses_allowed {
                    self.held
                        .entry(job)
                        .or_insert_with(|| "lost repeatedly".to_owned());
                } else if self.released.contains(&job) {
                    self.held
                        .entry(job)
                        .or_insert_with(|| "lost after its retry".to_owned());
                }
            }
            Line::Retired { attempt } => {
                let record = self.decide(*attempt, Fate::Retired);
                let (bytes, result) = (record.bytes, record.job.kind.is_result());
                if result {
                    self.results = self.results.saturating_sub(bytes);
                } else {
                    self.other = self.other.saturating_sub(bytes);
                }
            }
            Line::Aborted => self.phase = Phase::Aborted,
            Line::Answer {
                attempt,
                seconds,
                line,
            } => {
                self.decide(*attempt, Fate::Kept).seconds = *seconds;
                self.phase = Phase::Answered(line.clone());
            }
        }
    }

    fn attempt(&mut self, attempt: Attempt) -> &mut Record {
        self.attempts
            .get_mut(&attempt)
            .expect("an admitted line names an attempt the journal assigned")
    }

    fn taking(&mut self, attempt: Attempt, bytes: u64, seconds: f64, lines: u64) {
        let record = self.decide(attempt, Fate::Taking);
        record.bytes = bytes;
        record.seconds = seconds;
        record.lines = lines;
        let kind = record.job.kind;
        if let Some((a, b)) = kind.interval() {
            self.results += bytes;
            self.lines += lines;
            // A range with no relation, one with no special `q` in it,
            // is no measure of the yield, and the last that had one
            // stands.
            if lines > 0 {
                self.bytes_per_q = bytes / (b - a);
                self.last_result = Some((b - a, lines));
            }
        } else {
            self.other += bytes;
        }
    }

    fn taken(&mut self, attempt: Attempt) {
        let record = self.decide(attempt, Fate::Kept);
        let (job, lines) = (record.job, record.lines);
        match (job.kind, &mut self.phase, self.solver) {
            (Kind::Gather, Phase::Gathering { forecast }, solver) if *forecast == job.over => {
                // New gathers report their dependency count in `lines`;
                // zero retains the old staged-matrix meaning for Wiedemann.
                self.phase = match (solver, lines) {
                    (Solver::Lanczos, _) | (_, 1..) => Phase::Rooting { batch: attempt },
                    (Solver::Wiedemann { .. }, 0) => Phase::Solving {
                        matrix: attempt,
                        target: 0,
                    },
                };
            }
            (Kind::Generators { terms }, Phase::Solving { matrix, target }, _)
                if *matrix == job.over =>
            {
                if lines > 0 && lines <= terms {
                    self.held
                        .insert(job, format!("wants {lines} terms over the {terms} it had"));
                } else {
                    if lines > terms {
                        *target = lines;
                    }
                    self.held.remove(&job);
                    self.released.remove(&job);
                }
            }
            (Kind::Batch, Phase::Solving { matrix, .. }, _) if *matrix == job.over => {
                self.phase = Phase::Rooting { batch: attempt };
            }
            _ => {}
        }
    }

    fn ended(&mut self, attempt: Attempt, seconds: f64, ending: &Ending) {
        let fate = match ending {
            Ending::Abandoned => Fate::Abandoned,
            other => Fate::Ended(other.clone()),
        };
        let record = self.decide(attempt, fate);
        record.seconds = seconds;
        let (job, host) = (record.job, record.host.clone());
        match ending {
            Ending::Failed { why } => {
                self.held.insert(job, why.clone());
            }
            Ending::NoSpace { room } => {
                self.no_space.insert((host, job), *room);
            }
            Ending::NotEnough => self.short(job, 0),
            // The gather's test is more rows than live columns, and
            // `missing` is the rows it wanted. On a matrix pruned of its
            // singletons a relation added gains one row on the columns at
            // the most: it brings back, besides itself, only rows that
            // each held a column no other row did, a different column for
            // each. The filter counts after its merges, where a merge that
            // cancels a second column of its rows gains one more; so the
            // rows wanted are waited for and bound nothing. Nor is a
            // gather asked again before the sieve has found what it finds
            // in the CPU seconds this one took, at the run's mean so far:
            // that aims at gathers that come up short costing no more than
            // the sieving between them, later relations costing what they
            // cost.
            Ending::Shortfall { rows, columns } => {
                let missing = columns.saturating_add(1).saturating_sub(*rows);
                self.short(job, missing.max(self.sieved_in(seconds)));
            }
            Ending::Forecast {
                seen,
                found,
                needed,
            } => {
                self.released.remove(&job);
                if let Kind::Forecast { lines } = job.kind {
                    self.note_forecast(
                        Forecast {
                            seen: *seen,
                            found: *found,
                            needed: *needed,
                        },
                        lines,
                    );
                }
                // After a gather that made no answer the forecast, shown
                // wrong once, refuses none: the retry's wait admits the
                // next, and its matrix says.
                if (found >= needed || self.ask.retry != 0) && self.phase == Phase::Sieving {
                    self.phase = Phase::Gathering { forecast: attempt };
                }
            }
            Ending::Dropped | Ending::Abandoned => {}
        }
    }

    /// The relations the sieve finds in `seconds` of CPU at the run's mean
    /// so far, over the results kept whose cost is known; nought where no
    /// cost is known.
    fn sieved_in(&self, seconds: f64) -> u64 {
        let (cost, lines) = self
            .attempts
            .values()
            .filter(|record| {
                record.fate == Fate::Kept
                    && record.job.kind.interval().is_some()
                    && record.seconds.is_finite()
            })
            .fold((0.0, 0), |(cost, lines), record| {
                (cost + record.seconds, lines + record.lines)
            });
        if cost > 0.0 && seconds.is_finite() {
            (seconds * lines as f64 / cost) as u64
        } else {
            0
        }
    }

    /// A gather made no matrix, or a lane found no split and no lane is
    /// left: the sieve goes on, and no forecast is asked before the harvest
    /// has `more` relations beyond those the gather read, one at the least.
    fn short(&mut self, job: Job, more: u64) {
        let short = match (self.phase.clone(), job.kind) {
            (Phase::Gathering { forecast }, Kind::Gather) => forecast == job.over,
            (Phase::Rooting { batch }, Kind::Lane { of, .. }) => {
                batch == job.over
                    && (1..=of).all(|lane| {
                        let job = Job {
                            kind: Kind::Lane { lane, of },
                            over: batch,
                        };
                        self.attempts_of(job)
                            .any(|(_, record)| record.fate == Fate::Ended(Ending::NotEnough))
                    })
            }
            _ => false,
        };
        if short {
            self.ask.retry = self.ask.gathered.saturating_add(more.max(1));
            self.phase = Phase::Sieving;
        }
    }

    /// The next forecast's due point from this one, asked over `asked`
    /// lines exactly: the lines where the distinct count, growing as it
    /// grew since the last forecast, meets what is needed. `seen` is a
    /// sample's estimate, so it says how the harvest grew and never where
    /// it stands.
    ///
    /// The first forecast has no growth to read, nor has one whose
    /// distinct count did not grow: its due point is its own shortfall in
    /// lines, as if each line to come were a new relation. That is an
    /// optimistic target and no bound, the need and the distinct count
    /// both being estimates a later sample revises. The share of its own
    /// lines that are distinct says nothing of the lines to come: a
    /// harvest's first range is of the smallest special `q`, which find
    /// one relation many times over or, sampled thinly, none twice.
    fn note_forecast(&mut self, forecast: Forecast, asked: u64) {
        let before = self.ask.forecast.replace(forecast);
        self.ask.asked = asked;
        if forecast.found >= forecast.needed {
            return;
        }
        let short = u128::from(forecast.needed - forecast.found);
        let growth = before
            .map(|before| {
                (
                    forecast.seen.saturating_sub(before.seen),
                    forecast.found.saturating_sub(before.found),
                )
            })
            .filter(|&(_, found)| found > 0);
        self.ask.optimistic = growth.is_none();
        let more = growth.map_or(short, |(seen, found)| {
            short * u128::from(seen) / u128::from(found)
        });
        // Past this ask's harvest always: a whole line, however the
        // division floors, and estimates from different samples need not
        // grow as exact counts do. Past a `u64`, never.
        self.ask.predicted = asked.saturating_add(u64::try_from(more).unwrap_or(u64::MAX).max(1));
    }

    /// The next attempt's number: one past the last, the attempts being
    /// numbered in order, the given plan's 0 first where there is one.
    #[must_use]
    pub fn next_attempt(&self) -> Attempt {
        self.attempts.keys().next_back().map_or(1, |last| last + 1)
    }

    /// The attempt whose output answers `job`.
    pub(super) fn kept(&self, job: Job) -> Option<Attempt> {
        self.attempts_of(job)
            .find(|(_, record)| record.fate == Fate::Kept)
            .map(|(k, _)| k)
    }

    /// The attempt of the plan's files, once one is kept and not yet the
    /// run's.
    pub(super) fn plan_kept(&self) -> Option<Attempt> {
        if self.plan.is_some() {
            return None;
        }
        self.kept(Job {
            kind: Kind::Race,
            over: 0,
        })
    }

    /// The run's cost: every known attempt's seconds, and the attempts whose
    /// cost is unknown: lost, on a host that could not read its clock, or,
    /// once the run has ended, still assigned, as its losing lanes are.
    #[must_use]
    pub fn cost(&self) -> Cost {
        let ended = matches!(self.phase, Phase::Answered(_) | Phase::Aborted);
        Cost {
            seconds: self
                .attempts
                .values()
                .map(|record| record.seconds)
                .filter(|seconds| !seconds.is_nan())
                .sum(),
            unknown: self
                .attempts
                .iter()
                .filter(|(_, record)| {
                    record.seconds.is_nan()
                        || record.fate == Fate::Lost
                        || (ended && record.fate == Fate::Assigned)
                })
                .map(|(k, _)| *k)
                .collect(),
            held: self.held.clone(),
        }
    }

    /// The jobs held for the operator released, each with why, for one
    /// more attempt each: held again at its first loss or failure.
    pub(in crate::run) fn release_held(&mut self) -> Vec<(Job, String)> {
        let released: Vec<(Job, String)> = std::mem::take(&mut self.held).into_iter().collect();
        self.released.extend(released.iter().map(|(job, _)| *job));
        released
    }

    /// Whether the sieve is held.
    #[must_use]
    pub fn holding(&self) -> bool {
        !matches!(self.phase, Phase::Planning | Phase::Sieving)
    }
}

/// The run's cost as section 7 counts it.
#[derive(Clone, PartialEq, Debug)]
pub struct Cost {
    /// User seconds of the attempts whose cost is known, each counted once.
    pub seconds: f64,
    /// Attempts whose cost is unknown.
    pub unknown: Vec<Attempt>,
    /// Jobs held for the operator, with why.
    pub held: BTreeMap<Job, String>,
}
