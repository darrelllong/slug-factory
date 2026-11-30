//! The one thing to do next, a function of the fold and of what is live.

use crate::gnfs::config::CONFIG;
use std::collections::BTreeMap;

use super::super::budget::{fits, Space};
use super::super::record::{Attempt, Ending, Job, Kind, Line, Solver};
use super::fold::{holds, Run};
use super::live::Live;
use super::{output, Fate, Options, Phase, Record, RESULT};

/// The one thing to do next. Each changes what comes next once it is done;
/// one that fails changes nothing, and is next again.
#[derive(Clone, PartialEq, Debug)]
pub enum Action {
    /// `drop` said for an output the store already holds.
    SayDrop {
        /// The host.
        host: String,
        /// The attempt.
        attempt: Attempt,
    },
    /// A line heard committed.
    Commit(Line),
    /// The plan in `attempt` read and made the run's.
    Plan {
        /// The attempt.
        attempt: Attempt,
    },
    /// The rename of a committed take done.
    Publish {
        /// The attempt.
        attempt: Attempt,
    },
    /// An output nothing will read again removed.
    Retire {
        /// The attempt.
        attempt: Attempt,
    },
    /// An attempt found lost.
    Lose {
        /// The attempt.
        attempt: Attempt,
    },
    /// An offered output nothing wants ended and removed.
    Drop {
        /// The attempt.
        attempt: Attempt,
    },
    /// An offered output's take committed.
    Take {
        /// The attempt.
        attempt: Attempt,
    },
    /// The plan told to a session.
    Tell {
        /// The host.
        host: String,
    },
    /// Work assigned.
    Assign {
        /// The host.
        host: String,
        /// The job.
        job: Job,
        /// The bytes its output may take.
        room: u64,
        /// Its inputs, by path from the run's directory.
        inputs: Vec<String>,
    },
}

/// What is done with an output a worker has finished.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Verdict {
    /// Another attempt did its work, or the run no longer wants it.
    Drop,
    /// It stays with its worker until there is room.
    Wait,
    /// It is taken.
    Take,
}

/// A run, what is live and the limits, for deciding what is next.
pub struct Turn<'a> {
    /// The fold.
    pub run: &'a Run,
    /// What is live.
    pub live: &'a Live,
    /// The operator's options.
    pub options: &'a Options,
    /// The caps; the counts in it are the fold's.
    pub space: Space,
}

impl Turn<'_> {
    /// What is next, or `None` until something is heard; nothing once the
    /// run has ended, its answer being its last line.
    #[must_use]
    pub fn next(&self) -> Option<Action> {
        let (run, live) = (self.run, self.live);
        if matches!(run.phase, Phase::Answered(_) | Phase::Aborted) {
            return None;
        }
        if let Some((host, attempt)) = live.drops.front() {
            return Some(Action::SayDrop {
                host: host.clone(),
                attempt: *attempt,
            });
        }
        if let Some(line) = live.reports.front() {
            return Some(Action::Commit(line.clone()));
        }
        if let Some(attempt) = run.plan_kept() {
            return Some(Action::Plan { attempt });
        }
        if let Some(attempt) = run.being_taken() {
            return Some(Action::Publish { attempt });
        }
        if let Some(attempt) = self.superseded() {
            return Some(Action::Retire { attempt });
        }
        if let Some(attempt) = self.lost() {
            return Some(Action::Lose { attempt });
        }
        for (k, offer) in &live.offers {
            let record = &run.attempts()[k];
            if self.waits(&record.host) {
                continue;
            }
            match self.verdict(*k, record, offer.bytes) {
                Verdict::Drop => return Some(Action::Drop { attempt: *k }),
                Verdict::Take => return Some(Action::Take { attempt: *k }),
                Verdict::Wait => {}
            }
        }
        if live.stopping {
            return None;
        }
        for host in &live.order {
            let state = &live.hosts[host];
            if run.plan.is_some() && state.alive && !state.offering && !state.told {
                return Some(Action::Tell { host: host.clone() });
            }
        }
        for host in &live.order {
            if self.idle(host) && !self.has_offer(host) {
                if let Some((job, inputs)) = self.next_work(host) {
                    return Some(Action::Assign {
                        host: host.clone(),
                        job,
                        room: self.room(job.kind),
                        inputs,
                    });
                }
            }
        }
        // A host in a sieve range is told the ranges it goes on to, so
        // that its threads do not stop at a range's end for its relations
        // to be written and the next range said.
        for host in &live.order {
            if self.sieves_on(host) && !self.has_offer(host) {
                let ahead = self
                    .next_work(host)
                    .filter(|(job, _)| job.kind.interval().is_some());
                if let Some((job, inputs)) = ahead {
                    return Some(Action::Assign {
                        host: host.clone(),
                        job,
                        room: self.room(job.kind),
                        inputs,
                    });
                }
            }
        }
        None
    }

    /// Whether `host` is in a sieve range with fewer in hand than
    /// the options allow (`CONFIG.run.ranges_in_hand` in a run).
    fn sieves_on(&self, host: &str) -> bool {
        let state = &self.live.hosts[host];
        let sieving = state.busy.is_some_and(|k| {
            self.run
                .attempts()
                .get(&k)
                .is_some_and(|record| record.job.kind.interval().is_some())
        });
        state.alive
            && !state.offering
            && sieving
            && (1 + state.ahead.len() as u64) < self.options.in_hand
    }

    /// A sequence replaced by a longer one, or an invalid generator
    /// result the operator has released for retry.
    fn superseded(&self) -> Option<Attempt> {
        let kept = || {
            self.run
                .stages()
                .filter(|(_, record)| record.fate == Fate::Kept)
        };
        let longest = |slice: u64, over: Attempt| {
            kept()
                .filter(|(_, record)| record.job.over == over)
                .filter_map(|(_, record)| match record.job.kind {
                    Kind::Sequence { slice: s, terms } if s == slice => Some(terms),
                    _ => None,
                })
                .max()
        };
        kept()
            .find(|(_, record)| match record.job.kind {
                Kind::Sequence { slice, terms } => {
                    longest(slice, record.job.over).is_some_and(|most| terms < most)
                }
                Kind::Generators { terms } => {
                    record.lines > 0
                        && record.lines <= terms
                        && self.wanted(record.job)
                        && !self.run.held.contains_key(&record.job)
                }
                _ => false,
            })
            .map(|(k, _)| k)
    }

    /// An attempt sent before its host's session and not offered by it.
    fn lost(&self) -> Option<Attempt> {
        self.run
            .assigned()
            .find(|(k, record)| {
                !self.live.offers.contains_key(k)
                    && self.live.hosts.get(&record.host).is_some_and(|host| {
                        host.alive
                            && !host.offering
                            && self.live.sent_in.get(k).copied().unwrap_or(0) < host.session
                    })
            })
            .map(|(k, _)| k)
    }

    /// The attempts whose outputs are not yet the store's or nobody's:
    /// those offered, whatever the journal last said of them, and those
    /// assigned, each once.
    fn undecided(&self) -> impl Iterator<Item = (Attempt, &Record)> {
        let offered = self
            .live
            .offers
            .keys()
            .filter_map(|k| self.run.attempts().get(k).map(|record| (*k, record)));
        let assigned = self
            .run
            .assigned()
            .filter(|(k, _)| !self.live.offers.contains_key(k));
        offered.chain(assigned)
    }

    /// Whether a decision on `host`'s offers waits for the host: a host of
    /// this run still sending its opening offers. Offers already heard
    /// can be taken after the session ends.
    fn waits(&self, host: &str) -> bool {
        self.live
            .hosts
            .get(host)
            .is_some_and(|state| state.alive && state.offering)
    }

    fn idle(&self, host: &str) -> bool {
        let state = &self.live.hosts[host];
        state.alive && !state.offering && state.busy.is_none()
    }

    fn has_offer(&self, host: &str) -> bool {
        self.live
            .offers
            .keys()
            .any(|k| self.run.attempts()[k].host == host)
    }

    /// Whether attempt `k`'s output of `bytes` could not be admitted now.
    #[must_use]
    pub fn stays(&self, k: Attempt, bytes: u64) -> bool {
        self.verdict(k, &self.run.attempts()[&k], bytes) == Verdict::Wait
    }

    /// What is done with attempt `k`'s output of `bytes`: dropped where its
    /// job is done by another or the run no longer wants it, else
    /// taken where the space admits it.
    fn verdict(&self, k: Attempt, record: &Record, bytes: u64) -> Verdict {
        let done_by_another = self.run.attempts_of(record.job).any(|(other, candidate)| {
            other != k && matches!(candidate.fate, Fate::Kept | Fate::Taking)
        });
        if done_by_another || !self.wanted(record.job) {
            return Verdict::Drop;
        }
        let admitted = if record.job.kind.is_result() {
            self.space
                .admits_result(bytes, self.pending_estimates(Some(k)))
        } else {
            self.space.admits(bytes)
        };
        if admitted {
            Verdict::Take
        } else {
            Verdict::Wait
        }
    }

    /// Whether an output of `job` still answers what the run wants.
    pub(in crate::run) fn wanted(&self, job: Job) -> bool {
        match (job.kind, &self.run.phase) {
            (Kind::Sieve { .. }, _) => true,
            (Kind::Search { .. } | Kind::Price | Kind::Race, phase) => *phase == Phase::Planning,
            (Kind::Gather, Phase::Gathering { forecast }) => job.over == *forecast,
            (Kind::Lane { .. }, Phase::Rooting { batch }) => job.over == *batch,
            (
                Kind::Sequence { terms, .. } | Kind::Generators { terms },
                Phase::Solving { matrix, target },
            ) => job.over == *matrix && terms == *target,
            (Kind::Solution { .. } | Kind::Batch, Phase::Solving { matrix, .. }) => {
                job.over == *matrix
            }
            _ => false,
        }
    }

    /// Whether `job` has an attempt in hand, offered, on its way or kept.
    fn in_hand(&self, job: Job) -> bool {
        self.run
            .attempts_of(job)
            .any(|(k, record)| holds(&record.fate) || self.live.offers.contains_key(&k))
    }

    /// Whether `host` may be given `job` now: none in hand, and the host
    /// not barred from it.
    fn open_to(&self, host: &str, job: Job) -> bool {
        !self.in_hand(job) && self.may_take(host, job)
    }

    /// Whether `host` may take `job`: not held, and not ended `no-space`
    /// there with no more room than now. A gather's size does not shrink
    /// with its forecast: a host that could not keep one is barred from
    /// every gather until there is more room.
    fn may_take(&self, host: &str, job: Job) -> bool {
        if self.run.held.contains_key(&job) {
            return false;
        }
        let room = self.room(job.kind);
        let same =
            |other: &Job| *other == job || (job.kind == Kind::Gather && other.kind == Kind::Gather);
        self.run
            .no_space
            .iter()
            .all(|((there, other), &under)| there != host || !same(other) || room > under)
    }

    /// The bytes the next attempt's output may take: what the allowance
    /// leaves over what is held, offered and given to attempts undecided,
    /// a share among the hosts with none undecided; for a sieve range, a
    /// share among the ranges the hosts may yet be given, each host having
    /// `CONFIG.run.ranges_in_hand` at the most. One volume is counted
    /// once however many hosts write to it, and a host whose session died
    /// keeps its grant until the next session's offers decide the attempt,
    /// its host's lock keeping any old writer from outliving that. An
    /// abandoned attempt's grant is released: the operator said its host
    /// is gone and the store found nothing of it, and a gather alone on a
    /// volume is granted the whole of it, which kept for good would starve
    /// every gather after.
    pub(in crate::run) fn room(&self, kind: Kind) -> u64 {
        if matches!(kind, Kind::Forecast { .. }) {
            return 0;
        }
        let mut promised = self.space.results.saturating_add(self.space.other);
        let mut waiting: BTreeMap<&String, u64> = BTreeMap::new();
        for (k, record) in self.undecided() {
            if matches!(record.job.kind, Kind::Forecast { .. }) {
                continue;
            }
            if let Some(offer) = self.live.offers.get(&k) {
                promised = promised.saturating_add(offer.bytes);
            } else {
                promised = promised.saturating_add(record.room);
                *waiting.entry(&record.host).or_default() += 1;
            }
        }
        let in_hand = |host: &String| waiting.get(host).copied().unwrap_or(0);
        let shares: u64 = if kind.interval().is_some() {
            let most = self.options.in_hand.max(1);
            self.live
                .order
                .iter()
                .map(|host| most.saturating_sub(in_hand(host)))
                .sum()
        } else {
            self.live
                .order
                .iter()
                .filter(|host| in_hand(host) == 0)
                .count() as u64
        };
        self.space.allowance().saturating_sub(promised) / shares.max(1)
    }

    /// The estimate of `job`'s interval at the bytes a `q` of the last
    /// result that had relations; past a `u64`, a `u64`, which nothing
    /// admits.
    fn estimate_of_job(&self, job: Job) -> u64 {
        job.kind
            .interval()
            .map_or(0, |(a, b)| (b - a).saturating_mul(self.run.bytes_per_q))
    }

    /// The bytes of offered intervals and estimates of those still running,
    /// excluding the attempt being admitted.
    fn pending_estimates(&self, except: Option<Attempt>) -> u64 {
        self.undecided()
            .filter(|(k, _)| Some(*k) != except)
            .fold(0, |sum, (k, record)| {
                let bytes = self
                    .live
                    .offers
                    .get(&k)
                    .map_or_else(|| self.estimate_of_job(record.job), |offer| offer.bytes);
                sum.saturating_add(bytes)
            })
    }

    /// The work for an idle host, by phase.
    fn next_work(&self, host: &str) -> Option<(Job, Vec<String>)> {
        match self.run.phase {
            Phase::Planning => self.planning_work(host),
            Phase::Sieving => self.sieving_work(host),
            Phase::Gathering { forecast } => {
                let job = Job {
                    kind: Kind::Gather,
                    over: forecast,
                };
                self.open_to(host, job).then(|| (job, self.results()))
            }
            Phase::Solving { matrix, target } => self.solving_work(host, matrix, target),
            Phase::Rooting { batch } => self.rooting_work(host, batch),
            Phase::Answered(_) | Phase::Aborted => None,
        }
    }

    /// The result files, in `q` order.
    fn results(&self) -> Vec<String> {
        let mut results: Vec<(u64, Attempt)> = self
            .run
            .attempts()
            .iter()
            .filter(|(_, record)| record.fate == Fate::Kept)
            .filter_map(|(k, record)| record.job.kind.interval().map(|(a, _)| (a, *k)))
            .collect();
        results.sort_unstable();
        results
            .into_iter()
            .map(|(_, k)| format!("{}/{RESULT}", output(k)))
            .collect()
    }

    /// The round the search is in, by the pricing that asked for it, 0
    /// for the first; `None` once a pricing has asked for no block. The
    /// latest kept pricing says: one whose lines are special primes asked
    /// for begins a round, and one with none ends the search.
    pub(in crate::run) fn round(&self) -> Option<Attempt> {
        let last = self
            .run
            .stages()
            .filter(|(_, record)| record.job.kind == Kind::Price && record.fate == Fate::Kept)
            .last();
        match last {
            None => Some(0),
            Some((k, record)) if record.lines > 0 => Some(k),
            Some(_) => None,
        }
    }

    /// The search slices of `round`, dividing every leading coefficient to
    /// the largest, each in one slice: one a host, equally wide, until the
    /// journal names one of the round; then that width stands whatever
    /// hosts a resume has, so no slice is cut differently from one already
    /// searched.
    pub(in crate::run) fn slices(&self, round: Attempt) -> Vec<Job> {
        let named = self
            .run
            .stages()
            .find_map(|(_, record)| match record.job.kind {
                Kind::Search { lo, hi } if record.job.over == round => Some(hi - lo),
                _ => None,
            });
        let whole = self.options.leading.saturating_add(1);
        let width = named.unwrap_or_else(|| whole.div_ceil(self.live.order.len() as u64));
        (0..whole.div_ceil(width))
            .map(|slice| Job {
                kind: Kind::Search {
                    lo: slice * width,
                    hi: (slice + 1).saturating_mul(width),
                },
                over: round,
            })
            .collect()
    }

    /// The outputs kept of the stages `kind` picks, by attempt.
    fn kept_outputs(&self, kind: impl Fn(Kind) -> bool) -> Vec<String> {
        self.run
            .stages()
            .filter(|(_, record)| record.fate == Fate::Kept && kind(record.job.kind))
            .map(|(k, _)| output(k))
            .collect()
    }

    /// Before the plan, in rounds. A slice of the round without an attempt
    /// in hand or kept, which past the first round reads its block of
    /// special primes from the pricing that asked for it. Every slice of
    /// the round kept, the pricing over every slice so far, with the
    /// pricing that asked for the round, whose projection it takes up. A
    /// pricing having asked for no block, the race over every slice's
    /// finalists. The pricing and the race go where the store is when its
    /// worker is free.
    fn planning_work(&self, host: &str) -> Option<(Job, Vec<String>)> {
        let local = &self.live.order[0];
        let by_the_store = host == local || !self.idle(local);
        let searched = || self.kept_outputs(|kind| matches!(kind, Kind::Search { .. }));
        let Some(round) = self.round() else {
            let job = Job {
                kind: Kind::Race,
                over: 0,
            };
            return (by_the_store && self.open_to(host, job)).then(|| (job, searched()));
        };
        let slices = self.slices(round);
        if let Some(job) = slices.iter().find(|job| self.open_to(host, **job)) {
            let asked = (round != 0).then(|| output(round));
            return Some((*job, asked.into_iter().collect()));
        }
        if !slices.iter().all(|job| self.run.kept(*job).is_some()) {
            return None;
        }
        let job = Job {
            kind: Kind::Price,
            over: round,
        };
        (by_the_store && self.open_to(host, job)).then(|| {
            let mut inputs = searched();
            inputs.extend((round != 0).then(|| output(round)));
            (job, inputs)
        })
    }

    /// The forecast when it is due, on the coordinator's own host; else an
    /// interval, the lowest hole first.
    fn sieving_work(&self, host: &str) -> Option<(Job, Vec<String>)> {
        let plan = self.run.plan?;
        if host == self.live.order[0] && self.forecast_due() {
            let job = Job {
                kind: Kind::Forecast {
                    lines: self.run.lines,
                },
                over: plan,
            };
            if self.open_to(host, job) {
                return Some((job, self.results()));
            }
        }
        let job = self.next_interval(host, plan)?;
        if self.room(job.kind) == 0 {
            return None;
        }
        let estimate = self.estimate_of_job(job);
        fits(
            &[self.space.results, self.pending_estimates(None), estimate],
            self.space.results_cap,
        )
        .then_some((job, Vec::new()))
    }

    /// Whether the forecast is due: the relations kept have reached the
    /// first ask and the prediction; or, once a gather has made no answer,
    /// the relations its retry waits for, a forecast's prediction then
    /// deciding nothing, as its numbers do not.
    fn forecast_due(&self) -> bool {
        let (lines, ask) = (self.run.lines, self.run.ask);
        if lines == 0
            || lines <= ask.asked
            || lines < self.options.first_ask
            || self.run.held.keys().any(|job| {
                matches!(job.kind, Kind::Forecast { .. }) && Some(job.over) == self.run.plan
            })
        {
            return false;
        }
        lines
            >= if ask.retry != 0 {
                ask.retry
            } else {
                ask.predicted
            }
    }

    /// The lowest hole `host` may take, else the next interval above the
    /// highest, where `host` may take it. The holes are the fold's, in the
    /// order of their intervals; one offered since is in hand all the same.
    fn next_interval(&self, host: &str, plan: Attempt) -> Option<Job> {
        if let Some(hole) = self.run.holes().find(|job| self.open_to(host, *job)) {
            return Some(hole);
        }
        if self.enough_in_hand() {
            return None;
        }
        let highest = self.run.highest;
        let job = Job {
            kind: Kind::Sieve {
                a: highest,
                b: highest.checked_add(self.width())?,
            },
            over: plan,
        };
        self.may_take(host, job).then_some(job)
    }

    /// Whether the relations kept and those estimated in the ranges in
    /// hand, at the yield of the last that had any, reach where the
    /// forecast expects enough, both of them estimates: the next ask, when
    /// those ranges are in, then says. Never with neither a range nor an
    /// ask in hand, so that the sieve is not held waiting on an ask that
    /// nothing will bring; nor after a matrix came up short, when the
    /// forecast has been shown wrong; nor where the prediction is a
    /// forecast's optimistic target, which is no expectation of enough.
    pub(in crate::run) fn enough_in_hand(&self) -> bool {
        let ask = self.run.ask;
        if ask.predicted == 0 || ask.retry != 0 || ask.optimistic {
            return false;
        }
        let Some((spanned, found)) = self.run.last_result else {
            return false;
        };
        let in_hand = self
            .undecided()
            .filter_map(|(_, record)| record.job.kind.interval())
            .map(|(a, b)| u128::from(b - a) * u128::from(found) / u128::from(spanned))
            .fold(0u64, |sum, more| {
                sum.saturating_add(u64::try_from(more).unwrap_or(u64::MAX))
            });
        let asking = self
            .run
            .assigned()
            .any(|(_, record)| matches!(record.job.kind, Kind::Forecast { .. }));
        (in_hand > 0 || asking) && self.run.lines.saturating_add(in_hand) >= ask.predicted
    }

    /// The ranges the relations needed are divided into: `CONFIG.run.ranges`, or
    /// `CONFIG.run.ranges_a_host` for each host where that is more.
    fn ranges(&self) -> u64 {
        CONFIG.run.ranges.max(
            CONFIG
                .run
                .ranges_a_host
                .saturating_mul(self.live.order.len() as u64),
        )
    }

    /// The next interval's width: the first intervals' until a result with
    /// relations and a forecast exist, then the relations needed over
    /// [`Self::ranges`] at the yield a `q` of the last result that had
    /// relations, within a factor of four of that result's width.
    pub(in crate::run) fn width(&self) -> u64 {
        match (self.run.last_result, self.run.ask.forecast) {
            (Some((spanned, found)), Some(forecast)) => {
                let width = u128::from(forecast.needed / self.ranges()) * u128::from(spanned)
                    / u128::from(found);
                let width = u64::try_from(width).unwrap_or(u64::MAX);
                width.clamp((spanned / 4).max(1), spanned.saturating_mul(4))
            }
            // A span across the hosts, however many: more of them do not
            // know sooner how much is needed.
            _ if self.options.width == 0 => {
                (self.run.first_q / 4 / self.live.order.len() as u64).max(1)
            }
            _ => self.options.width,
        }
    }

    /// The first stage of the solve not kept that `host` may take. The
    /// sequences at the target, then the generators, then the solutions,
    /// then the batch: each kind waits for every stage of the one before.
    fn solving_work(&self, host: &str, matrix: Attempt, target: u64) -> Option<(Job, Vec<String>)> {
        let Solver::Wiedemann { slices } = self.run.solver else {
            return None;
        };
        let job = |kind| Job { kind, over: matrix };
        let open = |jobs: Vec<(Job, Vec<String>)>| {
            jobs.into_iter().find(|(job, _)| self.open_to(host, *job))
        };
        let sequences: Vec<Job> = (0..slices)
            .map(|slice| {
                job(Kind::Sequence {
                    slice,
                    terms: target,
                })
            })
            .collect();
        let kept: Option<Vec<Attempt>> = sequences.iter().map(|job| self.run.kept(*job)).collect();
        let Some(kept) = kept else {
            let missing = sequences
                .iter()
                .filter(|job| self.run.kept(**job).is_none())
                .map(|job| (*job, self.sequence_inputs(*job, matrix, target)));
            return open(missing.collect());
        };
        let generators = job(Kind::Generators { terms: target });
        let Some(settled) = self.run.kept(generators) else {
            let mut inputs = vec![output(matrix)];
            inputs.extend(kept.into_iter().map(output));
            // They go on from their last iteration, the one that wanted
            // this target.
            inputs.extend(self.iteration(matrix, target).map(output));
            return open(vec![(generators, inputs)]);
        };
        // Kept wanting more than it had, the target has moved; wanting no
        // more than it had, it is held.
        if self.run.attempts()[&settled].lines > 0 {
            return None;
        }
        let solutions: Vec<Job> = (0..slices)
            .map(|slice| job(Kind::Solution { slice }))
            .collect();
        let kept: Option<Vec<Attempt>> = solutions.iter().map(|job| self.run.kept(*job)).collect();
        let Some(kept) = kept else {
            let inputs = vec![output(matrix), output(settled)];
            let missing = solutions
                .iter()
                .filter(|job| self.run.kept(**job).is_none())
                .map(|job| (*job, inputs.clone()));
            return open(missing.collect());
        };
        let mut inputs = vec![output(matrix)];
        inputs.extend(kept.into_iter().map(output));
        open(vec![(job(Kind::Batch), inputs)])
    }

    /// A sequence's inputs: the matrix, and its slice's longest output
    /// short of the target, so that it is extended and never begun again.
    fn sequence_inputs(&self, job: Job, matrix: Attempt, target: u64) -> Vec<String> {
        let Kind::Sequence { slice, .. } = job.kind else {
            return Vec::new();
        };
        let prior = self
            .run
            .stages()
            .filter(|(_, record)| record.fate == Fate::Kept && record.job.over == matrix)
            .filter_map(|(k, record)| match record.job.kind {
                Kind::Sequence { slice: s, terms } if s == slice && terms < target => {
                    Some((terms, k))
                }
                _ => None,
            })
            .max();
        let mut inputs = vec![output(matrix)];
        inputs.extend(prior.map(|(_, k)| output(k)));
        inputs
    }

    /// The generators' kept iteration that wanted `target` terms.
    fn iteration(&self, matrix: Attempt, target: u64) -> Option<Attempt> {
        self.run
            .stages()
            .find(|(_, record)| {
                record.fate == Fate::Kept
                    && record.job.over == matrix
                    && matches!(record.job.kind, Kind::Generators { .. })
                    && record.lines == target
                    && target > 0
            })
            .map(|(k, _)| k)
    }

    /// A lane of the batch no host has in hand and none has finished,
    /// this host's own by its place first. The lanes divide among the
    /// hosts the batch began with, whatever hosts a resume has.
    fn rooting_work(&self, host: &str, batch: Attempt) -> Option<(Job, Vec<String>)> {
        let begun = self
            .run
            .stages()
            .find_map(|(_, record)| match record.job.kind {
                Kind::Lane { of, .. } if record.job.over == batch => Some(of),
                _ => None,
            });
        let hosts = self.live.order.len() as u64;
        let of = begun.unwrap_or(hosts);
        let own = self
            .live
            .order
            .iter()
            .position(|name| name == host)
            .map_or(1, |place| place as u64 + 1);
        let job = |lane| Job {
            kind: Kind::Lane { lane, of },
            over: batch,
        };
        let failed = |lane| {
            self.run
                .attempts_of(job(lane))
                .any(|(_, record)| record.fate == Fate::Ended(Ending::NotEnough))
        };
        std::iter::once(own)
            .chain(1..=of)
            .filter(|lane| (1..=of).contains(lane))
            .find(|&lane| !failed(lane) && self.open_to(host, job(lane)))
            .map(|lane| (job(lane), vec![output(batch)]))
    }
}

/// The attempts undecided on hosts a start was not given, which nothing
/// there can settle: their session will not come, and their writer may
/// still be alive.
#[must_use]
pub fn stranded(run: &Run, live: &Live) -> Vec<(Attempt, String)> {
    run.assigned()
        .filter(|(k, record)| {
            !live.offers.contains_key(k) && !live.hosts.contains_key(&record.host)
        })
        .map(|(k, record)| (k, record.host.clone()))
        .collect()
}
