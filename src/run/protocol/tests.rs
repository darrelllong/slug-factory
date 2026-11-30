//! Section 8's tests for the coordinator, over a store in memory that can
//! refuse or stop and sessions scripted by the test, no hosts and no
//! sleeping.

use std::collections::BTreeMap;

use super::super::record::{Kind, Solver};
use super::super::state::{Fate, Phase};
use super::*;

const N: &str = "91";

/// A store in memory: the journal, and what the moves it names did.
#[derive(Clone)]
struct Memory {
    journal: Vec<Line>,
    /// The journal's lines a store begins with: a test counts past them.
    seeded: usize,
    /// Outputs in the store, by attempt, and their bytes.
    outputs: BTreeMap<Attempt, u64>,
    free: u64,
    refusing: bool,
    /// Whether the rename alone is refused, the journal taking lines.
    rename_refused: bool,
    /// Complete outputs left in the worker directories.
    left: BTreeMap<Attempt, (Header, u64)>,
    /// What reading them refuses with.
    left_fault: Option<String>,
    /// Whether removing them is refused.
    discard_fault: bool,
}

impl Memory {
    /// A store with a plan whose first `q` is 100.
    fn new(free: u64) -> Self {
        Self::with(free, Solver::Lanczos, true)
    }

    fn with(free: u64, solver: Solver, planned: bool) -> Self {
        let mut journal = vec![Line::Run {
            id: RUN,
            n: N.to_owned(),
            solver,
        }];
        if planned {
            journal.push(Line::Given {
                seconds: 0.0,
                host: "a".to_owned(),
                bytes: 0,
            });
            journal.push(Line::Planned {
                attempt: 0,
                first_q: 100,
            });
        }
        Self {
            seeded: journal.len(),
            journal,
            outputs: BTreeMap::new(),
            free,
            refusing: false,
            rename_refused: false,
            left: BTreeMap::new(),
            left_fault: None,
            discard_fault: false,
        }
    }

    /// The lines written since the store began.
    fn written(&self) -> &[Line] {
        &self.journal[self.seeded..]
    }

    /// The fold of the journal.
    fn state(&self) -> Run {
        Run::fold(&self.journal).expect("a run's journal")
    }

    /// The results kept, in `q` order.
    fn intervals(&self) -> Vec<(u64, u64)> {
        let run = self.state();
        let mut intervals: Vec<(u64, u64)> = run
            .attempts()
            .iter()
            .filter(|(k, _)| self.outputs.contains_key(k))
            .filter_map(|(_, record)| record.job.kind.interval())
            .collect();
        intervals.sort_unstable();
        intervals
    }

    /// Bytes of results held and of the rest.
    fn held(&self) -> (u64, u64) {
        let run = self.state();
        (run.results, run.other)
    }
}

const RUN: RunId = RunId(0x1234);

impl Store for Memory {
    fn run(&self) -> Run {
        self.state()
    }

    fn free(&self) -> u64 {
        self.free
    }

    fn first_q(&self, _attempt: Attempt) -> Result<u64, Refused> {
        Ok(100)
    }

    fn append(&mut self, line: &Line) -> Result<(), Refused> {
        if self.refusing {
            return Err(Refused("no space".to_owned()));
        }
        self.journal.push(line.clone());
        Ok(())
    }

    fn check(&self, _host: &str, _attempt: Attempt, _bytes: u64) -> Result<(), Refused> {
        if self.refusing {
            return Err(Refused("no space".to_owned()));
        }
        Ok(())
    }

    fn publish(&mut self, _host: &str, attempt: Attempt) -> Result<(), Refused> {
        if self.refusing || self.rename_refused {
            return Err(Refused("no space".to_owned()));
        }
        let bytes = self.state().attempts()[&attempt].bytes;
        self.outputs.insert(attempt, bytes);
        Ok(())
    }

    fn left_by(&self, _host: &str, attempt: Attempt) -> Result<Option<(Header, u64)>, Refused> {
        match &self.left_fault {
            Some(why) => Err(Refused(why.clone())),
            None => Ok(self.left.get(&attempt).cloned()),
        }
    }

    fn discard_left(&mut self, _host: &str, attempt: Attempt) -> Result<(), Refused> {
        if self.discard_fault {
            return Err(Refused("busy".to_owned()));
        }
        self.left.remove(&attempt);
        Ok(())
    }

    fn retire(&mut self, attempt: Attempt) -> Result<(), Refused> {
        if self.refusing {
            return Err(Refused("no space".to_owned()));
        }
        self.outputs.remove(&attempt);
        Ok(())
    }
}

/// A forecast's ending.
fn counted(seen: u64, found: u64, needed: u64) -> Ending {
    Ending::Forecast {
        seen,
        found,
        needed,
    }
}

/// A failure's ending.
fn failure(why: &str) -> Ending {
    Ending::Failed {
        why: why.to_owned(),
    }
}

/// The job of a line said, its attempt and its inputs.
fn job_of(say: &Say) -> Option<(Attempt, Kind, Job, &[String])> {
    match say {
        Say::Job { k, job, inputs, .. } => Some((*k, job.kind, *job, inputs)),
        _ => None,
    }
}

/// The gather a line assigns: its attempt and job.
fn gathering(say: &Say) -> Option<(Attempt, Job)> {
    job_of(say)
        .filter(|(_, kind, _, _)| *kind == Kind::Gather)
        .map(|(k, _, job, _)| (k, job))
}

fn is_sieve(say: &Say) -> bool {
    job_of(say).is_some_and(|(_, kind, _, _)| kind.interval().is_some())
}

fn is_forecast(say: &Say) -> bool {
    job_of(say).is_some_and(|(_, kind, _, _)| matches!(kind, Kind::Forecast { .. }))
}

fn is_stage(say: &Say) -> bool {
    job_of(say).is_some() && !is_sieve(say) && !is_forecast(say)
}

/// Sessions the test scripts: what each host will say, what was said to it.
#[derive(Default)]
struct Scripted {
    hosts: Vec<String>,
    alive: BTreeMap<String, bool>,
    inbox: BTreeMap<String, Vec<Said>>,
    said: Vec<(String, Say)>,
    /// The plan said to a host, kept apart: every session hears it at its
    /// ready once a plan exists, which the tests of the rest need not see.
    plans: Vec<(String, Vec<String>)>,
    closed: Vec<String>,
}

impl Scripted {
    /// What was said to `host`, left as it is.
    fn peek(&self, host: &str) -> Vec<Say> {
        self.said
            .iter()
            .filter(|(to, _)| to == host)
            .map(|(_, say)| say.clone())
            .collect()
    }

    /// What was said to `host`, taken.
    fn said_to(&mut self, host: &str) -> Vec<Say> {
        let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut self.said)
            .into_iter()
            .partition(|(to, _)| to == host);
        self.said = rest;
        mine.into_iter().map(|(_, say)| say).collect()
    }

    fn hear(&mut self, host: &str, said: Said) {
        self.inbox.entry(host.to_owned()).or_default().push(said);
    }

    /// The session on `host` ends from the worker's side.
    fn kill(&mut self, host: &str) {
        self.alive.insert(host.to_owned(), false);
        self.hear(host, Said::Closed);
    }
}

impl Sessions for Scripted {
    fn start(&mut self, host: &str, _run: RunId) -> bool {
        self.alive.insert(host.to_owned(), true);
        true
    }

    fn heard(&mut self, host: &str) -> Vec<Said> {
        self.inbox.remove(host).unwrap_or_default()
    }

    fn say(&mut self, host: &str, what: &Say) -> bool {
        match what {
            Say::Plan(names) => self.plans.push((host.to_owned(), names.clone())),
            _ => self.said.push((host.to_owned(), what.clone())),
        }
        self.alive.get(host).copied().unwrap_or(false)
    }

    fn close(&mut self, host: &str) {
        self.alive.insert(host.to_owned(), false);
        self.closed.push(host.to_owned());
    }
}

const READY: Said = Said::Ready;

/// The run's options: the forecast far off, so that a test of the sieve
/// sees sieving alone; a test of the forecast brings it near.
fn options() -> Options {
    Options {
        width: 100,
        first_ask: u64::MAX,
        results_cap: None,
        other_cap: None,
        leading: 1_999,
        // One job a host, as these tests script their workers; the ranges
        // told ahead have tests of their own.
        in_hand: 1,
    }
}

/// Polls at the poll's interval that make the retry's wait.
const RETRY_POLLS: u32 = (CONFIG.run.retry_wait.as_secs() / CONFIG.run.poll.as_secs()) as u32;

/// A run under test: the store, the sessions and the coordinator.
struct World {
    store: Memory,
    sessions: Scripted,
    c: Coordinator,
    options: Options,
    /// The clock the polls are given: a poll's interval apart unless a
    /// test says otherwise.
    clock: Duration,
}

impl World {
    fn start(hosts: &[&str], free: u64) -> Self {
        let store = Memory::new(free);
        Self::open(store, hosts)
    }

    fn open(store: Memory, hosts: &[&str]) -> Self {
        Self::open_with(store, hosts, options())
    }

    fn open_with(store: Memory, hosts: &[&str], options: Options) -> Self {
        let hosts: Vec<String> = hosts.iter().map(|host| (*host).to_owned()).collect();
        let c = Coordinator::open(&store, &hosts, options.clone()).expect("the caps fit");
        let sessions = Scripted {
            hosts,
            ..Scripted::default()
        };
        Self {
            store,
            sessions,
            c,
            options,
            clock: Duration::ZERO,
        }
    }

    /// The coordinator dies; a new one resumes over the same store, the
    /// sessions all ended.
    fn crash(self) -> Self {
        let hosts: Vec<&str> = self.sessions.hosts.iter().map(String::as_str).collect();
        Self::open_with(self.store, &hosts, self.options)
    }

    fn poll(&mut self) -> Progress {
        self.poll_after(CONFIG.run.poll)
    }

    /// A poll `wait` after the last: a worker's word brings one sooner
    /// than the interval.
    fn poll_after(&mut self, wait: Duration) -> Progress {
        self.clock += wait;
        self.c.poll(&mut self.store, &mut self.sessions, self.clock)
    }

    /// Every host's session up and ready, with no offers.
    fn up(&mut self) {
        self.poll();
        for host in self.sessions.hosts.clone() {
            self.sessions.hear(&host, READY);
        }
        self.poll();
    }

    fn said_to(&mut self, host: &str) -> Vec<Say> {
        self.sessions.said_to(host)
    }

    /// The sieve assignment said to `host`, if one.
    fn sieve_said_to(&mut self, host: &str) -> Option<(Attempt, u64, u64)> {
        self.said_to(host).into_iter().find_map(|say| match say {
            Say::Job { k, job, .. } => job.kind.interval().map(|(a, b)| (k, a, b)),
            _ => None,
        })
    }

    fn done(&mut self, host: &str, k: Attempt, bytes: u64, seconds: f64, lines: u64) {
        self.sessions.hear(
            host,
            Said::Done {
                k,
                bytes,
                seconds,
                lines,
            },
        );
    }

    /// `host` sieves its assignment to the end and the result lands: the
    /// attempt, taken.
    fn sieve_through(&mut self, host: &str, bytes: u64, seconds: f64, lines: u64) -> Attempt {
        let (k, _, _) = self.sieve_said_to(host).expect("a sieve assigned");
        self.land(host, k, bytes, seconds, lines);
        k
    }

    /// Attempt `k` on `host` ends with its output, which is taken, the host
    /// then served its next work.
    fn land(&mut self, host: &str, k: Attempt, bytes: u64, seconds: f64, lines: u64) {
        self.done(host, k, bytes, seconds, lines);
        self.poll();
        let mut said = self.said_to(host);
        assert_eq!(said.first(), Some(&Say::Drop(k)));
        said.remove(0);
        for say in said {
            self.sessions.said.push((host.to_owned(), say));
        }
    }

    /// The header attempt `k`'s worker would have written.
    fn header(&self, k: Attempt) -> Header {
        let record = &self.c.run.attempts()[&k];
        Header {
            run: RUN,
            n: N.to_owned(),
            attempt: k,
            job: record.job,
            host: record.host.clone(),
            seconds: record.seconds,
            lines: record.lines,
        }
    }

    /// The path of the last attempt of `kind`.
    fn named(&self, kind: Kind) -> String {
        let found = self.c.run.attempts().iter().rev();
        let k = found
            .filter(|(_, record)| record.job.kind == kind)
            .map(|(k, _)| *k)
            .next()
            .expect("an attempt of the kind");
        crate::run::state::output(k)
    }

    /// A line journalled and the run's, as the coordinator's own are.
    fn journal(&mut self, line: &Line) {
        self.store.append(line).expect("journalled");
        self.c.run.apply(line).expect("admitted");
    }

    /// `job` kept by an attempt the coordinator did not send: `bytes` of it.
    fn kept_elsewhere(&mut self, job: Job, bytes: u64) -> Attempt {
        let attempt = self.c.run.next_attempt();
        for line in [
            Line::Assigned {
                attempt,
                job,
                host: "a".to_owned(),
                room: bytes,
            },
            Line::Taking {
                attempt,
                bytes,
                seconds: 0.0,
                lines: 0,
            },
            Line::Taken { attempt },
        ] {
            self.journal(&line);
        }
        attempt
    }

    fn offer(&mut self, host: &str, header: &Header, bytes: u64) {
        self.sessions.hear(
            host,
            Said::Have {
                header: header.clone(),
                bytes,
            },
        );
    }

    fn cost(&self) -> Cost {
        self.c.cost()
    }
}

/// A session that ends from the far side with an attempt in hand leaves a
/// writer that may be alive, until a later session on the host, which its
/// lock makes evidence the writer is gone, says nothing of the attempt.
#[test]
fn a_writer_is_unknown_from_its_sessions_end_to_the_next_session() {
    let mut w = World::start(&["a", "b"], 100_000);
    w.up();
    assert_eq!(w.sieve_said_to("a"), Some((1, 100, 200)));
    assert_eq!(w.sieve_said_to("b"), Some((2, 200, 300)));
    assert!(w.c.unknown_writers().is_empty(), "both sessions up");
    w.sessions.kill("b");
    w.poll();
    assert_eq!(w.c.unknown_writers(), vec!["b".to_owned()]);
    w.sessions.hear("b", READY);
    w.poll();
    assert!(
        w.c.unknown_writers().is_empty(),
        "b's next session is up and attempt 2 is lost: {:?}",
        w.c.run.attempts()[&2].fate
    );
    assert_eq!(w.c.run.attempts()[&2].fate, Fate::Lost);
    // A host given up on the operator's word has nothing to say its
    // writer stopped.
    w.sessions.kill("b");
    w.poll();
    w.c.abandon("b", &mut w.store).expect("journalled");
    assert_eq!(w.c.unknown_writers(), vec!["b".to_owned()]);
}

#[test]
fn holes_keep_their_bounds() {
    let mut w = World::start(&["a", "b"], 100_000);
    w.up();
    assert_eq!(w.sieve_said_to("a"), Some((1, 100, 200)));
    assert_eq!(w.sieve_said_to("b"), Some((2, 200, 300)));
    // b's session dies with [200, 300) in hand; a's result sets a new width.
    w.sessions.kill("b");
    w.land("a", 1, 1_000, 10.0, 50);
    // a is assigned next above the highest; the hole waits for b's next
    // session to say what it holds.
    assert_eq!(w.sieve_said_to("a"), Some((3, 300, 400)));
    w.sessions.hear("b", READY);
    w.poll();
    // b offered nothing: attempt 2 is lost, the hole reassigned with its own
    // bounds as attempt 4.
    assert_eq!(w.sieve_said_to("b"), Some((4, 200, 300)));
    assert_eq!(w.cost().unknown, vec![2]);
    w.land("b", 4, 1_000, 11.0, 50);
    // A late offer of attempt 2 by a new session of b is dropped, with a line.
    let late = Header {
        attempt: 2,
        job: Job {
            kind: Kind::Sieve { a: 200, b: 300 },
            over: 0,
        },
        seconds: 9.0,
        ..w.header(4)
    };
    w.sessions.kill("b");
    w.poll();
    w.offer("b", &late, 1_000);
    w.sessions.hear("b", READY);
    w.poll();
    assert!(w.said_to("b").contains(&Say::Drop(2)));
    assert!(w.store.journal.contains(&Line::Ended {
        attempt: 2,
        seconds: 9.0,
        ending: Ending::Dropped
    }));
    assert_eq!(w.store.intervals(), vec![(100, 200), (200, 300)]);
}

#[test]
fn unique_result_over_budget_is_kept() {
    // 100 free: B is 79, G 11.
    let mut w = World::start(&["a"], 100);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.done("a", k, 150, 5.0, 10);
    w.poll();
    assert_eq!(w.said_to("a"), vec![], "it stays, and nothing is assigned");
    w.poll();
    assert_eq!(w.said_to("a"), vec![]);
    // The allowance is read once; space freed elsewhere is read at a resume.
    w.store.free = 1_000;
    let mut w = w.crash();
    w.poll();
    w.offer(
        "a",
        &Header {
            run: RUN,
            n: N.to_owned(),
            attempt: k,
            job: Job {
                kind: Kind::Sieve { a: 100, b: 200 },
                over: 0,
            },
            host: "a".to_owned(),
            seconds: 5.0,
            lines: 10,
        },
        150,
    );
    w.sessions.hear("a", READY);
    w.poll();
    assert_eq!(w.said_to("a").first(), Some(&Say::Drop(k)));
}

#[test]
fn grants_in_hand_are_counted_once_across_hosts() {
    // One volume of 1 000: the two first grants, 500 each, then a finishes
    // with 200 while b still holds its 500: a's next may take what is
    // left, 300, not half of what is unheld.
    let mut w = World::start(&["a", "b"], 1_000);
    w.c.run.results = 0;
    w.c.run.other = 0;
    w.c.caps = (900, 100);
    w.up();
    let grants = |w: &mut World, host: &str| {
        w.sessions
            .said_to(host)
            .into_iter()
            .find_map(|say| match say {
                Say::Job { k, room, .. } => Some((k, room)),
                _ => None,
            })
    };
    let (ka, first) = grants(&mut w, "a").expect("a's sieve");
    let (kb, second) = grants(&mut w, "b").expect("b's sieve");
    assert_eq!((first, second), (500, 500));
    w.done("a", ka, 200, 1.0, 1);
    w.poll();
    let (kc, third) = grants(&mut w, "a").expect("a's next");
    assert_eq!(third, 300);
    assert_eq!(w.c.run.results + second + third, 1_000);
    // b's session dies with its grant: still reserved, across a crash too,
    // until the next session's offers decide the attempt.
    w.sessions.kill("b");
    w.poll();
    assert_eq!(w.c.turn().room(Kind::Gather), 0);
    let mut w = w.crash();
    assert_eq!(w.c.run.attempts()[&kb].room, 500);
    assert_eq!(
        w.c.turn().room(Kind::Gather),
        w.c.turn().space.allowance() - 200 - 500 - 300
    );
    w.poll();
    w.sessions.hear("a", READY);
    w.sessions.hear("b", READY);
    w.poll();
    assert!(w.cost().unknown.contains(&kb) && w.cost().unknown.contains(&kc));
    assert_eq!(w.c.run.results, 200);
    let granted: u64 =
        w.c.run
            .attempts()
            .values()
            .filter(|record| record.fate == Fate::Assigned)
            .map(|record| record.room)
            .sum();
    assert!(
        w.c.run.results + granted <= w.c.turn().space.allowance(),
        "{granted} granted"
    );
}

#[test]
fn budget_is_a_cap() {
    // 300 free: B is 236, two results of 100.
    let mut w = World::start(&["a", "b"], 300);
    w.up();
    w.sieve_through("a", 100, 1.0, 10);
    // 100 held, 100 estimated for b's interval in hand from a's result:
    // a third interval would pass B, so a is assigned nothing.
    assert_eq!(w.sieve_said_to("a"), None);
    w.sieve_through("b", 100, 1.0, 10);
    assert_eq!(w.sieve_said_to("b"), None);
    assert_eq!(w.c.highest(), 300);
    assert_eq!(w.store.held(), (200, 0));
}

#[test]
fn commit_keeps_the_total() {
    let mut w = World::start(&["a"], 1_000);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("a sieve");
    // The allowance shrinks while the interval is already in flight.
    w.c.run.results = 60;
    w.c.run.other = 90;
    w.c.caps = (100, 50);
    w.done("a", k, 20, 1.0, 1);
    w.poll();
    assert_eq!(w.said_to("a"), vec![], "it stays with its worker");
}

/// A store holding 900 of results with 50 free, resumed with b's attempt
/// over `[200, 300)` in hand: what b then offers, and the answer.
fn resumed_with_900(offered: u64) -> (World, Attempt, Option<Say>) {
    let mut w = World::start(&["a", "b"], 1_000_000);
    w.up();
    let (kb, _, _) = w.sieve_said_to("b").expect("b's sieve");
    w.sieve_through("a", 900, 1.0, 10);
    let mut store = w.store;
    store.free = 50;
    let mut w = World::open(store, &["a", "b"]);
    assert_eq!((w.c.caps.0, w.c.caps.1), (939, 6));
    let offer = Header {
        attempt: kb,
        job: Job {
            kind: Kind::Sieve { a: 200, b: 300 },
            over: 0,
        },
        host: "b".to_owned(),
        ..w.header(1)
    };
    w.poll();
    w.sessions.hear("a", READY);
    w.offer("b", &offer, offered);
    w.sessions.hear("b", READY);
    w.poll();
    let answer = w.said_to("b").first().cloned();
    (w, kb, answer)
}

#[test]
fn resume_keeps_what_it_owns() {
    let (w, kb, answer) = resumed_with_900(36);
    assert_eq!(answer, Some(Say::Drop(kb)));
    assert_eq!(w.store.held(), (936, 0));
    let (mut w, _, answer) = resumed_with_900(40);
    assert_eq!(answer, None);
    w.poll();
    assert_eq!(
        w.said_to("b"),
        vec![],
        "kept until space is freed, nothing assigned"
    );
}

#[test]
fn lost_acknowledgement_counts_once() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.land("a", k, 100, 120.0, 10);
    // The coordinator dies before the drop reaches the worker.
    let mut w = w.crash();
    let header = w.header(k);
    w.poll();
    w.offer("a", &header, 100);
    w.sessions.hear("a", READY);
    w.poll();
    assert!(w.said_to("a").contains(&Say::Drop(k)));
    assert!(w
        .store
        .journal
        .iter()
        .all(|line| !matches!(line, Line::Ended { .. })));
    assert_eq!(w.cost().seconds, 120.0);
}

#[test]
fn identical_costs_are_two_attempts() {
    let mut w = World::start(&["a", "b"], 100_000);
    w.up();
    let (k1, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.sessions.kill("a");
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    let (k2, a, b) = w.sieve_said_to("a").expect("the hole reassigned");
    assert_eq!((a, b), (100, 200));
    w.land("a", k2, 100, 140.0, 10);
    // The first attempt's output turns up late and is dropped, its seconds
    // journalled.
    let late = Header {
        attempt: k1,
        seconds: 140.0,
        ..w.header(k2)
    };
    w.sessions.kill("a");
    w.poll();
    w.offer("a", &late, 100);
    w.sessions.hear("a", READY);
    w.poll();
    assert_eq!(w.cost().seconds, 280.0);
}

#[test]
fn cost_survives_crash() {
    let mut w = World::start(&["a", "b"], 100_000);
    w.up();
    let (k1, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.sessions.kill("a");
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    let (k2, _, _) = w.sieve_said_to("a").expect("the hole reassigned");
    w.land("a", k2, 100, 120.0, 10);
    let late = Header {
        attempt: k1,
        seconds: 140.0,
        ..w.header(k2)
    };
    w.sessions.kill("a");
    w.poll();
    w.offer("a", &late, 100);
    w.sessions.hear("a", READY);
    w.poll();
    assert_eq!(w.cost().seconds, 260.0);
    let w = w.crash();
    assert_eq!(w.cost().seconds, 260.0);
}

#[test]
fn an_unknown_cost_is_named_and_not_summed() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    let (known, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.land("a", known, 100, 2.5, 10);
    let (unread, _, _) = w.sieve_said_to("a").expect("the next interval");
    w.land("a", unread, 100, f64::NAN, 10);
    let cost = w.cost();
    assert_eq!(cost.unknown, vec![unread]);
    assert!(cost.seconds.is_finite());
    assert!(!w.c.run.attempts()[&unread].seconds.is_finite());
}

#[test]
fn loss_is_named_per_attempt() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    let (k1, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.sessions.kill("a");
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    w.sieve_through("a", 100, 10.0, 10);
    assert_eq!(w.cost().unknown, vec![k1]);
    let (k3, _, _) = w.sieve_said_to("a").expect("the next interval");
    let mut w = w.crash();
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    // Still named after another attempt did its work; and the attempt in
    // hand at the death is a loss of its own.
    assert_eq!(w.cost().unknown, vec![k1, k3]);
}

#[test]
fn repeated_loss_holds() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    let mut lost = Vec::new();
    for _ in 0..CONFIG.run.losses_allowed {
        let (k, a, b) = w.sieve_said_to("a").expect("the interval assigned");
        assert_eq!((a, b), (100, 200));
        lost.push(k);
        w.sessions.kill("a");
        w.poll();
        w.sessions.hear("a", READY);
        w.poll();
    }
    // The fourth poll assigns the interval to nobody: the next one instead.
    assert_eq!(w.sieve_said_to("a"), Some((4, 200, 300)));
    let cost = w.cost();
    assert_eq!(cost.unknown, lost);
    assert_eq!(cost.held.len(), 1);
    let mut w = w.crash();
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    assert_eq!(w.cost().held.len(), 1, "the hold survives a restart");
    let (k, a, _) = w.sieve_said_to("a").expect("the next interval");
    assert_ne!(a, 100);
    // Released on the operator's word, the held interval is offered again
    // once the host is free for it.
    let released = w.c.retry_held();
    assert_eq!(released.len(), 1, "{released:?}");
    assert!(w.cost().held.is_empty());
    w.land("a", k, 100, 1.0, 10);
    w.poll();
    assert_eq!(w.sieve_said_to("a").map(|(_, a, _)| a), Some(100));
}

#[test]
fn losses_count_apart_from_endings() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("the interval assigned");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 5.0,
            ending: Ending::NoSpace {
                room: w.c.run.attempts()[&k].room,
            },
        },
    );
    w.poll();
    // Not assigned to a again in the same room: a's next work is the next
    // interval.
    assert_eq!(w.sieve_said_to("a"), Some((2, 200, 300)));
    w.sessions.kill("a");
    w.poll();
    w.c.caps.1 += 1;
    w.sessions.hear("a", READY);
    w.poll();
    // The room grew: the hole [100, 200) first, then three losses of it.
    let mut lost = vec![2];
    for _ in 0..CONFIG.run.losses_allowed {
        let (k, a, _) = w.sieve_said_to("a").expect("the hole assigned");
        assert_eq!(a, 100);
        lost.push(k);
        w.sessions.kill("a");
        w.poll();
        w.sessions.hear("a", READY);
        w.poll();
    }
    let cost = w.cost();
    assert_eq!(cost.unknown, lost);
    assert_eq!(cost.held.len(), 1);
    assert_eq!(cost.seconds, 5.0);
    assert_ne!(w.sieve_said_to("a").map(|(_, a, _)| a), Some(100));
}

#[test]
fn completed_before_crash_is_not_a_loss() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    for _ in 0..2 {
        w.said_to("a");
        w.sessions.kill("a");
        w.poll();
        w.sessions.hear("a", READY);
        w.poll();
    }
    let (k, _, _) = w.sieve_said_to("a").expect("the third attempt");
    assert_eq!(k, 3);
    w.done("a", k, 100, 10.0, 10);
    // The coordinator dies before the take.
    let mut w = w.crash();
    let header = Header {
        run: RUN,
        n: N.to_owned(),
        attempt: k,
        job: Job {
            kind: Kind::Sieve { a: 100, b: 200 },
            over: 0,
        },
        host: "a".to_owned(),
        seconds: 10.0,
        lines: 10,
    };
    w.poll();
    w.offer("a", &header, 100);
    w.sessions.hear("a", READY);
    w.poll();
    assert!(w.store.outputs.contains_key(&k));
    assert_eq!(w.cost().unknown.len(), 2);
    assert!(w.cost().held.is_empty());
}

#[test]
fn polls_a_workers_words_bring_do_not_hasten_the_retry() {
    let mut w = World::start(&["a", "b"], 100_000);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.store.refusing = true;
    w.done("a", k, 100, 10.0, 10);
    w.poll();
    assert_eq!(w.said_to("a"), vec![], "refused: nothing dropped");
    w.store.refusing = false;
    // Forty polls a tenth of a second apart, as forty words from a worker
    // would bring: not one try before the wait.
    for _ in 0..40 {
        w.poll_after(Duration::from_millis(100));
    }
    assert_eq!(w.said_to("a"), vec![], "a try before the wait");
    // The wait passed: the one try.
    w.poll_after(CONFIG.run.retry_wait);
    assert_eq!(w.said_to("a").first(), Some(&Say::Drop(k)));
}

#[test]
fn refused_write_holds() {
    let mut w = World::start(&["a", "b"], 100_000);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.store.refusing = true;
    w.done("a", k, 100, 10.0, 10);
    w.poll();
    assert_eq!(w.said_to("a"), vec![], "nothing dropped, nothing assigned");
    let journal = w.store.journal.len();
    for _ in 0..RETRY_POLLS - 2 {
        w.poll();
    }
    assert_eq!(w.said_to("a"), vec![]);
    assert_eq!(
        w.store.journal.len(),
        journal,
        "nothing written while refused"
    );
    w.store.refusing = false;
    w.poll();
    assert_eq!(
        w.said_to("a"),
        vec![],
        "the store is not probed; the retry waits its interval"
    );
    w.poll();
    assert_eq!(
        w.said_to("a").first(),
        Some(&Say::Drop(k)),
        "the same output, taken at the retry"
    );
    assert_eq!(w.store.outputs.len(), 1);
}

#[test]
fn foreign_output_is_refused() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    w.sieve_through("a", 100, 10.0, 10);
    let foreign = Header {
        run: RunId(99),
        ..w.header(1)
    };
    let other_job = Header {
        job: Job {
            kind: Kind::Gather,
            over: 1,
        },
        attempt: 2,
        ..w.header(1)
    };
    w.sessions.kill("a");
    w.poll();
    w.offer("a", &foreign, 100);
    w.offer("a", &other_job, 100);
    w.sessions.hear("a", READY);
    w.poll();
    let said = w.said_to("a");
    assert!(said.iter().all(is_sieve), "{said:?}");
}

#[test]
fn late_output_cannot_land() {
    let mut w = World::start(&["a", "b"], 100_000);
    w.up();
    let (k1, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.done("a", k1, 100, 10.0, 10);
    // The coordinator dies before it takes the output: nothing of it is
    // in the store.
    let mut w = w.crash();
    assert!(w.store.outputs.is_empty());
    // a's next session offers nothing (the output was lost with the host's
    // disk); b sieves the hole.
    w.poll();
    w.sessions.hear("a", READY);
    w.sessions.hear("b", READY);
    w.poll();
    let held = w.sieve_said_to("b");
    assert!(w.sieve_said_to("a") == Some((3, 100, 200)) || held == Some((3, 100, 200)));
    // b's attempt, in hand when every session died, is a loss too.
    assert_eq!(w.cost().unknown, vec![k1, 2]);
}

#[test]
fn drop_follows_durability() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.store.refusing = true;
    w.done("a", k, 100, 10.0, 10);
    w.poll();
    assert_eq!(w.said_to("a"), vec![], "a take refused: the copy stands");
    assert!(w.store.outputs.is_empty());
    w.store.refusing = false;
    w.poll_after(CONFIG.run.retry_wait);
    assert!(w.store.outputs.contains_key(&k));
    assert_eq!(w.said_to("a").first(), Some(&Say::Drop(k)));
}

#[test]
fn stop_takes_what_it_can() {
    let mut w = World::start(&["a", "b"], 100_000);
    w.up();
    let (ka, _, _) = w.sieve_said_to("a").expect("a sieve");
    let (kb, _, _) = w.sieve_said_to("b").expect("a sieve");
    w.c.stop(&mut w.sessions, w.clock);
    assert_eq!(w.said_to("a"), vec![Say::Stop]);
    assert_eq!(w.said_to("b"), vec![Say::Stop]);
    w.done("a", ka, 100, 1.0, 1);
    w.poll();
    assert_eq!(w.said_to("a"), vec![Say::Drop(ka)]);
    w.store.refusing = true;
    w.done("b", kb, 100, 1.0, 1);
    w.poll();
    assert_eq!(w.said_to("b"), vec![]);
    w.sessions.kill("a");
    w.sessions.kill("b");
    assert_eq!(w.poll(), Progress::Stopped);
    assert_eq!(w.store.outputs.len(), 1);
    w.store.refusing = false;
    let mut w = w.crash();
    let header = Header {
        attempt: kb,
        job: Job {
            kind: Kind::Sieve { a: 200, b: 300 },
            over: 0,
        },
        host: "b".to_owned(),
        ..w.header(ka)
    };
    w.poll();
    w.sessions.hear("a", READY);
    w.offer("b", &header, 100);
    w.sessions.hear("b", READY);
    w.poll();
    assert_eq!(w.said_to("b").first(), Some(&Say::Drop(kb)));
}

#[test]
fn stop_is_bounded() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    w.c.stop(&mut w.sessions, w.clock);
    assert_eq!(w.poll(), Progress::Running);
    assert_eq!(w.poll(), Progress::Stopped);
    assert_eq!(w.sessions.closed, vec!["a".to_owned()]);
}

/// A world whose forecast is due at the first result.
fn asking(hosts: &[&str]) -> World {
    let mut w = World::open_with(
        Memory::new(100_000),
        hosts,
        Options {
            first_ask: 0,
            ..options()
        },
    );
    w.up();
    w
}

/// A harvest to the forecast: `a` sieves one range and the forecast runs.
fn to_forecast(w: &mut World) -> Attempt {
    w.sieve_through("a", 1_000, 10.0, 500);
    w.poll();
    w.said_to("a")
        .into_iter()
        .filter(is_forecast)
        .find_map(|say| job_of(&say).map(|(k, _, _, _)| k))
        .expect("the forecast assigned to the coordinator's own worker")
}

#[test]
fn forecast_is_counted() {
    let mut w = asking(&["a"]);
    let k = to_forecast(&mut w);
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 300, 1000),
        },
    );
    w.poll();
    assert_eq!(w.cost().seconds, 20.0);
    let w = w.crash();
    assert_eq!(w.cost().seconds, 20.0, "once, after a restart");
}

#[test]
fn short_forecast_transfers_nothing() {
    let mut w = asking(&["a", "b"]);
    let k = to_forecast(&mut w);
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 300, 1000),
        },
    );
    w.poll();
    assert!(!w.c.holding());
    assert!(w.sessions.peek("a").iter().all(is_sieve));
    // More ranges to the prediction (500 + 700 * 500 / 300 = 1666 lines).
    w.sieve_through("b", 1_000, 10.0, 600);
    w.poll();
    assert!(w.sessions.peek("a").iter().all(is_sieve));
    w.sieve_through("b", 1_000, 10.0, 600);
    w.poll();
    assert!(w.sessions.peek("a").iter().all(is_sieve));
    w.sieve_through("a", 1_000, 10.0, 600);
    w.poll();
    w.said_to("b");
    let k = w
        .said_to("a")
        .into_iter()
        .filter(is_forecast)
        .find_map(|say| job_of(&say).map(|(k, _, _, _)| k))
        .expect("the second forecast");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(2300, 1100, 1000),
        },
    );
    w.poll();
    assert!(w.c.holding());
    let said = w.said_to("a");
    assert!(said.iter().any(|say| gathering(say).is_some()), "{said:?}");
    assert!(w.said_to("b").is_empty(), "the sieve is held");
}

#[test]
fn failed_holds_for_the_operator() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 3.0,
            ending: failure("the sieve refused the plan"),
        },
    );
    w.poll();
    assert_eq!(w.sieve_said_to("a"), Some((2, 200, 300)));
    w.sessions.kill("a");
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    assert_ne!(
        w.sieve_said_to("a").map(|(_, a, _)| a),
        Some(100),
        "more room; the hold stands"
    );
    let cost = w.cost();
    assert_eq!(
        cost.held.values().next().map(String::as_str),
        Some("the sieve refused the plan")
    );
    assert_eq!(cost.seconds, 3.0);
}

/// A job held for a failure and released by the operator's retry is held
/// again at its first loss, as at a failure: one more attempt, not three.
#[test]
fn a_released_job_is_held_again_at_its_first_loss() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 3.0,
            ending: failure("the sieve refused the plan"),
        },
    );
    w.poll();
    let (next, from, _) = w.sieve_said_to("a").expect("the next interval");
    assert_ne!(from, 100);
    assert_eq!(w.c.retry_held().len(), 1);
    assert!(w.cost().held.is_empty());
    w.land("a", next, 100, 1.0, 10);
    w.poll();
    assert_eq!(w.sieve_said_to("a").map(|(_, a, _)| a), Some(100));
    w.sessions.kill("a");
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    assert_eq!(
        w.cost().held.values().next().map(String::as_str),
        Some("lost after its retry")
    );
    assert_ne!(w.sieve_said_to("a").map(|(_, a, _)| a), Some(100));
}

#[test]
fn the_first_span_is_shared_among_the_hosts() {
    for (hosts, width) in [(&["a"][..], 100), (&["a", "b"][..], 50)] {
        let mut store = Memory::new(100_000);
        store.journal[2] = Line::Planned {
            attempt: 0,
            first_q: 400,
        };
        let w = World::open_with(
            store,
            hosts,
            Options {
                width: 0,
                ..options()
            },
        );
        assert_eq!(w.c.turn().width(), width);
    }
}

#[test]
fn an_empty_range_leaves_the_width_to_the_last_yield() {
    // a's range yields 500 lines over 100 q and the forecast needs 1 000:
    // the next is a quarter as wide, 25 q.
    let mut w = asking(&["a"]);
    let k = to_forecast(&mut w);
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 450, 1000),
        },
    );
    w.poll();
    assert_eq!(w.c.turn().width(), 25);
    // That range has no special q in it and no relation. It says nothing
    // of the yield: the width is not the first ranges' again, nor the
    // estimate of a range's bytes nothing.
    w.sieve_through("a", 0, 0.0, 0);
    assert_eq!(w.c.turn().width(), 25);
    assert_eq!(w.c.run.bytes_per_q, 10);
}

#[test]
fn ranges_in_hand_are_counted_before_a_new_one_starts() {
    // Two hosts. a's range yields 500 lines over 100 q, and the forecast
    // needs 1 000 distinct and finds 450. A first forecast has no growth
    // to read: its own shortfall puts the next at 1 050 lines, an
    // optimistic target, and no range is held back for it.
    let mut w = asking(&["a", "b"]);
    let k = to_forecast(&mut w);
    let (kb, _, _) = w.sieve_said_to("b").expect("b's range in hand");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 450, 1000),
        },
    );
    w.poll();
    assert_eq!(
        (w.c.run.ask.predicted, w.c.run.ask.optimistic),
        (1_050, true)
    );
    let (ka, _, _) = w.sieve_said_to("a").expect("a goes on");
    // Where enough is expected, as a later forecast says from the growth
    // it reads: here at 1 111, as nine tenths distinct would have it.
    (w.c.run.ask.predicted, w.c.run.ask.optimistic) = (1_111, false);
    // b lands: 1 000 kept and 500 in hand pass it, so b starts nothing.
    w.land("b", kb, 1_000, 10.0, 500);
    assert_eq!(w.sieve_said_to("b"), None, "sieved for nothing");
    assert!(!w.c.holding());
    // a lands: nothing is in hand and the forecast is due, on a; b waits.
    w.land("a", ka, 1_000, 10.0, 500);
    let said = w.said_to("a");
    assert!(said.iter().any(is_forecast), "{said:?}");
    assert_eq!(w.sieve_said_to("b"), None);
}

#[test]
fn a_yield_that_falls_does_not_stall_the_sieve() {
    let mut w = asking(&["a", "b"]);
    let k = to_forecast(&mut w);
    let (kb, _, _) = w.sieve_said_to("b").expect("b's range in hand");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 450, 1000),
        },
    );
    w.poll();
    let (ka, _, _) = w.sieve_said_to("a").expect("a goes on");
    // Both come in far under the estimate: nothing in hand, kept short of
    // the prediction, and the sieve goes on rather than waits.
    w.land("b", kb, 100, 10.0, 50);
    w.land("a", ka, 100, 10.0, 50);
    assert!(w.c.run.lines < w.c.run.ask.predicted);
    assert!(w.sieve_said_to("a").is_some() || w.sieve_said_to("b").is_some());
}

#[test]
fn ranges_of_unequal_width_are_counted_by_their_own() {
    let mut w = asking(&["a", "b"]);
    let k = to_forecast(&mut w);
    let (kb, _, _) = w.sieve_said_to("b").expect("b's range");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 450, 1000),
        },
    );
    w.poll();
    w.said_to("a");
    // 5 lines a q: a wide range in hand is more lines than a narrow one,
    // and the forecast has cut a's to a quarter of b's.
    (w.c.run.ask.predicted, w.c.run.ask.optimistic) = (500 + 100 * 5 + 25 * 5, false);
    assert!(w.c.turn().enough_in_hand(), "b's 100 q and a's 25");
    // b's range ends with nothing, and b has one of 10 q in its place.
    w.journal(&Line::Ended {
        attempt: kb,
        seconds: 1.0,
        ending: failure("broken"),
    });
    w.journal(&Line::Assigned {
        attempt: w.c.run.next_attempt(),
        job: Job {
            kind: Kind::Sieve { a: 900, b: 910 },
            over: 0,
        },
        host: "b".to_owned(),
        room: 1,
    });
    assert!(!w.c.turn().enough_in_hand(), "b's is 10 q");
}

#[test]
fn an_offered_range_counts_and_a_failed_one_does_not() {
    let mut w = asking(&["a", "b"]);
    let k = to_forecast(&mut w);
    let (kb, _, _) = w.sieve_said_to("b").expect("b's range");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 450, 1000),
        },
    );
    w.poll();
    w.said_to("a");
    (w.c.run.ask.predicted, w.c.run.ask.optimistic) = (w.c.run.lines + 100 * 5 + 25 * 5, false);
    assert!(w.c.turn().enough_in_hand());
    w.journal(&Line::Lost { attempt: kb });
    assert!(!w.c.turn().enough_in_hand(), "lost, it brings nothing");
    w.c.live.offers.insert(
        kb,
        Offer {
            bytes: 1,
            seconds: 1.0,
            lines: 1,
        },
    );
    assert!(w.c.turn().enough_in_hand(), "offered is not yet kept");
    w.c.live.offers.remove(&kb);
    w.sessions.hear(
        "b",
        Said::Ended {
            k: kb,
            seconds: 1.0,
            ending: failure("broken"),
        },
    );
    w.poll();
    assert!(
        !w.c.turn().enough_in_hand(),
        "a failed range brings nothing"
    );
}

#[test]
fn a_restart_reads_the_prediction_again() {
    let mut w = asking(&["a", "b"]);
    let k = to_forecast(&mut w);
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 450, 1000),
        },
    );
    w.poll();
    let predicted = (w.c.run.ask.predicted, w.c.run.ask.optimistic);
    let w = w.crash();
    assert_eq!((w.c.run.ask.predicted, w.c.run.ask.optimistic), predicted);
}

#[test]
fn estimates_that_do_not_grow_as_counts_do_cannot_stop_the_run() {
    // One host, nothing in hand. The found count grows past the seen, as
    // estimates from two samples may; a prediction floored to the ask's
    // own harvest would leave no forecast due and no range admitted.
    let mut w = asking(&["a"]);
    let k = to_forecast(&mut w);
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 450, 452),
        },
    );
    w.poll();
    let (range, _, _) = w.sieve_said_to("a").expect("the next range");
    w.land("a", range, 100, 1.0, 3);
    let k = w
        .said_to("a")
        .into_iter()
        .filter(is_forecast)
        .find_map(|say| job_of(&say).map(|(k, _, _, _)| k))
        .expect("the second ask");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(503, 455, 456),
        },
    );
    w.poll();
    assert!(
        w.c.run.ask.predicted > w.c.run.ask.asked,
        "past the ask's own harvest"
    );
    assert!(!w.c.holding());
    assert!(w.sieve_said_to("a").is_some(), "the sieve goes on");
    // And the same at a resume, with nothing in hand.
    let mut w = w.crash();
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    assert!(w.sieve_said_to("a").is_some(), "after a restart too");
}

#[test]
fn an_ask_lost_lets_the_sieve_go_on() {
    let mut w = asking(&["a", "b"]);
    let k = to_forecast(&mut w);
    let (kb, _, _) = w.sieve_said_to("b").expect("b's range");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 450, 1000),
        },
    );
    w.poll();
    let (ka, _, _) = w.sieve_said_to("a").expect("a goes on");
    // A prediction of where enough is expected, as a second forecast
    // makes: the ask over the harvest past it holds the other host.
    (w.c.run.ask.predicted, w.c.run.ask.optimistic) = (1_111, false);
    w.land("b", kb, 1_000, 10.0, 500);
    w.land("a", ka, 1_000, 10.0, 500);
    assert!(w.c.turn().enough_in_hand(), "the ask in hand holds b");
    // a's session dies with the ask: on its return the ask is lost, and
    // is asked again, so that nothing waits on an ask that will not end.
    w.said_to("a");
    w.sessions.kill("a");
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    let said = w.said_to("a");
    assert!(said.iter().any(is_forecast), "asked again: {said:?}");
}

#[test]
fn an_ask_is_not_repeated_over_the_same_relations() {
    // `seen` is a sample's estimate, under the exact count, so a harvest
    // can look grown past every ask and the same forecast be asked again
    // and again, the other host held behind it. Here 500 lines, of which
    // the sample sees 480, 5 short of the need.
    let mut w = asking(&["a", "b"]);
    let k = to_forecast(&mut w);
    let (kb, _, _) = w.sieve_said_to("b").expect("b's range");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(480, 445, 450),
        },
    );
    w.poll();
    assert_eq!(w.c.run.ask.asked, 500, "the ask's own lines");
    w.sessions.hear(
        "b",
        Said::Ended {
            k: kb,
            seconds: 1.0,
            ending: failure("broken"),
        },
    );
    let (mut asks, mut ranges) = (0, 0);
    for _ in 0..20 {
        w.poll();
        for host in ["a", "b"] {
            for say in w.said_to(host) {
                match say {
                    say if is_forecast(&say) => asks += 1,
                    say if is_sieve(&say) => ranges += 1,
                    _ => {}
                }
            }
        }
    }
    assert_eq!(asks, 0, "the same relations asked about again");
    assert!(ranges > 0, "and the sieve goes on");
}

#[test]
fn a_resume_does_not_repeat_the_ask_either() {
    let mut w = asking(&["a"]);
    let k = to_forecast(&mut w);
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(480, 445, 450),
        },
    );
    w.poll();
    let mut w = w.crash();
    assert_eq!(w.c.run.ask.asked, 500, "from the journal's request");
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    let said = w.said_to("a");
    assert!(!said.iter().any(is_forecast), "{said:?}");
    assert!(said.iter().any(is_sieve));
}

#[test]
fn nothing_in_hand_never_holds_the_sieve() {
    let mut w = asking(&["a"]);
    w.sieve_through("a", 1_000, 10.0, 500);
    w.c.run.ask.predicted = 1;
    let assigned: Vec<Attempt> = w.c.run.assigned().map(|(k, _)| k).collect();
    for attempt in assigned {
        w.journal(&Line::Lost { attempt });
    }
    assert!(!w.c.turn().enough_in_hand());
}

#[test]
fn a_range_lost_is_sieved_whatever_is_in_hand() {
    let mut w = asking(&["a", "b"]);
    let k = to_forecast(&mut w);
    let (kb, a, b) = w.sieve_said_to("b").expect("b's range in hand");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 450, 1000),
        },
    );
    w.poll();
    let (_, _, _) = w.sieve_said_to("a").expect("a goes on");
    w.c.run.ask.predicted = 501;
    w.sessions.kill("b");
    w.poll();
    w.sessions.hear("b", READY);
    w.poll();
    assert!(w.cost().unknown.contains(&kb));
    let (_, from, to) = w.sieve_said_to("b").expect("the hole");
    assert_eq!((from, to), (a, b));
}

#[test]
fn a_gather_that_comes_up_short_is_sieved_on_from() {
    // The forecast admits the harvest and the gather finds it short.
    let mut w = asking(&["a", "b"]);
    let k = to_forecast(&mut w);
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 450, 400),
        },
    );
    w.poll();
    let gather = w
        .said_to("a")
        .iter()
        .find_map(gathering)
        .map(|(k, _)| k)
        .expect("the gather assigned");
    // The gather's matrix comes up ten rows short in four seconds, in
    // which the sieve, at 500 relations in ten, finds 200: no forecast
    // before 700 relations, and the coordinator's own worker sieves on.
    w.sessions.hear(
        "a",
        Said::Ended {
            k: gather,
            seconds: 4.0,
            ending: Ending::Shortfall {
                rows: 90,
                columns: 99,
            },
        },
    );
    w.poll();
    assert!(!w.c.holding());
    assert_eq!(w.c.run.ask.retry, 700);
    let sieve = |said: &[Say]| {
        said.iter()
            .find_map(|say| match say {
                Say::Job { k, job, .. } => job.kind.interval().map(|_| *k),
                _ => None,
            })
            .expect("the worker idle")
    };
    let said = w.said_to("a");
    assert!(
        !said.iter().any(is_forecast),
        "a forecast over the harvest the gather read whole: {said:?}"
    );
    // A hundred relations more are short of the 700.
    w.land("a", sieve(&said), 1_000, 10.0, 100);
    let said = w.said_to("a");
    assert!(
        !said.iter().any(is_forecast),
        "a forecast before the retry's relations: {said:?}"
    );
    // At 750 the forecast is asked over the larger harvest, once the
    // worker is idle again.
    w.land("a", sieve(&said), 1_000, 10.0, 150);
    let k = w
        .said_to("a")
        .into_iter()
        .filter(is_forecast)
        .find_map(|say| job_of(&say).map(|(k, _, _, _)| k))
        .expect("a forecast over the larger harvest");
    // It finds the need unmet and refuses nothing: the matrix says.
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 1.0,
            ending: counted(750, 300, 400),
        },
    );
    w.poll();
    let gather = w
        .said_to("a")
        .iter()
        .find_map(gathering)
        .map(|(k, _)| k)
        .expect("a forecast refused the gather its retry had waited for");
    // A second short gather must use its new wait, not the prediction
    // of the forecast that the previous retry deliberately disregarded.
    w.sessions.hear(
        "a",
        Said::Ended {
            k: gather,
            seconds: 0.0,
            ending: Ending::Shortfall {
                rows: 399,
                columns: 399,
            },
        },
    );
    w.poll();
    assert_eq!(w.c.run.ask.retry, 751);
    assert!(
        w.c.run.ask.predicted > 751,
        "the forecast predicts a later ask"
    );
    let said = w.said_to("a");
    w.land("a", sieve(&said), 1_000, 1.0, 1);
    assert!(
        w.said_to("a").iter().any(is_forecast),
        "a previous retry forecast postponed the next observed retry"
    );
}

#[test]
fn stale_request_is_dropped() {
    let mut w = asking(&["a", "b"]);
    let k = to_forecast(&mut w);
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 1100, 1000),
        },
    );
    w.poll();
    let gather = w
        .said_to("a")
        .iter()
        .find_map(gathering)
        .expect("the gather assigned");
    // The gather comes up short: the sieve goes on, another range lands,
    // and a forecast then admits a gather over the larger harvest.
    w.sessions.hear(
        "a",
        Said::Ended {
            k: gather.0,
            seconds: 100.0,
            ending: Ending::NotEnough,
        },
    );
    w.poll();
    assert!(!w.c.holding());
    w.sieve_through("b", 1_000, 10.0, 600);
    w.sieve_through("b", 1_000, 10.0, 600);
    // The coordinator's own worker went back to sieving; the forecast
    // comes when it is idle again.
    w.sieve_through("a", 1_000, 10.0, 600);
    let k = w
        .said_to("a")
        .into_iter()
        .filter(is_forecast)
        .find_map(|say| job_of(&say).map(|(k, _, _, _)| k))
        .expect("the next forecast");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(1700, 1200, 1000),
        },
    );
    w.poll();
    let fresh = w
        .said_to("a")
        .iter()
        .find_map(gathering)
        .expect("a gather for the larger harvest");
    assert_ne!(fresh.1, gather.1);
    // An output of the first gather offered late is dropped.
    let stale = Header {
        run: RUN,
        n: N.to_owned(),
        attempt: gather.0,
        job: gather.1,
        host: "a".to_owned(),
        seconds: 100.0,
        lines: 0,
    };
    w.sessions.kill("a");
    w.poll();
    w.offer("a", &stale, 5_000);
    w.sessions.hear("a", READY);
    w.poll();
    assert!(w.said_to("a").contains(&Say::Drop(gather.0)));
}

#[test]
fn caps_fit_the_allowance() {
    let store = Memory::new(1_000);
    let hosts = vec!["a".to_owned()];
    let refused = Coordinator::open(
        &store,
        &hosts,
        Options {
            results_cap: Some(2_000),
            ..options()
        },
    );
    assert!(refused.is_err());
    let set = Coordinator::open(
        &store,
        &hosts,
        Options {
            results_cap: Some(800),
            other_cap: Some(50),
            ..options()
        },
    )
    .expect("within the allowance");
    assert_eq!(set.caps, (800, 50));
}

/// A store whose gather has made its batch, under attempt 2.
fn rooting(hosts: &[&str]) -> World {
    let mut store = Memory::new(100_000);
    let forecast = Job {
        kind: Kind::Forecast { lines: 0 },
        over: 0,
    };
    let gather = Job {
        kind: Kind::Gather,
        over: 1,
    };
    for line in [
        Line::Assigned {
            attempt: 1,
            job: forecast,
            host: "a".to_owned(),
            room: 0,
        },
        Line::Ended {
            attempt: 1,
            seconds: 0.0,
            ending: counted(1, 1, 1),
        },
        Line::Assigned {
            attempt: 2,
            job: gather,
            host: "a".to_owned(),
            room: 10,
        },
        Line::Taking {
            attempt: 2,
            bytes: 10,
            seconds: 0.0,
            lines: 0,
        },
        Line::Taken { attempt: 2 },
    ] {
        store.append(&line).expect("journalled");
    }
    store.outputs.insert(2, 10);
    let mut w = World::open(store, hosts);
    w.up();
    w
}

#[test]
fn a_lane_answers_the_run() {
    let mut w = rooting(&["a", "b"]);
    let lanes: Vec<(Attempt, Kind)> = ["a", "b"]
        .into_iter()
        .filter_map(|host| w.stage_said_to(host))
        .map(|(k, kind, _, _)| (k, kind))
        .collect();
    assert_eq!(
        lanes.iter().map(|(_, kind)| *kind).collect::<Vec<_>>(),
        vec![Kind::Lane { lane: 1, of: 2 }, Kind::Lane { lane: 2, of: 2 }]
    );
    w.sessions.hear(
        "b",
        Said::Answer {
            k: lanes[1].0,
            line: "91: 7 13".to_owned(),
            seconds: 4.0,
        },
    );
    assert_eq!(w.poll(), Progress::Answered("91: 7 13".to_owned()));
    // The losing lane never reported: its cost is unknown, not nothing.
    let cost = w.cost();
    assert_eq!(cost.unknown, vec![lanes[0].0]);
    // A wrong answer is a failure held for the operator, not the answer.
    let mut w = rooting(&["a"]);
    let (k, _, _, _) = w.stage_said_to("a").expect("the lane");
    w.sessions.hear(
        "a",
        Said::Answer {
            k,
            line: "91: 3 5".to_owned(),
            seconds: 4.0,
        },
    );
    assert_eq!(w.poll(), Progress::Running);
    assert_eq!(w.cost().held.len(), 1);
}

#[test]
fn a_lane_lost_is_run_again() {
    let mut w = rooting(&["a", "b"]);
    let (lost, kind, _, _) = w.stage_said_to("b").expect("b's lane");
    w.stage_said_to("a");
    w.sessions.kill("b");
    w.poll();
    w.sessions.hear("b", READY);
    w.poll();
    let (k, again, _, _) = w.stage_said_to("b").expect("the lane again");
    assert_eq!(again, kind);
    assert_ne!(k, lost);
    assert_eq!(w.cost().unknown, vec![lost]);
}

#[test]
fn an_answer_the_store_refused_is_kept_and_written() {
    let mut w = rooting(&["a"]);
    let (k, _, _, _) = w.stage_said_to("a").expect("the lane");
    w.store.refusing = true;
    w.sessions.hear(
        "a",
        Said::Answer {
            k,
            line: "91: 7 13".to_owned(),
            seconds: 4.0,
        },
    );
    assert_eq!(w.poll(), Progress::Running);
    w.store.refusing = false;
    assert_eq!(
        w.poll_after(CONFIG.run.retry_wait),
        Progress::Answered("91: 7 13".to_owned())
    );
    assert!(w.c.run.attempts()[&k].fate == Fate::Kept);
}

#[test]
fn every_lane_failing_goes_back_to_sieving_at_a_resume_too() {
    let mut w = rooting(&["a", "b"]);
    for host in ["a", "b"] {
        let (k, _, _, _) = w.stage_said_to(host).expect("a lane");
        w.sessions.hear(
            host,
            Said::Ended {
                k,
                seconds: 1.0,
                ending: Ending::NotEnough,
            },
        );
    }
    w.poll();
    assert_eq!(w.c.run.phase, Phase::Sieving);
    let w = w.crash();
    assert_eq!(w.c.run.phase, Phase::Sieving, "the fold says the same");
}

#[test]
fn one_lane_failing_leaves_the_others() {
    let mut w = rooting(&["a", "b"]);
    let (k, _, _, _) = w.stage_said_to("a").expect("a lane");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 1.0,
            ending: Ending::NotEnough,
        },
    );
    w.poll();
    assert!(matches!(w.c.run.phase, Phase::Rooting { .. }));
    assert_eq!(w.stage_said_to("a"), None, "that lane is not run again");
}

#[test]
fn a_take_interrupted_after_its_commit_is_finished() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("a sieve");
    w.store.rename_refused = true;
    w.done("a", k, 100, 10.0, 10);
    w.poll();
    assert_eq!(w.c.run.attempts()[&k].fate, Fate::Taking, "committed");
    assert!(w.store.outputs.is_empty(), "the rename did not happen");
    assert_eq!(w.said_to("a"), vec![], "its worker keeps it");
    // The coordinator dies; the resume finishes the rename, from the journal.
    w.store.rename_refused = false;
    let mut w = w.crash();
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    assert_eq!(w.c.run.attempts()[&k].fate, Fate::Kept);
    assert!(w.store.outputs.contains_key(&k));
    assert_eq!(w.cost().seconds, 10.0, "once");
}

#[test]
fn journal_refusal_recovers() {
    // An assignment the journal refuses is tried again at the interval, no
    // restart needed.
    let mut w = World::start(&["a"], 1_000);
    w.store.refusing = true;
    w.up();
    assert!(w.store.written().is_empty());
    assert!(w.said_to("a").is_empty());
    // The reason is kept while the run waits, for the operator's status.
    assert_eq!(w.c.refusal(), Some("no space"));
    w.store.refusing = false;
    for _ in 0..RETRY_POLLS * 2 {
        w.poll();
    }
    let (k, _, _) = w
        .sieve_said_to("a")
        .expect("the assignment, once the journal takes it");
    assert_eq!(w.store.written().len(), 1);
    assert_eq!(w.c.refusal(), None, "recovered");
    // An ending the journal refuses is kept with its seconds and reaches
    // the journal, once, when the store takes writes again; its effect
    // (the hold) follows the sync.
    w.store.refusing = true;
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 7.0,
            ending: failure("invalid input"),
        },
    );
    w.poll();
    assert_eq!(w.store.written().len(), 1);
    assert!(w.cost().held.is_empty(), "the effect waits on the sync");
    w.store.refusing = false;
    for _ in 0..RETRY_POLLS * 2 {
        w.poll();
    }
    let receipts = w
        .store
        .journal
        .iter()
        .filter(|line| {
            matches!(line, Line::Ended { attempt, ending: Ending::Failed { .. }, seconds }
                if *attempt == k && *seconds == 7.0)
        })
        .count();
    assert_eq!(receipts, 1);
    assert_eq!(w.cost().held.len(), 1);
    assert_eq!(w.cost().seconds, 7.0);
}

#[test]
fn admitted_transfer_replaces_its_estimate() {
    let mut w = World::start(&["a", "b"], 1_000);
    w.c.run.results = 0;
    w.c.run.other = 0;
    w.c.caps = (200, 100);
    w.c.run.bytes_per_q = 1;
    w.up();
    let (ka, _, _) = w.sieve_said_to("a").expect("a's sieve");
    let (kb, _, _) = w.sieve_said_to("b").expect("b's sieve");
    w.done("a", ka, 100, 1.0, 1);
    w.done("b", kb, 100, 1.0, 1);
    w.poll();
    // Two outputs of 100 fit B 200: the first admitted is charged by its
    // bytes alone, so the second fits beside it.
    assert_eq!(w.said_to("a").first(), Some(&Say::Drop(ka)));
    assert_eq!(w.said_to("b").first(), Some(&Say::Drop(kb)));
    assert_eq!(w.store.held(), (200, 0));
    assert_eq!(w.c.run.results, 200);
}

impl World {
    /// The stage said to `host`, if one, taken.
    fn stage_said_to(&mut self, host: &str) -> Option<(Attempt, Kind, Job, Vec<String>)> {
        self.said_to(host)
            .iter()
            .filter(|say| is_stage(say))
            .find_map(job_of)
            .map(|(k, kind, job, inputs)| (k, kind, job, inputs.to_vec()))
    }

    /// `host`'s stage lands: its output sent and taken.
    fn land_stage(&mut self, host: &str, bytes: u64, seconds: f64) -> (Kind, Vec<String>) {
        let (k, kind, _, inputs) = self.stage_said_to(host).expect("a stage assigned");
        self.land(host, k, bytes, seconds, 0);
        (kind, inputs)
    }
}

/// A store before any plan, the hosts up.
fn unplanned(hosts: &[&str]) -> World {
    let mut w = World::open(Memory::with(100_000, Solver::Lanczos, false), hosts);
    w.up();
    w
}

#[test]
fn the_slices_divide_the_range_once() {
    let mut w = World::start(&["a", "b", "c"], 100_000);
    w.c.options.leading = 96_000;
    let slices: Vec<(u64, u64)> =
        w.c.turn()
            .slices(0)
            .into_iter()
            .map(|job| match job.kind {
                Kind::Search { lo, hi } => (lo, hi),
                other => panic!("{other}"),
            })
            .collect();
    assert_eq!(slices.len(), 3);
    assert_eq!(slices[0].0, 0);
    for pair in slices.windows(2) {
        assert_eq!(pair[0].1, pair[1].0, "a coefficient in two slices or none");
    }
    assert!(slices[2].1 > 96_000, "the largest is in the last slice");
    assert!(slices[2].1 - slices[2].0 <= 96_001 / 3 + 1);
}

#[test]
fn a_resume_on_other_hosts_keeps_the_slices() {
    // Two hosts cut [0, 2000) in two; one slice is kept and the run stops.
    let mut w = unplanned(&["a", "b"]);
    let (ka, kind, _, _) = w.stage_said_to("a").expect("a's slice");
    assert_eq!(kind, Kind::Search { lo: 0, hi: 1_000 });
    let (_, other, _, _) = w.stage_said_to("b").expect("b's slice");
    assert_eq!(
        other,
        Kind::Search {
            lo: 1_000,
            hi: 2_000
        }
    );
    w.land("a", ka, 50, 100.0, 0);
    // Resumed on three hosts: the kept slice stands, the unfinished keeps
    // its bounds, and no third slice is cut.
    let mut w = World::open(w.store, &["a", "b", "c"]);
    w.poll();
    for host in ["a", "b", "c"] {
        w.sessions.hear(host, READY);
    }
    w.poll();
    let mut searches = Vec::new();
    for host in ["a", "b", "c"] {
        searches.extend(w.stage_said_to(host).map(|(_, kind, _, _)| kind));
    }
    assert_eq!(
        searches,
        vec![Kind::Search {
            lo: 1_000,
            hi: 2_000
        }]
    );
}

#[test]
fn a_host_left_out_is_named_and_abandoned_on_the_operators_word() {
    // b holds an interval and a grant when the run stops; a resume without
    // b has nothing to settle them with.
    let mut w = World::start(&["a", "b"], 100_000);
    w.up();
    let (ka, _, _) = w.sieve_said_to("a").expect("a's sieve");
    let (kb, a, b) = w.sieve_said_to("b").expect("b's sieve");
    let grant = w.c.run.attempts()[&kb].room;
    w.land("a", ka, 100, 1.0, 10);
    let mut w = World::open(w.store, &["a"]);
    assert_eq!(w.c.stranded(), vec![(kb, "b".to_owned())]);
    assert_eq!(
        w.c.run.attempts()[&kb].room,
        grant,
        "the grant stands meanwhile"
    );
    // With b given, there is nothing stranded: its offers settle it.
    assert!(World::open(w.store.clone(), &["a", "b"])
        .c
        .stranded()
        .is_empty());
    let before = w.c.turn().room(Kind::Gather);
    w.c.abandon("b", &mut w.store).expect("journalled");
    assert!(w.c.stranded().is_empty());
    assert!(w.store.journal.iter().any(|line| matches!(
        line,
        Line::Ended { attempt, seconds, ending: Ending::Abandoned }
            if *attempt == kb && seconds.is_nan()
    )));
    assert_eq!(w.cost().unknown, vec![kb], "abandoned, its cost unknown");
    assert_eq!(
        w.c.turn().room(Kind::Gather),
        before + grant,
        "its grant is released on the operator's word"
    );
    // A resume reads the same, and a's next work is b's hole.
    let mut w = World::open(w.store, &["a"]);
    assert!(w.c.stranded().is_empty());
    assert_eq!(w.c.run.attempts()[&kb].fate, Fate::Abandoned);
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    let (_, from, to) = w.sieve_said_to("a").expect("the hole");
    assert_eq!((from, to), (a, b));
    assert!(w.cost().unknown.contains(&kb), "a resume reads the same");
}

#[test]
fn an_abandoned_hosts_complete_output_is_taken_not_computed_again() {
    let (mut w, kb) = left_on_b(200);
    w.c.abandon("b", &mut w.store).expect("offered");
    w.poll();
    assert!(
        w.store.outputs.contains_key(&kb),
        "the output is in the store"
    );
    assert!(!w.cost().unknown.contains(&kb));
    assert_eq!(w.c.run.attempts()[&kb].fate, Fate::Kept);
    // Another run's, or another attempt's, is not taken.
    let (mut w, kb) = left_on_b(200);
    w.store.left.get_mut(&kb).expect("b's output").0.run = RunId(99);
    assert!(w.c.abandon("b", &mut w.store).is_err());
    assert!(!w.store.outputs.contains_key(&kb));
    assert_eq!(
        w.c.stranded(),
        vec![(kb, "b".to_owned())],
        "still to decide"
    );
}

/// A run whose b holds a finished range, left in the shared directory, of
/// `bytes`, under a store resumed on a alone.
fn left_on_b(bytes: u64) -> (World, Attempt) {
    let mut w = World::start(&["a", "b"], 100_000);
    w.up();
    let (ka, _, _) = w.sieve_said_to("a").expect("a's sieve");
    let (kb, a, b) = w.sieve_said_to("b").expect("b's sieve");
    w.land("a", ka, 100, 1.0, 10);
    let kept = w.header(ka);
    let mut store = w.store;
    let left = Header {
        attempt: kb,
        job: Job {
            kind: Kind::Sieve { a, b },
            over: 0,
        },
        host: "b".to_owned(),
        ..kept
    };
    store.left.insert(kb, (left, bytes));
    (World::open(store, &["a"]), kb)
}

#[test]
fn an_abandoned_output_passes_the_same_admission() {
    let (mut w, kb) = left_on_b(20);
    w.c.run.results = 90;
    w.c.run.other = 0;
    w.c.caps = (100, 10);
    assert!(w.c.abandon("b", &mut w.store).is_err(), "no room");
    assert!(!w.store.outputs.contains_key(&kb));
    assert_eq!(w.c.run.results, 90);
    assert_eq!(w.c.stranded(), vec![(kb, "b".to_owned())], "retryable");
    w.c.caps.0 = 100_000;
    w.c.abandon("b", &mut w.store).expect("room now");
    w.poll();
    assert!(w.store.outputs.contains_key(&kb));
    assert_eq!(w.c.run.results, 110);
}

#[test]
fn an_abandoned_read_fault_opens_nothing() {
    let (mut w, kb) = left_on_b(20);
    w.store.left_fault = Some("unreadable".to_owned());
    assert!(w.c.abandon("b", &mut w.store).is_err());
    assert_eq!(w.c.stranded(), vec![(kb, "b".to_owned())]);
    assert!(!w.cost().unknown.contains(&kb), "nothing journalled");
    w.store.left_fault = None;
    w.c.abandon("b", &mut w.store).expect("restored");
    w.poll();
    assert!(w.store.outputs.contains_key(&kb), "the same output, once");
    assert!(w.c.stranded().is_empty());
}

#[test]
fn a_range_done_by_another_is_dropped_at_an_abandon() {
    let (mut w, kb) = left_on_b(20);
    w.kept_elsewhere(w.c.run.attempts()[&kb].job, 20);
    let held = (w.c.run.results, w.c.run.other);
    w.c.abandon("b", &mut w.store).expect("offered");
    w.poll();
    assert!(!w.store.outputs.contains_key(&kb));
    assert_eq!(w.c.run.attempts()[&kb].fate, Fate::Ended(Ending::Dropped));
    assert!(w.store.left.is_empty(), "its bytes went with its grant");
    assert_eq!((w.c.run.results, w.c.run.other), held);
}

#[test]
fn a_duplicate_that_cannot_be_removed_stays_undecided() {
    let (mut w, kb) = left_on_b(20);
    w.kept_elsewhere(w.c.run.attempts()[&kb].job, 20);
    w.store.discard_fault = true;
    w.c.abandon("b", &mut w.store).expect("offered");
    w.poll();
    assert_eq!(
        w.c.run.attempts()[&kb].fate,
        Fate::Assigned,
        "its bytes are there and its grant stands"
    );
    w.store.discard_fault = false;
    w.poll_after(CONFIG.run.retry_wait);
    assert_eq!(w.c.run.attempts()[&kb].fate, Fate::Ended(Ending::Dropped));
    assert!(w.store.left.is_empty());
}

#[test]
fn the_run_decides_the_solver_whatever_a_resume_says() {
    // A matrix handed to two slices, resumed on another host count: its
    // stages, its two slices, and no lane.
    let w = solving(&["a", "b"]);
    let mut w = World::open(w.store, &["a", "b", "c"]);
    assert_eq!(w.c.solver(), Solver::Wiedemann { slices: 2 });
    w.poll();
    for host in ["a", "b", "c"] {
        w.sessions.hear(host, READY);
    }
    w.poll();
    let mut kinds = Vec::new();
    for host in ["a", "b", "c"] {
        kinds.extend(w.stage_said_to(host).map(|(_, kind, _, _)| kind));
    }
    assert!(
        kinds
            .iter()
            .all(|kind| matches!(kind, Kind::Sequence { .. })),
        "{kinds:?}"
    );
    assert_eq!(kinds.len(), 2, "two slices, not three: {kinds:?}");
}

#[test]
fn planning_is_attempts() {
    let mut w = unplanned(&["a", "b"]);
    // One slice a host, each an attempt with its own output.
    let (_, first, _, _) = w.stage_said_to("a").expect("a's slice");
    let (_, second, _, _) = w.stage_said_to("b").expect("b's slice");
    assert_eq!(first, Kind::Search { lo: 0, hi: 1_000 });
    assert_eq!(
        second,
        Kind::Search {
            lo: 1_000,
            hi: 2_000
        }
    );
    assert_eq!(w.store.written().len(), 2, "assigned before sent");
    w.land("a", 1, 50, 100.0, 0);
    w.land("b", 2, 50, 110.0, 0);
    // Every slice kept: the pricing on the store's own worker, over every
    // slice. It asks for no more, and the race follows there, over every
    // slice's finalists; a race output past G is kept on its worker and
    // the run holds.
    let slices = vec!["outputs/1".to_owned(), "outputs/2".to_owned()];
    let (k, kind, _, inputs) = w.stage_said_to("a").expect("the pricing");
    assert_eq!((kind, &inputs), (Kind::Price, &slices));
    assert_eq!(w.stage_said_to("b"), None);
    w.land("a", k, 10, 5.0, 0);
    let (k, kind, _, inputs) = w.stage_said_to("a").expect("the race");
    assert_eq!(kind, Kind::Race);
    assert_eq!(inputs, slices);
    assert_eq!(w.stage_said_to("b"), None);
    assert!(
        w.sessions.plans.is_empty(),
        "no plan to say before the race"
    );
    w.c.caps.0 = w.c.run.results;
    w.c.caps.1 = w.c.run.other + 10;
    w.done("a", k, 20, 300.0, 0);
    w.poll();
    assert_eq!(w.said_to("a"), vec![], "it stays with its worker");
    assert_eq!(w.c.run.plan, None);
    w.c.caps.1 += 100;
    w.poll();
    assert_eq!(w.c.run.plan, Some(k));
    // The plan in the store: the sieve begins, and the cost holds every
    // plan attempt.
    assert_eq!(
        w.sieve_said_to("a").map(|(_, a, b)| (a, b)),
        Some((100, 200))
    );
    assert_eq!(w.cost().seconds, 515.0);
    // The plan said to every session when the race landed, and to a session
    // ready after it.
    let plan = vec![
        format!("outputs/{k}/{}", crate::run::plan::PAIR),
        format!("outputs/{k}/{}", crate::run::plan::PARAMETERS),
    ];
    assert_eq!(
        w.sessions.plans,
        vec![
            ("a".to_owned(), plan.clone()),
            ("b".to_owned(), plan.clone())
        ]
    );
    w.sessions.kill("b");
    w.poll();
    w.sessions.hear("b", READY);
    w.poll();
    assert_eq!(w.sessions.plans.last(), Some(&("b".to_owned(), plan)));
}

#[test]
fn search_slice_survives_a_loss() {
    let mut w = unplanned(&["a", "b"]);
    w.stage_said_to("a");
    w.land("a", 1, 50, 100.0, 0);
    // b dies mid-search, and the coordinator with it.
    let mut w = w.crash();
    w.poll();
    w.sessions.hear("a", READY);
    w.sessions.hear("b", READY);
    w.poll();
    // Only the second slice is assigned again, as a new attempt.
    let slices: Vec<(Attempt, Kind)> = ["a", "b"]
        .into_iter()
        .filter_map(|host| w.stage_said_to(host).map(|(k, kind, _, _)| (k, kind)))
        .collect();
    assert_eq!(
        slices,
        vec![(
            3,
            Kind::Search {
                lo: 1_000,
                hi: 2_000
            }
        )]
    );
    assert_eq!(w.cost().unknown, vec![2]);
    let host = w.c.run.attempts()[&3].host.clone();
    w.land(&host, 3, 50, 120.0, 0);
    let (k, kind, _, inputs) = w.stage_said_to("a").expect("the pricing");
    assert_eq!((kind, inputs.len()), (Kind::Price, 2));
    w.land("a", k, 10, 5.0, 0);
    let (k, kind, _, inputs) = w.stage_said_to("a").expect("the race");
    assert_eq!((kind, inputs.len()), (Kind::Race, 2));
    w.land("a", k, 20, 10.0, 0);
    assert_eq!(w.c.run.plan, Some(k));
}

/// A pricing that asks for more search begins a round: the same slices of
/// leading coefficients again, each over the pricing and given its output,
/// where the block of special primes is; then a pricing over every slice
/// so far; and once a pricing asks for none, the race over every slice of
/// every round. A coordinator that dies in the
/// second round takes it up where it was.
#[test]
fn the_search_goes_on_in_rounds_while_its_pricing_asks() {
    let mut w = unplanned(&["a", "b"]);
    let first = [
        Kind::Search { lo: 0, hi: 1_000 },
        Kind::Search {
            lo: 1_000,
            hi: 2_000,
        },
    ];
    for (host, slice) in ["a", "b"].into_iter().zip(first) {
        let (k, kind, job, inputs) = w.stage_said_to(host).expect("a slice");
        assert_eq!((kind, job.over, inputs.len()), (slice, 0, 0));
        w.land(host, k, 50, 100.0, 8);
    }
    let (asked, kind, _, _) = w.stage_said_to("a").expect("the pricing");
    assert_eq!(kind, Kind::Price);
    // It asks for 300 special primes more.
    w.land("a", asked, 10, 5.0, 300);
    assert_eq!(w.c.turn().round(), Some(asked));
    let (ka, kind, job, inputs) = w.stage_said_to("a").expect("a's slice again");
    assert_eq!((kind, job.over), (first[0], asked));
    assert_eq!(inputs, vec![format!("outputs/{asked}")]);
    w.land("a", ka, 50, 100.0, 8);
    // The coordinator dies with b's slice of the round in hand.
    let mut w = w.crash();
    w.poll();
    w.sessions.hear("a", READY);
    w.sessions.hear("b", READY);
    w.poll();
    assert_eq!(w.c.turn().round(), Some(asked));
    let again: Vec<(String, Attempt, Kind, Job)> = ["a", "b"]
        .into_iter()
        .filter_map(|host| {
            w.stage_said_to(host)
                .map(|(k, kind, job, _)| (host.to_owned(), k, kind, job))
        })
        .collect();
    assert_eq!(again.len(), 1, "only the slice not kept: {again:?}");
    let (host, kb, kind, job) = again[0].clone();
    assert_eq!((kind, job.over), (first[1], asked));
    w.land(&host, kb, 50, 100.0, 8);
    // Every slice of the round kept: the pricing over the four slices
    // and the pricing that asked for the round, whose projection it takes
    // up; this time it asks for none.
    let (k, kind, job, inputs) = w.stage_said_to("a").expect("the second pricing");
    assert_eq!((kind, job.over, inputs.len()), (Kind::Price, asked, 5));
    assert_eq!(inputs.last(), Some(&format!("outputs/{asked}")));
    w.land("a", k, 10, 5.0, 0);
    assert_eq!(w.c.turn().round(), None);
    let (k, kind, job, inputs) = w.stage_said_to("a").expect("the race");
    assert_eq!((kind, job.over, inputs.len()), (Kind::Race, 0, 4));
    w.land("a", k, 20, 10.0, 0);
    assert_eq!(w.c.run.plan, Some(k));
}

/// A search or a pricing derives from no attempt or from a kept pricing
/// that asked for more, and from nothing else; the race from no attempt.
#[test]
fn a_round_derives_from_the_pricing_that_asked_for_it() {
    let mut w = unplanned(&["a"]);
    let (k, _, _, _) = w.stage_said_to("a").expect("the slice");
    w.land("a", k, 50, 100.0, 8);
    let (enough, _, _, _) = w.stage_said_to("a").expect("the pricing");
    let assigned = |w: &World, kind: Kind, over: Attempt| {
        w.c.run.admits(&Line::Assigned {
            attempt: w.c.run.next_attempt(),
            job: Job { kind, over },
            host: "a".to_owned(),
            room: 1,
        })
    };
    let search = Kind::Search { lo: 0, hi: 2_000 };
    // Over a slice, or a pricing not yet kept: refused.
    assert!(assigned(&w, search, k).is_err());
    assert!(assigned(&w, search, enough).is_err());
    assert!(assigned(&w, Kind::Price, enough).is_err());
    w.land("a", enough, 10, 5.0, 0);
    // Over a kept pricing that asked for none: refused. Over none: admitted.
    assert!(assigned(&w, search, enough).is_err());
    assert!(assigned(&w, Kind::Price, enough).is_err());
    assert!(assigned(&w, Kind::Race, enough).is_err());
    assert!(assigned(&w, search, 0).is_ok());
    assert!(assigned(&w, Kind::Race, 0).is_ok());
}

/// A Wiedemann world with the gather's matrix kept: the stages begin.
fn solving(hosts: &[&str]) -> World {
    let mut w = World::open_with(
        Memory::with(100_000, Solver::Wiedemann { slices: 2 }, true),
        hosts,
        Options {
            first_ask: 0,
            ..options()
        },
    );
    w.up();
    let k = to_forecast(&mut w);
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 10.0,
            ending: counted(500, 1100, 1000),
        },
    );
    w.poll();
    let (k, kind, _, _) = w.stage_said_to("a").expect("the gather");
    assert_eq!(kind, Kind::Gather);
    w.land("a", k, 5_000, 100.0, 0);
    assert!(
        matches!(w.c.run.phase, Phase::Solving { .. }),
        "the matrix, not the batch"
    );
    // b's range in hand lands too; the sieve is then held and b is free
    // for the stages.
    let (kb, _, _) = w.sieve_said_to("b").expect("b's range");
    w.land("b", kb, 1_000, 10.0, 500);
    w
}

#[test]
fn wants_more_extends_the_slices() {
    let mut w = solving(&["a", "b"]);
    // The sequences, one a host, at the stage's own length.
    let (first, _) = w.land_stage("a", 100, 1.0);
    let (second, _) = w.land_stage("b", 100, 1.0);
    assert_eq!(first, Kind::Sequence { slice: 0, terms: 0 });
    assert_eq!(second, Kind::Sequence { slice: 1, terms: 0 });
    // The generators, over both, want 128.
    let (k, kind, _, inputs) = w.stage_said_to("a").expect("the generators");
    assert_eq!(kind, Kind::Generators { terms: 0 });
    assert_eq!(
        inputs,
        vec![
            w.named(Kind::Gather),
            w.named(Kind::Sequence { slice: 0, terms: 0 }),
            w.named(Kind::Sequence { slice: 1, terms: 0 })
        ]
    );
    assert_eq!(w.stage_said_to("b"), None);
    w.sessions.hear(
        "a",
        Said::WantsMore {
            k,
            bytes: 30,
            seconds: 5.0,
            terms: 128,
        },
    );
    w.poll();
    assert!(w.sessions.peek("a").contains(&Say::Drop(k)));
    // Each slice is extended from its own output to 128.
    let mut extensions: Vec<(Kind, Vec<String>)> = Vec::new();
    for host in ["a", "b"] {
        let (_, kind, _, inputs) = w.stage_said_to(host).expect("an extension");
        extensions.push((kind, inputs));
    }
    extensions.sort_by_key(|(kind, _)| kind.to_string());
    assert_eq!(
        extensions,
        vec![
            (
                Kind::Sequence {
                    slice: 0,
                    terms: 128
                },
                vec![
                    w.named(Kind::Gather),
                    w.named(Kind::Sequence { slice: 0, terms: 0 })
                ]
            ),
            (
                Kind::Sequence {
                    slice: 1,
                    terms: 128
                },
                vec![
                    w.named(Kind::Gather),
                    w.named(Kind::Sequence { slice: 1, terms: 0 })
                ]
            ),
        ]
    );
    for host in ["a", "b"] {
        let k = w.c.live.hosts[host].busy.expect("the extension in hand");
        w.land(host, k, 200, 2.0, 0);
    }
    // The generators again, from the longer slices and the iteration.
    let (k, kind, _, inputs) = w.stage_said_to("a").expect("the generators again");
    assert_eq!(kind, Kind::Generators { terms: 128 });
    assert_eq!(
        inputs,
        vec![
            w.named(Kind::Gather),
            w.named(Kind::Sequence {
                slice: 0,
                terms: 128
            }),
            w.named(Kind::Sequence {
                slice: 1,
                terms: 128
            }),
            w.named(Kind::Generators { terms: 0 })
        ]
    );
    w.land("a", k, 40, 6.0, 0);
    // Settled: the solutions, then the batch, then the lanes.
    let (first, _) = w.land_stage("a", 10, 1.0);
    let (second, _) = w.land_stage("b", 10, 1.0);
    assert_eq!(
        [first, second],
        [Kind::Solution { slice: 0 }, Kind::Solution { slice: 1 }]
    );
    let (kind, inputs) = w.land_stage("a", 10, 1.0);
    assert_eq!(kind, Kind::Batch);
    assert_eq!(
        inputs,
        vec![
            w.named(Kind::Gather),
            w.named(Kind::Solution { slice: 0 }),
            w.named(Kind::Solution { slice: 1 })
        ]
    );
    assert!(matches!(w.c.run.phase, Phase::Rooting { .. }));
    let (_, kind, _, _) = w.stage_said_to("a").expect("a lane");
    assert_eq!(kind, Kind::Lane { lane: 1, of: 2 });
    // Every stage ran once.
    let stages = w
        .store
        .journal
        .iter()
        .filter(|line| matches!(line, Line::Assigned { job, .. } if !job.kind.is_result()))
        .count();
    assert_eq!(
        stages, 13,
        "forecast, gather, 2 + 2 sequences, 2 generators, 2 solutions, batch, 2 lanes"
    );
}

fn extended_generators() -> World {
    let mut w = solving(&["a", "b"]);
    w.land_stage("a", 100, 1.0);
    w.land_stage("b", 100, 1.0);
    let (k, kind, _, _) = w.stage_said_to("a").expect("the generators");
    assert_eq!(kind, Kind::Generators { terms: 0 });
    w.land("a", k, 30, 1.0, 128);
    for host in ["a", "b"] {
        let (kind, _) = w.land_stage(host, 200, 1.0);
        assert!(matches!(kind, Kind::Sequence { terms: 128, .. }));
    }
    w
}

#[test]
fn insufficient_generators_retry_only_when_released() {
    let mut w = extended_generators();
    let prior = w.named(Kind::Generators { terms: 0 });
    let (bad, kind, job, _) = w.stage_said_to("a").expect("extended generators");
    assert_eq!(kind, Kind::Generators { terms: 128 });
    w.land("a", bad, 40, 1.0, 64);
    w.poll();
    assert!(w.c.run.held.contains_key(&job));
    assert_eq!(w.c.run.attempts()[&bad].fate, Fate::Kept);
    assert_eq!(w.stage_said_to("a"), None);

    assert_eq!(w.c.retry_held().len(), 1);
    w.poll();
    let (retry, kind, _, inputs) = w.stage_said_to("a").expect("generator retry");
    assert_eq!(kind, job.kind);
    assert!(inputs.contains(&prior), "the valid iteration is reused");
    assert!(!inputs.contains(&crate::run::state::output(bad)));
    assert_eq!(w.c.run.attempts()[&bad].fate, Fate::Retired);
    assert!(!w.store.outputs.contains_key(&bad));
    assert!(w.store.state().cost().held.is_empty());

    w.land("a", retry, 40, 1.0, 128);
    w.poll();
    assert!(w.c.run.held.contains_key(&job));
    assert_eq!(w.c.run.attempts()[&retry].fate, Fate::Kept);
    assert_eq!(w.stage_said_to("a"), None, "a second failure stays held");
    assert_eq!(w.c.retry_held().len(), 1);
    w.poll();
    let (retry, _, _, _) = w.stage_said_to("a").expect("second explicit retry");
    w.land("a", retry, 40, 1.0, 0);
    assert!(w.c.run.held.is_empty());
    assert!(w.store.state().cost().held.is_empty());
    assert!(matches!(
        w.stage_said_to("a"),
        Some((_, Kind::Solution { .. }, _, _))
    ));
}

#[test]
fn a_generator_retry_survives_assignment_replay() {
    let mut w = extended_generators();
    let (bad, _, job, _) = w.stage_said_to("a").expect("extended generators");
    w.land("a", bad, 40, 1.0, 64);
    assert_eq!(w.c.retry_held().len(), 1);
    let action = w.c.turn().next().expect("retire the invalid result");
    assert!(matches!(action, Action::Retire { attempt } if attempt == bad));
    w.c.act(action, &mut w.store, &mut w.sessions)
        .expect("retired");
    let mut w = w.crash();
    w.up();
    assert!(
        w.c.run.held.contains_key(&job),
        "release before assignment is transient"
    );
    assert_eq!(w.stage_said_to("a"), None);
    assert_eq!(w.c.retry_held().len(), 1);
    w.poll();
    let (retry, _, _, _) = w.stage_said_to("a").expect("released again");
    assert!(w.store.state().cost().held.is_empty());
    let mut w = w.crash();
    w.up();
    assert_eq!(w.c.run.attempts()[&retry].fate, Fate::Lost);
    assert!(w.c.run.held.contains_key(&job), "the retry gets one chance");
}

#[test]
fn a_late_valid_generator_clears_the_replayed_hold() {
    let mut w = extended_generators();
    let (lost, _, job, _) = w.stage_said_to("a").expect("extended generators");
    let header = w.header(lost);
    let mut w = w.crash();
    w.up();
    assert_eq!(w.c.run.attempts()[&lost].fate, Fate::Lost);
    let (bad, _, _, _) = w.stage_said_to("a").expect("replacement generators");
    w.land("a", bad, 40, 1.0, 64);
    assert_eq!(w.c.retry_held().len(), 1);
    // The old valid output arrives before another assignment is written.
    w.offer("a", &header, 40);
    w.poll();
    assert_eq!(w.c.run.attempts()[&bad].fate, Fate::Retired);
    assert_eq!(w.c.run.attempts()[&lost].fate, Fate::Kept);
    assert!(w.c.run.held.is_empty());
    assert!(w.store.state().cost().held.is_empty());
    let assignments = w
        .store
        .journal
        .iter()
        .filter(|line| matches!(line, Line::Assigned { job: assigned, .. } if *assigned == job))
        .count();
    assert_eq!(assignments, 2, "late success needed no new assignment");
}

#[test]
fn a_longer_sequence_retires_the_shorter() {
    let mut w = solving(&["a", "b"]);
    w.land_stage("a", 100, 1.0);
    w.land_stage("b", 100, 1.0);
    let (k, _, _, _) = w.stage_said_to("a").expect("the generators");
    w.sessions.hear(
        "a",
        Said::WantsMore {
            k,
            bytes: 30,
            seconds: 5.0,
            terms: 128,
        },
    );
    w.poll();
    let other = w.c.run.other;
    let (kind, inputs) = w.land_stage("a", 200, 2.0);
    assert!(
        matches!(kind, Kind::Sequence { terms: 128, .. }),
        "{kind:?}"
    );
    assert_eq!(inputs.len(), 2, "from its own shorter output: {inputs:?}");
    assert_eq!(w.c.run.other, other + 200 - 100, "the shorter's bytes went");
}

#[test]
fn extension_survives_a_crash() {
    let mut w = solving(&["a", "b"]);
    w.land_stage("a", 100, 1.0);
    w.land_stage("b", 100, 1.0);
    let (k, _, _, _) = w.stage_said_to("a").expect("the generators");
    w.sessions.hear(
        "a",
        Said::WantsMore {
            k,
            bytes: 30,
            seconds: 5.0,
            terms: 128,
        },
    );
    w.poll();
    // One slice extended; the coordinator dies with the other in hand.
    let (ka, _, _, _) = w.stage_said_to("a").expect("a's extension");
    w.land("a", ka, 200, 2.0, 0);
    let mut w = w.crash();
    w.poll();
    w.sessions.hear("a", READY);
    w.sessions.hear("b", READY);
    w.poll();
    let assigned: Vec<(Kind, Vec<String>)> = ["a", "b"]
        .into_iter()
        .filter_map(|host| {
            w.stage_said_to(host)
                .map(|(_, kind, _, inputs)| (kind, inputs))
        })
        .collect();
    assert_eq!(
        assigned,
        vec![(
            Kind::Sequence {
                slice: 1,
                terms: 128
            },
            vec![
                w.named(Kind::Gather),
                w.named(Kind::Sequence { slice: 1, terms: 0 })
            ]
        )],
        "only the missing extension"
    );
    let host =
        w.c.run
            .attempts()
            .values()
            .find(|r| {
                r.job.kind
                    == Kind::Sequence {
                        slice: 1,
                        terms: 128,
                    }
                    && r.fate == Fate::Assigned
            })
            .map(|r| r.host.clone())
            .expect("in hand");
    let k = w.c.live.hosts[&host].busy.expect("in hand");
    w.land(&host, k, 200, 2.0, 0);
    let (_, kind, _, inputs) = w
        .stage_said_to("a")
        .expect("the generators from the iteration");
    assert_eq!(kind, Kind::Generators { terms: 128 });
    assert!(inputs.contains(&w.named(Kind::Generators { terms: 0 })));
}

#[test]
fn refused_stage_output_is_resent() {
    let mut w = solving(&["a", "b"]);
    let (k, _, _, _) = w.stage_said_to("a").expect("a sequence");
    w.store.refusing = true;
    w.done("a", k, 100, 1.0, 0);
    w.poll();
    assert!(w.said_to("a").is_empty(), "nothing assigned for it");
    w.store.refusing = false;
    for _ in 0..RETRY_POLLS {
        w.poll();
    }
    assert!(
        w.said_to("a").contains(&Say::Drop(k)),
        "the same output, the stage not run again"
    );
    let runs = w
        .store
        .journal
        .iter()
        .filter(|line| {
            matches!(line, Line::Assigned { job, .. }
                if matches!(job.kind, Kind::Sequence { slice: 0, .. }))
        })
        .count();
    assert_eq!(runs, 1);
}

#[test]
fn ended_without_output_is_counted() {
    let mut w = solving(&["a", "b"]);
    let (k, kind, _, _) = w.stage_said_to("a").expect("a sequence");
    // Past all there is: more room for a would be no use.
    let room = w.c.turn().space.allowance();
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 300.0,
            ending: Ending::NoSpace { room },
        },
    );
    w.poll();
    assert!(w.store.journal.contains(&Line::Ended {
        attempt: k,
        seconds: 300.0,
        ending: Ending::NoSpace { room }
    }));
    // Not a's again in the same room: a has nothing, the other slice being
    // in b's hands; b, once free, takes the one a could not keep.
    assert_eq!(w.stage_said_to("a"), None);
    w.land_stage("b", 100, 1.0);
    let (_, again, _, _) = w.stage_said_to("b").expect("the slice a could not keep");
    assert_eq!(again, kind);
    let w = w.crash();
    assert_eq!(
        w.cost().seconds,
        431.0,
        "10 a's range, 10 forecast, 100 gather, 10 b's range, 300 no-space, 1 b's sequence"
    );
}

#[test]
fn successful_take_does_not_strand_pending_receipt() {
    let mut w = World::start(&["a", "b"], 100_000);
    w.up();
    let (ka, _, _) = w.sieve_said_to("a").expect("a's sieve");
    let (kb, _, _) = w.sieve_said_to("b").expect("b's sieve");
    // a's failure, its receipt refused by the journal; then the store
    // takes writes again and b's output is taken.
    w.store.refusing = true;
    w.sessions.hear(
        "a",
        Said::Ended {
            k: ka,
            seconds: 7.0,
            ending: failure("invalid input"),
        },
    );
    w.poll();
    assert!(!w
        .store
        .journal
        .iter()
        .any(|line| matches!(line, Line::Ended { .. })));
    w.store.refusing = false;
    w.done("b", kb, 100, 3.0, 10);
    w.poll_after(CONFIG.run.retry_wait);
    assert!(w.store.outputs.contains_key(&kb));
    let receipts = w
        .store
        .journal
        .iter()
        .filter(|line| matches!(line, Line::Ended { attempt, ending: Ending::Failed { .. }, .. } if *attempt == ka))
        .count();
    assert_eq!(
        receipts, 1,
        "the receipt follows the write that showed the store writable"
    );
    let cost = w.cost();
    assert_eq!(cost.seconds, 10.0);
    assert_eq!(cost.held.len(), 1);
}

#[test]
fn late_range_keeps_the_admitted_gather() {
    // A range in hand when the forecast admits the gather lands while the
    // gather runs: no second gather, and the first's output is taken.
    let mut w = asking(&["a", "b"]);
    let forecast = to_forecast(&mut w);
    w.sessions.hear(
        "a",
        Said::Ended {
            k: forecast,
            seconds: 10.0,
            ending: counted(500, 1100, 1000),
        },
    );
    w.poll();
    let (gather, kind, job, _) = w.stage_said_to("a").expect("the admitted gather");
    assert_eq!(kind, Kind::Gather);
    let (late, _, _) = w.sieve_said_to("b").expect("the range in hand");
    w.land("b", late, 1_000, 10.0, 500);
    assert_eq!(w.stage_said_to("b"), None, "no second gather");
    assert!(w.c.turn().wanted(job));
    // The same across a restart with the gather in hand, its host's next
    // session offering the output complete.
    w.done("a", gather, 5_000, 100.0, 0);
    let mut w = w.crash();
    w.poll();
    let offer = Header {
        run: RUN,
        n: N.to_owned(),
        attempt: gather,
        job,
        host: "a".to_owned(),
        seconds: 100.0,
        lines: 0,
    };
    w.offer("a", &offer, 5_000);
    w.sessions.hear("a", READY);
    w.sessions.hear("b", READY);
    w.poll();
    assert_eq!(
        w.c.run.attempts()[&gather].fate,
        Fate::Kept,
        "taken, not dropped"
    );
    let gathers = w
        .store
        .journal
        .iter()
        .filter(|line| matches!(line, Line::Assigned { job, .. } if job.kind == Kind::Gather))
        .count();
    assert_eq!(gathers, 1);
}

#[test]
fn a_failed_forecast_is_held() {
    let mut w = asking(&["a"]);
    let k = to_forecast(&mut w);
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 0.3,
            ending: failure("the harvest could not be read"),
        },
    );
    w.poll();
    w.poll();
    let forecasts = w
        .store
        .journal
        .iter()
        .filter(|line| {
            matches!(line, Line::Assigned { job, .. } if matches!(job.kind, Kind::Forecast { .. }))
        })
        .count();
    assert_eq!(forecasts, 1, "held for the operator, not asked again");
    assert_eq!(w.cost().held.len(), 1);
    assert!(w.sessions.peek("a").iter().all(is_sieve));

    let (range, _, _) = w.sieve_said_to("a").expect("sieving continues");
    w.land("a", range, 100, 1.0, 10);
    assert!(
        w.sessions.peek("a").iter().all(is_sieve),
        "new rows bypassed the hold"
    );
    assert_eq!(w.c.retry_held().len(), 1);
    let (range, _, _) = w.sieve_said_to("a").expect("next range");
    w.land("a", range, 100, 1.0, 10);
    let retry = w
        .said_to("a")
        .into_iter()
        .filter(is_forecast)
        .find_map(|say| job_of(&say).map(|(k, _, _, _)| k))
        .expect("forecast retried");
    assert!(
        w.store.state().cost().held.is_empty(),
        "replay revived the old hold"
    );
    let mut lost = World::open(w.store.clone(), &["a"]);
    lost.poll();
    lost.sessions.hear("a", READY);
    lost.poll();
    assert_eq!(lost.c.run.attempts()[&retry].fate, Fate::Lost);
    assert_eq!(lost.cost().held.len(), 1, "the retry gets one chance");
    w.sessions.hear(
        "a",
        Said::Ended {
            k: retry,
            seconds: 1.0,
            ending: counted(520, 100, 1_000),
        },
    );
    w.poll();
    assert!(
        w.store.state().cost().held.is_empty(),
        "a successful retry stays released"
    );
    let (range, _, _) = w.sieve_said_to("a").expect("more sieving");
    w.land("a", range, 1_000, 1.0, 1_000);
    let fresh = w
        .said_to("a")
        .into_iter()
        .filter(is_forecast)
        .find_map(|say| job_of(&say).map(|(k, _, _, _)| k))
        .expect("fresh forecast");
    let mut resumed = w.crash();
    resumed.poll();
    resumed.sessions.hear("a", READY);
    resumed.poll();
    assert_eq!(resumed.c.run.attempts()[&fresh].fate, Fate::Lost);
    assert!(
        resumed.cost().held.is_empty(),
        "fresh work inherited the old retry marker"
    );
}

#[test]
fn a_kept_answer_ends_a_resumed_run() {
    let mut w = rooting(&["a"]);
    let (k, _, _, _) = w.stage_said_to("a").expect("the lane");
    w.sessions.hear(
        "a",
        Said::Answer {
            k,
            line: "91: 7 13".to_owned(),
            seconds: 4.0,
        },
    );
    w.poll();
    let lines = w.store.journal.len();
    let mut w = w.crash();
    assert_eq!(w.poll(), Progress::Answered("91: 7 13".to_owned()));
    assert_eq!(w.store.journal.len(), lines, "nothing over the answer");
}

/// A small generator, so that a failure names its seed.
struct Draw(u64);

impl Draw {
    fn next(&mut self, below: u64) -> u64 {
        // SplitMix64: enough to scatter a schedule.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % below
    }
}

/// What the hosts of a scripted run do with the job they were given, chosen
/// by `draw`: finish it, say what stages say, or die with it.
fn work_once(w: &mut World, draw: &mut Draw) {
    for host in w.sessions.hosts.clone() {
        for say in w.said_to(&host) {
            let Some((k, kind, _, _)) = job_of(&say) else {
                continue;
            };
            let said = match kind {
                Kind::Forecast { .. } => Said::Ended {
                    k,
                    seconds: 1.0,
                    ending: if draw.next(2) == 0 {
                        counted(10, 5, 9)
                    } else {
                        counted(10, 9, 9)
                    },
                },
                Kind::Gather if draw.next(3) == 0 => Said::Ended {
                    k,
                    seconds: 1.0,
                    ending: Ending::NotEnough,
                },
                Kind::Generators { terms: 0 } => Said::WantsMore {
                    k,
                    bytes: 5,
                    seconds: 1.0,
                    terms: 64,
                },
                // A pricing asks for more search one time in three.
                Kind::Price => Said::Done {
                    k,
                    bytes: 5,
                    seconds: 1.0,
                    lines: if draw.next(3) == 0 { 300 } else { 0 },
                },
                Kind::Lane { .. } => match draw.next(3) {
                    0 => Said::Answer {
                        k,
                        line: "91: 7 13".to_owned(),
                        seconds: 1.0,
                    },
                    _ => Said::Ended {
                        k,
                        seconds: 1.0,
                        ending: Ending::NotEnough,
                    },
                },
                _ => Said::Done {
                    k,
                    bytes: 1 + draw.next(50),
                    seconds: 1.0,
                    lines: u64::from(kind.interval().is_some()) * 40,
                },
            };
            match draw.next(8) {
                // The session dies with the job.
                0 => w.sessions.kill(&host),
                _ => w.sessions.hear(&host, said),
            }
        }
        // A session that came back says it is ready, having nothing.
        w.sessions.hear(&host, READY);
    }
}

/// What must hold of a journal, however the run went: each attempt
/// assigned once, no interval kept twice, the bytes held the sum of what
/// was kept.
fn check_journal(journal: &[Line]) {
    let mut assigned = std::collections::BTreeSet::new();
    let mut intervals = std::collections::BTreeSet::new();
    for line in journal {
        if let Line::Assigned { attempt, .. } = line {
            assert!(assigned.insert(*attempt), "attempt {attempt} twice");
        }
    }
    let run = Run::fold(journal).expect("a run's journal");
    run.kept_beside_agrees();
    for (k, record) in run.attempts() {
        if matches!(record.fate, Fate::Kept | Fate::Taking) {
            if let Some(interval) = record.job.kind.interval() {
                assert!(intervals.insert(interval), "{interval:?} kept twice, {k}");
            }
        }
    }
    let held: u64 = run
        .attempts()
        .values()
        .filter(|record| matches!(record.fate, Fate::Kept | Fate::Taking))
        .map(|record| record.bytes)
        .sum();
    assert_eq!(run.results + run.other, held, "the bytes held");
}

/// Random schedules, a crash of the coordinator anywhere and the store
/// refusing at any time: the run ends with the answer, and the journal is
/// sound at every crash.
#[test]
fn random_schedules_reach_the_answer() {
    for seed in 0..300 {
        let mut draw = Draw(seed);
        let solver = if seed % 2 == 0 {
            Solver::Lanczos
        } else {
            Solver::Wiedemann { slices: 2 }
        };
        let planned = seed % 3 != 0;
        let store = Memory::with(10_000_000, solver, planned);
        let hosts: &[&str] = if seed % 5 == 0 {
            &["a"]
        } else {
            &["a", "b", "c"]
        };
        let mut w = World::open_with(
            store,
            hosts,
            Options {
                first_ask: 0,
                ..options()
            },
        );
        let mut answered = false;
        for _ in 0..4_000 {
            w.store.refusing = draw.next(20) == 0;
            if draw.next(40) == 0 {
                check_journal(&w.store.journal);
                w = w.crash();
            }
            let progress = w.poll_after(CONFIG.run.retry_wait);
            w.c.run.kept_beside_agrees();
            work_once(&mut w, &mut draw);
            if matches!(progress, Progress::Answered(_)) {
                answered = true;
                break;
            }
            // A job lost too often is held for the operator; the operator
            // here always says go on.
            w.c.run.held.clear();
        }
        check_journal(&w.store.journal);
        assert!(answered, "seed {seed}: {:?}", w.c.run.phase);
        let fold = Run::fold(&w.store.journal).expect("a run's journal");
        assert_eq!(fold.phase, w.c.run.phase, "seed {seed}");
        assert_eq!(fold.results, w.c.run.results, "seed {seed}");
    }
}

/// A store that folds each line as it is written, for a run of many
/// attempts: [`Memory`] folds its whole journal at every question.
struct Ledger {
    run: Run,
}

impl Ledger {
    /// A run with its plan given, the first `q` being `first_q`.
    fn planned(first_q: u64) -> Self {
        let lines = [
            Line::Run {
                id: RUN,
                n: N.to_owned(),
                solver: Solver::Lanczos,
            },
            Line::Given {
                seconds: 0.0,
                host: "h000".to_owned(),
                bytes: 0,
            },
            Line::Planned {
                attempt: 0,
                first_q,
            },
        ];
        Self {
            run: Run::fold(&lines).expect("a run's journal"),
        }
    }
}

impl Store for Ledger {
    fn run(&self) -> Run {
        self.run.clone()
    }

    fn free(&self) -> u64 {
        u64::MAX / 4
    }

    fn first_q(&self, _attempt: Attempt) -> Result<u64, Refused> {
        Err(Refused("the plan is the run's already".to_owned()))
    }

    fn append(&mut self, line: &Line) -> Result<(), Refused> {
        self.run.apply(line).map_err(Refused)
    }

    fn check(&self, _host: &str, _attempt: Attempt, _bytes: u64) -> Result<(), Refused> {
        Ok(())
    }

    fn publish(&mut self, _host: &str, _attempt: Attempt) -> Result<(), Refused> {
        Ok(())
    }

    fn left_by(&self, _host: &str, _attempt: Attempt) -> Result<Option<(Header, u64)>, Refused> {
        Ok(None)
    }

    fn discard_left(&mut self, _host: &str, _attempt: Attempt) -> Result<(), Refused> {
        Ok(())
    }

    fn retire(&mut self, _attempt: Attempt) -> Result<(), Refused> {
        Ok(())
    }
}

/// A run on three hundred hosts from its plan to its gather, every host
/// ending each range it is given at two lines a `q` and each forecast
/// counting nine tenths of the lines distinct. Every host has a range
/// until what is kept and in hand reaches the forecast, so none waits on
/// the ranges a run is divided into; the ranges in hand are then a small
/// part of what is needed; each host sieves its share of the ranges; and
/// the intervals kept tile the `q` sieved, each once.
#[test]
fn three_hundred_hosts_all_sieve_to_the_gather() {
    const HOSTS: usize = 300;
    const NEEDED: u64 = 50_000_000;
    const FIRST_Q: u64 = 4_000_000;
    let hosts: Vec<String> = (0..HOSTS).map(|host| format!("h{host:03}")).collect();
    let mut store = Ledger::planned(FIRST_Q);
    let options = Options {
        width: 0,
        first_ask: 0,
        ..options()
    };
    let mut c = Coordinator::open(&store, &hosts, options).expect("the caps fit");
    let mut sessions = Scripted::default();
    let mut clock = Duration::ZERO;
    let mut poll = |c: &mut Coordinator, store: &mut Ledger, sessions: &mut Scripted| {
        clock += CONFIG.run.poll;
        c.poll(store, sessions, clock)
    };
    poll(&mut c, &mut store, &mut sessions);
    for host in &hosts {
        sessions.hear(host, READY);
    }
    let mut sieved: BTreeMap<String, u64> = BTreeMap::new();
    let mut gathering = false;
    while !gathering {
        poll(&mut c, &mut store, &mut sessions);
        let (mut busy, mut in_hand) = (0, 0);
        for (host, say) in std::mem::take(&mut sessions.said) {
            let Some((k, kind, _, _)) = job_of(&say) else {
                continue;
            };
            busy += 1;
            match kind {
                Kind::Sieve { a, b } => {
                    *sieved.entry(host.clone()).or_default() += 1;
                    in_hand += 2 * (b - a);
                    sessions.hear(
                        &host,
                        Said::Done {
                            k,
                            bytes: 20 * (b - a),
                            seconds: 1.0,
                            lines: 2 * (b - a),
                        },
                    );
                }
                Kind::Forecast { lines } => sessions.hear(
                    &host,
                    Said::Ended {
                        k,
                        seconds: 1.0,
                        ending: counted(lines, lines / 10 * 9, NEEDED),
                    },
                ),
                Kind::Gather => gathering = true,
                other => panic!("a {} in the sieve", other.name()),
            }
        }
        let (kept, predicted) = (c.run.lines, c.run.ask.predicted);
        if predicted > 0 && kept + in_hand < predicted {
            assert_eq!(busy, HOSTS, "a host waits with {kept} kept of {predicted}");
        }
        if kept > predicted / 4 {
            assert!(
                in_hand <= NEEDED / 16,
                "{in_hand} lines in hand at once, of {NEEDED} needed"
            );
        }
    }
    c.run.kept_beside_agrees();
    let ranges: u64 = sieved.values().sum();
    let least = sieved.values().min().copied().unwrap_or(0);
    assert_eq!(sieved.len(), HOSTS, "every host sieved");
    assert!(
        least >= CONFIG.run.ranges_a_host / 2,
        "a host sieved {least} ranges of {ranges}"
    );
    let mut kept: Vec<(u64, u64)> = c
        .run
        .attempts()
        .values()
        .filter(|record| record.fate == Fate::Kept)
        .filter_map(|record| record.job.kind.interval())
        .collect();
    kept.sort_unstable();
    assert_eq!(kept.len() as u64, ranges, "every range ended is kept");
    assert_eq!(kept.first().map(|first| first.0), Some(FIRST_Q));
    assert!(
        kept.windows(2).all(|pair| pair[0].1 == pair[1].0),
        "the intervals kept tile what was sieved"
    );
}

#[test]
fn zero_room_does_not_start_more_sieve_ranges() {
    let mut w = World::start(&["a"], 1);
    w.c.caps = (0, 0);
    w.up();
    for _ in 0..20 {
        w.poll();
        assert!(w.sieve_said_to("a").is_none());
    }
    assert_eq!(w.c.run.next_attempt(), 1);
}

#[test]
fn a_forecast_reserves_no_output_space() {
    let mut w = World::start(&["a", "b"], 20_000);
    w.c.options.first_ask = 1;
    w.up();
    let (ka, _, _) = w.sieve_said_to("a").expect("a's range");
    let (kb, _, _) = w.sieve_said_to("b").expect("b's range");
    w.land("a", ka, 100, 1.0, 40);
    let forecast = w.said_to("a").into_iter().find_map(|said| match said {
        Say::Job {
            job: Job {
                kind: Kind::Forecast { .. },
                ..
            },
            room,
            ..
        } => Some(room),
        _ => None,
    });
    assert_eq!(forecast, Some(0));
    w.land("b", kb, 100, 1.0, 40);
    assert!(w
        .said_to("b")
        .into_iter()
        .any(|said| matches!(said, Say::Job { room, .. } if room > 0)));
}

#[test]
fn completed_outputs_replace_overestimates_before_admission() {
    let mut w = World::start(&["a", "b"], 1_000);
    w.c.caps = (1_000, 0);
    w.up();
    let (ka, _, _) = w.sieve_said_to("a").expect("a's range");
    let (kb, _, _) = w.sieve_said_to("b").expect("b's range");
    w.c.run.results = 600;
    w.c.run.bytes_per_q = 6;
    w.done("a", ka, 200, 1.0, 1);
    w.done("b", kb, 150, 1.0, 1);
    w.poll();
    assert_eq!(w.c.run.results, 950);
    assert_eq!(w.c.run.attempts()[&ka].fate, Fate::Kept);
    assert_eq!(w.c.run.attempts()[&kb].fate, Fate::Kept);
}

#[test]
fn a_closed_session_does_not_strand_its_completed_offer_at_stop() {
    let mut w = World::start(&["a"], 1_000);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("range");
    w.done("a", k, 100, 1.0, 1);
    w.sessions.hear("a", Said::Closed);
    w.c.stop(&mut w.sessions, w.clock);
    assert_eq!(w.poll(), Progress::Stopped);
    assert_eq!(w.c.run.attempts()[&k].fate, Fate::Kept);
    assert_eq!(w.c.run.results, 100);
}

#[test]
fn duplicate_endings_do_not_block_the_report_queue() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("range");
    for _ in 0..2 {
        w.sessions.hear(
            "a",
            Said::Ended {
                k,
                seconds: 1.0,
                ending: failure("failed"),
            },
        );
    }
    w.poll();
    assert!(w.c.live.reports.is_empty());
    assert!(w.c.refusal().is_none());
    assert_eq!(w.cost().seconds, 1.0);
}

#[test]
fn a_retried_job_is_not_held_again_by_replaying_its_old_failure() {
    let mut w = World::start(&["a"], 100_000);
    w.up();
    let (k, _, _) = w.sieve_said_to("a").expect("range");
    w.sessions.hear(
        "a",
        Said::Ended {
            k,
            seconds: 1.0,
            ending: failure("failed"),
        },
    );
    w.poll();
    let next = w.sieve_said_to("a").expect("next range").0;
    assert_eq!(w.c.retry_held().len(), 1);
    w.land("a", next, 100, 1.0, 10);
    let retry = w.sieve_said_to("a").expect("retry").0;
    w.land("a", retry, 100, 1.0, 10);
    assert!(w.store.state().cost().held.is_empty());
    assert!(w.crash().cost().held.is_empty());
}

#[test]
fn stopping_uses_the_request_time_not_the_previous_poll() {
    let mut w = World::start(&["a"], 1_000);
    w.up();
    w.clock += 3 * CONFIG.run.poll;
    w.c.stop(&mut w.sessions, w.clock);
    assert_eq!(w.poll_after(Duration::from_millis(1)), Progress::Running);
    assert_eq!(w.poll_after(CONFIG.run.poll), Progress::Stopped);
}

#[test]
fn an_invalid_ending_decides_the_attempt_without_blocking_reports() {
    for seconds in [1.0, -1.0, f64::INFINITY] {
        let mut w = World::start(&["a"], 100_000);
        w.up();
        let (k, _, _) = w.sieve_said_to("a").expect("a sieve");
        w.sessions.hear(
            "a",
            Said::Ended {
                k,
                seconds,
                ending: Ending::NotEnough,
            },
        );
        w.poll();
        assert!(matches!(
            w.c.run.attempts()[&k].fate,
            Fate::Ended(Ending::Failed { .. })
        ));
        assert!(w.c.live.reports.is_empty());
        let run = w.store.state();
        assert!(matches!(
            run.attempts()[&k].fate,
            Fate::Ended(Ending::Failed { .. })
        ));
    }
}

#[test]
fn an_invalid_answer_decides_the_attempt_without_blocking_reports() {
    for (line, seconds) in [("91: 7 13\n", 1.0), ("91: 7 13", -1.0), ("91: 7 12", 1.0)] {
        let mut w = rooting(&["a"]);
        let (k, _, _, _) = w.stage_said_to("a").expect("the lane");
        w.sessions.hear(
            "a",
            Said::Answer {
                k,
                line: line.to_owned(),
                seconds,
            },
        );
        w.poll();
        assert!(matches!(
            w.c.run.attempts()[&k].fate,
            Fate::Ended(Ending::Failed { .. })
        ));
        assert!(w.c.live.reports.is_empty());
        assert!(!matches!(w.store.state().phase, Phase::Answered(_)));
    }
}

#[test]
fn a_late_search_output_does_not_duplicate_its_replacement() {
    let mut w = unplanned(&["a", "b"]);
    let (old, kind, _, _) = w.stage_said_to("a").expect("a search");
    w.sessions.kill("a");
    w.poll();
    w.sessions.hear("a", READY);
    w.poll();
    let (again, same, _, _) = w.stage_said_to("a").expect("the search retried");
    assert_eq!(same, kind);
    w.land("a", again, 50, 1.0, 0);
    let held = w.c.run.other;
    w.done("a", old, 50, 1.0, 0);
    w.poll();
    assert_eq!(w.c.run.other, held);
    assert_ne!(w.c.run.attempts()[&old].fate, Fate::Kept);
    assert_eq!(w.c.run.attempts()[&again].fate, Fate::Kept);
    assert!(w.said_to("a").contains(&Say::Drop(old)));
}
