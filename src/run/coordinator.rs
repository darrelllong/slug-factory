//! The coordinator's process (RUN-PROTOCOL.md, sections 3 and 7): the
//! store opened and locked, the host's lock taken, the sessions started,
//! one poll every five seconds until a lane's answer or a stop. A stop
//! comes over the store's control socket, which `factor run stop` opens;
//! `status` asks the same way. A signal that kills the process is a crash,
//! which `resume` recovers from, by design.

use crate::gnfs::config::CONFIG;
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::protocol::{Coordinator, Progress, Refused, Solver, Store};
use super::record::Line;
use super::session::{Hosts, Launch};
use super::state::{Options, Phase};
use super::store::{given_pair, identity_at, Directory, HostLock, StoreError, HOST_LOCK};

/// Where the run's plan comes from.
pub enum Planning<'a> {
    /// The run's own: the plan it keeps, or search slices and the race.
    Run,
    /// A plan chosen elsewhere: the pair's text and the parameters' lines.
    Given(String, String),
    /// A pair chosen elsewhere, its parameters chosen by the coordinator
    /// once the run is its own: the pair's text, and the choosing, which
    /// gives the parameters' lines or nothing where the pair is not worth
    /// sieving.
    Pair(String, Box<dyn FnOnce() -> Option<String> + 'a>),
}

/// The control socket's name in the system's temporary directory, after
/// the run's identity: a socket's path is short by the system's rule and a
/// store's need not be.
fn control_path(run: super::record::RunId) -> PathBuf {
    std::env::temp_dir().join(format!("factor-{run}.sock"))
}

/// What `start` and `resume` are given beyond the store.
pub struct Setup<'a> {
    /// Reports the coordinator's journal state on this thread.
    pub observer: &'a dyn crate::progress::Observer,
    /// The hosts, the coordinator's own first.
    pub hosts: Vec<String>,
    /// The `ssh` command and options.
    pub ssh: Vec<String>,
    /// The `factor` binary as remote hosts find it.
    pub factor: String,
    /// Whether the run's bulk stays after its answer.
    pub keep: bool,
    /// Hosts given up: their undecided attempts are dropped and redone.
    pub abandon: Vec<String>,
    /// Whether a crashed run found at the directory is to be taken up.
    pub resume: bool,
    /// Whether the jobs held for the operator are released, once, at this
    /// resume: the operator's word that what failed them is mended.
    pub retry: bool,
    /// Where the plan comes from.
    pub plan: Planning<'a>,
    /// Relations before the first forecast.
    pub first_ask: u64,
    /// The operator's caps.
    pub caps: (Option<u64>, Option<u64>),
    /// The largest leading coefficient searched, or `None` for the
    /// schedule's for the number.
    pub leading: Option<u64>,
    /// How the matrix is solved.
    pub solver: Solver,
    /// The threads the coordinator's own worker runs on.
    pub parallelism: crate::Parallelism,
    /// An expert's memory allowance in bytes for every worker, `--memory`;
    /// `None` leaves each worker to the memory its system reports.
    pub memory: Option<u64>,
}

/// Why the run could not be driven.
#[derive(Debug)]
pub enum RunError {
    /// The store.
    Store(StoreError),
    /// This host is in use by another run.
    HostHeld,
    /// The caps.
    Open(super::budget::CapError),
    /// Attempts undecided on hosts this start was not given.
    Stranded(Vec<(u64, String)>),
    /// The system.
    Io(io::Error),
    /// The pair given is not worth sieving: no parameters for it.
    NoPlan,
    /// The run at the directory is on another pair, or on a pair given
    /// that this invocation does not give.
    Pair(String),
    /// The directory holds a run that crashed, and nobody asked for it.
    Unfinished(PathBuf),
    /// The directory holds a run that was aborted.
    Aborted(PathBuf),
    /// The sessions need more open files than the process may have.
    OpenFiles {
        /// The files needed.
        needed: u64,
        /// The files allowed.
        allowed: u64,
    },
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Store(error) => write!(f, "{error}"),
            Self::HostHeld => write!(
                f,
                "this host is in use by another run (`{HOST_LOCK}` is held)"
            ),
            Self::Open(error) => write!(f, "{error}"),
            Self::Stranded(attempts) => {
                let named: Vec<String> = attempts
                    .iter()
                    .map(|(k, host)| format!("{k} on {host}"))
                    .collect();
                write!(
                    f,
                    "attempts undecided on hosts not given: {}; give those hosts, or --abandon HOST for one that is gone",
                    named.join(", ")
                )
            }
            Self::Io(error) => write!(f, "{error}"),
            Self::NoPlan => f.write_str("the pair given is not worth sieving"),
            Self::Pair(why) => f.write_str(why),
            Self::Unfinished(root) => write!(
                f,
                "`{}` holds an unfinished run; --resume takes it up",
                root.display()
            ),
            Self::Aborted(root) => write!(
                f,
                "`{}` holds an aborted run, which does not resume; use another directory",
                root.display()
            ),
            Self::OpenFiles { needed, allowed } => write!(
                f,
                "the hosts given need {needed} open files and this shell allows {allowed}; raise the limit (`ulimit -n {needed}`) and start again"
            ),
        }
    }
}

impl std::error::Error for RunError {}

impl From<StoreError> for RunError {
    fn from(error: StoreError) -> Self {
        Self::Store(error)
    }
}

impl From<io::Error> for RunError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

/// A run started at `root` for `n` and driven to its end: the answer's
/// line, or `None` when stopped.
///
/// # Errors
///
/// [`RunError`].
pub fn start(root: &Path, n: &str, setup: Setup<'_>) -> Result<Option<String>, RunError> {
    let mut store = Directory::start(root, n, setup.solver)?;
    if let Planning::Pair(pair, _) = &setup.plan {
        store.give_pair(pair)?;
    }
    drive(store, setup)
}

/// The run at `root` driven to its end: started where the directory holds
/// none, its answer where it holds one, resumed from a crash only where
/// `setup` asks for that, and an aborted one never.
///
/// # Errors
///
/// [`RunError`].
pub fn run_or_resume(root: &Path, n: &str, setup: Setup<'_>) -> Result<Option<String>, RunError> {
    if !is_run(root) {
        return start(root, n, setup);
    }
    let held = super::store::number_at(root)?;
    if held != n {
        return Err(StoreError::OtherNumber(root.to_path_buf(), held).into());
    }
    match super::store::state_at(root).map(|run| run.phase) {
        Some(Phase::Aborted) => Err(RunError::Aborted(root.to_path_buf())),
        Some(Phase::Answered(_)) => resume(root, setup),
        _ if setup.resume => resume(root, setup),
        _ => Err(RunError::Unfinished(root.to_path_buf())),
    }
}

/// Whether `root` is a run's directory already, started and not removed.
#[must_use]
pub fn is_run(root: &Path) -> bool {
    root.join("lock").exists() && root.join(super::store::JOURNAL).exists()
}

/// The run at `root` resumed and driven to its end; an aborted one is
/// refused.
///
/// # Errors
///
/// [`RunError`].
pub fn resume(root: &Path, setup: Setup<'_>) -> Result<Option<String>, RunError> {
    if super::store::state_at(root).is_some_and(|run| run.phase == Phase::Aborted) {
        return Err(RunError::Aborted(root.to_path_buf()));
    }
    let store = Directory::resume(root)?;
    drive(store, setup)
}

/// The hosts of a run, this one first: named as given, and added where it
/// is not among them, since the coordinator's host works too.
#[must_use]
pub fn own_first(hosts: &[String]) -> Vec<String> {
    let own = std::process::Command::new("hostname")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .filter(|name| !name.trim().is_empty())
        .map_or_else(|| "local".to_owned(), |name| name.trim().to_owned());
    in_order(hosts, &own)
}

/// `hosts` with `own` first, each host once. A name is this host's when
/// it is `own` or its short form. A short `own` also matches a single
/// qualified name; multiple qualified matches are kept as distinct hosts.
/// Two qualified names sharing only a first label are two hosts. A name given
/// twice is one host, kept at its first place; an empty name is no host
/// and is dropped.
fn in_order(hosts: &[String], own: &str) -> Vec<String> {
    fn short(name: &str) -> &str {
        name.split('.').next().unwrap_or(name)
    }
    let mut qualified = hosts
        .iter()
        .filter(|name| short(name) == own && name.as_str() != own);
    let qualified = qualified
        .next()
        .filter(|first| qualified.all(|name| name == *first))
        .map_or(own, String::as_str);
    let mine = |name: &str| name == qualified || name == short(qualified);
    let first = hosts
        .iter()
        .find(|name| mine(name))
        .map_or(own, String::as_str);
    let mut ordered = vec![first.to_owned()];
    for name in hosts {
        if !name.is_empty() && !mine(name) && !ordered.contains(name) {
            ordered.push(name.clone());
        }
    }
    ordered
}

/// The range the search slices divide, the operator's or the schedule's.
fn leading(setup: &Setup<'_>, n: &str) -> u64 {
    setup.leading.unwrap_or_else(|| {
        n.parse()
            .map_or(0, |n| crate::number_field_sieve_leading_max(&n))
    })
}

/// The run's options.
fn options(setup: &Setup<'_>, n: &str) -> Options {
    Options {
        width: 0,
        first_ask: setup.first_ask,
        results_cap: setup.caps.0,
        other_cap: setup.caps.1,
        leading: leading(setup, n),
        in_hand: CONFIG.run.ranges_in_hand,
    }
}

/// The plan landed where the run has none yet, once the run is this
/// process's: a plan given as it is, with no cost; a pair given with its
/// parameters chosen here, charged to attempt 0, and only for the pair the
/// run was started on, so a run resumed before its parameters landed
/// chooses them again and one started on another pair, or on none, is
/// refused; a run started on a pair and resumed without it is refused too.
/// A run resumed under its plan has the plan read back first: a job given
/// a plan its coordinator cannot read fails at once, and every job after
/// it the same way, so the run is refused before any job instead.
fn plan(store: &mut Directory, planning: Planning<'_>, host: &str) -> Result<(), RunError> {
    let run = store.state();
    if let Some(attempt) = run.plan {
        let directory = store.output_dir(attempt);
        let n = run
            .n
            .parse()
            .map_err(|_| RunError::Pair(format!("the run's number `{}` is not decimal", run.n)))?;
        super::plan::read_plan_directory(&directory, &n)
            .map_err(|why| RunError::Store(StoreError::Invalid(directory, why)))?;
        return Ok(());
    }
    if run.attempts().contains_key(&0) {
        return Ok(());
    }
    let given = given_pair(store.root());
    match planning {
        Planning::Run => match given {
            Some(_) => Err(RunError::Pair(format!(
                "`{}` was started on a pair given; give it again",
                store.root().display()
            ))),
            None => Ok(()),
        },
        Planning::Given(pair, parameters) => {
            let complete = complete_settings(&run.n, &pair, &parameters)?;
            Ok(store.give_plan(&pair, &complete, host, 0.0)?)
        }
        Planning::Pair(pair, choose) => {
            if given.as_deref().map(str::trim) != Some(pair.trim()) {
                return Err(RunError::Pair(format!(
                    "`{}` is a run on another pair, or choosing its own; name a work directory for this one",
                    store.root().display()
                )));
            }
            let began = super::clock::user_seconds();
            let parameters = choose().ok_or(RunError::NoPlan)?;
            let seconds = super::clock::user_seconds() - began;
            Ok(store.give_plan(&pair, &parameters, host, seconds)?)
        }
    }
}

/// An expert's settings for `pair`, completed once from the schedule for `n`
/// into the full plan a worker reads, every chosen value written, with the
/// later stages' settings the expert gave kept beside them. A setting of the
/// polynomial search is refused: with the pair given it would do nothing.
fn complete_settings(n: &str, pair: &str, settings: &str) -> Result<String, RunError> {
    use crate::algorithms::number_field_sieve::{PolynomialPair, SieveOverrides};
    let n: rump::BigUint = n
        .parse()
        .map_err(|_| RunError::Pair(format!("the run's number `{n}` is not decimal")))?;
    let pair = PolynomialPair::parse_cado(pair, &n)
        .map_err(|why| RunError::Pair(format!("the pair given: {why}")))?;
    let mut overrides = SieveOverrides::default();
    let mut kept = Vec::new();
    for setting in settings
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        let key = setting.split_once('=').map_or(setting, |(key, _)| key);
        if key.starts_with("search-") {
            return Err(RunError::Pair(format!(
                "`{setting}` sets the polynomial search, which a given pair skips"
            )));
        }
        if !super::plan::apply_override(&mut overrides, setting) {
            return Err(RunError::Pair(format!("`{setting}` is not a setting")));
        }
        // A later stage's setting, once: a later one replaces an earlier,
        // as the overrides do.
        if super::plan::PLAN_OPTIONAL_KEYS.contains(&key) {
            kept.retain(|line: &String| !line.starts_with(&format!("{key}=")));
            kept.push(setting.to_owned());
        }
    }
    let plan = crate::number_field_sieve_complete_plan(&n, pair, overrides)
        .map_err(|refused| RunError::Pair(format!("the pair given: {refused}")))?;
    let mut lines = super::plan::plan_settings(&plan);
    lines.extend(kept);
    Ok(format!("{}\n", lines.join("\n")))
}

/// The open files a run on `hosts` hosts needs in the coordinator's
/// process, its own worker on `threads` threads: a pipe each way for every
/// session, a file a thread of its own worker's job, which reads the
/// results a piece a thread, and `CONFIG.run.open_files_own`.
fn open_files_needed(hosts: usize, threads: usize) -> u64 {
    (2 * hosts as u64)
        .saturating_add(threads as u64)
        .saturating_add(CONFIG.run.open_files_own)
}

/// The open files this process may have, as a shell it starts says, which
/// has the limit this process has: `None` where there is no limit, or no
/// shell to say.
fn open_files_allowed() -> Option<u64> {
    let output = std::process::Command::new("sh")
        .args(["-c", "ulimit -n"])
        .output()
        .ok()?;
    String::from_utf8(output.stdout).ok()?.trim().parse().ok()
}

/// Whether `allowed` open files are enough for the run.
fn open_files_suffice(hosts: usize, threads: usize, allowed: Option<u64>) -> Result<(), RunError> {
    let needed = open_files_needed(hosts, threads);
    match allowed {
        Some(allowed) if allowed < needed => Err(RunError::OpenFiles { needed, allowed }),
        _ => Ok(()),
    }
}

fn drive(mut store: Directory, mut setup: Setup<'_>) -> Result<Option<String>, RunError> {
    if let Phase::Answered(line) = &store.state().phase {
        return Ok(Some(line.clone()));
    }
    for host in &setup.hosts {
        super::attempts::host_name(host)?;
    }
    // Before anything is taken: a session that cannot open its pipes
    // fails at every poll, and the run would go on without its host.
    open_files_suffice(
        setup.hosts.len(),
        setup.parallelism.count(),
        open_files_allowed(),
    )?;
    let Some(host) = HostLock::take(Path::new(HOST_LOCK))? else {
        return Err(RunError::HostHeld);
    };
    let host = Arc::new(host);
    let planning = std::mem::replace(&mut setup.plan, Planning::Run);
    let here = setup.hosts.first().cloned().unwrap_or_default();
    plan(&mut store, planning, &here)?;
    let run = store.state().clone();
    let id = run.id.expect("a store's journal begins with its run");
    let control = Control::open(&control_path(id))?;
    let mut coordinator =
        Coordinator::open(&store, &setup.hosts, options(&setup, &run.n)).map_err(RunError::Open)?;
    for host in &setup.abandon {
        coordinator
            .abandon(host, &mut store)
            .map_err(|Refused(why)| RunError::Io(io::Error::other(why)))?;
    }
    let stranded = coordinator.stranded();
    if !stranded.is_empty() {
        return Err(RunError::Stranded(stranded));
    }
    if setup.retry {
        for (job, why) in coordinator.retry_held() {
            eprintln!("factor run: {job} released, held: {why}");
        }
    }
    let mut hosts = Hosts::new(
        Launch {
            hosts: setup.hosts.clone(),
            parallelism: setup.parallelism,
            factor: setup.factor.clone(),
            ssh: setup.ssh.clone(),
            store: store.root().to_path_buf(),
            slices: match coordinator.solver() {
                Solver::Lanczos => None,
                Solver::Wiedemann { slices } => Some(slices as usize),
            },
            n: run.n.clone(),
            memory: setup.memory,
        },
        Arc::clone(&host),
    );
    let mut stopping = false;
    let started = Instant::now();
    loop {
        let began = Instant::now();
        let progress = coordinator.poll(&mut store, &mut hosts, started.elapsed());
        setup.observer.observe_run(store.state());
        match progress {
            Progress::Running => {}
            Progress::Stopped => {
                // The last line, once every session has been closed: nothing
                // follows it. Not written, the run reads as a crash, which
                // needs asking for all the same. Its bulk stays: a local
                // worker may still be finishing, and nothing here waits for
                // it, so nothing here removes what it writes.
                if let Err(Refused(why)) = store.append(&Line::Aborted) {
                    eprintln!("factor: the abort is not journalled: {why}");
                }
                setup.observer.observe_run(store.state());
                return Ok(None);
            }
            Progress::Answered(line) => {
                // The answer is journalled; the losing lanes are still in
                // their jobs, reading the batch. Nothing is removed under
                // them: every session is ended and every worker waited for
                // first, as the stop path leaves the bulk for the same
                // reason. A worker whose session ended with its attempt
                // open may be writing still, with no session to wait on,
                // and one whose transport ended without its status may be
                // too; the bulk stays for either.
                let open = coordinator.unknown_writers();
                let lost = hosts.quiesce();
                if !setup.keep {
                    if open.is_empty() && lost.is_empty() {
                        // The answer is kept whatever could not be removed.
                        if let Err(error) = store.retire_bulk() {
                            eprintln!("factor: `{}` not cleared: {error}", store.root().display());
                        }
                    } else {
                        let mut why = Vec::new();
                        if !open.is_empty() {
                            why.push(format!(
                                "a worker on {} may still be writing, its session gone with its attempt open",
                                open.join(", ")
                            ));
                        }
                        if !lost.is_empty() {
                            why.push(format!(
                                "the transport to {} ended without the worker's end",
                                lost.join(", ")
                            ));
                        }
                        eprintln!(
                            "factor: `{}` kept: {}",
                            store.root().display(),
                            why.join("; ")
                        );
                    }
                }
                return Ok(Some(line));
            }
        }
        // Until the poll's end, or a worker has spoken: a range done is
        // taken and the next assigned at once, not at the end of the poll.
        while began.elapsed() < CONFIG.run.poll && !hosts.spoke() {
            let slice = CONFIG
                .run
                .poll
                .saturating_sub(began.elapsed())
                .min(CONFIG.run.listen);
            match control.wait(slice) {
                Some(Request::Stop) if !stopping => {
                    stopping = true;
                    coordinator.stop(&mut hosts, started.elapsed());
                }
                Some(Request::Stop) => {}
                Some(Request::Status(mut stream)) => {
                    let cost = coordinator.cost();
                    let _ = writeln!(
                        stream,
                        "{} user seconds over every attempt kept or ended; {} of unknown cost; {} held; highest q {}{}{}",
                        cost.seconds,
                        cost.unknown.len(),
                        cost.held.len(),
                        coordinator.highest(),
                        if coordinator.holding() { "; the sieve held" } else { "" },
                        coordinator
                            .refusal()
                            .map(|why| format!("; waiting on the store: {why}"))
                            .unwrap_or_default()
                    );
                }
                None => {}
            }
        }
    }
}

/// What came over the control socket.
enum Request {
    Stop,
    Status(UnixStream),
}

/// The control socket: `stop` and `status`, one line each.
struct Control {
    listener: UnixListener,
    path: PathBuf,
}

impl Control {
    fn open(path: &Path) -> io::Result<Self> {
        let _ = std::fs::remove_file(path);
        let listener = UnixListener::bind(path)?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            path: path.to_path_buf(),
        })
    }

    /// A request within `at_most`, or none.
    fn wait(&self, at_most: Duration) -> Option<Request> {
        let began = Instant::now();
        loop {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    // A client holds this for one second from its connection
                    // at most, whatever it sends and however slowly: one
                    // deadline for the whole request, and a request of at
                    // most a few bytes.
                    let _ = stream.set_nonblocking(false);
                    let line = read_request(&stream, Duration::from_secs(1));
                    return match line.as_deref() {
                        Some("stop") => Some(Request::Stop),
                        Some("status") => Some(Request::Status(stream)),
                        _ => None,
                    };
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    let left = at_most.saturating_sub(began.elapsed());
                    if left.is_zero() {
                        return None;
                    }
                    std::thread::sleep(left.min(CONFIG.run.listen));
                }
                Err(_) => return None,
            }
        }
    }
}

/// One request line from `stream` within `deadline` of now, a byte at a
/// time under what is left of the deadline, or `None`: at the deadline or
/// past it, past the length, or not text.
fn read_request(stream: &UnixStream, deadline: Duration) -> Option<String> {
    use std::io::Read;
    let began = Instant::now();
    let mut bytes = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        // No time left is the deadline met; a read's timeout cannot be
        // nought.
        let left = deadline
            .checked_sub(began.elapsed())
            .filter(|left| !left.is_zero())?;
        stream.set_read_timeout(Some(left)).ok()?;
        match (&*stream).read(&mut byte) {
            Ok(1) if byte[0] == b'\n' => break,
            Ok(1) if bytes.len() < CONFIG.run.request_bytes => bytes.push(byte[0]),
            _ => return None,
        }
    }
    String::from_utf8(bytes)
        .ok()
        .map(|line| line.trim().to_owned())
}

impl Drop for Control {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// `stop` or `status` sent to the coordinator of the run at `root`; the
/// reply, if any.
///
/// # Errors
///
/// No coordinator is listening there.
pub fn control(root: &Path, request: &str) -> io::Result<String> {
    let mut stream = UnixStream::connect(control_path(identity_at(root)?))?;
    writeln!(stream, "{request}")?;
    let mut reply = String::new();
    BufReader::new(stream).read_line(&mut reply)?;
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An expert's partial settings are completed once into the whole plan
    /// a worker reads: the values given stand, the schedule's fill the rest,
    /// a later stage's setting is kept, and a search setting is refused.
    #[test]
    fn given_settings_are_completed_once_into_a_whole_plan() {
        let n = "8051";
        let pair = "c0: 51\nc1: 0\nc2: 0\nc3: 1\nY0: -20\nY1: 1\n";
        let complete = super::complete_settings(n, pair, "rows=32\nroots=3\n").expect("completes");
        let read = super::super::plan::read_plan_settings(&complete).expect("a whole plan");
        assert_eq!(read.rows, Some(32), "the given value stands");
        assert_eq!(read.roots, Some(3), "a later stage's setting is kept");
        assert!(read.rational_cap.is_some() && read.region_bound.is_some());
        // Completing the completed plan changes nothing: it is done once.
        assert_eq!(
            super::complete_settings(n, pair, &complete).expect("again"),
            complete
        );
        assert!(super::complete_settings(n, pair, "search-keep=8\n").is_err());
        // A saved setting and a later one beside it: the later wins, once.
        let both = format!("{complete}roots=5\nsolver=lanczos\nsolver=wiedemann\nrows=64\n");
        let overridden = super::complete_settings(n, pair, &both).expect("completes");
        let read = super::super::plan::read_plan_settings(&overridden).expect("once each");
        assert_eq!((read.roots, read.rows), (Some(5), Some(64)));
        assert_eq!(
            read.solver,
            Some(crate::algorithms::number_field_sieve::Solver::Wiedemann)
        );
    }

    #[test]
    fn hosts_are_one_each_and_qualified_names_are_told_apart() {
        let names = |list: &[&str]| list.iter().map(|&n| n.to_owned()).collect::<Vec<_>>();
        assert_eq!(
            in_order(&names(&["build.east", "build.west"]), "build.north"),
            names(&["build.north", "build.east", "build.west"]),
            "a shared first label is not one host"
        );
        assert_eq!(
            in_order(&names(&["build", "build.east", "build.west"]), "build"),
            names(&["build", "build.east", "build.west"]),
            "an ambiguous short name cannot identify a qualified host"
        );
        assert_eq!(
            in_order(&names(&["build.east", "build.west"]), "build"),
            names(&["build", "build.east", "build.west"])
        );
        assert_eq!(
            in_order(&names(&["a", "b", "a", "", "b"]), "here"),
            names(&["here", "a", "b"]),
            "a name twice is one host, an empty name none"
        );
        assert_eq!(
            in_order(&names(&["here", "here.soe", "x"]), "here"),
            names(&["here", "x"]),
            "this host under two names is this host once"
        );
    }

    #[test]
    fn this_host_comes_first_however_it_is_named() {
        let names = |list: &[&str]| list.iter().map(|&n| n.to_owned()).collect::<Vec<_>>();
        assert_eq!(in_order(&[], "here"), names(&["here"]));
        assert_eq!(
            in_order(&names(&["a", "here.soe", "b"]), "here"),
            names(&["here.soe", "a", "b"])
        );
        assert_eq!(
            in_order(&names(&["a", "here"]), "here.soe"),
            names(&["here", "a"])
        );
        assert_eq!(
            in_order(&names(&["a", "b"]), "here"),
            names(&["here", "a", "b"])
        );
    }

    /// A run whose sessions' pipes pass the open files allowed is refused
    /// with the count to raise the limit to; no limit, or one that is
    /// enough, lets it start.
    #[test]
    fn hosts_past_the_open_files_allowed_are_refused_with_the_count() {
        let needed = open_files_needed(1_000, 64);
        assert_eq!(needed, 2_000 + 64 + CONFIG.run.open_files_own);
        assert!(matches!(
            open_files_suffice(1_000, 64, Some(1_024)),
            Err(RunError::OpenFiles { needed: n, allowed: 1_024 }) if n == needed
        ));
        assert!(open_files_suffice(1_000, 64, Some(needed)).is_ok());
        assert!(open_files_suffice(1_000, 64, None).is_ok());
        assert!(open_files_suffice(4, 20, Some(1_024)).is_ok());
        // This process's own limit reads as a count or as none.
        assert!(open_files_allowed().is_none_or(|allowed| allowed > 0));
    }

    fn socket(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "factoring-control-{name}-{}.sock",
            std::process::id()
        ))
    }

    #[test]
    fn a_slow_client_holds_the_coordinator_a_second_at_most() {
        let path = socket("slow");
        let control = Control::open(&path).expect("bound");
        let client = path.clone();
        std::thread::spawn(move || {
            let mut stream = UnixStream::connect(client).expect("connected");
            for byte in b"statusxx" {
                let _ = stream.write_all(&[*byte]);
                std::thread::sleep(Duration::from_millis(300));
            }
        });
        let began = Instant::now();
        let request = control.wait(Duration::from_secs(5));
        assert!(request.is_none(), "a request never finished is none");
        assert!(
            began.elapsed() < Duration::from_millis(1800),
            "waited {:?}",
            began.elapsed()
        );
        // A whole request within the deadline is read.
        let client = path.clone();
        std::thread::spawn(move || {
            let mut stream = UnixStream::connect(client).expect("connected");
            let _ = stream.write_all(b"stop\n");
            std::thread::sleep(Duration::from_millis(200));
        });
        assert!(matches!(
            control.wait(Duration::from_secs(5)),
            Some(Request::Stop)
        ));
        drop(control);
        assert!(!path.exists(), "the socket goes with the control");
    }
}
