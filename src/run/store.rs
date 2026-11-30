//! The store (RUN-PROTOCOL.md, sections 1, 3, 5 and 6): the run's directory,
//! on a file system every host of the run sees, locked for the
//! coordinator's life. It holds `journal`, the run's only record, `outputs/`
//! by attempt, `workers/` by host, and `lock`. The coordinator alone
//! publishes: an output is taken whole, by rename out of its worker's
//! directory, or not at all; the journal's torn tail is cut at open, and
//! a line is written only where the run the journal holds admits it.

use crate::gnfs::config::CONFIG;
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use rump::BigUint;

use super::attempts;
use super::protocol::{Refused, Store};
use super::record::{Attempt, Header, Line, RunId, Solver};
use super::state::{Phase, Run, OUTPUTS};
use super::volume;

/// The lock file, held with the kernel's advisory lock for the
/// coordinator's life.
const LOCK: &str = "lock";
/// The journal.
pub(super) const JOURNAL: &str = "journal";
/// The host lock: one run's processes on a host at a time.
pub const HOST_LOCK: &str = "/var/tmp/factor-host.lock";
/// The plan's first special `q`, as its parameters name it.
const FIRST_Q: &str = "q-lower=";

/// The directory under a run's holding the runs of its cofactors, each
/// named by its number.
const COFACTORS: &str = "cofactors";

/// Every name a run writes in its directory.
const LAYOUT: [&str; 5] = [LOCK, JOURNAL, OUTPUTS, attempts::WORKERS, COFACTORS];

/// Why a store could not be opened.
#[derive(Debug)]
pub enum StoreError {
    /// The lock is held: another coordinator has the directory.
    Held(PathBuf),
    /// The directory is a run on another number.
    OtherNumber(PathBuf, String),
    /// A path a new run would write already exists; the run does not own it.
    Reserved(PathBuf),
    /// Not a store: no `lock` and `journal` where one was expected.
    NotAStore(PathBuf),
    /// A store's file is not what it should be.
    Invalid(PathBuf, String),
    /// The system refused.
    Io(PathBuf, io::Error),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Held(path) => write!(f, "`{}` is held by another coordinator", path.display()),
            Self::OtherNumber(path, number) => {
                write!(f, "`{}` is a run on {number}", path.display())
            }
            Self::Reserved(path) => write!(
                f,
                "`{}` exists and a run would write there; use another directory",
                path.display()
            ),
            Self::NotAStore(path) => write!(f, "`{}` is not a run's store", path.display()),
            Self::Invalid(path, why) => write!(f, "`{}` {why}", path.display()),
            Self::Io(path, error) => write!(f, "`{}`: {error}", path.display()),
        }
    }
}

impl std::error::Error for StoreError {}

/// The store, open and locked.
pub struct Directory {
    root: PathBuf,
    _lock: File,
    journal: File,
    #[cfg(test)]
    lines: Vec<Line>,
    /// What the lines come to.
    run: Run,
    /// The journal's bytes: its committed lines and nothing else.
    length: u64,
    /// A write failed and left the file's tail unknown: nothing is appended
    /// until the file is back to `length`.
    torn: bool,
    #[cfg(test)]
    fault: Option<Fault>,
}

/// A journal write made to fail, for the tests of the append.
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    /// This many bytes of the line reach the file, then the write fails.
    Partial(usize),
    /// The whole line reaches the file, then the sync fails.
    Sync,
    /// The restoring truncation fails too.
    Restore,
}

/// A path's error.
fn at(path: &Path) -> impl Fn(io::Error) -> StoreError + '_ {
    move |error| StoreError::Io(path.to_path_buf(), error)
}

/// An I/O error as the coordinator hears it.
fn refused(error: io::Error) -> Refused {
    Refused(error.to_string())
}

impl Directory {
    /// A new store at `root` for `n`: the directory made if absent, refused
    /// if it holds a store already, or anything by a name the run writes,
    /// which the run would replace or remove as its own. What else is there
    /// is not touched. The lock is created exclusively, so of two starts
    /// one wins.
    ///
    /// # Errors
    ///
    /// [`StoreError`].
    pub fn start(root: &Path, n: &str, solver: Solver) -> Result<Self, StoreError> {
        let root = &absolute(root)?;
        Run::default()
            .admits(&Line::Run {
                id: RunId(0),
                n: n.to_owned(),
                solver,
            })
            .map_err(|why| StoreError::Invalid(root.join(JOURNAL), why))?;
        if root.join(LOCK).exists() && root.join(JOURNAL).exists() {
            return Err(StoreError::Held(root.to_path_buf()));
        }
        // Each name itself: a link there is refused whatever it points at.
        for name in LAYOUT {
            let path = root.join(name);
            if std::fs::symlink_metadata(&path).is_ok() {
                return Err(StoreError::Reserved(path));
            }
        }
        std::fs::create_dir_all(root).map_err(at(root))?;
        match File::create_new(root.join(LOCK)) {
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                return Err(StoreError::Held(root.to_path_buf()));
            }
            created => drop(created.map_err(at(root))?),
        }
        let lock = Self::take_lock(root)?;
        for name in [OUTPUTS, attempts::WORKERS] {
            std::fs::create_dir_all(root.join(name)).map_err(at(root))?;
        }
        let path = root.join(JOURNAL);
        let journal = OpenOptions::new()
            .create(true)
            .append(true)
            .read(true)
            .open(&path)
            .map_err(at(&path))?;
        let mut this = Self {
            root: root.to_path_buf(),
            _lock: lock,
            journal,
            #[cfg(test)]
            lines: Vec::new(),
            run: Run::default(),
            length: 0,
            torn: false,
            #[cfg(test)]
            fault: None,
        };
        let line = Line::Run {
            id: RunId(random().map_err(at(root))?),
            n: n.to_owned(),
            solver,
        };
        this.append(&line)
            .map_err(|Refused(why)| StoreError::Invalid(path, why))?;
        volume::sync_directory(root).map_err(at(root))?;
        Ok(this)
    }

    /// The store at `root`, locked, its journal cut to its last complete
    /// line and folded, a line the run refuses refusing the store.
    ///
    /// # Errors
    ///
    /// [`StoreError`].
    pub fn resume(root: &Path) -> Result<Self, StoreError> {
        let root = &absolute(root)?;
        if !root.join(LOCK).exists() || !root.join(JOURNAL).exists() {
            return Err(StoreError::NotAStore(root.to_path_buf()));
        }
        let lock = Self::take_lock(root)?;
        let path = root.join(JOURNAL);
        let (journal, _lines, run) = cut_torn_tail(&path)?;
        let length = journal.metadata().map_err(at(&path))?.len();
        Ok(Self {
            root: root.to_path_buf(),
            _lock: lock,
            journal,
            #[cfg(test)]
            lines: _lines,
            run,
            length,
            torn: false,
            #[cfg(test)]
            fault: None,
        })
    }

    /// `root/lock` locked for this process's life, or held by another.
    fn take_lock(root: &Path) -> Result<File, StoreError> {
        let path = root.join(LOCK);
        let lock = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(at(&path))?;
        try_lock_awhile(&lock).map_err(|error| match error {
            Some(error) => StoreError::Io(path.clone(), error),
            None => StoreError::Held(root.to_path_buf()),
        })?;
        Ok(lock)
    }

    /// One line written and synced. A failure says nothing of how much
    /// reached the file, which is why [`Self::restore`] comes before the next.
    fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        #[cfg(test)]
        match self.fault {
            Some(Fault::Partial(written)) => {
                self.journal.write_all(&bytes[..written])?;
                return Err(io::Error::other("fault in the write"));
            }
            Some(Fault::Sync) => {
                self.journal.write_all(bytes)?;
                return Err(io::Error::other("fault in the sync"));
            }
            _ => {}
        }
        self.journal.write_all(bytes)?;
        self.journal.sync_data()
    }

    /// The journal back to its committed lines, after a write that failed:
    /// a line not known to be whole is not a line, and the run did not act
    /// on it. Until this succeeds nothing is appended.
    fn restore(&mut self) -> io::Result<()> {
        if !self.torn {
            return Ok(());
        }
        #[cfg(test)]
        if self.fault.take() == Some(Fault::Restore) {
            return Err(io::Error::other("fault in the restore"));
        }
        self.journal.set_len(self.length)?;
        self.journal.sync_all()?;
        self.torn = false;
        Ok(())
    }

    /// The directory.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The directory an attempt's output is kept in.
    #[must_use]
    pub fn output_dir(&self, attempt: Attempt) -> PathBuf {
        self.root.join(OUTPUTS).join(attempt.to_string())
    }

    /// The pair given at the start, kept in attempt 0 before its parameters
    /// are chosen.
    ///
    /// # Errors
    ///
    /// The file could not be written.
    pub fn give_pair(&mut self, pair: &str) -> Result<(), StoreError> {
        let path = self.output_dir(0).join(crate::run::plan::PAIR);
        land(&path, pair.as_bytes()).map_err(at(&path))
    }

    /// A plan given, or chosen here for the pair given, by `host` in
    /// `seconds` of user time: the pair's text and the parameters' lines,
    /// kept in attempt 0 as the race's output would be, so that everything
    /// after reads it the same way.
    ///
    /// # Errors
    ///
    /// The files could not be written.
    pub fn give_plan(
        &mut self,
        pair: &str,
        parameters: &str,
        host: &str,
        seconds: f64,
    ) -> Result<(), StoreError> {
        let directory = self.output_dir(0);
        for (name, text) in [
            (crate::run::plan::PAIR, pair),
            (crate::run::plan::PARAMETERS, parameters),
        ] {
            land(&directory.join(name), text.as_bytes()).map_err(at(&directory))?;
        }
        self.append(&Line::Given {
            seconds,
            host: host.to_owned(),
            bytes: (pair.len() + parameters.len()) as u64,
        })
        .map_err(|Refused(why)| StoreError::Invalid(self.root.join(JOURNAL), why))
    }

    /// What the journal comes to.
    #[must_use]
    pub fn state(&self) -> &Run {
        &self.run
    }

    /// The journal's lines.
    #[cfg(test)]
    fn journal(&self) -> &[Line] {
        &self.lines
    }

    /// The bulk of a run that has its answer removed: the worker
    /// directories and every output but the plan. The journal stays, as
    /// the run's record. A run on a network file system may leave a file
    /// another process still has open, and what could not go stays.
    ///
    /// # Errors
    ///
    /// The first path that could not be removed.
    pub fn retire_bulk(&mut self) -> io::Result<()> {
        let plan = self.run.plan.map(|plan| self.output_dir(plan));
        let mut first = None;
        let mut removed = |result: io::Result<()>| {
            if let Err(error) = result {
                first.get_or_insert(error);
            }
        };
        removed(remove_under(&self.root.join(attempts::WORKERS)));
        for entry in std::fs::read_dir(self.root.join(OUTPUTS))? {
            let path = entry?.path();
            if Some(&path) != plan.as_ref() {
                removed(std::fs::remove_dir_all(&path));
            }
        }
        first.map_or(Ok(()), Err)
    }
}

impl Store for Directory {
    fn run(&self) -> Run {
        self.run.clone()
    }

    fn free(&self) -> u64 {
        volume::free(&self.root).unwrap_or(0)
    }

    fn first_q(&self, attempt: Attempt) -> Result<u64, Refused> {
        let path = self.output_dir(attempt).join(crate::run::plan::PARAMETERS);
        let text = std::fs::read_to_string(&path)
            .map_err(|error| Refused(format!("`{}`: {error}", path.display())))?;
        text.lines()
            .find_map(|line| line.trim().strip_prefix(FIRST_Q)?.parse().ok())
            .ok_or_else(|| Refused(format!("`{}` names no first q", path.display())))
    }

    fn append(&mut self, line: &Line) -> Result<(), Refused> {
        self.run
            .admits(line)
            .map_err(|why| Refused(format!("the journal does not admit `{line}`: {why}")))?;
        let refused = |error: io::Error| Refused(format!("the journal: {error}"));
        self.restore().map_err(refused)?;
        let text = format!("{line}\n");
        self.torn = true;
        self.write(text.as_bytes()).map_err(refused)?;
        self.torn = false;
        self.length += text.len() as u64;
        #[cfg(test)]
        self.lines.push(line.clone());
        self.run.effect(line);
        Ok(())
    }

    fn check(&self, host: &str, attempt: Attempt, bytes: u64) -> Result<(), Refused> {
        let source = attempts::output_of(&self.root, host, attempt).map_err(refused)?;
        // Named by a worker on another host: looked for after its
        // directories are read, the parents first.
        let parent = source.parent().unwrap_or(&self.root);
        for directory in [parent.parent().unwrap_or(&self.root), parent] {
            volume::refresh(directory).map_err(refused)?;
        }
        if !source.is_dir() {
            return Err(Refused(format!(
                "`{}` is not an output directory",
                source.display()
            )));
        }
        let found = attempts::bytes_under(&source).map_err(refused)?;
        if found == bytes {
            return Ok(());
        }
        Err(Refused(format!(
            "`{}` holds {found} bytes, not the {bytes} its worker said",
            source.display()
        )))
    }

    fn publish(&mut self, host: &str, attempt: Attempt) -> Result<(), Refused> {
        let source = attempts::output_of(&self.root, host, attempt).map_err(refused)?;
        let target = self.output_dir(attempt);
        if !target.exists() {
            std::fs::rename(&source, &target).map_err(refused)?;
        }
        volume::sync_directory(&self.root.join(OUTPUTS)).map_err(refused)?;
        attempts::discard(&self.root, host, attempt).map_err(refused)
    }

    fn left_by(&self, host: &str, attempt: Attempt) -> Result<Option<(Header, u64)>, Refused> {
        attempts::complete_output(&self.root, host, attempt).map_err(refused)
    }

    fn discard_left(&mut self, host: &str, attempt: Attempt) -> Result<(), Refused> {
        attempts::discard(&self.root, host, attempt).map_err(refused)
    }

    fn retire(&mut self, attempt: Attempt) -> Result<(), Refused> {
        match std::fs::remove_dir_all(self.output_dir(attempt)) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => Err(refused(error)),
            _ => Ok(()),
        }
    }
}

/// The run saved at `root` as its journal stands, read without the lock:
/// `None` where there is no journal; the run its complete lines fold to,
/// a torn last line dropped as the coordinator drops it; and why not
/// where there is a journal that is not a run's record: not readable,
/// not a file, not text, holding a line that is not a record or no
/// complete line, or lines that fold to no run. What decides whether a
/// run starts, resumes or answers from here asks this and refuses what
/// it cannot read, since a journal read wrong authorizes nothing. The
/// journal is read and folded whole at each call, work in its lines.
///
/// # Errors
///
/// [`StoreError::Io`] where the journal is there and cannot be read;
/// [`StoreError::Invalid`] where it is not a run's record.
pub fn saved_run(root: &Path) -> Result<Option<Run>, StoreError> {
    let path = root.join(JOURNAL);
    let text = match std::fs::read(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(StoreError::Io(path, error)),
    };
    let complete = text
        .iter()
        .rposition(|&byte| byte == b'\n')
        .map_or(0, |at| at + 1);
    let lines = records(&path, &text[..complete])?;
    if lines.is_empty() {
        return Err(StoreError::Invalid(
            path,
            "holds no complete record".to_owned(),
        ));
    }
    Run::fold(&lines)
        .map(Some)
        .map_err(|rejected| StoreError::Invalid(path, rejected.to_string()))
}

/// The run at `root` as [`saved_run`] reads it, and `None` for whatever
/// it refuses: for placing a cofactor's directory ([`directory_for`]) and
/// the coordinator's look at a phase, where what cannot be read is not an
/// answer and the admission before them has refused it already.
#[must_use]
pub fn state_at(root: &Path) -> Option<Run> {
    saved_run(root).ok().flatten()
}

/// The run's identity at `root`, for a worker to see it is this run's.
///
/// # Errors
///
/// The journal could not be read here, or does not begin with a run.
pub fn identity_at(root: &Path) -> io::Result<RunId> {
    let path = root.join(JOURNAL);
    let mut text = String::new();
    BufReader::new(File::open(&path)?).read_line(&mut text)?;
    let first = Line::parse(text.trim_end());
    match first {
        Some(Line::Run { id, .. }) => Ok(id),
        _ => Err(io::Error::other(format!(
            "`{}` does not begin with a run",
            path.display()
        ))),
    }
}

/// `root` from anywhere: what the store names is read by workers started
/// elsewhere and through links in directories below it.
fn absolute(root: &Path) -> Result<PathBuf, StoreError> {
    std::path::absolute(root).map_err(at(root))
}

/// The directory of the run on `n` under `root`: `root` itself, or, where
/// the run there answered a number `n` properly divides, `n`'s own below
/// it, named by `n`: however the parts of an answer overlap, one number has
/// one run.
#[must_use]
pub fn directory_for(root: &Path, n: &BigUint) -> PathBuf {
    let cofactor = state_at(root)
        .filter(|run| matches!(run.phase, Phase::Answered(_)))
        .and_then(|run| run.n.parse::<BigUint>().ok())
        .is_some_and(|parent| parent != *n && parent.rem(n).is_zero());
    if cofactor {
        root.join(COFACTORS).join(n.to_string())
    } else {
        root.to_path_buf()
    }
}

/// The bulk of the answered run at `root` retired as the run that answered
/// retires it (RUN-PROTOCOL.md, section 6), where nothing says a writer
/// may be alive: no attempt assigned or abandoned, no session being up to
/// ask. `Ok(false)` where an attempt is open and the bulk stays.
///
/// # Errors
///
/// The directory is not an answered run's, its lock is held, or a path
/// could not be removed.
pub fn retire_answered(root: &Path) -> Result<bool, StoreError> {
    let mut store = Directory::resume(root)?;
    if !matches!(store.run.phase, Phase::Answered(_)) {
        return Err(StoreError::Invalid(
            root.join(JOURNAL),
            "is not an answered run's".to_owned(),
        ));
    }
    let open = store.run.attempts().values().any(|record| {
        matches!(
            record.fate,
            super::state::Fate::Assigned | super::state::Fate::Abandoned
        )
    });
    if open {
        return Ok(false);
    }
    store.retire_bulk().map_err(at(root))?;
    Ok(true)
}

/// The number of the run at `root`.
///
/// # Errors
///
/// [`StoreError`].
pub fn number_at(root: &Path) -> Result<String, StoreError> {
    state_at(root)
        .map(|run| run.n)
        .ok_or_else(|| StoreError::NotAStore(root.to_path_buf()))
}

/// The pair given at the start of the run at `root`, read without the
/// lock; `None` where none was, or the directory is not a run's.
#[must_use]
pub fn given_pair(root: &Path) -> Option<String> {
    let path = root.join(OUTPUTS).join("0").join(crate::run::plan::PAIR);
    std::fs::read_to_string(path).ok()
}

/// The pair a run's directory at `root` keeps as its plan, read without
/// the lock; `None` where there is no run or no plan yet.
#[must_use]
pub fn kept_pair(root: &Path) -> Option<String> {
    let plan = state_at(root)?.plan?;
    let path = root
        .join(super::state::output(plan))
        .join(crate::run::plan::PAIR);
    std::fs::read_to_string(path).ok()
}

/// The host's lock, held for a process's life: one run's processes on a
/// host at a time.
pub struct HostLock {
    _file: File,
}

impl HostLock {
    /// The lock at `path`, or `None` where another holds it.
    ///
    /// # Errors
    ///
    /// The file could not be opened.
    pub fn take(path: &Path) -> io::Result<Option<Self>> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        match try_lock_awhile(&file) {
            Ok(()) => Ok(Some(Self { _file: file })),
            Err(None) => Ok(None),
            Err(Some(error)) => Err(error),
        }
    }
}

/// The advisory lock on `file` within `CONFIG.run.lock_patience`: `Err(None)` where
/// another process holds it past that.
fn try_lock_awhile(file: &File) -> Result<(), Option<io::Error>> {
    let began = std::time::Instant::now();
    loop {
        match try_lock(file) {
            Err(None) if began.elapsed() < CONFIG.run.lock_patience => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            other => return other,
        }
    }
}

/// The advisory lock on `file`, now or not at all: `Err(None)` where
/// another process holds it.
fn try_lock(file: &File) -> Result<(), Option<io::Error>> {
    match file.try_lock() {
        Ok(()) => Ok(()),
        Err(std::fs::TryLockError::WouldBlock) => Err(None),
        Err(std::fs::TryLockError::Error(error)) => Err(Some(error)),
    }
}

/// The journal opened for appending and read: its last line cut where it
/// has no newline, a line the coordinator did not finish being gone and
/// never joined to the next; every complete line read as a record, and a
/// complete line that is not one refused, since a journal read wrong
/// authorizes nothing.
fn cut_torn_tail(path: &Path) -> Result<(File, Vec<Line>, Run), StoreError> {
    let mut journal = OpenOptions::new()
        .read(true)
        .append(true)
        .open(path)
        .map_err(at(path))?;
    let mut text = Vec::new();
    journal.read_to_end(&mut text).map_err(at(path))?;
    let complete = text
        .iter()
        .rposition(|&byte| byte == b'\n')
        .map_or(0, |at| at + 1);
    let lines = records(path, &text[..complete])?;
    let torn = complete < text.len();
    drop(text);
    if lines.is_empty() {
        return Err(StoreError::Invalid(
            path.to_path_buf(),
            "holds no lines".to_owned(),
        ));
    }
    let run = Run::fold(&lines)
        .map_err(|rejected| StoreError::Invalid(path.to_path_buf(), rejected.to_string()))?;
    if torn {
        journal.set_len(complete as u64).map_err(at(path))?;
        journal.sync_all().map_err(at(path))?;
    }
    Ok((journal, lines, run))
}

/// The records in `text`, the complete lines of the journal at `path`:
/// every line a record, or why not, bytes that are not text or a line
/// that is not a record.
fn records(path: &Path, text: &[u8]) -> Result<Vec<Line>, StoreError> {
    let text = std::str::from_utf8(text).map_err(|_| {
        StoreError::Invalid(
            path.to_path_buf(),
            "holds bytes that are not text".to_owned(),
        )
    })?;
    text.lines()
        .map(|line| {
            Line::parse(line).ok_or_else(|| {
                StoreError::Invalid(path.to_path_buf(), format!("holds `{line}`, not a record"))
            })
        })
        .collect()
}

/// Everything under `directory` removed, the directory itself left.
fn remove_under(directory: &Path) -> io::Result<()> {
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    for entry in entries {
        let path = entry?.path();
        if path.is_dir() {
            std::fs::remove_dir_all(&path)?;
        } else {
            std::fs::remove_file(&path)?;
        }
    }
    Ok(())
}

/// `bytes` landed at `path` whole and durably: written to a temporary
/// beside it, synced, renamed, the directory synced.
fn land(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path.parent().expect("an output's file has a directory");
    std::fs::create_dir_all(parent)?;
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    let mut file = File::create(&part)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    std::fs::rename(&part, path)?;
    volume::sync_directory(parent)?;
    volume::sync_directory(parent.parent().expect("an output has a store directory"))
}

/// 128 random bits from the system's `/dev/urandom`, the one source a
/// run's identity is drawn from: a run is not started without them, since
/// nothing else here is shown not to repeat.
fn random() -> io::Result<u128> {
    let mut bytes = [0u8; 16];
    File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(u128::from_le_bytes(bytes))
}

#[cfg(test)]
mod tests;
