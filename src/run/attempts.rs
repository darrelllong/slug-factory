//! What a worker keeps in the run's directory (RUN-PROTOCOL.md, sections 2
//! and 4): a directory for its host, with a directory an attempt under
//! it. An attempt's output is complete when its header file is there,
//! written last and after its files are synced; only complete outputs are
//! offered, and a session that starts offers every one it holds. The
//! coordinator takes an output by renaming it out of here. An attempt's
//! bytes count against the room it was assigned with.
//!
//! One reader, `read_complete`, says what an attempt's directory holds,
//! for the worker starting and for the coordinator reading what a host
//! left alike: no header is no output; a header that cannot be read, is
//! not one, names another attempt, or has no output directory in either place is
//! a fault, never an absence, since either would open finished work to
//! being done again.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

use super::record::{Attempt, Header};

/// The file under an attempt's directory holding its header once the
/// output is complete.
const HEADER: &str = "header";
/// The header while it is being written, renamed to [`HEADER`] whole.
const HEADER_PART: &str = "header.part";
/// The directory under an attempt's holding its output.
const OUT: &str = "out";
/// The directory under a run's holding the hosts' attempts.
pub(super) const WORKERS: &str = "workers";

/// Where attempt `k` of `host` keeps its output, under the run's directory.
///
/// # Errors
///
/// `host` is not a name a directory can have ([`host_name`]).
pub fn output_of(store: &Path, host: &str, k: Attempt) -> io::Result<PathBuf> {
    Ok(host_root(store, host)?.join(k.to_string()).join(OUT))
}

/// `host` as the one path component its directory is named by: not empty,
/// not `.` or `..`, and holding no separator; anything else would name a
/// directory elsewhere than under the run's.
///
/// # Errors
///
/// The name is not one.
pub fn host_name(host: &str) -> io::Result<&str> {
    if host.is_empty()
        || host == "."
        || host == ".."
        || host.starts_with('-')
        || host.contains(['/', '\0'])
        || host.chars().any(char::is_whitespace)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("`{host}` is not a host's name: one word, no separator"),
        ));
    }
    Ok(host)
}

/// Attempt `k` of `host` as it stands under the run's directory, where it
/// is complete: its header and its bytes, read from any host. The header
/// is written last, so a complete attempt's files are whole, and no
/// header is no output; `None` then, and only then.
///
/// # Errors
///
/// What is there could not be read, or is not a complete attempt's.
pub fn complete_output(store: &Path, host: &str, k: Attempt) -> io::Result<Option<(Header, u64)>> {
    let root = host_root(store, host)?;
    let directory = root.join(k.to_string());
    // Made on another host: read before looked in.
    for seen in [&root, &directory] {
        match super::volume::refresh(seen) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        }
    }
    read_complete(store, &directory, k)
}

/// What attempt `k`'s directory holds, where it is complete: the header
/// and the output's bytes. No header is `None`; a header that cannot be
/// read, is not one, names another attempt, or has no output directory
/// here or in the published store is an error.
fn read_complete(store: &Path, directory: &Path, k: Attempt) -> io::Result<Option<(Header, u64)>> {
    let path = directory.join(HEADER);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(io::Error::new(
                error.kind(),
                format!("`{}`: {error}", path.display()),
            ))
        }
    };
    let header = Header::parse(text.trim_end())
        .ok_or_else(|| io::Error::other(format!("`{}` is not a header", path.display())))?;
    if header.attempt != k {
        return Err(io::Error::other(format!(
            "`{}` is attempt {}'s header",
            path.display(),
            header.attempt
        )));
    }
    let mut out = directory.join(OUT);
    if !out.is_dir() {
        // Publication can precede removal of the worker's header.
        out = store.join(super::state::output(k));
    }
    if !out.is_dir() {
        return Err(io::Error::other(format!(
            "`{}` has a header and no output directory",
            directory.display()
        )));
    }
    Ok(Some((header, bytes_under(&out)?)))
}

/// Attempt `k` of `host` removed from under the run's directory.
///
/// # Errors
///
/// It is there and could not be removed.
pub fn discard(store: &Path, host: &str, k: Attempt) -> io::Result<()> {
    match std::fs::remove_dir_all(host_root(store, host)?.join(k.to_string())) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        other => other,
    }
}

/// A host's directory under the run's, the host's name admitted first.
fn host_root(store: &Path, host: &str) -> io::Result<PathBuf> {
    Ok(store.join(WORKERS).join(host_name(host)?))
}

/// A host's directory in one run's.
pub struct Attempts {
    root: PathBuf,
}

impl Attempts {
    /// The directory for `host` under the run's at `store`, made if absent.
    ///
    /// # Errors
    ///
    /// The directory could not be made.
    pub fn open(store: &Path, host: &str) -> io::Result<Self> {
        let root = host_root(store, host)?;
        std::fs::create_dir_all(&root)?;
        // The names made, durable: the host's directory in the run's.
        super::volume::sync_directory(&root)?;
        super::volume::sync_directory(&store.join(WORKERS))?;
        Ok(Self { root })
    }

    /// Where attempt `k` keeps its output.
    #[must_use]
    pub fn out(&self, k: Attempt) -> PathBuf {
        self.root.join(k.to_string()).join(OUT)
    }

    /// The bytes of attempt `k`'s output.
    ///
    /// # Errors
    ///
    /// The output could not be read.
    pub fn bytes(&self, k: Attempt) -> io::Result<u64> {
        bytes_under(&self.out(k))
    }

    /// Every complete output held: its header and its bytes, by attempt.
    /// What is under the directory and is not an attempt's directory is
    /// not one, and is passed over.
    ///
    /// # Errors
    ///
    /// The directory could not be read, or an attempt's is damaged, as
    /// `read_complete` has it: nothing is offered then, so that no output
    /// is taken for lost.
    pub fn held(&self) -> io::Result<Vec<(Header, u64)>> {
        let mut held = Vec::new();
        let store = self
            .root
            .parent()
            .and_then(Path::parent)
            .expect("workers/host");
        for entry in std::fs::read_dir(&self.root)? {
            let directory = entry?.path();
            let attempt = directory
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.parse::<Attempt>().ok());
            let Some(k) = attempt.filter(|_| directory.is_dir()) else {
                continue;
            };
            held.extend(read_complete(store, &directory, k)?.map(|found| (k, found)));
        }
        held.sort_by_key(|(k, _)| *k);
        Ok(held.into_iter().map(|(_, found)| found).collect())
    }

    /// Attempt `k`'s output complete: every file under its directory synced,
    /// in the order below, so that a reader finding the header finds
    /// the bytes it names. The payload first, each file under `out` and
    /// then `out` itself, so that the bytes and their names are on disk
    /// before anything says they are complete; then the header, written
    /// whole to a part file beside it, synced, and renamed into its name,
    /// so that no reader sees a partial header; then the attempt's
    /// directory, which holds the header's name; then this host's
    /// directory, which holds the attempt's name, made by the job that
    /// wrote the output and not yet durable. What a file system that
    /// answers a sync before the bytes are on disk makes of this is that
    /// file system's; the marker's order, bytes then names, outward, is
    /// what the sequence establishes, and the test reads the sequence from
    /// a trace. The output directory must be there, empty or not: a header
    /// without one is a fault to every reader.
    ///
    /// # Errors
    ///
    /// There is no output directory, a file could not be synced, or the
    /// header could not be written.
    pub fn complete(&self, header: &Header) -> io::Result<()> {
        let directory = self.root.join(header.attempt.to_string());
        let out = directory.join(OUT);
        if !out.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("`{}` is not there to complete", out.display()),
            ));
        }
        sync_under(&out)?;
        let part = directory.join(HEADER_PART);
        let mut file = File::create(&part)?;
        writeln!(file, "{header}")?;
        file.sync_all()?;
        trace("synced", &part);
        std::fs::rename(&part, directory.join(HEADER))?;
        trace("renamed", &directory.join(HEADER));
        durable(&directory)?;
        durable(&self.root)
    }

    /// Attempt `k` and everything it holds removed; what it read belongs
    /// to the store.
    ///
    /// # Errors
    ///
    /// The directory could not be removed.
    pub fn drop(&self, k: Attempt) -> io::Result<()> {
        match std::fs::remove_dir_all(self.root.join(k.to_string())) {
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            other => other,
        }
    }
}

/// A writer for one output file that ends the attempt the moment the
/// bytes would pass the room it was assigned: `no-space`, the partial
/// removed by the caller. Bytes are counted as they are taken, whatever
/// the buffer holds, and reach the file by [`Counted::finish`].
pub struct Counted {
    file: BufWriter<File>,
    written: u64,
    allowance: u64,
}

impl Counted {
    /// A file at `path` under an allowance of `allowance` bytes.
    ///
    /// # Errors
    ///
    /// The file could not be made.
    pub fn create(path: &Path, allowance: u64) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        Ok(Self {
            file: BufWriter::new(File::create(path)?),
            written: 0,
            allowance,
        })
    }

    /// A line written, or `None` where it would pass the allowance.
    ///
    /// # Errors
    ///
    /// The write failed.
    pub fn line(&mut self, line: &str) -> io::Result<Option<()>> {
        let bytes = line.len() as u64 + 1;
        if self.written + bytes > self.allowance {
            return Ok(None);
        }
        self.file.write_all(line.as_bytes())?;
        self.file.write_all(b"\n")?;
        self.written += bytes;
        Ok(Some(()))
    }

    /// The writer closed with what its buffer holds thrown away: an output
    /// refused is not worth writing, and nothing may reach the file once
    /// the attempt is cleared.
    pub fn abandon(self) {
        drop(self.file.into_parts());
    }

    /// What the buffer holds written, and the file synced and closed.
    ///
    /// # Errors
    ///
    /// The write or the sync failed.
    pub fn finish(self) -> io::Result<u64> {
        let file = self
            .file
            .into_inner()
            .map_err(io::IntoInnerError::into_error)?;
        file.sync_all()?;
        Ok(self.written)
    }
}

/// Bytes under `path`, a file or a directory; 0 where it is not there, and
/// for a link, whose target is the store's.
pub(super) fn bytes_under(path: &Path) -> io::Result<u64> {
    let data = match std::fs::symlink_metadata(path) {
        Ok(data) => data,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    if data.is_symlink() {
        return Ok(0);
    }
    if !data.is_dir() {
        return Ok(data.len());
    }
    let mut total = 0;
    for entry in std::fs::read_dir(path)? {
        total += bytes_under(&entry?.path())?;
    }
    Ok(total)
}

/// Every file under `path` synced, then each directory, innermost first,
/// so that a directory's entries are durable before their names are; a
/// link is left: what it names is the store's.
fn sync_under(path: &Path) -> io::Result<()> {
    let data = match std::fs::symlink_metadata(path) {
        Ok(data) => data,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    if data.is_dir() {
        for entry in std::fs::read_dir(path)? {
            sync_under(&entry?.path())?;
        }
    } else if data.is_symlink() {
        return Ok(());
    }
    durable(path)
}

/// `path`, a file or a directory, synced, and the step traced for the
/// tests of the order.
fn durable(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()?;
    trace("synced", path);
    Ok(())
}

#[cfg(test)]
thread_local! {
    /// The steps of every completion on this thread, `synced` or `renamed`
    /// and the path, for the tests of the order.
    static STEPS: std::cell::RefCell<Vec<(&'static str, PathBuf)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// A step of the completion's sequence traced for the tests of its order;
/// nothing outside them.
#[cfg(test)]
fn trace(step: &'static str, path: &Path) {
    STEPS.with(|steps| steps.borrow_mut().push((step, path.to_path_buf())));
}

#[cfg(not(test))]
fn trace(_: &'static str, _: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::record::{Job, Kind, RunId};

    fn scratch(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("factoring-attempts-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        directory
    }

    fn header(k: Attempt) -> Header {
        Header {
            run: RunId(5),
            n: "91".to_owned(),
            attempt: k,
            job: Job {
                kind: Kind::Sieve { a: 100, b: 200 },
                over: 0,
            },
            host: "a".to_owned(),
            seconds: 1.0,
            lines: 2,
        }
    }

    #[test]
    fn only_complete_outputs_are_offered_and_a_drop_removes_everything() {
        let base = scratch("offers");
        let attempts = Attempts::open(&base, "a").expect("opened");
        let mut one = Counted::create(&attempts.out(1).join("out.rel"), 1000).expect("made");
        one.line("1,2:3").expect("written");
        assert_eq!(one.finish().expect("synced"), 6);
        attempts.complete(&header(1)).expect("complete");
        // Attempt 2 was in hand when the session died: no header.
        let mut two = Counted::create(&attempts.out(2).join("out.rel"), 1000).expect("made");
        two.line("partial").expect("written");
        let held = attempts.held().expect("read");
        assert_eq!(held, vec![(header(1), 6)]);
        assert_eq!(
            std::fs::read(output_of(&base, "a", 1).expect("a host").join("out.rel")).expect("read"),
            b"1,2:3\n"
        );
        attempts.drop(2).expect("cleared");
        attempts.drop(1).expect("dropped");
        attempts.drop(1).expect("dropping nothing is nothing");
        assert!(attempts.held().expect("read").is_empty());
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The completion's sequence, read from its trace: the payload's files,
    /// then `out`, then the header's part file, then the rename into its
    /// name, then the attempt's directory, then the host's.
    #[test]
    fn a_completion_syncs_bytes_then_names_outward() {
        let base = scratch("order");
        let attempts = Attempts::open(&base, "a").expect("opened");
        let out = attempts.out(1);
        let mut one = Counted::create(&out.join("out.rel"), 1000).expect("made");
        one.line("1,2:3").expect("written");
        one.finish().expect("synced");
        std::fs::write(out.join("note"), "x").expect("written");
        STEPS.with(|steps| steps.borrow_mut().clear());
        attempts.complete(&header(1)).expect("complete");
        let steps = STEPS.with(|steps| steps.borrow().clone());
        let at = |step: &str, path: PathBuf| {
            steps
                .iter()
                .position(|(s, p)| *s == step && *p == path)
                .unwrap_or_else(|| panic!("{step} {} not in {steps:?}", path.display()))
        };
        let directory = base.join("workers/a/1");
        let files = [
            at("synced", out.join("out.rel")),
            at("synced", out.join("note")),
        ];
        let out_dir = at("synced", out.clone());
        let part = at("synced", directory.join(HEADER_PART));
        let renamed = at("renamed", directory.join(HEADER));
        let attempt = at("synced", directory.clone());
        let host = at("synced", base.join("workers/a"));
        assert!(files.iter().all(|&file| file < out_dir), "{steps:?}");
        assert!(
            out_dir < part && part < renamed && renamed < attempt && attempt < host,
            "{steps:?}"
        );
        assert_eq!(steps.len(), 7, "nothing else: {steps:?}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_complete_output_is_read_from_outside_its_session() {
        let base = scratch("left");
        let attempts = Attempts::open(&base, "a").expect("opened");
        let left = |host: &str| complete_output(&base, host, 1);
        assert_eq!(left("a").expect("read"), None);
        let mut one = Counted::create(&attempts.out(1).join("out.rel"), 1000).expect("made");
        one.line("1,2:3").expect("written");
        one.finish().expect("synced");
        assert_eq!(left("a").expect("read"), None, "no header, not complete");
        attempts.complete(&header(1)).expect("complete");
        assert_eq!(left("a").expect("read"), Some((header(1), 6)));
        assert_eq!(left("b").expect("read"), None);
        // A fault is not an absence: either would open finished work.
        let path = base.join("workers/a/1/header");
        let kept = std::fs::read(&path).expect("read");
        std::fs::write(&path, "not a header\n").expect("written");
        assert!(left("a").is_err(), "not a header");
        assert!(attempts.held().is_err(), "the start sees the same fault");
        std::fs::remove_file(&path).expect("removed");
        std::fs::create_dir(&path).expect("made");
        assert!(left("a").is_err(), "a directory for the file");
        assert!(attempts.held().is_err());
        std::fs::remove_dir(&path).expect("removed");
        std::fs::write(&path, format!("{}\n", header(2))).expect("written");
        assert!(left("a").is_err(), "another attempt's header");
        assert!(attempts.held().is_err());
        std::fs::write(&path, kept).expect("restored");
        assert_eq!(left("a").expect("read"), Some((header(1), 6)));
        assert_eq!(attempts.held().expect("read"), vec![(header(1), 6)]);
        // Every artifact stands through the faults.
        assert_eq!(
            std::fs::read(attempts.out(1).join("out.rel")).expect("kept"),
            b"1,2:3\n"
        );
        discard(&base, "a", 1).expect("removed");
        assert_eq!(left("a").expect("read"), None);
        discard(&base, "a", 1).expect("removing nothing is nothing");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A header needs an output directory beside it, empty or not: the
    /// completion refuses to write one without, and a reader refuses one
    /// found so.
    #[test]
    fn a_header_without_an_output_directory_is_a_fault_not_an_empty_output() {
        let base = scratch("no-out");
        let attempts = Attempts::open(&base, "a").expect("opened");
        assert_eq!(
            attempts
                .complete(&header(1))
                .expect_err("nothing to complete")
                .kind(),
            io::ErrorKind::NotFound
        );
        assert!(!base.join("workers/a/1/header").exists());
        std::fs::create_dir_all(attempts.out(1)).expect("made");
        attempts
            .complete(&header(1))
            .expect("an empty output completes");
        assert_eq!(attempts.held().expect("read"), vec![(header(1), 0)]);
        assert_eq!(
            complete_output(&base, "a", 1).expect("read"),
            Some((header(1), 0))
        );
        std::fs::remove_dir(attempts.out(1)).expect("removed");
        assert!(attempts.held().is_err(), "a header and no output");
        assert!(complete_output(&base, "a", 1).is_err());
        // What is not an attempt's directory is passed over, and a header
        // left as a part is no header.
        std::fs::write(base.join("workers/a/notes"), "x").expect("written");
        std::fs::create_dir_all(attempts.out(1)).expect("made again");
        assert_eq!(attempts.held().expect("read").len(), 1);
        std::fs::create_dir_all(attempts.out(2)).expect("made");
        std::fs::write(
            base.join("workers/a/2").join(HEADER_PART),
            format!("{}\n", header(2)),
        )
        .expect("written");
        assert_eq!(
            attempts.held().expect("read").len(),
            1,
            "a part is not complete"
        );
        assert_eq!(complete_output(&base, "a", 2).expect("read"), None);
        assert!(
            !base.join("workers/a/1").join(HEADER_PART).exists(),
            "renamed away"
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A host is one directory name: anything that would name a directory
    /// elsewhere is refused before a directory is made or read.
    #[test]
    fn a_host_is_one_directory_name() {
        let base = scratch("host-name");
        for bad in ["", ".", "..", "../elsewhere", "a/b", "/abs"] {
            assert!(Attempts::open(&base, bad).is_err(), "`{bad}` opened");
            assert!(output_of(&base, bad, 1).is_err(), "`{bad}` named");
            assert!(complete_output(&base, bad, 1).is_err(), "`{bad}` read");
            assert!(discard(&base, bad, 1).is_err(), "`{bad}` discarded");
        }
        assert!(!base.exists(), "nothing was made");
        assert!(Attempts::open(&base, "build.east").is_ok());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn what_is_buffered_reaches_the_file_whole() {
        let base = scratch("buffered");
        let attempts = Attempts::open(&base, "a").expect("opened");
        let path = attempts.out(1).join("out.rel");
        // Past the buffer several times over, and a tail under it.
        let line = "x".repeat(99);
        let mut file = Counted::create(&path, u64::MAX).expect("made");
        let count = 5 * file.file.capacity() / 100 + 7;
        for _ in 0..count {
            file.line(&line).expect("written");
        }
        assert_eq!(file.finish().expect("synced"), count as u64 * 100);
        let text = std::fs::read_to_string(&path).expect("read");
        assert_eq!(text.len(), count * 100);
        assert!(text.lines().all(|read| read == line));
        assert_eq!(text.lines().count(), count);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn nothing_is_lost_to_the_buffer_at_the_room() {
        // The room is counted on bytes taken, not bytes yet on the disk.
        let base = scratch("buffer-room");
        let attempts = Attempts::open(&base, "a").expect("opened");
        let path = attempts.out(1).join("out.rel");
        let mut file = Counted::create(&path, 12).expect("made");
        assert_eq!(file.line("12345").expect("written"), Some(()));
        assert_eq!(file.line("12345").expect("written"), Some(()));
        assert_eq!(file.line("1").expect("refused"), None, "would pass 12");
        assert_eq!(file.finish().expect("synced"), 12);
        assert_eq!(std::fs::read(&path).expect("read"), b"12345\n12345\n");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn an_abandoned_writer_writes_nothing_more() {
        let base = scratch("abandoned");
        let attempts = Attempts::open(&base, "a").expect("opened");
        let path = attempts.out(1).join("out.rel");
        let mut file = Counted::create(&path, 100).expect("made");
        file.line("12345").expect("held in the buffer");
        file.abandon();
        assert_eq!(std::fs::read(&path).expect("read"), b"");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A disk that refuses the buffer's write: reported at the finish, so
    /// that no header goes on an output that did not reach it.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_write_refused_at_the_finish_is_reported() {
        let mut file = Counted {
            file: BufWriter::new(
                File::options()
                    .write(true)
                    .open("/dev/full")
                    .expect("opened"),
            ),
            written: 0,
            allowance: 100,
        };
        file.line("12345").expect("held in the buffer");
        assert!(file.finish().is_err());
    }
}
