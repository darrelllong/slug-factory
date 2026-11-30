//! The sessions (RUN-PROTOCOL.md, sections 1 and 4): one worker process a
//! host, started by the coordinator over `ssh` for a remote host and
//! directly for its own, talked to over the pipes of that process and
//! nothing else. Each session has two threads of its own: a reader turning
//! the worker's lines into what the coordinator hears, and a writer sending
//! what the coordinator says, so that the coordinator's poll never waits on
//! a pipe: a worker that does not read holds its writer, not the run, and
//! `close` ends the process and with it the wait. Data does not cross the
//! pipe: every worker reads and writes the run's directory.
//!
//! The pipes carry lines of the protocol and nothing else: a line that is
//! not one ends the session, with the line on standard error, since a
//! session that cannot be understood cannot be driven. The queues between
//! the threads hold what one poll says and hears: a session is said one
//! request at a time and answers each with one line, and offers at its
//! start one line an output held.

#[cfg(test)]
use crate::gnfs::config::CONFIG;
use std::collections::BTreeMap;
use std::io::{self, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread;

use super::protocol::{Said, Say, Sessions};
use super::record::RunId;
use super::store::HostLock;

/// How the worker is started on each host.
pub struct Launch {
    /// The hosts, the coordinator's own first.
    pub hosts: Vec<String>,
    /// The threads the coordinator's own worker, a thread of this process
    /// over pipes, runs on.
    pub parallelism: crate::Parallelism,
    /// The `factor` command as the remote shell runs it: a prefix of shell
    /// words as given, the generated arguments quoted after it
    /// ([`shell_word`]).
    pub factor: String,
    /// The `ssh` command and its options, the host appended.
    pub ssh: Vec<String>,
    /// The run's directory, at this path on every host.
    pub store: PathBuf,
    /// The slices of the solve in stages, or `None` where the gather
    /// solves.
    pub slices: Option<usize>,
    /// The number, for the worker's command line.
    pub n: String,
    /// An expert's memory allowance in bytes for every worker, or `None`
    /// for each worker's own system's figure.
    pub memory: Option<u64>,
}

/// One session: the process where the host is remote, what has been heard
/// from it, and the way to it.
struct Session {
    child: Option<Child>,
    /// The worker's thread where the host is the coordinator's own.
    thread: Option<thread::JoinHandle<()>>,
    heard: Receiver<Said>,
    outgoing: Sender<String>,
    /// Set by the writer when the pipe fails.
    broken: Arc<Mutex<bool>>,
}

/// The sessions: processes for remote hosts, a thread for the
/// coordinator's own. That thread holds a share of the host's lock, so a
/// coordinator that returns while the thread is in its job leaves the
/// host held until the job ends, and a new coordinator on the host is
/// refused meanwhile, as it is while a remote host's old worker lives.
pub struct Hosts {
    launch: Launch,
    host: Arc<HostLock>,
    sessions: BTreeMap<String, Session>,
    /// Set by any reader when a worker has spoken, so that the coordinator
    /// polls then and not at the poll's end.
    spoken: Arc<AtomicBool>,
    /// The local worker's thread after its session was closed, until it
    /// has ended: a job in flight finishes its computation, and no second
    /// worker runs beside it meanwhile.
    ending: Option<thread::JoinHandle<()>>,
}

impl Hosts {
    /// No session yet on any host.
    #[must_use]
    pub fn new(launch: Launch, host: Arc<HostLock>) -> Self {
        Self {
            launch,
            host,
            sessions: BTreeMap::new(),
            spoken: Arc::new(AtomicBool::new(false)),
            ending: None,
        }
    }

    /// Whether a worker has spoken since this was last asked.
    pub fn spoke(&self) -> bool {
        self.spoken.swap(false, Ordering::AcqRel)
    }

    fn is_local(&self, host: &str) -> bool {
        self.launch.hosts.first().is_some_and(|first| first == host)
    }

    /// Every session ended and every worker waited for, for a run whose
    /// bulk is to go, and the hosts whose worker's end is not established,
    /// ascending: the bulk stays for them.
    ///
    /// Each worker's pipe is closed from this end, and each is then waited
    /// for, the local worker's thread joined once its job in hand returns
    /// and a remote worker's transport waited for until its output pipe
    /// ends and it exits. The evidence that the remote worker is gone is
    /// the pipe's end with the transport's exit status zero: `ssh` holds
    /// the pipe open while the remote command, or anything it started,
    /// holds its standard output, a worker closes its own only by ending,
    /// and `ssh` relays the worker's status, its own failure being 255. A
    /// transport that ends otherwise, the pipe failed, a line that was no
    /// message, or the status not zero, says nothing of the worker behind
    /// it, and its host is returned. A worker that is not read does not
    /// hold this: its writer thread ends with the pipe. No transport is
    /// killed here, for the same reason; a session already found closed
    /// was waited for in `close`, and its attempts open are the
    /// coordinator's to count.
    ///
    /// A worker in a long job holds the call for the job; the operator is
    /// told which, on standard error, so a wait is not read as a hang.
    #[must_use]
    pub fn quiesce(&mut self) -> Vec<String> {
        let sessions = std::mem::take(&mut self.sessions);
        let mut remote = Vec::new();
        for (host, session) in sessions {
            // The queue closes with its sender; the worker reads the end
            // once its job in hand returns, and ends.
            drop(session.outgoing);
            if let Some(child) = session.child {
                remote.push((host, child, session.heard));
            }
            if let Some(thread) = session.thread {
                self.ending = Some(thread);
            }
        }
        let mut unknown = Vec::new();
        for (host, mut child, heard) in remote {
            if child.try_wait().ok().flatten().is_none() {
                eprintln!("factor: waiting for the worker on {host} to end its job");
            }
            // Until the reader sends `Closed`, the pipe's end, or is gone
            // without it, the pipe failed or a line that was no message.
            let clean = loop {
                match heard.recv() {
                    Ok(Said::Closed) => break true,
                    Ok(_) => {}
                    Err(_) => break false,
                }
            };
            let exited = child.wait().is_ok_and(|status| status.success());
            if !(clean && exited) {
                unknown.push(host);
            }
        }
        if let Some(thread) = self.ending.take() {
            let _ = thread.join();
        }
        unknown.sort();
        unknown
    }

    /// A remote host's worker command, over `ssh`, which hands its words
    /// joined by spaces to the remote shell: each generated argument is
    /// quoted for that shell, the `factor` prefix left as the operator
    /// wrote it.
    fn command(&self, host: &str, run: RunId) -> Command {
        let mut arguments = vec![
            "run".to_owned(),
            "work".to_owned(),
            "--run".to_owned(),
            run.to_string(),
            "--n".to_owned(),
            self.launch.n.clone(),
            "--host".to_owned(),
            host.to_owned(),
            "--store".to_owned(),
            self.launch.store.to_string_lossy().into_owned(),
        ];
        if let Some(slices) = self.launch.slices {
            arguments.extend(["--slices".to_owned(), slices.to_string()]);
        }
        if let Some(memory) = self.launch.memory {
            arguments.extend(["--memory".to_owned(), memory.to_string()]);
        }
        let mut words = self.launch.ssh.clone();
        if words.is_empty() {
            words.push("ssh".to_owned());
        }
        words.push(host.to_owned());
        words.push(self.launch.factor.clone());
        words.extend(arguments.iter().map(|word| shell_word(word)));
        let mut command = Command::new(&words[0]);
        command.args(&words[1..]);
        command
    }

    /// The coordinator's own worker: `serve` in a thread of this process,
    /// over a pipe each way.
    fn local_worker(
        &self,
        host: &str,
        run: RunId,
    ) -> io::Result<(
        std::io::PipeWriter,
        std::io::PipeReader,
        thread::JoinHandle<()>,
    )> {
        let (worker_in, to_worker) = std::io::pipe()?;
        let (from_worker, worker_out) = std::io::pipe()?;
        let settings = super::worker::Settings {
            run,
            n: self
                .launch
                .n
                .parse()
                .map_err(|_| io::Error::other("the run's number is not a number"))?,
            host: host.to_owned(),
            store: self.launch.store.clone(),
            slices: self.launch.slices,
            parallelism: self.launch.parallelism,
            memory: self.launch.memory,
        };
        let lock = Arc::clone(&self.host);
        let handle = thread::spawn(move || {
            let _held = lock;
            if let Err(error) =
                super::worker::serve(settings, BufReader::new(worker_in), worker_out)
            {
                eprintln!("factor: the worker here ended: {error}");
            }
        });
        Ok((to_worker, from_worker, handle))
    }
}

/// `word` as one word of a POSIX shell, whatever it holds: in single
/// quotes, each of its own single quotes closed, escaped and reopened.
#[must_use]
pub fn shell_word(word: &str) -> String {
    format!("'{}'", word.replace('\'', "'\\''"))
}

/// The writer: each line written as it comes; a pipe that fails ends the
/// thread and marks the session broken.
fn write_from(mut stdin: impl Write, outgoing: &Receiver<String>, broken: &Arc<Mutex<bool>>) {
    while let Ok(line) = outgoing.recv() {
        if writeln!(stdin, "{line}")
            .and_then(|()| stdin.flush())
            .is_err()
        {
            *broken.lock().expect("no thread panics holding this") = true;
            return;
        }
    }
}

/// The reader: the worker's lines read into what the coordinator hears,
/// until the pipe ends, which is `Closed`, or the pipe fails, a line is
/// past `CONFIG.run.line_bytes_most` or is not a message, which is
/// said on standard error and ends the session with the channel dropped
/// and no `Closed`: to the coordinator either is the session's end, to
/// `quiesce` only the first is the worker's.
fn read_into(host: &str, stdout: impl io::Read, heard: &Sender<Said>, spoken: &AtomicBool) {
    // Sent, and marked as spoken; `false` once the coordinator has gone.
    let send = |said| {
        let sent = heard.send(said).is_ok();
        spoken.store(true, Ordering::Release);
        sent
    };
    let mut input = BufReader::new(stdout);
    let mut line = String::new();
    loop {
        match super::wire::read_line(&mut input, &mut line) {
            Ok(Some(())) => {}
            Ok(None) => {
                send(Said::Closed);
                return;
            }
            Err(error) => {
                eprintln!("factor: {host}'s pipe failed: {error}; its session ends");
                return;
            }
        }
        let Some(said) = Said::parse(&line) else {
            eprintln!("factor: {host} said `{line}`, which is no message; its session ends");
            return;
        };
        if !send(said) {
            return;
        }
    }
}

/// A command's words, for a message.
fn words_of(command: &Command) -> String {
    std::iter::once(command.get_program())
        .chain(command.get_args())
        .map(|word| word.to_string_lossy())
        .collect::<Vec<_>>()
        .join(" ")
}

impl Sessions for Hosts {
    fn start(&mut self, host: &str, run: RunId) -> bool {
        if let Err(error) = super::attempts::host_name(host) {
            eprintln!("factor: {error}");
            return false;
        }
        if self.sessions.contains_key(host) {
            return true;
        }
        let (sender, heard) = channel();
        let (outgoing, queue) = channel();
        let broken = Arc::new(Mutex::new(false));
        let flag = Arc::clone(&broken);
        let mut thread = None;
        let child = if self.is_local(host) {
            // Not while the last worker here is still in its job.
            if self.ending.as_ref().is_some_and(|old| !old.is_finished()) {
                return false;
            }
            if let Some(old) = self.ending.take() {
                let _ = old.join();
            }
            let (to_worker, from_worker, handle) = match self.local_worker(host, run) {
                Ok(started) => started,
                Err(error) => {
                    eprintln!("factor: the worker here could not start: {error}");
                    return false;
                }
            };
            thread = Some(handle);
            let (spoken, name) = (Arc::clone(&self.spoken), host.to_owned());
            thread::spawn(move || read_into(&name, from_worker, &sender, &spoken));
            thread::spawn(move || write_from(to_worker, &queue, &flag));
            None
        } else {
            let mut command = self.command(host, run);
            command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit());
            let mut child = match command.spawn() {
                Ok(child) => child,
                Err(error) => {
                    eprintln!(
                        "factor: {host}: `{}` could not start: {error}",
                        words_of(&command)
                    );
                    return false;
                }
            };
            let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
                let _ = child.kill();
                return false;
            };
            let (spoken, name) = (Arc::clone(&self.spoken), host.to_owned());
            thread::spawn(move || read_into(&name, stdout, &sender, &spoken));
            thread::spawn(move || write_from(stdin, &queue, &flag));
            Some(child)
        };
        self.sessions.insert(
            host.to_owned(),
            Session {
                child,
                thread,
                heard,
                outgoing,
                broken,
            },
        );
        true
    }

    fn heard(&mut self, host: &str) -> Vec<Said> {
        let mut said = Vec::new();
        let mut closed = false;
        if let Some(session) = self.sessions.get_mut(host) {
            loop {
                match session.heard.try_recv() {
                    Ok(Said::Closed) | Err(TryRecvError::Disconnected) => {
                        said.push(Said::Closed);
                        closed = true;
                        break;
                    }
                    Ok(heard) => said.push(heard),
                    Err(TryRecvError::Empty) => break,
                }
            }
            if !closed
                && *session
                    .broken
                    .lock()
                    .expect("no thread panics holding this")
            {
                said.push(Said::Closed);
                closed = true;
            }
        }
        if closed {
            self.close(host);
        }
        said
    }

    fn say(&mut self, host: &str, what: &Say) -> bool {
        let Some(session) = self.sessions.get(host) else {
            return false;
        };
        if *session
            .broken
            .lock()
            .expect("no thread panics holding this")
        {
            return false;
        }
        session.outgoing.send(what.to_string()).is_ok()
    }

    fn close(&mut self, host: &str) {
        if let Some(session) = self.sessions.remove(host) {
            // The queue closes with its sender; the process's end fails any
            // write in progress, which ends the writer.
            drop(session.outgoing);
            if let Some(mut child) = session.child {
                let _ = child.kill();
                let _ = child.wait();
            }
            // The local worker's thread cannot be killed: it ends when its
            // job returns and it reads the pipe's end. Held until then, so
            // that no second worker starts beside it.
            if let Some(thread) = session.thread {
                if thread.is_finished() {
                    let _ = thread.join();
                } else {
                    self.ending = Some(thread);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::record::{Job, Kind, Line, Solver};
    use std::path::Path;
    use std::time::{Duration, Instant};

    /// A worker played by a shell script at the path returned.
    fn stub(name: &str, script: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("factoring-stub-{name}-{}.sh", std::process::id()));
        std::fs::write(&path, format!("#!/bin/sh\n{script}\n")).expect("written");
        let mut permissions = std::fs::metadata(&path).expect("there").permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut permissions, 0o755);
        std::fs::set_permissions(&path, permissions).expect("executable");
        path
    }

    /// A host lock of this test's own.
    fn lock(path: &Path) -> Arc<HostLock> {
        Arc::new(HostLock::take(path).expect("opened").expect("free"))
    }

    /// Sessions over `script` as the one host's worker.
    fn hosts(script: PathBuf, store: PathBuf) -> Hosts {
        // `here` a remote host, whose "ssh" drops the host's name and runs
        // the stub itself.
        let host = lock(&store.join("host.lock"));
        Hosts::new(
            Launch {
                hosts: vec!["self".to_owned(), "here".to_owned()],
                parallelism: crate::Parallelism::Available,
                factor: script.to_string_lossy().into_owned(),
                ssh: vec![
                    "sh".to_owned(),
                    "-c".to_owned(),
                    "shift; exec \"$@\"".to_owned(),
                    "sh".to_owned(),
                ],
                store,
                slices: None,
                n: "91".to_owned(),
                memory: None,
            },
            host,
        )
    }

    /// What `here` says within `at_most`, polled until a payload's fate or
    /// the session's end.
    fn hear(hosts: &mut Hosts, at_most: Duration) -> Vec<Said> {
        let began = Instant::now();
        let mut all = Vec::new();
        while began.elapsed() < at_most {
            let said = hosts.heard("here");
            let closed = said.contains(&Said::Closed);
            all.extend(said);
            if closed {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        all
    }

    /// A session started within a short while: a neighbour's fork may hold
    /// a stub just written open for the instant Linux refuses to exec it.
    fn start_awhile(hosts: &mut Hosts, run: RunId) -> bool {
        let began = Instant::now();
        loop {
            if hosts.start("here", run) {
                return true;
            }
            if began.elapsed() > Duration::from_secs(2) {
                return false;
            }
            thread::sleep(Duration::from_millis(20));
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("factoring-session-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("made");
        directory
    }

    /// The local worker's thread holds the host's lock while its job in
    /// hand runs: a second start on the host is refused meanwhile, and the
    /// host is free once the job ends. Closing the session ends the pipe,
    /// which calls the sieve off at its next round, so the job in hand
    /// ends soon and not at its range's end.
    #[test]
    fn the_local_worker_is_not_started_again_while_its_last_job_runs() {
        // The coordinator's own worker, in a thread, given a plan and a
        // wide range; its session closed while the range is sieved.
        let store = scratch("local-lifetime");
        let race = store.join("outputs/0");
        std::fs::create_dir_all(&race).expect("made");
        let n: rump::BigUint = "2653376516633118474876000170573281"
            .parse()
            .expect("a number");
        let two = crate::Parallelism::Fixed(std::num::NonZeroUsize::new(2).expect("two"));
        let plan = crate::number_field_sieve_plan(
            &n,
            &crate::algorithms::number_field_sieve::NumberFieldSieveOptions {
                parallelism: two,
                ..Default::default()
            },
            &crate::progress::Silent,
        )
        .expect("a plan");
        std::fs::write(race.join(crate::run::plan::PAIR), plan.pair.to_cado(&n)).expect("written");
        std::fs::write(
            race.join(crate::run::plan::PARAMETERS),
            format!("{}\n", crate::run::plan::plan_settings(&plan).join("\n")),
        )
        .expect("written");
        let line = Line::Run {
            id: RunId(7),
            n: n.to_string(),
            solver: Solver::Lanczos,
        };
        std::fs::write(store.join(crate::run::store::JOURNAL), format!("{line}\n"))
            .expect("written");
        let lock_path = store.join("host.lock");
        let host = lock(&lock_path);
        let mut hosts = Hosts::new(
            Launch {
                hosts: vec!["here".to_owned()],
                parallelism: two,
                factor: String::new(),
                ssh: Vec::new(),
                store: store.clone(),
                slices: None,
                n: n.to_string(),
                memory: None,
            },
            Arc::clone(&host),
        );
        assert!(hosts.start("here", RunId(7)));
        let said = hear(&mut hosts, Duration::from_secs(30));
        assert!(
            said.iter().any(|said| matches!(said, Said::Ready)),
            "{said:?}"
        );
        // The worker spoke, once.
        assert!(hosts.spoke());
        assert!(!hosts.spoke());
        let plan_files = vec![
            format!("outputs/0/{}", crate::run::plan::PAIR),
            format!("outputs/0/{}", crate::run::plan::PARAMETERS),
        ];
        assert!(hosts.say("here", &Say::Plan(plan_files)));
        assert!(hosts.say(
            "here",
            &Say::Job {
                k: 1,
                job: Job {
                    kind: Kind::Sieve {
                        a: 8_000,
                        b: 12_000,
                    },
                    over: 0,
                },
                room: u64::MAX,
                inputs: Vec::new(),
            }
        ));
        // The worker in its job, a round under way.
        thread::sleep(Duration::from_millis(500));
        let began = Instant::now();
        hosts.close("here");
        assert!(
            began.elapsed() < Duration::from_secs(1),
            "close waited {:?}",
            began.elapsed()
        );
        // Refused while the job in hand runs, one worker at a time: the
        // pipe's end reaches it at the round's end, not within the
        // instant of the close.
        assert!(
            !hosts.start("here", RunId(7)),
            "a second worker beside the first"
        );
        // The thread ends with the job, and the next start on the host is
        // accepted once it has.
        let began = Instant::now();
        while !hosts.start("here", RunId(7)) {
            assert!(
                began.elapsed() < Duration::from_secs(600),
                "the worker in its job did not end with its pipe"
            );
            thread::sleep(Duration::from_millis(100));
        }
        hosts.close("here");
        // The coordinator gone, its lock released: the host is held by
        // the worker's thread until that ends, then free.
        drop(hosts);
        drop(host);
        let began = Instant::now();
        loop {
            if HostLock::take(&lock_path).expect("opened").is_some() {
                break;
            }
            assert!(
                began.elapsed() < Duration::from_secs(600),
                "the worker never ended"
            );
            thread::sleep(Duration::from_millis(200));
        }
        let _ = std::fs::remove_dir_all(&store);
    }

    /// The remote shell gets its words joined by spaces, as `ssh` hands
    /// them: a store path with a space and an apostrophe reaches the
    /// worker whole.
    #[test]
    fn generated_arguments_reach_the_remote_worker_whole() {
        assert_eq!(shell_word("plain"), "'plain'");
        assert_eq!(shell_word("it's a 'path'"), r"'it'\''s a '\''path'\'''");
        let store = scratch("quoting").join("with space and it's");
        std::fs::create_dir_all(&store).expect("made");
        let record = store.join("argv");
        let script = stub(
            "record",
            &format!(
                "printf '%s\\n' \"$@\" > {}; echo ready",
                shell_word(&record.to_string_lossy())
            ),
        );
        let host = lock(&store.join("host.lock"));
        let mut hosts = Hosts::new(
            Launch {
                hosts: vec!["self".to_owned(), "here".to_owned()],
                parallelism: crate::Parallelism::Available,
                factor: script.to_string_lossy().into_owned(),
                // A shell that joins its words and evaluates them, as the
                // remote shell does what ssh sends.
                ssh: vec![
                    "sh".to_owned(),
                    "-c".to_owned(),
                    "shift; eval \"$*\"".to_owned(),
                    "sh".to_owned(),
                ],
                store: store.clone(),
                slices: Some(3),
                n: "91".to_owned(),
                memory: None,
            },
            host,
        );
        assert!(start_awhile(&mut hosts, RunId(0x1a)));
        let said = hear(&mut hosts, Duration::from_secs(5));
        assert!(
            said.iter().any(|said| matches!(said, Said::Ready)),
            "{said:?}"
        );
        let argv = std::fs::read_to_string(&record).expect("recorded");
        let words: Vec<&str> = argv.lines().collect();
        assert_eq!(
            words,
            vec![
                "run",
                "work",
                "--run",
                "0000000000000000000000000000001a",
                "--n",
                "91",
                "--host",
                "here",
                "--store",
                store.to_str().expect("text"),
                "--slices",
                "3",
            ]
        );
        hosts.close("here");
        let _ = std::fs::remove_dir_all(store.parent().expect("the scratch"));
        let _ = std::fs::remove_file(&script);
    }

    /// A worker that says what is no message loses its session, and the
    /// coordinator hears it closed; so does one whose line passes the
    /// bound. Quiesced, such a host is unknown though its transport exits
    /// clean: nothing read says the worker ended.
    #[test]
    fn a_line_that_is_no_message_ends_the_session() {
        let store = scratch("babble");
        let script = stub("babble", "echo ready; echo 'what is this'; sleep 30");
        let mut hosts = hosts(script.clone(), store.clone());
        assert!(start_awhile(&mut hosts, RunId(1)));
        let said = hear(&mut hosts, Duration::from_secs(5));
        assert_eq!(said, vec![Said::Ready, Said::Closed]);
        let _ = std::fs::remove_file(&script);
        // The host's lock is this test's own, free once the sessions are.
        drop(hosts);

        let script = stub(
            "endless",
            &format!(
                "echo ready; head -c {} /dev/zero | tr '\\0' x; echo; sleep 30",
                CONFIG.run.line_bytes_most + 1
            ),
        );
        let mut endless = super::tests::hosts(script.clone(), store.clone());
        assert!(start_awhile(&mut endless, RunId(2)));
        let said = hear(&mut endless, Duration::from_secs(60));
        assert_eq!(
            said,
            vec![Said::Ready, Said::Closed],
            "a line past the bound"
        );
        let _ = std::fs::remove_file(&script);
        drop(endless);

        let script = stub(
            "babble-exit",
            "echo ready; echo 'what is this'; cat >/dev/null; exit 0",
        );
        let mut exits = super::tests::hosts(script.clone(), store.clone());
        assert!(start_awhile(&mut exits, RunId(3)));
        assert_eq!(
            exits.quiesce(),
            vec!["here".to_owned()],
            "a clean exit after a line that was no message proves nothing"
        );
        let _ = std::fs::remove_dir_all(&store);
        let _ = std::fs::remove_file(&script);
    }

    /// Quiescing waits for the workers: a remote stub whose job, in a
    /// process of its own holding the pipe, writes into the store after
    /// the pipe is closed from this end, has written and ended before the
    /// call returns, so nothing of the run writes after it. Its own shell
    /// exits at once, which is what a transport's exit alone would see.
    /// The job's process reads the pipe through a copy of the descriptor,
    /// a background command's own standard input being the null device.
    #[test]
    fn quiescing_waits_for_every_writer_the_pipe_holds() {
        let store = scratch("quiesce");
        let late = store.join("late");
        let script = stub(
            "late",
            &format!(
                "echo ready; exec 3<&0; (cat <&3 >/dev/null; sleep 1; echo x > '{}') & exit 0",
                late.display()
            ),
        );
        let mut hosts = hosts(script.clone(), store.clone());
        assert!(start_awhile(&mut hosts, RunId(1)));
        let said = hear(&mut hosts, Duration::from_secs(5));
        assert!(
            said.iter().any(|said| matches!(said, Said::Ready)),
            "{said:?}"
        );
        assert!(!late.exists(), "the job writes only after the pipe closes");
        assert!(
            hosts.quiesce().is_empty(),
            "the worker's end is established"
        );
        assert!(
            late.exists(),
            "quiesce returned with the job's writer alive"
        );
        assert!(hosts.sessions.is_empty());
        assert!(hosts.ending.is_none());
        assert!(!hosts.say("here", &Say::Stop), "no session to say it to");
        let _ = std::fs::remove_dir_all(&store);
        let _ = std::fs::remove_file(&script);
    }

    /// A transport that ends with a status other than zero, as `ssh` does
    /// when it loses the host, establishes nothing of the worker behind it:
    /// its host is returned from quiesce, for the bulk to stay.
    #[test]
    fn a_transport_lost_in_quiescence_leaves_its_worker_unknown() {
        let store = scratch("lost");
        let script = stub("lost", "echo ready; cat >/dev/null; exit 255");
        let mut hosts = hosts(script.clone(), store.clone());
        assert!(start_awhile(&mut hosts, RunId(1)));
        let said = hear(&mut hosts, Duration::from_secs(5));
        assert!(
            said.iter().any(|said| matches!(said, Said::Ready)),
            "{said:?}"
        );
        assert_eq!(hosts.quiesce(), vec!["here".to_owned()]);
        assert!(hosts.sessions.is_empty());
        let _ = std::fs::remove_dir_all(&store);
        let _ = std::fs::remove_file(&script);
    }

    #[test]
    fn a_worker_that_does_not_read_does_not_hold_the_coordinator() {
        let store = scratch("deaf");
        let script = stub("deaf", "echo ready; sleep 30");
        let mut hosts = hosts(script.clone(), store.clone());
        assert!(start_awhile(&mut hosts, RunId(1)));
        let said = hear(&mut hosts, Duration::from_secs(5));
        assert!(
            said.iter().any(|said| matches!(said, Said::Ready)),
            "the stub itself answered: {said:?}"
        );
        // A line of many times a pipe's buffer, which a synchronous write
        // to a worker not reading would wait on.
        let began = Instant::now();
        assert!(hosts.say(
            "here",
            &Say::Job {
                k: 1,
                job: Job {
                    kind: Kind::Gather,
                    over: 0,
                },
                room: u64::MAX,
                inputs: vec!["x".repeat(4 << 20)],
            },
        ));
        assert!(
            began.elapsed() < Duration::from_millis(500),
            "{:?}",
            began.elapsed()
        );
        let began = Instant::now();
        hosts.close("here");
        assert!(
            began.elapsed() < Duration::from_secs(2),
            "close waited {:?}",
            began.elapsed()
        );
        let _ = std::fs::remove_dir_all(&store);
        let _ = std::fs::remove_file(&script);
    }
}
