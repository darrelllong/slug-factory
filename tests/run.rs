//! `factor N` keeps its number field sieve run in its directory and
//! takes it up again (RUN-PROTOCOL.md, section 1): a fresh run answers, a
//! second invocation answers from the run directory without new jobs, and
//! a run killed outright is resumed to the answer.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// 43120266817983937 · 61534325096673313.
const N: &str = "2653376516633118474876000170573281";
/// A product of two primes, not `N`.
const OTHER: &str = "1000000000000000012000000000000000027";
const LINE: &str = "2653376516633118474876000170573281: 43120266817983937 61534325096673313";

/// One run on this host at a time: the tests that run the protocol take
/// this in turn, as two runs on one host would refuse each other.
static HOST: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A directory of this test's own, empty.
fn home(name: &str) -> PathBuf {
    let directory =
        std::env::temp_dir().join(format!("factoring-run-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).expect("made");
    directory
}

/// `factor -m nfs N` in `home`: whether it succeeded, and what it
/// printed.
fn factor(home: &Path) -> (bool, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["-m", "nfs", "-j", "4", N])
        .current_dir(home)
        .env("HOSTNAME", "test")
        .output()
        .expect("the factor binary runs");
    (
        output.status.success(),
        String::from_utf8(output.stdout)
            .expect("factor prints text")
            .trim()
            .to_owned(),
    )
}

fn journal_lines(home: &Path) -> usize {
    std::fs::read_to_string(home.join("journal"))
        .map(|text| text.lines().count())
        .unwrap_or(0)
}

#[test]
fn a_run_answers_and_answers_again_from_its_directory() {
    let _host = HOST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let home = home("again");
    let output = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["-m", "nfs", "-j", "4", N])
        .current_dir(&home)
        .output()
        .expect("the factor binary runs");
    assert!(output.status.success());
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), LINE);
    assert!(output.stderr.is_empty(), "progress needs -p");
    for kept in ["lock", "journal", "outputs", "workers"] {
        assert!(home.join(kept).exists(), "the run kept no {kept}");
    }
    let lines = journal_lines(&home);
    assert!(lines >= 4, "{lines} journal lines");
    // The answer again, from the directory: no new job.
    assert_eq!(factor(&home), (true, LINE.to_owned()));
    assert_eq!(
        journal_lines(&home),
        lines,
        "a job was run over a kept answer"
    );
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn progress_reports_the_live_run_and_its_kept_answer() {
    let _host = HOST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let home = home("progress");
    let transcript = home.join("transcript.txt");
    let output = std::fs::File::create(&transcript).expect("created");
    let mut child = Running::spawn(
        Command::new(env!("CARGO_BIN_EXE_factor"))
            .args(["-p", "--gnfs", "-j", "4", "--work"])
            .arg(home.join("run"))
            .arg(N)
            .current_dir(&home)
            .stderr(output.try_clone().expect("cloned"))
            .stdout(output),
    );
    assert!(
        child.exited(Duration::from_secs(600)),
        "the run did not finish"
    );
    assert!(child.0.wait().expect("waited").success());
    let said = std::fs::read_to_string(&transcript).expect("text");
    let first = said.find("nfs planning").expect("planning reported");
    let answer = said.find(LINE).expect("answer printed");
    assert!(first < answer, "progress must precede the answer: {said}");
    assert!(said.contains("nfs sieving"), "{said}");
    assert!(said.contains("nfs answer kept"), "{said}");

    let directory = home.join("run");
    let before = journal_text(&directory);
    let reused = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["-p", "--work"])
        .arg(&directory)
        .arg(N)
        .current_dir(&home)
        .output()
        .expect("the factor binary runs");
    assert!(reused.status.success());
    assert_eq!(String::from_utf8_lossy(&reused.stdout).trim(), LINE);
    let said = String::from_utf8_lossy(&reused.stderr);
    assert!(said.contains("nfs answer kept"), "{said}");
    assert!(!said.contains("nfs planning"), "{said}");
    assert!(!said.contains("bytes of relations kept"), "{said}");
    assert_eq!(
        journal_text(&directory),
        before,
        "a saved answer ran new jobs"
    );
    let _ = std::fs::remove_dir_all(&home);
}

/// Whether a journal's text shows a phase reached.
type Landed = fn(&str) -> bool;

/// The attempts a journal says were lost at a resume, by the kind of job
/// each was assigned: what a kill left in flight.
fn lost_kinds(journal: &str) -> Vec<String> {
    let mut kinds = std::collections::HashMap::new();
    let mut lost = Vec::new();
    for line in journal.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["assigned", attempt, kind, ..] => {
                kinds.insert((*attempt).to_owned(), (*kind).to_owned());
            }
            ["lost", attempt] => {
                lost.push(kinds.get(*attempt).cloned().unwrap_or_default());
            }
            _ => {}
        }
    }
    lost
}

/// A run killed at its phases and resumed each time reaches its answer:
/// killed once the first sieve range is in the directory, once its gather
/// is assigned and, where the kill comes before the answer, once a lane
/// is; each kill is seen in the resumed journal as the job it left in
/// flight, lost and done again. Killed, the run is not taken up unasked.
/// The lane's kill is not certain, since a lane can answer within the
/// poll; the sieve's and the gather's are required. A phase held open
/// and killed at a chosen point is the worker tests' business.
#[test]
fn a_run_killed_at_each_phase_is_resumed_to_the_answer() {
    let _host = HOST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let home = home("killed");
    let spawn = |resume: bool| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_factor"));
        command.args(["-m", "nfs", "-j", "4"]);
        if resume {
            command.arg("--resume");
        }
        command
            .arg(N)
            .current_dir(&home)
            .env("HOSTNAME", "test")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        Running::spawn(&mut command)
    };
    let journal = || std::fs::read_to_string(home.join("journal")).unwrap_or_default();
    let phases: [(&str, Landed); 3] = [
        ("the first sieve range", |text| {
            text.contains(" sieve ") && text.contains("\ntaken ")
        }),
        ("the gather", |text| text.contains(" gather ")),
        ("a lane", |text| text.contains(" lane ")),
    ];
    let mut child = spawn(false);
    let mut killed = Vec::new();
    for (phase, landed) in phases {
        let began = Instant::now();
        let reached = loop {
            if landed(&journal()) {
                break true;
            }
            if child.exited(Duration::ZERO) {
                break false;
            }
            assert!(
                began.elapsed() < Duration::from_secs(600),
                "{phase} was not reached in ten minutes"
            );
            std::thread::sleep(Duration::from_millis(100));
        };
        if !reached {
            assert!(
                journal().contains("\nanswer "),
                "the run ended before {phase} and without its answer"
            );
            break;
        }
        child.end();
        killed.push(phase);
        let before = journal_lines(&home);
        if killed.len() == 1 {
            // Not taken up unasked.
            let (answered, line) = factor(&home);
            assert!(!answered, "{line}");
            assert_eq!(
                journal_lines(&home),
                before,
                "a crashed run went on unasked"
            );
        }
        child = spawn(true);
    }
    assert!(
        child.exited(Duration::from_secs(600)),
        "the resumed run did not end in ten minutes"
    );
    drop(child);
    assert!(
        killed.len() >= 2,
        "the run was not killed in the sieve and the gather: {killed:?}"
    );
    let text = journal();
    for kind in [" sieve ", " gather ", " lane "] {
        assert!(text.contains(kind), "the run had no {kind} phase");
    }
    let lost = lost_kinds(&text);
    assert!(
        lost.iter().any(|kind| kind == "gather"),
        "the gather's kill left no gather to do again: {lost:?}"
    );
    if killed.len() == 3 {
        assert!(
            lost.iter().any(|kind| kind == "lane"),
            "the lane's kill left no lane to do again: {lost:?}"
        );
    }
    let (answered, line) = factor(&home);
    assert!(answered, "{line}");
    assert_eq!(line, LINE);
    let _ = std::fs::remove_dir_all(&home);
}

/// A spawned `factor`, killed and waited for when it goes out of scope, so
/// that a test's panic leaves no run behind holding the host's lock.
struct Running(std::process::Child);

impl Running {
    fn spawn(command: &mut Command) -> Self {
        Self(command.spawn().expect("the factor binary runs"))
    }

    /// Ended now: killed where it still runs, and waited for.
    fn end(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }

    /// Whether the process ended of itself within `at_most`, waited for
    /// then; one still running is left to `end`.
    fn exited(&mut self, at_most: Duration) -> bool {
        let began = Instant::now();
        loop {
            if self.0.try_wait().expect("the child is ours").is_some() {
                return true;
            }
            if began.elapsed() > at_most {
                return false;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.end();
    }
}

/// A run at `directory` on `n`, answered `parts`, as a journal holds it:
/// the lines a run writes from its plan to its answer, which the fold
/// admits, an interval kept, the forecast that said enough, the gather and
/// the lane that answered.
fn answered(directory: &Path, n: &str, parts: &str) {
    std::fs::create_dir_all(directory).expect("made");
    let lines = [
        format!("run 00000000000000000000000000000007 {n} lanczos"),
        "given 0.00 here 10".to_owned(),
        "planned 0 100".to_owned(),
        "assigned 1 sieve 100 200 0 here 1000".to_owned(),
        "taking 1 500 1.00 40".to_owned(),
        "taken 1".to_owned(),
        "assigned 2 forecast 40 0 0 here 1000".to_owned(),
        "ended 2 1.00 forecast 40 40 30".to_owned(),
        "assigned 3 gather 0 0 2 here 1000".to_owned(),
        "taking 3 300 1.00 0".to_owned(),
        "taken 3".to_owned(),
        "assigned 4 lane 1 1 3 here 1000".to_owned(),
        format!("answer 4 2.00 {n}: {parts}"),
    ];
    let journal = lines
        .iter()
        .map(|line| format!("{line}\n"))
        .collect::<String>();
    std::fs::write(directory.join("journal"), journal).expect("written");
}

#[test]
fn overlapping_parts_of_an_answer_are_answered_from_their_own_runs() {
    let home = home("overlap");
    let (a, b) = ("4295229443", "281522223382549");
    let n = "1209202542731547517190207";
    answered(&home, n, &format!("{b} {a}"));
    answered(&home.join("cofactors").join(a), a, "65537 65539");
    answered(&home.join("cofactors").join(b), b, &format!("{a} 65543"));
    let output = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["--gnfs", "--work"])
        .arg(&home)
        .arg(n)
        .output()
        .expect("the factor binary runs");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        String::from_utf8(output.stdout).expect("text").trim(),
        format!("{n}: 65537 65537 65539 65539 65543")
    );
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn a_stop_ends_the_journal_and_the_run() {
    let _host = HOST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let home = home("stop");
    let mut child = Running::spawn(
        Command::new(env!("CARGO_BIN_EXE_factor"))
            .args(["-m", "nfs", "-j", "4", N])
            .current_dir(&home)
            .env("HOSTNAME", "test")
            .stdout(Stdio::null())
            .stderr(Stdio::null()),
    );
    let began = Instant::now();
    // The coordinator listens once its first job is out.
    while !std::fs::read_to_string(home.join("journal"))
        .unwrap_or_default()
        .contains("assigned")
    {
        assert!(began.elapsed() < Duration::from_secs(600), "no job");
        std::thread::sleep(Duration::from_millis(100));
    }
    while !Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["run", "stop"])
        .arg(&home)
        .output()
        .expect("the factor binary runs")
        .status
        .success()
    {
        assert!(began.elapsed() < Duration::from_secs(600), "no control");
        std::thread::sleep(Duration::from_millis(100));
    }
    // The control socket answers before the coordinator has journalled
    // the abort: the run's end is the process's own exit, waited for;
    // killing is cleanup for one that does not end.
    assert!(
        child.exited(Duration::from_secs(600)),
        "the run did not end"
    );
    let journal = journal_text(&home);
    assert_eq!(journal.lines().last(), Some("aborted"));
    let (answered, line) = factor(&home);
    assert!(!answered, "{line}");
    assert_eq!(journal_text(&home), journal);
    let _ = std::fs::remove_dir_all(&home);
}

/// The factor binary on 91 in `home`, `arguments` before the number:
/// whether it succeeded, its standard output trimmed, its standard error.
fn factor_91(home: &Path, arguments: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(arguments)
        .arg("91")
        .current_dir(home)
        .env("HOSTNAME", "test")
        .output()
        .expect("the factor binary runs");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).trim().to_owned(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

/// A worker's file in a fixture's bulk: a refusal leaves it, a retirement
/// removes it.
fn marker(home: &Path) -> PathBuf {
    home.join("workers").join("here").join("marker")
}

/// A run directory named `name` holding `lines` as its journal, a lock,
/// an outputs directory and a worker's marker; with the journal's text.
fn fixture(name: &str, lines: &[String]) -> (PathBuf, String) {
    let home = home(name);
    let journal = lines
        .iter()
        .map(|line| format!("{line}\n"))
        .collect::<String>();
    std::fs::write(home.join("journal"), &journal).expect("written");
    std::fs::write(home.join("lock"), "").expect("written");
    std::fs::create_dir_all(home.join("outputs")).expect("made");
    std::fs::create_dir_all(marker(&home).parent().expect("a directory")).expect("made");
    std::fs::write(marker(&home), "").expect("written");
    (home, journal)
}

/// A run of 91 that crashed with its sieve assigned on `host`.
fn unfinished(host: &str) -> Vec<String> {
    vec![
        "run 00000000000000000000000000000007 91 lanczos".to_owned(),
        format!("given 0.00 {host} 10"),
        "planned 0 100".to_owned(),
        format!("assigned 1 sieve 100 200 0 {host} 1000"),
    ]
}

fn journal_text(home: &Path) -> String {
    std::fs::read_to_string(home.join("journal")).expect("kept")
}

/// What the directory holds is admitted before any arithmetic, as section
/// 7 has it, on a number trial division answers at once: a crashed run
/// refuses without `--resume`, an aborted run refuses, each leaving its
/// journal and its bulk as they were; another number's run does not block
/// arithmetic and stays untouched; the
/// answer kept is answered, and its bulk retired as an answering run
/// retires it unless `--keep`; an empty directory answers and makes no
/// run.
#[test]
fn the_work_directory_is_admitted_before_any_arithmetic() {
    let mut aborted = unfinished("here");
    aborted.push("aborted".to_owned());
    let (crashed, crashed_journal) = fixture("admit-crashed", &unfinished("here"));
    let (stopped, stopped_journal) = fixture("admit-aborted", &aborted);
    for (home, journal, said) in [
        (&crashed, &crashed_journal, "--resume"),
        (&stopped, &stopped_journal, "holds an aborted run"),
    ] {
        let (ok, out, err) = factor_91(home, &[]);
        assert!(!ok && out == "91: <composite 91>", "{out} {err}");
        assert!(err.contains(said), "{err}");
        assert_eq!(&journal_text(home), journal);
        assert!(marker(home).exists(), "the bulk was touched");
    }
    let other = home("admit-other");
    answered(&other, "77", "7 11");
    std::fs::write(other.join("lock"), "").expect("written");
    let journal = journal_text(&other);
    let (ok, out, err) = factor_91(&other, &[]);
    assert!(ok && out == "91: 7 13", "{out} {err}");
    assert!(err.is_empty(), "{err}");
    assert_eq!(journal_text(&other), journal);

    let kept = home("admit-answered");
    answered(&kept, "91", "7 13");
    std::fs::write(kept.join("lock"), "").expect("written");
    std::fs::create_dir_all(kept.join("outputs")).expect("made");
    std::fs::create_dir_all(marker(&kept).parent().expect("a directory")).expect("made");
    std::fs::write(marker(&kept), "").expect("written");
    let journal = journal_text(&kept);
    let (ok, out, _) = factor_91(&kept, &["--keep"]);
    assert!(ok && out == "91: 7 13", "{out}");
    assert!(marker(&kept).exists(), "--keep keeps the bulk");
    let (ok, out, _) = factor_91(&kept, &[]);
    assert!(ok && out == "91: 7 13", "{out}");
    assert!(
        !marker(&kept).exists(),
        "the answered run's bulk is retired"
    );
    assert_eq!(journal_text(&kept), journal);

    let empty = home("admit-empty");
    let (ok, out, _) = factor_91(&empty, &[]);
    assert!(ok && out == "91: 7 13", "{out}");
    assert!(
        !empty.join("journal").exists(),
        "a quick answer makes no run"
    );
    for home in [crashed, stopped, other, kept, empty] {
        let _ = std::fs::remove_dir_all(home);
    }
}

/// A prior GNFS run must not prevent an unrelated input from being
/// factored by arithmetic that needs no run directory.
#[test]
fn another_numbers_run_does_not_block_ordinary_factoring() {
    let old = "742449759356039469063615557940233090074052218362658586043242463005655442757519";
    let (home, _) = fixture("foreign-arithmetic", &[]);
    answered(
        &home,
        old,
        "160368247382760180341491375000215587821 4629655629920252512558417214281607682539",
    );
    let journal = journal_text(&home);
    for arguments in [&[][..], &["--work", "."], &["--qs", "-j", "4"]] {
        let output = Command::new(env!("CARGO_BIN_EXE_factor"))
            .args(arguments)
            .args(["18446744073709551617", "91"])
            .current_dir(&home)
            .output()
            .expect("the factor binary runs");
        assert!(output.status.success(), "{arguments:?}: {output:?}");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "18446744073709551617: 274177 67280421310721\n91: 7 13"
        );
        assert!(output.stderr.is_empty(), "{output:?}");
        assert_eq!(journal_text(&home), journal);
        assert!(marker(&home).exists(), "the old run's bulk was touched");
    }
    let _ = std::fs::remove_dir_all(home);
}

/// A record the protocol cannot read refuses as a run it does not take up
/// does, and is never nothing: a complete line that is not a record, a
/// journal with no complete line, a directory where the journal should
/// be; each leaves its bytes and the bulk as they were, and trial
/// division answers none of them. A torn last line is dropped unread,
/// and the lines before it decide.
#[test]
fn saved_state_that_cannot_be_read_refuses() {
    let mut malformed = unfinished("here");
    malformed.push("invalid-complete-record".to_owned());
    let (bad, bad_journal) = fixture("admit-malformed", &malformed);
    let (ok, out, err) = factor_91(&bad, &[]);
    assert!(!ok && out == "91: <composite 91>", "{out} {err}");
    assert!(err.contains("not a record"), "{err}");
    assert_eq!(journal_text(&bad), bad_journal);
    assert!(marker(&bad).exists(), "the bulk was touched");

    let (none, _) = fixture("admit-no-line", &[]);
    let torn_only = "run 00000000000000000000000000000007 91 lanczos";
    std::fs::write(none.join("journal"), torn_only).expect("written");
    let (ok, out, err) = factor_91(&none, &[]);
    assert!(!ok && out == "91: <composite 91>", "{out} {err}");
    assert!(err.contains("no complete record"), "{err}");
    assert_eq!(journal_text(&none), torn_only, "the torn line was cut");

    let (torn, torn_journal) = fixture("admit-torn", &unfinished("here"));
    let with_tail = format!("{torn_journal}assigned 2 forec");
    std::fs::write(torn.join("journal"), &with_tail).expect("written");
    let (ok, out, err) = factor_91(&torn, &[]);
    assert!(!ok && out == "91: <composite 91>", "{out} {err}");
    assert!(err.contains("--resume"), "{err}");
    assert_eq!(journal_text(&torn), with_tail, "the torn line was cut");

    let (dir, _) = fixture("admit-dir", &[]);
    std::fs::remove_file(dir.join("journal")).expect("removed");
    std::fs::create_dir(dir.join("journal")).expect("made");
    let (ok, out, err) = factor_91(&dir, &[]);
    assert!(!ok && out == "91: <composite 91>", "{out} {err}");
    assert!(err.contains("journal"), "{err}");
    assert!(marker(&dir).exists(), "the bulk was touched");
    for home in [bad, none, torn, dir] {
        let _ = std::fs::remove_dir_all(home);
    }
}

/// `--resume` takes a crashed run up through its coordinator and no other
/// way: the coordinator holds the lock, reads the plan back and journals
/// what becomes of the run, so trial division never answers over an
/// unfinished journal. Here the run's plan is gone, and the coordinator
/// refuses the run before any job, the journal as it was; with the lock
/// held by another process the run is refused as held. A crashed run
/// resumed to its answer is
/// `a_run_killed_at_each_phase_is_resumed_to_the_answer`.
#[test]
fn a_crashed_run_resumes_only_through_its_coordinator() {
    let _host = HOST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let (home, journal) = fixture("admit-resume", &unfinished("test"));
    let (ok, out, err) = factor_91(&home, &["--resume"]);
    assert!(!ok && out == "91: <composite 91>", "{out} {err}");
    assert!(err.contains("the plan's"), "{err}");
    assert_eq!(journal_text(&home), journal);
    assert!(marker(&home).exists(), "the bulk was touched");

    let (held, journal) = fixture("admit-held", &unfinished("test"));
    let lock = std::fs::File::open(held.join("lock")).expect("opened");
    lock.lock().expect("locked");
    let (ok, out, err) = factor_91(&held, &["--resume"]);
    assert!(!ok && out == "91: <composite 91>", "{out} {err}");
    assert!(err.contains("held by another coordinator"), "{err}");
    assert_eq!(journal_text(&held), journal);
    drop(lock);
    for home in [home, held] {
        let _ = std::fs::remove_dir_all(home);
    }
}

/// A refusal is no method's: traced, an aborted run refused under a
/// forced rho says the work directory refused the number, and no method
/// is said to have been selected or run.
#[test]
fn a_refusal_is_traced_as_no_methods() {
    let mut aborted = unfinished("here");
    aborted.push("aborted".to_owned());
    let (home, _) = fixture("admit-trace", &aborted);
    let (ok, out, err) = factor_91(&home, &["-m", "rho", "--trace"]);
    assert!(!ok && out == "91: <composite 91>", "{out} {err}");
    assert!(err.contains("the work directory refused it"), "{err}");
    assert!(!err.contains("nfs (") && !err.contains("rho ("), "{err}");
    let _ = std::fs::remove_dir_all(home);
}

#[test]
fn an_aborted_run_does_not_come_back() {
    let home = home("terminal");
    let journal = format!("run 00000000000000000000000000000007 {N} lanczos\naborted\n");
    std::fs::write(home.join("journal"), &journal).expect("written");
    std::fs::write(home.join("lock"), "").expect("written");
    for arguments in [&["--gnfs", N][..], &["--gnfs", "--resume", N]] {
        let output = Command::new(env!("CARGO_BIN_EXE_factor"))
            .args(arguments)
            .current_dir(&home)
            .env("HOSTNAME", "test")
            .output()
            .expect("the factor binary runs");
        assert!(!output.status.success(), "{arguments:?}");
        let said = String::from_utf8_lossy(&output.stderr);
        assert!(said.contains("holds an aborted run"), "{said}");
    }
    let resumed = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["run", "resume"])
        .arg(&home)
        .output()
        .expect("the factor binary runs");
    assert!(!resumed.status.success());
    assert_eq!(journal_text(&home), journal);
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn settings_with_no_pair_are_refused_and_start_nothing() {
    let home = home("settings");
    let refused = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["--gnfs", "--set", "tolerance=3", "--work"])
        .arg(&home)
        .arg(N)
        .output()
        .expect("the factor binary runs");
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("--set wants --poly"));
    assert!(!home.join("journal").exists(), "a run began");
    let refused = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["run", "start"])
        .arg(home.join("run"))
        .args([N, "--set", "tolerance=3"])
        .output()
        .expect("the factor binary runs");
    assert!(!refused.status.success());
    assert!(!home.join("run").exists(), "a run began");
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn a_run_option_without_its_value_is_refused() {
    for arguments in [
        &["--results-cap"][..],
        &["--results-cap", "x"],
        &["--other-cap", "-1"],
        &["--other-cap", "18446744073709551616"],
        &["--first-ask", ""],
        &["--leading"],
        &["--solver"],
        &["--host"],
        &["--slices", "x"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_factor"))
            .args(["run", "status", "/nonexistent"])
            .args(arguments)
            .output()
            .expect("the factor binary runs");
        assert_eq!(output.status.code(), Some(2), "{arguments:?}: {output:?}");
    }
}

/// `factor run start` over a directory of `home`, solving as `solver`.
fn run_start(home: &Path, solver: &str) -> (bool, String) {
    let directory = home.join("run");
    let output = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["run", "start"])
        .arg(&directory)
        .args([N, "--host", "here", "--solver", solver, "--keep", "-j", "4"])
        .output()
        .expect("the factor binary runs");
    (
        output.status.success(),
        String::from_utf8(output.stdout)
            .expect("factor prints text")
            .trim()
            .to_owned(),
    )
}

#[test]
fn keeping_the_files_releases_the_worker_before_returning() {
    use factoring::run::coordinator::{start, Planning, Setup};
    use factoring::run::store::HOST_LOCK;
    let _host = HOST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let home = home("kept-worker");
    let setup = Setup {
        observer: &factoring::progress::Silent,
        hosts: vec!["here".to_owned()],
        ssh: Vec::new(),
        factor: String::new(),
        keep: true,
        abandon: Vec::new(),
        resume: false,
        retry: false,
        plan: Planning::Run,
        first_ask: 0,
        caps: (None, None),
        leading: None,
        solver: factoring::run::protocol::Solver::Lanczos,
        parallelism: factoring::Parallelism::Fixed(std::num::NonZeroUsize::new(4).unwrap()),
        memory: None,
    };
    assert_eq!(
        start(&home, N, setup).expect("answered"),
        Some(LINE.to_owned())
    );
    let lock = std::fs::File::open(HOST_LOCK).expect("lock file");
    lock.try_lock()
        .expect("the previous worker still holds this host");
    assert!(home
        .join("outputs")
        .read_dir()
        .expect("kept")
        .next()
        .is_some());
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn a_kept_plan_is_run_again_as_it_was() {
    let _host = HOST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let home = home("replan");
    assert_eq!(run_start(&home, "lanczos"), (true, LINE.to_owned()));
    let journal = std::fs::read_to_string(home.join("run").join("journal")).expect("a journal");
    let k = journal
        .lines()
        .find_map(|line| line.strip_prefix("planned ")?.split_whitespace().next())
        .expect("a plan");
    let kept = home.join("run").join("outputs").join(k);
    let again = home.join("again");
    let output = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["run", "start"])
        .arg(&again)
        .arg(N)
        .arg("--plan")
        .arg(&kept)
        .args(["--host", "here", "--keep", "-j", "4"])
        .output()
        .expect("the factor binary runs");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), LINE);
    // A setting given beside the plan comes after the plan's own, and wins.
    let tighter = home.join("tighter");
    let output = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["run", "start"])
        .arg(&tighter)
        .arg(N)
        .arg("--plan")
        .arg(&kept)
        .args([
            "--set",
            "tolerance=3",
            "--host",
            "here",
            "--keep",
            "-j",
            "4",
        ])
        .output()
        .expect("the factor binary runs");
    assert!(output.status.success(), "{output:?}");
    // The plan published is complete, each value once, the setting's in it.
    let parameters = std::fs::read_to_string(tighter.join("outputs/0/parameters")).expect("given");
    let tolerances: Vec<&str> = parameters
        .lines()
        .filter(|line| line.starts_with("tolerance="))
        .collect();
    assert_eq!(tolerances, vec!["tolerance=3"], "{parameters}");
    let with_pair = home.join("with-pair");
    let output = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["--gnfs", "--keep", "-j", "4", "--work"])
        .arg(&with_pair)
        .arg("--poly")
        .arg(kept.join("pair.poly"))
        .args(["--set", "roots=2", "--set", "solver=wiedemann", N])
        .output()
        .expect("the factor binary runs");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), LINE);
    let parameters =
        std::fs::read_to_string(with_pair.join("outputs/0/parameters")).expect("the chosen plan");
    let overrides = factoring::run::plan::read_plan_settings(&parameters).expect("complete");
    assert_eq!(overrides.roots, Some(2));
    assert_eq!(
        overrides.solver,
        Some(factoring::algorithms::number_field_sieve::Solver::Wiedemann)
    );
    let both = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["run", "start"])
        .arg(home.join("both"))
        .arg(N)
        .arg("--plan")
        .arg(&kept)
        .arg("--poly")
        .arg(kept.join("pair.poly"))
        .output()
        .expect("the factor binary runs");
    assert!(!both.status.success(), "--plan and --poly together");
    assert!(!home.join("both").exists());
    let replanned = std::fs::read_to_string(again.join("journal")).expect("a journal");
    assert!(
        !replanned.contains(" search "),
        "a kept plan searched again"
    );
    assert!(!replanned.contains(" race "), "a kept plan raced again");
    for name in ["pair.poly", "parameters"] {
        assert_eq!(
            std::fs::read_to_string(again.join("outputs/0").join(name)).expect("given"),
            std::fs::read_to_string(kept.join(name)).expect("kept"),
            "{name}"
        );
    }
    // A kept plan missing a value is refused, not completed from the
    // schedule, before any --set beside it applies.
    let broken = home.join("broken-plan");
    std::fs::create_dir_all(&broken).expect("a directory");
    std::fs::copy(kept.join("pair.poly"), broken.join("pair.poly")).expect("copied");
    let without_rows: String = std::fs::read_to_string(kept.join("parameters"))
        .expect("kept")
        .lines()
        .filter(|line| !line.starts_with("rows="))
        .map(|line| format!("{line}\n"))
        .collect();
    std::fs::write(broken.join("parameters"), without_rows).expect("written");
    let refused = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["run", "start"])
        .arg(home.join("from-broken"))
        .arg(N)
        .arg("--plan")
        .arg(&broken)
        .args(["--set", "tolerance=3", "--host", "here"])
        .output()
        .expect("the factor binary runs");
    assert!(!refused.status.success(), "a plan missing rows");
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("rows"),
        "{refused:?}"
    );
    assert!(!home.join("from-broken").exists());
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn a_run_solves_in_stages_through_the_protocol() {
    let _host = HOST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let home = home("stages");
    assert_eq!(run_start(&home, "wiedemann:3"), (true, LINE.to_owned()));
    let journal = std::fs::read_to_string(home.join("run").join("journal")).expect("a journal");
    let assigned = |stage: &str| {
        journal
            .lines()
            .filter(|line| line.split_whitespace().nth(2) == Some(stage))
            .count()
    };
    // Each stage once, on a run where nothing is lost: no gather or stage
    // repeated.
    assert_eq!(assigned("gather"), 1, "{journal}");
    assert_eq!(assigned("sequence"), 3, "{journal}");
    assert_eq!(assigned("generators"), 1, "{journal}");
    assert_eq!(assigned("solution"), 3, "{journal}");
    assert_eq!(assigned("batch"), 1, "{journal}");
    // The gather's stages are admitted against the worker's ledger, which
    // every job carries, and say so in the attempt's note.
    let gather = journal
        .lines()
        .find(|line| line.split_whitespace().nth(2) == Some("gather"))
        .and_then(|line| line.split_whitespace().nth(1))
        .expect("a gather assigned");
    let note = home.join("run").join("outputs").join(gather).join("memory");
    let note = std::fs::read_to_string(&note).expect("the gather's memory note");
    for stage in ["gather", "filter"] {
        assert!(
            note.lines()
                .any(|line| line.starts_with(stage) && line.contains(" admitted against ")),
            "{stage}: {note}"
        );
    }
    // And its receipts: the relations read and the matrix built.
    let receipts = home.join("run").join("outputs").join(gather).join("gather");
    let receipts = std::fs::read_to_string(&receipts).expect("the gather's receipts");
    assert!(
        receipts.lines().any(|line| line.starts_with("relations "))
            && receipts.lines().any(|line| line.starts_with("matrix ")),
        "{receipts}"
    );
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn plain_factor_takes_a_forced_solver_and_clears_its_bulk() {
    let _host = HOST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let home = home("forced");
    let output = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["--gnfs", "--wiedemann", "-j", "4", N])
        .current_dir(&home)
        .output()
        .expect("the factor binary runs");
    assert!(output.status.success());
    assert_eq!(String::from_utf8(output.stdout).expect("text").trim(), LINE);
    let journal = std::fs::read_to_string(home.join("journal")).expect("a journal");
    assert!(journal.contains(" sequence "), "{journal}");
    assert!(journal.contains(" batch "), "{journal}");
    assert_eq!(
        std::fs::read_dir(home.join("outputs"))
            .expect("read")
            .count(),
        1,
        "the plan is all that stays with the answer"
    );
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn a_run_on_another_number_is_refused() {
    let _host = HOST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let home = home("another");
    assert!(factor(&home).0, "the first number");
    let before = journal_lines(&home);
    let output = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["-m", "nfs", "-j", "4", OTHER])
        .current_dir(&home)
        .output()
        .expect("the factor binary runs");
    assert!(!output.status.success());
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains(&format!("is a run on {N}")), "{said}");
    assert_eq!(journal_lines(&home), before, "nothing touched");
    assert_eq!(factor(&home), (true, LINE.to_owned()), "its answer is kept");
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn a_directory_named_holds_the_run_in_place_of_the_current_one() {
    let _host = HOST.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let home = home("named");
    let directory = home.join("run");
    let output = Command::new(env!("CARGO_BIN_EXE_factor"))
        .args(["-m", "nfs", "-j", "4", "--work"])
        .arg(&directory)
        .arg(N)
        .current_dir(&home)
        .output()
        .expect("the factor binary runs");
    assert!(output.status.success());
    assert_eq!(String::from_utf8(output.stdout).expect("text").trim(), LINE);
    assert!(directory.join("journal").exists());
    assert!(!home.join("journal").exists());
    let _ = std::fs::remove_dir_all(&home);
}

/// The run layer's constants keep their public paths; their values are the
/// configuration's.
#[test]
fn the_run_constants_keep_their_public_paths() {
    use factoring::run::protocol::{POLL, RANGES, RETRY_WAIT};
    use factoring::run::state::{LOSSES_ALLOWED, RANGES_A_HOST};
    use factoring::run::wire::LINE_BYTES_MOST;
    assert_eq!(RANGES, factoring::run::state::RANGES);
    assert_eq!((RANGES, RANGES_A_HOST, LOSSES_ALLOWED), (128, 32, 3));
    assert_eq!(
        (POLL, RETRY_WAIT),
        (Duration::from_secs(5), Duration::from_secs(60))
    );
    assert_eq!(LINE_BYTES_MOST, 1 << 24);
}
