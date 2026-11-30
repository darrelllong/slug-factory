//! The store on disk.

use super::*;
use crate::run::record::{Job, Kind};
use crate::run::state::tests::to_the_answer;

const LANCZOS: Solver = Solver::Lanczos;

fn scratch(name: &str) -> PathBuf {
    let directory =
        std::env::temp_dir().join(format!("factoring-store-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    directory
}

fn sieve() -> Job {
    Job {
        kind: Kind::Sieve { a: 100, b: 200 },
        over: 0,
    }
}

/// A plan given to `store` and made the run's: what every attempt after
/// derives from.
fn planned(store: &mut Directory) {
    store
        .give_plan("pair\n", "q-lower=100\n", "a", 0.0)
        .expect("given");
    store
        .append(&Line::Planned {
            attempt: 0,
            first_q: 100,
        })
        .expect("planned");
}

/// `text` left as attempt `k`'s complete output on host `a`.
fn left(root: &Path, k: Attempt, text: &str) {
    let out = attempts::output_of(root, "a", k).expect("a host");
    std::fs::create_dir_all(&out).expect("made");
    std::fs::write(out.join("out.rel"), text).expect("written");
}

#[test]
fn second_start_is_refused() {
    let root = scratch("second");
    let first = Directory::start(&root, "91", LANCZOS).expect("the first start");
    let before = first.journal().to_vec();
    assert!(matches!(
        Directory::start(&root, "91", LANCZOS),
        Err(StoreError::Held(_))
    ));
    assert!(matches!(Directory::resume(&root), Err(StoreError::Held(_))));
    drop(first);
    let again = Directory::resume(&root).expect("resumed once the first is gone");
    assert_eq!(again.journal(), before);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_start_makes_its_parents_and_names_the_run() {
    let root = scratch("parents").join("deep").join("run");
    let store = Directory::start(&root, "91", Solver::Wiedemann { slices: 3 }).expect("started");
    let id = store.state().id.expect("an identity");
    assert_eq!(identity_at(&root).expect("readable"), id);
    assert_eq!(number_at(&root).expect("readable"), "91");
    drop(store);
    let again = Directory::resume(&root).expect("resumed");
    assert_eq!(again.state().solver, Solver::Wiedemann { slices: 3 });
    let _ = std::fs::remove_dir_all(root.parent().unwrap().parent().unwrap());
}

#[test]
fn a_plan_given_is_attempt_zero_with_its_cost() {
    let root = scratch("given");
    let mut store = Directory::start(&root, "91", LANCZOS).expect("started");
    store
        .give_plan("pair\n", "q-lower=8000\n", "a", 1.5)
        .expect("given");
    assert_eq!(store.first_q(0), Ok(8_000));
    let run = store.state();
    assert_eq!(run.attempts()[&0].seconds, 1.5);
    assert_eq!(run.other, 18);
    drop(store);
    assert_eq!(given_pair(&root).as_deref(), Some("pair\n"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_name_the_run_writes_is_refused_and_left_alone() {
    for name in ["journal", "outputs", "workers"] {
        for directory in [false, true] {
            let root = scratch("reserved");
            std::fs::create_dir_all(&root).unwrap();
            let path = root.join(name);
            if directory {
                std::fs::create_dir_all(&path).unwrap();
                std::fs::write(path.join("note"), b"mine").unwrap();
            } else {
                std::fs::write(&path, b"mine").unwrap();
            }
            assert!(
                matches!(
                    Directory::start(&root, "91", LANCZOS),
                    Err(StoreError::Reserved(_))
                ),
                "{name}"
            );
            let kept = if directory { path.join("note") } else { path };
            assert_eq!(std::fs::read(&kept).unwrap(), b"mine", "{name}");
            assert!(!root.join(LOCK).exists(), "{name}");
            let _ = std::fs::remove_dir_all(&root);
        }
    }
}

#[test]
fn a_dangling_link_at_a_name_the_run_writes_is_refused() {
    for name in LAYOUT {
        let root = scratch("dangling");
        std::fs::create_dir_all(&root).unwrap();
        let target = root.join("target");
        std::os::unix::fs::symlink(&target, root.join(name)).unwrap();
        assert!(
            matches!(
                Directory::start(&root, "91", LANCZOS),
                Err(StoreError::Reserved(_))
            ),
            "{name}"
        );
        assert!(!target.exists(), "{name}");
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[test]
fn what_else_is_in_the_directory_outlives_the_run() {
    let root = scratch("beside");
    std::fs::create_dir_all(root.join("records")).unwrap();
    std::fs::write(root.join("records/note"), b"mine").unwrap();
    for name in ["factor", "run", "n", "done", "receipts", "gather-0-0"] {
        std::fs::write(root.join(name), b"mine").unwrap();
    }
    let mut store = Directory::start(&root, "91", LANCZOS).expect("a start among other files");
    store.retire_bulk().expect("retired");
    assert_eq!(std::fs::read(root.join("records/note")).unwrap(), b"mine");
    assert_eq!(std::fs::read(root.join("run")).unwrap(), b"mine");
    drop(store);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn of_competing_starts_one_wins() {
    let root = scratch("competing");
    std::fs::create_dir_all(&root).unwrap();
    let starts: Vec<_> = (0..8)
        .map(|_| {
            let root = root.clone();
            std::thread::spawn(move || Directory::start(&root, "91", LANCZOS).ok())
        })
        .collect();
    let won: Vec<_> = starts
        .into_iter()
        .filter_map(|start| start.join().expect("no panic"))
        .collect();
    assert_eq!(won.len(), 1);
    assert_eq!(won[0].journal().len(), 1);
    drop(won);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn runs_are_distinct() {
    let (first, second) = (scratch("one"), scratch("two"));
    let a = Directory::start(&first, "91", LANCZOS).expect("a");
    let b = Directory::start(&second, "91", LANCZOS).expect("b");
    assert_ne!(a.state().id, b.state().id);
    drop((a, b));
    let _ = std::fs::remove_dir_all(&first);
    let _ = std::fs::remove_dir_all(&second);
}

#[test]
fn torn_tail_is_cut() {
    let root = scratch("torn");
    let mut store = Directory::start(&root, "91", LANCZOS).expect("start");
    planned(&mut store);
    let assigned = Line::Assigned {
        attempt: 1,
        job: sieve(),
        host: "a".to_owned(),
        room: 0,
    };
    store.append(&assigned).expect("appended");
    let lines = store.journal().to_vec();
    drop(store);
    // A crash mid-line.
    let mut journal = OpenOptions::new()
        .append(true)
        .open(root.join(JOURNAL))
        .unwrap();
    journal.write_all(b"ended 1 2.00 drop").unwrap();
    drop(journal);
    let mut store = Directory::resume(&root).expect("resumed");
    assert_eq!(store.journal(), lines);
    let ended = Line::Lost { attempt: 1 };
    store.append(&ended).expect("appended after the cut");
    drop(store);
    let store = Directory::resume(&root).expect("resumed again");
    assert_eq!(store.journal().last(), Some(&ended), "nothing joined");
    assert_eq!(store.journal().len(), lines.len() + 1);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_corrupt_journal_is_refused() {
    let root = scratch("corrupt");
    drop(Directory::start(&root, "91", LANCZOS).expect("start"));
    let mut journal = OpenOptions::new()
        .append(true)
        .open(root.join(JOURNAL))
        .unwrap();
    journal.write_all(b"nonsense line\n").unwrap();
    drop(journal);
    assert!(matches!(
        Directory::resume(&root),
        Err(StoreError::Invalid(_, _))
    ));
    let _ = std::fs::remove_dir_all(&root);
}

/// A line that reads as a record and says what no run could: refused at
/// the append with why, and never on disk; written by another hand, it
/// refuses the resume naming its line.
#[test]
fn a_line_the_run_refuses_is_not_journalled() {
    let root = scratch("refused");
    let mut store = Directory::start(&root, "91", LANCZOS).expect("start");
    let orphan = Line::Taken { attempt: 1 };
    let refused = store.append(&orphan).expect_err("an orphan");
    assert!(
        refused.0.contains("attempt 1 was never assigned"),
        "{refused:?}"
    );
    assert_eq!(store.journal().len(), 1);
    assert_eq!(store.state().attempts().len(), 0);
    drop(store);
    let mut journal = OpenOptions::new()
        .append(true)
        .open(root.join(JOURNAL))
        .unwrap();
    journal.write_all(b"taken 1\n").unwrap();
    drop(journal);
    match Directory::resume(&root) {
        Err(StoreError::Invalid(_, why)) => {
            assert_eq!(why, "line 2, `taken 1`: attempt 1 was never assigned");
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
    assert!(state_at(&root).is_none(), "not a run's journal");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn an_output_moves_whole_and_a_move_done_is_found_done() {
    let root = scratch("publish");
    let mut store = Directory::start(&root, "91", LANCZOS).expect("start");
    left(&root, 1, "1,2:3\n");
    store.check("a", 1, 6).expect("whole");
    store.publish("a", 1).expect("moved");
    assert_eq!(
        std::fs::read(root.join("outputs/1/out.rel")).unwrap(),
        b"1,2:3\n"
    );
    assert!(!attempts::output_of(&root, "a", 1).expect("a host").exists());
    store.publish("a", 1).expect("done already");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn an_output_of_other_than_the_bytes_said_is_left_with_its_worker() {
    let root = scratch("bytes");
    let store = Directory::start(&root, "91", LANCZOS).expect("start");
    left(&root, 1, "1,2:3\n");
    let refused = store.check("a", 1, 7).expect_err("not the bytes said");
    assert!(refused.0.contains("6 bytes"), "{refused:?}");
    assert!(attempts::output_of(&root, "a", 1).expect("a host").exists());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_move_with_nothing_to_move_is_refused() {
    let root = scratch("nothing");
    let mut store = Directory::start(&root, "91", LANCZOS).expect("start");
    assert!(store.publish("a", 1).is_err());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_retired_output_goes_and_its_record_stands() {
    let root = scratch("retired");
    let mut store = Directory::start(&root, "91", LANCZOS).expect("start");
    left(&root, 1, "x\n");
    store.publish("a", 1).expect("moved");
    store.retire(1).expect("removed");
    assert!(!root.join("outputs/1").exists());
    store.retire(1).expect("done already");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn one_run_per_host() {
    let path = scratch("host-lock");
    let first = HostLock::take(&path).expect("opened").expect("free");
    assert!(HostLock::take(&path).expect("opened").is_none(), "held");
    drop(first);
    // A process this test's neighbours spawn holds a copy of the lock
    // for the instant between its fork and its exec, which closes it;
    // the lock is free within that instant.
    let began = std::time::Instant::now();
    let again = loop {
        if let Some(lock) = HostLock::take(&path).expect("opened") {
            break Some(lock);
        }
        if began.elapsed() > std::time::Duration::from_secs(2) {
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    };
    assert!(again.is_some(), "free once the first is dropped");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn an_answer_is_the_journals_and_the_bulk_goes_around_it() {
    let root = scratch("answer");
    let mut store = Directory::start(&root, "91", LANCZOS).expect("start");
    planned(&mut store);
    left(&root, 1, "x\n");
    store.publish("a", 1).expect("moved");
    // After the plan's two lines: the lines to the answer.
    for line in &to_the_answer("91: 7 13")[2..] {
        store.append(line).expect("appended");
    }
    left(&root, 2, "left\n");
    store.retire_bulk().expect("retired");
    assert!(!root.join("outputs/1").exists());
    assert!(root.join("outputs/0").join(crate::run::plan::PAIR).exists());
    assert_eq!(std::fs::read_dir(root.join("workers")).unwrap().count(), 0);
    drop(store);
    let saved = saved_run(&root).expect("read").expect("a run");
    assert_eq!(saved.n, "91");
    assert_eq!(saved.phase, Phase::Answered("91: 7 13".to_owned()));
    assert_eq!(kept_pair(&root).as_deref(), Some("pair\n"));
    let _ = std::fs::remove_dir_all(&root);
}

/// What is saved is told from what cannot be read: no journal is nothing;
/// a run's lines are its run, a torn last line dropped; a line that is
/// not a record, no complete line, lines that fold to no run, and a
/// directory where the journal should be are each refused with why, and
/// none is nothing.
#[test]
fn a_saved_run_is_told_from_what_cannot_be_read() {
    let root = scratch("saved");
    std::fs::create_dir_all(&root).expect("made");
    assert!(matches!(saved_run(&root), Ok(None)));
    let journal = root.join(JOURNAL);
    let lines = "run 00000000000000000000000000000007 91 lanczos\ngiven 0.00 here 10\n";
    std::fs::write(&journal, format!("{lines}planned 0 1")).expect("written");
    let run = saved_run(&root).expect("read").expect("a run");
    assert_eq!(
        run.n, "91",
        "the torn line is dropped and the rest is the run"
    );
    std::fs::write(&journal, format!("{lines}not a record\n")).expect("written");
    assert!(
        matches!(saved_run(&root), Err(StoreError::Invalid(_, why)) if why.contains("not a record"))
    );
    std::fs::write(&journal, "run 00000000000000000000000000000007 91").expect("written");
    assert!(
        matches!(saved_run(&root), Err(StoreError::Invalid(_, why)) if why.contains("no complete record"))
    );
    std::fs::write(&journal, "taken 1\n").expect("written");
    assert!(matches!(saved_run(&root), Err(StoreError::Invalid(..))));
    std::fs::remove_file(&journal).expect("removed");
    std::fs::create_dir(&journal).expect("made");
    assert!(matches!(saved_run(&root), Err(StoreError::Io(..))));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_relative_root_is_absolute_from_its_admission() {
    let relative = PathBuf::from(format!("target/relative-store-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&relative);
    let store = Directory::start(&relative, "1001", LANCZOS).expect("start");
    assert!(store.root().is_absolute(), "{:?}", store.root());
    drop(store);
    let store = Directory::resume(&relative).expect("resume");
    assert!(store.root().is_absolute(), "{:?}", store.root());
    let _ = std::fs::remove_dir_all(&relative);
}

#[test]
fn a_cofactors_run_is_below_the_run_that_found_it() {
    let root = scratch("cofactors");
    let n: BigUint = "1001".parse().unwrap();
    let other: BigUint = "35".parse().unwrap();
    assert_eq!(directory_for(&root, &n), root, "no run yet");
    let mut store = Directory::start(&root, "1001", LANCZOS).expect("start");
    assert_eq!(directory_for(&root, &n), root, "its own run");
    for line in to_the_answer("1001: 7 143") {
        store.append(&line).expect("appended");
    }
    drop(store);
    let part: BigUint = "143".parse().unwrap();
    assert_eq!(directory_for(&root, &n), root, "its own answer");
    assert_eq!(
        directory_for(&root, &part),
        root.join(COFACTORS).join("143"),
        "its own, named by itself"
    );
    assert_eq!(
        directory_for(&root, &other),
        root,
        "no part of it: refused where it is"
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// The lines a run writes around a take, for the append's faults.
fn taking_lines() -> [Line; 3] {
    [
        Line::Assigned {
            attempt: 1,
            job: sieve(),
            host: "a".to_owned(),
            room: 1_000,
        },
        Line::Taking {
            attempt: 1,
            bytes: 100,
            seconds: 1.25,
            lines: 7,
        },
        Line::Taken { attempt: 1 },
    ]
}

/// A failed append at every boundary of the line, then the same line again
/// as the coordinator tries it: what is in memory and what a reopen reads
/// are the same run, each byte charged once.
#[test]
fn a_failed_append_leaves_exactly_the_committed_lines() {
    let [assigned, taking, taken] = taking_lines();
    let whole = taking.to_string().len() + 1;
    let faults = (0..whole)
        .map(Fault::Partial)
        .chain(std::iter::once(Fault::Sync));
    for fault in faults {
        let root = scratch("append");
        let mut store = Directory::start(&root, "91", LANCZOS).expect("start");
        planned(&mut store);
        store.append(&assigned).expect("appended");
        store.fault = Some(fault);
        assert!(store.append(&taking).is_err(), "{fault:?}");
        assert_eq!(store.journal().len(), 4, "{fault:?}: not acknowledged");
        store.fault = None;
        store.append(&taking).expect("the same line again");
        store.append(&taken).expect("the next");
        let live = store.state().clone();
        drop(store);
        let reopened = Directory::resume(&root).expect("every line reads back");
        assert_eq!(reopened.journal().len(), 6, "{fault:?}");
        assert_eq!(*reopened.state(), live, "{fault:?}");
        assert_eq!(live.results, 100, "{fault:?}: charged once");
        let _ = std::fs::remove_dir_all(&root);
    }
}

/// A reopen after a failed append, with no retry: the partial line goes
/// with the torn tail, and a whole line the sync failed on is read as
/// committed, which is safe, the event following its line.
#[test]
fn a_crash_after_a_failed_append_reads_a_run_that_can_go_on() {
    let [assigned, taking, _] = taking_lines();
    let root = scratch("append-crash");
    let mut store = Directory::start(&root, "91", LANCZOS).expect("start");
    planned(&mut store);
    store.append(&assigned).expect("appended");
    store.fault = Some(Fault::Partial(3));
    assert!(store.append(&taking).is_err());
    drop(store);
    let store = Directory::resume(&root).expect("the tail is cut");
    assert_eq!(store.journal().len(), 4);
    drop(store);
    let mut store = Directory::resume(&root).expect("again");
    store.fault = Some(Fault::Sync);
    assert!(store.append(&taking).is_err());
    drop(store);
    let store = Directory::resume(&root).expect("a whole line reads");
    assert_eq!(store.journal().len(), 5);
    assert_eq!(store.state().results, 100);
    let _ = std::fs::remove_dir_all(&root);
}

/// Until the file is back to its committed lines, nothing is appended.
#[test]
fn a_failed_restore_holds_the_journal() {
    let [assigned, taking, _] = taking_lines();
    let root = scratch("append-hold");
    let mut store = Directory::start(&root, "91", LANCZOS).expect("start");
    planned(&mut store);
    store.append(&assigned).expect("appended");
    store.fault = Some(Fault::Partial(3));
    assert!(store.append(&taking).is_err());
    store.fault = Some(Fault::Restore);
    assert!(store.append(&taking).is_err(), "held");
    assert_eq!(store.journal().len(), 4);
    store.append(&taking).expect("restored, then written");
    let live = store.state().clone();
    drop(store);
    assert_eq!(*Directory::resume(&root).expect("reads").state(), live);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_missing_zero_byte_output_cannot_be_committed() {
    let root = scratch("missing-empty");
    let store = Directory::start(&root, "91", LANCZOS).expect("start");
    std::fs::create_dir_all(root.join("workers/a/1")).expect("parent");
    assert!(store.check("a", 1, 0).is_err());
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn publication_before_worker_cleanup_survives_reconnect() {
    let root = scratch("publish-reconnect");
    let mut store = Directory::start(&root, "91", LANCZOS).expect("start");
    let attempts = attempts::Attempts::open(&root, "a").expect("worker");
    left(&root, 1, "1,2:3\n");
    let header = Header {
        run: store.state().id.unwrap(),
        n: "91".into(),
        attempt: 1,
        job: sieve(),
        host: "a".into(),
        seconds: 1.0,
        lines: 1,
    };
    attempts.complete(&header).expect("complete");
    std::fs::rename(attempts.out(1), root.join("outputs/1")).expect("publication interrupted");
    assert_eq!(attempts.held().expect("reconnect"), vec![(header, 6)]);
    store.publish("a", 1).expect("finish publication");
    assert!(attempts.held().expect("reconnect after cleanup").is_empty());
    assert_eq!(
        std::fs::read(root.join("outputs/1/out.rel")).unwrap(),
        b"1,2:3\n"
    );
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn an_invalid_run_leaves_no_store_names() {
    let root = scratch("invalid-run");
    for (n, solver) in [
        ("91", Solver::Wiedemann { slices: 0 }),
        ("not-a-number", LANCZOS),
    ] {
        assert!(Directory::start(&root, n, solver).is_err());
        assert!(!root.exists());
    }
}

#[test]
fn a_torn_utf8_tail_does_not_hide_the_run_identity() {
    let root = scratch("identity-tail");
    let store = Directory::start(&root, "91", LANCZOS).expect("started");
    let id = store.state().id.unwrap();
    drop(store);
    OpenOptions::new()
        .append(true)
        .open(root.join(JOURNAL))
        .unwrap()
        .write_all(&[b'e', 0xc3])
        .unwrap();
    assert_eq!(identity_at(&root).unwrap(), id);
    assert_eq!(Directory::resume(&root).unwrap().state().id, Some(id));
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn a_rejected_journal_keeps_its_torn_tail() {
    for bad in ["nonsense\n", "taken 99\n"] {
        let root = scratch("rejected-tail");
        drop(Directory::start(&root, "91", LANCZOS).unwrap());
        let path = root.join(JOURNAL);
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.extend_from_slice(bad.as_bytes());
        bytes.extend_from_slice(b"unfinished");
        std::fs::write(&path, &bytes).unwrap();
        assert!(Directory::resume(&root).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        let _ = std::fs::remove_dir_all(root);
    }
}
