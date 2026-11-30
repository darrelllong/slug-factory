//! The worker over real pipes, driven by a coordinator played by the test
//! on a 34-digit fixture, its inputs read and its outputs left in a run's
//! directory.

use crate::gnfs::config::CONFIG;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver};
use std::thread;
use std::time::Duration;

use super::*;
use crate::progress::Silent;
use crate::run::attempts;
use crate::run::record::{Ending, Kind, Line, RunId, Solver};

const N: &str = "2653376516633118474876000170573281";
const RUN: RunId = RunId(0xabc);
const HOST: &str = "test";
/// Room enough for anything the fixture makes.
const ROOM: u64 = u64::MAX;
/// The plan's directory.
const PLAN: &str = "outputs/0";
/// The slice's directory.
const SLICE: &str = "outputs/100";

/// Attempt `k`'s output taken as the coordinator takes it: the path it is
/// kept at.
fn take(store: &Path, k: u64) -> String {
    let name = format!("outputs/{k}");
    std::fs::rename(
        attempts::output_of(store, HOST, k).expect("a host"),
        store.join(&name),
    )
    .expect("taken");
    name
}

fn scratch(name: &str) -> PathBuf {
    let directory =
        std::env::temp_dir().join(format!("factoring-worker-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).expect("made");
    directory
}

/// The journal's first line, which names the run.
fn identify(store: &Path, id: RunId) {
    let line = Line::Run {
        id,
        n: N.to_owned(),
        solver: Solver::Lanczos,
    };
    std::fs::write(store.join(crate::run::store::JOURNAL), format!("{line}\n"))
        .expect("the run's identity");
}

/// A worker serving over pipes in a thread, and the test's ends of them:
/// the lines it hears come through a channel.
struct Driver {
    to_worker: std::io::PipeWriter,
    heard: Receiver<Said>,
    /// How the worker ended, once it has.
    ended: std::sync::Arc<std::sync::Mutex<Option<String>>>,
}

impl Driver {
    fn start(store: &Path) -> Self {
        Self::with_slices(store, None)
    }

    fn with_slices(store: &Path, slices: Option<usize>) -> Self {
        identify(store, RUN);
        let (worker_in, to_worker) = std::io::pipe().expect("a pipe");
        let (from_worker, worker_out) = std::io::pipe().expect("a pipe");
        let settings = Settings {
            run: RUN,
            n: N.parse().expect("the number"),
            host: HOST.to_owned(),
            store: store.to_path_buf(),
            slices,
            parallelism: Parallelism::Fixed(std::num::NonZeroUsize::new(4).expect("four")),
            memory: None,
        };
        let ended = std::sync::Arc::new(std::sync::Mutex::new(None));
        let record = std::sync::Arc::clone(&ended);
        thread::spawn(move || {
            let outcome = serve(settings, BufReader::new(worker_in), worker_out);
            *record.lock().expect("no panic holds this") = Some(format!("{outcome:?}"));
        });
        let (sender, heard) = channel();
        thread::spawn(move || {
            let mut input = BufReader::new(from_worker);
            let mut line = String::new();
            loop {
                line.clear();
                if input.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                if let Some(said) = Said::parse(line.trim_end()) {
                    if sender.send(said).is_err() {
                        break;
                    }
                }
            }
        });
        Self {
            to_worker,
            heard,
            ended,
        }
    }

    /// Why a write to the worker failed: how the worker ended.
    fn why(&self) -> String {
        thread::sleep(Duration::from_millis(200));
        self.ended
            .lock()
            .expect("no panic holds this")
            .clone()
            .unwrap_or_else(|| "the worker has not ended".to_owned())
    }

    /// A line to the worker.
    fn say(&mut self, line: &str) {
        if let Err(error) = writeln!(self.to_worker, "{line}") {
            panic!("`{line}` not written: {error}; the worker: {}", self.why());
        }
        self.to_worker.flush().expect("flushed");
    }

    /// The next thing heard: within twenty minutes, since the gate runs
    /// the suite unoptimised beside its other slow tests, and a hang is
    /// what the bound is for.
    fn hear(&self) -> Said {
        self.heard
            .recv_timeout(Duration::from_secs(1200))
            .expect("the worker answers within twenty minutes")
    }
}

#[test]
fn a_store_this_host_cannot_see_is_refused_before_anything_is_written() {
    let store = scratch("unseen");
    let settings = || Settings {
        run: RUN,
        n: N.parse().expect("the number"),
        host: HOST.to_owned(),
        store: store.clone(),
        slices: None,
        parallelism: Parallelism::Fixed(std::num::NonZeroUsize::MIN),
        memory: None,
    };
    let mut out = Vec::new();
    let refused = serve(settings(), std::io::empty(), &mut out).expect_err("no run here");
    assert!(refused.to_string().contains("every host sees"), "{refused}");
    identify(&store, RunId(1));
    assert!(serve(settings(), std::io::empty(), &mut out).is_err());
    assert!(out.is_empty(), "no ready");
    assert!(!store.join("workers").exists(), "nothing made");
    let _ = std::fs::remove_dir_all(&store);
}

/// A coordinator's store with the plan and one slice of two finalists,
/// both the pair the planner chooses.
fn store_with_plan(name: &str) -> PathBuf {
    let store = scratch(name);
    let n: BigUint = N.parse().expect("the number");
    let plan = number_field_sieve_plan(
        &n,
        &NumberFieldSieveOptions {
            parallelism: Parallelism::Fixed(std::num::NonZeroUsize::new(4).expect("four")),
            ..NumberFieldSieveOptions::default()
        },
        &Silent,
    )
    .expect("a plan");
    let race = store.join(PLAN);
    std::fs::create_dir_all(&race).expect("made");
    let pair = plan.pair.to_cado(&n);
    std::fs::write(race.join(PAIR), &pair).expect("written");
    std::fs::write(
        race.join(PARAMETERS),
        format!("{}\n", plan_settings(&plan).join("\n")),
    )
    .expect("written");
    let slice = store.join(SLICE);
    std::fs::create_dir_all(&slice).expect("made");
    std::fs::write(slice.join("1.poly"), &pair).expect("written");
    std::fs::write(slice.join("2.poly"), &pair).expect("written");
    store
}

/// The race over a slice's saved finalists reaches the planner, and a
/// finalist that is not one fails the race.
#[test]
fn the_race_reads_saved_finalists_by_path() {
    let store = store_with_plan("race");
    let mut driver = Driver::start(&store);
    assert!(matches!(driver.hear(), Said::Ready));
    driver.say(&format!("job 1 race 0 0 0 {ROOM} {SLICE}"));
    match driver.hear() {
        Said::Done { k: 1, bytes, .. } => assert!(bytes > 0),
        other => panic!("the race over two saved finalists: {other:?}"),
    }
    let out = attempts::output_of(&store, HOST, 1).expect("a host");
    assert!(out.join(PAIR).exists() && out.join(PARAMETERS).exists());
    // A slice with a file that is not a pair fails the race, explicitly.
    std::fs::write(store.join(SLICE).join("3.poly"), "not a pair\n").expect("written");
    driver.say(&format!("job 2 race 0 0 0 {ROOM} {SLICE}"));
    match driver.hear() {
        Said::Ended {
            k: 2,
            ending: Ending::Failed { why },
            ..
        } => assert!(why.contains("3.poly"), "{why}"),
        other => panic!("a finalist that is not one: {other:?}"),
    }
    std::fs::remove_file(store.join(SLICE).join("3.poly")).expect("removed");
    // A slice named and not there is an input lost: the race fails, naming
    // it, before any planning.
    let absent = "outputs/101";
    driver.say(&format!("job 3 race 0 0 0 {ROOM} {SLICE} {absent}"));
    match driver.hear() {
        Said::Ended {
            k: 3,
            ending: Ending::Failed { why },
            ..
        } => assert!(why.contains(absent), "{why}"),
        other => panic!("a slice that is not there: {other:?}"),
    }
    // A slice there with no finalist in it is a slice that found nothing:
    // the race goes on with the others'.
    std::fs::create_dir_all(store.join(absent)).expect("made");
    driver.say(&format!("job 4 race 0 0 0 {ROOM} {SLICE} {absent}"));
    assert!(
        matches!(driver.hear(), Said::Done { k: 4, .. }),
        "an empty slice beside a full one"
    );
    driver.say("stop");
    let _ = std::fs::remove_dir_all(&store);
}

/// A pricing over slices. The block it asks for is the one the slices'
/// pool takes before the run projected ([`crate::SearchPool::priced`]),
/// past the special primes the pool has taken, and none where no block is
/// expected to save what it costs. The projection an earlier pricing kept
/// is taken up and kept again. Slices that hold no pool are asked no more
/// and their run is not projected. What is not a pool, or not a
/// projection, fails the pricing, by name.
#[test]
fn a_pricing_asks_for_a_block_while_one_saves_more_than_it_costs() {
    let pool = crate::SearchPool {
        raws: 100,
        specials: 256,
        seconds: 100.0,
        // A tail of four over the fifth: a best of two and a scale of
        // five eighths.
        sieved: vec![2.0, 1.75, 1.5, 1.25, 1.0],
    };
    assert_eq!(projection_of("1e6 2e0\n"), Some((1.0e6, 2.0)));
    for text in [
        "",
        "1e6\n",
        "1e6 2e0 3\n",
        "1e6 0\n",
        "-1 2\n",
        "inf 2\n",
        "a b\n",
    ] {
        assert_eq!(projection_of(text), None, "{text:?}");
    }

    let store = store_with_plan("price");
    let mut driver = Driver::start(&store);
    assert!(matches!(driver.hear(), Said::Ready));
    let out = |k: u64| attempts::output_of(&store, HOST, k).expect("a host");
    // No pool in the slice: nothing more is asked and no run projected.
    driver.say(&format!("job 1 price 0 0 0 {ROOM} {SLICE}"));
    match driver.hear() {
        Said::Done { k: 1, lines: 0, .. } => {}
        other => panic!("a pricing over a slice with no pool: {other:?}"),
    }
    assert!(!out(1).join(PROJECTION).exists() && !out(1).join(MORE).exists());
    // A pool in the slice: what is asked is what the block for the run
    // projected comes to, and none where the fixture gives no projection.
    std::fs::write(store.join(SLICE).join(POOL), pool.to_text()).expect("written");
    driver.say(&format!("job 2 price 0 0 0 {ROOM} {SLICE}"));
    let lines = match driver.hear() {
        Said::Done { k: 2, lines, .. } => lines,
        other => panic!("a pricing over a slice with a pool: {other:?}"),
    };
    match std::fs::read_to_string(out(2).join(PROJECTION)) {
        Ok(projected) => {
            let (_, at) = projection_of(&projected).expect("a projection");
            assert_eq!(at, 2.0, "made at the pool's best");
            match std::fs::read_to_string(out(2).join(MORE)) {
                Ok(more) => {
                    let (first, count) = block_of(&more).expect("a block");
                    assert_eq!((first, count as u64), (256, lines));
                }
                Err(_) => assert_eq!(lines, 0),
            }
        }
        Err(_) => {
            assert_eq!(lines, 0);
            assert!(!out(2).join(MORE).exists());
        }
    }
    // A projection kept by an earlier pricing, made at this pool's best:
    // it is the run, and is kept again. Before a run of a million seconds
    // a special prime saves far more than the 100/256 of a second it
    // costs, and the block is as many special primes as the pool has
    // taken; before one of a second it saves less, and none is asked.
    let earlier = "outputs/301";
    std::fs::create_dir_all(store.join(earlier)).expect("made");
    for (k, kept, asked) in [(4, "1e6 2e0\n", Some("256 256\n")), (5, "1e0 2e0\n", None)] {
        std::fs::write(store.join(earlier).join(PROJECTION), kept).expect("written");
        driver.say(&format!("job {k} price 0 0 0 {ROOM} {SLICE} {earlier}"));
        match driver.hear() {
            Said::Done { k: said, lines, .. } => {
                assert_eq!((said, lines), (k, asked.map_or(0, |_| 256)));
            }
            other => panic!("a pricing over a kept projection: {other:?}"),
        }
        assert_eq!(
            std::fs::read_to_string(out(k).join(PROJECTION))
                .ok()
                .as_deref(),
            Some(kept)
        );
        assert_eq!(
            std::fs::read_to_string(out(k).join(MORE)).ok().as_deref(),
            asked
        );
    }
    // What is not a projection fails it, and what is not a pool.
    std::fs::write(store.join(earlier).join(PROJECTION), "a run\n").expect("written");
    driver.say(&format!("job 9 price 0 0 0 {ROOM} {SLICE} {earlier}"));
    match driver.hear() {
        Said::Ended {
            k: 9,
            ending: Ending::Failed { why },
            ..
        } => assert!(why.contains(PROJECTION), "{why}"),
        other => panic!("a projection that is not one: {other:?}"),
    }
    std::fs::write(store.join(SLICE).join(POOL), "a pool\n").expect("written");
    driver.say(&format!("job 3 price 0 0 0 {ROOM} {SLICE}"));
    match driver.hear() {
        Said::Ended {
            k: 3,
            ending: Ending::Failed { why },
            ..
        } => assert!(why.contains(POOL), "{why}"),
        other => panic!("a pool that is not one: {other:?}"),
    }
    std::fs::write(store.join(SLICE).join(POOL), pool.to_text()).expect("written");
    // A slice told of a block reads it from the pricing given, and one
    // told of a pricing that names none fails.
    let leading = crate::number_field_sieve_leading_max(&N.parse().expect("the number"));
    driver.say(&format!("job 6 search 1 {leading} 0 {ROOM} outputs/2"));
    assert!(
        matches!(
            driver.hear(),
            Said::Ended {
                k: 6,
                ending: Ending::Failed { .. },
                ..
            }
        ),
        "the pricing's output is not in the store until it is taken"
    );
    std::fs::create_dir_all(store.join("outputs/300")).expect("made");
    driver.say(&format!("job 7 search 1 {leading} 0 {ROOM} outputs/300"));
    match driver.hear() {
        Said::Ended {
            k: 7,
            ending: Ending::Failed { why },
            ..
        } => assert!(why.contains("no block"), "{why}"),
        other => panic!("a pricing that names no block: {other:?}"),
    }
    std::fs::write(store.join("outputs/300").join(MORE), "256 64\n").expect("written");
    driver.say(&format!("job 8 search 1 {leading} 0 {ROOM} outputs/300"));
    assert!(
        matches!(driver.hear(), Said::Done { k: 8, .. }),
        "a slice over the block asked for"
    );
    driver.say("stop");
    let _ = std::fs::remove_dir_all(&store);
}

/// An input the job names and the store does not hold fails the job, and
/// nothing is computed without it.
#[test]
fn a_declared_input_not_there_fails_the_job() {
    let store = store_with_plan("declared");
    let mut driver = Driver::with_slices(&store, Some(1));
    assert!(matches!(driver.hear(), Said::Ready));
    let absent = "outputs/101";
    let sequence = Kind::Sequence { slice: 0, terms: 8 };
    let lane = Kind::Lane { lane: 1, of: 1 };
    driver.say(&format!("plan {PLAN}/{PAIR} {PLAN}/{PARAMETERS}"));
    for (k, kind) in [(1, sequence), (2, lane)] {
        driver.say(&format!("job {k} {kind} 2 {ROOM} {absent}"));
        match driver.hear() {
            Said::Ended {
                ending: Ending::Failed { why },
                ..
            } => assert!(why.contains(absent), "{why}"),
            other => panic!("a job without its input: {other:?}"),
        }
    }
    driver.say("stop");
    let _ = std::fs::remove_dir_all(&store);
}

/// A plan is both files, read whole, or no plan: what is refused says why
/// on the next job, and the plan before it is not kept.
#[test]
fn a_plan_is_admitted_whole_or_not_at_all() {
    let store = store_with_plan("admission");
    let bad = "outputs/malformed";
    std::fs::create_dir_all(store.join(bad)).expect("made");
    std::fs::copy(store.join(PLAN).join(PAIR), store.join(bad).join(PAIR)).expect("copied");
    std::fs::write(store.join(bad).join(PARAMETERS), "rational-bound=x\n").expect("written");
    let mut driver = Driver::start(&store);
    assert!(matches!(driver.hear(), Said::Ready));
    for (k, plan, reason) in [
        (1, format!("{PLAN}/{PAIR}"), "pair and parameters"),
        (
            2,
            format!("{PLAN}/{PAIR} {PLAN}/absent/{PARAMETERS}"),
            "absent",
        ),
        (
            3,
            format!("{bad}/{PAIR} {bad}/{PARAMETERS}"),
            "rational-bound=x",
        ),
    ] {
        driver.say(&format!("plan {PLAN}/{PAIR} {PLAN}/{PARAMETERS}"));
        driver.say(&format!("plan {plan}"));
        driver.say(&format!("job {k} sieve 8000 8100 0 {ROOM}"));
        match driver.hear() {
            Said::Ended {
                ending: Ending::Failed { why },
                ..
            } => assert!(why.contains(reason), "{why}"),
            other => panic!("a plan refused, a job run: {other:?}"),
        }
    }
    driver.say("stop");
    let _ = std::fs::remove_dir_all(&store);
}

/// A gather makes its batch and leaves the roots to the lanes: its ending
/// is `done` with the batch, never the answer; a lane over that batch
/// answers.
#[test]
fn a_gather_keeps_its_batch_and_a_lane_answers_by_path() {
    let store = store_with_plan("gather");
    let mut driver = Driver::start(&store);
    assert!(matches!(driver.hear(), Said::Ready));
    driver.say(&format!("plan {PLAN}/{PAIR} {PLAN}/{PARAMETERS}"));
    driver.say(&format!("job 1 sieve 8000 10000 0 {ROOM}"));
    let lines = match driver.hear() {
        Said::Done { k: 1, lines, .. } => lines,
        other => panic!("the range sieved: {other:?}"),
    };
    assert!(lines > 10_000, "{lines} relations");
    // The coordinator takes the result into its store.
    let result = format!("{}/{RESULT}", take(&store, 1));
    driver.say("drop 1");
    driver.say(&format!("job 2 gather 0 0 0 {ROOM} {result}"));
    let bytes = match driver.hear() {
        Said::Done { k: 2, bytes, .. } => bytes,
        other => panic!("a gather that keeps its batch, not an answer: {other:?}"),
    };
    assert!(bytes > 0);
    assert!(attempts::output_of(&store, HOST, 2)
        .expect("a host")
        .join("dependencies")
        .exists());
    let gather = take(&store, 2);
    driver.say("drop 2");
    driver.say(&format!("job 3 lane 1 1 2 {ROOM} {gather}"));
    match driver.hear() {
        Said::Answer { k: 3, line, .. } => {
            assert_eq!(line, format!("{N}: 43120266817983937 61534325096673313"));
        }
        other => panic!("the lane's answer: {other:?}"),
    }
    driver.say("stop");
    let _ = std::fs::remove_dir_all(&store);
}

/// More root lanes than dependencies leaves valid empty lanes. They are
/// exhausted, not failed jobs for the coordinator to retry. The batch must
/// still be complete even when none of its files belong to this lane.
#[test]
fn a_lane_without_dependencies_reports_exhaustion() {
    let store = store_with_plan("empty-lane");
    let batch = "outputs/200";
    let directory = store.join(batch);
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(directory.join("dependencies"), "1\n").unwrap();
    let dependency = directory.join("dependency-0001.txt");
    std::fs::write(&dependency, "1,2\n").unwrap();
    let mut driver = Driver::start(&store);
    assert!(matches!(driver.hear(), Said::Ready));
    driver.say(&format!("plan {PLAN}/{PAIR} {PLAN}/{PARAMETERS}"));
    driver.say(&format!("job 1 lane 2 2 200 {ROOM} {batch}"));
    let answer = driver.hear();
    assert!(
        matches!(
            answer,
            Said::Ended {
                k: 1,
                ending: Ending::NotEnough,
                ..
            }
        ),
        "an empty valid lane is exhausted: {answer:?}"
    );
    std::fs::remove_file(dependency).unwrap();
    driver.say(&format!("job 2 lane 2 2 200 {ROOM} {batch}"));
    let answer = driver.hear();
    assert!(
        matches!(
            answer,
            Said::Ended {
                k: 2,
                ending: Ending::Failed { .. },
                ..
            }
        ),
        "an incomplete batch is still a failure: {answer:?}"
    );
    driver.say("stop");
    let _ = std::fs::remove_dir_all(&store);
}

/// A gather over too few relations ends with its filtered matrix's
/// counts: the rows the filter left and their live columns, no more rows
/// than columns, which is the test of readiness it failed.
#[test]
fn a_gather_short_of_a_matrix_ends_with_its_rows_and_columns() {
    let store = store_with_plan("short-gather");
    let mut driver = Driver::start(&store);
    assert!(matches!(driver.hear(), Said::Ready));
    driver.say(&format!("plan {PLAN}/{PAIR} {PLAN}/{PARAMETERS}"));
    driver.say(&format!("job 1 sieve 8000 8280 0 {ROOM}"));
    assert!(matches!(driver.hear(), Said::Done { k: 1, .. }));
    let result = format!("{}/{RESULT}", take(&store, 1));
    driver.say("drop 1");
    driver.say(&format!("job 2 gather 0 0 0 {ROOM} {result}"));
    match driver.hear() {
        Said::Ended {
            k: 2,
            ending: Ending::Shortfall { rows, columns },
            ..
        } => assert!(
            0 < rows && rows <= columns,
            "{rows} rows, {columns} columns"
        ),
        other => panic!("a gather short of a matrix: {other:?}"),
    }
    driver.say("stop");
    let _ = std::fs::remove_dir_all(&store);
}

/// The solve in stages over the worker alone: the gather stops at the
/// matrix, reading nothing twice; each slice's sequence, the generators,
/// each slice's solution and the batch run over those outputs in place;
/// a lane over the batch answers.
#[test]
fn a_solve_in_stages_from_the_gather_to_the_answer() {
    let store = store_with_plan("stages");
    let mut driver = Driver::with_slices(&store, Some(3));
    assert!(matches!(driver.hear(), Said::Ready));
    driver.say(&format!("plan {PLAN}/{PAIR} {PLAN}/{PARAMETERS}"));
    driver.say(&format!("job 1 sieve 8000 10000 0 {ROOM}"));
    assert!(matches!(driver.hear(), Said::Done { k: 1, .. }));
    let result = format!("{}/{RESULT}", take(&store, 1));
    let next = std::cell::Cell::new(2);
    let (k, said) = step(&mut driver, &next, Kind::Gather, ROOM, &result);
    assert!(matches!(said, Said::Done { .. }), "{said:?}");
    for name in ["matrix", "solve", "rows", "pairs"] {
        assert!(
            attempts::output_of(&store, HOST, k)
                .expect("a host")
                .join(name)
                .exists(),
            "{name}"
        );
    }
    let matrix = take(&store, k);
    let mut sequences = Vec::new();
    for slice in 0..3 {
        let kind = Kind::Sequence { slice, terms: 0 };
        let (k, said) = step(&mut driver, &next, kind, ROOM, &matrix);
        assert!(matches!(said, Said::Done { .. }), "{said:?}");
        sequences.push(take(&store, k));
    }
    let kind = Kind::Generators { terms: 0 };
    let inputs = format!("{matrix} {}", sequences.join(" "));
    let (k, said) = step(&mut driver, &next, kind, ROOM, &inputs);
    let generators = match said {
        Said::Done { .. } => take(&store, k),
        other => panic!("the first length is enough on this matrix: {other:?}"),
    };
    let mut solutions = Vec::new();
    for slice in 0..3 {
        let kind = Kind::Solution { slice };
        let inputs = format!("{matrix} {generators}");
        let (k, said) = step(&mut driver, &next, kind, ROOM, &inputs);
        assert!(matches!(said, Said::Done { .. }), "{said:?}");
        let out = attempts::output_of(&store, HOST, k).expect("a host");
        assert_eq!(
            std::fs::read_dir(&out).expect("read").count(),
            1,
            "the output is what the stage wrote, no input left in it"
        );
        solutions.push(take(&store, k));
    }
    let inputs = format!("{matrix} {}", solutions.join(" "));
    // A batch that cannot be left, its count's name taken, ends `failed`;
    // the matrix and the solutions stand.
    let blocked = attempts::output_of(&store, HOST, 90)
        .expect("a host")
        .join("dependencies");
    std::fs::create_dir_all(&blocked).expect("made");
    driver.say(&format!("job 90 {} 2 {ROOM} {inputs}", Kind::Batch));
    match driver.hear() {
        Said::Ended {
            k: 90,
            ending: Ending::Failed { why },
            ..
        } => assert!(why.contains("dependencies"), "{why}"),
        other => panic!("a batch not left: {other:?}"),
    }
    assert!(store.join(&matrix).join("rows").exists());
    // Relations missing from the saved pairs are refused before anything
    // is written.
    let short = "outputs/102".to_owned();
    std::fs::create_dir_all(store.join(&short)).expect("made");
    for entry in std::fs::read_dir(store.join(&matrix)).expect("read") {
        let path = entry.expect("an entry").path();
        let name = path.file_name().expect("a name").to_owned();
        if name == "pairs" {
            std::fs::write(store.join(&short).join(name), "1,2\n").expect("written");
        } else if path.is_file() {
            std::fs::hard_link(&path, store.join(&short).join(name)).expect("linked");
        }
    }
    let shorted = format!("{short} {}", solutions.join(" "));
    driver.say(&format!("job 91 {} 2 {ROOM} {shorted}", Kind::Batch));
    match driver.hear() {
        Said::Ended {
            k: 91,
            ending: Ending::Failed { why },
            ..
        } => assert!(why.contains("has no relation"), "{why}"),
        other => panic!("a batch with pairs missing: {other:?}"),
    }
    let (k, said) = step(&mut driver, &next, Kind::Batch, ROOM, &inputs);
    assert!(matches!(said, Said::Done { .. }), "{said:?}");
    let batch = take(&store, k);
    assert!(
        lane_dependencies(&store.join(&batch), 1, 1).is_ok(),
        "done means a usable batch"
    );
    let lane = Kind::Lane { lane: 1, of: 1 };
    let (_, said) = step(&mut driver, &next, lane, ROOM, &batch);
    match said {
        Said::Answer { line, .. } => {
            assert_eq!(line, format!("{N}: 43120266817983937 61534325096673313"));
        }
        other => panic!("the lane's answer: {other:?}"),
    }
    driver.say("stop");
    let _ = std::fs::remove_dir_all(&store);
}

/// A job of `kind` over `inputs` with `room` as the attempt `next` counts,
/// and what the worker said of it.
fn step(
    driver: &mut Driver,
    next: &std::cell::Cell<u64>,
    kind: Kind,
    room: u64,
    inputs: &str,
) -> (u64, Said) {
    let k = next.get();
    next.set(k + 1);
    driver.say(&format!("job {k} {kind} 2 {room} {inputs}"));
    (k, driver.hear())
}

/// Every stage that writes, given a room of one byte, ends `no-space`
/// with that room and leaves nothing of the attempt, and the same stage
/// with room enough then goes on from the same inputs: the search, the
/// race, the sieve, the gather, each solve stage and the batch, through
/// to the lane's answer.
#[test]
fn every_stage_past_its_room_ends_no_space_and_leaves_nothing() {
    let store = store_with_plan("no-space");
    let mut driver = Driver::with_slices(&store, Some(2));
    assert!(matches!(driver.hear(), Said::Ready));
    driver.say(&format!("plan {PLAN}/{PAIR} {PLAN}/{PARAMETERS}"));
    let next = std::cell::Cell::new(1);
    let refused = |driver: &mut Driver, kind: Kind, inputs: &str| {
        let (k, said) = step(driver, &next, kind, 1, inputs);
        assert!(
            matches!(
                said,
                Said::Ended {
                    ending: Ending::NoSpace { room: 1 },
                    ..
                }
            ),
            "{kind} in one byte: {said:?}"
        );
        assert!(
            !attempts::output_of(&store, HOST, k)
                .expect("a host")
                .exists(),
            "{kind}: nothing of the attempt is left"
        );
    };
    let done = |driver: &mut Driver, kind: Kind, inputs: &str| -> String {
        let (k, said) = step(driver, &next, kind, ROOM, inputs);
        assert!(matches!(said, Said::Done { .. }), "{kind}: {said:?}");
        take(&store, k)
    };
    // Kleinjung's search finds no finalist on a number this small, the
    // race taking the fallback families, so a slice of it writes only what
    // it made as a sample, a pool of no candidate; its room is checked
    // before that is written, as the race's is below.
    let leading = crate::number_field_sieve_leading_max(&N.parse().expect("the number"));
    let search = Kind::Search { lo: 1, hi: leading };
    refused(&mut driver, search, "");
    let searched = done(&mut driver, search, "");
    let pool = std::fs::read_to_string(store.join(&searched).join(POOL)).expect("a pool");
    assert_eq!(
        crate::SearchPool::from_text(&pool).map(|pool| (pool.raws, pool.sieved.len())),
        Some((0, 0)),
        "{pool:?}"
    );
    refused(&mut driver, Kind::Race, SLICE);
    let sieve = Kind::Sieve { a: 8000, b: 10000 };
    refused(&mut driver, sieve, "");
    let result = format!("{}/{RESULT}", done(&mut driver, sieve, ""));
    refused(&mut driver, Kind::Gather, &result);
    let matrix = done(&mut driver, Kind::Gather, &result);
    let mut sequences = Vec::new();
    for slice in 0..2 {
        let kind = Kind::Sequence { slice, terms: 0 };
        refused(&mut driver, kind, &matrix);
        sequences.push(done(&mut driver, kind, &matrix));
    }
    let generators = Kind::Generators { terms: 0 };
    let inputs = format!("{matrix} {}", sequences.join(" "));
    refused(&mut driver, generators, &inputs);
    let generators = done(&mut driver, generators, &inputs);
    let mut solutions = Vec::new();
    for slice in 0..2 {
        let kind = Kind::Solution { slice };
        let inputs = format!("{matrix} {generators}");
        refused(&mut driver, kind, &inputs);
        solutions.push(done(&mut driver, kind, &inputs));
    }
    let inputs = format!("{matrix} {}", solutions.join(" "));
    refused(&mut driver, Kind::Batch, &inputs);
    let batch = done(&mut driver, Kind::Batch, &inputs);
    let (_, said) = step(&mut driver, &next, Kind::Lane { lane: 1, of: 1 }, 1, &batch);
    assert!(
        matches!(said, Said::Answer { .. }),
        "a lane writes nothing, and answers in a byte: {said:?}"
    );
    driver.say("stop");
    let _ = std::fs::remove_dir_all(&store);
}

/// A request past the line bound is no request: the worker ends, saying
/// so, before anything is done with it.
#[test]
fn a_request_past_the_line_bound_ends_the_worker() {
    let store = store_with_plan("long-line");
    let mut driver = Driver::start(&store);
    assert!(matches!(driver.hear(), Said::Ready));
    let endless = "x".repeat(CONFIG.run.line_bytes_most as usize + 1);
    // The write may fail part way, the worker having ended on the bound.
    let _ = writeln!(driver.to_worker, "{endless}");
    let began = std::time::Instant::now();
    loop {
        if let Some(outcome) = driver.ended.lock().expect("no panic holds this").clone() {
            assert!(outcome.contains("past"), "{outcome}");
            break;
        }
        assert!(
            began.elapsed() < Duration::from_secs(60),
            "the worker did not end"
        );
        thread::sleep(Duration::from_millis(50));
    }
    let _ = std::fs::remove_dir_all(&store);
}

/// The pipe's end reaches a job in hand: a sieve over a range that would
/// take far longer than the bound is called off at its next round once
/// the coordinator's end is dropped. The worker ends normally, and no
/// output or header is left for the cancelled attempt.
#[test]
fn a_job_in_hand_ends_with_the_pipe_and_leaves_nothing() {
    let store = store_with_plan("hang-up");
    let mut driver = Driver::start(&store);
    assert!(matches!(driver.hear(), Said::Ready));
    driver.say(&format!("plan {PLAN}/{PAIR} {PLAN}/{PARAMETERS}"));
    driver.say(&format!("job 1 sieve 8000 400000 0 {ROOM}"));
    let out = attempts::output_of(&store, HOST, 1).expect("a host");
    let Driver {
        to_worker, ended, ..
    } = driver;
    drop(to_worker);
    let began = std::time::Instant::now();
    loop {
        if let Some(outcome) = ended.lock().expect("no panic holds this").clone() {
            assert_eq!(outcome, "Ok(())");
            break;
        }
        assert!(
            began.elapsed() < Duration::from_secs(600),
            "the worker did not end with its pipe"
        );
        thread::sleep(Duration::from_millis(50));
    }
    assert!(!out.exists(), "the attempt in hand is dropped whole");
    let _ = std::fs::remove_dir_all(&store);
}

/// A hand-off the storage refuses is a failure, held for the operator, and
/// not a harvest short of relations, which would send the run back to the
/// sieve.
#[test]
fn a_gather_whose_handoff_is_refused_fails() {
    let store = store_with_plan("refused");
    let mut driver = Driver::with_slices(&store, Some(2));
    assert!(matches!(driver.hear(), Said::Ready));
    driver.say(&format!("plan {PLAN}/{PAIR} {PLAN}/{PARAMETERS}"));
    driver.say(&format!("job 1 sieve 8000 10000 0 {ROOM}"));
    assert!(matches!(driver.hear(), Said::Done { k: 1, .. }));
    let result = format!("{}/{RESULT}", take(&store, 1));
    std::fs::create_dir_all(
        attempts::output_of(&store, HOST, 2)
            .expect("a host")
            .join("rows"),
    )
    .expect("made");
    driver.say(&format!("job 2 gather 0 0 0 {ROOM} {result}"));
    match driver.hear() {
        Said::Ended {
            k: 2,
            ending: Ending::Failed { why },
            ..
        } => assert!(why.contains("could not be left"), "{why}"),
        other => panic!("a hand-off refused: {other:?}"),
    }
    driver.say("stop");
    let _ = std::fs::remove_dir_all(&store);
}

#[test]
fn a_forecast_without_a_finite_target_fails() {
    let store = store_with_plan("forecast-empty");
    let mut driver = Driver::start(&store);
    assert!(matches!(driver.hear(), Said::Ready));
    driver.say(&format!("plan {PLAN}/{PAIR} {PLAN}/{PARAMETERS}"));
    driver.say("job 1 forecast 0 0 0 0");
    match driver.hear() {
        Said::Ended {
            k: 1,
            ending: Ending::Failed { why },
            ..
        } => {
            assert!(why.contains("no finite relation forecast"), "{why}");
        }
        other => panic!("a forecast without a finite target: {other:?}"),
    }
    driver.say("stop");
    let _ = std::fs::remove_dir_all(&store);
}

#[test]
fn unreadable_pricing_inputs_fail_instead_of_becoming_absent() {
    let store = store_with_plan("pricing-unreadable");
    let mut driver = Driver::start(&store);
    assert!(matches!(driver.hear(), Said::Ready));
    for (index, name) in [POOL, PROJECTION].into_iter().enumerate() {
        let path = store.join(SLICE).join(name);
        std::fs::write(&path, [0xff]).expect("invalid UTF8 written");
        driver.say(&format!("job {} price 0 0 0 {ROOM} {SLICE}", index + 1));
        match driver.hear() {
            Said::Ended {
                ending: Ending::Failed { why },
                ..
            } => assert!(why.contains(name), "{why}"),
            other => panic!("an unreadable pricing input: {other:?}"),
        }
        std::fs::remove_file(path).expect("removed");
    }
    driver.say("stop");
    let _ = std::fs::remove_dir_all(&store);
}
