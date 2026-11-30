//! The worker (RUN-PROTOCOL.md, sections 2 and 4): one process a host,
//! reading the coordinator's lines on its standard input and answering on
//! its standard output, reading its inputs in place in the run's directory,
//! keeping what it makes under its host's directory there and offering it
//! at every start; only the coordinator publishes. Under Lanczos the gather
//! solves and makes the batch; under a solve in slices it stops at the
//! matrix, and each stage runs in its attempt's directory with its inputs
//! linked in, `solve.rs` over its files. The lanes run the roots.

use std::collections::{BTreeSet, VecDeque};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::Arc;

use rump::BigUint;

use super::attempts::{Attempts, Counted};
use super::clock::user_seconds;
use super::memory::Memory;
use super::plan::{
    apply_override, plan_settings, read_plan_files, Plan, FINALIST, MORE, PAIR, PARAMETERS, POOL,
    PROJECTION,
};
use super::protocol::{Said, Say};
use super::record::answer_line;
use super::record::{Attempt, Ending, Header, Job, Kind, RunId};
use super::solve::{
    batch, gather, generators, lane_dependencies, sequence, solution, Gathered, Generating, Stopped,
};
use super::state::RESULT;
use super::store::identity_at;
use super::volume;
use crate::algorithms::number_field_sieve::{
    NumberFieldSieveOptions, PolynomialPair, QRange, SieveOverrides,
};
use crate::gnfs::config::CONFIG;
use crate::progress::{Algorithm, Milestone, Observer};
use crate::{
    number_field_sieve_first_block, number_field_sieve_forecast, number_field_sieve_plan,
    number_field_sieve_search, number_field_sieve_sieve_seconds, number_field_sieve_special_primes,
    number_field_sieve_with, Collector, Parallelism, SearchNext, SearchPool, SieveRanges,
};

/// Where the worker is and what it was started with.
pub struct Settings {
    /// The run.
    pub run: RunId,
    /// The number.
    pub n: BigUint,
    /// This host's name.
    pub host: String,
    /// The run's directory, which every host sees.
    pub store: PathBuf,
    /// The slices of the solve in stages, or `None` where the gather
    /// solves.
    pub slices: Option<usize>,
    /// Threads.
    pub parallelism: Parallelism,
    /// An expert's memory allowance in bytes, `--memory`; `None` takes the
    /// system's available memory, read once when the worker starts.
    pub memory: Option<u64>,
}

/// One worker.
struct Worker<W: Write> {
    settings: Settings,
    attempts: Attempts,
    out: W,
    /// The plan held, or why there is none.
    plan: Result<Plan, String>,
    collector: Option<Collector>,
    /// What the coordinator says, a line at a time from the pipe's reader.
    incoming: Receiver<Result<String, io::Error>>,
    /// A line read ahead of the job in hand and not yet acted on: the one
    /// after the ranges a sieve went on to.
    pending: Option<Say>,
    /// The bytes the attempt in hand may write.
    room: u64,
    /// The process's memory allowance and what is charged against it, or
    /// `None` where neither an expert nor the system gave one: a stage
    /// then runs unadmitted and says so.
    memory: Option<Arc<Memory>>,
    /// Set once the pipe from the coordinator has ended: the job in hand
    /// is called off at its next checkpoint, and nothing is completed.
    closed: Arc<AtomicBool>,
}

/// The observer a job runs under: silent, and calling the job off once
/// the pipe from the coordinator has ended, the coordinator being gone and
/// the job's output owed to no one.
struct Watch<'a>(&'a AtomicBool);

impl Observer for Watch<'_> {
    fn observe(&self, _: Algorithm, _: Milestone) {}

    fn called_off(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// The worker over its pipes, until `stop` or the pipe ends.
///
/// The pipe is read by a thread of its own, so that its end is seen while
/// a job runs: the sieve is called off between its rounds and the lane
/// between its dependencies, the attempt in hand is dropped, and the
/// worker ends; a gather or a solve stage runs to its end and completes
/// nothing. `stop` is a line like any other, acted on when the job in
/// hand returns. The thread reads lines within
/// `CONFIG.run.line_bytes_most` into a queue bounded by what the
/// coordinator can say ahead of the job in hand: a `drop` for each output
/// offered, the plan, the sieve ranges a host has in hand
/// (`CONFIG.run.ranges_in_hand`) with a `drop` for each, and `stop`; past
/// that the coordinator's writer waits on the pipe, which holds its writer
/// and not its run. The thread ends at the pipe's end or its failure,
/// marking the pipe closed.
///
/// A sieve range goes on to the ranges said after it without its threads
/// stopping (`Worker::sieve`).
///
/// # Errors
///
/// The run's directory is not this run's as seen from here, a directory
/// could not be made, the pipe failed, a line passed the bound or was no
/// request. Closing the pipe calls off the job and ends the worker normally.
pub fn serve(
    settings: Settings,
    input: impl BufRead + Send + 'static,
    out: impl Write,
) -> io::Result<()> {
    let named = identity_at(&settings.store).map_err(|error| {
        io::Error::other(format!(
            "the run at `{}` is not readable from {}: {error}; a run's directory must be on a file system every host sees",
            settings.store.display(),
            settings.host
        ))
    })?;
    if named != settings.run {
        return Err(io::Error::other(format!(
            "`{}` is another run's",
            settings.store.display()
        )));
    }
    let attempts = Attempts::open(&settings.store, &settings.host)?;
    let closed = Arc::new(AtomicBool::new(false));
    // An expert's figure stands; the system's is read again at each
    // reservation.
    let memory = settings
        .memory
        .map(Memory::of)
        .or_else(|| Memory::available().map(Memory::revised));
    let held = attempts.held()?;
    // The reader: each line sent on as it comes, and the end marked; a
    // pipe that fails or a line past the bound reads as the end, with the
    // error sent on.
    let ahead = held.len() + 2 * CONFIG.run.ranges_in_hand as usize + 2;
    let (requests, incoming) = sync_channel::<Result<String, io::Error>>(ahead);
    let mut worker = Worker {
        settings,
        attempts,
        out,
        plan: Err("no plan was given".to_owned()),
        collector: None,
        incoming,
        pending: None,
        room: 0,
        memory,
        closed: Arc::clone(&closed),
    };
    worker.offer(held)?;
    std::thread::spawn(move || {
        let mut input = input;
        let mut line = String::new();
        loop {
            match super::wire::read_line(&mut input, &mut line) {
                Ok(Some(())) => {
                    if requests.send(Ok(line.clone())).is_err() {
                        break;
                    }
                }
                Ok(None) => break,
                Err(error) => {
                    let _ = requests.send(Err(error));
                    break;
                }
            }
        }
        closed.store(true, Ordering::Release);
    });
    loop {
        let say = match worker.pending.take() {
            Some(say) => say,
            None => {
                let Ok(line) = worker.incoming.recv() else {
                    return Ok(());
                };
                request(&line?)?
            }
        };
        if worker.act(say)? {
            return Ok(());
        }
    }
}

/// The request a line is.
fn request(line: &str) -> io::Result<Say> {
    Say::parse(line).ok_or_else(|| {
        io::Error::other(format!(
            "the coordinator said `{line}`, which is no request"
        ))
    })
}

/// A sieve range in hand.
struct Range {
    k: Attempt,
    job: Job,
    a: u64,
    b: u64,
    /// The bytes its output may take.
    room: u64,
}

/// The ranges a worker sieves one after another, to its collector: the one
/// it was given, then each the coordinator has said by the time the one
/// before runs out.
struct Chain<'a, W: Write> {
    worker: &'a mut Worker<W>,
    first: Option<Range>,
    /// Given to the collector and not yet finished, earliest first.
    sieving: VecDeque<Range>,
    /// Where the last range given ends.
    through: u64,
    /// The earliest range's result, once it has a line.
    file: Option<Counted>,
    /// That result passed its room.
    short: bool,
    lines: u64,
    /// The process's user seconds when the range before said done.
    began: f64,
    /// Why the chain stopped: nothing more is taken or written.
    failed: Option<io::Error>,
}

impl<W: Write> Chain<'_, W> {
    /// The chain stopped by `error`, and the sieve called off.
    fn fail(&mut self, error: io::Error) {
        self.failed.get_or_insert(error);
        self.worker.closed.store(true, Ordering::Release);
    }

    /// The earliest range's result file, made at its first use.
    fn file(&mut self) -> io::Result<&mut Counted> {
        if self.file.is_none() {
            let range = self.sieving.front().expect("a range is being finished");
            let path = self.worker.attempts.out(range.k).join(RESULT);
            self.file = Some(Counted::create(&path, range.room)?);
        }
        Ok(self.file.as_mut().expect("the file was made"))
    }

    /// The earliest range's output made complete and said, or said short.
    fn finish(&mut self) -> io::Result<()> {
        self.file()?;
        let file = self.file.take().expect("the file was made");
        let range = self.sieving.pop_front().expect("a range is being finished");
        let (short, lines) = (
            std::mem::take(&mut self.short),
            std::mem::take(&mut self.lines),
        );
        let began = self.began;
        self.worker.room = range.room;
        if short {
            file.abandon();
            let room = range.room;
            self.worker
                .ended(range.k, Ending::NoSpace { room }, began)?;
        } else {
            let bytes = file.finish()?;
            self.worker.done(range.k, range.job, began, bytes, lines)?;
        }
        self.began = user_seconds();
        Ok(())
    }
}

impl<W: Write> SieveRanges for Chain<'_, W> {
    fn next(&mut self) -> Option<QRange> {
        if self.failed.is_some() {
            return None;
        }
        let range = match self.first.take() {
            Some(range) => range,
            None => match self.worker.range_ahead(self.through, &self.sieving) {
                Ok(range) => range?,
                Err(error) => {
                    self.fail(error);
                    return None;
                }
            },
        };
        let (from, through) = (range.a, range.b);
        self.through = through;
        self.sieving.push_back(range);
        Some(QRange { from, through })
    }

    fn line(&mut self, line: &str) -> bool {
        if self.failed.is_some() || self.short {
            return false;
        }
        match self.file().and_then(|file| file.line(line)) {
            Ok(Some(())) => {
                self.lines += 1;
                true
            }
            Ok(None) => {
                self.short = true;
                false
            }
            Err(error) => {
                self.fail(error);
                false
            }
        }
    }

    fn finished(&mut self) {
        if self.failed.is_some() {
            return;
        }
        if let Err(error) = self.finish() {
            self.fail(error);
        }
    }
}

impl<W: Write> Worker<W> {
    /// What is held, then `ready`.
    fn offer(&mut self, held: Vec<(Header, u64)>) -> io::Result<()> {
        for (header, bytes) in held {
            self.say(&Said::Have { header, bytes })?;
        }
        self.say(&Said::Ready)
    }

    fn say(&mut self, said: &Said) -> io::Result<()> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(());
        }
        writeln!(self.out, "{said}")?;
        self.out.flush()
    }

    /// One line acted on; `true` ends the worker.
    fn act(&mut self, say: Say) -> io::Result<bool> {
        match say {
            Say::Stop => return Ok(true),
            Say::Plan(names) => {
                self.plan = self.paths(&names).and_then(|files| self.read_plan(&files));
                self.collector = None;
            }
            Say::Job {
                k,
                job,
                room,
                inputs,
            } => {
                self.room = room;
                match self.paths(&inputs) {
                    Ok(files) => self.job(k, job, &files)?,
                    Err(why) => self.failed(k, user_seconds(), why)?,
                }
            }
            Say::Drop(k) => self.attempts.drop(k)?,
        }
        Ok(false)
    }

    /// The names as paths into the store, each admitted as a name within
    /// it ([`admitted_input`]) and each directory they are in read first:
    /// the coordinator moved them there, on another host.
    fn paths(&self, names: &[String]) -> Result<Vec<PathBuf>, String> {
        let root = &self.settings.store;
        let mut read = BTreeSet::new();
        let mut paths = Vec::with_capacity(names.len());
        for name in names {
            admitted_input(name)?;
            let path = root.join(name);
            let mut directories: Vec<PathBuf> = path
                .ancestors()
                .skip(1)
                .take_while(|ancestor| ancestor.starts_with(root))
                .map(Path::to_path_buf)
                .collect();
            directories.reverse();
            for directory in directories {
                if read.insert(directory.clone()) {
                    // One not there is the input's reader's to report.
                    let _ = volume::refresh(&directory);
                }
            }
            paths.push(path);
        }
        Ok(paths)
    }

    /// The plan from its two files among `files`, or why not: one pair
    /// and one parameters file, a second of either refused rather than the
    /// later taken, and both read as the coordinator reads them
    /// ([`read_plan_files`]).
    fn read_plan(&self, files: &[PathBuf]) -> Result<Plan, String> {
        let (mut pair, mut parameters) = (None, None);
        for path in files {
            let name = path.file_name().unwrap_or_default();
            if name == PAIR {
                if pair.replace(path).is_some() {
                    return Err("the plan names two pairs".to_owned());
                }
            } else if name == PARAMETERS && parameters.replace(path).is_some() {
                return Err("the plan names two parameter files".to_owned());
            }
        }
        match (pair, parameters) {
            (Some(pair), Some(parameters)) => read_plan_files(pair, parameters, &self.settings.n),
            _ => Err("the plan wants a pair and parameters".to_owned()),
        }
    }

    /// The header of attempt `k`'s output.
    fn header(&self, k: Attempt, job: Job, seconds: f64, lines: u64) -> Header {
        Header {
            run: self.settings.run,
            n: self.settings.n.to_string(),
            attempt: k,
            job,
            host: self.settings.host.clone(),
            seconds,
            lines,
        }
    }

    /// An attempt ended without an output.
    fn ended(&mut self, k: Attempt, ending: Ending, began: f64) -> io::Result<()> {
        self.attempts.drop(k)?;
        self.say(&Said::Ended {
            k,
            seconds: user_seconds() - began,
            ending,
        })
    }

    fn failed(&mut self, k: Attempt, began: f64, why: impl Into<String>) -> io::Result<()> {
        let why = why.into();
        self.ended(k, Ending::Failed { why }, began)
    }

    /// The options the library takes for the plan held, under this
    /// worker's memory ledger, against which the gather's stages are
    /// admitted.
    fn options(
        &self,
        k: Attempt,
        relation_files: Vec<PathBuf>,
    ) -> Result<NumberFieldSieveOptions, String> {
        let plan = self.plan.as_ref().map_err(String::clone)?;
        // The run's identity folded to a word, its low half with its high,
        // and the attempt's number added: the same attempt of the same run
        // samples a harvest as it did, and two attempts of one run have
        // different seeds. Two runs can share a seed; nothing asks that
        // they do not.
        let RunId(run) = self.settings.run;
        let forecast_seed = Some(((run as u64) ^ ((run >> u64::BITS) as u64)).wrapping_add(k));
        Ok(NumberFieldSieveOptions {
            parallelism: self.settings.parallelism,
            overrides: plan.overrides,
            polynomial: Some(plan.pair.clone()),
            relation_files,
            forecast_seed,
            memory: self.memory.clone(),
            ..NumberFieldSieveOptions::default()
        })
    }

    /// A job over its inputs.
    fn job(&mut self, k: Attempt, job: Job, inputs: &[PathBuf]) -> io::Result<()> {
        let began = user_seconds();
        // The collector lives across consecutive sieve ranges and no longer:
        // its workers' scratch is the sieve's working set, and a gather in
        // this process is admitted against what the machine has left.
        if !matches!(job.kind, Kind::Sieve { .. }) {
            self.collector = None;
        }
        match job.kind {
            Kind::Search { lo, hi } => self.search(k, job, (lo, hi), inputs, began),
            Kind::Price => self.price(k, job, inputs, began),
            Kind::Race => self.race(k, job, inputs, began),
            Kind::Sieve { a, b } => self.sieve(k, job, a, b, began),
            Kind::Forecast { .. } => self.forecast(k, inputs, began),
            Kind::Gather => self.gather(k, job, inputs, began),
            Kind::Lane { lane, of } => self.lane(k, inputs, lane as usize, of as usize, began),
            Kind::Sequence { slice, terms } => {
                // The matrix, and the sequence to go on from where one is
                // given beside it.
                let extends = inputs.len() > 1;
                self.solve_stage(k, job, inputs, began, |out, workers, room, memory| {
                    sequence(
                        out,
                        slice as usize,
                        terms as usize,
                        workers,
                        extends,
                        room,
                        memory,
                    )
                    .map(|()| Generating::Settled)
                })
            }
            Kind::Generators { .. } => {
                self.solve_stage(k, job, inputs, began, |out, workers, room, _| {
                    generators(out, workers, room)
                })
            }
            Kind::Solution { slice } => {
                self.solve_stage(k, job, inputs, began, |out, workers, room, _| {
                    solution(out, slice as usize, workers, room).map(|()| Generating::Settled)
                })
            }
            Kind::Batch => self.solve_stage(k, job, inputs, began, |out, workers, room, _| {
                batch(out, workers, room).map(|()| Generating::Settled)
            }),
        }
    }

    /// `[a, b)` sieved with the collector kept across ranges, and after it
    /// the ranges the coordinator has said meanwhile, each written and said
    /// done as its last special `q` is sieved while the threads are in the
    /// next ([`Collector::collect_shares`]). A range's seconds are the
    /// process's from the range before it said done to its own: the ranges
    /// overlap, and their seconds still sum to what the process spent.
    fn sieve(&mut self, k: Attempt, job: Job, a: u64, b: u64, began: f64) -> io::Result<()> {
        if self.collector.is_none() {
            let options = match self.options(k, Vec::new()) {
                Ok(options) => options,
                Err(why) => return self.failed(k, began, why),
            };
            self.collector = match Collector::new(&self.settings.n, &options) {
                Ok(collector) => Some(collector),
                Err(why) => return self.failed(k, began, why),
            };
        }
        let Some(mut collector) = self.collector.take() else {
            return self.failed(k, began, "no collector");
        };
        let closed = Arc::clone(&self.closed);
        let room = self.room;
        let mut chain = Chain {
            worker: self,
            first: Some(Range { k, job, a, b, room }),
            sieving: VecDeque::new(),
            through: a,
            file: None,
            short: false,
            lines: 0,
            began,
            failed: None,
        };
        collector.collect_shares(&mut chain, &Watch(&closed));
        let failed = chain.failed;
        self.collector = Some(collector);
        if let Some(error) = failed {
            return Err(error);
        }
        Ok(())
    }

    /// A sieve range the coordinator has said after the job in hand, at or
    /// above `through`, taken from the queue: with every `drop` before it
    /// acted on, unless it is of a range in `sieving`, whose output is
    /// still to come. Any other line is kept for when the job returns, and
    /// nothing is read past it.
    fn range_ahead(
        &mut self,
        through: u64,
        sieving: &VecDeque<Range>,
    ) -> io::Result<Option<Range>> {
        while self.pending.is_none() {
            let Ok(line) = self.incoming.try_recv() else {
                break;
            };
            match request(&line?)? {
                Say::Drop(k) if sieving.iter().all(|range| range.k != k) => {
                    self.attempts.drop(k)?
                }
                Say::Job {
                    k,
                    job,
                    room,
                    inputs,
                } => match job.kind {
                    Kind::Sieve { a, b } if a >= through => {
                        return Ok(Some(Range { k, job, a, b, room }));
                    }
                    _ => {
                        self.pending = Some(Say::Job {
                            k,
                            job,
                            room,
                            inputs,
                        });
                    }
                },
                other => self.pending = Some(other),
            }
        }
        Ok(None)
    }

    /// The ask's forecast over the result files, read in place.
    fn forecast(&mut self, k: Attempt, results: &[PathBuf], began: f64) -> io::Result<()> {
        let options = match self.options(k, results.to_vec()) {
            Ok(options) => options,
            Err(why) => return self.failed(k, began, why),
        };
        let Some(forecast) =
            number_field_sieve_forecast(&self.settings.n, &options, &Watch(&self.closed))
        else {
            return self.failed(
                k,
                began,
                "the harvest could not be read, or the pair does not hold",
            );
        };
        if !forecast.forecast.is_finite() {
            return self.failed(k, began, "the harvest has no finite relation forecast");
        }
        self.say(&Said::Ended {
            k,
            seconds: user_seconds() - began,
            ending: Ending::Forecast {
                seen: forecast.relations as u64,
                found: forecast.distinct as u64,
                needed: forecast.forecast as u64,
            },
        })
    }

    /// One stage of the solve in the attempt's directory, within the
    /// attempt's room. Its inputs are linked in, read in place and unlinked
    /// again, so the output is what the stage wrote. The stage takes every
    /// byte from the room before writing it, and one that would pass the
    /// room ends `no-space` with nothing written past it.
    fn solve_stage(
        &mut self,
        k: Attempt,
        job: Job,
        inputs: &[PathBuf],
        began: f64,
        stage: impl FnOnce(&Path, usize, u64, Option<&Arc<Memory>>) -> Result<Generating, Stopped>,
    ) -> io::Result<()> {
        let out = self.attempts.out(k);
        std::fs::create_dir_all(&out)?;
        if let Err(why) = link_inputs(inputs, &out) {
            return self.failed(k, began, why);
        }
        let outcome = stage(
            &out,
            self.settings.parallelism.count(),
            self.room,
            self.memory.as_ref(),
        );
        unlink_inputs(&out)?;
        match outcome {
            Ok(Generating::Settled) => {
                let bytes = self.attempts.bytes(k)?;
                self.done(k, job, began, bytes, 0)
            }
            Ok(Generating::WantsTerms(terms)) => {
                let bytes = self.attempts.bytes(k)?;
                self.wants_more(k, job, began, bytes, terms)
            }
            Err(Stopped::NoSpace) => {
                let room = self.room;
                self.ended(k, Ending::NoSpace { room }, began)
            }
            Err(Stopped::Failed(why)) => self.failed(k, began, why),
        }
    }

    /// One slice of the search for the pair, over a block of special
    /// primes: its finalists, a file each, and what it made as a sample.
    /// The block is the first of the whole search where no pricing is
    /// given, the same for every slice, and else the one the pricing
    /// given asks for.
    fn search(
        &mut self,
        k: Attempt,
        job: Job,
        (lo, hi): (u64, u64),
        inputs: &[PathBuf],
        began: f64,
    ) -> io::Result<()> {
        let mut settings = vec![
            format!("search-leading-min={lo}"),
            // `[lo, hi)`: the next slice starts at `hi`.
            format!("search-leading-max={}", hi.saturating_sub(1)),
        ];
        if let Some(asked) = inputs.first() {
            let block = std::fs::read_to_string(asked.join(MORE))
                .ok()
                .and_then(|text| block_of(&text));
            let Some((first, count)) = block else {
                return self.failed(
                    k,
                    began,
                    format!("`{}` names no block of special primes", asked.display()),
                );
            };
            settings.push(format!("search-special-first={first}"));
            settings.push(format!("search-special-primes={count}"));
        } else {
            let count = number_field_sieve_first_block(&self.settings.n);
            settings.push(format!("search-special-primes={count}"));
        }
        let mut overrides = SieveOverrides::default();
        for setting in &settings {
            apply_override(&mut overrides, setting);
        }
        let (finalists, pool) = match number_field_sieve_search(
            &self.settings.n,
            &NumberFieldSieveOptions {
                parallelism: self.settings.parallelism,
                overrides,
                ..NumberFieldSieveOptions::default()
            },
            &Watch(&self.closed),
        ) {
            Ok(found) => found,
            Err(why) => return self.failed(k, began, why),
        };
        let pool = SearchPool {
            seconds: user_seconds() - began,
            ..pool
        }
        .to_text();
        // The finalists' text whole before any of it is written: a slice
        // whose output would pass the room writes none of it.
        let texts: Vec<String> = finalists
            .iter()
            .map(|pair| pair.to_cado(&self.settings.n))
            .collect();
        let bytes = texts.iter().map(|text| text.len() as u64).sum::<u64>() + pool.len() as u64;
        if bytes > self.room {
            let room = self.room;
            return self.ended(k, Ending::NoSpace { room }, began);
        }
        let out = self.attempts.out(k);
        std::fs::create_dir_all(&out)?;
        for (index, text) in texts.iter().enumerate() {
            std::fs::write(out.join(format!("{}{FINALIST}", index + 1)), text)?;
        }
        std::fs::write(out.join(POOL), &pool)?;
        self.done(k, job, began, bytes, finalists.len() as u64)
    }

    /// Every finalist of the slices among `inputs`, each a file of a
    /// slice's directory; one that cannot be read or is not a pair is the
    /// error, since a slice silently lost would be searched again.
    fn finalists_of(&self, inputs: &[PathBuf]) -> Result<Vec<PolynomialPair>, String> {
        let mut candidates = Vec::new();
        for slice in inputs {
            // A slice that is not there is an input lost, not a slice that
            // found nothing: that one is a directory with no finalist in it.
            let mut files = std::fs::read_dir(slice)
                .and_then(|entries| {
                    entries
                        .map(|entry| entry.map(|entry| entry.path()))
                        .collect::<io::Result<Vec<PathBuf>>>()
                })
                .map_err(|error| format!("`{}` could not be read: {error}", slice.display()))?;
            files.retain(|path| path.to_string_lossy().ends_with(FINALIST));
            files.sort();
            for path in files {
                let pair = std::fs::read_to_string(&path)
                    .map_err(|error| error.to_string())
                    .and_then(|text| {
                        PolynomialPair::parse_cado(&text, &self.settings.n)
                            .map_err(|error| error.to_string())
                    })
                    .map_err(|why| format!("`{}` is not a finalist: {why}", path.display()))?;
                candidates.push(pair);
            }
        }
        Ok(candidates)
    }

    /// The search priced over the slices so far ([`SearchPool::priced`]).
    /// The slices' pools are taken as one, against the sieve in seconds
    /// of CPU, projected for the best of the slices' finalists by `E′`;
    /// the projection an earlier pricing among `inputs` kept is taken
    /// before a new one is made. The output is the projection kept
    /// and the block of special primes asked for, each where there is
    /// one; the lines reported are the block's count, none once no block
    /// is expected to save what it costs.
    fn price(&mut self, k: Attempt, job: Job, inputs: &[PathBuf], began: f64) -> io::Result<()> {
        let mut pools = Vec::new();
        let mut kept = None;
        for input in inputs {
            match std::fs::read_to_string(input.join(POOL)) {
                Ok(text) => {
                    let Some(pool) = SearchPool::from_text(&text) else {
                        return self.failed(
                            k,
                            began,
                            format!("`{}` holds no pool", input.join(POOL).display()),
                        );
                    };
                    pools.push(pool);
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => {
                    return self.failed(
                        k,
                        began,
                        format!("`{}`: {error}", input.join(POOL).display()),
                    )
                }
            }
            match std::fs::read_to_string(input.join(PROJECTION)) {
                Ok(text) => {
                    let Some(projection) = projection_of(&text) else {
                        return self.failed(
                            k,
                            began,
                            format!("`{}` holds no projection", input.join(PROJECTION).display()),
                        );
                    };
                    kept = Some(projection);
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => {
                    return self.failed(
                        k,
                        began,
                        format!("`{}`: {error}", input.join(PROJECTION).display()),
                    )
                }
            }
        }
        let pool = SearchPool::merged(pools);
        let mut unread = None;
        let priced = pool.priced(kept, || {
            let candidates = self
                .finalists_of(inputs)
                .map_err(|why| unread = Some(why))
                .ok()?;
            number_field_sieve_sieve_seconds(
                &self.settings.n,
                &NumberFieldSieveOptions {
                    parallelism: self.settings.parallelism,
                    candidates,
                    ..NumberFieldSieveOptions::default()
                },
                &Watch(&self.closed),
            )
        });
        if let Some(why) = unread {
            return self.failed(k, began, why);
        }
        // No block past the special primes the search can take.
        let room =
            number_field_sieve_special_primes(&self.settings.n).saturating_sub(pool.specials);
        let more = match priced.next.within(room) {
            SearchNext::Block(count) => Some((pool.specials, count)),
            SearchNext::Enough => None,
        };
        let projection = priced
            .kept
            .map_or_else(String::new, |(run, at)| format!("{run:e} {at:e}\n"));
        let block = more.map_or_else(String::new, |(first, count)| format!("{first} {count}\n"));
        let bytes = (projection.len() + block.len()) as u64;
        if bytes > self.room {
            let room = self.room;
            return self.ended(k, Ending::NoSpace { room }, began);
        }
        let out = self.attempts.out(k);
        std::fs::create_dir_all(&out)?;
        if priced.kept.is_some() {
            std::fs::write(out.join(PROJECTION), &projection)?;
        }
        if more.is_some() {
            std::fs::write(out.join(MORE), &block)?;
        }
        self.done(
            k,
            job,
            began,
            bytes,
            more.map_or(0, |(_, count)| count as u64),
        )
    }

    /// The race over every slice's finalists: the plan, its pair and its
    /// parameters.
    fn race(&mut self, k: Attempt, job: Job, inputs: &[PathBuf], began: f64) -> io::Result<()> {
        let candidates = match self.finalists_of(inputs) {
            Ok(candidates) => candidates,
            Err(why) => return self.failed(k, began, why),
        };
        let plan = number_field_sieve_plan(
            &self.settings.n,
            &NumberFieldSieveOptions {
                parallelism: self.settings.parallelism,
                candidates,
                ..NumberFieldSieveOptions::default()
            },
            &Watch(&self.closed),
        );
        let Some(plan) = plan else {
            return self.failed(k, began, "no pair worth sieving");
        };
        let pair = plan.pair.to_cado(&self.settings.n);
        let parameters = format!("{}\n", plan_settings(&plan).join("\n"));
        let bytes = (pair.len() + parameters.len()) as u64;
        if bytes > self.room {
            let room = self.room;
            return self.ended(k, Ending::NoSpace { room }, began);
        }
        let out = self.attempts.out(k);
        std::fs::create_dir_all(&out)?;
        std::fs::write(out.join(PAIR), &pair)?;
        std::fs::write(out.join(PARAMETERS), &parameters)?;
        self.done(k, job, began, bytes, 0)
    }

    /// The relations read in place, and the matrix handed to the stages or
    /// the batch of dependencies left in the attempt's directory.
    fn gather(&mut self, k: Attempt, job: Job, inputs: &[PathBuf], began: f64) -> io::Result<()> {
        let options = match self.options(k, inputs.to_vec()) {
            Ok(options) => options,
            Err(why) => return self.failed(k, began, why),
        };
        let options = NumberFieldSieveOptions {
            gather_only: true,
            ..options
        };
        let out = self.attempts.out(k);
        std::fs::create_dir_all(&out)?;
        match gather(
            &self.settings.n,
            &out,
            &options,
            self.settings.slices,
            self.room,
        ) {
            Ok(Gathered::Matrix) => {
                let bytes = self.attempts.bytes(k)?;
                self.done(k, job, began, bytes, 0)
            }
            Ok(Gathered::Dependencies { count }) => {
                let bytes = self.attempts.bytes(k)?;
                // A gather's nonzero count identifies a completed dependency
                // batch in its header and journal, including under Wiedemann.
                self.done(k, job, began, bytes, count)
            }
            Ok(Gathered::Short { rows, columns }) => {
                self.ended(k, Ending::Shortfall { rows, columns }, began)
            }
            Ok(Gathered::Nothing) => self.ended(k, Ending::NotEnough, began),
            Err(Stopped::NoSpace) => {
                let room = self.room;
                self.ended(k, Ending::NoSpace { room }, began)
            }
            Err(Stopped::Failed(why)) => self.failed(k, began, why),
        }
    }

    /// The square roots of lane `lane` of the batch given: the split as
    /// the answer, a run's whole result. Taking its parts on to primes is
    /// `factor.rs`'s.
    fn lane(
        &mut self,
        k: Attempt,
        inputs: &[PathBuf],
        lane: usize,
        of: usize,
        began: f64,
    ) -> io::Result<()> {
        let options = match self.options(k, Vec::new()) {
            Ok(options) => options,
            Err(why) => return self.failed(k, began, why),
        };
        let out = self.attempts.out(k);
        std::fs::create_dir_all(&out)?;
        if let Err(why) = link_inputs(inputs, &out) {
            return self.failed(k, began, why);
        }
        let dependencies = match lane_dependencies(&out, lane, of) {
            Ok(dependencies) => dependencies,
            Err(why) => return self.failed(k, began, why),
        };
        let n = &self.settings.n;
        let options = NumberFieldSieveOptions {
            roots_only: true,
            dependencies,
            ..options
        };
        let Some(divisor) = number_field_sieve_with(n, &options, &Watch(&self.closed)).divisor
        else {
            return self.ended(k, Ending::NotEnough, began);
        };
        let mut parts = [n.div_rem(&divisor).0, divisor];
        parts.sort();
        let line = answer_line(n, &parts);
        let seconds = user_seconds() - began;
        self.say(&Said::Answer { k, line, seconds })
    }

    /// Attempt `k`'s output complete and reported.
    fn done(&mut self, k: Attempt, job: Job, began: f64, bytes: u64, lines: u64) -> io::Result<()> {
        let Some(seconds) = self.complete(k, job, began, bytes, lines)? else {
            return Ok(());
        };
        self.say(&Said::Done {
            k,
            bytes,
            seconds,
            lines,
        })
    }

    /// The generators of attempt `k` want `terms`: their iteration complete
    /// and reported as such.
    fn wants_more(
        &mut self,
        k: Attempt,
        job: Job,
        began: f64,
        bytes: u64,
        terms: u64,
    ) -> io::Result<()> {
        let Some(seconds) = self.complete(k, job, began, bytes, terms)? else {
            return Ok(());
        };
        self.say(&Said::WantsMore {
            k,
            bytes,
            seconds,
            terms,
        })
    }

    /// Attempt `k`'s output made complete under its header: its seconds, or
    /// `None` where it passes the room, ended `no-space` instead. Nothing is
    /// completed once the pipe has ended: a job called off left a part,
    /// and a job run to its end has no one to tell; either is dropped.
    ///
    /// # Errors
    ///
    /// The attempt could not be removed or completed.
    fn complete(
        &mut self,
        k: Attempt,
        job: Job,
        began: f64,
        bytes: u64,
        lines: u64,
    ) -> io::Result<Option<f64>> {
        if self.closed.load(Ordering::Acquire) {
            self.attempts.drop(k)?;
            return Ok(None);
        }
        if bytes > self.room {
            let room = self.room;
            self.ended(k, Ending::NoSpace { room }, began)?;
            return Ok(None);
        }
        let header = self.header(k, job, user_seconds() - began, lines);
        self.attempts.complete(&header)?;
        Ok(Some(header.seconds))
    }
}

/// The projection a pricing's `projection` keeps: the run in seconds and
/// the best `E` it was made at, two positive numbers on a line and nothing
/// else.
fn projection_of(text: &str) -> Option<(f64, f64)> {
    let mut words = text.trim_end_matches('\n').split(' ');
    let mut number = || {
        let value: f64 = words.next()?.parse().ok()?;
        (value.is_finite() && value > 0.0).then_some(value)
    };
    let projection = (number()?, number()?);
    words.next().is_none().then_some(projection)
}

/// The block of special primes a pricing's `more` names: how many are
/// passed over and how many taken, two numbers on a line and nothing else.
fn block_of(text: &str) -> Option<(usize, usize)> {
    let mut words = text.trim_end_matches('\n').split(' ');
    let block = (words.next()?.parse().ok()?, words.next()?.parse().ok()?);
    words.next().is_none().then_some(block)
}

/// The files of `inputs`, each a directory of them or one, linked into an
/// attempt's directory, so that the attempt reads them where they are and
/// removes nothing of them. A later input's name displaces an earlier's. An
/// input declared and not there is refused before anything is computed.
fn link_inputs(inputs: &[PathBuf], out: &Path) -> Result<(), String> {
    let link = |input: &Path| -> io::Result<()> {
        let entries: Vec<PathBuf> = if std::fs::metadata(input)?.is_dir() {
            std::fs::read_dir(input)?
                .map(|entry| entry.map(|entry| entry.path()))
                .collect::<io::Result<_>>()?
        } else {
            vec![input.to_path_buf()]
        };
        for entry in entries {
            let target = out.join(entry.file_name().unwrap_or_default());
            let _ = std::fs::remove_file(&target);
            std::os::unix::fs::symlink(&entry, &target)?;
        }
        Ok(())
    };
    inputs.iter().try_for_each(|input| {
        link(input).map_err(|error| format!("input `{}`: {error}", input.display()))
    })
}

/// Whether `name` is an input's name within the store: a relative path of
/// normal components, so that it names something under the run's directory
/// and nothing beside or above it.
///
/// # Errors
///
/// Why the name is not one.
fn admitted_input(name: &str) -> Result<(), String> {
    use std::path::Component;
    let path = Path::new(name);
    if name.is_empty()
        || !path
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
    {
        return Err(format!(
            "input `{name}` is not a name within the run's directory"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod admission {
    #[test]
    fn an_input_is_a_name_within_the_store() {
        for good in ["outputs/3/out.rel", "outputs/0", "a"] {
            assert!(super::admitted_input(good).is_ok(), "`{good}` refused");
        }
        for bad in [
            "",
            "/etc/passwd",
            "../journal",
            "outputs/../lock",
            "./outputs/1",
        ] {
            assert!(super::admitted_input(bad).is_err(), "`{bad}` admitted");
        }
    }
}

/// The links an attempt's directory still holds removed.
fn unlink_inputs(out: &Path) -> io::Result<()> {
    for entry in std::fs::read_dir(out)? {
        let path = entry?.path();
        if path.is_symlink() {
            std::fs::remove_file(path)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
