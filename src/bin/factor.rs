//! `factor` — print the prime factorization of each argument.
//!
//! Output follows coreutils' `factor`: `n: p q r`, one line per input, with
//! repeated factors repeated. `-e` collapses them into exponent form, `-t`
//! reports the elapsed time per input, `-v` exposes method selection, and
//! `-p` reports sieve milestones while a long run is still going. `--work`
//! keeps a number field sieve's work in a directory and starts from what is
//! there.

use std::io::{self, BufRead, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use factoring::algorithms::number_field_sieve::{
    NumberFieldSieveOptions, PolynomialPair, QRange, SieveOverrides,
};
use factoring::progress::{Algorithm, Milestone, Observer};
use factoring::run::plan::{apply_override, plan_settings};
use factoring::run::protocol::Solver;
use factoring::{
    factor_run_with, factor_run_with_rng, number_field_sieve_finalists, number_field_sieve_plan,
    number_field_sieve_with, rng, Collector, FactorAttempt, FactorAttemptOutcome,
    FactorAttemptReason, FactorMethod, FactorOptions, Parallelism, RunOptions,
};
use rump::BigUint;

const USAGE: &str = "\
usage: factor [options] [number ...]

Prints the prime factorization of each number. With no numbers, reads them
from standard input, whitespace separated. Numbers are decimal and unsigned;
underscores may be used as digit separators.

The program chooses the method, and the solver, from the number and the
hosts; the options below force them. With --host the number field sieve runs
across the hosts named and this one, in the current directory, which must be at
the same path on all of them, on a shared file system; other hosts' workers
run at the lowest priority.

options:
  --host HOST       a host to run on; give it once for each
  --resume          take up a run that crashed in this directory, from what
                    it had; a run stopped with `factor run stop` is over,
                    its journal kept, and does not come back
  --memory BYTES    the memory allowance of every worker, against which a
                    stage's stated peak is admitted before its work; by
                    default each worker takes the memory its system reports
                    available when it starts
  --ssh CMD         ssh and its options, split on whitespace with no
                    quoting: an option with a space in it goes in ssh's own
                    configuration. Default ssh
  --factor CMD      the factor command on other hosts, default this binary's
                    path under nice -n 19
  --gnfs, --qs      force the number field or the quadratic sieve, as -m
                    does
  --lanczos         solve the matrix by block Lanczos
  --wiedemann       solve the matrix by block Wiedemann, a slice a host,
                    eight at the most
  --keep            keep the relations and the rest of the run after the
                    answer; they are removed by default
  --abandon HOST    going on with a run without a host: what it finished is
                    taken from the run's directory, and the rest done again
                    elsewhere
  -e, --exponents   collapse repeated factors into p^k form
  -t, --time        report elapsed time for each factorization
  -v, --trace       report every method selection and outcome on stderr
  -p, --progress    report sieve milestones and run phases on stderr, with
                    elapsed time; a saved answer is identified as kept.
                    Batch reports are limited to one per second
  -s, --seed SEED   seed the rho search (decimal; the default is fixed, so a
                    run draws the same polynomials, though a parallel search
                    need not take the same path through them)
  -r, --random      seed from the operating system instead, for an
                    independent retry of a composite a fixed seed could not
                    split; runs are then not reproducible
  -m, --method M    complete-factorization policy: \"auto\", \"rho\", \"qs\",
                    or \"nfs\" (\"gnfs\" says the same); --m M as well. Forced
                    methods still run universal preprocessing and recurse,
                    but never fall through to another method.
  --set K=V         override one number-field-sieve parameter, repeatable;
                    K is rational-bound, algebraic-bound, region, rows,
                    q-lower, algebraic-cap, rational-cap,
                    pair-bits (leftover product past one cap, both sides),
                    or the polynomial search's search-leading-min,
                    search-leading-max, search-leading-step, search-keep,
                    search-root-optimize, search-prime-bound,
                    search-special-primes, search-special-first (where the
                    block of special primes begins) and search-degree (3 or
                    more); a search given its special primes, search-keep
                    or search-root-optimize is made as given and is not
                    priced against the run;
                    tolerance (bits of slack under
                    the sieve bars), floor (primes below it are not
                    sieved), merge-bound (the column weight up to which
                    filtering plans an elimination; fill decides whether),
                    roots (square roots taken at once, sharing the
                    workers) and solver (lanczos or wiedemann for the
                    matrix, in place of Lanczos wherever the host's
                    memory holds it).
                    For measurement: the size schedule is a prior, and a
                    parameter study cannot be run by rebuilding per candidate
  --poly FILE       run the number field sieve on the polynomial pair in
                    FILE (CADO-NFS polynomial format: c0..cd, Y0, Y1, skew)
                    instead of selecting one; the file's n, if named, must
                    be the input. For measuring the sieve on another
                    implementation's pair; applies to -m nfs
  --plan FILE       choose the polynomial pair and the sieve parameters, write
                    the pair to FILE and print the parameters as further
                    options, instead of factoring: what every share of a
                    distributed collection must be given, chosen once.
                    Applies to -m nfs
  --finalists DIR   search for the polynomial pair and write the finalists
                    to DIR, one CADO-format file each, without racing them
                    or planning: one machine's slice of a search split
                    across machines (search-leading-min and -max name the
                    slice). Prints how many were written. Applies to -m nfs
  --candidate FILE  a pair to race in place of searching, repeatable: the
                    slices' finalists, raced once by the machine that plans
                    (--plan) or samples (--sample-q); a run searches for
                    itself. They are raced best first by E′, for as long as
                    one more is worth its round. Applies to -m nfs
  --collect A:B F   sieve the special q in [A, B) and write their relations
                    to F, instead of factoring: one machine's share of a
                    collection. Wants --poly, and every share must be given
                    the same --poly and the same --set parameters, or the
                    shares will not describe one matrix. Applies to -m nfs
  --collect-stream  as --collect, for each `A:B F` line read on standard
                    input in turn, answering each on standard output; the
                    sieve is built once for them all
  --work DIR        keep the run in DIR, not the current directory; DIR must
                    be the same path on every host. A run that crashed is
                    taken up again with --resume in the same directory, from
                    what it had, and its answer is kept there. One directory
                    holds one run, and a number with a second number field
                    sieve keeps it in a directory below. Applies to -m nfs,
                    factoring: not with --plan, --finalists, --candidate,
                    --collect or --sample-q
  --sample-q N      number-field-sieve sample mode: sieve at most N special
                    q in one attempt and stop, so a bounded slice's yield
                    can be read from the --progress trace; for parameter
                    measurement, not factoring
  -j, --workers N   a positive ceiling on threads the sieve may use;
                    by default each sieve applies its measured input-size
                    profile to the reported core count. An explicit value
                    bypasses that profile, but never exceeds reported cores.
                    Applies to QS and NFS; rho is single-threaded.
  -h, --help        print this message

Exits non-zero if any input could not be parsed or fully factored; a
cofactor the selected policy failed to split is printed as <composite N>.
";

/// Where the rho search draws its polynomials from.
#[derive(Clone, Copy)]
enum Seeding {
    /// The library's fixed seed: the same input factors the same way every
    /// run.
    Default,
    /// A fixed word chosen here: reproducible, and a different search.
    Fixed(u64),
    /// The operating system: independent from run to run.
    Os,
}

/// Command-line settings.
struct Options {
    exponents: bool,
    timing: bool,
    trace: bool,
    progress: bool,
    seeding: Seeding,
    method: FactorMethod,
    parallelism: Parallelism,
    overrides: SieveOverrides,
    /// What is done with each number.
    mode: Mode,
    /// The text of a `--poly` file; parsed against each input's `n`.
    polynomial: Option<String>,
    /// The texts of the `--candidate` files, repeatable: pairs to race in
    /// place of searching, parsed against each input's `n`.
    candidates: Vec<String>,
    /// `--work DIR`: the run's directory, in place of the current one.
    work: Option<String>,
    /// `--host`, `--ssh`, `--factor`, `--keep`, `--resume`, `--memory`,
    /// `--abandon`, `--lanczos`, `--wiedemann`: where and how the run
    /// protocol runs.
    run: RunOptions,
}

/// What is done with each number: one thing, named by at most one of
/// `--finalists`, `--plan`, `--collect`, `--collect-stream` and
/// `--sample-q`, and factoring where none is given.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Mode {
    /// Factored, and the factorization printed.
    Factor,
    /// `--finalists DIR`: the pair searched for and the finalists written
    /// to DIR, one file each, without racing them: one machine's slice of
    /// a search split across machines.
    Finalists(String),
    /// `--plan FILE`: the pair and the parameters chosen, the pair written
    /// to FILE and the parameters printed.
    Plan(String),
    /// `--collect from:through out`: that share of the special `q` sieved
    /// and its relations written to `out`.
    Collect {
        from: u64,
        through: u64,
        out: String,
    },
    /// `--collect-stream`: a share for each `from:through out` line on
    /// standard input.
    CollectStream,
    /// `--sample-q N`: at most N special `q` sieved in one attempt and a
    /// summary line printed, for measurement.
    Sample(usize),
}

/// What the command line asked for: the options and the inputs.
struct Parsed {
    options: Options,
    inputs: Vec<String>,
}

/// The options and the inputs on the command line, `None` for `--help`,
/// or why they were refused: an option that is not one, one without its
/// value, two modes, or an option the mode or the method would not use
/// ([`admitted`]).
fn parse(mut arguments: impl Iterator<Item = String>) -> Result<Option<Parsed>, String> {
    let mut options = Options {
        exponents: false,
        timing: false,
        trace: false,
        progress: false,
        seeding: Seeding::Default,
        method: FactorMethod::Auto,
        parallelism: Parallelism::Available,
        overrides: SieveOverrides::default(),
        mode: Mode::Factor,
        polynomial: None,
        candidates: Vec::new(),
        work: None,
        run: RunOptions::default(),
    };
    let mut inputs: Vec<String> = Vec::new();
    let mut workers_explicit = false;
    // The modes named, with their flags: more than one is refused below.
    let mut modes: Vec<(&str, Mode)> = Vec::new();
    while let Some(argument) = arguments.next() {
        let words = &mut arguments;
        let flag = argument.as_str();
        match flag {
            "-h" | "--help" => return Ok(None),
            "-e" | "--exponents" => options.exponents = true,
            "-t" | "--time" => options.timing = true,
            "-v" | "--trace" => options.trace = true,
            "-p" | "--progress" => options.progress = true,
            "--set" => {
                let setting = value(words, flag, "KEY=VALUE")?;
                if !apply_override(&mut options.overrides, &setting) {
                    return Err(format!("--set could not read `{setting}`"));
                }
            }
            "--work" => options.work = Some(value(words, flag, "a directory")?),
            "--plan" => modes.push(("--plan", Mode::Plan(value(words, flag, "a file")?))),
            "--finalists" => modes.push((
                "--finalists",
                Mode::Finalists(value(words, flag, "a directory")?),
            )),
            "--candidate" => options.candidates.push(file(words, flag)?),
            "--collect" => {
                let range = value(words, flag, "from:through and a file")?;
                let out = value(words, flag, "from:through and a file")?;
                let (from, through) = q_range(&range)
                    .ok_or("--collect wants `from:through` with from below through")?;
                modes.push(("--collect", Mode::Collect { from, through, out }));
            }
            "--collect-stream" => modes.push(("--collect-stream", Mode::CollectStream)),
            "--host" => options.run.hosts.push(value(words, flag, "a host")?),
            "--ssh" => {
                let command = value(words, flag, "a command")?;
                options.run.ssh = command.split_whitespace().map(str::to_owned).collect();
            }
            "--factor" => options.run.factor = value(words, flag, "a command")?,
            "--keep" => options.run.keep = true,
            "--resume" => options.run.resume = true,
            "--memory" => options.run.memory = Some(number(words, flag)?),
            "--abandon" => options.run.abandon.push(value(words, flag, "a host")?),
            "--lanczos" => options.run.solver = Some(Solver::Lanczos),
            "--wiedemann" => options.run.solver = Some(Solver::Wiedemann { slices: 0 }),
            "--gnfs" => options.method = FactorMethod::NumberFieldSieve,
            "--qs" => options.method = FactorMethod::QuadraticSieve,
            "--poly" => options.polynomial = Some(file(words, flag)?),
            "--sample-q" => {
                let cap: usize = number(words, flag)?;
                if cap == 0 {
                    return Err("--sample-q wants a positive integer".to_owned());
                }
                modes.push(("--sample-q", Mode::Sample(cap)));
            }
            "-r" | "--random" => options.seeding = Seeding::Os,
            "-m" | "--m" | "--method" => {
                let method = value(words, flag, "auto, rho, qs, nfs or gnfs")?;
                options.method =
                    parse_method(&method).ok_or("--method wants auto, rho, qs, nfs or gnfs")?;
            }
            // A ceiling on threads, not a count to create.
            "-j" | "--workers" => {
                let count = NonZeroUsize::new(number(words, flag)?)
                    .ok_or("--workers wants a positive integer")?;
                options.parallelism = Parallelism::Fixed(count);
                workers_explicit = true;
            }
            "-s" | "--seed" => options.seeding = Seeding::Fixed(number(words, flag)?),
            other if other.starts_with('-') && other.len() > 1 => {
                return Err(format!("unknown option `{other}`\n\n{}", USAGE));
            }
            other => inputs.push(other.to_string()),
        }
    }
    if let [(first, _), (second, _), ..] = modes.as_slice() {
        return Err(format!(
            "{first} and {second} each say what to do with a number; give one"
        ));
    }
    if let Some((_, mode)) = modes.pop() {
        options.mode = mode;
    }
    admitted(&options, workers_explicit)?;
    Ok(Some(Parsed { options, inputs }))
}

/// Why the options would not all be used, or nothing: every mode but
/// factoring is the number field sieve's; `--candidate` is raced by
/// `--plan` and `--sample-q`, a run searching for itself; `--poly` is
/// what `--collect` sieves and what `--finalists` would search past;
/// `--work` is a factoring run's; `--seed` and `--random` are rho's, and
/// `--workers` the sieves'.
fn admitted(options: &Options, workers_explicit: bool) -> Result<(), String> {
    let nfs = options.method == FactorMethod::NumberFieldSieve;
    let flag = match &options.mode {
        Mode::Factor => None,
        Mode::Finalists(_) => Some("--finalists"),
        Mode::Plan(_) => Some("--plan"),
        Mode::Collect { .. } => Some("--collect"),
        Mode::CollectStream => Some("--collect-stream"),
        Mode::Sample(_) => Some("--sample-q"),
    };
    if let Some(flag) = flag.filter(|_| !nfs) {
        return Err(format!("{flag} applies only to -m nfs"));
    }
    if options.polynomial.is_some() && !nfs {
        return Err("--poly applies only to -m nfs".to_owned());
    }
    if !options.candidates.is_empty() && !matches!(options.mode, Mode::Plan(_) | Mode::Sample(_)) {
        return Err(
            "--candidate applies to --plan and --sample-q: a run searches for itself".to_owned(),
        );
    }
    match options.mode {
        Mode::Collect { .. } | Mode::CollectStream if options.polynomial.is_none() => {
            return Err("--collect wants --poly: every share must sieve the same pair".to_owned());
        }
        Mode::Finalists(_) if options.polynomial.is_some() => {
            return Err("--finalists searches for the pair, and does not take --poly".to_owned());
        }
        _ => {}
    }
    if options.work.is_some() && options.mode != Mode::Factor {
        return Err(
            "--work keeps its own plan, and does not take --plan, --finalists, --collect or --sample-q"
                .to_owned(),
        );
    }
    if matches!(
        options.method,
        FactorMethod::QuadraticSieve | FactorMethod::NumberFieldSieve
    ) && !matches!(options.seeding, Seeding::Default)
    {
        return Err("--seed and --random apply only to auto and rho".to_owned());
    }
    if options.method == FactorMethod::PollardRho && workers_explicit {
        return Err("--workers applies only to auto, qs, and nfs".to_owned());
    }
    Ok(())
}

fn main() -> ExitCode {
    if std::env::args().nth(1).as_deref() == Some("run") {
        return run_command(std::env::args().skip(2).collect());
    }
    let Parsed { options, inputs } = match parse(std::env::args().skip(1)) {
        Ok(Some(parsed)) => parsed,
        Ok(None) => {
            print!("{}", USAGE);
            return ExitCode::SUCCESS;
        }
        Err(why) => {
            eprintln!("factor: {why}");
            return ExitCode::FAILURE;
        }
    };

    let mut failed = false;
    if inputs.is_empty() {
        // No arguments: behave like a filter.
        for line in io::stdin().lock().lines() {
            let line = match line {
                Ok(line) => line,
                Err(error) => {
                    eprintln!("factor: {error}");
                    return ExitCode::FAILURE;
                }
            };
            for word in line.split_whitespace() {
                failed |= !report(word, &options);
            }
        }
    } else {
        for input in &inputs {
            failed |= !report(input, &options);
        }
    }

    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// Factors one input and prints the line. Returns whether it succeeded.
fn report(input: &str, options: &Options) -> bool {
    // Underscores may group digits; they are stripped before parsing.
    let Ok(n) = input.replace('_', "").parse::<BigUint>() else {
        eprintln!("factor: `{input}` is not an unsigned decimal integer");
        return false;
    };
    if n.is_zero() {
        eprintln!("factor: zero has no factorization");
        return false;
    }

    let polynomial = match options.polynomial.as_deref() {
        None => None,
        Some(text) => match PolynomialPair::parse_cado(text, &n) {
            Ok(pair) => Some(pair),
            Err(error) => {
                eprintln!("factor: --poly: {error}");
                return false;
            }
        },
    };

    let mut candidates = Vec::with_capacity(options.candidates.len());
    for text in &options.candidates {
        match PolynomialPair::parse_cado(text, &n) {
            Ok(pair) => candidates.push(pair),
            Err(error) => {
                eprintln!("factor: --candidate: {error}");
                return false;
            }
        }
    }

    let started = Instant::now();
    // A run that cannot go on says why on standard error with or without
    // `-p`; the rest of the milestones only with it.
    let reporter = ProgressReporter::starting_at(started, !options.progress);
    let observer: &dyn Observer = &reporter;

    match &options.mode {
        Mode::Finalists(directory) => finalists_mode(&n, options, directory, observer),
        Mode::Plan(path) => plan_mode(&n, options, polynomial, candidates, path, observer),
        Mode::Collect { from, through, out } => collect_mode(
            &n,
            options,
            polynomial,
            Some((*from, *through, out)),
            observer,
        ),
        Mode::CollectStream => collect_mode(&n, options, polynomial, None, observer),
        Mode::Sample(cap) => sample_mode(&n, options, polynomial, candidates, *cap, observer),
        Mode::Factor => {
            let settings = FactorOptions {
                method: options.method,
                parallelism: options.parallelism,
                sieve_overrides: options.overrides,
                polynomial,
                run: Some({
                    let mut run = options.run.clone();
                    // The number field sieve keeps its run in the directory named
                    // or the current one, resumed where it stopped (RUN-PROTOCOL.md,
                    // section 1).
                    run.directory = options.work.as_ref().map_or_else(
                        || std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
                        PathBuf::from,
                    );
                    run
                }),
            };
            factor_mode(&n, options, &settings, observer)
        }
    }
}

/// One machine's slice of the search: its finalists, a file each in
/// `directory`, for the machine that plans to race with the other slices'
/// through `--candidate`.
fn finalists_mode(
    n: &BigUint,
    options: &Options,
    directory: &str,
    observer: &dyn Observer,
) -> bool {
    let finalists = match number_field_sieve_finalists(
        n,
        &NumberFieldSieveOptions {
            parallelism: options.parallelism,
            overrides: options.overrides,
            ..NumberFieldSieveOptions::default()
        },
        observer,
    ) {
        Ok(finalists) => finalists,
        Err(why) => {
            eprintln!("factor: {why}");
            return false;
        }
    };
    let directory = Path::new(directory);
    if let Err(error) = std::fs::create_dir_all(directory) {
        eprintln!("factor: could not make `{}`: {error}", directory.display());
        return false;
    }
    for (index, pair) in finalists.iter().enumerate() {
        let path = directory.join(format!("{}.poly", index + 1));
        if let Err(error) = std::fs::write(&path, pair.to_cado(n)) {
            eprintln!("factor: could not write `{}`: {error}", path.display());
            return false;
        }
    }
    println!("{} finalists in {}", finalists.len(), directory.display());
    true
}

/// The choices every share of a distributed collection must be given. The
/// pair goes to the file, where `--poly` reads it; the parameters go to
/// standard output, where a shell puts them straight into each share's
/// command.
fn plan_mode(
    n: &BigUint,
    options: &Options,
    polynomial: Option<PolynomialPair>,
    candidates: Vec<PolynomialPair>,
    path: &str,
    observer: &dyn Observer,
) -> bool {
    let Some(plan) = number_field_sieve_plan(
        n,
        &NumberFieldSieveOptions {
            parallelism: options.parallelism,
            overrides: options.overrides,
            polynomial,
            candidates,
            ..NumberFieldSieveOptions::default()
        },
        observer,
    ) else {
        eprintln!("factor: no pair worth sieving for {n}");
        return false;
    };
    if let Err(error) = std::fs::write(path, plan.pair.to_cado(n)) {
        eprintln!("factor: could not write `{path}`: {error}");
        return false;
    }
    println!("--set {}", plan_settings(&plan).join(" --set "));
    true
}

/// A share of a distributed collection: its range of special `q` sieved
/// and the relations written, leaving the matrix to whoever gathers the
/// shares; the one share given, or a share for each line on standard
/// input, the sieve built once for them all.
fn collect_mode(
    n: &BigUint,
    options: &Options,
    polynomial: Option<PolynomialPair>,
    share: Option<(u64, u64, &str)>,
    observer: &dyn Observer,
) -> bool {
    let mut collector = match Collector::new(
        n,
        &NumberFieldSieveOptions {
            parallelism: options.parallelism,
            overrides: options.overrides,
            polynomial,
            ..NumberFieldSieveOptions::default()
        },
    ) {
        Ok(collector) => collector,
        Err(why) => {
            eprintln!("factor: --collect: {why}");
            return false;
        }
    };
    if let Some((from, through, out)) = share {
        return collect_share(&mut collector, from, through, out, observer);
    }
    for line in io::stdin().lock().lines() {
        let Ok(line) = line else {
            eprintln!("factor: --collect-stream could not read standard input");
            return false;
        };
        let Some((range, out)) = line.split_once(' ') else {
            eprintln!("factor: --collect-stream wants `from:through file` lines, not `{line}`");
            return false;
        };
        let Some((from, through)) = q_range(range) else {
            eprintln!("factor: --collect-stream wants `from:through` with from below through, not `{range}`");
            return false;
        };
        if !collect_share(&mut collector, from, through, out, observer) {
            return false;
        }
    }
    true
}

/// A bounded slice of special `q` sieved for measurement, and a summary
/// line printed instead of a factorization.
fn sample_mode(
    n: &BigUint,
    options: &Options,
    polynomial: Option<PolynomialPair>,
    candidates: Vec<PolynomialPair>,
    cap: usize,
    observer: &dyn Observer,
) -> bool {
    let started = Instant::now();
    let run = number_field_sieve_with(
        n,
        &NumberFieldSieveOptions {
            parallelism: options.parallelism,
            sample_q: Some(cap),
            overrides: options.overrides,
            polynomial,
            candidates,
            ..NumberFieldSieveOptions::default()
        },
        observer,
    );
    let elapsed = started.elapsed();
    println!(
        "{n}: sample of {cap} special q in {elapsed:.3?}{}",
        if run.divisor.is_some() {
            " (a divisor surfaced even so)"
        } else {
            ""
        }
    );
    true
}

/// The number factored under `settings` and the line printed; whether it
/// was factored completely.
fn factor_mode(
    n: &BigUint,
    options: &Options,
    settings: &FactorOptions,
    observer: &dyn Observer,
) -> bool {
    let started = Instant::now();
    let run = match options.seeding {
        Seeding::Default => factor_run_with(n, settings, observer),
        Seeding::Fixed(seed) => {
            factor_run_with_rng(n, settings, &mut rng::seeded_rng(seed), observer)
        }
        Seeding::Os => factor_run_with_rng(n, settings, &mut rng::os_seeded_rng(), observer),
    };
    let elapsed = started.elapsed();
    let result = run.factorization();

    // Cheap next to the search, so checked in every build.
    assert!(
        result.recomposes(n),
        "internal error: the factors of {n} do not multiply back"
    );

    let parts = render_parts(
        result.probable_prime_factors(),
        result.unresolved_composites(),
        options.exponents,
    );
    let mut line = format!("{n}: {parts}");
    if options.timing {
        line.push_str(&format!("  [{elapsed:.3?}]"));
    }
    println!("{line}");
    let _ = io::stdout().flush();

    if options.trace {
        for attempt in run.attempts() {
            report_attempt(attempt);
        }
        for refusal in run.refusals() {
            eprintln!(
                "factor: {} digits: the work directory refused it: {}",
                refusal.cofactor().digit_count(10),
                refusal.why()
            );
        }
    }

    result.is_complete()
}

/// The least time between two batch lines: often enough to watch, rarely
/// enough to read. Set by hand.
const BATCH_LINE_INTERVAL: Duration = Duration::from_secs(1);

/// Prints milestones on stderr, timestamped against the run's own start.
///
/// Batch milestones can arrive thousands of times a second, so they print at
/// most once a second; the other milestones are few and always print.
struct ProgressReporter {
    started: Instant,
    last_batch_line: Mutex<Option<(Instant, &'static str)>>,
    /// Without `-p`: only what stopped a run is reported, never progress.
    quiet: bool,
}

impl ProgressReporter {
    fn starting_at(started: Instant, quiet: bool) -> Self {
        Self {
            started,
            last_batch_line: Mutex::new(None),
            quiet,
        }
    }

    /// Whether a batch line may print now: once a second, or a new phase.
    fn batch_line_due(&self, phase: &'static str) -> bool {
        let mut last = self
            .last_batch_line
            .lock()
            .expect("no observer panics while holding this lock");
        let now = Instant::now();
        let due = last
            .is_none_or(|(previous, was)| was != phase || now - previous >= BATCH_LINE_INTERVAL);
        if due {
            *last = Some((now, phase));
        }
        due
    }

    /// `h:mm:ss` from the run's start.
    fn elapsed(&self) -> String {
        let whole = self.started.elapsed().as_secs();
        format!(
            "{}:{:02}:{:02}",
            whole / 3600,
            (whole % 3600) / 60,
            whole % 60
        )
    }
}

impl Observer for ProgressReporter {
    fn observe_run(&self, run: &factoring::run::state::Run) {
        use factoring::run::state::Phase;
        let phase = match &run.phase {
            Phase::Planning => "planning",
            Phase::Sieving => "sieving",
            Phase::Gathering { .. } => "gathering",
            Phase::Solving { .. } => "solving",
            Phase::Rooting { .. } => "square roots",
            Phase::Answered(_) => "answer kept",
            Phase::Aborted => "stopped",
        };
        if self.quiet || !self.batch_line_due(phase) {
            return;
        }
        let line = if matches!(run.phase, Phase::Answered(_) | Phase::Aborted) {
            // An answered journal survives retirement of its bulk.
            phase.to_owned()
        } else {
            format!(
                "{phase}; {} bytes of relations kept; highest q assigned {}",
                run.results, run.highest
            )
        };
        eprintln!("factor: nfs {line}  [{}]", self.elapsed());
    }

    fn observe(&self, algorithm: Algorithm, milestone: Milestone) {
        let stopping = matches!(
            milestone,
            Milestone::RunFailed { .. }
                | Milestone::WorkRefused { .. }
                | Milestone::HarvestUnreadable { .. }
                | Milestone::MemoryRefused { .. }
                | Milestone::DependencyUnreadable { .. }
        );
        if self.quiet && !stopping {
            return;
        }
        let name = match algorithm {
            Algorithm::QuadraticSieve => "qs",
            Algorithm::NumberFieldSieve => "nfs",
        };
        let line = match milestone {
            Milestone::PolynomialChosen {
                degree,
                skew,
                pair,
                score,
                murphy_e,
            } => {
                // The coefficient lines only; n is the input and is known.
                let coefficients: Vec<&str> = pair
                    .lines()
                    .filter(|line| line.starts_with('c') || line.starts_with('Y'))
                    .collect();
                format!(
                    "polynomial degree {degree}, skew {skew:.3e}, E {murphy_e:.3e}, score {score:.2} nats, {}",
                    coefficients.join(" ")
                )
            }
            Milestone::AttemptStarted { attempt, of } => format!("attempt {attempt}/{of}"),
            Milestone::ParametersTaken {
                region,
                rows,
                rational_bound,
                algebraic_bound,
                caps,
                pair_bits,
                first_q,
                workers,
                provenance,
            } => format!(
                "parameters region {region}x{rows}, bounds {rational_bound}/{algebraic_bound}, caps {}/{}, pair bits {pair_bits}, q from {first_q}, {workers} workers; {provenance}",
                caps.0, caps.1
            ),
            Milestone::ParametersProbed {
                region,
                rows,
                rational_bound,
                algebraic_bound,
                caps,
                pair_bits,
                first_q,
                target,
                columns,
                relations,
                seconds,
                estimate,
            } => format!(
                "probe region {region}x{rows}, bounds {rational_bound}/{algebraic_bound}, caps {}/{}, pair bits {pair_bits}, q from {first_q}: {relations} relations in {seconds:.2}s, {estimate:.0}s of sieving to a target of {target:.0} on {columns:.0} columns",
                caps.0, caps.1
            ),
            Milestone::SearchPriced {
                spent,
                sieve,
                block,
            } => format!(
                "search priced: {spent:.1} CPU s spent{}: {}",
                sieve.map_or_else(String::new, |sieve| format!(" before a sieve of {sieve:.0} CPU s")),
                match block {
                    Some(block) => format!("{block} special primes more"),
                    None => "the pool stands".to_owned(),
                }
            ),
            Milestone::FinalistSieved {
                finalist,
                of,
                round,
                score,
                murphy_e,
                relations,
                seconds,
                need,
                columns,
                sieve_seconds,
            } => format!(
                "finalist {finalist}/{of} round {round}: E {murphy_e:.3e}, score {score:.2} nats, {relations} relations in {seconds:.1} CPU s of sieving; by its last round and raw yield {need:.0} relations needed on {columns:.0} columns, {sieve_seconds:.0} CPU s of sieving"
            ),
            Milestone::LatticesSieved {
                relations,
                target,
                spent,
                budget,
            } => {
                if !self.batch_line_due("sieving") {
                    return;
                }
                format!("relations {relations}/{target}, special q {spent}/{budget}")
            }
            Milestone::PolynomialsSieved {
                relations,
                target,
                polynomials,
            } => {
                if !self.batch_line_due("sieving") {
                    return;
                }
                format!("relations {relations}/{target}, polynomials {polynomials}")
            }
            Milestone::RelationsImported {
                relations,
                unreadable,
            } => {
                if unreadable == 0 {
                    format!("{relations} relations read in place of sieving")
                } else {
                    format!("{relations} relations read, {unreadable} lines unreadable")
                }
            }
            Milestone::RelationsSurviving { relations, of } => {
                format!("{relations} of {of} relations placed for the matrix")
            }
            Milestone::ShortfallTopUp { rows, columns } => {
                // Not "gathering more": a gather-only run, as a worker's
                // is, reports instead, and a coordinator sizes its next
                // round from the number. One dependency beyond square is what
                // makes a kernel, so the shortfall counts to `columns + 1`.
                let shortfall = (columns + 1).saturating_sub(rows);
                format!("matrix {rows} rows x {columns} columns: short by {shortfall} rows")
            }
            Milestone::HarvestForecast {
                relations,
                distinct,
                forecast,
            } => {
                // "forecast of" is what a coordinator reads to cut its ranges.
                format!("{relations} relations, {distinct:.0} distinct, against a forecast of {forecast:.0}")
            }
            Milestone::SpecialQDropped { special_q } => {
                format!("{special_q} special q finished past the stop and dropped")
            }
            Milestone::HarvestUnreadable { reason } => format!("the harvest did not read: {reason}"),
            Milestone::MemoryAdmitted {
                stage,
                stated,
                allowance,
                charged,
            } => format!(
                "the {stage} stated {stated} bytes, admitted against {allowance} with {charged} charged"
            ),
            Milestone::MemoryUnadmitted { stage, stated } => {
                format!("the {stage} stated {stated} bytes and ran unadmitted: no allowance")
            }
            Milestone::MemoryRefused { stage, refused } => {
                format!("the {stage} was refused: {refused}")
            }
            Milestone::RunFailed { reason } => format!("the run stopped: {reason}"),
            Milestone::WorkRefused { reason } => {
                format!("the work directory refused it: {reason}")
            }
            Milestone::DependencyUnreadable { dependency, reason } => {
                format!("dependency {dependency} did not read: {reason}")
            }
            Milestone::DependencyDeclined { dependency, reason } => {
                format!("dependency {dependency}: {reason}")
            }
            Milestone::MatrixBuilt {
                rows,
                columns,
                nonzeros,
            } => {
                let weight = nonzeros as f64 / rows.max(1) as f64;
                format!("matrix {rows} rows x {columns} columns, {nonzeros} nonzeros ({weight:.1} per row)")
            }
            Milestone::DependenciesFound { count } => format!("dependencies {count}"),
            Milestone::DependenciesImported { dependencies } => {
                format!("{dependencies} dependencies read in place of solving for them")
            }
            Milestone::SquareRootStarted { dependency, of } => {
                format!("square root {dependency}/{of}")
            }
        };
        eprintln!("factor: {name} {line}  [{}]", self.elapsed());
    }
}

fn parse_method(value: &str) -> Option<FactorMethod> {
    match value {
        "auto" => Some(FactorMethod::Auto),
        "rho" => Some(FactorMethod::PollardRho),
        "qs" => Some(FactorMethod::QuadraticSieve),
        "nfs" | "gnfs" => Some(FactorMethod::NumberFieldSieve),
        _ => None,
    }
}

/// `from:through` with `from` below `through`.
fn q_range(text: &str) -> Option<(u64, u64)> {
    let (from, through) = text.split_once(':')?;
    let (from, through) = (from.parse::<u64>().ok()?, through.parse::<u64>().ok()?);
    (from < through).then_some((from, through))
}

/// One share collected and written to `out`, its count told on standard
/// output, which a coordinator reads as the share done.
fn collect_share(
    collector: &mut Collector,
    from: u64,
    through: u64,
    out: &str,
    observer: &dyn Observer,
) -> bool {
    let (count, written) = match std::fs::File::create(out) {
        Ok(file) => {
            let mut file = io::BufWriter::new(file);
            let mut failed = None;
            let count = collector.collect_with(QRange { from, through }, observer, |line| {
                match writeln!(file, "{line}") {
                    Ok(()) => true,
                    Err(error) => {
                        failed = Some(error);
                        false
                    }
                }
            });
            (count, failed.map_or_else(|| file.flush(), Err))
        }
        Err(error) => (0, Err(error)),
    };
    if let Err(error) = written {
        eprintln!("factor: could not write `{out}`: {error}");
        return false;
    }
    println!("{}: {} relations, q in [{from}, {through})", out, count);
    true
}

fn report_attempt(attempt: &FactorAttempt) {
    let method = match attempt.method() {
        FactorMethod::Auto => unreachable!("Auto is never a concrete attempt"),
        FactorMethod::PollardRho => "rho",
        FactorMethod::QuadraticSieve => "qs",
        FactorMethod::NumberFieldSieve => "nfs",
    };
    let reason = match attempt.reason() {
        FactorAttemptReason::Forced => "forced",
        FactorAttemptReason::Resumed => "resumed",
        FactorAttemptReason::AutomaticRhoInsurance => "automatic rho insurance",
        FactorAttemptReason::AutomaticSizeSelection => "automatic size selection",
    };
    let outcome = match attempt.outcome() {
        FactorAttemptOutcome::ProperSplit => "proper split".to_owned(),
        FactorAttemptOutcome::NoDivisor => "no divisor".to_owned(),
        FactorAttemptOutcome::RejectedCandidate => "rejected invalid candidate".to_owned(),
        FactorAttemptOutcome::Failed => {
            format!("failed: {}", attempt.failure().unwrap_or("no reason given"))
        }
    };
    eprintln!(
        "factor: {} digits: {method} ({reason}) -> {outcome}",
        attempt.cofactor().digit_count(10)
    );
}

/// The value `flag` wants, next among `words`, or that it wants `what`.
fn value(
    words: &mut impl Iterator<Item = String>,
    flag: &str,
    what: &str,
) -> Result<String, String> {
    words.next().ok_or_else(|| format!("{flag} wants {what}"))
}

/// The number `flag` wants, next among `words`.
fn number<T: std::str::FromStr>(
    words: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<T, String> {
    let text = value(words, flag, "a number")?;
    text.parse()
        .map_err(|_| format!("{flag} wants a number, not `{text}`"))
}

/// The text of the file `flag` names, next among `words`.
fn file(words: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    let path = value(words, flag, "a file")?;
    std::fs::read_to_string(&path)
        .map_err(|error| format!("{flag} could not read `{path}`: {error}"))
}

/// `factor run start DIR N [--host H]... [--poly FILE] [--set k=v]...`,
/// `run resume DIR [--host H]...`, `run status DIR`, `run stop DIR`, and
/// `run work`, the worker the coordinator starts on a host, never typed by
/// hand (RUN-PROTOCOL.md, section 1).
fn run_command(arguments: Vec<String>) -> ExitCode {
    use factoring::run::coordinator::{self, Planning, Setup};
    use factoring::run::record::RunId;
    use factoring::run::store::{HostLock, HOST_LOCK};
    use factoring::run::worker::{self, Settings};

    const RUN_USAGE: &str = "\
usage: factor run start DIR N [--host H]... [--poly FILE | --plan DIR] [--set KEY=VALUE]... [options]
       factor run resume DIR [--host H]... [options]
       factor run status DIR
       factor run stop DIR
options: --ssh CMD (ssh and its options, default ssh), --factor PATH (the binary on
         remote hosts, default factor), --keep (the relations and the rest stay after the
         answer), --abandon HOST, --retry (the jobs held after failing or being lost
         repeatedly are offered again, once), --first-ask N, --leading N, --solver lanczos|wiedemann:K,
         --results-cap BYTES, --other-cap BYTES, -j N
--plan takes a pair and its parameters from a directory holding pair.poly and
parameters, as every run keeps its plan in outputs/<k>/.
DIR is at the same path on every host; with several hosts, on a shared file system.";
    let mut words = arguments.into_iter();
    let Some(verb) = words.next() else {
        eprintln!("{RUN_USAGE}");
        return ExitCode::from(2);
    };
    let rest: Vec<String> = words.collect();
    let mut setup = Setup {
        observer: &factoring::progress::Silent,
        hosts: Vec::new(),
        ssh: vec!["ssh".to_owned()],
        factor: "factor".to_owned(),
        keep: false,
        abandon: Vec::new(),
        plan: Planning::Run,
        resume: false,
        retry: false,
        first_ask: 0,
        caps: (None, None),
        leading: None,
        solver: Solver::Lanczos,
        parallelism: Parallelism::Available,
        memory: None,
    };
    let mut positional: Vec<String> = Vec::new();
    let mut settings: Vec<String> = Vec::new();
    let mut poly: Option<String> = None;
    let mut plan: Option<String> = None;
    let mut parallelism = Parallelism::Available;
    /// What `run work` is started with, as `session::command` sends it;
    /// its host is the one `--host` of a worker.
    #[derive(Default)]
    struct Work {
        run: Option<String>,
        n: Option<String>,
        store: Option<String>,
        slices: Option<usize>,
        memory: Option<u64>,
    }
    let mut work = Work::default();
    let mut iterator = rest.into_iter();
    let mut parse = || -> Result<(), String> {
        while let Some(word) = iterator.next() {
            let words = &mut iterator;
            let flag = word.as_str();
            match flag {
                "--host" => setup.hosts.push(value(words, flag, "a host")?),
                "--ssh" => {
                    let command = value(words, flag, "a command")?;
                    setup.ssh = command.split_whitespace().map(str::to_owned).collect();
                }
                "--factor" => setup.factor = value(words, flag, "a command")?,
                "--keep" => setup.keep = true,
                "--retry" => setup.retry = true,
                "--abandon" => setup.abandon.push(value(words, flag, "a host")?),
                "--poly" => poly = Some(value(words, flag, "a file")?),
                "--plan" => plan = Some(value(words, flag, "a directory")?),
                "--set" => settings.push(value(words, flag, "KEY=VALUE")?),
                "--first-ask" => setup.first_ask = number(words, flag)?,
                "--leading" => setup.leading = Some(number(words, flag)?),
                "--results-cap" => setup.caps.0 = Some(number(words, flag)?),
                "--other-cap" => setup.caps.1 = Some(number(words, flag)?),
                "--memory" => {
                    let bytes = number(words, flag)?;
                    setup.memory = Some(bytes);
                    work.memory = Some(bytes);
                }
                "--solver" => {
                    let spec = value(words, flag, "lanczos or wiedemann:K")?;
                    setup.solver = if spec == "lanczos" {
                        Solver::Lanczos
                    } else {
                        let slices = spec.strip_prefix("wiedemann:").and_then(|k| k.parse().ok());
                        Solver::Wiedemann {
                            slices: slices.ok_or("--solver wants lanczos or wiedemann:K")?,
                        }
                    };
                }
                "-j" | "--workers" => {
                    let count = std::num::NonZeroUsize::new(number(words, flag)?);
                    let count = count.ok_or("-j wants a count above zero")?;
                    parallelism = Parallelism::Fixed(count);
                }
                "--run" => work.run = Some(value(words, flag, "a run's identity")?),
                "--n" => work.n = Some(value(words, flag, "a number")?),
                "--store" => work.store = Some(value(words, flag, "a directory")?),
                "--slices" => work.slices = Some(number(words, flag)?),
                other if other.starts_with('-') => {
                    return Err(format!("unknown option `{other}`\n{RUN_USAGE}"));
                }
                other => positional.push(other.to_owned()),
            }
        }
        Ok(())
    };
    if let Err(why) = parse() {
        eprintln!("factor run: {why}");
        return ExitCode::from(2);
    }
    let failed = |error: &dyn std::fmt::Display| {
        eprintln!("factor run: {error}");
        ExitCode::from(1)
    };
    match verb.as_str() {
        "start" | "resume" => {
            let Some(directory) = positional.first().cloned() else {
                eprintln!("{RUN_USAGE}");
                return ExitCode::from(2);
            };
            // This host first and among them whether or not it was named,
            // as the plain `factor` path has it: the first host is the one
            // run in this process, the rest over ssh.
            setup.hosts = coordinator::own_first(&setup.hosts);
            setup.parallelism = parallelism;
            // A kept plan: its pair, and its parameters ahead of any --set.
            if let Some(directory) = &plan {
                if poly.is_some() {
                    return failed(&"--plan holds its pair: give --plan or --poly, not both");
                }
                let directory = Path::new(directory);
                poly = Some(directory.join("pair.poly").to_string_lossy().into_owned());
                let Ok(kept) = std::fs::read_to_string(directory.join("parameters")) else {
                    return failed(&format!("`{}` holds no parameters", directory.display()));
                };
                // A kept plan is whole or refused, before any --set applies:
                // a missing value is not filled from the schedule.
                if let Err(why) = factoring::run::plan::read_plan_settings(&kept) {
                    return failed(&format!("`{}`: {why}", directory.display()));
                }
                let given = std::mem::take(&mut settings);
                settings = kept
                    .lines()
                    .filter(|line| !line.trim().is_empty())
                    .map(str::to_owned)
                    .collect();
                settings.extend(given);
            }
            if poly.is_none() && !settings.is_empty() {
                return failed(&"--set wants --poly: a run with no pair chooses its own");
            }
            if let Some(path) = poly {
                let Ok(pair) = std::fs::read_to_string(&path) else {
                    return failed(&format!("could not read `{path}`"));
                };
                let parameters = settings
                    .iter()
                    .map(|s| format!("{s}\n"))
                    .collect::<String>();
                setup.plan = Planning::Given(pair, parameters);
            }
            let outcome = if verb == "start" {
                let Some(n) = positional.get(1).cloned() else {
                    eprintln!("{RUN_USAGE}");
                    return ExitCode::from(2);
                };
                let Ok(n) = n.replace('_', "").parse::<BigUint>() else {
                    return failed(&format!("`{n}` is not a number"));
                };
                coordinator::start(Path::new(&directory), &n.to_string(), setup)
            } else {
                coordinator::resume(Path::new(&directory), setup)
            };
            match outcome {
                Ok(Some(answer)) => {
                    println!("{answer}");
                    ExitCode::SUCCESS
                }
                Ok(None) => {
                    println!("stopped");
                    ExitCode::from(3)
                }
                Err(error) => failed(&error),
            }
        }
        "status" | "stop" => {
            let Some(directory) = positional.first() else {
                eprintln!("{RUN_USAGE}");
                return ExitCode::from(2);
            };
            match coordinator::control(Path::new(directory), &verb) {
                // A stop delivered, not yet done: the run journals `aborted`
                // once its sessions have ended.
                Ok(_) if verb == "stop" => {
                    println!("stop sent; the run ends when its workers have");
                    ExitCode::SUCCESS
                }
                Ok(reply) => {
                    print!("{reply}");
                    ExitCode::SUCCESS
                }
                Err(error) => failed(&format!(
                    "no coordinator is listening in `{directory}`: {error}"
                )),
            }
        }
        "work" => {
            let host = setup.hosts.first().cloned();
            let (Some(run), Some(n), Some(host), Some(store)) =
                (work.run, work.n, host, work.store)
            else {
                return failed(&"work wants --run, --n, --host and --store");
            };
            let (Ok(run), Ok(n)) = (run.parse::<RunId>(), n.parse::<BigUint>()) else {
                return failed(&"work wants a run identity and a number");
            };
            // A worker holds its host for its life.
            let _host_lock = match HostLock::take(Path::new(HOST_LOCK)) {
                Ok(Some(lock)) => lock,
                Ok(None) => {
                    return failed(&format!(
                        "this host is in use by another run (`{HOST_LOCK}` is held)"
                    ))
                }
                Err(error) => return failed(&error),
            };
            let store = match std::path::absolute(&store) {
                Ok(store) => store,
                Err(error) => return failed(&error),
            };
            let settings = Settings {
                run,
                n,
                host,
                store,
                slices: work.slices,
                parallelism,
                memory: work.memory,
            };
            let stdout = io::stdout();
            match worker::serve(settings, io::BufReader::new(io::stdin()), stdout.lock()) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => failed(&error),
            }
        }
        _ => {
            eprintln!("{RUN_USAGE}");
            ExitCode::from(2)
        }
    }
}

/// The factorization's text from its ascending probable primes and its
/// unresolved composites, which are marked.
fn render_parts(primes: &[BigUint], composites: &[BigUint], exponents: bool) -> String {
    let mut parts: Vec<String> = if exponents {
        let mut grouped: Vec<(&BigUint, u32)> = Vec::new();
        for prime in primes {
            match grouped.last_mut() {
                Some((base, exponent)) if *base == prime => *exponent += 1,
                _ => grouped.push((prime, 1)),
            }
        }
        grouped
            .iter()
            .map(|(base, exponent)| match exponent {
                1 => base.to_string(),
                _ => format!("{base}^{exponent}"),
            })
            .collect()
    } else {
        primes.iter().map(BigUint::to_string).collect()
    };

    // An unfactored cofactor is called out rather than passed off as prime.
    parts.extend(
        composites
            .iter()
            .map(|cofactor| format!("<composite {cofactor}>")),
    );

    if parts.is_empty() {
        // Only n = 1 reaches here: the empty product.
        return "1".to_string();
    }
    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_are_shown_as_asked() {
        let three = BigUint::from_u64(3);
        assert_eq!(
            render_parts(&vec![three.clone(); 5], &[], false),
            "3 3 3 3 3"
        );
        assert_eq!(render_parts(&vec![three.clone(); 5], &[], true), "3^5");
        assert_eq!(
            render_parts(&[three], &[BigUint::from_u64(81)], true),
            "3 <composite 81>"
        );
    }

    #[test]
    fn every_documented_method_name_parses() {
        assert_eq!(parse_method("auto"), Some(FactorMethod::Auto));
        assert_eq!(parse_method("rho"), Some(FactorMethod::PollardRho));
        assert_eq!(parse_method("qs"), Some(FactorMethod::QuadraticSieve));
        assert_eq!(parse_method("nfs"), Some(FactorMethod::NumberFieldSieve));
        assert_eq!(parse_method("gnfs"), Some(FactorMethod::NumberFieldSieve));
        assert_eq!(parse_method("cascade"), None);
        assert_eq!(parse_method(""), None);
    }

    /// The method is said as `-m`, `--m` or `--method`, with `nfs` and
    /// `gnfs` the same sieve; an option that is not one is refused.
    #[test]
    fn the_method_is_said_three_ways_and_an_unknown_option_is_refused() {
        for words in ["-m gnfs 91", "--m nfs 91", "--method gnfs 91"] {
            let parsed = parsed(words).expect("taken").expect("not help");
            assert_eq!(
                parsed.options.method,
                FactorMethod::NumberFieldSieve,
                "{words}"
            );
        }
        assert!(refused("--qc 91").contains("unknown option"));
    }

    #[test]
    fn help_states_the_machine_thread_ceiling() {
        assert!(USAGE.contains("positive ceiling"));
        assert!(USAGE.contains("measured input-size"));
        assert!(USAGE.contains("bypasses that profile"));
        assert!(USAGE.contains("never exceeds reported cores"));
    }

    /// The command line parsed, as words.
    fn parsed(words: &str) -> Result<Option<Parsed>, String> {
        parse(words.split_whitespace().map(str::to_owned))
    }

    /// The mode the words name.
    fn mode(words: &str) -> Mode {
        parsed(words)
            .unwrap_or_else(|why| panic!("`{words}`: {why}"))
            .expect("not help")
            .options
            .mode
    }

    /// Why the words are refused.
    fn refused(words: &str) -> String {
        match parsed(words) {
            Err(why) => why,
            Ok(_) => panic!("`{words}` was taken"),
        }
    }

    #[test]
    fn options_that_would_be_silently_ignored_are_rejected() {
        assert!(refused("-m qs -s 7 91").contains("--seed"));
        assert!(refused("-m nfs -r 91").contains("--random"));
        assert!(refused("-m rho -j 4 91").contains("--workers"));
        assert!(parsed("-m auto -r -j 4 91").is_ok());
    }

    /// A pair's file, for the options that read one.
    fn pair_file(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("factor-cli-{name}-{}", std::process::id()));
        std::fs::write(&path, "n: 91\nc0: 1\nc1: 1\nY0: -9\nY1: 1\nskew: 1\n").expect("written");
        path
    }

    #[test]
    fn a_mode_is_one_and_is_the_number_field_sieves() {
        assert_eq!(mode("91"), Mode::Factor);
        assert_eq!(mode("-m nfs --plan p 91"), Mode::Plan("p".to_owned()));
        assert_eq!(
            mode("-m nfs --finalists d 91"),
            Mode::Finalists("d".to_owned())
        );
        assert_eq!(mode("-m nfs --sample-q 5 91"), Mode::Sample(5));
        let poly = pair_file("poly");
        let with_poly = |rest: &str| format!("-m nfs --poly {} {rest}", poly.display());
        assert_eq!(
            mode(&with_poly("--collect 1:5 out 91")),
            Mode::Collect {
                from: 1,
                through: 5,
                out: "out".to_owned()
            }
        );
        assert_eq!(mode(&with_poly("--collect-stream 91")), Mode::CollectStream);
        // Two modes name two things to do.
        let two = refused("-m nfs --plan p --finalists d 91");
        assert!(
            two.contains("--plan") && two.contains("--finalists"),
            "{two}"
        );
        assert!(refused(&with_poly("--collect 1:5 out --collect-stream 91")).contains("give one"));
        // Every mode but factoring is the number field sieve's.
        for words in [
            "--plan p 91",
            "--finalists d 91",
            "--sample-q 5 91",
            "-m qs --collect-stream 91",
        ] {
            assert!(refused(words).contains("-m nfs"), "{words}");
        }
        std::fs::remove_file(poly).ok();
    }

    #[test]
    fn an_option_the_mode_would_not_use_is_refused() {
        let pair = pair_file("candidate");
        let candidate = format!("--candidate {}", pair.display());
        // A run searches for itself: a candidate is raced by a plan or a
        // sample, not dropped on the way to a run.
        assert!(refused(&format!("-m nfs {candidate} 91")).contains("--plan"));
        assert_eq!(
            mode(&format!("-m nfs {candidate} --plan p 91")),
            Mode::Plan("p".to_owned())
        );
        assert_eq!(
            mode(&format!("-m nfs {candidate} --sample-q 3 91")),
            Mode::Sample(3)
        );
        assert!(refused("-m nfs --collect 1:5 out 91").contains("--poly"));
        assert!(refused(&format!(
            "-m nfs --poly {} --finalists d 91",
            pair.display()
        ))
        .contains("--poly"));
        // A pair under another method: refused for the method, once its
        // file is read.
        assert!(refused(&format!("-m qs --poly {} 91", pair.display())).contains("-m nfs"));
        assert!(refused("-m nfs --work w --plan p 91").contains("--work"));
        assert_eq!(mode("-m nfs --work w 91"), Mode::Factor);
        std::fs::remove_file(pair).ok();
    }

    #[test]
    fn the_solver_forced_is_passed_on_for_the_library_to_count() {
        let forced = parsed("-m nfs --wiedemann --host a --host b 91")
            .expect("taken")
            .expect("not help");
        assert_eq!(
            forced.options.run.solver,
            Some(Solver::Wiedemann { slices: 0 }),
            "a slice a host, counted by the library once the hosts are known"
        );
        assert_eq!(
            forced.options.run.hosts,
            vec!["a".to_owned(), "b".to_owned()]
        );
        let ssh = parsed("--ssh ssh_-p_2222 91")
            .expect("taken")
            .expect("not help");
        assert_eq!(ssh.options.run.ssh, vec!["ssh_-p_2222".to_owned()]);
    }

    #[test]
    fn the_help_names_every_setting_and_says_what_a_stop_is() {
        for key in factoring::run::plan::setting_keys() {
            assert!(USAGE.contains(key), "--set {key} is not in the help");
        }
        assert!(
            USAGE.contains("no\n                    quoting"),
            "--ssh's splitting is stated"
        );
        // A crashed run is taken up; a stopped one is over, in both places
        // the help speaks of it.
        assert!(USAGE.contains("is over"));
        assert!(USAGE
            .contains("A run that crashed is\n                    taken up again with --resume"));
    }
}
