//! The run's records: a run's identity, what an attempt computes, an
//! output's header line and the journal's lines, as RUN-PROTOCOL.md names
//! them. Each is one line of words, rendered by `Display` and read back by
//! `parse`, so a header or a journal line survives a copy of the store and
//! a host's offer alike.

use std::fmt;
use std::str::FromStr;

use rump::BigUint;

/// A run's identity: 128 random bits written once at `start`, so that two
/// stores for one number are two runs and a directory copied is the same run.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RunId(pub u128);

impl fmt::Display for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

impl FromStr for RunId {
    type Err = ();

    fn from_str(text: &str) -> Result<Self, ()> {
        if text.len() != 32 {
            return Err(());
        }
        u128::from_str_radix(text, 16).map(RunId).map_err(|_| ())
    }
}

/// An attempt's number, from one over the run's life; 0 is a plan given.
pub type Attempt = u64;

/// Whether `seconds` is a cost as the records hold one: a finite count,
/// or NaN for a cost unknown.
#[must_use]
pub fn is_cost(seconds: f64) -> bool {
    seconds.is_nan() || (seconds.is_finite() && seconds >= 0.0)
}

/// The cost a word holds, or `None` where it is not one.
pub(super) fn cost(word: &str) -> Option<f64> {
    word.parse().ok().filter(|&seconds| is_cost(seconds))
}

/// How the gather's matrix is solved, fixed when the run starts.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Solver {
    /// In the gather itself, which then makes the batch.
    #[default]
    Lanczos,
    /// In stages over this many slices, one or more, the batch made last.
    Wiedemann {
        /// The slices.
        slices: u64,
    },
}

impl fmt::Display for Solver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lanczos => f.write_str("lanczos"),
            Self::Wiedemann { slices } => write!(f, "wiedemann:{slices}"),
        }
    }
}

impl Solver {
    /// What is wrong with the solver, if anything: no slices at all.
    ///
    /// # Errors
    ///
    /// The fault.
    pub fn check(self) -> Result<(), &'static str> {
        match self {
            Self::Wiedemann { slices: 0 } => Err("wiedemann over no slices"),
            _ => Ok(()),
        }
    }
}

impl FromStr for Solver {
    type Err = ();

    fn from_str(text: &str) -> Result<Self, ()> {
        if text == "lanczos" {
            return Ok(Self::Lanczos);
        }
        text.strip_prefix("wiedemann:")
            .and_then(|slices| slices.parse().ok())
            .map(|slices| Self::Wiedemann { slices })
            .filter(|solver| solver.check().is_ok())
            .ok_or(())
    }
}

/// What an attempt computes: a name and two numbers, three words in a line.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum Kind {
    /// Leading coefficients `[lo, hi)` searched for finalists, over a
    /// block of special primes: the search's first, or the block the
    /// pricing the job is over asked for.
    Search {
        /// The first leading coefficient.
        lo: u64,
        /// One past the last.
        hi: u64,
    },
    /// The race over every slice's finalists; its output is the plan.
    Race,
    /// The search priced: what every slice so far made, against the sieve
    /// projected for the best pair. Its lines are the special primes the
    /// next round of slices takes, none once the search has cost its
    /// worth.
    Price,
    /// The special `q` in `[a, b)` sieved.
    Sieve {
        /// The first `q`.
        a: u64,
        /// One past the last.
        b: u64,
    },
    /// The sampled forecast over a harvest of `lines` relations.
    Forecast {
        /// The relations kept when it was asked.
        lines: u64,
    },
    /// The gather: the harvest read, the matrix built and, under Lanczos,
    /// solved to a batch of dependencies.
    Gather,
    /// Slice `slice` of the Krylov sequences, to `terms`.
    Sequence {
        /// Which slice.
        slice: u64,
        /// The length wanted.
        terms: u64,
    },
    /// The generators from every slice at `terms`.
    Generators {
        /// The slices' length.
        terms: u64,
    },
    /// Solution slice `slice`.
    Solution {
        /// Which slice.
        slice: u64,
    },
    /// The batch of dependencies from the matrix and every partial
    /// solution, under Wiedemann; under Lanczos the gather makes it.
    Batch,
    /// Lane `lane` of `of` over the dependencies.
    Lane {
        /// Which lane, from one.
        lane: u64,
        /// How many lanes.
        of: u64,
    },
}

impl Kind {
    /// The name and the two numbers.
    fn parts(self) -> (&'static str, u64, u64) {
        match self {
            Self::Search { lo, hi } => ("search", lo, hi),
            Self::Race => ("race", 0, 0),
            Self::Price => ("price", 0, 0),
            Self::Sieve { a, b } => ("sieve", a, b),
            Self::Forecast { lines } => ("forecast", lines, 0),
            Self::Gather => ("gather", 0, 0),
            Self::Sequence { slice, terms } => ("sequence", slice, terms),
            Self::Generators { terms } => ("generators", terms, 0),
            Self::Solution { slice } => ("solution", slice, 0),
            Self::Batch => ("batch", 0, 0),
            Self::Lane { lane, of } => ("lane", lane, of),
        }
    }

    /// The kind the words name, where it is well formed.
    fn from_parts(name: &str, a: u64, b: u64) -> Option<Self> {
        let kind = match name {
            "search" => Self::Search { lo: a, hi: b },
            "race" => Self::Race,
            "price" => Self::Price,
            "sieve" => Self::Sieve { a, b },
            "forecast" => Self::Forecast { lines: a },
            "gather" => Self::Gather,
            "sequence" => Self::Sequence { slice: a, terms: b },
            "generators" => Self::Generators { terms: a },
            "solution" => Self::Solution { slice: a },
            "batch" => Self::Batch,
            "lane" => Self::Lane { lane: a, of: b },
            _ => return None,
        };
        kind.check().ok().map(|()| kind)
    }

    /// What is wrong with the kind, if anything: an empty range or
    /// interval, or a lane outside its count. The terms of a sequence may
    /// be 0, the stage's own first length.
    ///
    /// # Errors
    ///
    /// The fault.
    pub fn check(self) -> Result<(), &'static str> {
        match self {
            Self::Search { lo, hi } if lo >= hi => Err("a search over no leading coefficients"),
            Self::Sieve { a, b } if a >= b => Err("a sieve over no q"),
            Self::Lane { lane, of } if lane == 0 || lane > of => Err("a lane outside its count"),
            _ => Ok(()),
        }
    }

    /// The kind's name.
    #[must_use]
    pub fn name(self) -> &'static str {
        self.parts().0
    }

    /// The interval a sieve covers.
    #[must_use]
    pub fn interval(self) -> Option<(u64, u64)> {
        match self {
            Self::Sieve { a, b } => Some((a, b)),
            _ => None,
        }
    }

    /// Whether the output is a result file, which `B` admits, rather than
    /// one of the rest, which `G` admits.
    #[must_use]
    pub fn is_result(self) -> bool {
        matches!(self, Self::Sieve { .. })
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (name, a, b) = self.parts();
        write!(f, "{name} {a} {b}")
    }
}

impl FromStr for Kind {
    type Err = ();

    fn from_str(text: &str) -> Result<Self, ()> {
        let mut words = text.split_whitespace();
        let (Some(name), Some(a), Some(b), None) =
            (words.next(), words.next(), words.next(), words.next())
        else {
            return Err(());
        };
        let (a, b) = (a.parse().map_err(|_| ())?, b.parse().map_err(|_| ())?);
        Self::from_parts(name, a, b).ok_or(())
    }
}

/// A job: what is computed and the attempt whose output it derives from,
/// so that an output made for one matrix, or for 64 terms, cannot satisfy a
/// job over another, or for 128. A search and a pricing derive from the
/// pricing before them, `over` 0 in the first round; the race from no one
/// attempt, `over` 0; a sieve and a forecast from the plan; a gather from
/// the forecast that admitted it; the solve's stages from the matrix; a
/// lane from the batch.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Job {
    /// What is computed.
    pub kind: Kind,
    /// What it derives from.
    pub over: Attempt,
}

impl Job {
    /// The job in its four words, or `None` where they are not one.
    pub(super) fn parse(words: &[&str]) -> Option<Self> {
        let [name, a, b, over] = words else {
            return None;
        };
        Some(Self {
            kind: Kind::from_parts(name, a.parse().ok()?, b.parse().ok()?)?,
            over: over.parse().ok()?,
        })
    }
}

impl fmt::Display for Job {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.kind, self.over)
    }
}

/// How an attempt ended without a kept output.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Ending {
    /// Its output was dropped: the work was done by another attempt, or the
    /// job is no longer wanted.
    Dropped,
    /// Its output would have passed `room`, the bytes it was allowed.
    NoSpace {
        /// The bytes.
        room: u64,
    },
    /// The job refused its inputs; held for the operator.
    Failed {
        /// Why.
        why: String,
    },
    /// A lane found no split, or a gather was given nothing to gather.
    NotEnough,
    /// The gather's filtered matrix failed its test of readiness, more
    /// rows than live columns: enough for a dependency, and not needed
    /// for one.
    Shortfall {
        /// The rows it held.
        rows: u64,
        /// Its live columns, those some row sets.
        columns: u64,
    },
    /// The forecast's numbers.
    Forecast {
        /// The relations read.
        seen: u64,
        /// The distinct relations found.
        found: u64,
        /// The distinct relations needed.
        needed: u64,
    },
    /// Its host was given up with nothing of it left: a loss of unknown
    /// cost, on the operator's word.
    Abandoned,
}

impl fmt::Display for Ending {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Dropped => f.write_str("dropped"),
            Self::NoSpace { room } => write!(f, "no-space {room}"),
            Self::Failed { why } => {
                f.write_str("failed")?;
                why.split_whitespace()
                    .try_for_each(|word| write!(f, " {word}"))
            }
            Self::NotEnough => f.write_str("not-enough"),
            Self::Shortfall { rows, columns } => write!(f, "shortfall {rows} {columns}"),
            Self::Forecast {
                seen,
                found,
                needed,
            } => write!(f, "forecast {seen} {found} {needed}"),
            Self::Abandoned => f.write_str("abandoned"),
        }
    }
}

impl Ending {
    /// The ending in `words`, all of them, or `None` where they are not one.
    pub(super) fn parse(words: &[&str]) -> Option<Self> {
        let number = |word: &str| word.parse::<u64>().ok();
        Some(match words {
            ["dropped"] => Self::Dropped,
            ["no-space", room] => Self::NoSpace {
                room: number(room)?,
            },
            ["failed", why @ ..] => Self::Failed { why: why.join(" ") },
            ["not-enough"] => Self::NotEnough,
            ["shortfall", rows, columns] => Self::Shortfall {
                rows: number(rows)?,
                columns: number(columns)?,
            },
            ["forecast", seen, found, needed] => Self::Forecast {
                seen: number(seen)?,
                found: number(found)?,
                needed: number(needed)?,
            },
            ["abandoned"] => Self::Abandoned,
            _ => return None,
        })
    }
}

/// An output's first line: whose it is, what it is and what it cost.
#[derive(Clone, PartialEq, Debug)]
pub struct Header {
    /// The run's identity.
    pub run: RunId,
    /// The number.
    pub n: String,
    /// The attempt.
    pub attempt: Attempt,
    /// The job.
    pub job: Job,
    /// The host that computed it.
    pub host: String,
    /// User seconds spent.
    pub seconds: f64,
    /// Lines of the output: relations for a result; for the generators'
    /// iteration, the terms the sequences must reach, 0 once settled.
    /// For a gather, the dependency count, or 0 for a staged matrix.
    /// Legacy Lanczos gathers also used 0 for their dependency batches.
    pub lines: u64,
}

impl fmt::Display for Header {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "# run {} n {} attempt {} job {} host {} user-seconds {} lines {}",
            self.run, self.n, self.attempt, self.job, self.host, self.seconds, self.lines
        )
    }
}

impl Header {
    /// The header a line holds, or `None` where the line is not one.
    #[must_use]
    pub fn parse(line: &str) -> Option<Self> {
        let words: Vec<&str> = line.split_whitespace().collect();
        let ["#", "run", run, "n", n, "attempt", attempt, "job", job @ .., "host", host, "user-seconds", seconds, "lines", lines] =
            words.as_slice()
        else {
            return None;
        };
        Some(Self {
            run: run.parse().ok()?,
            n: (*n).to_owned(),
            attempt: attempt.parse().ok()?,
            job: Job::parse(job)?,
            host: (*host).to_owned(),
            seconds: cost(seconds)?,
            lines: lines.parse().ok()?,
        })
    }
}

/// One journal line: the events a run is the fold of (`state/fold.rs`). Each
/// is synced before its effect.
#[derive(Clone, PartialEq, Debug)]
pub enum Line {
    /// The run began: the first line, written once.
    Run {
        /// Its identity.
        id: RunId,
        /// The number.
        n: String,
        /// How its matrix is solved.
        solver: Solver,
    },
    /// A plan chosen outside the run's own attempts landed in attempt 0.
    Given {
        /// User seconds it cost.
        seconds: f64,
        /// Where it was chosen.
        host: String,
        /// Its bytes.
        bytes: u64,
    },
    /// The plan of `attempt` is the run's, its first special `q` read.
    Planned {
        /// The attempt holding the plan.
        attempt: Attempt,
        /// The first special `q`.
        first_q: u64,
    },
    /// Work sent to a host.
    Assigned {
        /// The attempt.
        attempt: Attempt,
        /// The job.
        job: Job,
        /// Where.
        host: String,
        /// The bytes its output may take, reserved until it is decided.
        room: u64,
    },
    /// An output's bytes checked and admitted: the commit of a take. The
    /// rename that follows is redone until `Taken`.
    Taking {
        /// The attempt.
        attempt: Attempt,
        /// Its bytes.
        bytes: u64,
        /// User seconds it cost.
        seconds: f64,
        /// See [`Header::lines`].
        lines: u64,
    },
    /// The output is in `outputs/`.
    Taken {
        /// The attempt.
        attempt: Attempt,
    },
    /// An attempt ended without a kept output.
    Ended {
        /// The attempt.
        attempt: Attempt,
        /// User seconds it cost.
        seconds: f64,
        /// How.
        ending: Ending,
    },
    /// An attempt's session ended and the next offered nothing of it.
    Lost {
        /// The attempt.
        attempt: Attempt,
    },
    /// A kept output removed: nothing will read it again.
    Retired {
        /// The attempt.
        attempt: Attempt,
    },
    /// The factors: the run's end.
    Answer {
        /// The attempt.
        attempt: Attempt,
        /// User seconds it cost.
        seconds: f64,
        /// `n: p q ...`.
        line: String,
    },
    /// Stopped by the operator: the run's end, no answer, and never resumed.
    Aborted,
}

impl fmt::Display for Line {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Run { id, n, solver } => write!(f, "run {id} {n} {solver}"),
            Self::Given {
                seconds,
                host,
                bytes,
            } => write!(f, "given {seconds} {host} {bytes}"),
            Self::Planned { attempt, first_q } => write!(f, "planned {attempt} {first_q}"),
            Self::Assigned {
                attempt,
                job,
                host,
                room,
            } => write!(f, "assigned {attempt} {job} {host} {room}"),
            Self::Taking {
                attempt,
                bytes,
                seconds,
                lines,
            } => write!(f, "taking {attempt} {bytes} {seconds} {lines}"),
            Self::Taken { attempt } => write!(f, "taken {attempt}"),
            Self::Ended {
                attempt,
                seconds,
                ending,
            } => write!(f, "ended {attempt} {seconds} {ending}"),
            Self::Lost { attempt } => write!(f, "lost {attempt}"),
            Self::Retired { attempt } => write!(f, "retired {attempt}"),
            Self::Answer {
                attempt,
                seconds,
                line,
            } => write!(f, "answer {attempt} {seconds} {line}"),
            Self::Aborted => f.write_str("aborted"),
        }
    }
}

impl Line {
    /// The line's record, or `None` where the line is not one.
    #[must_use]
    pub fn parse(line: &str) -> Option<Self> {
        let words: Vec<&str> = line.split_whitespace().collect();
        let attempt = || words.get(1)?.parse::<Attempt>().ok();
        let seconds = |index: usize| cost(words.get(index)?);
        let number = |index: usize| words.get(index)?.parse::<u64>().ok();
        Some(match (*words.first()?, words.len()) {
            ("run", 4) => Self::Run {
                id: words[1].parse().ok()?,
                n: words[2].to_owned(),
                solver: words[3].parse().ok()?,
            },
            ("given", 4) => Self::Given {
                seconds: seconds(1)?,
                host: words[2].to_owned(),
                bytes: number(3)?,
            },
            ("planned", 3) => Self::Planned {
                attempt: attempt()?,
                first_q: number(2)?,
            },
            ("assigned", 8) => Self::Assigned {
                attempt: attempt()?,
                job: Job::parse(&words[2..6])?,
                host: words[6].to_owned(),
                room: number(7)?,
            },
            ("taking", 5) => Self::Taking {
                attempt: attempt()?,
                bytes: number(2)?,
                seconds: seconds(3)?,
                lines: number(4)?,
            },
            ("taken", 2) => Self::Taken {
                attempt: attempt()?,
            },
            ("ended", 4..) => Self::Ended {
                attempt: attempt()?,
                seconds: seconds(2)?,
                ending: Ending::parse(&words[3..])?,
            },
            ("lost", 2) => Self::Lost {
                attempt: attempt()?,
            },
            ("retired", 2) => Self::Retired {
                attempt: attempt()?,
            },
            ("answer", 4..) => Self::Answer {
                attempt: attempt()?,
                seconds: seconds(2)?,
                line: words[3..].join(" "),
            },
            ("aborted", 1) => Self::Aborted,
            _ => return None,
        })
    }
}

/// The line a run keeps as its answer: `n: a b ...`, every part a decimal,
/// which [`kept_parts`] reads back.
#[must_use]
pub fn answer_line(n: &BigUint, parts: &[BigUint]) -> String {
    let parts: Vec<String> = parts.iter().map(BigUint::to_string).collect();
    format!("{n}: {}", parts.join(" "))
}

/// The parts an answer holds, if it is `n: a b ...` with two or more
/// proper parts whose product is `n`. Whether a part is prime is not said.
pub fn kept_parts(text: &str, n: &BigUint) -> Option<Vec<BigUint>> {
    let line = text.trim();
    if line.contains(['\n', '\r']) {
        return None;
    }
    let (number, factors) = line.split_once(':')?;
    if number.parse::<BigUint>().ok()? != *n {
        return None;
    }
    let mut product = BigUint::one();
    let mut parts = Vec::new();
    for factor in factors.split_whitespace() {
        let factor = factor.parse::<BigUint>().ok()?;
        if factor <= BigUint::one() || factor > *n {
            return None;
        }
        product = product.mul(&factor);
        if product > *n {
            return None;
        }
        parts.push(factor);
    }
    (product == *n && parts.len() >= 2).then_some(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_parts_are_believed_only_when_they_multiply_back() {
        let n = BigUint::from_u64(8_051);
        assert_eq!(
            kept_parts("8051: 83 97\n", &n),
            Some(vec![BigUint::from_u64(83), BigUint::from_u64(97)])
        );
        // Proper and multiplying back, and not prime: a part to take on.
        assert_eq!(kept_parts("8051: 1 83 97\n", &n), None, "one is no part");
        for wrong in [
            "",
            "8051:\n",
            "8051: 1 8051\n",
            "8051: 83 96\n",
            "8051: 83\n",
            "8051: 8051\n",
            "8052: 83 97\n",
            "8051: 83 x\n",
            "8051: 83 97\naborted",
            "8051: 83 97\ranswer",
            "8051: 83 97 97 97 97\n",
        ] {
            assert_eq!(kept_parts(wrong, &n), None, "`{wrong}` was believed");
        }
    }

    #[test]
    fn a_run_identity_reads_back() {
        let id = RunId(0x0123_4567_89ab_cdef_0123_4567_89ab_cdef);
        assert_eq!(id.to_string().parse(), Ok(id));
        assert!("short".parse::<RunId>().is_err());
    }

    #[test]
    fn every_kind_reads_back() {
        for kind in [
            Kind::Search { lo: 0, hi: 2_000 },
            Kind::Race,
            Kind::Sieve { a: 100, b: 200 },
            Kind::Forecast { lines: 77 },
            Kind::Gather,
            Kind::Sequence {
                slice: 3,
                terms: 64,
            },
            Kind::Generators { terms: 64 },
            Kind::Solution { slice: 3 },
            Kind::Batch,
            Kind::Lane { lane: 2, of: 4 },
        ] {
            assert_eq!(kind.to_string().parse(), Ok(kind), "{kind}");
        }
        assert!("sieve 1".parse::<Kind>().is_err());
        assert!("nothing 1 2".parse::<Kind>().is_err());
    }

    #[test]
    fn an_ill_formed_kind_or_solver_is_not_read() {
        for text in [
            "sieve 200 100",
            "sieve 100 100",
            "search 5 5",
            "lane 0 2",
            "lane 3 2",
        ] {
            assert!(text.parse::<Kind>().is_err(), "`{text}` was read");
        }
        assert_eq!(
            Kind::Sieve { a: 200, b: 100 }.check(),
            Err("a sieve over no q")
        );
        assert!("wiedemann:0".parse::<Solver>().is_err());
        assert_eq!("wiedemann:4".parse(), Ok(Solver::Wiedemann { slices: 4 }));
    }

    #[test]
    fn a_cost_is_a_count_or_unknown() {
        for text in [
            "ended 1 -1.00 dropped",
            "ended 1 inf dropped",
            "given x a 0",
        ] {
            assert_eq!(Line::parse(text), None, "`{text}` was read");
        }
        assert!(Line::parse("ended 1 NaN dropped").is_some());
        assert!(Header::parse("# run 0123456789abcdef0123456789abcdef n 91 attempt 1 job sieve 1 2 0 host a user-seconds -2 lines 0").is_none());
    }

    #[test]
    fn an_ending_takes_all_its_words() {
        for text in [
            "ended 1 0.00 dropped now",
            "ended 1 0.00 no-space 5 6",
            "ended 1 0.00 not-enough yet",
            "ended 1 0.00 shortfall 9",
            "ended 1 0.00 shortfall 9 12 1",
            "ended 1 0.00 forecast 1 2 3 4",
            "ended 1 0.00 abandoned ship",
            "ended 1 0.00 forecast 1 2",
        ] {
            assert_eq!(Line::parse(text), None, "`{text}` was read");
        }
    }

    #[test]
    fn a_header_reads_back() {
        let header = Header {
            run: RunId(0xabc),
            n: "91".to_owned(),
            attempt: 7,
            job: Job {
                kind: Kind::Sieve { a: 100, b: 200 },
                over: 3,
            },
            host: "baase".to_owned(),
            seconds: 12.5,
            lines: 900,
        };
        assert_eq!(Header::parse(&header.to_string()), Some(header));
        assert_eq!(Header::parse("# run nothing"), None);
    }

    #[test]
    fn every_journal_line_reads_back() {
        let job = Job {
            kind: Kind::Gather,
            over: 9,
        };
        let endings = [
            Ending::Dropped,
            Ending::NoSpace { room: 50 },
            Ending::Failed {
                why: "the matrix is not readable".to_owned(),
            },
            Ending::NotEnough,
            Ending::Shortfall {
                rows: 9,
                columns: 12,
            },
            Ending::Forecast {
                seen: 10,
                found: 9,
                needed: 20,
            },
            Ending::Abandoned,
        ];
        let mut lines = vec![
            Line::Run {
                id: RunId(5),
                n: "91".to_owned(),
                solver: Solver::Wiedemann { slices: 4 },
            },
            Line::Given {
                seconds: 1.5,
                host: "a".to_owned(),
                bytes: 12,
            },
            Line::Planned {
                attempt: 0,
                first_q: 100,
            },
            Line::Assigned {
                attempt: 1,
                job,
                host: "a".to_owned(),
                room: 300,
            },
            Line::Taking {
                attempt: 1,
                bytes: 200,
                seconds: 2.5,
                lines: 64,
            },
            Line::Taken { attempt: 1 },
            Line::Lost { attempt: 2 },
            Line::Retired { attempt: 3 },
            Line::Answer {
                attempt: 4,
                seconds: 3.5,
                line: "91: 7 13".to_owned(),
            },
        ];
        lines.extend(endings.map(|ending| Line::Ended {
            attempt: 2,
            seconds: 1.25,
            ending,
        }));
        for line in lines {
            assert_eq!(Line::parse(&line.to_string()), Some(line.clone()), "{line}");
        }
        assert_eq!(Line::parse("assigned 1"), None);
    }

    #[test]
    fn a_reason_stays_on_its_line() {
        let ending = Ending::Failed {
            why: "two\nlines".to_owned(),
        };
        let line = Line::Ended {
            attempt: 1,
            seconds: 0.0,
            ending,
        };
        assert_eq!(line.to_string().lines().count(), 1);
    }
}
