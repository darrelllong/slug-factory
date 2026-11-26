//! The conversation over a session's pipe (RUN-PROTOCOL.md, section 4):
//! lines, one request and one reply at a time. Data does not cross it:
//! inputs and outputs are files in the run's directory, which every host
//! sees.

use crate::gnfs::config::CONFIG;
use std::fmt;
use std::io::{BufRead, Read};

use super::protocol::{Said, Say};
use super::record::{cost, Ending, Header, Job};

/// The most bytes a line of the protocol may hold: the configuration's
/// `run.line_bytes_most`, under the name callers know.
pub const LINE_BYTES_MOST: u64 = CONFIG.run.line_bytes_most;

/// What the coordinator says, as a line.
impl fmt::Display for Say {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Job {
                k,
                job,
                room,
                inputs,
            } => {
                write!(f, "job {k} {job} {room}")?;
                inputs.iter().try_for_each(|name| write!(f, " {name}"))
            }
            Self::Drop(k) => write!(f, "drop {k}"),
            Self::Stop => f.write_str("stop"),
            Self::Plan(names) => {
                f.write_str("plan")?;
                names.iter().try_for_each(|name| write!(f, " {name}"))
            }
        }
    }
}

impl Say {
    /// The line's request, or `None` where the line is not one.
    #[must_use]
    pub fn parse(line: &str) -> Option<Self> {
        let words: Vec<&str> = line.split_whitespace().collect();
        let number = |index: usize| words.get(index)?.parse::<u64>().ok();
        Some(match *words.first()? {
            "job" if words.len() >= 7 => Self::Job {
                k: number(1)?,
                job: Job::parse(&words[2..6])?,
                room: number(6)?,
                inputs: words[7..].iter().map(|&name| name.to_owned()).collect(),
            },
            "drop" if words.len() == 2 => Self::Drop(number(1)?),
            "stop" if words.len() == 1 => Self::Stop,
            "plan" => Self::Plan(words[1..].iter().map(|&name| name.to_owned()).collect()),
            _ => return None,
        })
    }
}

/// What a worker says, as a line.
impl fmt::Display for Said {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Have { header, bytes } => write!(f, "have {bytes} {header}"),
            Self::Ready => f.write_str("ready"),
            Self::Done {
                k,
                bytes,
                seconds,
                lines,
            } => write!(f, "done {k} {bytes} {seconds} {lines}"),
            Self::Ended { k, seconds, ending } => write!(f, "ended {k} {seconds} {ending}"),
            Self::WantsMore {
                k,
                bytes,
                seconds,
                terms,
            } => write!(f, "wants-more {k} {bytes} {seconds} {terms}"),
            Self::Answer { k, line, seconds } => write!(f, "answer {k} {seconds} {line}"),
            Self::Closed => f.write_str("closed"),
        }
    }
}

impl Said {
    /// The line's reply, or `None` where the line is not one.
    #[must_use]
    pub fn parse(line: &str) -> Option<Self> {
        let words: Vec<&str> = line.split_whitespace().collect();
        let number = |index: usize| words.get(index)?.parse::<u64>().ok();
        let seconds = |index: usize| cost(words.get(index)?);
        Some(match *words.first()? {
            "have" if words.len() >= 3 => {
                let (_, rest) = line.split_once(' ')?;
                let (bytes, header) = rest.split_once(' ')?;
                Self::Have {
                    header: Header::parse(header)?,
                    bytes: bytes.parse().ok()?,
                }
            }
            "ready" if words.len() == 1 => Self::Ready,
            "done" if words.len() == 5 => Self::Done {
                k: number(1)?,
                bytes: number(2)?,
                seconds: seconds(3)?,
                lines: number(4)?,
            },
            "ended" if words.len() >= 4 => Self::Ended {
                k: number(1)?,
                seconds: seconds(2)?,
                ending: Ending::parse(&words[3..])?,
            },
            "wants-more" if words.len() == 5 => Self::WantsMore {
                k: number(1)?,
                bytes: number(2)?,
                seconds: seconds(3)?,
                terms: number(4)?,
            },
            "answer" if words.len() >= 4 => Self::Answer {
                k: number(1)?,
                seconds: seconds(2)?,
                line: words[3..].join(" "),
            },
            "closed" if words.len() == 1 => Self::Closed,
            _ => return None,
        })
    }
}

/// The next line of `input` into `line`, without its end, or `None` at
/// the input's end.
///
/// # Errors
///
/// The read failed, or the line passed `CONFIG.run.line_bytes_most` without ending,
/// which ends the conversation: the rest of it cannot be read as lines.
pub fn read_line(input: &mut impl BufRead, line: &mut String) -> std::io::Result<Option<()>> {
    line.clear();
    let read = input
        .by_ref()
        .take(CONFIG.run.line_bytes_most)
        .read_line(line)?;
    if read == 0 {
        return Ok(None);
    }
    if !line.ends_with('\n') && read as u64 == CONFIG.run.line_bytes_most {
        return Err(std::io::Error::other(format!(
            "a line past {} bytes, which no message of the protocol is",
            CONFIG.run.line_bytes_most
        )));
    }
    while line.ends_with(['\n', '\r']) {
        line.pop();
    }
    Ok(Some(()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::record::{Kind, Line, RunId};

    /// Costs survive both the pipe and the journal, including sub-centisecond
    /// work. NaN means an unknown cost.
    #[test]
    fn costs_survive_the_pipe_and_records() {
        for seconds in [
            0.0,
            -0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            0.000_001,
            1.234_567_890_123_456_7,
            f64::MAX,
            f64::NAN,
        ] {
            let same_cost = |read: f64| {
                if seconds.is_nan() {
                    assert!(read.is_nan());
                } else {
                    assert_eq!(
                        read.to_bits(),
                        seconds.to_bits(),
                        "{seconds:?} became {read:?}"
                    );
                }
            };
            let header = Header {
                run: RunId(5),
                n: "91".to_owned(),
                attempt: 3,
                job: Job {
                    kind: Kind::Gather,
                    over: 2,
                },
                host: "a".to_owned(),
                seconds,
                lines: 12,
            };
            same_cost(Header::parse(&header.to_string()).unwrap().seconds);
            for said in [
                Said::Have { header, bytes: 77 },
                Said::Done {
                    k: 3,
                    bytes: 200,
                    seconds,
                    lines: 12,
                },
                Said::Ended {
                    k: 3,
                    seconds,
                    ending: Ending::NotEnough,
                },
                Said::WantsMore {
                    k: 3,
                    bytes: 200,
                    seconds,
                    terms: 128,
                },
                Said::Answer {
                    k: 3,
                    line: "91: 7 13".to_owned(),
                    seconds,
                },
            ] {
                let read = match Said::parse(&said.to_string()).unwrap() {
                    Said::Have { header, .. } => header.seconds,
                    Said::Done { seconds, .. }
                    | Said::Ended { seconds, .. }
                    | Said::WantsMore { seconds, .. }
                    | Said::Answer { seconds, .. } => seconds,
                    other => panic!("wrong reply: {other:?}"),
                };
                same_cost(read);
            }
            for line in [
                Line::Given {
                    seconds,
                    host: "a".to_owned(),
                    bytes: 12,
                },
                Line::Taking {
                    attempt: 3,
                    bytes: 200,
                    seconds,
                    lines: 12,
                },
                Line::Ended {
                    attempt: 3,
                    seconds,
                    ending: Ending::NotEnough,
                },
                Line::Answer {
                    attempt: 3,
                    seconds,
                    line: "91: 7 13".to_owned(),
                },
            ] {
                let read = match Line::parse(&line.to_string()).unwrap() {
                    Line::Given { seconds, .. }
                    | Line::Taking { seconds, .. }
                    | Line::Ended { seconds, .. }
                    | Line::Answer { seconds, .. } => seconds,
                    other => panic!("wrong journal line: {other:?}"),
                };
                same_cost(read);
            }
        }
        // Existing two-decimal records remain readable.
        assert!(matches!(Said::parse("done 3 200 1.50 12"),
            Some(Said::Done { seconds, .. }) if seconds == 1.5));
        for bad in ["-1.00", "inf", "-inf"] {
            assert!(Said::parse(&format!("done 3 200 {bad} 12")).is_none());
        }
    }

    #[test]
    fn every_line_reads_back() {
        let job = Job {
            kind: Kind::Sieve { a: 100, b: 200 },
            over: 2,
        };
        for say in [
            Say::Job {
                k: 3,
                job,
                room: 300,
                inputs: Vec::new(),
            },
            Say::Job {
                k: 4,
                job: Job {
                    kind: Kind::Gather,
                    over: 3,
                },
                room: 5,
                inputs: vec!["outputs/3/out.rel".to_owned(), "outputs/4".to_owned()],
            },
            Say::Drop(7),
            Say::Stop,
            Say::Plan(vec!["outputs/0/pair.poly".to_owned()]),
        ] {
            assert_eq!(Say::parse(&say.to_string()), Some(say.clone()), "{say}");
        }
        let header = Header {
            run: RunId(5),
            n: "91".to_owned(),
            attempt: 3,
            job,
            host: "a".to_owned(),
            seconds: 1.5,
            lines: 12,
        };
        for said in [
            Said::Have { header, bytes: 77 },
            Said::Ready,
            Said::Done {
                k: 3,
                bytes: 200,
                seconds: 2.5,
                lines: 12,
            },
            Said::Ended {
                k: 3,
                seconds: 1.5,
                ending: Ending::NoSpace { room: 100 },
            },
            Said::Ended {
                k: 3,
                seconds: 1.5,
                ending: Ending::Failed {
                    why: "the matrix is short".to_owned(),
                },
            },
            Said::WantsMore {
                k: 3,
                bytes: 200,
                seconds: 1.5,
                terms: 128,
            },
            Said::Answer {
                k: 3,
                line: "91: 7 13".to_owned(),
                seconds: 1.5,
            },
            Said::Closed,
        ] {
            assert_eq!(Said::parse(&said.to_string()), Some(said.clone()), "{said}");
        }
        assert_eq!(Say::parse("nonsense"), None);
        assert_eq!(Said::parse("done 1"), None);
        assert_eq!(Say::parse("job 1 sieve 9 3 0 100"), None);
    }
}
