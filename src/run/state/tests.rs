//! The fold's admission: what a journal may say next.

use super::super::record::{Kind, Line, RunId, Solver};
use super::*;

fn run_line() -> Line {
    Line::Run {
        id: RunId(5),
        n: "91".to_owned(),
        solver: Solver::Lanczos,
    }
}

fn assigned(attempt: Attempt, kind: Kind, over: Attempt) -> Line {
    Line::Assigned {
        attempt,
        job: Job { kind, over },
        host: "a".to_owned(),
        room: 1_000,
    }
}

fn taking(attempt: Attempt, bytes: u64, lines: u64) -> [Line; 2] {
    [
        Line::Taking {
            attempt,
            bytes,
            seconds: 1.0,
            lines,
        },
        Line::Taken { attempt },
    ]
}

/// The journal of a run under Lanczos from its plan to its answer
/// `answer`, after the run's line: the plan given, one interval kept, the
/// forecast that said enough, the gather, and the lane that answered.
pub(crate) fn to_the_answer(answer: &str) -> Vec<Line> {
    let mut lines = vec![
        Line::Given {
            seconds: 0.0,
            host: "a".to_owned(),
            bytes: 10,
        },
        Line::Planned {
            attempt: 0,
            first_q: 100,
        },
        assigned(1, Kind::Sieve { a: 100, b: 200 }, 0),
    ];
    lines.extend(taking(1, 500, 40));
    lines.push(assigned(2, Kind::Forecast { lines: 40 }, 0));
    lines.push(Line::Ended {
        attempt: 2,
        seconds: 1.0,
        ending: Ending::Forecast {
            seen: 40,
            found: 40,
            needed: 30,
        },
    });
    lines.push(assigned(3, Kind::Gather, 2));
    lines.extend(taking(3, 300, 0));
    lines.push(assigned(4, Kind::Lane { lane: 1, of: 1 }, 3));
    lines.push(Line::Answer {
        attempt: 4,
        seconds: 2.0,
        line: answer.to_owned(),
    });
    lines
}

/// A whole legal journal, from the run's line to its answer.
fn legal() -> Vec<Line> {
    let mut lines = vec![run_line()];
    lines.extend(to_the_answer("91: 7 13"));
    lines
}

/// The fold of `prefix` with `line` after it: what the run says of it.
fn after(prefix: &[Line], line: Line) -> Result<(), String> {
    Run::fold(prefix).expect("a legal prefix").apply(&line)
}

#[test]
fn a_legal_journal_folds_whole_and_by_every_prefix() {
    let lines = legal();
    for end in 0..=lines.len() {
        let run = Run::fold(&lines[..end]).unwrap_or_else(|rejected| panic!("{rejected}"));
        assert_eq!(
            run.next_attempt(),
            1 + run.attempts().keys().filter(|&&k| k > 0).count() as u64
        );
    }
    let run = Run::fold(&lines).expect("legal");
    assert_eq!(run.phase, Phase::Answered("91: 7 13".to_owned()));
    assert_eq!((run.results, run.other, run.lines), (500, 310, 40));
    assert_eq!(run.cost().seconds, 5.0);
}

#[test]
fn the_runs_line_comes_first_and_once() {
    let lines = legal();
    let rejected = Run::fold(&lines[1..]).expect_err("no run");
    assert_eq!(rejected.line, 1);
    assert_eq!(rejected.why, "before the run's line");
    assert!(after(&lines[..3], run_line()).is_err(), "twice");
    for (n, solver) in [
        ("x", Solver::Lanczos),
        ("1", Solver::Lanczos),
        ("91", Solver::Wiedemann { slices: 0 }),
    ] {
        let line = Line::Run {
            id: RunId(5),
            n: n.to_owned(),
            solver,
        };
        assert!(Run::fold(&[line]).is_err(), "{n} {solver}");
    }
}

#[test]
fn a_line_on_an_attempt_not_in_the_state_it_moves_from_is_refused() {
    let lines = legal();
    // An orphan `taken`, and a take committed twice.
    assert_eq!(
        after(&lines[..1], Line::Taken { attempt: 1 }),
        Err("attempt 1 was never assigned".to_owned())
    );
    let [first, _] = taking(1, 500, 40);
    assert_eq!(
        after(&lines[..5], first),
        Err("attempt 1 is decided".to_owned())
    );
    assert!(
        after(&lines[..4], Line::Taken { attempt: 1 }).is_err(),
        "taken before taking"
    );
    assert!(
        after(&lines[..5], Line::Lost { attempt: 1 }).is_err(),
        "lost after taking"
    );
    assert!(
        after(&lines[..5], Line::Retired { attempt: 1 }).is_err(),
        "retired before kept"
    );
    assert!(after(&lines[..6], Line::Retired { attempt: 1 }).is_ok());
    assert_eq!(
        after(&lines[..6], Line::Retired { attempt: 0 }),
        Err("the plan is not retired".to_owned())
    );
    assert!(
        after(
            &lines[..6],
            Line::Planned {
                attempt: 0,
                first_q: 1
            }
        )
        .is_err(),
        "planned twice"
    );
}

#[test]
fn attempts_are_numbered_in_order_over_what_they_derive_from() {
    let lines = legal();
    let sieve = Kind::Sieve { a: 200, b: 300 };
    // Through attempt 1 kept: 2 is next.
    assert_eq!(
        after(&lines[..6], assigned(3, sieve, 0)),
        Err("attempt 3 is out of order, 2 being next".to_owned())
    );
    assert!(
        after(&lines[..6], assigned(1, sieve, 0)).is_err(),
        "assigned twice"
    );
    assert!(
        after(&lines[..6], assigned(2, sieve, 1)).is_err(),
        "a sieve over a sieve"
    );
    assert!(
        after(&lines[..1], assigned(1, sieve, 0)).is_err(),
        "a sieve before the plan"
    );
    assert!(
        after(&lines[..6], assigned(2, Kind::Gather, 1)).is_err(),
        "a gather over a sieve"
    );
    assert!(
        after(&lines[..7], assigned(3, Kind::Gather, 2)).is_err(),
        "over a forecast still running"
    );
    assert!(after(&lines[..8], assigned(3, Kind::Gather, 2)).is_ok());
    assert!(
        after(&lines[..8], assigned(3, Kind::Lane { lane: 1, of: 1 }, 2)).is_err(),
        "a lane over a forecast"
    );
    assert!(
        after(&lines[..11], assigned(4, Kind::Batch, 3)).is_ok(),
        "the solve's stages over the gather"
    );
    assert!(
        after(&lines[..11], assigned(4, Kind::Lane { lane: 2, of: 1 }, 3)).is_err(),
        "ill formed"
    );
    assert!(after(&lines[..6], assigned(2, Kind::Sieve { a: 300, b: 200 }, 0)).is_err());
    let two_words = Line::Assigned {
        attempt: 2,
        job: Job {
            kind: sieve,
            over: 0,
        },
        host: "two words".to_owned(),
        room: 0,
    };
    assert!(after(&lines[..6], two_words).is_err());
}

#[test]
fn an_ending_fits_its_job_and_an_answer_its_number() {
    let lines = legal();
    let forecast = Ending::Forecast {
        seen: 1,
        found: 1,
        needed: 1,
    };
    let ended = |attempt, ending| Line::Ended {
        attempt,
        seconds: 0.0,
        ending,
    };
    assert!(
        after(&lines[..4], ended(1, forecast.clone())).is_err(),
        "a sieve's forecast"
    );
    assert!(
        after(&lines[..4], ended(1, Ending::NotEnough)).is_err(),
        "a sieve's not-enough"
    );
    let shortfall = Ending::Shortfall {
        rows: 9,
        columns: 12,
    };
    assert!(
        after(&lines[..4], ended(1, shortfall.clone())).is_err(),
        "a sieve's shortfall"
    );
    assert!(after(&lines[..9], ended(3, shortfall)).is_ok());
    assert!(after(&lines[..4], ended(1, Ending::Dropped)).is_ok());
    assert!(after(&lines[..7], ended(2, forecast)).is_ok());
    assert!(after(&lines[..7], ended(2, Ending::Abandoned)).is_ok());
    let answer = |attempt, line: &str| Line::Answer {
        attempt,
        seconds: 0.0,
        line: line.to_owned(),
    };
    assert!(after(&lines[..12], answer(4, "91: 7 14")).is_err(), "not n");
    assert!(
        after(&lines[..9], answer(3, "91: 7 13")).is_err(),
        "a gather's answer"
    );
    assert!(after(&lines[..12], answer(4, "91: 7 13")).is_ok());
}

#[test]
fn nothing_follows_the_end() {
    let lines = legal();
    assert_eq!(
        after(&lines, Line::Aborted),
        Err("the run has ended".to_owned())
    );
    let mut aborted = lines[..5].to_vec();
    aborted.push(Line::Aborted);
    assert!(after(&aborted, Line::Taken { attempt: 1 }).is_err());
    assert!(after(&lines[..5], Line::Aborted).is_ok());
}

#[test]
fn a_cost_is_a_count_or_unknown_and_bytes_fit() {
    let lines = legal();
    for seconds in [-1.0, f64::INFINITY] {
        let line = Line::Taking {
            attempt: 1,
            bytes: 1,
            seconds,
            lines: 1,
        };
        assert!(after(&lines[..4], line).is_err(), "{seconds}");
    }
    let unknown = Line::Ended {
        attempt: 1,
        seconds: f64::NAN,
        ending: Ending::Abandoned,
    };
    assert!(after(&lines[..4], unknown).is_ok());
    let mut past = lines[..4].to_vec();
    past.extend(taking(1, u64::MAX, u64::MAX));
    past.push(assigned(2, Kind::Sieve { a: 200, b: 300 }, 0));
    let [more, _] = taking(2, 1, 0);
    assert_eq!(
        after(&past, more),
        Err("the bytes held pass a u64".to_owned())
    );
    let [more, _] = taking(2, 0, 1);
    assert!(after(&past, more).is_err(), "the lines too");
}

#[test]
fn a_rejection_names_its_line() {
    let mut lines = legal();
    lines.insert(2, Line::Taken { attempt: 1 });
    let rejected = Run::fold(&lines).expect_err("an orphan");
    assert_eq!(
        rejected.to_string(),
        "line 3, `taken 1`: attempt 1 was never assigned"
    );
}

/// A gather whose matrix came up short returns the run to sieving, and
/// says how many relations beyond those it read the next forecast waits
/// for: the rows its test of readiness wanted, or what the sieve finds
/// in the seconds the gather took, whichever is more. A gather that
/// measured nothing waits for one.
#[test]
fn a_short_matrix_says_how_far_its_retry_waits() {
    // One interval kept, 40 relations in a second, and the gather
    // assigned over them.
    let lines = legal()[..9].to_vec();
    let retry = |seconds: f64, ending: Ending| {
        let mut run = Run::fold(&lines).expect("legal");
        let ended = Line::Ended {
            attempt: 3,
            seconds,
            ending,
        };
        run.apply(&ended).expect("a gather's ending");
        assert_eq!(run.phase, Phase::Sieving);
        run.ask.retry
    };
    let short = |rows: u64| Ending::Shortfall { rows, columns: 12 };
    // Four rows short, at no cost and at a cost unknown.
    assert_eq!(retry(0.0, short(9)), 44);
    assert_eq!(retry(f64::NAN, short(9)), 44);
    // Half a second of the sieve is 20 relations, more than the four.
    assert_eq!(retry(0.5, short(9)), 60);
    // Thirteen rows short is more than the 20 only past them.
    assert_eq!(retry(0.5, short(0)), 60);
    assert_eq!(retry(0.25, short(0)), 53);
    // More rows than the columns need is no shortfall measured.
    assert_eq!(retry(0.0, short(13)), 41);
    assert_eq!(retry(3.0, Ending::NotEnough), 41);
}

/// The retry's wait is counted from the relations the short gather was
/// given: those in the results when it was assigned, not those of the
/// forecast before it, nor those in hand when it ended. And once a
/// gather has come up short a forecast refuses no gather.
#[test]
fn a_retry_waits_from_what_its_gather_was_given_and_no_forecast_refuses_it() {
    let sieve = |attempt: Attempt, a: u64| assigned(attempt, Kind::Sieve { a, b: a + 100 }, 0);
    let forecast = |attempt: Attempt, seen: u64, found: u64| Line::Ended {
        attempt,
        seconds: 0.0,
        ending: Ending::Forecast {
            seen,
            found,
            needed: 90,
        },
    };
    let mut lines = vec![
        run_line(),
        Line::Given {
            seconds: 0.0,
            host: "a".to_owned(),
            bytes: 10,
        },
        Line::Planned {
            attempt: 0,
            first_q: 100,
        },
        sieve(1, 100),
    ];
    // A hundred relations, and the forecast asked over them.
    lines.extend(taking(1, 500, 100));
    lines.push(assigned(2, Kind::Forecast { lines: 100 }, 0));
    // Twenty more land before the forecast says enough and the gather is
    // assigned, fifteen more while the gather runs.
    lines.push(sieve(3, 200));
    lines.extend(taking(3, 100, 20));
    lines.push(forecast(2, 100, 100));
    lines.push(assigned(4, Kind::Gather, 2));
    lines.push(sieve(5, 300));
    lines.extend(taking(5, 100, 15));
    // The matrix of the 120 is four rows short.
    lines.push(Line::Ended {
        attempt: 4,
        seconds: 0.0,
        ending: Ending::Shortfall {
            rows: 9,
            columns: 12,
        },
    });
    let mut run = Run::fold(&lines).expect("legal");
    assert_eq!((run.ask.asked, run.lines), (100, 135));
    assert_eq!(run.ask.retry, 124);
    assert_eq!(run.phase, Phase::Sieving);
    // A forecast that now finds the need unmet refuses nothing.
    run.apply(&assigned(6, Kind::Forecast { lines: 135 }, 0))
        .expect("a forecast");
    run.apply(&forecast(6, 135, 80)).expect("its numbers");
    assert_eq!(run.phase, Phase::Gathering { forecast: 6 });
}

/// A first forecast has no growth to read, and its due point is its own
/// shortfall in lines, as if each to come were a new relation: an
/// optimistic target by its own estimates, and no bound. The second
/// reads the growth between the two. A run from a first special
/// `q` of 1 asked its first forecast over 9 036 lines of which 1 014 were
/// distinct, the smallest `q` finding one relation many times over; that
/// share carried to the need put the next ask at 155 million lines, and
/// the run sieved on past twice its need.
#[test]
fn a_first_forecast_is_due_again_at_its_own_shortfall_in_lines() {
    let forecast = |attempt: Attempt, seen: u64, found: u64, needed: u64| Line::Ended {
        attempt,
        seconds: 0.0,
        ending: Ending::Forecast {
            seen,
            found,
            needed,
        },
    };
    let mut lines = vec![
        run_line(),
        Line::Given {
            seconds: 0.0,
            host: "a".to_owned(),
            bytes: 10,
        },
        Line::Planned {
            attempt: 0,
            first_q: 1,
        },
        assigned(1, Kind::Sieve { a: 1, b: 6 }, 0),
    ];
    lines.extend(taking(1, 500, 9_032));
    lines.push(assigned(2, Kind::Forecast { lines: 9_032 }, 0));
    lines.push(forecast(2, 9_036, 1_014, 17_457_680));
    let run = Run::fold(&lines).expect("legal");
    assert_eq!(run.ask.predicted, 9_032 + (17_457_680 - 1_014));
    assert!(run.ask.optimistic, "not where enough is expected");
    // The harvest at that point, and the forecast over it: 11 million
    // distinct, and the growth since the first says where the rest lie.
    lines.push(assigned(3, Kind::Sieve { a: 6, b: 200_000 }, 0));
    lines.extend(taking(3, 500, 17_456_666));
    lines.push(assigned(4, Kind::Forecast { lines: 17_465_698 }, 0));
    lines.push(forecast(4, 17_465_700, 11_000_000, 17_500_000));
    let run = Run::fold(&lines).expect("legal");
    let (seen, found) = (17_465_700 - 9_036, 11_000_000 - 1_014);
    assert_eq!(
        run.ask.predicted,
        17_465_698 + (17_500_000 - 11_000_000) * seen / found
    );
    assert!(!run.ask.optimistic);
    assert_eq!(run.phase, Phase::Sieving);
}

#[test]
fn a_forecast_past_a_u64_is_never_due() {
    let mut lines = legal()[..7].to_vec();
    lines.push(Line::Ended {
        attempt: 2,
        seconds: 0.0,
        ending: Ending::Forecast {
            seen: u64::MAX,
            found: 1,
            needed: u64::MAX,
        },
    });
    let run = Run::fold(&lines).expect("legal");
    assert_eq!(run.ask.predicted, u64::MAX);
    assert_eq!(run.phase, Phase::Sieving);
}

#[test]
fn given_and_assigned_hosts_are_single_safe_path_components() {
    for host in [
        "",
        "a\n",
        " a",
        "a b",
        ".",
        "..",
        "a/b",
        "-oProxyCommand=x",
        "a\0b",
    ] {
        let given = Line::Given {
            seconds: 0.0,
            host: host.to_owned(),
            bytes: 0,
        };
        assert!(after(&[run_line()], given).is_err(), "given {host:?}");
        let assigned = Line::Assigned {
            attempt: 1,
            host: host.to_owned(),
            room: 0,
            job: Job {
                kind: Kind::Race,
                over: 0,
            },
        };
        assert!(after(&[run_line()], assigned).is_err(), "assigned {host:?}");
    }
}

#[test]
fn an_answer_cannot_inject_another_journal_line() {
    let mut lines = legal();
    lines.pop();
    for line in [
        "\n91: 7 13",
        "91: 7 13\n",
        "91: 7 13\naborted",
        "91: 7 13\r",
    ] {
        assert!(after(
            &lines,
            Line::Answer {
                attempt: 4,
                seconds: 1.0,
                line: line.into()
            }
        )
        .is_err());
    }
}

#[test]
fn a_given_plan_cannot_replace_work_already_started() {
    let mut run =
        Run::fold(&[run_line(), assigned(1, Kind::Search { lo: 0, hi: 100 }, 0)]).unwrap();
    let before = run.clone();
    assert!(run
        .apply(&Line::Given {
            seconds: 0.0,
            host: "a".to_owned(),
            bytes: 1,
        })
        .is_err());
    assert_eq!(run, before);
}
