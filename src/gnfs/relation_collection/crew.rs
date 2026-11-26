//! The crew is the sieving threads of a collection. Rounds of special `q`
//! are put on a board, each thread takes a share of the earliest round, and
//! a round is whole when every share of it is done.

use super::super::config::CONFIG;
use super::super::factor_bases::{AlgebraicPrime, Bases};
use super::super::lattice_sieve::{Scratch, STEP_BATCH};
use super::super::polynomial_pair::PolynomialPair;
use super::{attempt_lattices, LatticeOutcome, LatticeSievePlan};
use crate::progress::Observer;
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};

/// The sieving threads of one harvest and the rounds they work through.
///
/// A round is a batch of special `q` and a place for each one's outcome.
/// The threads take `q` a few at a time from the earliest round that has
/// any left, because the cost of a lattice varies by more than an order
/// of magnitude, and the harvest takes the rounds back whole, in order.
#[derive(Default)]
pub(super) struct Crew {
    board: Mutex<Board>,
    /// There is a `q` to take, or the crew is dismissed.
    work: Condvar,
    /// A round is whole, the crew has begun the last round on the board, or
    /// a thread has fallen.
    whole: Condvar,
}

#[derive(Default)]
pub(super) struct Board {
    pub(super) rounds: VecDeque<Round>,
    /// The rounds taken back so far, which is the first round's number.
    taken_back: usize,
    pub(super) dismissed: bool,
    /// A sieving thread panicked, and its round will never be whole.
    pub(super) fallen: bool,
    /// A thread saw the run called off and dismissed the crew: the harvest
    /// stops waiting for rounds and keeps the ones merged. A share still
    /// held finishes, and may make its round whole, but a round not whole
    /// when the harvest asked is dropped with what its shares built.
    pub(super) called_off: bool,
    /// Threads waiting for a round, written under the lock before the wait
    /// releases it: a test that reads one knows the thread is in the wait.
    #[cfg(test)]
    pub(super) waiting: usize,
}

/// What the harvest gets asking for its earliest round.
pub(super) enum Earliest {
    /// The round's outcomes, in the order of its `q`.
    Whole(Vec<LatticeOutcome>),
    /// The crew has begun every round on the board, and the harvest said
    /// it has another to give.
    Begun,
    /// The run was called off and the crew dismissed while the earliest
    /// round was not whole: the harvest stops waiting for it and keeps the
    /// rounds merged before it; what the held shares still finish is
    /// dropped.
    Off,
}

pub(super) struct Round {
    batch: Vec<AlgebraicPrime>,
    /// The `q` handed out so far.
    pub(super) handed: usize,
    /// The threads the round is shared among.
    workers: usize,
    pub(super) outcomes: Vec<Option<LatticeOutcome>>,
    /// The `q` whose outcomes are still to come.
    pub(super) pending: usize,
}

impl Crew {
    /// The board, poisoned or not: a thread that panicked holding it
    /// leaves it as it was, and what the harvest reads of it after,
    /// `fallen` above all, is what the dismissal needs.
    pub(super) fn board(&self) -> std::sync::MutexGuard<'_, Board> {
        self.board
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Gives the crew a round, which must not be empty, for `workers`
    /// threads to share; [`Self::next`] says how many `q` a thread takes
    /// of it at once.
    pub(super) fn take_on(&self, batch: Vec<AlgebraicPrime>, workers: usize) {
        let round = Round {
            handed: 0,
            workers: workers.max(1),
            outcomes: batch.iter().map(|_| None).collect(),
            pending: batch.len(),
            batch,
        };
        self.board().rounds.push_back(round);
        self.work.notify_all();
    }

    /// Whether the harvest should draw a round, `ahead` being undrained:
    /// the crew has begun all it has, and the board has room.
    pub(super) fn wants_round(&self, ahead: usize, dry: bool) -> bool {
        !dry && ahead < CONFIG.collection.most_rounds
            && self.board().rounds.iter().all(|round| round.handed > 0)
    }

    /// The earliest round once it is whole, its outcomes in the order of
    /// its `q`, whether or not the run was called off meanwhile: a whole
    /// round the harvest asks for is merged, while whole rounds drawn
    /// ahead of it are never asked for after a call-off and are dropped.
    /// [`Earliest::Begun`] first if the crew has begun every round on the
    /// board and `more` says the harvest has another to give it;
    /// [`Earliest::Off`] for a round not whole once a thread has seen the
    /// run called off: the harvest stops waiting, whether or not the held
    /// shares make the round whole later, and keeps the rounds merged.
    ///
    /// # Panics
    ///
    /// Panics if the crew has no round, or if a sieving thread panicked.
    pub(super) fn round(&self, more: bool) -> Earliest {
        let mut board = self.board();
        loop {
            // The guard released before the failure propagates, so the
            // dismissal that follows finds the board whole.
            if board.fallen {
                drop(board);
                panic!("a sieving worker panicked");
            }
            let first = board.rounds.front().expect("a round was taken on");
            if first.pending == 0 {
                break;
            }
            if board.called_off {
                return Earliest::Off;
            }
            if more && board.rounds.iter().all(|round| round.handed > 0) {
                return Earliest::Begun;
            }
            board = self
                .whole
                .wait(board)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        board.taken_back += 1;
        let round = board.rounds.pop_front().expect("a round was taken on");
        Earliest::Whole(
            round
                .outcomes
                .into_iter()
                .map(|outcome| outcome.expect("a whole round has every outcome"))
                .collect(),
        )
    }

    /// Sends the crew home: each thread finishes the share of lattices it
    /// took, up to [`STEP_BATCH`] of them, and takes no more.
    pub(super) fn dismiss(&self) {
        self.board().dismissed = true;
        self.work.notify_all();
    }

    /// A thread saw the run called off: the crew is sent home as by
    /// [`Self::dismiss`], and the harvest waiting for a round is woken to
    /// stop waiting.
    fn call_off(&self) {
        let mut board = self.board();
        board.called_off = true;
        board.dismissed = true;
        drop(board);
        self.work.notify_all();
        self.whole.notify_all();
    }

    /// One thread's work: lattices until the crew is dismissed, or the
    /// thread sees the run called off before a share.
    pub(super) fn sieve(
        &self,
        pair: &PolynomialPair,
        bases: &Bases,
        plan: &LatticeSievePlan,
        scratch: &mut Scratch,
        observer: &dyn Observer,
    ) {
        let _fall = Fall(self);
        // A lattice is one thread's work, and what it asks of rump is too.
        rump::parallelism::with_budget(1, || {
            while let Some((number, first, group)) = self.next(observer) {
                let outcomes = attempt_lattices(pair, bases, &group, plan, scratch);
                self.finish(number, first, outcomes);
            }
        });
    }

    /// A share's outcomes put on the board, each in its place in round
    /// `number`, which is still on the board since a round leaves it only
    /// whole, and the harvest woken when the round is whole.
    pub(super) fn finish(&self, number: usize, first: usize, outcomes: Vec<LatticeOutcome>) {
        let mut board = self.board();
        let place = number - board.taken_back;
        let round = &mut board.rounds[place];
        round.pending -= outcomes.len();
        for (index, outcome) in (first..).zip(outcomes) {
            round.outcomes[index] = Some(outcome);
        }
        if round.pending == 0 {
            drop(board);
            self.whole.notify_all();
        }
    }

    /// The next `q` to sieve, a share of one round, with the round's number
    /// and the first one's place in it, waiting if there is none. A share is
    /// as many `q` as share a setup, but no more than a thread's part of the
    /// round; of the last round on the board, a thread's part of what is
    /// left of it, since a thread done with that share may have nothing to
    /// go on to, and waits out the slowest share still held: on cores of two
    /// speeds, ten of twenty threads stood idle for ten seconds at the end
    /// of every range of a 125-digit sieve.
    /// `None`
    /// once dismissed, or once the observer says the run is called off,
    /// which dismisses the crew. The observer is asked before every share
    /// and again after every wake from the wait, with the board released:
    /// nothing of the board is held across a call into it.
    pub(super) fn next(
        &self,
        observer: &dyn Observer,
    ) -> Option<(usize, usize, Vec<AlgebraicPrime>)> {
        loop {
            if observer.called_off() {
                self.call_off();
                return None;
            }
            let mut board = self.board();
            if board.dismissed {
                return None;
            }
            let taken_back = board.taken_back;
            let on_board = board.rounds.len();
            let open = board
                .rounds
                .iter_mut()
                .enumerate()
                .find(|(_, round)| round.handed < round.batch.len());
            if let Some((place, round)) = open {
                let first = round.handed;
                let whole = round.batch.len();
                let part = if place + 1 == on_board {
                    whole - first
                } else {
                    whole
                };
                let share = part.div_ceil(round.workers).clamp(1, STEP_BATCH);
                round.handed = whole.min(first + share);
                let group = round.batch[first..round.handed].to_vec();
                drop(board);
                // The first share of the last round: the harvest hears it,
                // and draws the next.
                if first == 0 && place + 1 == on_board {
                    self.whole.notify_all();
                }
                return Some((taken_back + place, first, group));
            }
            // Nothing to take: a round or the dismissal is waited for, and
            // the observer asked again on waking.
            #[cfg(test)]
            {
                board.waiting += 1;
            }
            let woken = self
                .work
                .wait(board)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            #[cfg(test)]
            {
                let mut woken = woken;
                woken.waiting -= 1;
                drop(woken);
            }
            #[cfg(not(test))]
            drop(woken);
        }
    }
}

/// Dismisses the crew when the harvest ends, however it ends: a harvest that
/// unwound past threads still waiting for work would never be joined.
pub(super) struct Dismissal<'a>(pub(super) &'a Crew);

impl Drop for Dismissal<'_> {
    fn drop(&mut self) {
        self.0.dismiss();
    }
}

/// Tells the harvest when a sieving thread panics: the round the thread was
/// on will never be whole, and the harvest would wait for it.
pub(super) struct Fall<'a>(pub(super) &'a Crew);

impl Drop for Fall<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.board().fallen = true;
            self.0.whole.notify_all();
        }
    }
}
