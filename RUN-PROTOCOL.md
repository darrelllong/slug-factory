# The run protocol

How a run of the number field sieve is driven over several hosts, in the
library, in Rust, tested with `cargo test`. `factor N` in a directory, with
`--host H` for each other host, is the whole interface; `--work DIR` names
another directory than the current one.

## 1. The shape

One **coordinator** process owns the run and is the only process that
publishes. Its local **worker** runs in a thread; each other host's worker
is started over ssh. The session pipes carry messages and no data. A directory at one path, on a file
system every host sees, holds five names:

| Name | What |
|---|---|
| `lock` | locked by the coordinator for its life, with the kernel's advisory lock |
| `journal` | the run's control log: one line per event, synced before its effect on the fold |
| `outputs/<k>/` | accepted attempt outputs; the supplied plan is prepared in attempt 0 before `given` records it |
| `workers/<host>/<k>/` | what a worker is making; its own until it is taken |
| `cofactors/<n>/` | the run on the number `n`, a residual of the answer, where another number field sieve is needed; a directory written before this naming is not read as a child, and costs a solve again |

A first start refuses if any of the five exists, since the run would replace
or remove it as its own, and leaves everything else in the directory alone.
The lock is created exclusively, so of two starts one wins. The file system is
not asked what it is: a lock that cannot be taken refuses the run, and a worker
that cannot read the run's identity in the journal refuses to work. On nfs4 the
lock was tried across hosts: held on one host it
refuses another, and the holder's death frees it at once.

One directory holds one run. Arithmetic on another number may proceed without
changing it; starting a number field sieve there refuses, naming the number.
A part of the number's answer is not another
number, and has its run below, so the directories are the tree of the
factorization.

One run per host: the owner of a host holds `/var/tmp/factor-host.lock` for
the process's life, so two runs cannot each read a host's free space and both
spend it, and an old worker that outlives a dead coordinator holds its host
until it ends.

## 2. Attempts and jobs

An **attempt** is one computation, numbered by the coordinator from one over
the run's life. Attempt 0 is a plan given to the run. The number goes with the
work in every message, in the worker's directory and in the output's header.

A **job** is what an attempt computes: a `kind` with its own numbers (the
interval of a sieve, the slice and terms of a sequence, the lane) and `over`,
the attempt whose output it derives from. So identity is typed and exact, and
nothing is read to compute it. The run's identity carries the number.

| Kind | Over | Inputs |
|---|---|---|
| `search lo hi` | 0, or the pricing that asked for its round | none, or that pricing's output |
| `price` | 0, or the pricing before it | every slice's output |
| `race` | 0 | every slice's output |
| `sieve a b` | the plan | none |
| `forecast lines` | the plan | the results |
| `gather` | the forecast that admitted it | the results |
| `sequence slice terms` | the matrix | the matrix, the slice's longest output short of `terms` |
| `generators terms` | the matrix | the matrix, the sequences at `terms`, the iteration that wanted `terms` |
| `solution slice` | the matrix | the matrix, the settled generators |
| `batch` | the matrix | the matrix, the solutions |
| `lane k of` | the batch | the batch |

An output is stale when its job's `over` is not the run's current one, and
is dropped. A published output is immutable, so a path names one generation.

The polynomial search goes in rounds. A round is the slices of the
leading coefficients, a host each, over one block of special primes; each
slice writes its finalists and a `pool` file, the candidates it made,
what they cost and the `E` of those it root-sieved. The first round's
slices take the first block of the whole search, the same for each.
When a round's slices are all kept a `price` job, small and run where
the store is, reads every pool as one and says whether a further block
is expected to save the sieve more than it costs (HOW-IT-WORKS.md,
section 1.1). Where its answer turns on the sieve it takes the
projection the pricing before it kept, or projects the sieve by one
probe of the best pair so far, and keeps what it used in its output as
`projection`: the sieve's seconds of CPU and the best `E` it was made
at. Its `lines` are the special primes of the next block, which it
writes with where they begin as `more`, or none. The next round's
slices are `over` the pricing that asked for them and take its output,
as does the pricing after them, and the race follows the pricing that
asked for none.

## 3. A run is a fold

`Run::fold` reads the journal through `Run::apply`, the only way a run changes.
A start and a resume are the same fold: there is no second recovery path, and
what a resume knows is what the running coordinator knew, less what was true
only of its sessions, which `Live` holds. `Turn::next` is a pure function of
the two and gives the one next action. While writing, the in-memory fold
advances only after its line is synced. A file operation may succeed before
a later journal write fails; retry and recovery must use the corresponding
files as well as the fold, following the publication order in section 5.

The supplied plan has its own publication order. `give_pair` writes and syncs
`outputs/0/pair.poly` before parameter selection, without adding a journal
line. `give_plan` writes and syncs that file and `parameters`, then appends
`given`. The files may therefore survive a failure while the journal still
contains only `run`. They do not establish a committed attempt 0 until
`given` is admitted by the fold, but their presence distinguishes that
store from an empty initial store. The admission rules in section 7 still govern continuation.

The run is in one phase:

| Phase | Work | Leaves on | To |
|---|---|---|---|
| `Planning` | search slices in rounds, a pricing after each, then the race | `planned` | `Sieving` |
| `Sieving` | the forecast when due, else the lowest hole, else the next interval | a forecast of enough | `Gathering` |
| `Gathering { forecast }` | the gather | dependencies produced, either solver | `Rooting` |
| | | matrix only, Wiedemann | `Solving` |
| | | its matrix short | `Sieving` |
| `Solving { matrix, target }` | sequences to `target`, generators, solutions, batch | generators want more | `Solving` at the new target |
| | | batch taken | `Rooting` |
| `Rooting { batch }` | the lanes | an answer | `Answered` |
| | | every lane not enough | `Sieving` |
| `Answered` | none | | |
| `Aborted` | none | | |

The journal's lines:

| Line | Effect on the fold |
|---|---|
| `run id n solver` | the run; the first line, written once |
| `given seconds host bytes` | attempt 0 kept |
| `planned k q` | the plan is `k`, the first `q` read |
| `assigned k job host room` | an attempt, its grant reserved |
| `taking k bytes seconds lines` | the output admitted, its bytes charged |
| `taken k` | the output is in `outputs/` |
| `ended k seconds ending` | ended without a kept output: `dropped`, `no-space room`, `failed why`, `not-enough`, `shortfall rows columns`, `forecast seen found needed`, `abandoned` |
| `lost k` | its session ended and the next offered nothing of it |
| `retired k` | a kept output removed, its record standing |
| `answer k seconds line` | the factors: the last line |
| `aborted` | stopped by the operator: the last line, and the run never resumes |

A line is journalled only where the fold admits it: the run's line first and
once; then, until the run has ended, each line on an attempt in the state it
moves from, numbered in order, over the attempt its job derives from, with a
cost that is a count or unknown and bytes that fit. A journal with a line the
fold refuses is not a run's and is refused whole, naming the line.

`Turn::next` in order: nothing once the run has ended; a `drop` owed for an
output already held; a line heard and not yet journalled; the plan read; a committed take's rename; a sequence a
longer one replaces retired; an attempt found lost; each idle host's offers
decided; the plan told to a new session; work assigned to each idle host with
no offer waiting; a range ahead to each host in a sieve range with fewer
than `run.ranges_in_hand`.

The sieve is divided into ranges of special `q` by the gather's forecast: a
range is one in `RANGES`, 128, of the relations the matrix is forecast to
need, at the yield of the last range that had relations, and on many hosts
one in `RANGES_A_HOST`, 32, for each host, so that every host has a range in
hand. The ranges in hand are counted before a new one starts; what is kept
and in hand then reaches what the forecast expects, the hosts finish the
ranges they have, and the next forecast is asked.

A host in a sieve range is told the ranges it goes on to, `run.ranges_in_hand`,
three, at the most with the one it is in: the one whose relations it is
writing, the one its threads are in and the one after. Its worker takes a
range said after the one in hand, at or above it, without its threads
stopping, and says each `done` as its last special `q` is sieved; a range
below, a hole, waits for the job in hand to return. Told its next range only
on `done`, a host's threads wait out the range's slowest lattice, its lines
and its sync. The ranges in hand are counted as
before, so no more is sieved for it; a host lost takes up to three ranges
with it, and at the sieve's end one host may hold three while another has
none. A range's room is a share of what the allowance leaves among the ranges
the hosts may yet be given. A range's seconds are its process's from the
`done` before it to its own.

A forecast says when the next is due: where the distinct relations, growing
as they grew since the forecast before it, meet the need. The first has no
growth to read, and the share of its own lines that are distinct is not
carried to the need: a harvest's first range is of the smallest special `q`,
whose lattices find one relation many times over. It is due again at its
own shortfall in lines, as if each line to come were a new relation: an
optimistic target by the forecast's own estimates, which a later sample
revises, and no bound. No range is held back for that point, which is no
expectation of enough.

A gather whose filtered matrix fails its test of readiness, more rows than
live columns, ends `shortfall rows columns` with the two counts, and the run
sieves on. The next forecast waits for more relations than that
gather read: the rows its test wanted, or the relations the sieve
finds, at the run's mean so far, in the CPU seconds the gather took,
whichever is more. The first is a bound for the matrix pruned of its
singletons, to which a relation added gains one row on its columns at the
most; the filter counts after its merges, where a merge that cancels a second
column of its rows gains one more, so of the count reported it is a wait and
no bound. The second aims at gathers that come up short costing no more than
the sieving between them: the mean so far is not the cost of the relations
to come. The wait
is counted from the relations that gather was given, those in the results
when it was assigned. Neither count says the next gather is enough, and
once a gather has come up short neither a forecast's numbers nor its
prediction decide anything: the wait admits the next gather and its matrix
says. After every lane of a batch has found
no split the next forecast waits for one relation more.

A turn comes at every event, and a run on many hosts has many attempts, most
of them ranges kept. The fold keeps beside the attempts what a turn asks of
them: each job's attempts, the attempts assigned, those being taken, the
intervals to sieve again and the attempts that are not intervals. A turn
looks at the hosts, the attempts undecided and the stages, and passes over
every range only to name the results a forecast or a gather reads.

A job may be lost `LOSSES_ALLOWED` times, three, a policy bounding what a
passing fault costs; it is then held for the operator. `failed` holds its job.
A hold survives restarts; `resume --retry` releases every hold once, on the
operator's word that the cause is mended, and a job that fails or is lost
again is held again. `no-space` bars that job from that host until there is
more room.

## 4. The conversation

Messages are lines over the pipe. Data is not lines: inputs are named by path
from the directory, and outputs are left in the worker's directory.

An NFS client answers a lookup from its cache of names it found absent until
the directory is read, every entry of it, so each side reads a directory the
other changed before looking in it.

| Coordinator says | Worker does | Worker says |
|---|---|---|
| `job k kind a b over room inputs...` | runs it; its output under `workers/<host>/<k>/out` | `done k bytes seconds lines`, `wants-more k bytes seconds terms`, `answer k seconds line`, or `ended k seconds ending` |
| `plan files...` | keeps the plan | nothing |
| `drop k` | removes what is left of `k` | nothing |
| `stop` | exits between jobs, a sieve range's job being it and the ranges it went on to | nothing |

A session starts with an offer of each complete output the worker holds,
`have bytes header`, then `ready`. A complete output has its header file,
written last after its files are synced.

## 5. A take, and what a crash leaves

An output is taken in three steps. `check` compares its bytes with what its
worker said. `taking` is the commit: it charges the bytes and is synced. The
rename moves `workers/<host>/<k>/out` to `outputs/<k>`, one rename on one file
system, and is redone until it is found done. `taken` follows; then `drop`.

| Crash after | The journal says | On resume |
|---|---|---|
| `done` heard, nothing written | `assigned` | the next session offers the output, and it is taken |
| `taking` synced, no rename | `taking` | the rename is done from the journal, `taken` written |
| the rename, before `taken` | `taking` | the rename finds `outputs/<k>`, `taken` written |
| `taken`, before `drop` | `taken` | the session offers it, with no line it is dropped |
| a torn line | up to the last whole line | the tail is cut at open; the writer did not apply the torn record to the fold; any files already landed follow their publication protocol |
| a write that failed, the process alive | the committed lines | the file is cut back to them before anything else is written; until that succeeds nothing is appended |
| a sync that failed, then a crash before the cut | the line, whole | it is replayed into the fold; recovery follows that event's publication protocol, finishing a take or recovering a supplied plan whose files preceded its record |
| `answer` heard, not written | `assigned` | the lane is lost and run again, costing that lane; a lane writes no output |

`check` before the commit means bytes that disagree leave the output with its
worker and write nothing. The journal is synced with `sync_data`, and the
outputs directory after each rename. A job's output is never dropped unless
the store holds it or the run no longer wants it, and the computation is not
repeated while a complete output of it survives.

Offers are what let a resume not lose work, and they are not journalled: they
are true of a worker's directory, and read again at each session.

## 6. Space

The run has one **allowance**, on the store's file system: the bytes held `U`,
the sum of what the fold has kept, plus the free space reported less a tenth,
`F`. `U + F` is divided into `B` for results and `G` for the rest: what is held
stays held, and the headroom goes seven to one, the share of the 2026-10-30
run. The free space is read once; another writer can make a write fail sooner,
which is a refused write's hold, not a breach of the allowance.

The invariant: bytes held, plus bytes offered, plus the room of every attempt
undecided, never exceed the allowance. Each assignment carries its room, what
the allowance leaves over those three, a share among the hosts with no attempt
undecided. A grant ends when its attempt is taken, ended, lost or abandoned:
the operator's word that the host is gone, on which the abandon rests, releases
its grant, since a gather alone on a volume is granted the whole of it and a
grant kept for good would starve every gather after.

A result is taken only if `R` + the estimates of the intervals in hand − its
own + its bytes ≤ `B`, and anything only if `R + O` + its bytes ≤ `B + G`. An
output that does not pass stays with its worker, and its host is assigned
nothing until it does.

A sieve's writer ends `no-space` before it would pass its room. A stage's
output is compared with its room when it ends.

When the run has its answer the worker directories and every output but the
plan are removed, unless `--keep` was given; the journal stays as the record,
and the answer in it. What another process still has open may be left.

## 7. Stop, crash and resume

The local control socket is `factor-<run>.sock` in the system temporary
directory. `stop` over that socket says `stop` to every session; the coordinator
takes what arrives while the budget admits it, and when every session has ended
or, for one that has not within a poll, when it has closed that pipe, it
journals `aborted` as the last line and exits, leaving the bulk for `rm`: a
local worker may still be finishing, and its files are not removed under it. `factor run stop` returns once
the request is delivered, not when it is done; a coordinator that dies before
the line is written leaves a crash, which resumes only when asked. An aborted
run does not come back: `factor N`, with `--resume` or without, and `factor run resume` refuse it.

| The directory holds | `factor N` | `factor N --resume` |
|---|---|---|
| nothing | starts | starts |
| the answer for `N` | answers, no job | answers, no job |
| a crashed run | refuses, naming `--resume` | resumes |
| an aborted run | refuses | refuses |
| a run on another number | arithmetic proceeds; GNFS refuses | arithmetic proceeds; GNFS refuses |

If the coordinator dies, its sessions die with it, and outputs in hand stay in
the workers' directories. Asked to resume, a new coordinator takes the lock,
folds the journal and starts the workers. Host-lock acquisition retries for
250 ms; a worker whose host remains occupied refuses to start. One process publishes, under the lock, and a worker writes nowhere but
under its own attempt, whose number is never used again, so no publication
crosses from a dead coordinator.

An attempt undecided on a host a resume was not given cannot be settled there:
`resume` refuses, naming it, until the host is given or `--abandon HOST` goes
on without it. Abandoning offers each complete output the host left, decided as
any output is; one that cannot be read, is not its attempt's or has no room
refuses, so trying again takes it. The rest end `abandoned`, losses of unknown
cost.

The run's cost is the sum of every attempt's seconds in the journal, with the
attempts of unknown cost named: those lost or abandoned, and those whose host
could not read its clock (`NaN` in the journal). The bench entries are written
from these.

## 8. What must hold

The coordinator's tests drive it with scripted workers and a store that refuses
or stops. `random_schedules_reach_the_answer` drives the fold through random
schedules with the coordinator crashing and the store refusing at any point,
and checks after each crash that no attempt is assigned twice, no interval kept
twice, and the bytes held are what was kept, and that the run reaches the
answer.

| Invariant | Test |
|---|---|
| One coordinator; of two starts one wins. | `second_start_is_refused`, `of_competing_starts_one_wins` |
| A first start touches nothing it does not own. | `a_name_the_run_writes_is_refused_and_left_alone`, `a_dangling_link_at_a_name_the_run_writes_is_refused`, `what_else_is_in_the_directory_outlives_the_run` |
| Every `q` from the first to the highest assigned is in exactly one result, intervals never overlapping. | `holes_keep_their_bounds` |
| Every host has a range until what is kept and in hand reaches the forecast, however many hosts. | `three_hundred_hosts_all_sieve_to_the_gather` |
| A first forecast is due again at its own shortfall in lines, an optimistic target, and holds no range. | `a_first_forecast_is_due_again_at_its_own_shortfall_in_lines`, `ranges_in_hand_are_counted_before_a_new_one_starts` |
| A gather that came up short is not asked again before the rows it was short of, and the relations its own cost is the sieve's mean for, are sieved past what it was given; a forecast then refuses none. | `a_short_matrix_says_how_far_its_retry_waits`, `a_retry_waits_from_what_its_gather_was_given_and_no_forecast_refuses_it`, `a_gather_that_comes_up_short_is_sieved_on_from`, `a_gather_short_of_a_matrix_ends_with_its_rows_and_columns` |
| What the fold keeps beside the attempts is what the attempts come to, after every poll and at every crash. | `random_schedules_reach_the_answer` |
| An output is in the store whole or not at all, and a take survives a crash at every step. | `a_take_interrupted_after_its_commit_is_finished`, `an_output_moves_whole_and_a_move_done_is_found_done`, `an_output_of_other_than_the_bytes_said_is_left_with_its_worker` |
| An offered output is dropped only when the store holds it, its work is done, or it is stale. | `unique_result_over_budget_is_kept`, `stale_request_is_dropped`, `drop_follows_durability` |
| A lost job is run again, within the bound. | `a_lane_lost_is_run_again`, `search_slice_survives_a_loss`, `repeated_loss_holds` |
| The search goes on in rounds while its pricing asks, each round derived from the pricing that asked for it, and is raced once. | `the_search_goes_on_in_rounds_while_its_pricing_asks`, `a_round_derives_from_the_pricing_that_asked_for_it`, `a_pricing_asks_for_a_block_while_one_saves_more_than_it_costs` |
| A refused write loses nothing and costs no computation. | `refused_write_holds`, `an_answer_the_store_refused_is_kept_and_written`, `refused_stage_output_is_resent`, `journal_refusal_recovers` |
| Every lane failing goes back to the sieve, at a resume too. | `every_lane_failing_goes_back_to_sieving_at_a_resume_too` |
| The bytes held plus the bytes admitted never exceed the allowance. | `grants_in_hand_are_counted_once_across_hosts`, `budget_is_a_cap`, `resume_keeps_what_it_owns`, `caps_fit_the_allowance` |
| A stop loses nothing done and is not held by a remote delay. | `stop_takes_what_it_can`, `stop_is_bounded` |
| A solve resumes from what it saved. | `wants_more_extends_the_slices`, `extension_survives_a_crash`, `the_run_decides_the_solver_whatever_a_resume_says` |
| The cost is durable, each attempt once. | `lost_acknowledgement_counts_once`, `cost_survives_crash`, `forecast_is_counted`, `loss_is_named_per_attempt` |

## 9. What this does not have, and why

No leases, generations or renewals: the pipe is the liveness and the lock is
the claim. No failover and no fencing: one process publishes, under one lock.
No data on the pipe. No queue files, receipts, links or digests: the journal
holds what they held. No probe of the file system. No migration: a run started
under an earlier journal finishes under its own binary.
