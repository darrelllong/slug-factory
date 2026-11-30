# Using Slug Factory

## Build

Use Rust 1.89 or later. The executable is `factor`; the library crate is
`factoring`. Cargo expects these sibling directories:

```text
parent/
  slug-factory/
  rump/
  entropy/
```

Use the clone commands in [README.md](README.md), then build from the
`slug-factory` directory:

```sh
cargo build --locked --release
./target/release/factor --help
```

For an executable on your Cargo binary path:

```sh
cargo install --path . --locked
```

Entropy is used without default features. The selected dependency graph
uses its generators and probability functions without the cryptography
crate or rump's optional buffer-wiping feature.

## Factor integers

```sh
factor 18446744073709551617
factor -e 360
printf '360\n1001\n' | factor
```

The output is one `number: factors` line per input. `-e` prints repeated
factors as powers. Decimal inputs may contain underscores as separators.
With no arguments, the command reads integers from standard input.
When GNFS runs, it keeps its journal and intermediate files in the current
directory; `--work DIR` selects another directory.

When `factor` cannot finish, it prints the factors it found, marks each
unresolved part as `<composite N>`, and exits with a nonzero status.

Use `-t` for elapsed time, `-v` for method selection, and `-p` for sieve
progress. Select a method with `-m auto`, `-m rho`, `-m qs` or `-m nfs`.
A forced method still performs common preprocessing but does not fall back
to another splitting method. `-s SEED` fixes the rho generator; `-r` takes
an OS seed. These seed options apply to `auto` and `rho`.

`-j N` sets a positive ceiling on sieve workers:

```sh
factor -t -p -j 16 18446744073709551617
```

Without `-j`, the algorithm selects a ceiling based on input size and the
CPU count. An explicit ceiling is still limited to the CPU count reported
by the OS. A ceiling does not mean every phase can use that many threads.

## Keep and resume a GNFS run

A GNFS run owns one work directory for one input. Use a different directory
for each input. The following commands use shell variables for your number
and chosen directory:

```sh
factor "$N" --work "$RUN_DIR" -p -t --keep
factor "$N" --work "$RUN_DIR" --resume -p -t --keep
factor run status "$RUN_DIR"
```

`--resume` continues an interrupted run from saved work. `--keep` retains
relations and other intermediate data after the answer; without it those
intermediates are removed. The journal remains.

To stop a run permanently:

```sh
factor run stop "$RUN_DIR"
```

A stopped run cannot be resumed. A different input needing GNFS cannot
reuse an existing run directory. Trial division, rho and QS for another
input do not modify that saved run.

## Run across hosts

All hosts must see the same work directory at the same absolute path on
a shared file system. Install the same release and dependencies on every
host, and configure SSH access. The executable must be built for each
host's architecture.

```sh
factor "$N" --work /shared/run --host worker1 --host worker2 \
  --factor /opt/slug-factory/factor -p -t --keep
```

`--host` adds a remote host to the coordinator's own host. `--factor`
selects the executable path on those hosts. Each host admits work against
its available memory; `--memory BYTES` supplies an explicit worker limit.
`--lanczos` or `--wiedemann` selects the matrix solver. The run protocol
uses one block-Wiedemann slice per host, up to eight hosts.

The shared file system must support the advisory locks the run uses. The
coordinator needs two open files per host; a low shell file-descriptor
limit can prevent startup. See [RUN-PROTOCOL.md](RUN-PROTOCOL.md) for
locking, saved plans, retries, abandoned hosts and crash recovery.

## Polynomial and sieve controls

`--set KEY=VALUE` overrides a GNFS parameter and may be repeated. In
ordinary `factor N` runs it requires `--poly`, which loads a polynomial pair. `--plan FILE` selects a pair and parameters for
inspection; `--finalists DIR` and `--candidate FILE` support distributed
polynomial selection. `--sample-q N` samples lattices. `--collect A:B FILE`
collects a special-q interval, and `--collect-stream` reads those intervals
from standard input. These modes have different option restrictions;
consult `factor --help` before combining them.

A completed planning stage saves `pair.poly` and `parameters` under
`outputs/<attempt>/` in the work directory. To use that plan in another run:

```sh
factor run start "$NEW_RUN_DIR" "$N" --plan "$SAVED_PLAN_DIR"
```

## Use the library

```rust
use factoring::{factor_with, FactorMethod, FactorOptions, Parallelism};
use rump::BigUint;

let n: BigUint = "18446744073709551617".parse().unwrap();
let result = factor_with(&n, &FactorOptions {
    method: FactorMethod::Auto,
    parallelism: Parallelism::Available,
    ..FactorOptions::default()
});
assert!(result.is_complete());
assert!(result.recomposes(&n));
```

`factor_with_rng` accepts a caller-supplied generator. Algorithm-specific
options are under `factoring::algorithms`. Generate API documentation with
`cargo doc --no-deps`.

## Validate a build

```sh
scripts/check.sh
```

This runs formatting, clippy, rustdoc, whitespace checks, unit/integration
tests and doctests. The slower sieve cases are opt-in:

```sh
cargo test --release --test sieve --test number_field -- --include-ignored --test-threads=1
```

The command checks recomposition before printing an answer. The
integration tests compare smaller factorizations with independent trial
division and exercise sieve and run-directory behavior.
