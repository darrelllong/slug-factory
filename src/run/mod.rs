//! A run of the number field sieve over hosts, as RUN-PROTOCOL.md has it:
//! one coordinator process, a store every host sees whose results it alone
//! publishes, one worker a host over the pipe of the session the
//! coordinator started.
//! `protocol` is the coordinator's logic over a store and sessions behind
//! traits; `record` the lines they exchange and keep; `budget` the space;
//! `store` the directory on disk; `volume` what it asks of a file system;
//! `wire` the lines over a session's pipe; `attempts` what a worker keeps
//! in the store until it is taken; `memory` the process's memory allowance
//! and what is charged against it; `clock` the user seconds a receipt records;
//! `plan` a plan as text; `solve` the linear algebra's jobs over an
//! attempt's directory; `worker` the worker over its pipes; `session` the
//! sessions over the pipes of the processes the coordinator starts;
//! `coordinator` the coordinator's process, its poll and its control
//! socket.

pub mod attempts;
pub mod budget;
pub mod clock;
pub mod coordinator;
pub mod memory;
pub mod plan;
pub mod protocol;
pub mod record;
pub mod session;
pub mod solve;
pub mod state;
pub mod store;
pub mod volume;
pub mod wire;
pub mod worker;
