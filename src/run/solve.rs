//! The linear algebra's jobs over an attempt's directory: the gather leaves
//! the matrix for the stages of a solve in slices, or a batch of
//! dependencies; the stages read the outputs before them, linked in, and
//! leave their own; a lane reads its share of the batch. Nothing here is
//! written for a reader in flight: an attempt's output is read once
//! [`Attempts::complete`](super::attempts::Attempts::complete) has synced it
//! and the coordinator has taken it.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use rump::gf2::{
    wiedemann_finish, wiedemann_generators, wiedemann_sequence, wiedemann_sequence_bytes,
    wiedemann_solution, wiedemann_terms, wiedemann_terms_most_of, Generated, Generators, Iterated,
    Sequence, SparseMatrix,
};
use rump::BigUint;

use super::memory::{Memory, Reservation};
use crate::algorithms::number_field_sieve::{KeptDependency, NumberFieldSieveOptions};
use crate::progress::{Algorithm, Milestone, Observer};

/// The matrix, rump's bytes.
const MATRIX: &str = "matrix";
/// The solve's seed and its count of slices, a line each.
const SOLVE: &str = "solve";
/// Each filtered row's original relations, a line a row, for the batch.
const ROWS: &str = "rows";
/// Each original relation's pair, `a,b`, a line each, for the batch.
const PAIRS: &str = "pairs";
/// A slice's sequence, rump's bytes: `sequence-K`.
const SEQUENCE: &str = "sequence-";
/// The generators, rump's bytes.
const GENERATORS: &str = "generators";
/// Where the generator stage's iteration stopped short, rump's bytes, to
/// resume over more terms.
const ITERATED: &str = "iterated";
/// A slice's part of the solutions: `partial-K`, `GFWP`, the count and the
/// words.
const PARTIAL: &str = "partial-";
const PARTIAL_MAGIC: &[u8; 4] = b"GFWP";
/// A dependency: `dependency-0001.txt` and on, a pair `a,b` a line.
const DEPENDENCY: (&str, &str) = ("dependency-", ".txt");
/// How many dependencies the batch has.
const DEPENDENCIES: &str = "dependencies";
/// A stage's memory admission, a line: the stage, the bytes it stated, and
/// whether they were admitted against the allowance or ran unadmitted.
const MEMORY: &str = "memory";

/// The gather's receipts, a line each: the relations read and the lines
/// that would not, and the matrix built, its rows, columns and nonzeros.
const GATHER: &str = "gather";
/// What a sequence's frame holds beyond its words: the magic, four bytes,
/// the stage's letter, and eight fields of a word (`Sequence::to_bytes`).
const FRAME_HEADER: u64 = 4 + 1 + 8 * 8;

/// `parts` summed, or `None` past `u64`.
fn sum_of(parts: &[u64]) -> Option<u64> {
    parts
        .iter()
        .try_fold(0u64, |sum, &part| sum.checked_add(part))
}

/// Dependencies kept: two batches of the eight square roots a large host
/// runs at once. Each splits `n` with about even odds, so were they
/// independent all sixteen would fail once in 65 536; if they do, the
/// linear algebra is run again.
const MOST_DEPENDENCIES: usize = 16;

/// The seed every slice of a solve derives its blocks from. Fixed, so that
/// a stage run again writes the same file.
const SOLVE_SEED: u64 = 0x2545_f491_4f6c_dd1d;

/// Why a stage stopped short of its output.
#[derive(Debug, PartialEq, Eq)]
pub enum Stopped {
    /// Its output would pass the bytes it was allowed: nothing of it is
    /// written past the allowance.
    NoSpace,
    /// What went wrong.
    Failed(String),
}

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSpace => f.write_str("the output would pass the room"),
            Self::Failed(why) => f.write_str(why),
        }
    }
}

impl From<String> for Stopped {
    fn from(why: String) -> Self {
        Self::Failed(why)
    }
}

impl From<&str> for Stopped {
    fn from(why: &str) -> Self {
        Self::Failed(why.to_owned())
    }
}

/// The bytes a stage may still write: every write takes from it first,
/// and one that would pass it is refused before anything reaches the
/// disk, so the output never exceeds the room the attempt was given.
#[derive(Debug)]
pub struct Allowance {
    left: u64,
}

impl Allowance {
    /// `room` bytes.
    #[must_use]
    pub fn new(room: u64) -> Self {
        Self { left: room }
    }

    /// `bytes` taken, or refused where they would pass what is left.
    ///
    /// # Errors
    ///
    /// [`Stopped::NoSpace`].
    pub fn take(&mut self, bytes: u64) -> Result<(), Stopped> {
        self.left = self.left.checked_sub(bytes).ok_or(Stopped::NoSpace)?;
        Ok(())
    }
}

/// A stage's stated peak admitted against the memory, charged until the
/// reservation drops, and the admission noted in [`MEMORY`] in the
/// directory: the stage, the bytes stated, and whether they were admitted
/// against what allowance with what charged, or ran unadmitted for want
/// of one, and `parts`, what the statement is made of. A statement past
/// the allowance ends the stage with the refusal, before the work.
///
/// # Errors
///
/// [`Stopped::Failed`] with the refusal, or [`Stopped::NoSpace`] for the
/// note.
fn admit(
    directory: &Path,
    stage: &str,
    stated: u64,
    parts: &str,
    memory: Option<&Arc<Memory>>,
    allowance: &mut Allowance,
) -> Result<Option<Reservation>, Stopped> {
    let (held, note) = match memory {
        Some(memory) => {
            let (allowance_bytes, charged) = memory.standing();
            let held = memory
                .reserve(stated)
                .map_err(|refused| Stopped::Failed(format!("the {stage} stage: {refused}")))?;
            (
                Some(held),
                format!(
                    "{stage} {stated} admitted against {allowance_bytes} with {charged} charged: {parts}\n"
                ),
            )
        }
        None => (
            None,
            format!("{stage} {stated} unadmitted: no allowance: {parts}\n"),
        ),
    };
    keep(directory, MEMORY, note.as_bytes(), allowance)?;
    Ok(held)
}

/// `name` in `directory`.
fn read(directory: &Path, name: &str) -> Result<Vec<u8>, String> {
    let path = directory.join(name);
    std::fs::read(&path).map_err(|error| format!("`{}`: {error}", path.display()))
}

/// The lines of `name` in `directory`, read as they are taken and held
/// one at a time: a text of millions of lines, the rows' or the pairs',
/// is never in memory whole.
fn lines_of(
    directory: &Path,
    name: &str,
) -> Result<impl Iterator<Item = Result<String, String>>, String> {
    let path = directory.join(name);
    let file =
        std::fs::File::open(&path).map_err(|error| format!("`{}`: {error}", path.display()))?;
    let shown = path.display().to_string();
    Ok(std::io::BufReader::new(file)
        .lines()
        .map(move |line| line.map_err(|error| format!("`{shown}`: {error}"))))
}

/// `name` in `directory`, or `None` where nothing has that name; a link to
/// nothing is an input declared and not there, and refused as any file
/// that cannot be read is.
fn read_if_there(directory: &Path, name: &str) -> Result<Option<Vec<u8>>, String> {
    let path = directory.join(name);
    match std::fs::symlink_metadata(&path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        _ => read(directory, name).map(Some),
    }
}

/// What was read as `name` from `directory` did not decode.
fn invalid(directory: &Path, name: &str, why: impl std::fmt::Display) -> String {
    format!("`{}`: {why}", directory.join(name).display())
}

/// `bytes` as `name`, in place of what is there, within `allowance`: a
/// link to the input it goes on from is replaced, and the input left alone.
fn keep(
    directory: &Path,
    name: &str,
    bytes: &[u8],
    allowance: &mut Allowance,
) -> Result<(), Stopped> {
    allowance.take(bytes.len() as u64)?;
    let path = directory.join(name);
    match std::fs::remove_file(&path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
        _ => std::fs::write(&path, bytes),
    }
    .map_err(|error| Stopped::Failed(format!("`{}`: {error}", path.display())))
}

/// The matrix the gather left.
fn matrix(directory: &Path) -> Result<SparseMatrix, String> {
    SparseMatrix::from_bytes(&read(directory, MATRIX)?)
        .map_err(|error| invalid(directory, MATRIX, error))
}

/// The seed and the slices of the solve: two lines, the slices one or
/// more, and nothing else.
fn solve(directory: &Path) -> Result<(u64, usize), String> {
    let bytes = read(directory, SOLVE)?;
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let [seed, slices] = lines.as_slice() else {
        return Err(invalid(directory, SOLVE, "is not a seed and a count"));
    };
    seed.parse()
        .ok()
        .zip(slices.parse().ok().filter(|&slices| slices > 0))
        .ok_or_else(|| invalid(directory, SOLVE, "is not a seed and a count of one or more"))
}

/// `slice` as a slice of a solve in `slices`.
fn slice_of(slice: usize, slices: usize) -> Result<(), String> {
    (slice < slices)
        .then_some(())
        .ok_or_else(|| format!("slice {slice} of a solve in {slices} slices"))
}

/// The name of slice `slice`'s sequence.
fn sequence_name(slice: usize) -> String {
    format!("{SEQUENCE}{slice}")
}

/// A slice's part of the solutions as bytes, and back.
fn partial_to_bytes(words: &[u64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(12 + 8 * words.len());
    bytes.extend_from_slice(PARTIAL_MAGIC);
    bytes.extend_from_slice(&(words.len() as u64).to_le_bytes());
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn partial_from_bytes(bytes: &[u8]) -> Option<Vec<u64>> {
    let rest = bytes.strip_prefix(PARTIAL_MAGIC)?;
    let (count, rest) = rest.split_first_chunk::<8>()?;
    let count = usize::try_from(u64::from_le_bytes(*count)).ok()?;
    // Compared without multiplying: a count near `usize::MAX` would wrap.
    let (words, remainder) = rest.as_chunks::<8>();
    if !remainder.is_empty() || words.len() != count {
        return None;
    }
    Some(words.iter().map(|word| u64::from_le_bytes(*word)).collect())
}

/// Slice `slice`'s sequence to `terms` terms, on from the one linked in
/// where the stage `extends` one, which must then be there and this
/// slice's; `terms` of zero is the solve's first length.
///
/// The prior is checked here before the work: its slice and place, and
/// that it is this solve's, by `Sequence::continues`, which compares the
/// matrix's fingerprint, a pass over the entries, the seed and the place.
/// Within a run directory the prior is this directory's matrix and seed,
/// one gather an attempt, so a foreign prior reaches here only by copying
/// files; it is refused once the matrix is read and before the recurrence
/// runs or the saved sequence is replaced, and rump refuses it too.
///
/// # Errors
///
/// A file of the solve not there or not what it should be, a slice the
/// solve does not have, or a sequence to go on from that is not there, is
/// another slice's, or is of another matrix or seed.
pub fn sequence(
    directory: &Path,
    slice: usize,
    terms: usize,
    workers: usize,
    extends: bool,
    room: u64,
    memory: Option<&Arc<Memory>>,
) -> Result<(), Stopped> {
    let mut allowance = Allowance::new(room);
    let (seed, slices) = solve(directory)?;
    slice_of(slice, slices)?;
    let name = sequence_name(slice);
    let prior = read_if_there(directory, &name)?
        .map(|bytes| Sequence::from_bytes(&bytes).map_err(|error| invalid(directory, &name, error)))
        .transpose()?;
    match &prior {
        None if extends => {
            return Err(invalid(directory, &name, "is not there to go on from").into());
        }
        Some(prior) if prior.slice() != (slice, slices) => {
            let (its, of) = prior.slice();
            return Err(invalid(
                directory,
                &name,
                format!("is slice {its} of {of}, not {slice} of {slices}"),
            )
            .into());
        }
        _ => {}
    }
    let matrix = matrix(directory)?;
    if let Some(prior) = &prior {
        if !prior.continues(&matrix, seed, slice, slices) {
            return Err(invalid(
                directory,
                &name,
                "is of another matrix or seed, not this solve's",
            )
            .into());
        }
    }
    let terms = match terms {
        0 => wiedemann_terms(&matrix, slices),
        terms => terms,
    };
    // What the stage holds, admitted against the memory before the
    // recurrence and charged until the sequence is kept: rump's statement
    // of the stage's own peak, with its query's weight a column; the
    // matrix and the prior as decoded, charged after their decoding, which
    // their bytes gave no size for before it; and the frame of the result,
    // a word a term's slab row and a word a coordinate of the last block
    // with a header, which the frame made is checked against.
    let own = wiedemann_sequence_bytes(&matrix, slices, terms, workers)
        .ok_or_else(|| invalid(directory, MATRIX, "its sequence stage's bytes pass u64"))?;
    let query = 4 * matrix.columns() as u64;
    let decoded: u64 = matrix
        .rows()
        .iter()
        .map(|row| 24 + 4 * row.capacity() as u64)
        .sum::<u64>()
        + prior.as_ref().map_or(0, |prior| {
            8 * (prior.terms() * 64 * slices + prior.dimension()) as u64
        });
    let frame = 8
        * (terms as u64 * 64 * slices as u64 + matrix.rows().len().max(matrix.columns()) as u64)
        + FRAME_HEADER;
    let stated = sum_of(&[own, query, decoded, frame])
        .ok_or_else(|| invalid(directory, MATRIX, "its sequence stage's bytes pass u64"))?;
    let parts = format!(
        "the stage {own} with its query {query}, the matrix and the prior {decoded} charged after their decoding, the frame {frame}"
    );
    let _held = admit(
        directory,
        "sequence",
        stated,
        &parts,
        memory,
        &mut allowance,
    )?;
    let sequence = wiedemann_sequence(&matrix, seed, slice, slices, terms, prior.as_ref(), workers)
        .ok_or_else(|| format!("no sequence for slice {slice} of {slices}"))?;
    let bytes = sequence.to_bytes();
    if bytes.len() as u64 > frame {
        return Err(invalid(
            directory,
            &name,
            format!("is {} bytes, past the {frame} stated", bytes.len()),
        )
        .into());
    }
    keep(directory, &name, &bytes, &mut allowance)
}

/// What the generator stage came to.
#[derive(Debug, PartialEq, Eq)]
pub enum Generating {
    /// The generators are left.
    Settled,
    /// The sequences must first reach this many terms.
    WantsTerms(u64),
}

/// The generators of the sequences, from where a pass stopped short if an
/// iteration is linked in.
///
/// # Errors
///
/// A file of the solve not there or not what it should be, or generators
/// that would want more terms than a solve can have.
pub fn generators(directory: &Path, workers: usize, room: u64) -> Result<Generating, Stopped> {
    let mut allowance = Allowance::new(room);
    let (_, slices) = solve(directory)?;
    let mut sequences = Vec::with_capacity(slices);
    for slice in 0..slices {
        let name = sequence_name(slice);
        let sequence = Sequence::from_bytes(&read(directory, &name)?)
            .map_err(|error| invalid(directory, &name, error))?;
        sequences.push(sequence);
    }
    // Slices of different lengths are a lengthening some host has not yet
    // seen: every slice to the longest.
    let longest = sequences.iter().map(Sequence::terms).max().unwrap_or(0);
    if sequences.iter().any(|sequence| sequence.terms() != longest) {
        return Ok(Generating::WantsTerms(longest as u64));
    }
    let prior = read_if_there(directory, ITERATED)?
        .map(|bytes| {
            Iterated::from_bytes(&bytes).map_err(|error| invalid(directory, ITERATED, error))
        })
        .transpose()?;
    match wiedemann_generators(&sequences, prior, workers) {
        Some(Generated::Settled(generators)) => {
            keep(
                directory,
                GENERATORS,
                &generators.to_bytes(),
                &mut allowance,
            )?;
            Ok(Generating::Settled)
        }
        Some(Generated::Short { terms, iterated }) => {
            if terms > wiedemann_terms_most_of(sequences[0].dimension(), slices) {
                return Err(Stopped::Failed(format!(
                    "the generators have not settled in {} terms, and would want {terms}, past the most",
                    sequences[0].terms()
                )));
            }
            keep(directory, ITERATED, &iterated.to_bytes(), &mut allowance)?;
            Ok(Generating::WantsTerms(terms as u64))
        }
        None => Err(Stopped::Failed(invalid(
            directory,
            ITERATED,
            "is not of these sequences, or they are not one solve's",
        ))),
    }
}

/// Slice `slice`'s part of the solutions.
///
/// # Errors
///
/// A file of the solve not there or not what it should be, or a slice the
/// solve does not have.
pub fn solution(directory: &Path, slice: usize, workers: usize, room: u64) -> Result<(), Stopped> {
    let mut allowance = Allowance::new(room);
    let (_, slices) = solve(directory)?;
    slice_of(slice, slices)?;
    let generators = Generators::from_bytes(&read(directory, GENERATORS)?)
        .map_err(|error| invalid(directory, GENERATORS, error))?;
    let matrix = matrix(directory)?;
    let partial = wiedemann_solution(&matrix, &generators, slice, workers)
        .ok_or_else(|| format!("no solution for slice {slice} of {slices}"))?;
    keep(
        directory,
        &format!("{PARTIAL}{slice}"),
        &partial_to_bytes(&partial),
        &mut allowance,
    )
}

/// The batch of a solve in stages: the partials finished to dependencies
/// of the matrix's rows, each expanded through the rows and pairs the
/// gather left. No filtering and no relation is read again.
///
/// # Errors
///
/// A file of the solve not there or not what it should be, or the partials
/// finishing to nothing.
pub fn batch(directory: &Path, workers: usize, room: u64) -> Result<(), Stopped> {
    let mut allowance = Allowance::new(room);
    let matrix = matrix(directory)?;
    let (_, slices) = solve(directory)?;
    let mut partials = Vec::with_capacity(slices);
    for slice in 0..slices {
        let name = format!("{PARTIAL}{slice}");
        let partial = partial_from_bytes(&read(directory, &name)?)
            .ok_or_else(|| invalid(directory, &name, "is not a partial"))?;
        partials.push(partial);
    }
    let mut sets = wiedemann_finish(&matrix, &partials, workers)
        .filter(|sets| !sets.is_empty())
        .ok_or("the solutions finish to no dependency")?;
    drop(partials);
    drop(matrix);
    sets.truncate(MOST_DEPENDENCIES);
    // Each dependency over the relations: the rows' compositions summed.
    let wanted: HashSet<usize> = sets.iter().flatten().copied().collect();
    let mut compositions: HashMap<usize, Vec<usize>> = HashMap::with_capacity(wanted.len());
    for (row, line) in lines_of(directory, ROWS)?.enumerate() {
        let line = line?;
        if wanted.contains(&row) {
            let parsed: Option<Vec<usize>> = line
                .split_whitespace()
                .map(|word| word.parse().ok())
                .collect();
            let parsed =
                parsed.ok_or_else(|| invalid(directory, ROWS, format!("holds `{line}`")))?;
            compositions.insert(row, parsed);
        }
    }
    drop(wanted);
    let mut dependencies: Vec<Vec<usize>> = Vec::with_capacity(sets.len());
    for set in &sets {
        let mut odd: HashSet<usize> = HashSet::new();
        for row in set {
            let originals = compositions
                .get(row)
                .ok_or_else(|| invalid(directory, ROWS, format!("has no row {row}")))?;
            for &original in originals {
                if !odd.remove(&original) {
                    odd.insert(original);
                }
            }
        }
        let mut sorted: Vec<usize> = odd.into_iter().collect();
        sorted.sort_unstable();
        dependencies.push(sorted);
    }
    drop(sets);
    drop(compositions);
    // A set summing to no relation is no dependency at all.
    dependencies.retain(|dependency| !dependency.is_empty());
    if dependencies.is_empty() {
        return Err(invalid(directory, ROWS, "gives only empty dependencies").into());
    }
    // The pairs asked for, in one pass.
    let originals: HashSet<usize> = dependencies.iter().flatten().copied().collect();
    let mut named: HashMap<usize, (i128, i128)> = HashMap::with_capacity(originals.len());
    for (index, line) in lines_of(directory, PAIRS)?.enumerate() {
        let line = line?;
        if originals.contains(&index) {
            let pair = line
                .split_once(',')
                .and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)))
                .ok_or_else(|| invalid(directory, PAIRS, format!("holds `{line}`")))?;
            named.insert(index, pair);
        }
    }
    if let Some(original) = originals.iter().find(|index| !named.contains_key(index)) {
        return Err(invalid(directory, PAIRS, format!("has no relation {original}")).into());
    }
    for (index, dependency) in dependencies.iter().enumerate() {
        let mut pairs = dependency.iter().map(|original| named[original]);
        write_dependency(directory, index, &mut pairs, &mut allowance)?;
    }
    keep(
        directory,
        DEPENDENCIES,
        format!("{}\n", dependencies.len()).as_bytes(),
        &mut allowance,
    )
}

/// `dependency-NNNN.txt`, numbered from one.
fn dependency_name(number: usize) -> String {
    format!("{}{number:04}{}", DEPENDENCY.0, DEPENDENCY.1)
}

/// Dependency `index`, counted from zero, left as its file within the
/// allowance. Only one pair's text is held at a time, and its actual bytes
/// are charged before writing. A failed file is removed; the caller must
/// not publish the batch's count after a failure.
fn write_dependency(
    directory: &Path,
    index: usize,
    pairs: &mut dyn Iterator<Item = (i128, i128)>,
    allowance: &mut Allowance,
) -> Result<(), Stopped> {
    let path = directory.join(dependency_name(index + 1));
    let failed = |error| Stopped::Failed(format!("`{}`: {error}", path.display()));
    // As in keep, replace a link rather than truncate the earlier input.
    match std::fs::remove_file(&path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(failed(error)),
        _ => {}
    }
    // Batch dependency text into one-MiB writes for shared filesystems.
    let mut out =
        io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&path).map_err(failed)?);
    let written = (|| {
        let mut line = String::new();
        for (a, b) in pairs {
            line.clear();
            writeln!(line, "{a},{b}").expect("a String takes what is written");
            allowance.take(line.len() as u64)?;
            out.write_all(line.as_bytes()).map_err(failed)?;
        }
        out.flush().map_err(failed)
    })();
    drop(out);
    if written.is_err() {
        let _ = std::fs::remove_file(&path);
    }
    written
}

/// Lane `lane` of `of`'s dependencies in `directory`: every `of`-th from
/// the `lane`-th, counted from one, each read when its turn comes. A valid
/// lane may be empty when the batch has fewer dependencies than lanes.
///
/// # Errors
///
/// The lane is not one of `of`, no batch is there, its count is zero or
/// larger than a batch can hold, or a file is missing from the batch.
pub fn lane_dependencies(
    directory: &Path,
    lane: usize,
    of: usize,
) -> Result<Vec<KeptDependency>, String> {
    if lane == 0 || lane > of {
        return Err(format!("lane {lane} of {of} is no lane"));
    }
    let bytes = read(directory, DEPENDENCIES)?;
    let count = String::from_utf8_lossy(&bytes)
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|&count| (1..=MOST_DEPENDENCIES).contains(&count))
        .ok_or_else(|| invalid(directory, DEPENDENCIES, "is not the count of a batch"))?;
    let mut kept = Vec::new();
    for number in 1..=count {
        let file = directory.join(dependency_name(number));
        if !file.is_file() {
            return Err(format!("the batch of {count} has no `{}`", file.display()));
        }
        if (number - 1) % of == lane - 1 {
            kept.push(KeptDependency::File(file));
        }
    }
    Ok(kept)
}

/// The observer of a gather: the matrix left for the stages, or the
/// dependencies left as a batch, and the run called off once either is
/// left or could not be, the lanes owning the roots.
struct Keeper<'a> {
    directory: &'a Path,
    /// The solve in this many slices, or the matrix solved in the gather.
    slices: Option<usize>,
    /// The bytes the gather may still write.
    allowance: Mutex<Allowance>,
    /// Why the matrix or the batch could not be left.
    failed: Mutex<Option<String>>,
    /// Whether the room ran out: nothing more is written, and the gather
    /// ends `no-space`.
    no_space: AtomicBool,
    /// Which artifact was left: matrix stages and root lanes need different inputs.
    left: Mutex<Option<Gathered>>,
    /// The rows and the live columns of a filtered matrix that failed the
    /// test of readiness.
    short: Mutex<Option<(u64, u64)>>,
}

impl Keeper<'_> {
    fn left(&self) -> Option<Gathered> {
        *self
            .left
            .lock()
            .expect("no observer panics while holding this lock")
    }

    fn leave(&self, artifact: Gathered) {
        *self
            .left
            .lock()
            .expect("no observer panics while holding this lock") = Some(artifact);
    }

    /// `why`, the first of what could not be left.
    fn fail(&self, why: String) {
        self.failed
            .lock()
            .expect("no observer panics while holding this lock")
            .get_or_insert(why);
    }

    /// Whether a write failed or the room ran out: nothing more is written
    /// after either, since a batch with a dependency missing is no batch
    /// and a count over it would say otherwise.
    fn stopped(&self) -> bool {
        self.no_space.load(Ordering::Relaxed) || self.failure().is_some()
    }

    /// Why the matrix or the batch was not left.
    fn failure(&self) -> Option<String> {
        self.failed
            .lock()
            .expect("no observer panics while holding this lock")
            .clone()
    }

    /// `line` appended to `name` in the directory, within the allowance.
    fn note(&self, name: &str, line: &str) {
        if self.stopped() || !self.take(line.len() as u64) {
            return;
        }
        let path = self.directory.join(name);
        let written = std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(&path)
            .and_then(|mut file| file.write_all(line.as_bytes()));
        if let Err(error) = written {
            self.fail(format!("`{}`: {error}", path.display()));
        }
    }

    /// `bytes` taken from the allowance, or the gather marked out of room.
    fn take(&self, bytes: u64) -> bool {
        let taken = self
            .allowance
            .lock()
            .expect("no observer panics while holding this lock")
            .take(bytes)
            .is_ok();
        if !taken {
            self.no_space.store(true, Ordering::Relaxed);
        }
        taken
    }
}

impl Observer for Keeper<'_> {
    fn observe(&self, _: Algorithm, milestone: Milestone) {
        match milestone {
            Milestone::HarvestUnreadable { reason } => self.fail(reason),
            Milestone::ShortfallTopUp { rows, columns } => {
                *self
                    .short
                    .lock()
                    .expect("no observer panics while holding this lock") =
                    Some((rows as u64, columns as u64));
            }
            Milestone::MemoryRefused { stage, refused } => {
                self.fail(format!("the {stage} stage: {refused}"));
            }
            Milestone::MemoryAdmitted {
                stage,
                stated,
                allowance,
                charged,
            } => self.note(
                MEMORY,
                &format!("{stage} {stated} admitted against {allowance} with {charged} charged\n"),
            ),
            Milestone::MemoryUnadmitted { stage, stated } => self.note(
                MEMORY,
                &format!("{stage} {stated} unadmitted: no allowance\n"),
            ),
            Milestone::RelationsImported {
                relations,
                unreadable,
            } => self.note(
                GATHER,
                &format!("relations {relations} unreadable {unreadable}\n"),
            ),
            Milestone::RelationsSurviving { relations, of } => {
                self.note(GATHER, &format!("survivors {relations} of {of}\n"));
            }
            Milestone::MatrixBuilt {
                rows,
                columns,
                nonzeros,
            } => self.note(GATHER, &format!("matrix {rows} {columns} {nonzeros}\n")),
            _ => {}
        }
    }

    fn keep_dependency(&self, index: usize, pairs: &mut dyn Iterator<Item = (i128, i128)>) {
        if index < MOST_DEPENDENCIES && !self.stopped() {
            let mut allowance = self
                .allowance
                .lock()
                .expect("no observer panics while holding this lock");
            match write_dependency(self.directory, index, pairs, &mut allowance) {
                Ok(()) => {}
                Err(Stopped::NoSpace) => self.no_space.store(true, Ordering::Relaxed),
                Err(Stopped::Failed(why)) => self.fail(why),
            }
        }
    }

    fn hand_off(
        &self,
        matrix: &SparseMatrix,
        rows: &mut dyn Iterator<Item = &[usize]>,
        pairs: &mut dyn Iterator<Item = (i128, i128)>,
    ) -> bool {
        let Some(slices) = self.slices else {
            return false;
        };
        // Every byte taken from the allowance before it is written; out of
        // room, the write ends with what is on disk and the gather `no-space`.
        let out_of_room = || io::Error::other("no space");
        let lines = |name: &str, lines: &mut dyn Iterator<Item = String>| {
            let file = std::fs::File::create(self.directory.join(name))?;
            let mut out = io::BufWriter::new(file);
            for line in lines {
                if !self.take(line.len() as u64 + 1) {
                    return Err(out_of_room());
                }
                writeln!(out, "{line}")?;
            }
            out.flush()
        };
        let bytes = matrix.to_bytes();
        let written = if self.take(bytes.len() as u64) {
            std::fs::write(self.directory.join(MATRIX), bytes)
        } else {
            Err(out_of_room())
        }
        .and_then(|()| {
            lines(
                ROWS,
                &mut rows.map(|row| {
                    let words: Vec<String> = row.iter().map(usize::to_string).collect();
                    words.join(" ")
                }),
            )
        })
        .and_then(|()| lines(PAIRS, &mut pairs.map(|(a, b)| format!("{a},{b}"))))
        .and_then(|()| {
            let solve = format!("{SOLVE_SEED}\n{slices}\n");
            if !self.take(solve.len() as u64) {
                return Err(out_of_room());
            }
            std::fs::write(self.directory.join(SOLVE), solve)
        });
        match written {
            Ok(()) => self.leave(Gathered::Matrix),
            Err(_) if self.no_space.load(Ordering::Relaxed) => {}
            Err(error) => self.fail(format!(
                "the solve could not be left in `{}`: {error}",
                self.directory.display()
            )),
        }
        true
    }

    fn dependencies_kept(&self, count: usize) {
        if self.stopped() {
            return;
        }
        let count = count.min(MOST_DEPENDENCIES);
        let mut allowance = self
            .allowance
            .lock()
            .expect("no observer panics while holding this lock");
        match keep(
            self.directory,
            DEPENDENCIES,
            format!("{count}\n").as_bytes(),
            &mut allowance,
        ) {
            Ok(()) => self.leave(if count == 0 {
                Gathered::Nothing
            } else {
                Gathered::Dependencies {
                    count: count as u64,
                }
            }),
            Err(Stopped::NoSpace) => self.no_space.store(true, Ordering::Relaxed),
            Err(Stopped::Failed(why)) => self.fail(why),
        }
    }

    fn called_off(&self) -> bool {
        self.left().is_some() || self.stopped()
    }
}

/// What a gather made of its relations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gathered {
    /// A matrix, left for a solve in slices.
    Matrix,
    /// A completed, nonempty batch, ready for square roots without a solve.
    Dependencies {
        /// The number of dependency files published in the batch.
        count: u64,
    },
    /// A filtered matrix that failed the gather's test of readiness,
    /// more rows than live columns.
    Short {
        /// The rows it held.
        rows: u64,
        /// Its live columns, those some row sets.
        columns: u64,
    },
    /// Nothing was given to gather, or no dependency was produced.
    Nothing,
}

/// The relations of `options` gathered in `directory`: a matrix, left
/// there for a solve in `slices`, or a batch of dependencies, or the
/// counts of a filtered matrix that failed the test of readiness; every
/// byte written taken from `room` first.
///
/// # Errors
///
/// The output would pass `room`, or the relations could not be read, or
/// the matrix or the batch could not be left.
pub fn gather(
    n: &BigUint,
    directory: &Path,
    options: &NumberFieldSieveOptions,
    slices: Option<usize>,
    room: u64,
) -> Result<Gathered, Stopped> {
    let keeper = Keeper {
        directory,
        slices,
        allowance: Mutex::new(Allowance::new(room)),
        failed: Mutex::new(None),
        no_space: AtomicBool::new(false),
        left: Mutex::new(None),
        short: Mutex::new(None),
    };
    // The lanes own the roots: called off at the batch, this finds no divisor.
    let _ = crate::number_field_sieve_with(n, options, &keeper);
    if keeper.no_space.load(Ordering::Relaxed) {
        return Err(Stopped::NoSpace);
    }
    let short = *keeper
        .short
        .lock()
        .expect("no observer panics while holding this lock");
    match (keeper.failure(), keeper.left(), short) {
        (Some(why), _, _) => Err(Stopped::Failed(why)),
        (None, Some(artifact), _) => Ok(artifact),
        (None, None, Some((rows, columns))) => Ok(Gathered::Short { rows, columns }),
        (None, None, None) => Ok(Gathered::Nothing),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("factor-solve-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        dir
    }

    /// A zero matrix needs no solver. Its actual dependency publication must
    /// reach root lanes even when the run requested a staged Wiedemann solve.
    #[test]
    fn a_gathered_dependency_batch_routes_to_roots_without_matrix_stages() {
        use crate::run::record::{Job, Kind, Line, RunId, Solver};
        use crate::run::state::{Phase, Run};

        let work = scratch("empty-matrix-batch");
        let keeper = Keeper {
            directory: &work,
            slices: Some(1),
            allowance: Mutex::new(Allowance::new(4096)),
            failed: Mutex::new(None),
            no_space: AtomicBool::new(false),
            left: Mutex::new(None),
            short: Mutex::new(None),
        };
        let reduced = rump::gf2::filter_merge(SparseMatrix::new(1, vec![vec![0], vec![0]]), 2, 128);
        assert_eq!(reduced.rows().len(), 1);
        assert_eq!(reduced.nonzeros(), 0);
        let pairs = [(1, 1), (2, 1)];
        let expanded = reduced.expand(&[0]);
        keeper.keep_dependency(0, &mut expanded.iter().map(|&row| pairs[row]));
        keeper.dependencies_kept(1);
        let Some(Gathered::Dependencies { count }) = keeper.left() else {
            panic!("a complete dependency batch was not published");
        };
        assert_eq!(count, 1);
        assert!(keeper.called_off());
        assert!(work.join(DEPENDENCIES).is_file());
        assert!(work.join(dependency_name(1)).is_file());
        assert!(!work.join(MATRIX).exists());
        assert!(!work.join(SOLVE).exists());

        for solver in [Solver::Lanczos, Solver::Wiedemann { slices: 1 }] {
            let mut journal = vec![Line::Run {
                id: RunId(5),
                n: "91".to_owned(),
                solver,
            }];
            for mut line in crate::run::state::tests::to_the_answer("91: 7 13") {
                if matches!(&line, Line::Assigned { job, .. } if matches!(job.kind, Kind::Lane { .. }))
                {
                    break;
                }
                if let Line::Taking {
                    attempt: 3, lines, ..
                } = &mut line
                {
                    *lines = count;
                }
                journal.push(line);
            }
            let run = Run::fold(&journal).expect("a legal completed gather");
            assert_eq!(run.phase, Phase::Rooting { batch: 3 });
            assert_eq!(
                run.lines, 40,
                "dependency counts are not harvested relations"
            );
            let assignment = |kind| Line::Assigned {
                attempt: 4,
                job: Job { kind, over: 3 },
                host: "a".to_owned(),
                room: 4096,
            };
            let mut roots = Run::fold(&journal).unwrap();
            roots
                .apply(&assignment(Kind::Lane { lane: 1, of: 1 }))
                .expect("root lane");
            for kind in [
                Kind::Sequence { slice: 0, terms: 1 },
                Kind::Generators { terms: 1 },
                Kind::Solution { slice: 0 },
                Kind::Batch,
            ] {
                assert!(
                    Run::fold(&journal)
                        .unwrap()
                        .apply(&assignment(kind))
                        .is_err(),
                    "{kind:?} must not read matrix files from a dependency batch"
                );
            }
        }
        // A publication with no dependencies is a short gather, not a matrix.
        let empty = scratch("empty-dependency-batch");
        let keeper = Keeper {
            directory: &empty,
            left: Mutex::new(None),
            ..keeper
        };
        keeper.dependencies_kept(0);
        assert_eq!(keeper.left(), Some(Gathered::Nothing));
        std::fs::remove_dir_all(work).unwrap();
        std::fs::remove_dir_all(empty).unwrap();
    }

    /// Preserve both legacy Lanczos batches and ordinary staged matrices.
    #[test]
    fn a_zero_count_gather_keeps_its_legacy_solver_routing() {
        use crate::run::record::{Kind, Line, RunId, Solver};
        use crate::run::state::{Phase, Run};

        for (solver, phase) in [
            (Solver::Lanczos, Phase::Rooting { batch: 3 }),
            (
                Solver::Wiedemann { slices: 1 },
                Phase::Solving {
                    matrix: 3,
                    target: 0,
                },
            ),
        ] {
            let mut journal = vec![Line::Run {
                id: RunId(5),
                n: "91".to_owned(),
                solver,
            }];
            journal.extend(crate::run::state::tests::to_the_answer("91: 7 13").into_iter()
                .take_while(|line| !matches!(line, Line::Assigned { job, .. } if matches!(job.kind, Kind::Lane { .. }))));
            assert_eq!(Run::fold(&journal).expect("legacy gather").phase, phase);
        }
    }

    /// A batch of `count` in `directory`, `files` of them there.
    fn batch_of(directory: &Path, count: &str, files: usize) {
        for number in 1..=files {
            std::fs::write(directory.join(dependency_name(number)), "1,2\n").unwrap();
        }
        std::fs::write(directory.join(DEPENDENCIES), count).unwrap();
    }

    fn numbers(kept: &[KeptDependency]) -> Vec<PathBuf> {
        kept.iter()
            .map(|dependency| match dependency {
                KeptDependency::File(path) => path.clone(),
                KeptDependency::Pairs(_) => unreachable!("a directory keeps files"),
            })
            .collect()
    }

    #[test]
    fn a_lane_takes_every_of_th_dependency_from_its_own() {
        let work = scratch("lanes");
        batch_of(&work, "5\n", 5);
        let two = lane_dependencies(&work, 2, 2).expect("the lane's");
        assert_eq!(
            numbers(&two),
            vec![work.join(dependency_name(2)), work.join(dependency_name(4))]
        );
        assert_eq!(numbers(&lane_dependencies(&work, 1, 2).unwrap()).len(), 3);
        assert!(lane_dependencies(&work, 6, 6)
            .expect("a valid lane with none of its own")
            .is_empty());
        // Even an empty lane must validate that every published file exists.
        std::fs::remove_file(work.join(dependency_name(5))).unwrap();
        assert!(
            lane_dependencies(&work, 6, 6).is_err(),
            "an incomplete batch"
        );
        std::fs::remove_dir_all(work).ok();
    }

    /// Exact byte accounting works at both ends of i128 and replaces an
    /// inherited link without changing its input. One byte too little
    /// removes the incomplete output and does not consume further pairs.
    #[test]
    fn dependency_text_is_streamed_within_the_actual_byte_allowance() {
        let work = scratch("dependency-text");
        let input = work.join("input");
        std::fs::write(&input, "kept").unwrap();
        let path = work.join(dependency_name(1));
        std::fs::hard_link(&input, &path).unwrap();
        let pair = (i128::MIN, i128::MAX);
        let expected = format!("{},{}\n", pair.0, pair.1);
        let mut room = Allowance::new(expected.len() as u64);
        write_dependency(&work, 0, &mut [pair].into_iter(), &mut room).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), expected);
        assert_eq!(std::fs::read_to_string(&input).unwrap(), "kept");
        assert_eq!(room.left, 0);
        let mut seen = 0;
        let mut pairs = [pair, pair, pair].into_iter().inspect(|_| seen += 1);
        let mut room = Allowance::new(2 * expected.len() as u64 - 1);
        assert_eq!(
            write_dependency(&work, 0, &mut pairs, &mut room),
            Err(Stopped::NoSpace)
        );
        assert_eq!(seen, 2);
        assert!(!path.exists());
        assert_eq!(std::fs::read_to_string(input).unwrap(), "kept");
        std::fs::remove_dir_all(work).ok();
    }

    #[test]
    fn a_batch_short_of_its_count_or_with_no_count_is_refused() {
        let work = scratch("short");
        assert!(lane_dependencies(&work, 1, 1).is_err(), "no batch");
        batch_of(&work, "3\n", 2);
        let why = lane_dependencies(&work, 1, 1).expect_err("refused");
        assert!(why.contains(&dependency_name(3)), "{why}");
        for count in ["x\n", "", "0\n", "17\n"] {
            batch_of(&work, count, 0);
            assert!(lane_dependencies(&work, 1, 1).is_err(), "`{count}`");
        }
        std::fs::remove_dir_all(work).ok();
    }

    /// A solve of a small matrix in one slice in `directory`.
    fn small_solve(directory: &Path) {
        let matrix = SparseMatrix::new(2, vec![vec![0], vec![1], vec![0, 1], vec![0]]);
        std::fs::write(directory.join(MATRIX), matrix.to_bytes()).unwrap();
        std::fs::write(directory.join(SOLVE), "42\n1\n").unwrap();
    }

    /// A solve file with no slices or more than its two lines, a slice the
    /// solve does not have, a lane outside its count: refused before any
    /// work, and a sequence a stage was to go on from must be there and
    /// this slice's.
    #[test]
    fn what_is_not_this_solves_is_refused_before_any_work() {
        let work = scratch("not-this-solve");
        small_solve(&work);
        for solve in ["42\n0\n", "42\n1\nmore\n", "42\n", ""] {
            std::fs::write(work.join(SOLVE), solve).unwrap();
            assert!(
                sequence(&work, 0, 8, 1, false, u64::MAX, None).is_err(),
                "`{solve}`"
            );
        }
        std::fs::write(work.join(SOLVE), "42\n1\n").unwrap();
        assert!(sequence(&work, 1, 8, 1, false, u64::MAX, None)
            .expect_err("no slice 1")
            .to_string()
            .contains("slice 1 of a solve in 1"));
        assert!(solution(&work, 1, 1, u64::MAX).is_err());
        assert!(sequence(&work, 0, 8, 1, true, u64::MAX, None)
            .expect_err("nothing to go on from")
            .to_string()
            .contains("not there to go on from"));
        // Another slice's sequence under this slice's name.
        std::fs::write(work.join(SOLVE), "42\n2\n").unwrap();
        sequence(&work, 1, 4, 1, false, u64::MAX, None).expect("slice 1 of 2");
        std::fs::rename(work.join(sequence_name(1)), work.join(sequence_name(0))).unwrap();
        assert!(sequence(&work, 0, 8, 1, true, u64::MAX, None)
            .expect_err("another slice's")
            .to_string()
            .contains("is slice 1 of 2, not 0 of 2"));
        // A sequence of another matrix, of the same shape, under this
        // slice's name.
        let other = scratch("other-matrix");
        let swapped = SparseMatrix::new(2, vec![vec![1], vec![0], vec![0, 1], vec![1]]);
        std::fs::write(other.join(MATRIX), swapped.to_bytes()).unwrap();
        std::fs::write(other.join(SOLVE), "42\n2\n").unwrap();
        sequence(&other, 0, 4, 1, false, u64::MAX, None).expect("slice 0 of 2 of another matrix");
        std::fs::copy(other.join(sequence_name(0)), work.join(sequence_name(0))).unwrap();
        assert!(sequence(&work, 0, 8, 1, true, u64::MAX, None)
            .expect_err("another matrix's")
            .to_string()
            .contains("another matrix or seed"));
        std::fs::remove_dir_all(other).ok();
        batch_of(&work, "2\n", 2);
        for (lane, of) in [(0, 1), (3, 2), (1, 0)] {
            assert!(lane_dependencies(&work, lane, of)
                .expect_err("no lane")
                .to_string()
                .contains("is no lane"));
        }
        std::fs::remove_dir_all(work).ok();
    }

    /// A keeper whose room ran out writes nothing more: the dependency
    /// that did not fit is not there, the next is not written though it
    /// would fit what is left, and no count is left over a batch with a
    /// dependency missing.
    #[test]
    fn a_keeper_out_of_room_keeps_nothing_more() {
        let work = scratch("keeper-room");
        let keeper = Keeper {
            directory: &work,
            slices: None,
            allowance: Mutex::new(Allowance::new(12)),
            failed: Mutex::new(None),
            no_space: AtomicBool::new(false),
            left: Mutex::new(None),
            short: Mutex::new(None),
        };
        // "1,2\n3,4\n" is eight bytes, within the twelve.
        keeper.keep_dependency(0, &mut [(1i128, 2i128), (3, 4)].into_iter());
        assert!(work.join(dependency_name(1)).exists());
        assert!(!keeper.stopped());
        // Eight more pass the four left.
        keeper.keep_dependency(1, &mut [(5i128, 6i128), (7, 8)].into_iter());
        assert!(keeper.no_space.load(Ordering::Relaxed));
        assert!(!work.join(dependency_name(2)).exists());
        // Four would fit, and are not written.
        keeper.keep_dependency(2, &mut [(1i128, 1i128)].into_iter());
        assert!(!work.join(dependency_name(3)).exists());
        keeper.dependencies_kept(3);
        assert!(
            !work.join(DEPENDENCIES).exists(),
            "a count was left over a batch with a dependency missing"
        );
        assert!(keeper.left().is_none());
        assert!(keeper.called_off());
        std::fs::remove_dir_all(work).ok();
    }

    /// A room too small for the output refuses it before any byte is
    /// written, `no-space` and not a failure, and nothing of it is there.
    #[test]
    fn a_stage_past_its_room_writes_nothing_and_says_no_space() {
        let work = scratch("no-room");
        small_solve(&work);
        assert_eq!(
            sequence(&work, 0, 4, 1, false, 1, None),
            Err(Stopped::NoSpace)
        );
        assert!(
            !work.join(sequence_name(0)).exists(),
            "written past the room"
        );
        sequence(&work, 0, 4, 1, false, u64::MAX, None).expect("room enough");
        std::fs::remove_dir_all(work).ok();
    }

    #[test]
    fn a_sequence_there_and_not_a_sequence_is_refused_and_left() {
        let work = scratch("bad-prior");
        small_solve(&work);
        let name = sequence_name(0);
        std::fs::write(work.join(&name), "not a sequence").unwrap();
        let why = sequence(&work, 0, 8, 1, false, u64::MAX, None).expect_err("refused");
        assert!(why.to_string().contains(&name), "{why}");
        assert_eq!(std::fs::read(work.join(&name)).unwrap(), b"not a sequence");
        std::fs::remove_dir_all(work).ok();
    }

    #[test]
    fn a_sequence_goes_on_from_the_one_there_as_it_would_from_nothing() {
        let (work, fresh) = (scratch("on-from"), scratch("fresh"));
        small_solve(&work);
        small_solve(&fresh);
        sequence(&work, 0, 4, 1, false, u64::MAX, None).expect("four terms");
        sequence(&work, 0, 8, 1, true, u64::MAX, None).expect("on to eight");
        sequence(&fresh, 0, 8, 1, false, u64::MAX, None).expect("eight at once");
        assert_eq!(
            std::fs::read(work.join(sequence_name(0))).unwrap(),
            std::fs::read(fresh.join(sequence_name(0))).unwrap()
        );
        std::fs::remove_dir_all(work).ok();
        std::fs::remove_dir_all(fresh).ok();
    }

    #[test]
    fn an_iteration_there_and_not_an_iteration_is_refused() {
        let work = scratch("bad-iterated");
        small_solve(&work);
        sequence(&work, 0, 8, 1, false, u64::MAX, None).expect("a sequence");
        std::fs::write(work.join(ITERATED), "not one").unwrap();
        assert!(generators(&work, 1, u64::MAX)
            .expect_err("refused")
            .to_string()
            .contains(ITERATED));
        std::fs::remove_dir_all(work).ok();
    }

    #[test]
    fn a_link_to_nothing_is_refused_and_left() {
        let work = scratch("dangling");
        small_solve(&work);
        std::os::unix::fs::symlink(work.join("gone"), work.join(sequence_name(0))).unwrap();
        assert!(sequence(&work, 0, 8, 1, false, u64::MAX, None).is_err());
        assert!(work.join(sequence_name(0)).is_symlink());
        std::fs::remove_file(work.join(sequence_name(0))).unwrap();
        sequence(&work, 0, 8, 1, false, u64::MAX, None).expect("a sequence");
        std::os::unix::fs::symlink(work.join("gone"), work.join(ITERATED)).unwrap();
        assert!(generators(&work, 1, u64::MAX).is_err());
        assert!(work.join(ITERATED).is_symlink());
        std::fs::remove_dir_all(work).ok();
    }

    #[test]
    fn what_is_kept_replaces_a_link_and_leaves_its_input() {
        let work = scratch("link");
        let input = work.join("input");
        std::fs::write(&input, "kept").unwrap();
        std::os::unix::fs::symlink(&input, work.join("name")).unwrap();
        keep(&work, "name", b"new", &mut Allowance::new(u64::MAX)).expect("kept");
        assert_eq!(std::fs::read(&input).unwrap(), b"kept");
        assert_eq!(std::fs::read(work.join("name")).unwrap(), b"new");
        assert!(!work.join("name").is_symlink());
        std::fs::remove_dir_all(work).ok();
    }

    #[test]
    fn a_partial_is_read_back_and_a_damaged_one_refused() {
        let bytes = partial_to_bytes(&[1, 2, u64::MAX]);
        assert_eq!(partial_from_bytes(&bytes), Some(vec![1, 2, u64::MAX]));
        assert_eq!(partial_from_bytes(&bytes[..bytes.len() - 1]), None);
        assert_eq!(partial_from_bytes(b"XXXX"), None);
    }
    /// The sequence stage is admitted against the memory before its work:
    /// its statement past the allowance ends it with the refusal and
    /// nothing kept; within it, the stage runs and the note says what was
    /// admitted against what; with no allowance it runs and says so.
    #[test]
    fn the_sequence_stage_is_admitted_against_the_memory() {
        let work = scratch("sequence-admitted");
        small_solve(&work);
        std::fs::write(work.join(SOLVE), "42\n2\n").unwrap();
        let refused = sequence(&work, 0, 4, 1, false, u64::MAX, Some(&Memory::of(1)))
            .expect_err("a byte is no allowance");
        assert!(
            refused.to_string().contains("the sequence stage")
                && refused.to_string().contains("of an allowance of 1"),
            "{refused}"
        );
        assert!(
            !work.join(sequence_name(0)).exists(),
            "nothing kept when refused"
        );
        let memory = Memory::of(u64::MAX);
        sequence(&work, 0, 4, 1, false, u64::MAX, Some(&memory)).expect("admitted");
        assert_eq!(
            memory.standing().1,
            0,
            "the charge is released with the stage"
        );
        let note = std::fs::read_to_string(work.join(MEMORY)).expect("the note");
        assert!(
            note.starts_with("sequence ")
                && note.contains(" admitted against 18446744073709551615 with 0 charged"),
            "{note}"
        );
        sequence(&work, 1, 4, 1, false, u64::MAX, None).expect("unadmitted");
        let note = std::fs::read_to_string(work.join(MEMORY)).expect("the note");
        assert!(
            note.contains("unadmitted: no allowance: the stage "),
            "{note}"
        );
    }
}
