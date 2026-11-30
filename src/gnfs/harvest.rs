//! A harvest: the relation lines a gather reads, from files or from text,
//! read in order a batch at a time and sampled at byte offsets, never held
//! whole: a batch is at most twice its target and a line, and a source
//! larger than the target is read in pieces cut at line ends.
//!
//! A gather reads its harvest twice ([`super::survivors`]): once keeping a
//! few words a relation, to find which relations can be rows at all, and
//! again placing those alone, named to the reader by their pairs'
//! fingerprints.
//!
//! The union keeps one relation a pair, the one of the least special `q`,
//! whatever order the sources come in: two lattices find one pair as two
//! rows, each with its own `q` as a column. A line whose pair is kept under
//! a `q` no greater is dropped on its pair and `q` alone, read from its
//! ends, before it is placed; so the working set is what is kept of the
//! relations (parsed whole, or placed for the matrix as [`Placed`], which
//! is what a gather keeps), a table from their pairs to their `q` and
//! place, and one batch of files; never the harvest whole.
//!
//! Input buffers are held a batch at a time; a long line can extend a
//! piece beyond the target batch size. A batch's pieces go into byte
//! buffers exactly the size of their pieces, reused when the size matches,
//! and its lines are slices of them; the pieces are
//! read by at most as many threads as the gather has workers. The pairs
//! are dealt to parts by a hash, at least a part a worker, each with a table of its
//! own sized from the distinct relations the gather expects, a guess at the
//! capacity that a part past it grows beyond, at the cost of a rehash.
//! Partitioning lets workers insert into separate tables, each holding its
//! assigned keys. Whether a table fits a cache depends on its actual
//! capacity and the processor's cache sizes; partitioning alone proves no fit.
//!
//! A source's pieces come in order, so the relations of one lattice sort
//! together whether its source is one piece or several, and batches of
//! shares in `q` order come out in [`order`] one after another; sources
//! out of order are sorted once at the end. A source is read as it was
//! measured when the harvest was made: one that has shrunk since is an
//! error, and what one has grown by is not read. A last line without
//! its newline is a write that was cut off and is dropped, since half a
//! relation can read as another relation; a line beginning `#` is a note.

use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use rump::random::{random_below, RandomSource};
use rump::BigUint;

use super::factor_bases::Bases;
use super::polynomial_pair::PolynomialPair;
use super::relation::{Placed, Relation};
use super::relation_io;
use crate::run::memory::{Memory, Reservation};
use crate::Parallelism;

/// The order of the matrix: by special `q`, a relation without one first,
/// then by the pair.
pub(super) type Order = (Option<(u64, u64)>, i128, i128);

pub(super) fn order(relation: &Relation) -> Order {
    (
        relation.special_q.as_ref().map(|q| (q.prime, q.root)),
        relation.a,
        relation.b,
    )
}

/// What a harvest's reader keeps of a line: a relation whole, or placed
/// for the matrix, each in the matrix's order.
pub(super) trait Harvested: Send {
    /// Where this stands in the matrix's order.
    fn order(&self) -> Order;
}

impl Harvested for Relation {
    fn order(&self) -> Order {
        order(self)
    }
}

impl Harvested for Placed {
    fn order(&self) -> Order {
        (self.special_q, self.a, self.b)
    }
}

/// Relation lines a worker places at a turn. A line is a relation of a dozen
/// primes looked up in the bases, microseconds of work, and a turn is a step
/// of a shared cursor; four thousand lines make the step a millionth of the
/// turn.
const LINES_PER_BLOCK: usize = 4_096;

/// Blocks a worker has of a batch, so that one slow block is a quarter of a
/// worker's share and not all of it.
const BLOCKS_PER_WORKER: usize = 4;

/// A line's bytes, for sizing a batch before it is read: a pair and a few
/// dozen primes, some 200 bytes at 155 digits, rounded up to a power of
/// two.
const LINE_BYTES: u64 = 256;

/// The byte window used while finding line boundaries. Longer lines extend
/// the read; this is an I/O grain, not a limit on which lines are sampled.
const WINDOW_BYTES: usize = 8_192;

enum Source {
    File { path: PathBuf, bytes: u64 },
    Text(Vec<u8>),
}

impl Source {
    fn bytes(&self) -> u64 {
        match self {
            Source::File { bytes, .. } => *bytes,
            Source::Text(text) => text.len() as u64,
        }
    }

    /// The complete line containing `offset`, including when the offset is
    /// its newline. Notes, blank lines, invalid UTF-8 and an incomplete
    /// final line contribute nothing. Reads stay within the measured source.
    /// A file stays open across the backward and forward window searches.
    fn containing_line(&self, offset: u64) -> io::Result<Option<String>> {
        let bytes = self.bytes();
        let mut opened = if let Source::File { path, .. } = self {
            let file = File::open(path)?;
            if file.metadata()?.len() < bytes {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!(
                        "`{}` holds fewer bytes than when it was measured",
                        path.display()
                    ),
                ));
            }
            Some((file, path))
        } else {
            None
        };
        if offset >= bytes {
            return Ok(None);
        }
        let mut read_into = |offset, buffer: &mut [u8]| {
            if let Some((file, path)) = &mut opened {
                file.seek(SeekFrom::Start(offset))?;
                file.read_exact(buffer).map_err(|error| {
                    io::Error::new(
                        error.kind(),
                        format!("reading `{}`: {error}", path.display()),
                    )
                })
            } else {
                self.read_into(offset, buffer)
            }
        };
        let mut window = Vec::new();
        // Excluding the byte at offset assigns a newline to the line it
        // terminates, and an offset just after it to the following line.
        let mut start = offset;
        while start > 0 {
            let from = start.saturating_sub(WINDOW_BYTES as u64);
            window.resize((start - from) as usize, 0);
            read_into(from, &mut window)?;
            if let Some(newline) = window.iter().rposition(|&byte| byte == b'\n') {
                start = from + newline as u64 + 1;
                break;
            }
            start = from;
        }
        let mut line = Vec::new();
        let mut at = start;
        while at < bytes {
            let length = (bytes - at).min(WINDOW_BYTES as u64) as usize;
            window.resize(length, 0);
            read_into(at, &mut window)?;
            if let Some(newline) = window.iter().position(|&byte| byte == b'\n') {
                line.extend_from_slice(&window[..newline]);
                if line.first() == Some(&b'#') || line.iter().all(u8::is_ascii_whitespace) {
                    return Ok(None);
                }
                return Ok(String::from_utf8(line).ok());
            }
            line.extend_from_slice(&window);
            at += length as u64;
        }
        Ok(None)
    }

    /// Fill `buffer` from `offset`: a source holding fewer bytes than the
    /// requested piece is an error. The read cannot grow the buffer.
    fn read_into(&self, offset: u64, buffer: &mut [u8]) -> io::Result<()> {
        match self {
            Source::File { path, .. } => {
                let mut file = File::open(path)?;
                file.seek(SeekFrom::Start(offset))?;
                file.read_exact(buffer).map_err(|error| {
                    io::Error::new(
                        error.kind(),
                        format!("reading `{}`: {error}", path.display()),
                    )
                })
            }
            Source::Text(text) => {
                let start = offset.min(text.len() as u64) as usize;
                (&text[start..]).read_exact(buffer)
            }
        }
    }

    /// The end of the line the byte at `cut` is in: one past its newline,
    /// or the source's end where no newline follows. The window is charged
    /// before allocation, reused for the scan, and freed before its charge.
    fn line_end_from(&self, cut: u64, memory: Option<&Arc<Memory>>) -> io::Result<u64> {
        let length = self.bytes().saturating_sub(cut).min(WINDOW_BYTES as u64) as usize;
        if length == 0 {
            return Ok(self.bytes());
        }
        let _held = memory
            .map(|memory| memory.reserve(length as u64))
            .transpose()
            .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
        let mut window = Vec::new();
        window
            .try_reserve_exact(length)
            .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
        window.resize(length, 0);
        let mut at = cut;
        while at < self.bytes() {
            let read = (self.bytes() - at).min(length as u64) as usize;
            self.read_into(at, &mut window[..read])?;
            if let Some(newline) = window[..read].iter().position(|&byte| byte == b'\n') {
                return Ok(at + newline as u64 + 1);
            }
            at += read as u64;
        }
        Ok(self.bytes())
    }

    /// The source in pieces of at most `most` bytes each but the lines they
    /// end on, in order: one piece where it is no larger than `most`.
    /// Boundaries are read only as pieces are requested; an error ends
    /// the iterator after being returned once.
    fn pieces<'a>(
        &'a self,
        index: usize,
        most: u64,
        memory: Option<&'a Arc<Memory>>,
    ) -> impl Iterator<Item = io::Result<Piece>> + 'a {
        let mut start = 0;
        std::iter::from_fn(move || {
            if start >= self.bytes() {
                return None;
            }
            let end = if self.bytes() - start <= most {
                Ok(self.bytes())
            } else {
                self.line_end_from(start + most, memory)
            };
            let end = match end {
                Ok(end) => end,
                Err(error) => {
                    start = self.bytes();
                    return Some(Err(error));
                }
            };
            let piece = Piece {
                source: index,
                offset: start,
                length: (end - start) as usize,
            };
            start = end;
            Some(Ok(piece))
        })
    }

    /// A reader from `offset`, ending at the source's measured length.
    fn reader(&self, offset: u64) -> io::Result<Box<dyn BufRead + '_>> {
        match self {
            Source::File { path, bytes } => {
                let mut file = File::open(path)?;
                if file.metadata()?.len() < *bytes {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "`{}` holds fewer bytes than when it was measured",
                            path.display()
                        ),
                    ));
                }
                file.seek(SeekFrom::Start(offset))?;
                Ok(Box::new(BufReader::new(
                    file.take(bytes.saturating_sub(offset)),
                )))
            }
            Source::Text(text) => Ok(Box::new(&text[(offset as usize).min(text.len())..])),
        }
    }
}

/// A run of one source's bytes, read as one buffer of a batch.
struct Piece {
    source: usize,
    offset: u64,
    length: usize,
}

/// Input payloads and their charge have the same lifetime. Fields drop in
/// declaration order, so the payloads are freed before the charge is released.
/// Descriptors, parser scratch and the rows made from these bytes are separate.
#[derive(Default)]
struct Buffers {
    pieces: Vec<Box<[u8]>>,
    held: Option<Reservation>,
}

impl Buffers {
    /// Charge the larger of the current and next payload before replacement.
    /// Obsolete payloads are freed before new ones are allocated, so their
    /// overlap never exceeds that maximum. A refusal changes neither buffers
    /// nor their existing charge.
    fn admit(&mut self, bytes: u64, memory: Option<&Arc<Memory>>) -> io::Result<()> {
        let Some(memory) = memory else {
            return Ok(());
        };
        if let Some(held) = &mut self.held {
            held.grow_to(bytes)
                .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
        } else {
            let prior: u64 = self.pieces.iter().map(|piece| piece.len() as u64).sum();
            self.held = Some(
                memory
                    .reserve(bytes.max(prior))
                    .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?,
            );
        }
        Ok(())
    }
}

/// The relation lines `reader` holds, in order: the notes, the blank lines
/// and a last line cut off are left out.
fn lines_of(reader: &mut dyn BufRead, mut each: impl FnMut(String) -> bool) -> io::Result<()> {
    let mut line = Vec::new();
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 || line.last() != Some(&b'\n') {
            return Ok(());
        }
        line.pop();
        if line.first() == Some(&b'#') || line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        if !each(String::from_utf8_lossy(&line).into_owned()) {
            return Ok(());
        }
    }
}

/// The relation lines of a gather, in the order they are given.
pub(crate) struct Harvest {
    sources: Vec<Source>,
}

impl Harvest {
    /// `lines` first, then the files in the order given. A file is measured
    /// here and read when the harvest is.
    pub(crate) fn new(lines: &[String], files: &[PathBuf]) -> io::Result<Self> {
        let mut sources = Vec::with_capacity(files.len() + 1);
        if !lines.is_empty() {
            sources.push(Self::text(lines));
        }
        for path in files {
            let bytes = std::fs::metadata(path)?.len();
            sources.push(Source::File {
                path: path.clone(),
                bytes,
            });
        }
        Ok(Self { sources })
    }

    /// A harvest of `lines` alone.
    pub(crate) fn of_lines(lines: &[String]) -> Self {
        Self {
            sources: vec![Self::text(lines)],
        }
    }

    fn text(lines: &[String]) -> Source {
        let mut text = Vec::with_capacity(lines.iter().map(|line| line.len() + 1).sum());
        for line in lines {
            text.extend_from_slice(line.as_bytes());
            text.push(b'\n');
        }
        Source::Text(text)
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.sources.iter().map(Source::bytes).sum()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.bytes() == 0
    }

    /// The source a byte of the whole falls in, and where in it.
    fn locate(&self, mut offset: u64) -> Option<(usize, u64)> {
        for (index, source) in self.sources.iter().enumerate() {
            if offset < source.bytes() {
                return Some((index, offset));
            }
            offset -= source.bytes();
        }
        None
    }

    /// The containing line at each of `count` uniform byte draws. Repeated
    /// draws and empty contributions stay in the result. A complete line of
    /// length L, including its newline, has draw probability L / bytes;
    /// weighting it by 1/L estimates a total without length bias. Uniform
    /// independent draws are a model assumption on the supplied generator.
    /// Offsets are chosen before parallel reads, in generator order.
    pub(crate) fn spread(
        &self,
        count: usize,
        workers: Parallelism,
        rng: &mut impl RandomSource,
    ) -> io::Result<Vec<Option<String>>> {
        let bytes = self.bytes();
        if bytes == 0 || count == 0 {
            return Ok(Vec::new());
        }
        // Index source ends once instead of scanning the sources per draw.
        let ends: Vec<u64> = self
            .sources
            .iter()
            .scan(0, |end, source| {
                *end += source.bytes();
                Some(*end)
            })
            .collect();
        let bound = BigUint::from_u64(bytes);
        let offsets: Vec<u64> = (0..count)
            .map(|_| {
                random_below(rng, &bound)
                    .expect("a nonempty source")
                    .to_u64()
                    .expect("a draw below a u64 bound")
            })
            .collect();
        workers
            .map_ordered(&offsets, |_, &offset| {
                let index = ends.partition_point(|&end| end <= offset);
                let start = if index == 0 { 0 } else { ends[index - 1] };
                self.sources[index].containing_line(offset - start)
            })
            .into_iter()
            .collect()
    }

    /// Count the valid occurrences of each requested exact pair in the
    /// measured harvest, retaining the requests' order and repetitions.
    /// Only matching pairs are passed to `valid`. The pass holds one
    /// source reader, one line and a counter per distinct requested pair;
    /// its work reads all source bytes, even for a small request list.
    pub(super) fn multiplicities(
        &self,
        pairs: &[(i128, i128)],
        valid: impl Fn(&str) -> bool,
    ) -> io::Result<Vec<u64>> {
        let mut counts: HashMap<_, u64> = pairs.iter().map(|&pair| (pair, 0)).collect();
        if counts.is_empty() {
            return Ok(Vec::new());
        }
        let mut line = Vec::new();
        for source in &self.sources {
            let mut reader = source.reader(0)?;
            loop {
                line.clear();
                if reader.read_until(b'\n', &mut line)? == 0 || line.last() != Some(&b'\n') {
                    break;
                }
                line.pop();
                let Ok(text) = std::str::from_utf8(&line) else {
                    continue;
                };
                let Some(pair) = pair_of(text) else {
                    continue;
                };
                if let Some(count) = counts.get_mut(&pair) {
                    if valid(text) {
                        *count += 1;
                    }
                }
            }
        }
        Ok(pairs.iter().map(|pair| counts[pair]).collect())
    }

    /// `count` lines on from the middle byte of the harvest, into the
    /// sources after it if its own runs out.
    pub(crate) fn middle_lines(&self, count: usize) -> io::Result<Vec<String>> {
        self.lines_after(self.bytes() / 2, count)
    }

    /// Whole lines from the first that starts past `offset`, `count` of them
    /// unless the harvest runs out; none for a `count` of none.
    pub(crate) fn lines_after(&self, offset: u64, count: usize) -> io::Result<Vec<String>> {
        let mut lines = Vec::new();
        if count == 0 {
            return Ok(lines);
        }
        let Some((first, local)) = self.locate(offset) else {
            return Ok(lines);
        };
        for (index, source) in self.sources.iter().enumerate().skip(first) {
            let mut reader = source.reader(if index == first { local } else { 0 })?;
            // Mid-line: the rest of that line is not a line.
            if index == first && local > 0 {
                reader.skip_until(b'\n')?;
            }
            lines_of(&mut *reader, |line| {
                lines.push(line);
                lines.len() < count
            })?;
            if lines.len() >= count {
                break;
            }
        }
        Ok(lines)
    }

    /// Each batch of pieces in order, at least `bytes` of them unless the
    /// harvest runs out and under twice `bytes` and a line, a source larger
    /// than `bytes` cut into pieces at line ends; read by at most `readers`
    /// threads into fixed-size `buffers`. A slot of the right size is
    /// reused; unused and differently sized slots are freed before any
    /// new buffers are allocated. During processing their byte payload
    /// is exactly the sum of this batch's piece lengths. Piece descriptors
    /// are collected for this batch alone, with no boundary reads for
    /// later batches before it is processed. When `memory` is given, the
    /// exact payload bytes (including line extensions) are charged before
    /// allocation, and the buffers keep that charge until they are freed.
    /// Boundary scans charge their temporary window separately while the
    /// previous batch's payload may still be held.
    fn batches(
        &self,
        bytes: u64,
        readers: usize,
        buffers: &mut Buffers,
        memory: Option<&Arc<Memory>>,
        mut each: impl FnMut(&[Box<[u8]>]),
    ) -> io::Result<()> {
        let mut pieces = self
            .sources
            .iter()
            .enumerate()
            .flat_map(|(index, source)| source.pieces(index, bytes, memory));
        let mut batch = Vec::new();
        loop {
            batch.clear();
            let mut size = 0u64;
            while batch.is_empty() || size < bytes {
                let Some(piece) = pieces.next() else {
                    break;
                };
                let piece = piece?;
                size = size.checked_add(piece.length as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::OutOfMemory, "harvest batch size exceeds u64")
                })?;
                batch.push(piece);
            }
            if batch.is_empty() {
                break;
            }
            buffers.admit(size, memory)?;
            buffers.pieces.resize_with(batch.len(), Box::default);
            // Release every obsolete payload before allocating the next
            // batch, so old pieces do not overlap their replacements.
            for (piece, buffer) in batch.iter().zip(buffers.pieces.iter_mut()) {
                if buffer.len() != piece.length {
                    *buffer = Box::default();
                }
            }
            let slots: Vec<(&Piece, &mut Box<[u8]>)> =
                batch.iter().zip(buffers.pieces.iter_mut()).collect();
            let slots = std::sync::Mutex::new(slots.into_iter());
            let read: Vec<io::Result<()>> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..readers.clamp(1, batch.len()))
                    .map(|_| {
                        let slots = &slots;
                        scope.spawn(move || loop {
                            let next = slots.lock().expect("no reader panics").next();
                            let Some((piece, buffer)) = next else {
                                return Ok(());
                            };
                            if buffer.len() != piece.length {
                                let mut payload = Vec::new();
                                payload.try_reserve_exact(piece.length).map_err(|error| {
                                    io::Error::new(io::ErrorKind::OutOfMemory, error)
                                })?;
                                payload.resize(piece.length, 0);
                                *buffer = payload.into_boxed_slice();
                            }
                            self.sources[piece.source].read_into(piece.offset, buffer)?;
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|handle| handle.join().expect("a file reader panicked"))
                    .collect()
            });
            read.into_iter().collect::<io::Result<()>>()?;
            if let Some(held) = &mut buffers.held {
                held.shrink_to(size);
            }
            each(&buffers.pieces);
        }
        Ok(())
    }
}

/// The pair a line begins with, read without placing the line.
fn pair_of(line: &str) -> Option<(i128, i128)> {
    let (coordinates, _) = line.split_once(':')?;
    let (a, b) = coordinates.split_once(',')?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

/// A relation's special `q` as [`order`] ranks it, from the last field of
/// its line: `prime/root`, with an exponent or not, or empty for none.
type Q = Option<(u64, u64)>;

fn q_of(line: &str) -> Option<Q> {
    let (_, special) = line.rsplit_once(':')?;
    let special = special.trim();
    if special.is_empty() {
        return Some(None);
    }
    let ideal = special.split_once('^').map_or(special, |(ideal, _)| ideal);
    let (prime, root) = ideal.split_once('/')?;
    Some(Some((prime.parse().ok()?, root.parse().ok()?)))
}

/// A 64-bit fingerprint of a pair: the key of the tables, and what deals a
/// pair to its part. Equality of pairs is equality of fingerprints here,
/// never of the coordinates themselves: two pairs of one fingerprint are
/// taken for one, and the later dropped or put in its place, which costs a
/// relation and never makes a wrong row, the relation kept being whole and
/// its own. How often: for pairs whose fingerprints are as uniform words,
/// which the mixing is meant to make them, about `d²/2⁶⁵` at `d` pairs,
/// three in ten thousand at a hundred million; supplied
/// coordinates built to collide are not guarded against, and a harvest
/// that must be exact to the pair reads the relations themselves.
pub(super) fn fingerprint(a: i128, b: i128) -> u64 {
    // SplitMix64's finalizer (Steele, Lea and Flood, OOPSLA 2014) over the
    // four words in turn.
    fn mix(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    let (a, b) = (a as u128, b as u128);
    [a as u64, (a >> 64) as u64, b as u64, (b >> 64) as u64]
        .into_iter()
        .fold(0x9e37_79b9_7f4a_7c15, |hash, word| mix(hash ^ word))
}

/// The part a fingerprint is dealt to: its bits 24 to 55 scaled to `parts`.
/// A table places its keys by their low bits and tells them apart by their
/// top seven, so the part is cut from neither. Separating these bit fields
/// does not establish uniform part loads or independent hash-table bits.
fn part_of(key: u64, parts: usize) -> usize {
    ((((key >> 24) & 0xffff_ffff) * parts as u64) >> 32) as usize
}

/// A table's hasher: its keys are fingerprints already.
#[derive(Default)]
struct Fingerprinted(u64);

impl Hasher for Fingerprinted {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _: &[u8]) {
        unreachable!("a table's keys are fingerprints");
    }

    fn write_u64(&mut self, key: u64) {
        self.0 = key;
    }
}

/// A kept relation's special `q` and its place among the relations kept.
struct Kept {
    q: Q,
    place: usize,
}

type Table = HashMap<u64, Kept, BuildHasherDefault<Fingerprinted>>;

/// What a part makes of a batch: items new to it, with their keys; items
/// of a lesser `q` than one kept, with its place; and lines that would not
/// place.
struct Made<T> {
    fresh: Vec<(u64, T)>,
    replaced: Vec<(usize, T)>,
    unreadable: usize,
}

impl<T> Made<T> {
    /// `item` placed for `key` at `q`: over the one kept, or fresh.
    fn place(&mut self, table: &mut Table, key: u64, q: Q, item: T) {
        match table.get_mut(&key) {
            Some(kept) => {
                kept.q = q;
                self.replaced.push((kept.place, item));
            }
            None => {
                table.insert(
                    key,
                    Kept {
                        q,
                        place: usize::MAX,
                    },
                );
                self.fresh.push((key, item));
            }
        }
    }
}

/// A line dealt to a part.
struct Dealt<'a> {
    line: &'a str,
    key: u64,
    q: Q,
}

/// The whole lines of `buffers`, in runs of at most `count` lines, each
/// within one buffer and in order. A last line without its newline is
/// left out. Counting records keeps short lines from making the dealing
/// pass larger than its stated line allowance. Boundaries are found only
/// as each run is requested; no list of the whole batch's runs is held.
fn runs<'a>(
    buffers: impl IntoIterator<Item = &'a Box<[u8]>>,
    count: usize,
) -> impl Iterator<Item = &'a [u8]> {
    let count = count.max(1);
    buffers.into_iter().flat_map(move |buffer| {
        let buffer = buffer.as_ref();
        let mut start = 0;
        let mut ends = buffer
            .iter()
            .enumerate()
            .filter_map(|(at, &byte)| (byte == b'\n').then_some(at + 1));
        std::iter::from_fn(move || {
            let end = ends.by_ref().take(count).last()?;
            let run = &buffer[start..end];
            start = end;
            Some(run)
        })
    })
}

/// The relations `harvest` holds, placed against `bases`, one a pair and in
/// [`order`], each as `place` makes it of the parsed relation, and how
/// many lines were tried and could not be read: a line that is never
/// tried, a duplicate behind a pair's chosen line that parsed, is not
/// counted whatever it holds. `expected` sizes the result and, without a
/// selected key list, gives the tables a guessed share. An underestimate
/// or concentrated keys can grow those allocations.
/// With `among`, fingerprints ascending, only the pairs whose
/// [`fingerprint`] is among them are read, the others passed over on their
/// pair alone; each table has room for all listed keys in its part.
/// What is held at the peak, beyond what is kept, is stated by
/// [`reading_bytes`] as an estimate, not an enforced allocation limit, except
/// that batch payloads and boundary windows are charged separately against
/// `memory` before allocation. A refused buffer returns `OutOfMemory`. Other allocations are
/// not bounded by that charge.
///
/// A line that will not parse is counted and dropped rather than stopping the
/// run: a share truncated by a machine going down should cost its own
/// relations and no others. A line chosen over its pair's other lines of
/// one batch is chosen before it is placed; if it then will not parse, the
/// others are tried in order of `q`, which costs one more pass over the
/// part's lines for the pairs whose chosen line failed and nothing on the
/// path where none does.
#[allow(clippy::too_many_arguments)]
pub(crate) fn distinct_relations<T: Harvested>(
    harvest: &Harvest,
    bases: &Bases,
    pair: &PolynomialPair,
    workers: Parallelism,
    expected: usize,
    among: Option<&[u64]>,
    memory: Option<&Arc<Memory>>,
    place: impl Fn(Relation) -> T + Sync,
) -> io::Result<(Vec<T>, usize)> {
    let threads = workers.count();
    let parts = parts_for(threads, expected);
    let tables: Vec<Mutex<Table>> = table_rooms(expected, parts, among)
        .into_iter()
        .map(|room| {
            let mut table = Table::default();
            table
                .try_reserve(room)
                .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
            Ok(Mutex::new(table))
        })
        .collect::<io::Result<_>>()?;
    let mut relations: Vec<T> = Vec::new();
    relations
        .try_reserve_exact(expected)
        .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
    let mut unreadable = 0;
    let mut in_order = true;
    let mut buffers = Buffers::default();
    let batch_bytes = threads as u64 * (BLOCKS_PER_WORKER * LINES_PER_BLOCK) as u64 * LINE_BYTES;
    let indices: Vec<usize> = (0..parts).collect();
    harvest.batches(batch_bytes, threads, &mut buffers, memory, |buffers| {
        // Byte batches can hold many short records. Deal only the stated
        // number of lines at once, independently of their byte lengths.
        let mut pending = runs(buffers, LINES_PER_BLOCK);
        let at_once = threads * BLOCKS_PER_WORKER;
        let mut runs = Vec::with_capacity(at_once);
        loop {
            runs.clear();
            runs.extend(pending.by_ref().take(at_once));
            if runs.is_empty() {
                break;
            }
            // Each run's lines dealt to their parts, in order.
            let dealt: Vec<(Vec<Vec<Dealt>>, usize)> = workers.map_ordered(&runs, |_, run| {
                let mut dealt: Vec<Vec<Dealt>> = (0..parts).map(|_| Vec::new()).collect();
                let mut unread = 0;
                for line in run.split(|&byte| byte == b'\n') {
                    if line.first() == Some(&b'#') || line.iter().all(u8::is_ascii_whitespace) {
                        continue;
                    }
                    let read = std::str::from_utf8(line)
                        .ok()
                        .and_then(|line| Some((line, pair_of(line)?, q_of(line)?)));
                    let Some((line, (a, b), q)) = read else {
                        unread += 1;
                        continue;
                    };
                    let key = fingerprint(a, b);
                    if among.is_some_and(|keys| keys.binary_search(&key).is_err()) {
                        continue;
                    }
                    dealt[part_of(key, parts)].push(Dealt { line, key, q });
                }
                (dealt, unread)
            });
            // Each part against its table: the least q of each pair, placed.
            let made: Vec<Made<T>> = workers.map_ordered(&indices, |_, &part| {
                let mut table = tables[part].lock().expect("a part's table is one worker's");
                let mut winners: HashMap<u64, (Q, &str), BuildHasherDefault<Fingerprinted>> =
                    HashMap::default();
                for (run, _) in &dealt {
                    for line in &run[part] {
                        if table.get(&line.key).is_some_and(|kept| line.q >= kept.q) {
                            continue;
                        }
                        winners
                            .entry(line.key)
                            .and_modify(|winner| {
                                if line.q < winner.0 {
                                    *winner = (line.q, line.line);
                                }
                            })
                            .or_insert((line.q, line.line));
                    }
                }
                let mut made = Made {
                    fresh: Vec::new(),
                    replaced: Vec::new(),
                    unreadable: 0,
                };
                // The winners that would not parse, by key, each with the line
                // that failed so that it is not tried again.
                let mut failed: HashMap<u64, &str, BuildHasherDefault<Fingerprinted>> =
                    HashMap::default();
                for (key, (q, line)) in winners {
                    match relation_io::from_line(line, bases, pair) {
                        Ok(relation) => made.place(&mut table, key, q, place(relation)),
                        Err(_) => {
                            made.unreadable += 1;
                            failed.insert(key, line);
                        }
                    }
                }
                if !failed.is_empty() {
                    // The failed pairs' other lines of the batch, each pair's in
                    // order of q, the first that parses placed.
                    let mut others: HashMap<
                        u64,
                        Vec<(Q, &str)>,
                        BuildHasherDefault<Fingerprinted>,
                    > = HashMap::default();
                    for (run, _) in &dealt {
                        for line in &run[part] {
                            let Some(&lost) = failed.get(&line.key) else {
                                continue;
                            };
                            if std::ptr::eq(lost, line.line)
                                || table.get(&line.key).is_some_and(|kept| line.q >= kept.q)
                            {
                                continue;
                            }
                            others
                                .entry(line.key)
                                .or_default()
                                .push((line.q, line.line));
                        }
                    }
                    for (key, mut lines) in others {
                        lines.sort_unstable_by_key(|&(q, _)| q);
                        for (q, line) in lines {
                            match relation_io::from_line(line, bases, pair) {
                                Ok(relation) => {
                                    made.place(&mut table, key, q, place(relation));
                                    break;
                                }
                                Err(_) => made.unreadable += 1,
                            }
                        }
                    }
                }
                made
            });
            unreadable += dealt.iter().map(|(_, unread)| unread).sum::<usize>();
            let mut fresh = Vec::new();
            for part in made {
                unreadable += part.unreadable;
                for (at, item) in part.replaced {
                    relations[at] = item;
                    in_order = false;
                }
                fresh.extend(part.fresh);
            }
            fresh.sort_unstable_by_key(|(_, item)| item.order());
            if let (Some(last), Some((_, first))) = (relations.last(), fresh.first()) {
                in_order &= last.order() <= first.order();
            }
            // Each kept relation's place, told to its part's table.
            let mut places: Vec<Vec<(u64, usize)>> = (0..parts).map(|_| Vec::new()).collect();
            for (key, item) in fresh {
                places[part_of(key, parts)].push((key, relations.len()));
                relations.push(item);
            }
            workers.map_ordered(&indices, |_, &part| {
                let mut table = tables[part].lock().expect("a part's table is one worker's");
                for &(key, place) in &places[part] {
                    if let Some(kept) = table.get_mut(&key) {
                        kept.place = place;
                    }
                }
            });
        }
    })?;
    drop(buffers);
    drop(tables);
    // Sources out of `q` order: sorted in place, once.
    if !in_order {
        relations.sort_unstable_by_key(Harvested::order);
    }
    Ok((relations, unreadable))
}

/// A part's share of `expected` pairs over `parts` parts, the room its
/// table is made with. Three square roots above the mean is a sizing
/// guess; concentrated keys or an underestimated total can grow a table.
fn table_share(expected: usize, parts: usize) -> usize {
    let mean = expected / parts.max(1);
    mean + 3 * mean.isqrt() + 1
}

/// The entry allowances of the reader's tables. With a supplied key list,
/// every admitted key is one of those listed: count their actual parts
/// instead of guessing the distribution. Repeated listed keys only make
/// the allowance larger. Without that list the first pass still guesses.
fn table_rooms(expected: usize, parts: usize, among: Option<&[u64]>) -> Vec<usize> {
    if let Some(keys) = among {
        let mut rooms = vec![0; parts];
        for &key in keys {
            rooms[part_of(key, parts)] += 1;
        }
        rooms
    } else {
        vec![table_share(expected, parts); parts]
    }
}

/// The bucket count used by std's hashbrown tables for these entry types
/// (Rust 1.96, hashbrown 0.16.1): no allocation for zero entries, otherwise
/// at least four buckets and at most seven eighths filled. This is an
/// implementation model, checked against actual table capacities below;
/// it does not count control-group padding or allocator overhead.
fn buckets(share: usize) -> usize {
    if share == 0 {
        0
    } else {
        (share * 8).div_ceil(7).next_power_of_two().max(4)
    }
}

/// Minimum number of hash-table partitions. This is a policy limit, not
/// a guarantee of table occupancy or cache fit.
const PARTS_LEAST: usize = 8;

/// Choose at least one part per thread and at least [`PARTS_LEAST`].
/// Among counts below twice that minimum, minimize the estimated total
/// bucket count, breaking ties toward fewer parts. The estimate includes
/// per-part headroom and rounded table sizes; it does not guarantee occupancy.
fn parts_for(threads: usize, expected: usize) -> usize {
    let least = threads.max(PARTS_LEAST);
    (least..2 * least)
        .min_by_key(|&parts| parts * buckets(table_share(expected, parts)))
        .unwrap_or(least)
}

/// An estimate of the bytes [`distinct_relations`] holds beyond what it
/// keeps, for `expected` relations on `workers`: the parts' tables, each
/// its share of pairs in a hash table (counted from `among` when supplied,
/// otherwise guessed; a key, a `q` and a place an entry,
/// a control byte beside it, in [`buckets`], the parts as [`parts_for`]
/// counts them); and the lines
/// dealt and chosen, each line a [`Dealt`] in its part's run and at most
/// once a winner (a key, a `q` and the line's slice, in a table of the
/// same shape). The dealing pass enforces its line count. Batch payloads and
/// boundary windows are excluded: their actual bytes are charged before allocation,
/// including long lines. Growing first-pass tables are not bounded by this estimate.
/// Counting selected keys bounds their table entries, not this whole estimate.
#[must_use]
pub(crate) fn reading_bytes(workers: Parallelism, expected: usize, among: Option<&[u64]>) -> u64 {
    let threads = workers.count();
    let parts = parts_for(threads, expected);
    let entry = std::mem::size_of::<(u64, Kept)>() + 1;
    let tables = (table_rooms(expected, parts, among)
        .into_iter()
        .map(buckets)
        .sum::<usize>()
        * entry) as u64;
    let lines = (threads * BLOCKS_PER_WORKER * LINES_PER_BLOCK) as u64;
    let winner = ((std::mem::size_of::<(u64, (Q, &str))>() + 1) * 8).div_ceil(7) as u64;
    let dealt = lines * (std::mem::size_of::<Dealt<'_>>() as u64 + winner);
    tables + dealt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_limit_does_not_preallocate_the_requested_number_of_lines() {
        let empty = Harvest::of_lines(&[]);
        assert!(empty.lines_after(0, usize::MAX).expect("empty").is_empty());
        let small = Harvest::of_lines(&["one".to_owned()]);
        assert_eq!(small.lines_after(0, usize::MAX).expect("reads"), ["one"]);
    }

    #[test]
    fn sampling_skips_a_long_partial_line_and_keeps_the_following_line() {
        let text = format!("{}\nkept\nunfinished", "x".repeat(32_768));
        let path = file("skip-partial-line", &text);
        let harvest = Harvest::new(&[], std::slice::from_ref(&path)).expect("measured");
        assert_eq!(harvest.lines_after(1, 2).expect("reads"), ["kept"]);
        std::fs::remove_file(path).expect("removed");
    }

    /// Compare the implementation model with the library actually linked
    /// into this build, including tiny tables and growth boundaries.
    #[test]
    fn modeled_buckets_match_the_library_table_capacities() {
        for room in (0..=1_024).chain([1_791, 1_792, 1_793, 14_335, 14_336, 14_337]) {
            let table = Table::with_capacity_and_hasher(room, Default::default());
            let buckets = buckets(room);
            let capacity = if buckets < 8 {
                buckets.saturating_sub(1)
            } else {
                buckets / 8 * 7
            };
            assert_eq!(capacity, table.capacity(), "table room {room}");
        }
    }

    fn lines(text: &str) -> Vec<String> {
        text.lines().map(str::to_owned).collect()
    }

    fn file(name: &str, text: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("harvest-{}-{name}", std::process::id()));
        std::fs::write(&path, text).expect("a temporary file");
        path
    }

    /// The relation lines of a batch's runs, notes and blank lines left out.
    fn lines_in(buffers: &[Box<[u8]>], count: usize) -> Vec<String> {
        runs(buffers, count)
            .flat_map(|run| run.split(|&byte| byte == b'\n'))
            .filter(|line| line.first() != Some(&b'#') && !line.is_empty())
            .map(|line| String::from_utf8_lossy(line).into_owned())
            .collect()
    }

    #[test]
    fn a_harvest_reads_its_sources_in_order_without_notes_or_a_cut_line() {
        let first = file("first", "1,2:a\n# through 9\n\n3,4:b\n");
        let second = file("second", "5,6:c\n7,8:d");
        let harvest = Harvest::new(&lines("0,1:z"), &[first.clone(), second.clone()])
            .expect("the files are there");
        let mut buffers = Buffers::default();
        let expected: Vec<String> = lines("0,1:z\n1,2:a\n3,4:b\n5,6:c");
        // A target of six bytes: the text alone meets it, then the files
        // in pieces, each batch a piece or two, and the cut line dropped.
        let mut read = Vec::new();
        harvest
            .batches(6, 2, &mut buffers, None, |batch| {
                assert!(batch.iter().map(|buffer| buffer.len()).sum::<usize>() <= 2 * 6 + 12);
                read.push(lines_in(batch, 1));
            })
            .expect("the files read");
        assert_eq!(read[0], vec!["0,1:z".to_owned()], "the text first, alone");
        assert!(read.len() > 2, "{read:?}");
        assert_eq!(read.concat(), expected, "in order, the cut line dropped");
        let mut whole = Vec::new();
        harvest
            .batches(u64::MAX, 2, &mut buffers, None, |batch| {
                whole.push(lines_in(batch, 7))
            })
            .expect("the files read");
        assert_eq!(whole.len(), 1, "every source in one batch");
        assert_eq!(whole[0], expected, "the runs cut no line");
        // A target under a line: each line its own piece, the batches
        // a piece each, in order, and never a line cut.
        let mut pieced = Vec::new();
        harvest
            .batches(1, 1, &mut buffers, None, |batch| {
                assert_eq!(batch.len(), 1);
                pieced.extend(lines_in(batch, 1));
            })
            .expect("the files read");
        assert_eq!(pieced, expected, "a source cut at line ends");
        assert_eq!(buffers.pieces.len(), 1, "unused buffer slots were dropped");
        assert_eq!(harvest.middle_lines(10).expect("reads").len(), 2);
        assert!(
            harvest.lines_after(0, 0).expect("reads").is_empty(),
            "none asked, none given"
        );
        std::fs::remove_file(first).ok();
        std::fs::remove_file(second).ok();
    }

    /// Even boundary discovery must be admitted beside other holders. With
    /// too little room it refuses before reading the now-missing source;
    /// once admitted, a read error releases its temporary window's charge.
    #[test]
    fn a_boundary_window_is_admitted_before_reading() {
        let text = format!("{}\n", "x".repeat(2 * WINDOW_BYTES + 1));
        let path = file("admitted-boundary", &text);
        let harvest = Harvest::new(&[], std::slice::from_ref(&path)).unwrap();
        std::fs::remove_file(&path).unwrap();
        for room in [WINDOW_BYTES - 1, WINDOW_BYTES] {
            let memory = Memory::of(room as u64 + 17);
            let _other = memory.reserve(17).unwrap();
            let mut buffers = Buffers::default();
            let error = harvest
                .batches(1, 1, &mut buffers, Some(&memory), |_| {
                    panic!("no batch can be read")
                })
                .unwrap_err();
            assert_eq!(
                error.kind(),
                if room < WINDOW_BYTES {
                    io::ErrorKind::OutOfMemory
                } else {
                    io::ErrorKind::NotFound
                },
                "boundary admission precedes the read"
            );
            assert!(buffers.pieces.is_empty());
            assert_eq!(memory.standing().1, 17, "no temporary charge remains");
        }
        // A successful multi-window scan also releases its charge, and
        // the final short window ends at the measured length.
        std::fs::write(&path, &text).unwrap();
        let memory = Memory::of(WINDOW_BYTES as u64);
        assert_eq!(
            harvest.sources[0].line_end_from(0, Some(&memory)).unwrap(),
            text.len() as u64
        );
        assert_eq!(memory.standing().1, 0);
        std::fs::remove_file(path).unwrap();
    }

    /// A line longer than the target needs its actual bytes, not twice the
    /// target. On refusal neither its payload nor its callback is reached.
    #[test]
    fn a_long_line_is_admitted_before_its_buffer_is_allocated() {
        let text = format!("{}\n", "x".repeat(1_023));
        let path = file("admitted-long-line", &text);
        let harvest = Harvest::new(&[], std::slice::from_ref(&path)).unwrap();
        for room in [1_023, 1_024] {
            let memory = Memory::of(room + 17);
            let _other = memory.reserve(17).unwrap();
            let mut buffers = Buffers::default();
            let mut calls = 0;
            let result = harvest.batches(4, 2, &mut buffers, Some(&memory), |batch| {
                calls += 1;
                assert_eq!(&*batch[0], text.as_bytes());
                assert_eq!(memory.standing().1, 17 + 1_024);
            });
            if room == 1_023 {
                assert_eq!(result.unwrap_err().kind(), io::ErrorKind::OutOfMemory);
                assert_eq!(calls, 0);
                assert!(buffers.pieces.is_empty(), "refused before allocation");
                assert_eq!(memory.standing().1, 17);
            } else {
                result.unwrap();
                assert_eq!(calls, 1);
                assert_eq!(memory.standing().1, 17 + 1_024);
            }
            drop(buffers);
            assert_eq!(memory.standing().1, 17, "charge follows buffer lifetime");
        }
        std::fs::remove_file(path).unwrap();
    }

    /// An impossible capacity returns an I/O error before trying to read,
    /// without requesting an enormous allocation from the allocator.
    #[test]
    fn an_oversized_payload_returns_an_allocation_error() {
        let harvest = Harvest {
            sources: vec![Source::File {
                path: PathBuf::new(),
                bytes: usize::MAX as u64,
            }],
        };
        let mut buffers = Buffers::default();
        let error = harvest
            .batches(u64::MAX, 1, &mut buffers, None, |_| {
                panic!("an oversized payload cannot be read")
            })
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::OutOfMemory);
        assert!(buffers.pieces.iter().all(|buffer| buffer.is_empty()));
    }

    /// Growing and shrinking successive payloads does not charge old and
    /// new storage together: obsolete pieces are freed before replacement.
    #[test]
    fn buffer_replacement_charges_only_the_live_payload() {
        let paths: Vec<_> = [1_024, 2, 1_024]
            .into_iter()
            .enumerate()
            .map(|(index, size)| {
                file(
                    &format!("replace-charge-{index}"),
                    &format!("{}\n", "x".repeat(size - 1)),
                )
            })
            .collect();
        let harvest = Harvest::new(&[], &paths).unwrap();
        // The old 1,024-byte payload overlaps the next source's one-byte
        // boundary window, which is gone by the callback.
        let memory = Memory::of(1_024 + 1);
        let mut buffers = Buffers::default();
        let mut seen = Vec::new();
        harvest
            .batches(1, 2, &mut buffers, Some(&memory), |batch| {
                let bytes: usize = batch.iter().map(|piece| piece.len()).sum();
                assert_eq!(memory.standing().1, bytes as u64);
                seen.push(bytes);
            })
            .unwrap();
        assert_eq!(seen, [1_024, 2, 1_024]);
        drop(buffers);
        assert_eq!(memory.standing().1, 0);
        for path in paths {
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn a_refused_buffer_growth_keeps_the_previous_payload_charged() {
        let paths = [
            file("grow-charge-small", "a\n"),
            file("grow-charge-large", "long\n"),
        ];
        let harvest = Harvest::new(&[], &paths).unwrap();
        let memory = Memory::of(4);
        let mut buffers = Buffers::default();
        let mut calls = 0;
        let error = harvest
            .batches(1, 1, &mut buffers, Some(&memory), |_| calls += 1)
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::OutOfMemory);
        assert_eq!(calls, 1);
        assert_eq!(&*buffers.pieces[0], b"a\n");
        assert_eq!(memory.standing().1, 2);
        drop(buffers);
        assert_eq!(memory.standing().1, 0);
        for path in paths {
            std::fs::remove_file(path).unwrap();
        }
    }

    /// A long line followed by a short file exercises replacement of a
    /// buffer: the second exact read must use the short piece's length.
    #[test]
    fn a_short_file_after_a_long_line_uses_its_own_buffer_length() {
        let long = format!("{}\n", "x".repeat(1_023));
        let first = file("long-buffer", &long);
        let second = file("short-buffer", "y\n");
        let harvest = Harvest::new(&[], &[first.clone(), second.clone()]).expect("the files exist");
        let mut buffers = Buffers::default();
        let mut seen = Vec::new();
        harvest
            .batches(4, 2, &mut buffers, None, |batch| {
                assert_eq!(batch.len(), 1);
                seen.push(batch[0].to_vec());
            })
            .expect("both exact reads complete");
        assert_eq!(seen, vec![long.into_bytes(), b"y\n".to_vec()]);
        assert_eq!(buffers.pieces.len(), 1);
        assert_eq!(&*buffers.pieces[0], b"y\n");
        std::fs::remove_file(first).expect("remove the long file");
        std::fs::remove_file(second).expect("remove the short file");
    }

    /// A source past the target is read in pieces no larger than the
    /// target and a line, by as many readers as asked and no more, and a
    /// source that shrank since it was measured is an error.
    #[test]
    fn a_large_source_is_read_in_pieces_under_the_target_and_a_shrunk_one_refused() {
        let text: String = (0..500).map(|k| format!("{k},1:x\n")).collect();
        let large = file("large", &text);
        let harvest = Harvest::new(&[], std::slice::from_ref(&large)).expect("the file is there");
        let pieces = harvest.sources[0]
            .pieces(0, 1_000, None)
            .collect::<io::Result<Vec<_>>>()
            .expect("cut");
        assert!(pieces.len() > 3, "{} pieces", pieces.len());
        assert_eq!(pieces[0].offset, 0);
        let mut end = 0;
        for piece in &pieces {
            assert_eq!(piece.offset, end, "in order and whole");
            assert!(
                piece.length <= 1_000 + "499,1:x\n".len(),
                "{}",
                piece.length
            );
            assert_eq!(
                text.as_bytes()[piece.offset as usize + piece.length - 1],
                b'\n'
            );
            end += piece.length as u64;
        }
        assert_eq!(end, text.len() as u64);
        let mut buffers = Buffers::default();
        let mut batches = 0;
        let mut seen = Vec::new();
        harvest
            .batches(1_000, 3, &mut buffers, None, |batch| {
                batches += 1;
                let bytes: usize = batch.iter().map(|buffer| buffer.len()).sum();
                assert!(bytes <= 2 * 1_000 + 16, "a batch of {bytes} bytes");
                seen.extend(lines_in(batch, 2));
            })
            .expect("read");
        assert!(batches > 1);
        assert_eq!(seen.join("\n") + "\n", text);
        std::fs::write(&large, &text[..text.len() / 2]).expect("shrunk");
        assert!(
            harvest
                .batches(1_000, 3, &mut buffers, None, |_| {})
                .is_err(),
            "fewer bytes than measured"
        );
        std::fs::remove_file(large).ok();
    }

    /// Process a batch before inspecting boundaries in a later source.
    /// The later file is temporarily absent: eager whole-harvest piece
    /// collection fails before the callback can restore it.
    #[test]
    fn a_batch_is_processed_before_later_piece_boundaries_are_read() {
        let first = file("lazy-first", "0,1:x\n");
        let text = "2,3:y\n4,5:z\n";
        let later = file("lazy-later", text);
        let harvest = Harvest::new(&[], &[first.clone(), later.clone()]).expect("files exist");
        std::fs::remove_file(&later).expect("temporarily remove later file");
        let mut buffers = Buffers::default();
        let mut seen = Vec::new();
        let result = harvest.batches(4, 2, &mut buffers, None, |batch| {
            if seen.is_empty() {
                std::fs::write(&later, text).expect("restore later file unchanged");
            }
            seen.extend(lines_in(batch, 1));
        });
        std::fs::remove_file(first).ok();
        std::fs::remove_file(later).ok();
        result.expect("each batch is processed before the next is discovered");
        assert_eq!(seen, lines("0,1:x\n2,3:y\n4,5:z"));
    }

    /// A newline appended after the snapshot cannot complete its cut-off
    /// last line or move a piece's end beyond the recorded source length.
    #[test]
    fn appended_bytes_do_not_extend_a_gather_piece() {
        let path = file("gather-growth", "0,1:x\n2,3:");
        let harvest = Harvest::new(&[], std::slice::from_ref(&path)).expect("the file exists");
        let recorded = harvest.bytes();
        std::fs::write(&path, "0,1:x\n2,3:y\n4,5:z\n").expect("appended complete lines");
        let source = &harvest.sources[0];
        assert_eq!(
            source.line_end_from(recorded - 1, None).expect("reads"),
            recorded
        );
        assert_eq!(
            source.line_end_from(recorded, None).expect("no read"),
            recorded
        );
        let pieces = source
            .pieces(0, 6, None)
            .collect::<io::Result<Vec<_>>>()
            .expect("cut at recorded line ends");
        assert_eq!(
            pieces
                .last()
                .map(|piece| piece.offset + piece.length as u64),
            Some(recorded)
        );
        assert!(pieces
            .iter()
            .all(|piece| piece.offset + piece.length as u64 <= recorded));
        let mut buffers = Buffers::default();
        let mut read = Vec::new();
        harvest
            .batches(6, 1, &mut buffers, None, |batch| {
                read.extend(lines_in(batch, 1))
            })
            .expect("the snapshot reads");
        assert_eq!(read, vec!["0,1:x".to_owned()]);
        std::fs::remove_file(path).expect("remove fixture");
    }

    #[test]
    fn runs_cut_whole_lines_in_order_at_any_count() {
        let text: Vec<String> = (0..1_000).map(|k| format!("{k},{}:x", k % 7)).collect();
        let buffers = vec![Harvest::text(&text[..400]), Harvest::text(&text[400..])]
            .into_iter()
            .map(|source| match source {
                Source::Text(bytes) => bytes.into_boxed_slice(),
                Source::File { .. } => unreachable!("text"),
            })
            .collect::<Vec<_>>();
        for count in [0, 1, 2, 3, 64, 5_000] {
            assert!(runs(&buffers, count).all(|run| run
                .iter()
                .filter(|&&byte| byte == b'\n')
                .count()
                <= count.max(1)));
            assert_eq!(
                lines_in(&buffers, count),
                text,
                "at most {count} lines per run"
            );
        }
    }

    /// A dealing turn requests only its own runs. An exhausted buffer's
    /// incomplete tail is dropped before the next buffer is visited.
    #[test]
    fn runs_visit_later_buffers_only_when_requested() {
        let buffers = [
            Box::<[u8]>::from(&b"a\nb\nc\ncut"[..]),
            Box::<[u8]>::from(&b"no complete line"[..]),
            Box::<[u8]>::from(&b"d\ne\n"[..]),
        ];
        let visited = std::cell::Cell::new(0);
        let observed = buffers.iter().inspect(|_| visited.set(visited.get() + 1));
        let mut listed = runs(observed, 1);
        assert_eq!(visited.get(), 0, "constructing the iterator reads nothing");
        for expected in [b"a\n", b"b\n", b"c\n"] {
            assert_eq!(listed.next(), Some(expected.as_slice()));
            assert_eq!(visited.get(), 1, "no later buffer is requested");
        }
        assert_eq!(listed.next(), Some(&b"d\n"[..]));
        assert_eq!(visited.get(), 3);
        assert_eq!(listed.next(), Some(&b"e\n"[..]));
        assert_eq!(listed.next(), None);
        assert_eq!(visited.get(), 3);
    }

    /// Short failed duplicates span several dealing turns; a valid line
    /// after them must still be tried and kept once.
    #[test]
    fn short_records_are_all_read_across_dealing_turns() {
        let workers = Parallelism::Fixed(std::num::NonZeroUsize::new(1).expect("one"));
        let pair = PolynomialPair::new(
            rump::polynomial::PolyZ::from_i64_slice(&[1, 0, 1]),
            rump::polynomial::PolyZ::from_i64_slice(&[-2, 1]),
            &BigUint::from_u64(5),
            Some(1.0),
        )
        .expect("a common root modulo five");
        let bases = super::super::factor_bases::build(&pair, 32, 32, 0, workers);
        let valid = "0,1:2::";
        let expected = relation_io::from_line(valid, &bases, &pair).expect("a valid relation");
        let failed = 2 * BLOCKS_PER_WORKER * LINES_PER_BLOCK + 1;
        let mut text = b"0,1:\n".repeat(failed);
        text.extend_from_slice(format!("{valid}\n{valid}\n").as_bytes());
        let harvest = Harvest {
            sources: vec![Source::Text(text)],
        };
        let (kept, unreadable) = distinct_relations(
            &harvest,
            &bases,
            &pair,
            workers,
            0,
            None,
            None,
            |relation| relation,
        )
        .expect("text reads");
        assert_eq!(kept, vec![expected]);
        assert_eq!(unreadable, failed);
    }

    /// On these large fixtures, estimated bucket counts stay below 1.25
    /// times the 7/8-load requirement. This does not prove general occupancy
    /// or balance of actual partitions.
    #[test]
    fn the_parts_fill_their_tables() {
        for threads in [1, 3, 20, 64, 128] {
            let least = threads.max(PARTS_LEAST);
            for expected in [1_000_000, 21_000_000, 124_000_000, 1_000_000_000] {
                let parts = parts_for(threads, expected);
                assert!((least..2 * least).contains(&parts));
                let held = parts * buckets(table_share(expected, parts));
                let needed = expected * 8 / 7;
                assert!(
                    held * 4 < needed * 5,
                    "{threads} threads, {expected} pairs: {parts} parts hold {held} buckets for {needed}"
                );
                assert!(held <= least * buckets(table_share(expected, least)));
            }
        }
        // Nothing expected: the fewest parts the threads allow.
        assert_eq!(parts_for(8, 0), 8);
        assert_eq!(parts_for(20, 0), 20);
        assert_eq!(parts_for(0, 0), PARTS_LEAST);
    }

    /// Selected keys can all land in one part. Their actual tables must
    /// hold them without growth even if the separate expected count is low.
    #[test]
    fn selected_keys_fit_their_tables_even_when_concentrated() {
        for threads in [1, 4, 20] {
            for count in [0, 1, 7, 128, 1_000] {
                let keys: Vec<u64> = (0..count as u64).collect();
                let expected = count / 2;
                let parts = parts_for(threads, expected);
                let rooms = table_rooms(expected, parts, Some(&keys));
                let mut tables: Vec<Table> = rooms
                    .iter()
                    .map(|&room| Table::with_capacity_and_hasher(room, Default::default()))
                    .collect();
                let before: Vec<_> = tables.iter().map(Table::capacity).collect();
                for (place, &key) in keys.iter().enumerate() {
                    let part = part_of(key, parts);
                    assert_eq!(part, 0, "the fixture is concentrated");
                    tables[part].insert(key, Kept { q: None, place });
                }
                assert_eq!(tables.iter().map(Table::len).sum::<usize>(), count);
                assert_eq!(
                    tables.iter().map(Table::capacity).collect::<Vec<_>>(),
                    before,
                    "selected-key table grew: {count} keys, {threads} workers"
                );
            }
        }
        // A repeated request does not invalidate the upper bound.
        let rooms = table_rooms(0, 8, Some(&[0, 0, 1]));
        assert_eq!(rooms[0], 3);
        assert_eq!(rooms.iter().sum::<usize>(), 3);
    }

    #[test]
    fn the_parts_take_every_key_and_spread_them() {
        const PARTS: usize = 64;
        const KEYS: i128 = 64_000;
        let mut counts = [0usize; PARTS];
        for a in 0..KEYS {
            counts[part_of(fingerprint(a, 1), PARTS)] += 1;
        }
        // A binomial part of 1 000 keys: six standard deviations, 190.
        let mean = KEYS as usize / PARTS;
        assert!(
            counts.iter().all(|&count| count.abs_diff(mean) < 190),
            "{counts:?}"
        );
        assert_ne!(fingerprint(1, 2), fingerprint(2, 1));
        assert_ne!(fingerprint(-1, 0), fingerprint(0, -1));
    }

    #[test]
    fn every_byte_of_a_line_samples_that_line_including_its_newline() {
        struct Offsets(u8);
        impl RandomSource for Offsets {
            fn fill_bytes(&mut self, dest: &mut [u8]) {
                assert_eq!(dest.len(), 1);
                dest[0] = self.0;
                self.0 += 1;
            }
        }
        let harvest = Harvest {
            sources: vec![
                Source::Text(Vec::new()),
                Source::Text(b"a\nlonger\na\nlonger\n# note\n \ncut".to_vec()),
                Source::Text(Vec::new()),
                Source::Text(Vec::new()),
                Source::Text(b"first\nlast\n\xff\n".to_vec()),
                Source::Text(Vec::new()),
            ],
        };
        let draws = harvest
            .spread(
                harvest.bytes() as usize,
                Parallelism::Available,
                &mut Offsets(0),
            )
            .expect("text reads");
        let mut hits = HashMap::<String, usize>::new();
        for (offset, line) in draws.into_iter().enumerate() {
            let (index, local) = harvest.locate(offset as u64).expect("inside the harvest");
            assert_eq!(
                line,
                harvest.sources[index]
                    .containing_line(local)
                    .expect("text reads"),
                "byte {offset}"
            );
            if let Some(line) = line {
                *hits.entry(line).or_default() += 1;
            }
        }
        assert_eq!(
            hits,
            HashMap::from([
                ("a".to_owned(), 2 * "a\n".len()),
                ("longer".to_owned(), 2 * "longer\n".len()),
                ("first".to_owned(), "first\n".len()),
                ("last".to_owned(), "last\n".len()),
            ])
        );
        // Exact normalization over all byte offsets, with no statistical
        // threshold: every complete eligible line contributes exactly one.
        let total: usize = hits
            .iter()
            .map(|(line, &count)| {
                assert_eq!(count % (line.len() + 1), 0);
                count / (line.len() + 1)
            })
            .sum();
        assert_eq!(total, 6);
        assert_eq!(pair_of("-3,7:1,2::"), Some((-3, 7)));
        assert_eq!(pair_of("x,7:"), None);
    }

    #[test]
    fn a_sampled_line_can_span_several_windows() {
        let line = "x".repeat(3 * WINDOW_BYTES + 1);
        let text = format!("before\n{line}\nafter\n");
        let path = file("sampled-long-line", &text);
        let bytes = text.len() as u64;
        let start = "before\n".len();
        for source in [
            Source::Text(text.into_bytes()),
            Source::File {
                path: path.clone(),
                bytes,
            },
        ] {
            for within in [
                0,
                WINDOW_BYTES - 1,
                WINDOW_BYTES,
                2 * WINDOW_BYTES,
                line.len(),
            ] {
                assert_eq!(
                    source
                        .containing_line((start + within) as u64)
                        .expect("reads"),
                    Some(line.clone())
                );
            }
            assert_eq!(
                source
                    .containing_line((start + line.len() + 1) as u64)
                    .expect("reads"),
                Some("after".to_owned())
            );
        }
        std::fs::remove_file(path).expect("removed");
    }

    #[test]
    fn sampling_ignores_appends_and_refuses_a_shrunk_source() {
        let path = file("sampling-snapshot", "one\nunfinished");
        let harvest = Harvest::new(&[], std::slice::from_ref(&path)).expect("measured");
        std::fs::write(&path, "one\nunfinished\nappended\n").expect("appended");
        assert_eq!(
            harvest.sources[0].containing_line(0).expect("reads"),
            Some("one".to_owned())
        );
        assert_eq!(harvest.sources[0].containing_line(5).expect("reads"), None);
        assert_eq!(
            harvest.lines_after(0, 10).expect("reads"),
            vec!["one".to_owned()]
        );
        std::fs::write(&path, "o").expect("shrunk");
        assert_eq!(
            harvest.sources[0]
                .containing_line(0)
                .expect_err("shrinkage is an error")
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert_eq!(
            harvest
                .lines_after(0, 10)
                .expect_err("shrinkage is an error")
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
        std::fs::remove_file(path).expect("removed");
    }

    #[test]
    fn sampling_preserves_draws_independently_of_worker_count() {
        let text = "a longer line\nlast\n";
        let path = file("sampled-workers", text);
        let harvest = Harvest {
            sources: vec![
                Source::Text(Vec::new()),
                Source::Text(b"one\n".to_vec()),
                Source::Text(Vec::new()),
                Source::File {
                    path: path.clone(),
                    bytes: text.len() as u64,
                },
                Source::Text(Vec::new()),
            ],
        };
        let sample = |threads| {
            harvest
                .spread(
                    64,
                    Parallelism::Fixed(std::num::NonZeroUsize::new(threads).expect("workers")),
                    &mut crate::rng::seeded_rng(42),
                )
                .expect("text reads")
        };
        let serial = sample(1);
        assert_eq!(serial.len(), 64);
        assert_eq!(serial, sample(2));
        let only = Harvest::of_lines(&["same".to_owned()]);
        assert_eq!(
            only.spread(7, Parallelism::Available, &mut crate::rng::seeded_rng(42))
                .expect("reads"),
            vec![Some("same".to_owned()); 7]
        );
        let notes = Harvest::of_lines(&["# note".to_owned()]);
        assert_eq!(
            notes
                .spread(7, Parallelism::Available, &mut crate::rng::seeded_rng(42))
                .expect("reads"),
            vec![None; 7]
        );
        assert!(harvest
            .spread(0, Parallelism::Available, &mut crate::rng::seeded_rng(42))
            .expect("reads")
            .is_empty());
        assert!(Harvest::of_lines(&[])
            .spread(7, Parallelism::Available, &mut crate::rng::seeded_rng(42))
            .expect("reads")
            .is_empty());
        std::fs::remove_file(path).expect("removed");
    }

    #[test]
    fn multiplicities_count_valid_pairs_in_the_measured_sources() {
        use std::io::Write;

        let path = file("multiplicities", "1,2:ok\n1,2:bad\n3,4:ok\n6,7:ok\n2,3:cut");
        let mut harvest = Harvest::new(
            &lines("1,2:ok\n# 1,2:note\n\n1,2:invalid-utf8"),
            std::slice::from_ref(&path),
        )
        .expect("measured");
        // Invalid UTF-8 is skipped even where its pair is requested.
        if let Source::Text(text) = &mut harvest.sources[0] {
            text.splice(text.len() - 2..text.len() - 1, [0xff]);
        }
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .expect("append")
            .write_all(b"\n1,2:ok\n")
            .expect("appended past the measured end");
        let tried = std::cell::Cell::new(0);
        let counts = harvest
            .multiplicities(&[(1, 2), (3, 4), (1, 2), (9, 9)], |line| {
                tried.set(tried.get() + 1);
                line.ends_with(":ok")
            })
            .expect("read");
        assert_eq!(counts, [2, 1, 2, 0]);
        assert_eq!(tried.get(), 4, "only complete matching UTF-8 lines checked");
        assert!(harvest
            .multiplicities(&[], |_| panic!("no requests"))
            .expect("empty")
            .is_empty());
        std::fs::write(&path, "1").expect("shrunk");
        assert_eq!(
            harvest
                .multiplicities(&[(1, 2)], |_| true)
                .expect_err("shrunk")
                .kind(),
            io::ErrorKind::UnexpectedEof
        );
        std::fs::remove_file(path).expect("removed");
    }
}
