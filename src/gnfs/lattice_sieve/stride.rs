//! A stride is the arithmetic progression a prime's points form on a row of
//! the lattice. This module finds each prime's step, for a group of
//! lattices with one inversion a prime, and where the stride starts on each
//! row.

use super::super::factor_bases::Bases;
use super::super::lattice_geometry::QLattice;
use super::super::polynomial_pair;
use super::{Scratch, StripCandidate, NO_HINT, STEP_BATCH};

/// Whether `n` is a multiple of the modulus behind `reciprocal`; see
/// [`Stride::divisibility_reciprocal`].
pub(super) fn divides(n: u32, reciprocal: u64) -> bool {
    u64::from(n).wrapping_mul(reciprocal) <= reciprocal.wrapping_sub(1)
}

/// One side's row strides with the starts a strip recorded for them, read
/// for the hints of the strip's candidates.
pub(super) struct RowStarts<'a> {
    pub(super) strides: &'a [Stride],
    /// Each stride's start on each row, `recorded_rows` to a stride.
    pub(super) starts: &'a [u32],
    /// Each stride's [`Stride::divisibility_reciprocal`].
    pub(super) reciprocals: &'a [u64],
    pub(super) recorded_rows: usize,
}

impl RowStarts<'_> {
    /// Walks each stride with few hits on the strip over the candidate
    /// bitmap, pushing a hit at a candidate onto that candidate's hints, and
    /// leaves the other strides in `checked` for [`Self::check`].
    ///
    /// A stride hits a row at its recorded start and every `p` positions
    /// after it. Walking it costs a bit test at each of its `rows·⌈width/p⌉`
    /// positions; testing it costs a load, a compare and a multiplication
    /// at each candidate. A stride is walked when its positions are fewer
    /// than the candidates. The smallest primes, and the degenerate strides
    /// whose rows are hit everywhere or nowhere, are tested per candidate.
    /// Both read the same positions `start + t·p` below the width, so a
    /// candidate's hints are the same set either way.
    pub(super) fn resieve(
        &self,
        rows: usize,
        width: usize,
        candidates: &[StripCandidate],
        candidate_bits: &[u64],
        into: &mut [Vec<u32>],
        checked: &mut Vec<u32>,
    ) {
        checked.clear();
        let candidate_count = candidates.len() as u64;
        for (k, stride) in self.strides.iter().enumerate() {
            if stride.index == NO_HINT {
                continue;
            }
            let p = stride.modulus as u64;
            if stride.degenerate || p * candidate_count <= (rows * width) as u64 {
                checked.push(k as u32);
                continue;
            }
            for row in 0..rows {
                let from = row * width;
                let start = self.starts[k * self.recorded_rows + row] as usize;
                for position in (start..width).step_by(p as usize) {
                    let offset = from + position;
                    if (candidate_bits[offset >> 6] >> (offset & 63)) & 1 == 0 {
                        continue;
                    }
                    if let Ok(which) = candidates.binary_search_by_key(&offset, |c| c.offset) {
                        into[which].push(stride.index);
                    }
                }
            }
        }
    }

    /// Tests the strides [`Self::resieve`] left in `checked` at one
    /// candidate, at `offset` on row `row` of the strip, then sorts the
    /// candidate's hints and drops repeats.
    pub(super) fn check(&self, checked: &[u32], row: usize, offset: u32, into: &mut Vec<u32>) {
        for &k in checked {
            let k = k as usize;
            let start = self.starts[k * self.recorded_rows + row];
            if offset >= start && divides(offset - start, self.reciprocals[k]) {
                into.push(self.strides[k].index);
            }
        }
        into.sort_unstable();
        into.dedup();
    }
}

/// One prime's contribution to a lattice, reduced to what a row needs.
///
/// A prime divides its side's value at `(i, j)` exactly when
/// `i·α + j·β ≡ 0 (mod p)`, where `α` and `β` are fixed by the lattice and the
/// prime's root: `a − r·b` as a form in `(i, j)` for an affine root, and `b`
/// itself for the projective one. Only the `j` factor changes down the rows,
/// so the modular inverse is taken once here and a row costs one multiply.
pub(super) struct Stride {
    pub(super) modulus: i64,
    pub(super) weight: u8,
    /// The base entry whose logarithm this stride adds, or [`NO_HINT`].
    pub(super) index: u32,
    /// `−β·α⁻¹ (mod p)`, so row `j` starts at `i ≡ j·step`; for a
    /// degenerate stride, `β` itself.
    pub(super) step: i64,
    /// `α = 0`: the row is all-or-nothing, according to whether `j·β ≡ 0`.
    pub(super) degenerate: bool,
    /// One for a prime, and for a power `p^e` whose `α` is a unit. When
    /// `p^k` divides `α` for some `0 < k < e`, the power's hits lie on the
    /// rows `j ≡ 0 (mod row_period)` alone, and on them at
    /// `i ≡ (j / row_period)·step (mod modulus)`, where `modulus` is the
    /// power's remaining part; see [`Self::restricted`].
    pub(super) row_period: i64,
}

/// The step of a stride its lattice must set up alone: one whose `α` is
/// zero, or whose arithmetic does not fit a word. No step is this large,
/// since a step is below its prime and the prime within `u32`.
pub(super) const UNPREPARED: u32 = u32::MAX;

/// A lattice's basis `(u_a, u_b, v_a, v_b)` in words, with the bound a
/// root must be under for a stride's coefficients to stay in a word:
/// `|u_a|, |v_a| < 2⁶²` and `r·max(|u_b|, |v_b|) < 2⁶²`, so
/// `|u_a − r·u_b| < 2⁶³`.
#[derive(Clone, Copy)]
pub(super) struct WordBasis {
    u: (i64, i64),
    v: (i64, i64),
    root_bound: u64,
}

impl WordBasis {
    pub(super) fn of(lattice: &QLattice) -> Option<Self> {
        const MOST: u64 = 1 << 62;
        let word = |x: i128| i64::try_from(x).ok().filter(|x| x.unsigned_abs() < MOST);
        let (ua, ub) = (word(lattice.u.0)?, word(lattice.u.1)?);
        let (va, vb) = (word(lattice.v.0)?, word(lattice.v.1)?);
        let widest = ub.unsigned_abs().max(vb.unsigned_abs()).max(1);
        Some(Self {
            u: (ua, ub),
            v: (va, vb),
            root_bound: MOST / widest,
        })
    }
}

/// A modulus with `⌊(2⁶⁴ − 1)/p⌋`, for remainders by multiplication
/// (P. Barrett, *Implementing the Rivest Shamir and Adleman public key
/// encryption algorithm on a standard digital signal processor*, CRYPTO
/// '86, LNCS 263, 311–323).
///
/// With `m = ⌊(2⁶⁴ − 1)/p⌋`, `2⁶⁴ − p·m ≤ p`, so `n/p − n·m/2⁶⁴ ≤ n/2⁶⁴ <
/// 1`: the quotient `⌊n·m/2⁶⁴⌋` is the true one or one under it, and the
/// remainder it leaves is below `2p` and no more than `n`.
#[derive(Clone, Copy)]
struct Reciprocal {
    modulus: u64,
    reciprocal: u64,
}

impl Reciprocal {
    /// For a modulus that is not zero.
    fn of(modulus: u64) -> Self {
        Self {
            modulus,
            reciprocal: u64::MAX / modulus,
        }
    }

    /// `n mod p`.
    fn rem(self, n: u64) -> u64 {
        let quotient = ((u128::from(n) * u128::from(self.reciprocal)) >> 64) as u64;
        let remainder = n - quotient * self.modulus;
        if remainder >= self.modulus {
            remainder - self.modulus
        } else {
            remainder
        }
    }

    /// The residue of `n` in `0..p`.
    fn rem_euclid_i64(self, n: i64) -> u64 {
        let magnitude = self.rem(n.unsigned_abs());
        if n < 0 && magnitude != 0 {
            self.modulus - magnitude
        } else {
            magnitude
        }
    }
}

/// Each prime's step on each of the lattices, appended to `steps[k]` for
/// lattice `k` in the entries' order: `−β·α⁻¹ (mod p)` as
/// [`Stride::with_weight`] finds it, or [`UNPREPARED`].
///
/// The inverse is most of the cost of a stride, a Euclid of a dozen
/// divisions. One prime's `α` over several lattices are inverted together
/// (P. L. Montgomery, *Speeding the Pollard and elliptic curve methods of
/// factorization*, Math. Comp. 48 (1987), 243–264, §10.3.1): the running
/// products `c_k = α_0 ⋯ α_k`, one inverse of the last, and back down,
/// `α_k⁻¹ = c_{k−1}·c_k⁻¹` and `c_{k−1}⁻¹ = α_k·c_k⁻¹`. Three
/// multiplications an `α`, one Euclid a prime. A zero `α` is left out of
/// the products, which are then units.
pub(super) fn prepare_side(
    lattices: &[Option<WordBasis>],
    entries: impl Iterator<Item = (u64, u64)>,
    steps: &mut [Vec<u32>],
) {
    debug_assert!(lattices.len() <= STEP_BATCH);
    for (prime, root) in entries {
        let mut alphas = [0u64; STEP_BATCH];
        let mut betas = [0u64; STEP_BATCH];
        let mut products = [1u64; STEP_BATCH];
        let mut running = 1u64;
        // Residues below a prime within `u32` multiply inside a word.
        let in_word = prime <= u64::from(u32::MAX);
        let projective = polynomial_pair::is_projective(prime, root);
        // Every remainder here is by the one prime, so by its reciprocal.
        let by_prime = Reciprocal::of(prime);
        for (k, basis) in lattices.iter().enumerate() {
            if let Some(basis) = basis.filter(|basis| in_word && root < basis.root_bound) {
                let (alpha, beta) = if projective {
                    (
                        by_prime.rem_euclid_i64(basis.u.1),
                        by_prime.rem_euclid_i64(basis.v.1),
                    )
                } else {
                    let r = root as i64;
                    (
                        by_prime.rem_euclid_i64(basis.u.0 - r * basis.u.1),
                        by_prime.rem_euclid_i64(basis.v.0 - r * basis.v.1),
                    )
                };
                alphas[k] = alpha;
                betas[k] = beta;
                if alpha != 0 {
                    running = by_prime.rem(running * alpha);
                }
            }
            products[k] = running;
        }
        let mut inverse = rump::modular::mod_inverse_u64(running, prime)
            .expect("a product of units modulo a prime is a unit");
        for k in (0..lattices.len()).rev() {
            let alpha = alphas[k];
            let step = if alpha == 0 {
                UNPREPARED
            } else {
                let before = if k == 0 { 1 } else { products[k - 1] };
                let alpha_inverse = by_prime.rem(inverse * before);
                inverse = by_prime.rem(inverse * alpha);
                let negated_beta = if betas[k] == 0 { 0 } else { prime - betas[k] };
                by_prime.rem(negated_beta * alpha_inverse) as u32
            };
            steps[k].push(step);
        }
    }
}

/// Prepares the base primes' steps on up to [`STEP_BATCH`] lattices, for
/// [`super::sweep`] to read as lattice `0`, `1`, … of the scratch.
pub(super) fn prepare_steps(bases: &Bases, lattices: &[QLattice], scratch: &mut Scratch) {
    let mut word_bases = [None; STEP_BATCH];
    for (basis, lattice) in word_bases.iter_mut().zip(lattices) {
        *basis = WordBasis::of(lattice);
    }
    let word_bases = &word_bases[..lattices.len()];
    for steps in [&mut scratch.rational.steps, &mut scratch.algebraic.steps] {
        steps.resize_with(STEP_BATCH, Vec::new);
        steps.iter_mut().for_each(Vec::clear);
    }
    prepare_side(
        word_bases,
        bases.rational.iter().map(|e| (e.prime, e.root)),
        &mut scratch.rational.steps,
    );
    prepare_side(
        word_bases,
        bases.algebraic.iter().map(|e| (e.prime, e.root)),
        &mut scratch.algebraic.steps,
    );
}

impl Stride {
    /// The stride for a prime, or a prime power `p^e`, with a root modulo it,
    /// adding `weight` (for a power, `log p`, its share beyond the prime's
    /// own stride) and naming base entry `index`. A power whose row start's
    /// coefficient is divisible by `p` but not `p^e`, so not invertible
    /// modulo the power, gets the stride of [`Self::restricted`].
    pub(super) fn with_weight(
        lattice: &QLattice,
        modulus: u64,
        root: u64,
        weight: u8,
        index: u32,
    ) -> Self {
        Self::with_form(lattice, modulus, root, false, weight, index)
    }

    /// The stride of a lift `root` of the projective root modulo `modulus`,
    /// a root of the reversed polynomial: it divides where `b ≡ root·a`.
    pub(super) fn reversed(lattice: &QLattice, modulus: u64, root: u64, weight: u8) -> Self {
        Self::with_form(lattice, modulus, root, true, weight, NO_HINT)
    }

    fn with_form(
        lattice: &QLattice,
        modulus: u64,
        root: u64,
        reversed: bool,
        weight: u8,
        index: u32,
    ) -> Self {
        let prime = modulus;
        let signed = i64::try_from(modulus).expect("stride modulus exceeds i64");
        let p = i128::from(signed);
        // The form is a - r*b, b for a projective root, or b - r*a
        // for a reversed root. Use word arithmetic exactly when its
        // operands, product and difference fit; otherwise use two words.
        let projective = !reversed && polynomial_pair::is_projective(prime, root);
        let coefficient = |(a, b): (i128, i128)| {
            let (a, b) = if reversed { (b, a) } else { (a, b) };
            let in_word = || {
                let b = i64::try_from(b).ok()?;
                let value = if projective {
                    b
                } else {
                    let a = i64::try_from(a).ok()?;
                    let r = i64::try_from(root).ok()?;
                    a.checked_sub(r.checked_mul(b)?)?
                };
                Some(value.rem_euclid(signed))
            };
            in_word().map(i128::from).unwrap_or_else(|| {
                let value = if projective {
                    b
                } else {
                    a.rem_euclid(p)
                        - (u128::from(root) * b.rem_euclid(p) as u128 % u128::from(prime)) as i128
                };
                value.rem_euclid(p)
            })
        };
        let (alpha, beta) = (coefficient(lattice.u), coefficient(lattice.v));
        if alpha != 0 {
            let Some(inverse) = rump::modular::mod_inverse_u64(alpha as u64, p as u64) else {
                return Self::restricted(modulus, alpha as u64, beta as u64, weight, index);
            };
            // (−β)·α⁻¹ mod p as unsigned words: both factors are below p,
            // so the product fits two words and one unsigned remainder
            // replaces a signed two-word one.
            let negated_beta = (prime - beta as u64) % prime;
            // Both factors are below the prime, so a base bound under 2³²
            // keeps their product inside a word and the remainder a word
            // division. The two-word form is a call to the compiler's
            // 128-bit division, which costs several times a word's, and this
            // runs once a stride of every lattice.
            let step = if prime < 1 << 32 {
                (negated_beta * inverse % prime) as i64
            } else {
                (u128::from(negated_beta) * u128::from(inverse) % u128::from(prime)) as i64
            };
            Self {
                modulus: signed,
                weight,
                index,
                step,
                degenerate: false,
                row_period: 1,
            }
        } else {
            Self {
                modulus: signed,
                weight,
                index,
                step: beta as i64,
                degenerate: true,
                row_period: 1,
            }
        }
    }

    /// The stride of a power `p^e` whose form `i·α + j·β` has `α` divisible
    /// by `p` but not by `p^e`, so `α` has no inverse modulo the power. With
    /// `g = gcd(α, p^e)` and `h = gcd(β, g)`, the congruence
    /// `i·α + j·β ≡ 0 (mod p^e)` asks `g/h | j` of the row, and on such a
    /// row `j = (g/h)·j'` it reads `i·(α/g) + j'·(β/h) ≡ 0 (mod p^e/g)`,
    /// where `α/g` is a unit. The lattice meets about one root in `p` this
    /// way, since `α` is as good as uniform modulo `p`, and without it the
    /// sieve's logarithm falls short on relations rich in 2, 3 and 5.
    fn restricted(power: u64, alpha: u64, beta: u64, weight: u8, index: u32) -> Self {
        debug_assert_eq!(index, NO_HINT, "a power's stride carries no hint");
        let g = rump::number_theory::gcd_u64(alpha, power);
        let h = rump::number_theory::gcd_u64(beta, g);
        let modulus = power / g;
        let unit = alpha / g;
        let inverse = rump::modular::mod_inverse_u64(unit % modulus, modulus)
            .expect("the coefficient over its common factor with the power is a unit");
        let c = (beta / h) % modulus;
        let step = ((modulus - c) % modulus) as u128 * u128::from(inverse) % u128::from(modulus);
        Self {
            modulus: modulus as i64,
            weight,
            index,
            step: step as i64,
            degenerate: false,
            row_period: (g / h) as i64,
        }
    }

    /// Whether row `j` has any hit of this stride; every row does but a
    /// restricted power's.
    pub(super) fn on_row(&self, j: i64) -> bool {
        self.row_period == 1 || j % self.row_period == 0
    }

    /// The stride of a base prime whose step [`prepare_side`] found, or
    /// [`Self::with_weight`]'s where it did not.
    pub(super) fn prepared(
        lattice: &QLattice,
        prime: u64,
        root: u64,
        weight: u8,
        index: u32,
        step: u32,
    ) -> Self {
        if step == UNPREPARED {
            return Self::with_weight(lattice, prime, root, weight, index);
        }
        Self {
            modulus: prime as i64,
            weight,
            index,
            step: i64::from(step),
            degenerate: false,
            row_period: 1,
        }
    }

    /// `(j·multiplier + offset) mod p`, in one word while the product fits
    /// and in two otherwise.
    fn row_start(&self, multiplier: i64, offset: i64, j: i64) -> i64 {
        let p = self.modulus;
        match j
            .checked_mul(multiplier)
            .and_then(|x| x.checked_add(offset))
        {
            Some(value) => value.rem_euclid(p),
            None => {
                let wide = i128::from(j) * i128::from(multiplier) + i128::from(offset);
                wide.rem_euclid(i128::from(p)) as i64
            }
        }
    }

    /// The multiplier that tests an offset difference for divisibility by
    /// this stride's modulus with one multiplication: `n·c mod 2⁶⁴ < c`
    /// exactly when the modulus divides `n`, for `n` below `2³²` and
    /// `c = ⌈2⁶⁴/p⌉` (Lemire, Kaser & Kurz, *Faster remainder by direct
    /// computation*, Software: Practice and Experience 49 (2019), 953–964).
    /// A degenerate stride's row is hit everywhere or nowhere, so its
    /// multiplier is zero, which passes every difference, and its recorded
    /// start says which.
    pub(super) fn divisibility_reciprocal(&self) -> u64 {
        if self.degenerate {
            0
        } else {
            u64::MAX / self.modulus as u64 + 1
        }
    }

    /// Whether this stride hits `offset` on row `j` — the same congruence
    /// [`Self::apply_strip`] writes, asked of one position.
    #[cfg(test)]
    pub(super) fn hits(&self, offset: usize, i_bound: i64, j: i64) -> bool {
        let p = self.modulus;
        if self.degenerate {
            return self.row_start(self.step, 0, j) == 0;
        }
        if !self.on_row(j) {
            return false;
        }
        let start = self.row_start(self.step, i_bound, j / self.row_period);
        (offset as i64 - start).rem_euclid(p) == 0
    }

    /// Where the stride stands at row `first`, for [`Self::apply_strip`] to
    /// carry on from: the row's start, `(first·step + i_bound) mod p`, or
    /// for a degenerate stride `first·β mod p`, zero where the row is hit;
    /// for a restricted power, the start of its first row at or after
    /// `first`. One remainder a stride a lattice; the rows after it are an
    /// add and a wrap each.
    pub(super) fn standing_at(&self, i_bound: i64, first: i64) -> u32 {
        if self.degenerate {
            self.row_start(self.step, 0, first) as u32
        } else {
            // The first row at or after `first` that the stride is on; one
            // for every row but a restricted power's.
            let first_hit_row = (first + self.row_period - 1) / self.row_period;
            self.row_start(self.step, i_bound, first_hit_row) as u32
        }
    }

    /// Adds to every position of the strip's `rows` rows from row `first`
    /// that this stride hits, from where it stands in `standing`, which it
    /// leaves standing at the row after: `logs` holds the rows one after
    /// another, `width` positions each. Each row's start is recorded in
    /// `starts` for a candidate's row hints; for a degenerate stride, zero
    /// where the row is hit and `u32::MAX` where it is not, and `u32::MAX`
    /// on the rows a restricted power misses.
    pub(super) fn apply_strip(
        &self,
        logs: &mut [u8],
        i_bound: i64,
        first: i64,
        rows: i64,
        starts: &mut [u32],
        standing: &mut u32,
    ) {
        let p = self.modulus;
        debug_assert!((0..p).contains(&self.step));
        let width = 2 * i_bound;
        let weight = self.weight;
        // A position with `i` and `j` both even is a pair with `a` and `b`
        // both even, no relation: the lattice's basis has odd determinant
        // `q`, so it is invertible modulo two and sends the even pair to
        // the even pair and nothing else to it. On an even row the
        // positions of `i`'s even parity, offset `≡ i_bound (mod 2)`, are
        // left alone: an odd modulus steps over them two strides at a time
        // from its first hit of the other parity, an even modulus lands on
        // one parity only and an even row of the wrong parity is a row of
        // nothing; a quarter of every stride's hits. The fill does the same
        // for the walked strides.
        let skipped = (i_bound & 1) as usize;
        if self.degenerate {
            // The row is all-or-nothing, by whether `j·β ≡ 0 (mod p)`.
            let mut value = i64::from(*standing);
            let beta = self.step;
            for row in 0..rows {
                if value == 0 {
                    starts[row as usize] = 0;
                    let from = (row * width) as usize;
                    let row_logs = &mut logs[from..from + width as usize];
                    if (first + row) & 1 == 0 {
                        for slot in row_logs.iter_mut().skip(1 - skipped).step_by(2) {
                            *slot = slot.saturating_add(weight);
                        }
                    } else {
                        for slot in row_logs.iter_mut() {
                            *slot = slot.saturating_add(weight);
                        }
                    }
                } else {
                    starts[row as usize] = u32::MAX;
                }
                value += beta;
                if value >= p {
                    value -= p;
                }
            }
            *standing = value as u32;
            return;
        }
        // i ≡ j·step (mod p); the row is indexed by i + i_bound. The hits
        // are stepped by index over the row's slice: the index stays below
        // the width by the loop's own test, so the write is unchecked,
        // where a stepping iterator with a saturating add costs twice as
        // much a hit.
        let mut start = i64::from(*standing);
        let step = self.step;
        let (stride, width) = (p as usize, width as usize);
        let add_row_logs = |logs: &mut [u8], row: usize, start: i64| {
            let row_logs = &mut logs[row * width..(row + 1) * width];
            let mut i = start as usize;
            let mut by = stride;
            if (first + row as i64) & 1 == 0 {
                if stride & 1 == 1 {
                    if i & 1 == skipped {
                        i += stride;
                    }
                    by = 2 * stride;
                } else if i & 1 == skipped {
                    return;
                }
            }
            while i < width {
                row_logs[i] = row_logs[i].saturating_add(weight);
                i += by;
            }
        };
        if self.row_period > 1 {
            // A restricted power: its rows alone, from the first at or
            // after `first`, so a strip without one costs a division.
            starts[..rows as usize].fill(u32::MAX);
            let period = self.row_period;
            let mut j = (first + period - 1) / period * period;
            while j < first + rows {
                starts[(j - first) as usize] = start as u32;
                add_row_logs(logs, (j - first) as usize, start);
                start += step;
                if start >= p {
                    start -= p;
                }
                j += period;
            }
            *standing = start as u32;
            return;
        }
        for (row, recorded) in starts[..rows as usize].iter_mut().enumerate() {
            *recorded = start as u32;
            add_row_logs(logs, row, start);
            start += step;
            if start >= p {
                start -= p;
            }
        }
        *standing = start as u32;
    }
}
