//! Discrete logarithms in a prime field, by index calculus.
//!
//! For a safe prime `p = 2q + 1` and a primitive root `g`, find `x` with
//! `g^x ≡ h (mod p)` by collecting smooth powers of `g`. Following Western
//! and Miller, *Tables of Indices and Primitive Roots*, Royal Society
//! Mathematical Tables 9 (1968), each relation gives
//!
//! ```text
//! g^e mod p = ∏ pᵢ^aᵢ  =>  e ≡ Σ aᵢ log_g(pᵢ) (mod 2q).
//! ```
//!
//! A primitive root ensures every factor-base prime has a logarithm. Solve
//! modulo `q`, where linear algebra is over a field, then distinguish the
//! two lifts modulo `2q` by checking `g^x`. A smooth `h·g^s` gives the target
//! logarithm from the factor-base logarithms.
//!
//! Singleton columns are removed with their defining relations and recovered
//! by back-substitution after solving the remaining core. The inhomogeneous
//! system `A·l = e` becomes `[A | −e]·(l, 1) = 0`, and dense elimination
//! over the field finds its kernel. A kernel vector must have a nonzero
//! final coordinate before it can be normalized to recover logarithms.
//! Insufficient rank or exhausted search budgets can make the attempt fail.
//!
//! The solve is conservative by choice: it takes a core whose kernel is one
//! line, the logarithms' own, and refuses a wider kernel, though some
//! coordinates might be fixed in one; it is not a general solver of partial
//! linear systems. What lives: the base, `O(π(B))` primes for the bound
//! `B`; the relations, `O(nnz)` entries; and the elimination, up to `w²`
//! field elements of `⌈bits(q)/64⌉` words for a core of width `w`, which is
//! what bounds the sizes it serves ([`DiscreteLogError::TooLarge`]).

use rump::modular::mod_pow;
use rump::number_theory::primes_below;
use rump::random::RandomSource;
use rump::BigUint;

/// What a caller may choose about an index-calculus run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscreteLogOptions {
    /// Primes below this are the factor base. Zero asks for the schedule.
    pub bound: u64,
    /// Smooth values to gather beyond the factor base's size, a chosen
    /// oversampling.
    ///
    /// The logarithms need independent equations one fewer than the columns,
    /// the constant column being the normalisation; the quota is the columns
    /// plus this, so that relations that depend on the others still leave
    /// enough. It is a choice, not a requirement: fewer can do.
    pub surplus: usize,
    /// Random exponents to try before giving up, per phase. It counts
    /// exponents, not raw draws: each exponent takes the draws its sampler
    /// needs: for an order `n` with `R = 2^bits(n)`, at most `R/(n − 1)`
    /// expected under independent uniform raw draws, so at most four.
    pub attempts: usize,
}

impl Default for DiscreteLogOptions {
    fn default() -> Self {
        Self {
            bound: 0,
            surplus: SURPLUS,
            attempts: ATTEMPTS,
        }
    }
}

/// Relations gathered beyond what the system needs.
///
/// Not derived; set by hand. A relation that depends on the others costs a
/// row and gives nothing, and the share that do is not modelled here — the
/// margin is generous because a re-run costs a whole collection.
const SURPLUS: usize = 8;

/// Random exponents tried before a phase gives up.
///
/// Not derived; set by hand, as a rail rather than a tuning: a run that
/// needs this many has the wrong bound, and the caller should hear that
/// rather than wait.
const ATTEMPTS: usize = 2_000_000;

/// A floor on the base, not a tuned value: the schedule asks for less than
/// this below about twenty bits, and a base of a handful of primes spans
/// nothing. The exact figure hardly matters, because below twenty bits index
/// calculus is the wrong method anyway — `√p` is under 1 024 steps there, so
/// baby-step giant-step beats it outright. Sixty-four leaves the eighteen
/// primes under it, enough that a caller who asks regardless gets an answer
/// rather than an empty base.
const SMALLEST_BOUND: u64 = 64;

/// The largest bound `B` this module will choose for itself, `2²²`, below
/// which there are `π(B) = 295 947` primes. The solve is dense elimination
/// over the core left by pruning, `w²` field elements for a core of width
/// `w`; at a core of this width that is some 10¹¹ elements, past any host's
/// memory. So the schedule's upper end is not reachable in practice: the
/// module refuses only what its arithmetic cannot address
/// ([`DiscreteLogError::TooLarge`]) and leaves the rest to the operating
/// system's memory limit. A sparse solve, which would make this bound
/// usable, is not written.
const LARGEST_BOUND: u64 = 1 << 22;

/// The factor-base bound for a prime of `bits` bits.
///
/// Index calculus over `GF(p)` runs in `L_p[1/2, √2]` with a base of
/// `exp(√(½·ln p·ln ln p))` primes (Odlyzko, *Discrete logarithms in finite
/// fields and their cryptographic significance*, EUROCRYPT '84), and this is
/// that expression, which is also the quadratic sieve's balance. Not
/// measured: this module exists to be right, and the sieve version is where
/// speed will be argued.
///
/// The schedule is what this returns between about twenty and about 146
/// bits; outside that window a rail is. The upper rail is the one that
/// matters: from 146 bits up this returns less than `L_p[1/2, √2]` asks for,
/// smooth values grow scarce at a bound that small, and a run is expected to
/// end in [`DiscreteLogError::NoRelations`] rather than merely take longer;
/// that is the heuristic's reading, not a shown outcome. The rail is a
/// refusal to guess at sizes this module has never been run at, not a
/// ceiling on the mathematics: a caller with a larger `p` sets
/// [`DiscreteLogOptions::bound`] and owns the choice.
fn scheduled_bound(bits: u64) -> u64 {
    let ln_p = bits as f64 * std::f64::consts::LN_2;
    let exponent = (0.5 * ln_p * ln_p.ln()).sqrt();
    (exponent.exp() as u64).clamp(SMALLEST_BOUND, LARGEST_BOUND)
}

/// Why a run found no logarithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscreteLogError {
    /// `p` is not a safe prime above three, `g` is not a primitive root,
    /// `h` is not a nonzero residue below `p`, or the factor base is empty.
    Inputs,
    /// The random search tried [`DiscreteLogOptions::attempts`] exponents in a
    /// phase without finding enough smooth values. That is what was
    /// observed; it suggests a bound too small for `p`, or too few attempts,
    /// and does not show which.
    NoRelations,
    /// The system did not determine the factor base's logarithms: the
    /// relations did not have rank one below the core's width.
    NoSolution,
    /// A size the module's arithmetic cannot address: a bound past `2³²`,
    /// whose primes the `u32` columns could not number, or columns whose
    /// dense elimination, `w²` field elements of `⌈bits(q)/64⌉` words at
    /// `w` the columns, would not fit the address space. Refused before
    /// anything is built.
    TooLarge,
}

impl std::fmt::Display for DiscreteLogError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Inputs => write!(
                f,
                "p, g and h are not a safe-prime group and an element of it"
            ),
            Self::NoRelations => write!(
                f,
                "the attempts ran out before enough smooth values were found"
            ),
            Self::NoSolution => write!(f, "the relations did not determine the logarithms"),
            Self::TooLarge => write!(
                f,
                "the base or its system is past what this solve addresses"
            ),
        }
    }
}

impl std::error::Error for DiscreteLogError {}

/// `x` with `g^x ≡ h (mod p)`, for a safe prime `p` and a primitive root `g`.
///
/// `q = (p − 1)/2` must be prime and `g` must generate the whole of
/// `(ℤ/p)*`; see the module header for why nothing smaller will do. The
/// caller owns the randomness, as elsewhere in this crate, and the answer is
/// verified against `h` before it is returned, so a wrong one is an error
/// and never a result.
///
/// # Panics
///
/// When `rng` reaches either of rump's two retry limits while drawing an
/// exponent: 256 rejected draws in a row from the range sampler (a source
/// whose output stays at or above the bound), or 256 zeros in a row from the
/// nonzero sampler. Independent uniform draws make either very unlikely.
pub fn discrete_log(
    p: &BigUint,
    g: &BigUint,
    h: &BigUint,
    options: &DiscreteLogOptions,
    rng: &mut dyn RandomSource,
) -> Result<BigUint, DiscreteLogError> {
    let Some(q) = safe_prime_half(p) else {
        return Err(DiscreteLogError::Inputs);
    };
    if !primitive_root(p, &q, g) || h.is_zero() || *h >= *p {
        return Err(DiscreteLogError::Inputs);
    }
    let bound = if options.bound == 0 {
        scheduled_bound(p.bits() as u64)
    } else {
        options.bound
    };
    if !addressable(bound, &q) {
        return Err(DiscreteLogError::TooLarge);
    }
    let base = primes_below(bound);
    if base.is_empty() {
        return Err(DiscreteLogError::Inputs);
    }

    let logs = base_logarithms(p, &q, g, &base, options, rng)?;
    let residue = target_logarithm(p, &q, g, h, &base, &logs, options, rng)?;
    // The logarithm is known modulo q; modulo 2q it is one of two values,
    // and `h` says which.
    for candidate in [residue.clone(), residue.add(&q)] {
        if mod_pow(g, &candidate, p) == *h {
            return Ok(candidate);
        }
    }
    Err(DiscreteLogError::NoSolution)
}

/// Whether a base below `bound` and its system fit the arithmetic: the
/// columns are `u32`, so the bound is at most `2³²`; and the elimination
/// over a core as wide as the columns, at most `bound + 1`, holds `w²` field
/// elements of `⌈bits(order)/64⌉` words, which must be addressable. The
/// second takes the base's primes as the bound, a count never reached, so
/// it refuses a little early and never late.
fn addressable(bound: u64, order: &BigUint) -> bool {
    let Ok(columns) = u32::try_from(bound) else {
        return false;
    };
    let limbs = order.bits().div_ceil(64);
    (columns as usize)
        .checked_add(1)
        .and_then(|width| width.checked_pow(2))
        .and_then(|cells| cells.checked_mul(limbs))
        .and_then(|words| words.checked_mul(std::mem::size_of::<u64>()))
        .is_some()
}

/// `q` with `p = 2q + 1`, both prime, or `None`.
fn safe_prime_half(p: &BigUint) -> Option<BigUint> {
    if *p <= BigUint::from_u64(4) || !p.is_odd() {
        return None;
    }
    let (q, _) = p.sub(&BigUint::one()).div_rem_u64(2);
    (rump::number_theory::is_probable_prime(p) && rump::number_theory::is_probable_prime(&q))
        .then_some(q)
}

/// Whether `g` generates the whole of `(ℤ/p)*`, for `p = 2q + 1`.
///
/// The group has order `2q`, so an element is a primitive root exactly when
/// it is neither a square nor `±1`: its order divides `2q` and is not `1`,
/// `2` or `q`.
fn primitive_root(p: &BigUint, q: &BigUint, g: &BigUint) -> bool {
    let one = BigUint::one();
    if g.is_zero() || *g >= *p || *g == one {
        return false;
    }
    mod_pow(g, q, p) != one && g.mul(g).rem(p) != one
}

/// The logarithms, modulo `q`, of the base primes the relations determine,
/// and `None` for the rest.
///
/// Relations are collected to a quota, the columns plus the surplus, a
/// collection at a time. That quota is a choice; what the solve needs is a
/// core of rank one below its width ([`kernel_line`]), which can take fewer
/// rows. So when the attempts run out the rows already found are solved
/// before the run reports [`DiscreteLogError::NoRelations`].
fn base_logarithms(
    p: &BigUint,
    order: &BigUint,
    g: &BigUint,
    base: &[u64],
    options: &DiscreteLogOptions,
    rng: &mut dyn RandomSource,
) -> Result<Vec<Option<BigUint>>, DiscreteLogError> {
    let columns = base.len() + 1;
    let field = rump::gfp::Field::new(order.clone()).ok_or(DiscreteLogError::Inputs)?;
    let mut rows: Vec<Vec<(u32, i64)>> = Vec::new();
    let mut tried = 0usize;
    let exponent_bound = relation_exponent_bound(&p.sub(&BigUint::one()));

    // Collect, prune, solve; if the core will not span, collect more. The
    // first pass asks for a little over the columns, which is enough once
    // the rare primes have been pruned away.
    for _ in 0..COLLECTIONS {
        let wanted = rows
            .len()
            .checked_add(columns)
            .and_then(|rows| rows.checked_add(options.surplus))
            .ok_or(DiscreteLogError::TooLarge)?;
        while rows.len() < wanted {
            if tried >= options.attempts {
                return solve(&rows, columns, &field, p, g, base)
                    .ok_or(DiscreteLogError::NoRelations);
            }
            tried += 1;
            let e = random_exponent(&exponent_bound, rng);
            let value = mod_pow(g, &e, p);
            let Some(exponents) = factor_over(&value, base) else {
                continue;
            };
            rows.push(relation_row(&exponents, &e, base.len()));
        }
        if let Some(logs) = solve(&rows, columns, &field, p, g, base) {
            return Ok(logs);
        }
    }
    Err(DiscreteLogError::NoSolution)
}

/// Collections attempted before the run ends in
/// [`DiscreteLogError::NoSolution`].
///
/// Not derived; a rail set by hand. Each collection adds the same number,
/// the columns plus [`DiscreteLogOptions::surplus`], so four hold four times
/// that. A system that has not spanned by then might with more relations;
/// the rail ends the attempt, it does not show that none would succeed.
const COLLECTIONS: usize = 4;

/// The base logarithms from these relations, or `None` if they will not span.
///
/// Prunes to a core, solves the core by elimination ([`kernel_line`]), and
/// recovers the pruned logarithms by back-substitution.
fn solve(
    rows: &[Vec<(u32, i64)>],
    columns: usize,
    field: &rump::gfp::Field,
    p: &BigUint,
    g: &BigUint,
    base: &[u64],
) -> Option<Vec<Option<BigUint>>> {
    let (core, removed) = prune(rows, columns);
    if core.is_empty() {
        // Every row was pruned: the constant is one, and substitution
        // gives each pruned column from it and those before.
        let mut logs: Vec<Option<BigUint>> = vec![None; columns];
        logs[base.len()] = Some(BigUint::one());
        substitute(rows, &removed, field, &mut logs);
        let recovered: Vec<Option<BigUint>> = logs[..base.len()].to_vec();
        return (recovered.iter().any(Option::is_some) && logs_hold(p, g, base, &recovered))
            .then_some(recovered);
    }
    // The core's columns, renumbered densely for the solver.
    let mut present: Vec<u32> = core
        .iter()
        .flat_map(|row| rows[*row].iter().map(|&(column, _)| column))
        .collect();
    present.sort_unstable();
    present.dedup();
    // Every present column against every removal: O(C·s) for s removals.
    present.retain(|column| !removed.iter().any(|(_, gone)| gone == column));
    // Rank one below the width takes at least that many rows; whether these
    // have it is the elimination's to say.
    let width = present.len();
    if core.len() + 1 < width || width == 0 {
        return None;
    }
    let index = |column: u32| present.binary_search(&column).ok().map(|at| at as u32);
    let dense = |row: usize| -> Vec<(u32, i64)> {
        rows[row]
            .iter()
            .filter_map(|&(column, value)| index(column).map(|at| (at, value)))
            .collect()
    };
    // The system's rank is at most one below its width, because the
    // logarithms themselves are in the kernel. Elimination to that rank gives
    // the kernel's line directly.
    let core_rows: Vec<Vec<(u32, i64)>> = core.iter().map(|&row| dense(row)).collect();
    let kernel = kernel_line(&core_rows, width, field)?;
    // The constant column is the last of the base's, and the true logarithms
    // are the kernel element whose entry there is one.
    let at = index(base.len() as u32)?;
    let scale = field.inverse(&kernel[at as usize])?;
    let mut logs: Vec<Option<BigUint>> = vec![None; columns];
    for (dense, &column) in present.iter().enumerate() {
        logs[column as usize] = Some(field.mul(&kernel[dense], &scale));
    }
    // Back-substitution, newest removal first: each pruned row defines its
    // own column from columns already known.
    substitute(rows, &removed, field, &mut logs);
    // A base prime in no relation has no logarithm here, and needs none
    // unless the target's factorisation uses it.
    let recovered: Vec<Option<BigUint>> = logs[..base.len()].to_vec();
    logs_hold(p, g, base, &recovered).then_some(recovered)
}

/// The kernel of `rows`, as the vector with one at its free column, when
/// the rows have rank exactly `width − 1`; `None` at any other rank, full
/// rank having no kernel and a lower one a kernel of several dimensions.
///
/// Gaussian elimination over the field, densely: each row is reduced by the
/// pivots before it and, if anything is left, becomes a pivot with a one at
/// its first nonzero column. A pivot row is then zero at every earlier
/// pivot's column, so with the free column set to one the pivots' columns
/// follow by substitution from the last pivot to the first. For `m` rows of
/// width `w` it costs `O(m·w²)` field operations and holds up to `w²` field
/// elements, which bounds the widths it can serve.
fn kernel_line(
    rows: &[Vec<(u32, i64)>],
    width: usize,
    field: &rump::gfp::Field,
) -> Option<Vec<BigUint>> {
    let mut pivots: Vec<(usize, Vec<BigUint>)> = Vec::new();
    for row in rows {
        let mut vector = vec![BigUint::zero(); width];
        for &(column, value) in row {
            vector[column as usize] = coefficient(field, value);
        }
        for (column, reduced) in &pivots {
            if vector[*column].is_zero() {
                continue;
            }
            let factor = vector[*column].clone();
            for (slot, term) in vector.iter_mut().zip(reduced) {
                *slot = field.sub(slot, &field.mul(&factor, term));
            }
        }
        let Some(column) = (0..width).find(|&column| !vector[column].is_zero()) else {
            continue; // a combination of the pivots
        };
        let inverse = field.inverse(&vector[column])?;
        for slot in &mut vector {
            *slot = field.mul(slot, &inverse);
        }
        pivots.push((column, vector));
        if pivots.len() == width {
            return None; // full rank: no kernel
        }
    }
    if pivots.len() + 1 != width {
        return None;
    }
    let mut is_pivot = vec![false; width];
    for (column, _) in &pivots {
        is_pivot[*column] = true;
    }
    let free = (0..width).find(|&column| !is_pivot[column])?;
    let mut kernel = vec![BigUint::zero(); width];
    kernel[free] = BigUint::one();
    for (column, reduced) in pivots.iter().rev() {
        // reduced·kernel = 0 with reduced[column] = 1.
        let mut sum = BigUint::zero();
        for (other, term) in reduced.iter().enumerate() {
            if other != *column && !term.is_zero() {
                sum = field.add(&sum, &field.mul(term, &kernel[other]));
            }
        }
        kernel[*column] = field.sub(&BigUint::zero(), &sum);
    }
    Some(kernel)
}

/// The rows that survive singleton pruning, and the removals in order.
///
/// A column in exactly one surviving row cannot be determined by the others,
/// so it leaves with its row — and that row then says what its logarithm is.
/// The constant column, the last, is never removed: its value is the
/// normalisation, one, and so known whatever rows survive. Each pass counts
/// every live entry again and removes one singleton, so `s` removals cost
/// `O(s·(nnz + C))` over `C` columns.
fn prune(rows: &[Vec<(u32, i64)>], columns: usize) -> (Vec<usize>, Vec<(usize, u32)>) {
    let mut live: Vec<bool> = vec![true; rows.len()];
    let mut removed: Vec<(usize, u32)> = Vec::new();
    let mut counts = vec![0usize; columns];
    let mut holder = vec![usize::MAX; columns];
    loop {
        counts.fill(0);
        holder.fill(usize::MAX);
        for (index, row) in rows.iter().enumerate() {
            if !live[index] {
                continue;
            }
            for &(column, _) in row {
                counts[column as usize] += 1;
                holder[column as usize] = index;
            }
        }
        let singleton = (0..columns - 1).find(|&column| counts[column] == 1);
        let Some(column) = singleton else {
            break;
        };
        let row = holder[column];
        live[row] = false;
        removed.push((row, column as u32));
    }
    let core: Vec<usize> = (0..rows.len()).filter(|&index| live[index]).collect();
    (core, removed)
}

/// Fills in the pruned logarithms from the rows that defined them, newest
/// removal first.
///
/// A row removed at one step holds no column removed at an earlier step,
/// since that column was then in its own row alone; so its other columns
/// are the core's or ones removed later, and are known by the time it is
/// reached whenever they are determined at all. They need not be: a row
/// whose two columns appear nowhere else is removed for one, and the other
/// is left in no row. Such a row's own column is left unknown, as the system
/// does not determine it, and the rest go on.
fn substitute(
    rows: &[Vec<(u32, i64)>],
    removed: &[(usize, u32)],
    field: &rump::gfp::Field,
    logs: &mut [Option<BigUint>],
) {
    'rows: for &(row, column) in removed.iter().rev() {
        let mut total = BigUint::zero();
        let mut own = None;
        for &(other, value) in &rows[row] {
            if other == column {
                own = Some(value);
                continue;
            }
            let Some(log) = logs[other as usize].clone() else {
                continue 'rows; // undetermined, and left unknown
            };
            total = field.add(&total, &field.mul(&log, &coefficient(field, value)));
        }
        let own = own.expect("a column is removed with the row that holds it");
        // a·x + total = 0, so x = −total/a; an a of zero modulo q leaves x
        // undetermined.
        let Some(inverse) = field.inverse(&coefficient(field, own)) else {
            continue;
        };
        let negated = field.sub(&BigUint::zero(), &total);
        logs[column as usize] = Some(field.mul(&negated, &inverse));
    }
}

/// A row's integer coefficient as a residue.
fn coefficient(field: &rump::gfp::Field, value: i64) -> BigUint {
    let magnitude = field.reduce(&BigUint::from_u64(value.unsigned_abs()));
    if value < 0 {
        field.sub(&BigUint::zero(), &magnitude)
    } else {
        magnitude
    }
}

/// Whether each base prime's logarithm, known modulo `q`, is one of the two
/// it could be modulo `2q`.
///
/// `g^{x + q} = −g^x` because `g^q = −1` for a primitive root of a safe
/// prime, so the test is `g^x ≡ ±q_i`. This is what makes a wrong kernel an
/// error rather than an answer: a dependent set of relations has a kernel of
/// its own and it does not satisfy this.
fn logs_hold(p: &BigUint, g: &BigUint, base: &[u64], logs: &[Option<BigUint>]) -> bool {
    base.iter().zip(logs).all(|(&prime, log)| {
        let Some(log) = log else {
            return true; // unknown, and not claimed
        };
        let prime = BigUint::from_u64(prime);
        if prime >= *p {
            return false;
        }
        let power = mod_pow(g, log, p);
        power == prime || power == p.sub(&prime)
    })
}

/// `log h` modulo `q`, from a smooth `h · g^s`.
#[allow(clippy::too_many_arguments)]
fn target_logarithm(
    p: &BigUint,
    order: &BigUint,
    g: &BigUint,
    h: &BigUint,
    base: &[u64],
    logs: &[Option<BigUint>],
    options: &DiscreteLogOptions,
    rng: &mut dyn RandomSource,
) -> Result<BigUint, DiscreteLogError> {
    let field = rump::gfp::Field::new(order.clone()).ok_or(DiscreteLogError::Inputs)?;
    let group_order = p.sub(&BigUint::one());
    for _ in 0..options.attempts {
        let s = random_exponent(&group_order, rng);
        let value = h.mul(&mod_pow(g, &s, p)).rem(p);
        let Some(exponents) = factor_over(&value, base) else {
            continue;
        };
        // Only a value over primes whose logarithms are known will do.
        if exponents.iter().any(|&(index, _)| logs[index].is_none()) {
            continue;
        }
        // log h = Σ aᵢ log qᵢ − s.
        let mut total = BigUint::zero();
        for (index, exponent) in exponents {
            let log = logs[index].as_ref().expect("checked known");
            let term = field.mul(log, &field.reduce(&BigUint::from_u64(exponent)));
            total = field.add(&total, &term);
        }
        return Ok(field.sub(&total, &field.reduce(&s)));
    }
    Err(DiscreteLogError::NoRelations)
}

/// One relation as a row: the base exponents, and `−e` in the last column.
fn relation_row(exponents: &[(usize, u64)], e: &BigUint, base: usize) -> Vec<(u32, i64)> {
    let mut row: Vec<(u32, i64)> = exponents
        .iter()
        .map(|&(index, exponent)| (index as u32, exponent as i64))
        .collect();
    row.push((base as u32, constant_column(e)));
    row
}

/// The last column's coefficient for a relation with exponent `e`: `−e`,
/// exactly. The matrix takes word coefficients, so relation exponents are
/// drawn below [`relation_exponent_bound`], and `e` fits.
fn constant_column(e: &BigUint) -> i64 {
    let e = e
        .to_u64()
        .and_then(|e| i64::try_from(e).ok())
        .expect("a relation's exponent is drawn below 2^63");
    -e
}

/// Relation exponents are drawn below this: the group order, or `2⁶³` where
/// the order is larger, so that `−e` is a word's coefficient exactly. Any
/// exponent gives a true relation `g^e = ∏ pᵢ^{aᵢ}`, `e ≡ Σ aᵢ log pᵢ`
/// modulo the order; uniformity over the whole group is not needed for the
/// linear algebra, only enough distinct smooth `g^e`.
fn relation_exponent_bound(order: &BigUint) -> BigUint {
    let mut word = BigUint::one();
    word.shl_bits(63);
    if *order < word {
        order.clone()
    } else {
        word
    }
}

/// The base exponents of `value`, or `None` if it is not smooth over `base`.
fn factor_over(value: &BigUint, base: &[u64]) -> Option<Vec<(usize, u64)>> {
    if value.is_zero() {
        return None;
    }
    let mut rest = value.clone();
    let mut exponents = Vec::new();
    for (index, &prime) in base.iter().enumerate() {
        let exponent = crate::divide_out(&mut rest, prime);
        if exponent > 0 {
            exponents.push((index, u64::from(exponent)));
        }
        if rest.is_one() {
            break;
        }
    }
    rest.is_one().then_some(exponents)
}

/// A uniform exponent in `[1, order)`, from rump's sampler, the one owner of
/// uniform draws below a bound: exact rejection from the enclosing power of
/// two `R = 2^bits(order)`. Only the candidates `1 … order − 1` finish, so
/// under independent uniform raw draws the expected number is at most
/// `R/(order − 1)`, which is at most four; the retry limits only cut the
/// geometric process short.
///
/// Two retry limits nest: rump's range sampler rejects at most 256 draws in
/// one call before it panics, and its nonzero sampler makes at most 256 such
/// calls before it panics. So an exponent takes at most 256² raw draws, a
/// hard limit separate from the expectation. A panic says a limit was
/// reached, which independent uniform draws make very unlikely; it does not
/// prove the source broken.
///
/// `order` is at least two here, a prime `q` or the 2⁶³ word bound.
fn random_exponent(order: &BigUint, rng: &mut dyn RandomSource) -> BigUint {
    rump::random::random_nonzero_below(rng, order).expect("an order of at least two")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fixed stream, so a failure is the same failure twice.
    fn rng() -> impl RandomSource {
        crate::rng::seeded_rng(20260917)
    }

    fn big(text: &str) -> BigUint {
        text.parse().expect("decimal digits")
    }

    /// `wanted` relations over `over`, as rows of a base of `width` primes,
    /// from exponents below `bound`. Bounded by a run's own phase budget,
    /// [`DiscreteLogOptions::attempts`], so a collection that cannot finish
    /// fails and says how far it got instead of running on.
    fn collect_rows(
        p: &BigUint,
        g: &BigUint,
        bound: &BigUint,
        over: &[u64],
        width: usize,
        wanted: usize,
        rng: &mut dyn RandomSource,
    ) -> Vec<Vec<(u32, i64)>> {
        let attempts = DiscreteLogOptions::default().attempts;
        let mut rows = Vec::new();
        for _ in 0..attempts {
            if rows.len() == wanted {
                return rows;
            }
            let e = random_exponent(bound, rng);
            if let Some(exponents) = factor_over(&mod_pow(g, &e, p), over) {
                rows.push(relation_row(&exponents, &e, width));
            }
        }
        assert_eq!(
            rows.len(),
            wanted,
            "{attempts} attempts gave {} relations",
            rows.len()
        );
        rows
    }

    fn options(bound: u64) -> DiscreteLogOptions {
        DiscreteLogOptions {
            bound,
            ..DiscreteLogOptions::default()
        }
    }

    /// `p = 2q + 1` with `q` prime and `g = 5` a primitive root: small enough
    /// that a person can check the answer, and the shape the module needs.
    fn group() -> (BigUint, BigUint) {
        (big("1048703"), big("5"))
    }

    /// Over the field of 101 elements: rank one below the width gives the
    /// kernel's line with a one at the free column, which the rows annihilate;
    /// full rank, and rank two below, give none.
    #[test]
    fn the_kernel_line_is_found_at_rank_one_below_the_width_only() {
        let field = rump::gfp::Field::new(BigUint::from_u64(101)).expect("prime");
        let rows = vec![
            vec![(0, 1), (2, -1)],
            vec![(1, 1), (2, -1)],
            vec![(0, 2), (1, 3), (2, -5)],
        ];
        let kernel = kernel_line(&rows, 3, &field).expect("rank 2 of 3");
        assert_eq!(kernel, vec![BigUint::one(); 3]);
        for row in &rows {
            let sum = row.iter().fold(BigUint::zero(), |sum, &(column, value)| {
                field.add(
                    &sum,
                    &field.mul(&coefficient(&field, value), &kernel[column as usize]),
                )
            });
            assert!(sum.is_zero(), "row {row:?} does not annihilate the kernel");
        }
        let full = vec![vec![(0, 1)], vec![(1, 1)], vec![(2, 1)]];
        assert_eq!(
            kernel_line(&full, 3, &field),
            None,
            "full rank has no kernel"
        );
        let low = vec![vec![(0, 1), (1, 2), (2, 3)], vec![(0, 2), (1, 4), (2, 6)]];
        assert_eq!(
            kernel_line(&low, 3, &field),
            None,
            "rank 1 of 3 has a plane"
        );
    }

    /// A base prime that appears in no relation has no logarithm, and the
    /// others are still found: the relations here are smooth over 2, 3 and 5,
    /// and the base adds 7, whose column stays empty.
    #[test]
    fn a_base_prime_in_no_relation_leaves_the_others_solvable() {
        let (p, g) = group();
        let q = safe_prime_half(&p).expect("a safe prime");
        let field = rump::gfp::Field::new(q.clone()).expect("prime");
        let (used, base) = (vec![2u64, 3, 5], vec![2u64, 3, 5, 7]);
        let columns = base.len() + 1;
        let rows = collect_rows(
            &p,
            &g,
            &relation_exponent_bound(&q),
            &used,
            base.len(),
            2 * columns,
            &mut rng(),
        );
        let logs = solve(&rows, columns, &field, &p, &g, &base).expect("2, 3 and 5 span");
        assert!(logs[3].is_none(), "7 is in no relation");
        assert!(logs[..3].iter().all(Option::is_some));
        assert!(logs_hold(&p, &g, &base, &logs));
    }

    /// A source that only ever yields zero bytes is broken, and the sampler
    /// says so with rump's documented panic instead of looping or answering.
    #[test]
    #[should_panic(expected = "drew zero 256 times in a row")]
    fn a_source_of_zeros_is_refused_by_the_sampler() {
        struct Zeros;
        impl RandomSource for Zeros {
            fn fill_bytes(&mut self, dest: &mut [u8]) {
                dest.fill(0);
            }
        }
        let _ = random_exponent(&BigUint::from_u64(11), &mut Zeros);
    }

    /// Undetermined logarithms stay unknown and the determined ones stand.
    /// Over p = 47, g = 5, base 2 … 11: the relations e = 1, 2, 8, 9, 1, 8
    /// give log 2 = 18 and log 5 = 1 mod 23. Adding 5⁶ ≡ 3·7 leaves 3 and 7
    /// in that one row, undetermined, and the two found must survive; adding
    /// 5⁴ ≡ 2·7 then fixes log 7 = 9 and log 3 = 20, with 11 still unknown.
    #[test]
    fn an_undetermined_logarithm_stays_unknown_and_the_rest_stand() {
        let (p, g) = (BigUint::from_u64(47), BigUint::from_u64(5));
        let q = safe_prime_half(&p).expect("47 = 2·23 + 1");
        let field = rump::gfp::Field::new(q.clone()).expect("prime");
        let base = vec![2u64, 3, 5, 7, 11];
        let columns = base.len() + 1;
        let rows_of = |exponents: &[u64]| -> Vec<Vec<(u32, i64)>> {
            exponents
                .iter()
                .map(|&e| {
                    let e = BigUint::from_u64(e);
                    let value = mod_pow(&g, &e, &p);
                    let factors = factor_over(&value, &base).expect("smooth over the base");
                    relation_row(&factors, &e, base.len())
                })
                .collect()
        };
        let known = |logs: &[Option<BigUint>]| -> Vec<Option<u64>> {
            logs.iter()
                .map(|log| log.as_ref().and_then(BigUint::to_u64))
                .collect()
        };
        let first = solve(
            &rows_of(&[1, 2, 8, 9, 1, 8]),
            columns,
            &field,
            &p,
            &g,
            &base,
        )
        .expect("2 and 5 are determined");
        assert_eq!(known(&first), vec![Some(18), None, Some(1), None, None]);
        let attached = solve(
            &rows_of(&[1, 2, 8, 9, 1, 8, 6]),
            columns,
            &field,
            &p,
            &g,
            &base,
        )
        .expect("an undetermined row does not undo the rest");
        assert_eq!(known(&attached), known(&first));
        let resolved = solve(
            &rows_of(&[1, 2, 8, 9, 1, 8, 6, 4]),
            columns,
            &field,
            &p,
            &g,
            &base,
        )
        .expect("2·7 fixes 7, and then 3");
        assert_eq!(
            known(&resolved),
            vec![Some(18), Some(20), Some(1), Some(9), None]
        );
    }

    /// A core needs rank one below its width, not as many rows as columns.
    /// Over p = 47, g = 5, base {2, 3}: 5¹⁰ ≡ 2²·3 and 5¹² ≡ 2·3² are two rows
    /// for three columns, of determinant 3 mod 23, and give log 2 = 18 and
    /// log 3 = 20. One of them alone has a plane of solutions and is refused.
    #[test]
    fn a_minimal_core_of_rank_one_below_its_width_is_solved() {
        let (p, g) = (BigUint::from_u64(47), BigUint::from_u64(5));
        let q = safe_prime_half(&p).expect("47 = 2·23 + 1");
        let field = rump::gfp::Field::new(q).expect("prime");
        let base = vec![2u64, 3];
        let row = |e: u64| {
            let e = BigUint::from_u64(e);
            let factors = factor_over(&mod_pow(&g, &e, &p), &base).expect("smooth");
            relation_row(&factors, &e, base.len())
        };
        let logs = solve(&[row(10), row(12)], 3, &field, &p, &g, &base).expect("rank 2 of 3");
        let logs: Vec<Option<u64>> = logs
            .iter()
            .map(|l| l.as_ref().and_then(BigUint::to_u64))
            .collect();
        assert_eq!(logs, vec![Some(18), Some(20)]);
        assert_eq!(
            solve(&[row(10)], 3, &field, &p, &g, &base),
            None,
            "rank 1 of 3"
        );
        // A core pruned away entirely: with base {2}, 5¹⁸ ≡ 2 alone gives
        // log 2 = 18 from the constant column, which is one.
        let one = vec![2u64];
        let e = BigUint::from_u64(18);
        let factors = factor_over(&mod_pow(&g, &e, &p), &one).expect("5^18 = 2 mod 47");
        let logs = solve(&[relation_row(&factors, &e, 1)], 2, &field, &p, &g, &one)
            .expect("one relation determines it");
        assert_eq!(logs, vec![Some(BigUint::from_u64(18))]);
    }

    #[test]
    fn a_relation_exponent_is_a_word_coefficient_exactly() {
        // A group order past 2⁶³, the safe prime 2q + 1 for this q: the
        // exponents are drawn below 2⁶³, and the column is −e, not a
        // saturated stand-in.
        let q = big("18446744073709552109");
        let bound = relation_exponent_bound(&q);
        let mut word = BigUint::one();
        word.shl_bits(63);
        assert_eq!(bound, word);
        assert_eq!(relation_exponent_bound(&big("524351")), big("524351"));
        let largest = bound.sub(&BigUint::one());
        assert_eq!(constant_column(&largest), -i64::MAX);
        let mut rng = rng();
        for _ in 0..1_000 {
            let e = random_exponent(&bound, &mut rng);
            assert_eq!(
                constant_column(&e),
                -(e.to_u64().expect("below 2^63") as i64)
            );
        }
    }

    #[test]
    fn the_fixture_is_the_group_it_claims_to_be() {
        // A worked example is worth nothing if its own premises do not hold.
        let (p, g) = group();
        let q = safe_prime_half(&p).expect("p = 2q + 1 with both prime");
        assert_eq!(q, big("524351"));
        assert!(primitive_root(&p, &q, &g), "5 is not a primitive root of p");
        // g^q = −1 for a primitive root of a safe prime, which is where the
        // two candidates for a logarithm modulo 2q come from.
        assert_eq!(mod_pow(&g, &q, &p), p.sub(&BigUint::one()));
    }

    #[test]
    fn small_safe_prime_groups_sample_both_halves() {
        for (prime, generator) in [(5, 3), (7, 3), (11, 2), (23, 5)] {
            let p = BigUint::from_u64(prime);
            let g = BigUint::from_u64(generator);
            let options = DiscreteLogOptions {
                attempts: 128,
                ..DiscreteLogOptions::default()
            };
            for exponent in 0..prime - 1 {
                let x = BigUint::from_u64(exponent);
                let h = mod_pow(&g, &x, &p);
                let got = discrete_log(&p, &g, &h, &options, &mut rng());
                assert_eq!(got, Ok(x), "p={prime}, g={generator}, exponent={exponent}");
            }
        }
    }

    #[test]
    fn every_element_gets_its_own_logarithm() {
        let (p, g) = group();
        for exponent in ["1", "2", "1000", "234304", "1048701"] {
            let x = big(exponent);
            let h = mod_pow(&g, &x, &p);
            let found = discrete_log(&p, &g, &h, &options(300), &mut rng())
                .unwrap_or_else(|error| panic!("g^{exponent}: {error}"));
            assert_eq!(found, x, "g^{exponent}");
        }
    }

    #[test]
    fn the_bit_lost_by_solving_modulo_q_is_recovered() {
        // The logarithms come back modulo q; modulo 2q each is one of two,
        // and only h says which. q and q+1 are the pair that would be
        // confused if the second candidate were not tried.
        let (p, g) = group();
        let q = big("524351");
        for x in [q.clone(), q.add(&BigUint::one())] {
            let h = mod_pow(&g, &x, &p);
            let found = discrete_log(&p, &g, &h, &options(300), &mut rng()).expect("a logarithm");
            assert_eq!(found, x);
        }
    }

    #[test]
    fn the_scheduled_bound_is_a_bound_the_method_can_work_at() {
        // Every other test names a bound, so the schedule — what a caller who
        // names none gets — would otherwise never run. It is the one path a
        // user reaches by default and the easiest to leave broken.
        let (p, g) = group();
        assert_eq!(scheduled_bound(p.bits() as u64), 82, "the schedule moved");
        let x = big("31337");
        let h = mod_pow(&g, &x, &p);
        let found = discrete_log(&p, &g, &h, &DiscreteLogOptions::default(), &mut rng())
            .expect("the scheduled bound finds a logarithm");
        assert_eq!(found, x);
    }

    #[test]
    fn the_schedule_holds_between_its_rails_and_not_outside_them() {
        // The window is a claim the doc comment makes, and a claim about where
        // a run stops working: past the upper rail the bound is smaller than
        // the method asks for, so relations dry up instead of the run merely
        // lasting longer. Pin both edges, so moving a rail has to be meant.
        assert_eq!(scheduled_bound(16), SMALLEST_BOUND, "below the lower rail");
        assert_eq!(scheduled_bound(19), SMALLEST_BOUND, "the lower rail's edge");
        assert!(scheduled_bound(20) > SMALLEST_BOUND, "the schedule resumes");

        assert!(scheduled_bound(145) < LARGEST_BOUND, "still the schedule");
        assert_eq!(scheduled_bound(146), LARGEST_BOUND, "the upper rail's edge");
        assert_eq!(scheduled_bound(4096), LARGEST_BOUND, "far above it");
    }

    #[test]
    fn a_group_the_method_does_not_serve_is_refused() {
        let (p, g) = group();
        let h = mod_pow(&g, &big("7"), &p);
        for (why, p, g) in [
            ("(p-1)/2 is not prime", "1048583", "5"),
            ("p is not prime", "1048704", "5"),
            (
                "g is a square, so it generates the residues and not the group",
                "1048703",
                "4",
            ),
            ("g is one", "1048703", "1"),
            ("g is zero", "1048703", "0"),
        ] {
            assert_eq!(
                discrete_log(&big(p), &big(g), &h, &options(300), &mut rng()),
                Err(DiscreteLogError::Inputs),
                "{why}"
            );
        }
        for h in ["0", "1048703"] {
            assert_eq!(
                discrete_log(&p, &g, &big(h), &options(300), &mut rng()),
                Err(DiscreteLogError::Inputs),
                "h = {h}"
            );
        }
    }

    #[test]
    fn pruning_is_what_makes_the_system_spannable() {
        // On this fixture a square system of raw relations spans nowhere
        // near its columns, and pruning leaves a core a fraction of them: the
        // module header's reason for pruning, seen on one sample, not shown
        // in general.
        let (p, g) = group();
        let q = safe_prime_half(&p).expect("a safe prime");
        let base = rump::number_theory::primes_below(300);
        let columns = base.len() + 1;
        let rows = collect_rows(&p, &g, &q, &base, base.len(), columns + 8, &mut rng());
        let (core, removed) = prune(&rows, columns);
        assert!(
            !removed.is_empty(),
            "nothing was pruned, so nothing is denser"
        );
        assert_eq!(core.len() + removed.len(), rows.len(), "a row went missing");
        // Every removal names a column that no surviving row holds.
        for &(_, column) in &removed {
            assert!(
                !core
                    .iter()
                    .any(|&row| rows[row].iter().any(|&(c, _)| c == column)),
                "a pruned column is still in the core"
            );
        }
    }

    #[test]
    fn a_bound_too_small_is_reported_rather_than_waited_out() {
        // Two primes factor too few of a twenty-one-bit group's values for
        // the collection to fill its system within these attempts; the
        // caller hears so instead of waiting out a rail.
        let (p, g) = group();
        let h = mod_pow(&g, &big("11"), &p);
        assert_eq!(
            discrete_log(
                &p,
                &g,
                &h,
                &DiscreteLogOptions {
                    bound: 5,
                    surplus: 0,
                    attempts: 2_000,
                },
                &mut rng(),
            ),
            Err(DiscreteLogError::NoRelations)
        );
    }

    #[test]
    fn a_size_past_the_arithmetic_is_refused_before_anything_is_built() {
        let (p, g) = group();
        let h = mod_pow(&g, &big("11"), &p);
        for bound in [1u64 << 32, u64::MAX, u64::MAX / 2] {
            assert_eq!(
                discrete_log(
                    &p,
                    &g,
                    &h,
                    &DiscreteLogOptions {
                        bound,
                        surplus: 0,
                        attempts: 1,
                    },
                    &mut rng(),
                ),
                Err(DiscreteLogError::TooLarge),
                "bound {bound}"
            );
        }
        let q = safe_prime_half(&p).expect("a safe prime");
        assert!(addressable(300, &q));
        assert!(!addressable(u32::MAX as u64, &q));
    }
}
