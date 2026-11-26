//! A pattern is the smallest primes' strides laid once over their common
//! period. It is added along a row a vector at a time.

use super::stride::Stride;

/// The largest prime whose strides are laid by pattern; see
/// [`lay_patterns`]. Measured at 120 digits, where a smaller limit was
/// slower and a larger one the same.
const PATTERN_PRIME: i64 = 13;

/// The largest modulus laid by pattern, which bounds a pattern's period:
/// a higher power of a small prime is swept as any other stride. Measured
/// at 120 digits against 64, which was slower.
const PATTERN_MODULUS: i64 = 256;

/// The prime a stride's modulus is a power of, when the stride is laid by
/// pattern.
pub(super) fn patterned(stride: &Stride) -> Option<i64> {
    if stride.degenerate || stride.modulus > PATTERN_MODULUS {
        return None;
    }
    (2..=PATTERN_PRIME).find(|prime| stride.modulus % prime == 0)
}

/// Brings the strides laid by pattern to the front, each prime's together
/// and by modulus, and returns how many they are.
pub(super) fn lead_with_patterned(row: &mut [Stride]) -> usize {
    row.sort_by_key(|stride| {
        patterned(stride).map_or((i64::MAX, 0), |prime| (prime, stride.modulus))
    });
    row.iter()
        .take_while(|stride| patterned(stride).is_some())
        .count()
}

/// Adds to the strip's `rows` with the patterned strides, as
/// [`Stride::apply_strip`] would each of them: `starts` holds
/// `recorded_rows` starts a stride, `standing` one standing a stride.
///
/// The strides of the smallest primes are most of a row's hits: at 120
/// digits those of moduli under 17 took 47 µs of a row's 310. A prime's
/// strides, its powers' among them, repeat together with the period of
/// the largest modulus. Each row uses the shortest even period, so the
/// pattern preserves parity as it is repeated along the row. Saturating
/// adds commute, so the logs are what the strides one by one would leave.
pub(super) fn lay_patterns(
    strides: &[Stride],
    logs: &mut [u8],
    width: usize,
    rows: std::ops::Range<i64>,
    starts: &mut [u32],
    recorded_rows: usize,
    standing: &mut [u32],
) {
    let first = rows.start;
    let rows = (rows.end - rows.start) as usize;
    let mut pattern = [0u8; 2 * PATTERN_MODULUS as usize];
    let mut group = 0;
    while group < strides.len() {
        let prime = patterned(&strides[group]);
        let end = group
            + strides[group..]
                .iter()
                .take_while(|stride| patterned(stride) == prime)
                .count();
        // The group's moduli are powers of one prime in ascending order,
        // so each divides the last. The span is lcm(period, 2), preserving
        // a position's parity whenever the pattern is repeated.
        let period = strides[end - 1].modulus as usize;
        let mut span = period;
        if !span.is_multiple_of(2) {
            span += period;
        }
        let pattern = &mut pattern[..span];
        let skipped = (width / 2) & 1;
        for row in 0..rows {
            pattern.fill(0);
            for (which, stride) in (group..end).zip(&strides[group..end]) {
                if !stride.on_row(first + row as i64) {
                    starts[which * recorded_rows + row] = u32::MAX;
                    continue;
                }
                let start = standing[which];
                starts[which * recorded_rows + row] = start;
                for slot in pattern[start as usize..]
                    .iter_mut()
                    .step_by(stride.modulus as usize)
                {
                    *slot = slot.saturating_add(stride.weight);
                }
                debug_assert!((0..stride.modulus).contains(&stride.step));
                let next = i64::from(start) + stride.step;
                standing[which] = if next >= stride.modulus {
                    next - stride.modulus
                } else {
                    next
                } as u32;
            }
            // An even row's positions of `i`'s even parity are no relation
            // (`Stride::apply_strip`): the pattern has nothing for them.
            if (first + row as i64) & 1 == 0 {
                for slot in pattern.iter_mut().skip(skipped).step_by(2) {
                    *slot = 0;
                }
            }
            for run in logs[row * width..(row + 1) * width].chunks_mut(span) {
                for (slot, &weight) in run.iter_mut().zip(pattern.iter()) {
                    *slot = slot.saturating_add(weight);
                }
            }
        }
        group = end;
    }
}
