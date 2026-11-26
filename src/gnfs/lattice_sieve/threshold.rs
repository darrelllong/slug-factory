//! A threshold is the score a position must reach on one side to be a
//! candidate. It is computed from the size of that side's norm there.

use super::super::config::CONFIG;
use super::super::lattice_geometry::QLattice;
use super::super::norm_model;
use super::super::polynomial_pair;
use rump::polynomial::PolyZ;
use rump::BigInt;

/// The rational side seen along the lattice: `a − bm = i·P + j·Q`.
///
/// Linear in `i`, so along a row it is a V about its single zero, and the threshold
/// must be a V too: a flat threshold at the row's minimum is near zero on a row
/// whose value vanishes, and every position would clear it.
///
/// Being linear it needs no numeric model. `|i·P + j·Q| = |P|·|i − i₀|` with
/// `i₀ = −j·Q/P`, so one logarithm of `|P|` and one ratio, both fixed for the
/// lattice, give an exact per-position threshold for the cost of a subtraction and a
/// `log2`.
pub(super) struct RationalForm {
    p: BigInt,
    q: BigInt,
    /// `log₂|P|`.
    p_bits: f64,
    /// `log₂|Q| − log₂|P|`, so the zero on row `j` is at
    /// `i₀ = −sign · j · 2^ratio_bits`.
    ratio_bits: f64,
    /// The sign of `−Q/P`, which is the side of the origin `i₀` falls on.
    vertex_sign: f64,
}

/// Beyond this many bits the zero is out of every row's reach: a row's `i`
/// is under `2^HIT_OFFSET_BITS_MOST` ([`super::WIDEST_ROW`]) and a double
/// keeps [`f64::MANTISSA_DIGITS`] bits, so `|i − i₀|` is `|i₀|` as a double
/// and the row is flat by the general path as well, to the rounding of its
/// exponential and logarithm.
const VERTEX_FAR_BITS: f64 = (super::HIT_OFFSET_BITS_MOST + f64::MANTISSA_DIGITS) as f64;

impl RationalForm {
    /// The form for the linear `g = g₁x + g₀`: `G(a, b) = g₁a + g₀b`, which
    /// on the lattice is `i·(g₁u_a + g₀u_b) + j·(g₁v_a + g₀v_b)`.
    pub(super) fn new(lattice: &QLattice, g: &PolyZ) -> Self {
        let g1 = g.leading_coefficient();
        let g0 = &g.coefficients()[0];
        let form = |a: i128, b: i128| {
            g1.mul(&BigInt::from_i128(a))
                .add(&g0.mul(&BigInt::from_i128(b)))
        };
        let p = form(lattice.u.0, lattice.u.1);
        let q = form(lattice.v.0, lattice.v.1);

        // P = g₁u_a + g₀u_b vanishes only if u points along the zero of G,
        // which needs |u_a| of order |g₀/g₁|, far above a reduced basis's
        // √(q·s). That is an argument about magnitudes, not a type
        // invariant, so the logarithm is total and `threshold_at` handles P = 0.
        let p_bits = log2_magnitude(&p);
        let ratio_bits = log2_magnitude(&q) - p_bits;
        let negative = |value: &BigInt| value.sign() == rump::Sign::Negative;
        // i₀ = −j·Q/P with j > 0, so its sign is the opposite of Q/P's.
        let vertex_sign = if negative(&p) == negative(&q) {
            -1.0
        } else {
            1.0
        };

        Self {
            p,
            q,
            p_bits,
            ratio_bits,
            vertex_sign,
        }
    }

    /// `|i·P + j·Q|` in bits, exactly.
    pub(super) fn bits(&self, i: i64, j: i64) -> usize {
        let value = self
            .p
            .mul(&BigInt::from_i64(i))
            .add(&self.q.mul(&BigInt::from_i64(j)));
        value.magnitude().bits()
    }

    /// The threshold over a whole row, as runs of constant value.
    ///
    /// Evaluating [`Self::threshold_at`] at every position is a `log2` apiece. The
    /// threshold is `log₂|P| + log₂|i − i₀|` truncated to whole bits, so it changes
    /// only where `|i − i₀|` crosses a power of two; find those boundaries
    /// and evaluate once per run.
    ///
    /// Returns half-open `(start, end, threshold)` in *offsets* — array indices,
    /// not `i` — covering the row exactly.
    pub(super) fn row_thresholds(
        &self,
        i_bound: i64,
        j: i64,
        slack: f64,
        unit: Unit,
    ) -> Vec<(usize, usize, u8)> {
        let width = (2 * i_bound) as usize;
        if self.p.is_zero() {
            return vec![(0, width, self.threshold_at(0, j, slack, unit))];
        }
        let vertex_bits = (j as f64).log2() + self.ratio_bits;
        if vertex_bits > VERTEX_FAR_BITS {
            // The zero is out of reach and the threshold is flat across the row.
            return vec![(0, width, self.threshold_at(0, j, slack, unit))];
        }

        // Boundaries at i₀ ± 2^k, as offsets, clamped into the row.
        let vertex = self.vertex_sign * vertex_bits.exp2();
        let mut cuts = vec![0usize, width];
        let mut step = 1.0f64;
        while step <= 2.0 * i_bound as f64 {
            for candidate in [vertex - step, vertex + step] {
                let offset = candidate.ceil() + i_bound as f64;
                if offset > 0.0 && (offset as usize) < width {
                    cuts.push(offset as usize);
                }
            }
            step *= 2.0;
        }
        let centre = vertex.ceil() + i_bound as f64;
        if centre > 0.0 && (centre as usize) < width {
            cuts.push(centre as usize);
        }
        cuts.sort_unstable();
        cuts.dedup();

        // The threshold grows with distance from the zero, so a run's safe value is
        // the one at its position closest to the zero: a threshold above the truth
        // skips a relation. Each run lies on one side, since the zero is a
        // cut.
        cuts.windows(2)
            .map(|pair| {
                let (start, end) = (pair[0], pair[1]);
                let nearest = if (end as f64) <= centre {
                    end as i64 - 1
                } else {
                    start as i64
                };
                (
                    start,
                    end,
                    self.threshold_at(nearest - i_bound, j, slack, unit),
                )
            })
            .collect()
    }

    /// The threshold at one position: `log₂|P| + log₂|i − i₀|`, less the slack.
    pub(super) fn threshold_at(&self, i: i64, j: i64, slack: f64, unit: Unit) -> u8 {
        unit.threshold(self.bits_at(i, j), slack)
    }

    /// `log₂|P| + log₂|i − i₀|`, the bits of the value at a position.
    pub(super) fn bits_at(&self, i: i64, j: i64) -> f64 {
        if self.p.is_zero() {
            // The row is constant: the form does not depend on i at all.
            return self.bits(0, j) as f64;
        }
        // log₂|i₀| = log₂ j + log₂|Q/P|.
        let vertex_bits = (j as f64).log2() + self.ratio_bits;
        let distance_bits = if vertex_bits > VERTEX_FAR_BITS {
            // The zero is out of reach; |i − i₀| is |i₀|.
            vertex_bits
        } else {
            let vertex = self.vertex_sign * vertex_bits.exp2();
            ((i as f64) - vertex).abs().log2()
        };
        self.p_bits + distance_bits
    }
}

/// `log₂|value|`, or `−∞` at zero.
///
/// Total, because `rump`'s `ln_approx` asserts on zero.
fn log2_magnitude(value: &BigInt) -> f64 {
    if value.is_zero() {
        f64::NEG_INFINITY
    } else {
        value.magnitude().ln_approx() / std::f64::consts::LN_2
    }
}

/// The unit of the sieve's score on a lattice.
///
/// `per_bit` is score units per bit, so a unit is `1/per_bit` bits: one bit
/// while the lattice's largest threshold fits a byte, and past that
/// `most_bits/255` bits, `per_bit = 255/most_bits`. A log is a byte a
/// position: at two bytes the hits touched twice the memory, and the hits
/// are the sieve.
///
/// A prime `p` adds `⌊per_bit·⌊log₂ p⌉⌉` units, `⌊·⌉` rounding to nearest:
/// the base's rounded logarithm ([`super::super::factor_bases`]) and then
/// [`Unit::in_units`], against the exact `per_bit·log₂ p`. The first
/// rounding is off by up to half a bit, `per_bit/2` units, and the second by
/// up to half a unit, so a prime's contribution is off by up to
/// `(per_bit + 1)/2` units, before the error of the floating-point logarithm.
/// These add over a value's primes with no smaller bound: the tolerance,
/// scaled with them, is a margin for yield, not a guarantee, and a smooth
/// value can fall short of its threshold (twelve primes past 180 001 at 300
/// bits do). A position whose logarithms pass the byte saturates and reaches
/// any threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Unit {
    per_bit: f64,
}

impl Unit {
    /// The unit for a lattice whose thresholds reach `most_bits`.
    pub(super) fn for_thresholds(most_bits: f64) -> Self {
        let top = f64::from(u8::MAX);
        let per_bit = if most_bits.is_finite() && most_bits > top {
            top / most_bits
        } else {
            1.0
        };
        Self { per_bit }
    }

    /// A threshold from a bit-length estimate, less the slack, in units.
    ///
    /// A non-finite or non-positive estimate means the position sits on the
    /// zero, where the value is smallest and most worth examining, so the
    /// threshold is zero and everything is let through.
    fn threshold(self, bits: f64, slack: f64) -> u8 {
        let estimate = (bits - slack) * self.per_bit;
        if !estimate.is_finite() || estimate <= 0.0 {
            return 0;
        }
        estimate.min(f64::from(u8::MAX)) as u8
    }

    /// A prime's logarithm, `bits` of it, in the score's units.
    pub(super) fn in_units(self, bits: u16) -> u8 {
        (f64::from(bits) * self.per_bit)
            .round()
            .min(f64::from(u8::MAX)) as u8
    }
}

/// The algebraic threshold of a lattice, asked at each position.
///
/// Per position, not per row: the norm dips at `i = j·γ` for every real root
/// of `G`, and a flat threshold taken from elsewhere on the row rejects exactly
/// those positions — the most valuable on the lattice.
///
/// `q_bits` is `log₂ q` when `q` divides every norm here but lies above the
/// base, so no stride adds it, and zero otherwise.
///
/// When the model declines, the exact norm stands in: correct, but a
/// `BigInt` evaluation per position that cleared the rational threshold.
pub(super) struct AlgebraicThreshold<'a> {
    pub(super) factored: &'a norm_model::NormModel,
    pub(super) g: &'a PolyZ,
    pub(super) leading_bits: f64,
    pub(super) q_bits: f64,
    pub(super) slack: f64,
    pub(super) unit: Unit,
}

impl AlgebraicThreshold<'_> {
    pub(super) fn at(&self, i: i64, j: i64) -> u8 {
        let bits = algebraic_bits_at(self.factored, self.g, self.leading_bits, i, j);
        self.unit
            .threshold(bits - self.q_bits - CONFIG.region.model_slack, self.slack)
    }

    /// A threshold no position `first..=last` of row `j` has a lower one than:
    /// the scan tests a position against it before paying for [`Self::at`].
    /// Zero without a model, where the threshold is the exact norm's.
    pub(super) fn floor(&self, first: i64, last: i64, j: i64) -> u8 {
        if self.factored.is_empty() {
            return 0;
        }
        let bits = self.factored.log2_norm_floor(first, last, j) + self.leading_bits;
        self.unit
            .threshold(bits - self.q_bits - CONFIG.region.model_slack, self.slack)
    }
}

/// The bits of the algebraic side's value at a position, by the model
/// where it holds and exactly where it declines; non-finite where the
/// model says the value vanishes.
pub(super) fn algebraic_bits_at(
    factored: &norm_model::NormModel,
    g: &PolyZ,
    leading_bits: f64,
    i: i64,
    j: i64,
) -> f64 {
    if factored.is_empty() {
        polynomial_pair::homogeneous_value(g, i128::from(i), i128::from(j))
            .magnitude()
            .bits() as f64
    } else {
        factored.log2_norm(i, j) + leading_bits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gnfs::factor_bases;
    use crate::gnfs::lattice_geometry::{build, exact_skew};
    use crate::gnfs::polynomial_selection::selected_pair as setup;
    use crate::gnfs::special_q::special_qs;

    #[test]
    fn the_rational_form_is_total_on_degenerate_lattices() {
        // P or Q zero must not panic, and the threshold must stay at or below the
        // truth.
        let g = PolyZ::from_i64_slice(&[-5, 1]); // x − 5
        for (u, v) in [
            ((5i128, 1i128), (1i128, 0i128)), // P = 0
            ((1, 0), (5, 1)),                 // Q = 0
            ((5, 1), (10, 2)),                // both zero
        ] {
            let lattice = QLattice {
                u,
                v,
                q: 5,
                root: 0,
            };
            let form = RationalForm::new(&lattice, &g);
            for j in 1i64..=4 {
                for i in -4i64..=4 {
                    // A degenerate row may threshold nothing.
                    let threshold =
                        u32::from(form.threshold_at(i, j, 0.0, Unit::for_thresholds(0.0)));
                    let truth = form.bits(i, j) as u32;
                    assert!(
                        threshold <= truth,
                        "threshold {threshold} above the true {truth} bits at ({i}, {j}) \
                         for u = {u:?}, v = {v:?}"
                    );
                }
            }
        }
    }

    /// At the sizes and primes below, a squarefree smooth value reaches a
    /// threshold six bits under its size on its rounded logarithms alone. A
    /// check of these cases, not a bound: other primes can fall short.
    #[test]
    fn these_smooth_values_reach_their_thresholds_at_each_size() {
        // A bit is the unit while the thresholds fit a byte; past that the unit
        // shrinks to fit. These values' logarithms, each rounded to the unit,
        // sum to their bits within the tolerance at three hundred bits, a
        // 250-digit number's norms, and at eight hundred.
        assert_eq!(Unit::for_thresholds(200.0), Unit { per_bit: 1.0 });
        assert_eq!(Unit::for_thresholds(200.0).threshold(200.0, 6.0), 194);
        assert_eq!(Unit::for_thresholds(0.0).in_units(17), 17);
        for most_bits in [300.0f64, 800.0] {
            let unit = Unit::for_thresholds(most_bits);
            // The threshold is truncated, so the top may fall a unit short.
            assert!(unit.per_bit < 1.0 && unit.threshold(most_bits, 0.0) >= u8::MAX - 1);
            let mut state = 0x2545_f491_4f6c_dd1du64;
            let mut bits = 0.0f64;
            let mut score = 0u32;
            let mut count = 0usize;
            while bits + 23.0 < most_bits {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let prime = rump::number_theory::primes_past(state % 5_000_000)
                    .next()
                    .expect("a prime");
                bits += (prime as f64).log2();
                score += u32::from(unit.in_units(u16::from(crate::log2_round(prime))));
                count += 1;
            }
            assert!(count > 12, "{count} primes");
            let threshold = unit.threshold(bits, f64::from(CONFIG.region.tolerance));
            assert!(
                score >= u32::from(threshold),
                "a score of {score} against a threshold of {threshold} from {bits} bits at {most_bits}"
            );
        }
    }

    #[test]
    fn the_row_thresholds_never_rise_above_the_per_position_threshold() {
        // Runs may be wrong only downward: a threshold above the per-position threshold
        // skips a relation.
        let setup = setup("2653376516633118474876000170573281");
        let bases = factor_bases::build(&setup, 8_000, 16_000, 8, crate::Parallelism::Available);
        let skew = exact_skew(&setup).expect("a representable skew");
        for q in special_qs(setup.algebraic(), &bases, 16_000, 3) {
            let lattice = build(q.prime, q.root, &skew).expect("valid q");
            let form = RationalForm::new(&lattice, setup.rational());
            let i_bound = 512i64;
            for j in [1i64, 2, 7, 64, 511] {
                let runs = form.row_thresholds(i_bound, j, 16.0, Unit::for_thresholds(0.0));
                let width = (2 * i_bound) as usize;
                let mut covered = 0usize;
                let mut exact = 0usize;
                for (start, end, threshold) in &runs {
                    assert_eq!(*start, covered, "runs must be contiguous");
                    covered = *end;
                    for offset in *start..*end {
                        let truth = form.threshold_at(
                            offset as i64 - i_bound,
                            j,
                            16.0,
                            Unit::for_thresholds(0.0),
                        );
                        assert!(
                            *threshold <= truth,
                            "row {j}, offset {offset}: run threshold {threshold} above the true {truth}, \
                             which skips the position"
                        );
                        if *threshold == truth {
                            exact += 1;
                        }
                    }
                }
                assert_eq!(covered, width);
                // And most positions get their exact threshold.
                assert!(
                    exact * 4 > width * 3,
                    "row {j}: only {exact} of {width} positions got their exact threshold"
                );
            }
        }
    }
}
