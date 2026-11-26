//! The sieve's parameters: the schedule by size, the large-prime caps, and how
//! an attempt that falls short is widened.

use super::attempt::AttemptError;
use super::config::CONFIG;
use super::skew::Skew;
use super::{
    confirmation, lattice_geometry, lattice_sieve, polynomial_selection, relation_collection,
};
use crate::algorithms::number_field_sieve::{SieveOverrides, Solver};
use rump::BigUint;

/// The cap on a side's leftover primes at `multiplier` times its bound. One
/// is off, and off is a cap of zero, not a cap at the bound: the largest base
/// prime sits just under the bound, so a cap there would open a window of a
/// few integers and cost the sieve some fifteen bits of threshold for leftovers it
/// would almost never accept.
fn cap_at(bound: u64, multiplier: u64) -> u64 {
    if multiplier <= 1 {
        0
    } else {
        bound.saturating_mul(multiplier)
    }
}

/// `cap` kept at its ratio to a bound going from `old` to `new`.
fn cap_moved(cap: u64, old: u64, new: u64) -> u64 {
    let moved = u128::from(cap) * u128::from(new) / u128::from(old.max(1));
    u64::try_from(moved).unwrap_or(u64::MAX)
}

/// The leftovers a run allows: a side's window is the integers from its bound
/// to its cap, and a cap at or under the bound has none.
pub(super) fn leftovers(parameters: Parameters) -> confirmation::Leftovers {
    let window = |bound: u64, cap: u64| if cap > bound { cap } else { 0 };
    let rational = window(parameters.rational_bound, parameters.rational_cap);
    let algebraic = window(parameters.algebraic_bound, parameters.algebraic_cap);
    // The product bound: the cap past `pair_bits` more bits, and no more
    // than the cap squared, the most two primes within the cap make. A
    // looser bound admits no further pair; it lowers the sieve's threshold
    // past any admissible cofactor, which adds candidates that are no
    // relations and, the logarithms being rounded, the few relations a
    // threshold at the bound itself misses.
    let product = |cap: u64| {
        let past = 1u64
            .checked_shl(u32::from(parameters.pair_bits))
            .unwrap_or(u64::MAX);
        u128::from(cap) * u128::from(past.min(cap))
    };
    confirmation::Leftovers {
        rational,
        algebraic,
        rational_product: product(rational),
        algebraic_product: product(algebraic),
    }
}

/// The most large primes, primes past the factor base's bound, that one side
/// of a relation may have: none where the side has no cap; two where the
/// bound on their product is above the bound squared, the least two such
/// primes can multiply to; one otherwise. Murphy's `E` is estimated for
/// relations of exactly this kind, so that it rates the relations the sieve
/// will keep.
fn large_primes(cap: u64, product: u128, bound: u64) -> usize {
    if cap == 0 {
        0
    } else if product > u128::from(bound) * u128::from(bound) {
        2
    } else {
        1
    }
}

/// The numbers one run of the number field sieve is made with: the factor
/// bases, the region sieved on each special-`q` lattice, the large-prime
/// limits, and the run's limits and the caller's choices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Parameters {
    /// The rational factor base: the primes `p < rational_bound`.
    pub(super) rational_bound: u64,
    /// The algebraic factor base: the ideals of norm `p < algebraic_bound`.
    pub(super) algebraic_bound: u64,
    /// Each lattice is sieved at the points `(i, j)` with
    /// `−i_bound ≤ i < i_bound` and `1 ≤ j ≤ j_bound`, `2·i_bound·j_bound`
    /// points; `i` and `j` are coordinates in the lattice's basis, not `a`
    /// and `b`.
    pub(super) i_bound: i64,
    /// See `i_bound`.
    pub(super) j_bound: i64,
    /// How many special-`q` ideals the run may sieve. It is a soft limit: the
    /// last prime drawn is finished, all its roots, even past the count.
    pub(super) q_budget: usize,
    /// Bits below the threshold a point's sieve score may fall and still be
    /// tried as a relation: room for the rounding of `⌊log₂ p⌉` and for the
    /// primes the sieve skips. See `CONFIG.region.tolerance`.
    pub(super) tolerance: u8,
    /// Primes below this are not sieved; their part of a norm is found when
    /// a candidate is factored. See `CONFIG.region.sieve_floor`.
    pub(super) floor: u64,
    /// Filtering considers eliminating a column only if at most this many
    /// rows have it; whether it does is decided by the fill. See
    /// `CONFIG.schedule.merge_bound`.
    pub(super) merge_bound: usize,
    /// How many dependencies' square roots are taken at once, where the
    /// caller names it; otherwise `ROOTS_AT_ONCE` of [`super::attempt`].
    pub(super) roots_override: Option<usize>,
    /// The solver for the matrix, where the caller names one.
    pub(super) solver_override: Option<Solver>,
    /// The first special `q`, where the caller names it; otherwise
    /// [`Self::q_lower`] derives it from the algebraic bound.
    pub(super) q_lower_override: Option<u64>,
    /// The largest prime above the algebraic base a relation may have on the
    /// algebraic side. At or below `algebraic_bound` there is no such prime,
    /// and no large prime is allowed.
    pub(super) algebraic_cap: u64,
    /// The same on the rational side.
    pub(super) rational_cap: u64,
    /// A side may also have two large primes, each at most its cap, whose
    /// product is at most `cap · 2^pair_bits`. Zero allows one large prime a
    /// side; see [`leftovers`].
    pub(super) pair_bits: u8,
}

impl Parameters {
    /// The schedule's parameters for `n` under what is named.
    pub(super) fn of(n: &BigUint, overrides: SieveOverrides) -> Self {
        Self::for_digits(n.digit_count(10)).with_overrides(overrides)
    }

    /// What a lattice is sieved with under these parameters.
    pub(super) fn lattice_plan(self, skew: Skew) -> relation_collection::LatticeSievePlan {
        relation_collection::LatticeSievePlan {
            region: lattice_sieve::Region {
                i_bound: self.i_bound,
                j_bound: self.j_bound,
                tolerance: self.tolerance,
                floor: self.floor,
            },
            skew,
            leftovers: leftovers(self),
        }
    }

    /// Opening parameters for a number of this decimal length.
    ///
    /// From `CONFIG.search.quartic_digits` on, the search family's
    /// schedule. Below it, the row of `CONFIG.schedule.cubic_schedule` that covers the size.
    pub(crate) fn for_digits(digits: usize) -> Self {
        if digits >= CONFIG.search.quartic_digits {
            return Self::for_search_pair(digits);
        }
        let (_, rational_bound, i_bound) = CONFIG
            .schedule
            .cubic_schedule
            .iter()
            .copied()
            .find(|&(most_digits, _, _)| digits <= most_digits)
            .expect("the last row covers every size");
        Self {
            rational_bound,
            algebraic_bound: rational_bound * CONFIG.schedule.cubic_algebraic_ratio,
            i_bound,
            j_bound: i_bound,
            // Off throughout the cubic family's range; the search family's
            // schedule turns it on.
            q_lower_override: None,
            // The cubic schedule disables both large-prime windows. This
            // retained empirical policy is not a mathematical necessity;
            // callers can still override either cap in `with_overrides`.
            algebraic_cap: 0,
            rational_cap: 0,
            pair_bits: 0,
            // The budget is a termination rail, not a work driver: a run exits
            // on its target or on the yield projection, and the rail must never
            // bind first. Scaled with the base, because the relation target is
            // the column count.
            q_budget: CONFIG.schedule.q_budget_floor.max(rational_bound as usize),
            tolerance: CONFIG.region.tolerance,
            floor: CONFIG.region.sieve_floor,
            merge_bound: CONFIG.schedule.merge_bound,
            roots_override: None,
            solver_override: None,
        }
    }

    /// The schedule for the search family, from
    /// `CONFIG.search.quartic_digits` on.
    ///
    /// A good polynomial's norms are much smaller than the cubic's, so the
    /// yield per position is high and the cost of a position is what to
    /// economise: a small region, a modest base with the algebraic bound below
    /// the rational one (the search pair's algebraic norms are the smaller side
    /// once its skew is paid), `q` from low in the base, and one large prime
    /// admitted on each side. Past seventy digits the bounds and the region's
    /// area follow [`Self::growth`].
    ///
    /// The anchor row, bounds, region and first `q` together, is the one
    /// measured at seventy digits. Its values were set as a bundle, not varied one by one;
    /// the multipliers, slack and floor have their own measurements, said
    /// on [`search_multipliers`] and `CONFIG.schedule.search_tolerance`.
    fn for_search_pair(digits: usize) -> Self {
        let ratio = if digits <= CONFIG.schedule.anchor_digits {
            1.0
        } else {
            Self::growth(digits, CONFIG.schedule.anchor_digits)
        };
        let rational_bound = word_bound(CONFIG.schedule.anchor_rational * ratio);
        let algebraic_bound = word_bound(CONFIG.schedule.anchor_algebraic * ratio);
        // The region's area follows the curve; its shape is the sweep's.
        let (i_bound, j_bound) =
            region_of_area(CONFIG.schedule.anchor_i_bound * CONFIG.schedule.anchor_i_bound * ratio);
        Self {
            rational_bound,
            algebraic_bound,
            i_bound,
            j_bound,
            q_lower_override: Some(word_bound(CONFIG.schedule.anchor_q_lower * ratio)),
            algebraic_cap: cap_at(algebraic_bound, search_multipliers(digits).1),
            rational_cap: cap_at(rational_bound, search_multipliers(digits).0),
            pair_bits: 0,
            q_budget: CONFIG
                .schedule
                .q_budget_floor
                .max(usize::try_from(rational_bound).unwrap_or(usize::MAX)),
            tolerance: CONFIG.schedule.search_tolerance,
            floor: CONFIG.schedule.search_floor,
            merge_bound: CONFIG.schedule.merge_bound,
            roots_override: None,
            solver_override: None,
        }
    }

    /// The `L_n[1/3, (8/9)^{1/3}]` growth factor from an anchor size.
    ///
    /// The smoothness bound that balances the cost of a relation against the
    /// number needed grows as `L_n[1/3, (8/9)^{1/3}]` (Buhler, Lenstra &
    /// Pomerance, *Factoring integers with the number field sieve*, in
    /// A. K. Lenstra & H. W. Lenstra Jr. (eds.), *The development of the number
    /// field sieve*, LNM 1554, Springer, 1993, 50–94). This legacy schedule
    /// applies that asymptotic curve to both bounds and the region's area;
    /// that finite-size scaling is a heuristic, not an optimality result.
    /// The only ceilings are the machine words, met by [`word_bound`] and
    /// [`region_of_area`].
    fn growth(digits: usize, anchor: usize) -> f64 {
        let exponent = |d: f64| {
            let ln_n = d * std::f64::consts::LN_10;
            (8.0 / 9.0_f64).cbrt() * ln_n.cbrt() * ln_n.ln().powf(2.0 / 3.0)
        };
        (exponent(digits as f64) - exponent(anchor as f64)).exp()
    }

    /// These parameters with the first special `q` a run sieves named.
    pub(super) fn with_first_q(self, q: u64) -> Self {
        Self {
            q_lower_override: Some(q),
            ..self
        }
    }

    /// The first special `q` a run sieves: the override, or a quarter of the
    /// algebraic bound.
    pub(crate) fn q_lower(&self) -> u64 {
        self.q_lower_override
            .unwrap_or(self.algebraic_bound / CONFIG.schedule.q_lower_depth)
    }

    /// The geometry polynomial selection scores over: the `(a, b)` area of
    /// one special-`q` lattice at a `q` from the middle of the run's range,
    /// and the smoothness bounds with the large primes the sieve admits and
    /// the bound on their product — the region and the bounds Murphy's `E`
    /// is meant to be taken at.
    pub(crate) fn yardstick(&self) -> polynomial_selection::Yardstick {
        let q_lower = self.q_lower();
        let q_typical = CONFIG.schedule.q_typical_multiple * q_lower as f64;
        let leftovers = leftovers(*self);
        polynomial_selection::Yardstick {
            area: (2 * self.i_bound) as f64 * self.j_bound as f64 * q_typical,
            rational_bound: self.rational_cap.max(self.rational_bound) as f64,
            algebraic_bound: self.algebraic_cap.max(self.algebraic_bound) as f64,
            rational_base: self.rational_bound as f64,
            algebraic_base: self.algebraic_bound as f64,
            rational_large: large_primes(
                leftovers.rational,
                leftovers.rational_product,
                self.rational_bound,
            ),
            algebraic_large: large_primes(
                leftovers.algebraic,
                leftovers.algebraic_product,
                self.algebraic_bound,
            ),
            rational_product: leftovers.rational_product as f64,
            algebraic_product: leftovers.algebraic_product as f64,
            special_q: q_typical,
        }
    }

    /// The schedule's parameters with a caller's overrides applied.
    ///
    /// Each override replaces exactly one scheduled value and nothing
    /// else, so an experiment varies what it names and inherits the rest.
    pub(super) fn with_overrides(mut self, overrides: SieveOverrides) -> Self {
        if let Some(bits) = overrides.tolerance {
            self.tolerance = bits;
        }
        if let Some(floor) = overrides.floor {
            self.floor = floor;
        }
        if let Some(bound) = overrides.merge_bound {
            self.merge_bound = bound;
        }
        self.roots_override = overrides.roots.or(self.roots_override);
        self.solver_override = overrides.solver.or(self.solver_override);
        // A bound named takes its cap with it, unless the cap is named too.
        if let Some(bound) = overrides.rational_bound {
            self.rational_cap = cap_moved(self.rational_cap, self.rational_bound, bound);
            self.rational_bound = bound;
        }
        if let Some(bound) = overrides.algebraic_bound {
            self.algebraic_cap = cap_moved(self.algebraic_cap, self.algebraic_bound, bound);
            self.algebraic_bound = bound;
        }
        if let Some(bound) = overrides.region_bound {
            self.i_bound = bound;
            self.j_bound = bound;
        }
        if let Some(rows) = overrides.rows {
            self.j_bound = rows;
        }
        if let Some(cap) = overrides.algebraic_cap {
            self.algebraic_cap = cap;
        }
        if let Some(cap) = overrides.rational_cap {
            self.rational_cap = cap;
        }
        if let Some(bits) = overrides.pair_bits {
            self.pair_bits = bits;
        }
        // Only a stated override replaces the schedule's own starting q.
        if let Some(q_lower) = overrides.q_lower {
            self.q_lower_override = Some(q_lower);
        }
        self
    }

    /// The next attempt: wider bases and a larger region per lattice.
    ///
    /// The bases grow because a matrix too narrow to admit a dependency is not
    /// helped by more relations, and the region grows because yield per
    /// special `q` falls as `q` climbs — a wider region wins back at small `q`
    /// what would otherwise have to be bought at large ones.
    pub(super) fn widened(self) -> Self {
        // Four times the area: both sides doubled while the row can widen,
        // the rows alone quadrupled once it cannot.
        let (i_bound, j_bound) = if self.i_bound * CONFIG.schedule.widen_side <= widest_i_bound() {
            (
                self.i_bound * CONFIG.schedule.widen_side,
                self.j_bound.saturating_mul(CONFIG.schedule.widen_side),
            )
        } else {
            (widest_i_bound(), self.j_bound.saturating_mul(WIDEN_ROWS))
        };
        let widened = |bound: u64| {
            bound
                .saturating_mul(CONFIG.schedule.widen_bound)
                .min(WIDEST_BOUND)
        };
        let (rational_bound, algebraic_bound) =
            (widened(self.rational_bound), widened(self.algebraic_bound));
        Self {
            rational_bound,
            algebraic_bound,
            i_bound,
            j_bound,
            q_budget: self.q_budget,
            tolerance: self
                .tolerance
                .saturating_add(CONFIG.schedule.widen_tolerance),
            floor: self.floor,
            merge_bound: self.merge_bound,
            roots_override: self.roots_override,
            solver_override: self.solver_override,
            q_lower_override: self.q_lower_override,
            algebraic_cap: cap_moved(self.algebraic_cap, self.algebraic_bound, algebraic_bound),
            rational_cap: cap_moved(self.rational_cap, self.rational_bound, rational_bound),
            pair_bits: self.pair_bits,
        }
    }
}

/// The search family's large-prime multipliers: caps at eight times the
/// rational bound and sixteen times the algebraic one, doubled from
/// `CONFIG.schedule.wider_window_digits` on.
///
/// A wider window raises what a lattice yields, so the run spends fewer
/// special `q`, and enlarges the matrix it must solve. Where the two
/// balance is measured, not derived: these multipliers at seventy to a
/// hundred and five digits, and the doubling from a hundred and five on,
/// which loses below that size and is flat past one doubling.
fn search_multipliers(digits: usize) -> (u64, u64) {
    if digits >= CONFIG.schedule.wider_window_digits {
        (
            2 * CONFIG.schedule.search_rational_multiplier,
            2 * CONFIG.schedule.search_algebraic_multiplier,
        )
    } else {
        (
            CONFIG.schedule.search_rational_multiplier,
            CONFIG.schedule.search_algebraic_multiplier,
        )
    }
}

const WIDEN_ROWS: i64 = CONFIG.schedule.widen_side * CONFIG.schedule.widen_side;

/// The widest smoothness bound a word holds with the large-prime multiplier
/// still a word: `2⁶⁰ · 8 = 2⁶³`.
///
/// A bound here names some `2⁵⁵` primes, beyond any memory, so the word is
/// never what binds first.
const WIDEST_BOUND: u64 = 1 << 60;

/// A smoothness bound as a word: the curve's value, or [`WIDEST_BOUND`]
/// past it.
fn word_bound(value: f64) -> u64 {
    if value >= WIDEST_BOUND as f64 {
        WIDEST_BOUND
    } else {
        value as u64
    }
}

/// The largest `i_bound` the sweep's rows address, a power of two: a row
/// of half [`lattice_sieve::WIDEST_ROW`], so that a strip of one row fits
/// a bucket entry.
fn widest_i_bound() -> i64 {
    lattice_sieve::WIDEST_ROW / 4
}

/// A region of the given area `i_bound · j_bound`: about square while the
/// sweep's row can hold the side, `i_bound` the power of two nearest the
/// side (the sweep's row is one; see [`lattice_sieve::Region`]) and the
/// rows what the area needs at it, and as many rows as the area needs at
/// the widest row past that. The area is what the relation count follows;
/// the shape is the engine's.
fn region_of_area(area: f64) -> (i64, i64) {
    let side = area.sqrt();
    if side < widest_i_bound() as f64 {
        let i_bound = 1i64 << (side.max(1.0).log2().round() as u32);
        (i_bound, (area / i_bound as f64).max(1.0) as i64)
    } else {
        let i_bound = widest_i_bound();
        let rows = area / i_bound as f64;
        (
            i_bound,
            if rows >= i64::MAX as f64 {
                i64::MAX
            } else {
                rows as i64
            },
        )
    }
}

impl From<lattice_geometry::QLatticeError> for AttemptError {
    fn from(error: lattice_geometry::QLatticeError) -> Self {
        Self::Lattice(error)
    }
}

impl Parameters {
    /// The compact shape of this row: small bases under wide caps with a
    /// second prime a side, a small region and a low first `q`, so that the
    /// work is many cheap lattices. See `CONFIG.schedule.compact_rational_divisor`.
    pub(super) fn compact(self) -> Self {
        let rational_bound = self.rational_bound / CONFIG.schedule.compact_rational_divisor;
        let side = self.i_bound as f64 / CONFIG.schedule.compact_region_divisor;
        let side = 1i64 << (side.max(1.0).log2().round() as u32);
        let shaped = Self {
            rational_bound,
            algebraic_bound: self.algebraic_bound / CONFIG.schedule.compact_algebraic_divisor,
            i_bound: side,
            j_bound: side,
            rational_cap: cap_at(rational_bound, CONFIG.schedule.compact_rational_multiplier),
            algebraic_cap: cap_at(
                self.algebraic_bound / CONFIG.schedule.compact_algebraic_divisor,
                CONFIG.schedule.compact_algebraic_multiplier,
            ),
            pair_bits: 0,
            q_lower_override: Some(rational_bound / CONFIG.schedule.compact_first_q_divisor),
            ..self
        };
        Self {
            pair_bits: second_prime_bits(&shaped),
            ..shaped
        }
    }
}

/// Bits past one cap admitted to a pair's product: three under the
/// smaller cap's size, so the product stays below the cap squared over
/// eight.
fn second_prime_bits(parameters: &Parameters) -> u8 {
    let leftovers = leftovers(*parameters);
    let cap = leftovers.rational.min(leftovers.algebraic).max(2);
    let bits = cap
        .ilog2()
        .saturating_sub(CONFIG.schedule.second_prime_margin_bits)
        .max(1);
    u8::try_from(bits).unwrap_or(u8::MAX)
}

impl Parameters {
    /// These parameters with the sum of the two factor-base bounds divided
    /// between the sides where Murphy's `E` of `pair` is greatest; all
    /// else as it is.
    ///
    /// Bounds of one sum cost a lattice about the same to sweep, a prime
    /// carrying one rational entry and on average one algebraic ideal. Of
    /// them the split that finds the most relations a lattice sieves for
    /// the least, and `E` says which that is
    /// ([`polynomial_selection::murphy_e`]). That the matrix is the same
    /// along the line is an approximation: at degree 5 it came out an
    /// eighth to a sixth larger with the rule, inside whole runs that
    /// still cost less. The sum stays the
    /// schedule's.
    ///
    /// The search is ternary over the rational bound and ends when its
    /// bracket holds no bound between its ends. It is guided by `E` having
    /// one maximum along the line, which is not proved. What is returned
    /// is the best split the search scored, these parameters' own and the
    /// two ends of the line among them: no worse by `E` than any of those,
    /// and the line's greatest only under that guide. A side keeps its bound above
    /// the sieve's floor. A side with a large prime keeps its bound under
    /// its cap, and no less than the cap's square root, so that a leftover
    /// under the cap is still a prime. Parameters with two large primes a
    /// side are returned as they are: the rule has no whole run there.
    pub(super) fn balanced(self, pair: &super::polynomial_pair::PolynomialPair) -> Self {
        if self.pair_bits != 0 {
            return self;
        }
        let sum = self.rational_bound.saturating_add(self.algebraic_bound);
        // The least and the greatest bound of a side whose bound and cap
        // these are.
        let floor = self.floor.saturating_add(1);
        let least = |bound: u64, cap: u64| {
            if cap > bound {
                let root = cap.isqrt();
                floor.max(if root * root < cap { root + 1 } else { root })
            } else {
                floor
            }
        };
        let most = |bound: u64, cap: u64| {
            if cap > bound {
                cap - 1
            } else {
                u64::MAX
            }
        };
        let split = |rational: u64| Self {
            rational_bound: rational,
            algebraic_bound: sum - rational,
            ..self
        };
        // Every split is scored at these parameters' first special `q`,
        // which a schedule that names none takes from the algebraic bound.
        let first_q = self.q_lower();
        let e = |rational: u64| {
            polynomial_selection::murphy_e(
                pair.algebraic(),
                pair.rational(),
                split(rational).with_first_q(first_q).yardstick(),
            )
        };
        let mut low = least(self.rational_bound, self.rational_cap)
            .max(sum.saturating_sub(most(self.algebraic_bound, self.algebraic_cap)));
        let mut high = sum
            .saturating_sub(least(self.algebraic_bound, self.algebraic_cap))
            .min(most(self.rational_bound, self.rational_cap));
        if low > high {
            return self;
        }
        // The best split scored so far, the first of equals.
        let mut best: Option<(f64, u64)> = None;
        let mut score = |rational: u64| {
            let value = e(rational);
            if value.is_finite() && best.is_none_or(|(held, _)| value > held) {
                best = Some((value, rational));
            }
            value
        };
        if (low..=high).contains(&self.rational_bound) {
            score(self.rational_bound);
        }
        score(low);
        score(high);
        // Where `E` is less at the lesser of two bounds its maximum is not
        // below that bound, and otherwise it is not above the greater.
        while high - low > 2 {
            let third = (high - low) / 3;
            let (left, right) = (low + third, high - third);
            if score(left) < score(right) {
                low = left;
            } else {
                high = right;
            }
        }
        for rational in low..=high {
            score(rational);
        }
        best.map_or(self, |(_, rational)| split(rational))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Recover the coefficient from the growth's logarithm and bracket it
    /// by rationals whose cubes lie on opposite sides of 8/9. This catches
    /// the old 0.96089 transcription without copying a decimal cube root.
    #[test]
    fn growth_uses_the_stated_cube_root() {
        let (lower, upper, scale) = (961_499u128, 961_500u128, 1_000_000u128);
        assert!(9 * lower.pow(3) < 8 * scale.pow(3));
        assert!(8 * scale.pow(3) < 9 * upper.pow(3));
        let shape = |digits: usize| {
            let logarithm = digits as f64 * std::f64::consts::LN_10;
            logarithm.cbrt() * logarithm.ln().powf(2.0 / 3.0)
        };
        let anchor = 70;
        assert_eq!(Parameters::growth(anchor, anchor), 1.0);
        for digits in [71, 100, 155, 200] {
            let coefficient =
                Parameters::growth(digits, anchor).ln() / (shape(digits) - shape(anchor));
            assert!(
                lower as f64 / (scale as f64) < coefficient
                    && coefficient < upper as f64 / scale as f64,
                "{digits} digits implies coefficient {coefficient} outside the cube-root bracket"
            );
        }
    }

    /// The compact shape at the two sizes its whole runs were made at,
    /// with the bounds from the corrected growth curve and the pair bits
    /// by `CONFIG.schedule.second_prime_margin_bits`. The integer bounds were checked
    /// independently at 80 decimal digits; this is not a new timing claim.
    #[test]
    fn the_compact_shape_is_the_one_measured() {
        let at = |digits| {
            let compact = Parameters::for_digits(digits).compact();
            let caps = leftovers(compact);
            (
                compact.rational_bound,
                compact.algebraic_bound,
                compact.i_bound,
                caps.rational.ilog2(),
                caps.algebraic.ilog2(),
                compact.pair_bits,
                compact.q_lower(),
            )
        };
        assert_eq!(at(130), (5_510_570, 7_872_244, 4_096, 28, 29, 25, 688_821));
        assert_eq!(at(120), (2_661_056, 3_801_508, 2_048, 27, 28, 24, 332_632));
    }

    #[test]
    fn each_side_keeps_its_own_leftover_window() {
        let base = Parameters::for_digits(80);
        let rational_only = leftovers(Parameters {
            algebraic_cap: 0,
            rational_cap: base.rational_bound * 3,
            ..base
        });
        assert_eq!(rational_only.rational, base.rational_bound * 3);
        assert_eq!(
            rational_only.rational_product,
            u128::from(base.rational_bound * 3)
        );
        assert_eq!(
            (rational_only.algebraic, rational_only.algebraic_product),
            (0, 0)
        );

        let algebraic_only = leftovers(Parameters {
            algebraic_cap: base.algebraic_bound * 8,
            rational_cap: base.rational_bound,
            ..base
        });
        assert_eq!(algebraic_only.algebraic, base.algebraic_bound * 8);
        assert_eq!(
            algebraic_only.algebraic_product,
            u128::from(base.algebraic_bound * 8)
        );
        assert_eq!(
            (algebraic_only.rational, algebraic_only.rational_product),
            (0, 0)
        );

        let off = leftovers(Parameters {
            algebraic_cap: 0,
            rational_cap: 0,
            ..base
        });
        assert_eq!((off.rational, off.algebraic), (0, 0));
        assert_eq!((off.rational_product, off.algebraic_product), (0, 0));
    }

    /// The yardstick counts a second large prime on a side only where the
    /// product bound admits two primes above the base.
    #[test]
    fn the_yardstick_counts_the_pairs_the_sieve_admits() {
        let schedule = Parameters::for_digits(100);
        let yardstick = schedule.yardstick();
        assert_eq!(
            (yardstick.rational_large, yardstick.algebraic_large),
            (1, 1)
        );
        let opened = Parameters {
            pair_bits: 64,
            ..schedule
        }
        .yardstick();
        assert_eq!((opened.rational_large, opened.algebraic_large), (2, 2));
    }

    #[test]
    fn widening_saturates_the_tolerance() {
        let near_the_top = Parameters {
            tolerance: 254,
            ..Parameters::for_digits(80)
        };
        assert_eq!(near_the_top.widened().tolerance, 255);
        assert_eq!(near_the_top.widened().widened().tolerance, 255);
    }

    #[test]
    fn the_schedule_never_stops_growing() {
        // From the seventy-digit row out, the scaled continuation grows
        // strictly in the base and never shrinks in the region or the budget
        // rail.
        let mut previous = Parameters::for_digits(70);
        for digits in 71..=200 {
            let row = Parameters::for_digits(digits);
            assert!(
                row.rational_bound > previous.rational_bound
                    && row.i_bound >= previous.i_bound
                    && row.q_budget >= previous.q_budget,
                "{digits} digits does not out-scale {} digits",
                digits - 1
            );
            previous = row;
        }
        // The seam with the measured row is a step of row-to-row size.
        let seam = Parameters::for_digits(71).rational_bound as f64
            / Parameters::for_digits(70).rational_bound as f64;
        assert!(
            (1.0..2.0).contains(&seam),
            "the measured-to-scaled seam jumps by {seam}"
        );
    }

    #[test]
    fn parameters_grow_with_the_input() {
        // Every adjacent pair within each family: bounds and region never
        // shrink as `n` grows — the region by its area and its row, since
        // the row is a power of two and the rows give when it doubles. The
        // seam between the families is a deliberate step down in region,
        // checked apart.
        let mut previous = Parameters::for_digits(4);
        for digits in 5..=200usize {
            let current = Parameters::for_digits(digits);
            if digits == CONFIG.search.quartic_digits {
                assert!(
                    current.i_bound < previous.i_bound,
                    "the search family should start with a smaller region than the cubic's last row"
                );
                previous = current;
                continue;
            }
            assert!(
                current.rational_bound >= previous.rational_bound,
                "rational bound falls from {} to {} at {digits} digits",
                previous.rational_bound,
                current.rational_bound
            );
            assert!(
                current.algebraic_bound >= previous.algebraic_bound,
                "algebraic bound falls at {digits} digits"
            );
            assert!(
                current.i_bound >= previous.i_bound
                    && current.i_bound * current.j_bound >= previous.i_bound * previous.j_bound,
                "sieve region shrinks at {digits} digits"
            );
            assert!(current.q_budget > 0);
            previous = current;
        }

        // And widening must widen, at every size, not just the one tested.
        for digits in [19usize, 30, 45, 60, 100] {
            let base = Parameters::for_digits(digits);
            let wider = base.widened();
            assert!(wider.rational_bound > base.rational_bound);
            assert!(wider.algebraic_bound > base.algebraic_bound);
            assert!(wider.i_bound > base.i_bound);
            assert!(wider.j_bound > base.j_bound);
        }
    }

    use crate::gnfs::polynomial_pair::PolynomialPair;

    /// The 44-digit pair the GNFS modules' tests share, under the
    /// schedule's row for 80 digits: `E` is defined for any pair under any
    /// yardstick, and the split's properties are of the search.
    fn split_fixture() -> (PolynomialPair, Parameters) {
        let pair =
            polynomial_selection::selected_pair("16460086406462558636263720979084051803025449");
        (pair, Parameters::for_digits(80))
    }

    fn e_of(pair: &PolynomialPair, parameters: Parameters) -> f64 {
        polynomial_selection::murphy_e(pair.algebraic(), pair.rational(), parameters.yardstick())
    }

    /// The split moves the two bounds along their sum and nothing else,
    /// and splitting again moves nothing.
    #[test]
    fn the_split_keeps_the_sum_and_all_else() {
        let (pair, row) = split_fixture();
        let balanced = row.balanced(&pair);
        assert_eq!(
            balanced.rational_bound + balanced.algebraic_bound,
            row.rational_bound + row.algebraic_bound
        );
        assert_eq!(
            Parameters {
                rational_bound: row.rational_bound,
                algebraic_bound: row.algebraic_bound,
                ..balanced
            },
            row
        );
        assert_ne!(balanced, row, "a pair the schedule's split does not suit");
        assert_eq!(balanced.balanced(&pair), balanced);
    }

    /// `parameters` split for `pair`, having checked that no split of a
    /// grid of `steps` across the whole line that leaves each side its
    /// large prime scores higher but by `E`'s own rounding.
    fn greatest_on_its_line(
        pair: &PolynomialPair,
        parameters: Parameters,
        steps: u64,
    ) -> Parameters {
        let balanced = parameters.balanced(pair);
        let best = e_of(pair, balanced);
        let sum = parameters.rational_bound + parameters.algebraic_bound;
        // A side with a large prime keeps it; one with none is not held.
        let keeps =
            |bound: u64, was: u64, cap: u64| cap <= was || (bound < cap && bound.pow(2) >= cap);
        for step in 1..steps {
            let rational = sum / steps * step;
            let other = Parameters {
                rational_bound: rational,
                algebraic_bound: sum - rational,
                ..parameters
            };
            let kept = keeps(
                other.rational_bound,
                parameters.rational_bound,
                parameters.rational_cap,
            ) && keeps(
                other.algebraic_bound,
                parameters.algebraic_bound,
                parameters.algebraic_cap,
            );
            if kept {
                let e = e_of(pair, other);
                assert!(
                    e <= best * (1.0 + 1e-9),
                    "{rational} of {sum}: {e} above {best}"
                );
            }
        }
        balanced
    }

    /// The split is where `E` is greatest along the line, and the
    /// schedule's scores lower.
    #[test]
    fn the_split_is_where_e_is_greatest() {
        let (pair, row) = split_fixture();
        let balanced = greatest_on_its_line(&pair, row, 257);
        assert!(e_of(&pair, balanced) > e_of(&pair, row));
    }

    /// A side keeps its large prime: its bound stays under its cap where
    /// the cap is above it, whatever the cap, and the split is the
    /// greatest of those that do. A side with no large prime is not held
    /// by its cap. A sum too small to give each side a bound above the
    /// floor is left as it is.
    #[test]
    fn the_split_keeps_a_sides_large_prime() {
        let (pair, row) = split_fixture();
        let free = row.balanced(&pair);
        let sum = row.rational_bound + row.algebraic_bound;
        for (rational_cap, algebraic_cap) in [
            (row.rational_cap, row.algebraic_bound + 10),
            (row.rational_bound + 10, row.algebraic_cap),
            (row.rational_bound + 10, row.algebraic_bound + 10),
            (row.rational_cap, free.algebraic_bound),
            (
                free.rational_bound.max(row.rational_bound + 1),
                row.algebraic_cap,
            ),
        ] {
            let held = Parameters {
                rational_cap,
                algebraic_cap,
                ..row
            };
            let balanced = greatest_on_its_line(&pair, held, 33);
            assert!(balanced.rational_bound < rational_cap, "{held:?}");
            assert!(balanced.algebraic_bound < algebraic_cap, "{held:?}");
            assert!(balanced.rational_bound.pow(2) >= rational_cap, "{held:?}");
            assert!(balanced.algebraic_bound.pow(2) >= algebraic_cap, "{held:?}");
            assert_eq!(balanced.rational_bound + balanced.algebraic_bound, sum);
        }
        // No large prime on either side: the caps hold nothing.
        let off = Parameters {
            algebraic_cap: 0,
            rational_cap: 0,
            ..row
        };
        let balanced = greatest_on_its_line(&pair, off, 33);
        assert_eq!((balanced.rational_cap, balanced.algebraic_cap), (0, 0));
        assert_ne!(balanced.rational_bound, row.rational_bound);
        // No room: both bounds at the floor.
        let none = Parameters {
            rational_bound: row.floor,
            algebraic_bound: row.floor,
            ..row
        };
        assert_eq!(none.balanced(&pair), none);
    }

    /// A shape of two large primes a side is not split.
    #[test]
    fn a_shape_of_two_large_primes_a_side_is_left_as_it_is() {
        let (pair, row) = split_fixture();
        let compact = row.compact();
        assert_ne!(compact.pair_bits, 0);
        assert_eq!(compact.balanced(&pair), compact);
    }
}
