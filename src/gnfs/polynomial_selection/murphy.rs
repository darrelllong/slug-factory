//! Murphy's `E` and `E′`: the expected yield of a pair over the sieve's
//! region.

use super::super::config::CONFIG;
use super::super::lattice_geometry::BoundaryMean;
use super::super::smoothness::semismooth_probability;
use super::alpha::{alpha, alpha_with_variance};
use rump::polynomial::PolyZ;

/// The geometry Murphy's `E` is taken over: the run's own sieve region and
/// smoothness bounds, so the score is the sieve's and not a fixed
/// yardstick's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yardstick {
    /// The `(a, b)` area one special-`q` lattice covers at a typical `q`:
    /// the sample points sit on the boundary of the skewed region of this
    /// area.
    pub area: f64,
    /// The rational side's large-prime cap.
    pub rational_bound: f64,
    /// The algebraic side's large-prime cap.
    pub algebraic_bound: f64,
    /// The rational base's bound: the primes the sieve finds.
    pub rational_base: f64,
    /// The algebraic base's bound.
    pub algebraic_base: f64,
    /// How many primes between the base and the cap the rational side
    /// admits in one relation.
    pub rational_large: usize,
    /// The same for the algebraic side.
    pub algebraic_large: usize,
    /// The bound on the product of the rational side's primes above the
    /// base, which is what the sieve's threshold and the confirmation admit; the
    /// cap alone when one prime is admitted, and between the base squared
    /// and the cap squared where two are.
    pub rational_product: f64,
    /// The same for the algebraic side.
    pub algebraic_product: f64,
    /// The special `q` a typical lattice carries: it divides every
    /// algebraic value on the lattice, so the side's acceptance is of the
    /// cofactor `F(a, b)/q`.
    pub special_q: f64,
}

/// One side's acceptance probability as a function of `ln|value|`,
/// tabulated.
///
/// The probability is semismoothness for the side's base, cap, product bound
/// and large-prime count ([`semismooth_probability`], after Bach & Peralta),
/// which is the event the collector accepts; `ρ` at the cap would count
/// full smoothness instead. Tabulated because `E` is evaluated hundreds of
/// thousands of times a search and each entry costs thousands of `ρ`.
pub(super) struct SmoothTable {
    /// Entries a nat of `ln value`: a lookup multiplies by it, where
    /// dividing by the step would be a division for each of the
    /// thousands of points of one `E`.
    per_nat: f64,
    values: Vec<f64>,
}

impl SmoothTable {
    /// The table over `[0, largest u]` at `CONFIG.score.smooth_table_resolution`: with
    /// `r = ln cap / ln base` and `h` the resolution, `R` entries for
    /// `R = ⌊(40 + large·r)/h⌋ + 2`, built by `R` evaluations of the model,
    /// held as `R` doubles, read in constant time.
    ///
    /// The domain, admitted before anything is sized: `ln base`, `ln cap`
    /// and `ln product` each between `ln 2` and `128·ln 2`, the caller
    /// clamping its bound, cap and product to two, a cap being a word and
    /// a product two as doubles; so the step is at least `0.01·ln 2`, `r`
    /// at most 128, the extent at most `u = 296` and the table at most
    /// `29 602` doubles. `large` at most two, the model's.
    fn build(ln_base: f64, ln_cap: f64, ln_product: f64, large: usize) -> Self {
        const LN_2: f64 = std::f64::consts::LN_2;
        let in_domain = |ln: f64| (LN_2..=128.0 * LN_2).contains(&ln);
        assert!(
            in_domain(ln_base) && in_domain(ln_cap) && in_domain(ln_product),
            "a smooth table over base e^{ln_base}, cap e^{ln_cap}, product e^{ln_product}"
        );
        assert!(
            large <= 2,
            "the model holds at most two large primes, not {large}"
        );
        let step = CONFIG.score.smooth_table_resolution * ln_base;
        let largest_u = CONFIG.score.smooth_table_largest_u + large as f64 * ln_cap / ln_base;
        let count = (largest_u / CONFIG.score.smooth_table_resolution) as usize + 2;
        let values = (0..count)
            .map(|k| semismooth_probability(k as f64 * step, ln_base, ln_cap, ln_product, large))
            .collect();
        Self {
            per_nat: step.recip(),
            values,
        }
    }

    /// The probability at `ln_value`, interpolated linearly between the
    /// two entries about it; zero past the table and for what is not a
    /// number, the range checked before anything is made an index.
    pub(super) fn at(&self, ln_value: f64) -> f64 {
        if ln_value <= 0.0 {
            return 1.0;
        }
        let position = ln_value * self.per_nat;
        if position.is_nan() || position >= (self.values.len() - 1) as f64 {
            return 0.0;
        }
        let index = position as usize;
        let fraction = position - index as f64;
        self.values[index] * (1.0 - fraction) + self.values[index + 1] * fraction
    }
}

/// A side's table, shared: built by the first thread to ask for its key,
/// while the others wait for it.
pub(super) struct TableSlot(pub(super) std::sync::OnceLock<SmoothTable>);

impl TableSlot {
    /// The table, which a caller of many lookups takes once.
    pub(super) fn table(&self) -> &SmoothTable {
        self.0.get().expect("a slot is handed out once built")
    }
}

/// A side's table, shared.
pub(super) type SharedTable = std::sync::Arc<TableSlot>;

/// A side's key: the base bound, the cap, the product bound, the large
/// primes.
type TableKey = (u64, u64, u64, usize);

/// The tables of the yardsticks in use, keyed by their numbers.
///
/// Each thread keeps the pair it last used: a lock taken on every `E`
/// evaluation serialises a many-threaded search.
pub(super) fn smooth_tables(yardstick: Yardstick) -> (SharedTable, SharedTable) {
    type Kept = Option<((TableKey, TableKey), (SharedTable, SharedTable))>;
    thread_local! {
        static LAST: std::cell::RefCell<Kept> = const { std::cell::RefCell::new(None) };
    }
    let key = |base: f64, cap: f64, product: f64, large: usize| -> TableKey {
        (base.to_bits(), cap.to_bits(), product.to_bits(), large)
    };
    let keys = (
        key(
            yardstick.rational_base,
            yardstick.rational_bound,
            yardstick.rational_product,
            yardstick.rational_large,
        ),
        key(
            yardstick.algebraic_base,
            yardstick.algebraic_bound,
            yardstick.algebraic_product,
            yardstick.algebraic_large,
        ),
    );
    if let Some(tables) = LAST.with(|last| {
        last.borrow()
            .as_ref()
            .filter(|(kept, _)| *kept == keys)
            .map(|(_, tables)| tables.clone())
    }) {
        return tables;
    }
    let tables = shared_smooth_tables(yardstick);
    LAST.with(|last| *last.borrow_mut() = Some((keys, tables.clone())));
    tables
}

/// The process-wide tables, one build per live generation of a key.
///
/// While any holder keeps a key's table, every request for the key shares
/// it, and requests that arrive during the build wait for it. The cache
/// holds tables weakly, so once the last holder drops one the next request
/// builds it again. A search's threads each keep the pair they last used
/// ([`smooth_tables`]), so a run that keeps to one yardstick builds each
/// side once; one that alternates among yardsticks on a thread can build a
/// side again.
pub(super) fn shared_smooth_tables(yardstick: Yardstick) -> (SharedTable, SharedTable) {
    use std::sync::{Arc, Mutex, OnceLock, Weak};
    type Cache = Mutex<Vec<(TableKey, Weak<TableSlot>)>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let side = |base: f64, cap: f64, product: f64, large: usize| -> SharedTable {
        let key = (base.to_bits(), cap.to_bits(), product.to_bits(), large);
        let slot = {
            let mut guard = cache.lock().expect("table cache");
            guard.retain(|(_, slot)| slot.strong_count() > 0);
            match guard
                .iter()
                .find(|(kept, _)| *kept == key)
                .and_then(|(_, slot)| slot.upgrade())
            {
                Some(slot) => slot,
                None => {
                    let slot = Arc::new(TableSlot(OnceLock::new()));
                    guard.push((key, Arc::downgrade(&slot)));
                    slot
                }
            }
        };
        slot.0.get_or_init(|| {
            SmoothTable::build(
                base.max(2.0).ln(),
                cap.max(2.0).ln(),
                product.max(2.0).ln(),
                large,
            )
        });
        slot
    };
    (
        side(
            yardstick.rational_base,
            yardstick.rational_bound,
            yardstick.rational_product,
            yardstick.rational_large,
        ),
        side(
            yardstick.algebraic_base,
            yardstick.algebraic_bound,
            yardstick.algebraic_product,
            yardstick.algebraic_large,
        ),
    )
}

/// Murphy's `E`: the pair's expected yield over the yardstick's region,
/// as a mean smoothness probability.
///
/// Murphy, *Polynomial selection for the number field sieve integer
/// factorisation algorithm*, PhD thesis, Australian National University,
/// 1999, ch. 5, defines `E` as the integral over the boundary of the
/// skewed region of `ρ(u_f)·ρ(u_g)`, the sides taken as independent, with
/// `u = (ln|value| + α)/ln B`; `ρ` is Dickman's (*On the frequency of
/// numbers containing prime factors of a certain relative magnitude*, Arkiv
/// för Matematik, Astronomi och Fysik 22A, no. 10 (1930), 1–14). Here each
/// `ρ` is replaced by the side's semismoothness probability ([`SmoothTable`]),
/// the skew is the mean-log one, the mean is over the region's interior
/// and not its boundary alone, and the algebraic value is scored less the
/// special `q` the lattice divides out of it ([`murphy_e_at`]). The two
/// departures from the boundary integral are what rank pairs of different
/// degree as the sieve does: a form of degree `d` falls as `r^d` inward,
/// and the `q` is worth more to the side whose cofactor is further from
/// smooth, so the boundary alone overrates the lower degree.
///
/// The size-plus-`α` proxy ranks the mean of `log|F|`, but yield is convex
/// in it, so pairs with the same mean and a different spread (real roots in
/// the region make valleys) yield differently; `E` sees the difference.
#[must_use]
pub fn murphy_e(f: &PolyZ, g: &PolyZ, yardstick: Yardstick) -> f64 {
    let Some(boundary) = BoundaryMean::of(f) else {
        return 0.0;
    };
    let skew = boundary.best_ln_skew().exp();
    let singular = Singular::of(&boundary, g);
    murphy_e_at(f, g, yardstick, skew, alpha(f), alpha(g), &singular)
}

/// Murphy's `E` with both `α` taken as zero: the size half alone, for
/// ranking raw candidates before their `α` is computed.
#[must_use]
pub fn murphy_e_size_only(f: &PolyZ, g: &PolyZ, yardstick: Yardstick) -> f64 {
    let Some(boundary) = BoundaryMean::of(f) else {
        return 0.0;
    };
    let skew = boundary.best_ln_skew().exp();
    let singular = Singular::of(&boundary, g);
    murphy_e_at(f, g, yardstick, skew, 0.0, 0.0, &singular)
}

/// The skew maximising Murphy's `E`, with the `E` there.
///
/// [`skew_for`](super::super::lattice_geometry::skew_for) minimises the mean of
/// `log|F|`, whose optimum differs from `E`'s. The search starts there, at
/// the scale where that mean has risen a bit, and brackets and narrows `E`'s
/// maximum ([`skew_for_e_about`]). `E` is not known to have one maximum
/// in the skew, and the search returns the best skew it evaluated; it
/// does not guarantee even a local maximum.
///
/// `None` when the roots of `f` cannot be found.
#[must_use]
pub fn skew_for_e(f: &PolyZ, g: &PolyZ, yardstick: Yardstick) -> Option<(f64, f64)> {
    let boundary = BoundaryMean::of(f)?;
    let (centre, scale) = boundary.ln_skew_and_scale();
    let singular = Singular::of(&boundary, g);
    Some(skew_for_e_about(f, g, yardstick, centre, scale, &singular))
}

/// [`skew_for_e`] with the search's centre and first half-width supplied,
/// as `ln s`.
///
/// The bracket starts at `centre ± scale` and, while an end beats the
/// middle, steps that way by the golden ratio times its last step (Press et
/// al., *Numerical Recipes*, §10.1), within the skews a `Skew` holds, a
/// finite domain, so it ends. Golden-section
/// search then narrows the bracket to
/// `CONFIG.pair.skew_search_width`. That
/// bounds the bracket, not how well `E`'s maximiser is resolved: `E`
/// interpolates tables, and its maximum is only as sharp as they are.
///
/// For a domain of width `w` and a first half-width `h`, the bracket grows
/// at most `⌈log_φ(w/h)⌉` times and the golden section takes at most
/// `⌈log_{1/(φ−1)}(w/CONFIG.pair.skew_search_width)⌉` steps, one evaluation of `E` each,
/// with five more to start them.
pub(super) fn skew_for_e_about(
    f: &PolyZ,
    g: &PolyZ,
    yardstick: Yardstick,
    centre: f64,
    scale: f64,
    singular: &Singular,
) -> (f64, f64) {
    let (alpha_f, alpha_g) = (alpha(f), alpha(g));
    // The best (ln s, E) of every evaluation, bracket and refinement alike:
    // the first evaluation sets it, and a later one replaces it only by
    // scoring strictly higher, so ties keep the earliest.
    let mut best: Option<(f64, f64)> = None;
    let mut e_at = |ln_s: f64| {
        let e = murphy_e_at(f, g, yardstick, ln_s.exp(), alpha_f, alpha_g, singular);
        if best.is_none_or(|(_, top)| e > top) {
            best = Some((ln_s, e));
        }
        e
    };
    let (lowest, highest) = super::super::lattice_geometry::ln_skew_domain();
    let golden = (1.0 + 5.0f64.sqrt()) / 2.0;
    let centre = centre.clamp(lowest, highest);
    let (mut lo, mut mid, mut hi) = (
        (centre - scale).max(lowest),
        centre,
        (centre + scale).min(highest),
    );
    let (mut e_lo, mut e_mid, mut e_hi) = (e_at(lo), e_at(mid), e_at(hi));
    // Bracket: while an end beats the middle, the maximum may lie beyond it.
    loop {
        if e_lo > e_mid && e_lo >= e_hi && lo > lowest {
            let step = (mid - lo) * golden;
            (hi, e_hi) = (mid, e_mid);
            (mid, e_mid) = (lo, e_lo);
            lo = (lo - step).max(lowest);
            e_lo = e_at(lo);
        } else if e_hi > e_mid && hi < highest {
            let step = (hi - mid) * golden;
            (lo, e_lo) = (mid, e_mid);
            (mid, e_mid) = (hi, e_hi);
            hi = (hi + step).min(highest);
            e_hi = e_at(hi);
        } else {
            break;
        }
    }
    let ratio = golden - 1.0;
    let (mut a, mut b) = (hi - ratio * (hi - lo), lo + ratio * (hi - lo));
    let (mut ea, mut eb) = (e_at(a), e_at(b));
    while hi - lo > CONFIG.pair.skew_search_width {
        if ea < eb {
            lo = a;
            a = b;
            ea = eb;
            b = lo + ratio * (hi - lo);
            eb = e_at(b);
        } else {
            hi = b;
            b = a;
            eb = ea;
            a = hi - ratio * (hi - lo);
            ea = e_at(a);
        }
    }
    let (ln_s, e) = best.expect("the bracket evaluates its three points");
    (ln_s.exp(), e)
}

/// Laguerre's polynomial `L_n` at `x`, by the recurrence
/// `(k + 1)·L_{k+1} = (2k + 1 − x)·L_k − k·L_{k−1}` from `L_0 = 1` and
/// `L_1 = 1 − x`.
fn laguerre(n: usize, x: f64) -> f64 {
    let (mut before, mut at) = (1.0, 1.0 - x);
    if n == 0 {
        return before;
    }
    for k in 1..n {
        let next = (((2 * k + 1) as f64 - x) * at - k as f64 * before) / (k + 1) as f64;
        (before, at) = (at, next);
    }
    at
}

/// The Gauss–Laguerre rule of `N` points: its nodes, ascending, each
/// with its weight. The nodes are the roots `t` of `L_N` and the weights
/// `t/((N + 1)·L_{N+1}(t))²`; the rule gives the integral over `[0, ∞)`
/// of `e^{−t}` times a polynomial of degree below `2N` exactly, and its
/// weights sum to one (Abramowitz & Stegun, *Handbook of Mathematical
/// Functions*, 25.4.45).
///
/// The roots of one order are positive and lie one in each gap between
/// those of the order before, with one below them all and one above, so
/// each order is found from the last by bisection, to the last bit: the
/// gap's ends have `L` of opposite signs. The bracket above is widened
/// until `L` has there the sign of its leading coefficient, `(−1)^k`.
fn gauss_laguerre<const N: usize>() -> [(f64, f64); N] {
    let mut roots: Vec<f64> = Vec::with_capacity(N);
    for order in 1..=N {
        let ends_above = |x: f64| (laguerre(order, x) < 0.0) == (order % 2 == 1);
        let mut top = roots.last().map_or(1.0, |&last| 2.0 * last);
        while !ends_above(top) {
            top *= 2.0;
        }
        let mut ends = Vec::with_capacity(order + 1);
        ends.push(0.0);
        ends.extend(roots.iter().copied());
        ends.push(top);
        roots = ends
            .windows(2)
            .map(|gap| {
                let (mut low, mut high) = (gap[0], gap[1]);
                let low_negative = laguerre(order, low) < 0.0;
                loop {
                    let middle = low.midpoint(high);
                    if middle <= low || middle >= high {
                        return middle;
                    }
                    if (laguerre(order, middle) < 0.0) == low_negative {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
            })
            .collect();
    }
    std::array::from_fn(|place| {
        let t = roots[place];
        let next = (N + 1) as f64 * laguerre(N + 1, t);
        (t, t / (next * next))
    })
}

/// The Gauss–Laguerre rule of order `CONFIG.score.e_order`, made once.
fn laguerre_rule() -> &'static [(f64, f64); CONFIG.score.e_order] {
    static RULE: std::sync::OnceLock<[(f64, f64); CONFIG.score.e_order]> =
        std::sync::OnceLock::new();
    RULE.get_or_init(gauss_laguerre::<{ CONFIG.score.e_order }>)
}

/// The rings of `E`: for each, how far in it lies as `x = −ln r`, and
/// its share.
///
/// Uniform over the disc's area, a function of the radius has the weight
/// `2r dr`, which is `e^{−t} dt` in `t = 2x`: Laguerre's weight. The
/// norms fall as `r^d` inward and the acceptance rises as `r^{−c}` with
/// `c` below two, so in `t` the integrand is close to an exponential
/// with a rate well below one, which a Gauss–Laguerre rule of few points
/// integrates closely, where equal steps of `x` come to it as the square
/// of the step.
fn rings() -> &'static [(f64, f64); CONFIG.score.e_order] {
    static RINGS: std::sync::OnceLock<[(f64, f64); CONFIG.score.e_order]> =
        std::sync::OnceLock::new();
    RINGS.get_or_init(|| laguerre_rule().map(|(t, share)| (t / 2.0, share)))
}

/// Where on the boundary a side's norm vanishes or dips: the real part of
/// every root of the two polynomials, each as the logarithm of its
/// magnitude, minus infinity for zero, and whether it is negative.
///
/// A form vanishes on the boundary in the direction of each real root and
/// dips under each conjugate pair, more sharply the nearer the pair is to
/// the real line, and there the acceptance rises steeply: as a function
/// of the distance `δ` from such a direction it is a smooth function of
/// `ln δ`. Equal steps of the angle do not resolve that. Taken at a
/// fixed set of angles, `E` moved by a fifth with where the directions
/// fell among them, and a search for the skew that makes it greatest
/// found the skews at which they fell well.
pub(super) struct Singular(Vec<(f64, bool)>);

impl Singular {
    /// The directions of `f`, whose boundary is `boundary`, and of `g`.
    pub(super) fn of(boundary: &BoundaryMean, g: &PolyZ) -> Self {
        let mut parts = boundary.real_parts().to_vec();
        if let [constant, slope] = g.coefficients() {
            // A linear root is −constant/slope. At zero its log-radius is
            // −∞, giving the direction π/2 in `angles` without ln(0).
            let ln_radius = if constant.is_zero() {
                f64::NEG_INFINITY
            } else {
                constant.magnitude().ln_approx() - slope.magnitude().ln_approx()
            };
            parts.push((ln_radius, constant.sign() == slope.sign()));
        } else if let Some(other) = BoundaryMean::of(g) {
            parts.extend_from_slice(other.real_parts());
        }
        Self(parts)
    }

    /// The boundary's angles at the skew `e^{ln_skew}`, each with its
    /// share of the half turn; the shares sum to one.
    ///
    /// On the boundary `a/b = s·cot θ`, so a root's real part `r` lies in
    /// the direction `cot θ = r/s`. The directions part the half turn,
    /// which the forms repeat after, into arcs, and each arc is taken in
    /// two halves, each from its direction to the arc's middle. On a half
    /// of length `Δ` the distance from the direction is `δ = Δ·e^{−t}`,
    /// and the integral over it is `Δ` times the integral of `e^{−t}`
    /// times the integrand over `t` from nought on: Laguerre's weight
    /// again, with an integrand smooth in `t` at the direction and away
    /// from it alike ([`laguerre_rule`]).
    fn angles(&self, ln_skew: f64) -> Vec<(f64, f64)> {
        let mut directions: Vec<f64> = self
            .0
            .iter()
            .map(|&(ln_part, negative)| {
                let cotangent = (ln_part - ln_skew).exp();
                f64::atan2(1.0, if negative { -cotangent } else { cotangent })
            })
            .collect();
        directions.sort_by(f64::total_cmp);
        let first = *directions
            .first()
            .expect("a form of degree one or more has a root");
        let mut angles = Vec::with_capacity(2 * CONFIG.score.e_order * directions.len());
        for (place, &from) in directions.iter().enumerate() {
            let to = directions
                .get(place + 1)
                .copied()
                .unwrap_or(first + std::f64::consts::PI);
            let half = (to - from) / 2.0;
            for &(t, share) in laguerre_rule() {
                let (reach, share) = (half * (-t).exp(), half * share / std::f64::consts::PI);
                angles.push((from + reach, share));
                angles.push((to - reach, share));
            }
        }
        angles
    }
}

/// [`murphy_e`] at a given skew and with the two `α` supplied, over the
/// boundary's angles for the pair's `singular` directions.
pub(super) fn murphy_e_at(
    f: &PolyZ,
    g: &PolyZ,
    yardstick: Yardstick,
    skew: f64,
    alpha_f: f64,
    alpha_g: f64,
    singular: &Singular,
) -> f64 {
    let (rational_table, algebraic_table) = smooth_tables(yardstick);
    let (rational_table, algebraic_table) = (rational_table.table(), algebraic_table.table());
    // In logarithms: area·s overflows a double at skews a `Skew` holds.
    let (ln_area, ln_skew) = (yardstick.area.ln(), skew.ln());
    let ln_a_scale = (ln_area + ln_skew) / 2.0;
    let ln_b_scale = (ln_area - ln_skew) / 2.0;
    let ln_q = yardstick.special_q.ln();
    let (form_f, form_g) = (LogForm::of(f), LogForm::of(g));
    // `a/b` on the boundary is this times `cot θ`: the skew, taken from
    // the scales' logarithms, which are what is finite at any skew.
    let aspect = (ln_a_scale - ln_b_scale).exp();
    // Each side's logarithm on the boundary, once an angle. A form of
    // degree `d` at `(a·e^{−x}, b·e^{−x})` is `e^{−dx}` times its value at
    // `(a, b)`, so a ring inside takes `d·x` off the boundary's logarithm
    // and the form is not evaluated again. Signed values on both sides, so
    // the cancellation and the norm valleys near real roots — the
    // structure `E` exists to count — are present.
    let boundary: Vec<(f64, f64, f64)> = singular
        .angles(ln_skew)
        .into_iter()
        .map(|(theta, share)| {
            let (sin, cos) = theta.sin_cos();
            let a = (ln_a_scale + cos.abs().ln(), cos < 0.0);
            let b = (ln_b_scale + sin.abs().ln(), sin < 0.0);
            let ratio = aspect * cos / sin;
            (
                share,
                form_g.ln_on_boundary(a, b, ratio),
                form_f.ln_on_boundary(a, b, ratio),
            )
        })
        .collect();
    let (degree_f, degree_g) = (form_f.degree(), form_g.degree());
    // The rings' shares sum to one, and the angles', so the sum is the
    // mean.
    let mut total = 0.0;
    for &(x, ring_share) in rings() {
        for &(share, rational, algebraic) in &boundary {
            // `ln max(|F|, 1)`, as a value below one is smooth; a NaN is
            // not raised to zero but passes on, and the tables count it as
            // not smooth.
            let at_least_one = |ln: f64| if ln < 0.0 { 0.0 } else { ln };
            let rational = at_least_one(rational - degree_g * x);
            // The algebraic side less its special `q`: the cofactor the
            // sieve tests.
            let algebraic = at_least_one(algebraic - degree_f * x - ln_q);
            // Each side's acceptance probability at its value, the value
            // shifted by the side's α — the expected logarithm the small
            // primes take off.
            total += ring_share
                * share
                * rational_table.at(rational + alpha_g)
                * algebraic_table.at(algebraic + alpha_f);
        }
    }
    total
}

/// The homogenisation of a polynomial, evaluated in logarithms.
///
/// Each term of `F(a, b) = Σ cᵢ aⁱ b^{d−i}` has a logarithm that is a sum.
/// The largest term is factored out, the rest are added relative to it as
/// signed numbers in `[0, 1]`, and `ln|F|` is the largest term's logarithm
/// plus that of the sum. Cancellation between terms is kept to `f64`
/// precision, and nothing leaves the exponent range at any size.
///
/// On the boundary the same value is had without an exponential
/// ([`Self::ln_on_boundary`]), wherever the ratio of the coordinates is
/// not extreme.
struct LogForm {
    /// `ln|cᵢ|`, or `−∞` for a coefficient that is not there.
    logs: Vec<f64>,
    negative: Vec<bool>,
    /// `cᵢ` over the largest coefficient in magnitude, signed; nought
    /// where the quotient is below the doubles.
    weights: Vec<f64>,
    /// The logarithm of the largest coefficient's magnitude.
    ln_largest: f64,
    /// The least ratio of the coordinates, and by its reciprocal the
    /// greatest, at which [`Self::ln_on_boundary`] sums the form in
    /// doubles: the `d`-th root of the least positive double, so that the
    /// ratio's `d`-th power, which the largest coefficient's term is at
    /// least, is still a double.
    least_ratio: f64,
}

impl LogForm {
    fn of(f: &PolyZ) -> Self {
        let coefficients = f.coefficients();
        let logs: Vec<f64> = coefficients
            .iter()
            .map(|c| {
                if c.is_zero() {
                    f64::NEG_INFINITY
                } else {
                    c.magnitude().ln_approx()
                }
            })
            .collect();
        let negative: Vec<bool> = coefficients
            .iter()
            .map(|c| c.sign() == rump::Sign::Negative)
            .collect();
        let ln_largest = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights = logs
            .iter()
            .zip(&negative)
            .map(|(&log, &negative)| {
                let magnitude = (log - ln_largest).exp();
                if negative {
                    -magnitude
                } else {
                    magnitude
                }
            })
            .collect();
        let degree = (logs.len() - 1).max(1) as f64;
        Self {
            logs,
            negative,
            weights,
            ln_largest,
            least_ratio: f64::MIN_POSITIVE.powf(degree.recip()),
        }
    }

    /// [`Self::ln_at`] at `(a, b)`, to rounding, given the ratio `a/b`
    /// as well, signed: what the boundary has without an exponential.
    ///
    /// With `x = a/b` the form is `b^d·Σ cᵢxⁱ`, and with `y = b/a` it is
    /// `a^d·Σ cᵢy^{d−i}`. Whichever of the two ratios is at most one in
    /// magnitude is taken, and the sum, over the coefficients' quotients
    /// by the largest, is Horner's, of terms at most one. The largest
    /// coefficient's term is at least the ratio's `d`-th power, so from
    /// [`Self::least_ratio`] to its reciprocal the sum's largest term is
    /// a double, and what a coefficient below the doubles would add is
    /// beneath its rounding. Past that, at skews no sieve has, and where
    /// the ratio is not a number, the logarithms are summed.
    fn ln_on_boundary(&self, a: (f64, bool), b: (f64, bool), ratio: f64) -> f64 {
        let magnitude = ratio.abs();
        if magnitude >= self.least_ratio && magnitude <= self.least_ratio.recip() {
            let (sum, ln_power) = if magnitude <= 1.0 {
                let sum = self
                    .weights
                    .iter()
                    .rev()
                    .fold(0.0, |sum, &w| sum * ratio + w);
                (sum, b.0)
            } else {
                let inverse = ratio.recip();
                let sum = self.weights.iter().fold(0.0, |sum, &w| sum * inverse + w);
                (sum, a.0)
            };
            self.degree() * ln_power + self.ln_largest + sum.abs().ln()
        } else {
            self.ln_at(a, b)
        }
    }

    /// The form's degree: by it `F(λa, λb) = λ^d·F(a, b)`.
    fn degree(&self) -> f64 {
        (self.logs.len() - 1) as f64
    }

    /// `ln|F(a, b)|` for `a` and `b` given as `(ln|·|, is negative)`, a
    /// zero coordinate as `−∞`, which weighs nothing in the term it is not
    /// in. The sum is formed in doubles from the terms' logarithms, so
    /// where the terms cancel the result is what their rounding leaves:
    /// `−∞` where the rounded sum is exactly zero, `a − b` at `(1, 1)`, and
    /// the logarithm of the residual otherwise, `(a − 3b)²` at `(3, 1)`
    /// near `e⁻³²`; an exact zero of the integer form is not told from a
    /// small value here. `−∞` also where every term is `−∞`, a zero
    /// coordinate with no constant term for it. The form must be one, a
    /// polynomial of a degree, not the zero polynomial.
    fn ln_at(&self, a: (f64, bool), b: (f64, bool)) -> f64 {
        let d = self.logs.len() - 1;
        let times = |count: usize, log: f64| if count == 0 { 0.0 } else { count as f64 * log };
        let term = |i: usize| self.logs[i] + times(i, a.0) + times(d - i, b.0);
        let largest = (0..=d).map(term).fold(f64::NEG_INFINITY, f64::max);
        if largest == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        let mut relative = 0.0;
        for (i, &sign) in self.negative.iter().enumerate() {
            let negative = sign ^ (a.1 && i % 2 == 1) ^ (b.1 && (d - i) % 2 == 1);
            let magnitude = (term(i) - largest).exp();
            relative += if negative { -magnitude } else { magnitude };
        }
        if relative == 0.0 {
            f64::NEG_INFINITY
        } else {
            largest + relative.abs().ln()
        }
    }
}

/// Murphy's `E′`: [`murphy_e`] at the `E`-optimal skew ([`skew_for_e`]),
/// with the algebraic side's `α` replaced by the distribution of the
/// logarithm of the smooth part.
///
/// David & Zimmermann (*A new ranking function for polynomial selection
/// in the number field sieve*, Contemporary Mathematics 754 (2020),
/// 315–331): the first moment of that logarithm is not enough to rank two
/// polynomials, since the smooth relations come from the distribution's
/// tail and a polynomial whose valuations vary more reaches farther into
/// it; they model the logarithm `Y = Σ_p X_p ln p` of the smooth part as
/// a non-central chi-squared with the mean and variance of their equation
/// (4) and integrate `E` over it. Here that chi-squared is taken as the
/// Poisson mixture of central ones it is — `χ²(k + 2j)` with weight
/// `Poisson(λ/2)(j)`, `k + λ` the mean and `2k + 4λ` the variance —
/// and, where those parameters are not admissible, a gamma with the same
/// mean and variance; the integral is a midpoint sum over the
/// distribution's support. Plain `E` at that skew when the mean or the
/// variance is not positive.
#[must_use]
pub fn murphy_e_prime(f: &PolyZ, g: &PolyZ, yardstick: Yardstick) -> f64 {
    let (alpha_f, variance) = alpha_with_variance(f);
    let alpha_g = alpha(g);
    let Some(boundary) = BoundaryMean::of(f) else {
        return 0.0;
    };
    let singular = Singular::of(&boundary, g);
    let (centre, scale) = boundary.ln_skew_and_scale();
    let (skew, _) = skew_for_e_about(f, g, yardstick, centre, scale, &singular);
    // The mean of Y is Σ ln p/(p−1) − α.
    let offset: f64 = rump::number_theory::primes_below(CONFIG.search.alpha_bound)
        .into_iter()
        .map(|p| (p as f64).ln() / (p as f64 - 1.0))
        .sum();
    let mean = offset - alpha_f;
    if !(variance > 0.0 && mean > 0.0) {
        return murphy_e_at(f, g, yardstick, skew, alpha_f, alpha_g, &singular);
    }
    let density = smooth_part_density(mean, variance);
    let top = mean + 8.0 * variance.sqrt();
    let width = top / CONFIG.score.e_prime_nodes as f64;
    let (mut total, mut weight) = (0.0, 0.0);
    for k in 0..CONFIG.score.e_prime_nodes {
        let y = (k as f64 + 0.5) * width;
        let w = density(y) * width;
        if w <= 0.0 {
            continue;
        }
        total += w * murphy_e_at(f, g, yardstick, skew, offset - y, alpha_g, &singular);
        weight += w;
    }
    if weight > 0.0 {
        total / weight
    } else {
        murphy_e_at(f, g, yardstick, skew, alpha_f, alpha_g, &singular)
    }
}

/// The density of the logarithm of the smooth part: a non-central
/// chi-squared matched to the mean and variance, as the Poisson mixture
/// of central chi-squareds, or a gamma with the same moments where the
/// chi-squared's parameters are not admissible.
fn smooth_part_density(mean: f64, variance: f64) -> impl Fn(f64) -> f64 {
    use entropy::math::ln_gamma;
    // The gamma density itself, computed through its logarithm.
    let gamma_density = |x: f64, shape: f64, scale: f64| -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        ((shape - 1.0) * x.ln() - x / scale - ln_gamma(shape) - shape * scale.ln()).exp()
    };
    let lambda = variance / 2.0 - mean;
    let k = 2.0 * mean - variance / 2.0;
    let admissible = lambda >= 0.0 && k > 0.0;
    let (shape, scale) = (mean * mean / variance, variance / mean);
    move |y: f64| {
        if !admissible {
            gamma_density(y, shape, scale)
        } else if y > 0.0 {
            noncentral_chi_squared_density(y, k, lambda)
        } else {
            0.0
        }
    }
}

/// The density at `y > 0` of the non-central chi-squared of `k > 0`
/// degrees and non-centrality `λ ≥ 0`, the sum over `j` of
/// `Poisson(λ/2)(j) · χ²(k + 2j)(y)`, to the double's resolution.
///
/// Term `j` over term `j − 1` is `(λ/2)(y/2) / (j·(k/2 + j − 1))`, which
/// falls as `j` grows. So the terms rise to one mode and fall from it;
/// above the mode the terms past `j` sum to less than the geometric series
/// of the next ratio `ρ`, `t_j·ρ/(1 − ρ)`, and below it likewise with the
/// inverse ratio, which falls as `j` falls. The sum starts at the mode,
/// whose term is formed through its logarithm so that no factor underflows
/// alone, and goes each way until that bound on all that remains no longer
/// changes it. Where `(λ/2)(y/2)` is zero, at `λ = 0` or below the double's
/// range, every ratio is zero and the first term is the sum: the central
/// chi-squared's density, weighted `e^(−λ/2)`.
fn noncentral_chi_squared_density(y: f64, k: f64, lambda: f64) -> f64 {
    use entropy::math::ln_gamma;
    let (half, x) = (lambda / 2.0, y / 2.0);
    if half * x == 0.0 {
        return ((k / 2.0 - 1.0) * x.ln() - x - half - ln_gamma(k / 2.0) - std::f64::consts::LN_2)
            .exp();
    }
    let ratio = |j: f64| half * x / (j * (k / 2.0 + j - 1.0));
    // The last `j` whose term is no less than the one before it: the
    // positive root of `j·(k/2 + j − 1) = (λ/2)(y/2)`, rounded down.
    let b = k / 2.0 - 1.0;
    let mode = ((-b + (b * b + 4.0 * half * x).sqrt()) / 2.0)
        .floor()
        .max(0.0);
    let ln_poisson = if mode == 0.0 {
        -half
    } else {
        mode * half.ln() - half - ln_gamma(mode + 1.0)
    };
    let shape = k / 2.0 + mode;
    let at_mode =
        (ln_poisson + (shape - 1.0) * x.ln() - x - ln_gamma(shape) - std::f64::consts::LN_2).exp();
    let remains = |total: f64, term: f64, next: f64| {
        !(next < 1.0 && total + term * next / (1.0 - next) == total)
    };
    let mut total = at_mode;
    let (mut term, mut j) = (at_mode, mode);
    loop {
        j += 1.0;
        term *= ratio(j);
        total += term;
        if !remains(total, term, ratio(j + 1.0)) {
            break;
        }
    }
    let (mut term, mut j) = (at_mode, mode);
    while j > 0.0 {
        term /= ratio(j);
        j -= 1.0;
        total += term;
        if j > 0.0 && !remains(total, term, 1.0 / ratio(j)) {
            break;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use rump::BigInt;

    /// The Gauss–Laguerre rule is exact for what it is said to be: its
    /// weights sum to one, and it gives `k!` for the integral of
    /// `tᵏ·e^{−t}` at every `k` below twice its order, at the orders
    /// from one to twelve. Its nodes ascend and are the roots of `L_N`.
    #[test]
    fn the_gauss_laguerre_rule_is_exact_below_twice_its_order() {
        fn held<const N: usize>() {
            let rule = gauss_laguerre::<N>();
            assert!(rule.windows(2).all(|two| two[0].0 < two[1].0));
            for &(t, _) in &rule {
                let scale = (1..=N).map(|k| (t / k as f64).max(1.0)).product::<f64>();
                assert!(laguerre(N, t).abs() < 1e-9 * scale, "L_{N}({t})");
            }
            let mut factorial = 1.0f64;
            for k in 0..2 * N {
                if k > 0 {
                    factorial *= k as f64;
                }
                let sum: f64 = rule.iter().map(|&(t, w)| w * t.powi(k as i32)).sum();
                assert!(
                    (sum / factorial - 1.0).abs() < 1e-9,
                    "order {N}, t^{k}: {sum} against {factorial}"
                );
            }
        }
        held::<1>();
        held::<2>();
        held::<3>();
        held::<4>();
        held::<8>();
        held::<12>();
        assert_eq!(gauss_laguerre::<1>(), [(1.0, 1.0)]);
    }

    /// A pair of the size of a search's, with real roots on both sides
    /// of the boundary's middle, and its yardstick.
    fn sized_pair() -> (PolyZ, PolyZ, Yardstick) {
        let integers = |values: &[i128]| -> PolyZ {
            PolyZ::new(values.iter().map(|&v| BigInt::from_i128(v)).collect())
        };
        let f = integers(&[
            -123_456_789_012_345_678_901_234_567,
            98_765_432_109_876_543_210,
            -5_551_212_345_678,
            424_242_424,
            -1_717,
            60,
        ]);
        let g = integers(&[-987_654_321_098_765_432_109, 1_000_003]);
        (
            f,
            g,
            crate::gnfs::parameters::Parameters::for_digits(100).yardstick(),
        )
    }

    /// `E` written out at one skew: the mean over the points
    /// of the boundary each of `angles` and `rings` gives, the forms
    /// evaluated at every point of every ring as the integral is written.
    fn written_out(
        (f, g, yardstick): (&PolyZ, &PolyZ, Yardstick),
        skew: f64,
        (alpha_f, alpha_g): (f64, f64),
        angles: &[(f64, f64)],
    ) -> f64 {
        let (rational_table, algebraic_table) = smooth_tables(yardstick);
        let (rational_table, algebraic_table) = (rational_table.table(), algebraic_table.table());
        let (form_f, form_g) = (LogForm::of(f), LogForm::of(g));
        let (ln_area, ln_skew) = (yardstick.area.ln(), skew.ln());
        let ln_a_scale = (ln_area + ln_skew) / 2.0;
        let ln_b_scale = (ln_area - ln_skew) / 2.0;
        let ln_q = yardstick.special_q.ln();
        let mut total = 0.0;
        for &(x, ring_share) in rings() {
            for &(theta, share) in angles {
                let (sin, cos) = theta.sin_cos();
                let a = (ln_a_scale + cos.abs().ln() - x, cos < 0.0);
                let b = (ln_b_scale + sin.abs().ln() - x, sin < 0.0);
                let at_least_one = |ln: f64| if ln < 0.0 { 0.0 } else { ln };
                let rational = at_least_one(form_g.ln_at(a, b));
                let algebraic = at_least_one(form_f.ln_at(a, b) - ln_q);
                total += ring_share
                    * share
                    * rational_table.at(rational + alpha_g)
                    * algebraic_table.at(algebraic + alpha_f);
            }
        }
        total
    }

    /// `E` takes each side's logarithm once an angle, on the boundary, and
    /// a ring's share by the form's degree. Written out, with the forms
    /// evaluated at every point of every ring, it is the same to
    /// rounding: at three skews, with and without `α`.
    #[test]
    fn the_rings_are_the_boundary_scaled_by_the_degree() {
        let (f, g, yardstick) = sized_pair();
        let singular = Singular::of(&BoundaryMean::of(&f).expect("roots"), &g);
        for skew in [1.0e2, 3.0e4, 1.0e6] {
            for alphas in [(0.0, 0.0), (-3.1, 0.4)] {
                let angles = singular.angles(f64::ln(skew));
                let direct = written_out((&f, &g, yardstick), skew, alphas, &angles);
                let e = murphy_e_at(&f, &g, yardstick, skew, alphas.0, alphas.1, &singular);
                assert!(direct > 0.0, "skew {skew}: {direct}");
                assert!(
                    (e / direct - 1.0).abs() < 1e-9,
                    "skew {skew}, α {}: {e} against {direct}",
                    alphas.0
                );
            }
        }
    }

    /// A form on the boundary by its ratio is the form by its logarithms:
    /// to a part in 10¹² of the sum's size wherever the ratio is within
    /// the form's range, over a half turn's angles at skews from 10⁻³ to
    /// 10¹² and beyond, and identically where it is not, at skews of
    /// 10⁻³⁰⁰ and 10³⁰⁰ for a form of degree past one and where `b` is
    /// nought, where the logarithms are summed. Each form meets both.
    #[test]
    fn a_form_on_the_boundary_is_summed_by_its_ratio() {
        let (f, g, _) = sized_pair();
        let cubic = PolyZ::from_i64_slice(&[-2, 0, 0, 1]);
        for form in [LogForm::of(&f), LogForm::of(&g), LogForm::of(&cubic)] {
            let (mut by_the_ratio, mut by_the_logarithms) = (0usize, 0usize);
            for ln_skew in [-6.9f64, 0.0, 4.6, 11.5, 27.6, -690.0, 690.0] {
                let (ln_a_scale, ln_b_scale) = (20.0 + ln_skew / 2.0, 20.0 - ln_skew / 2.0);
                let aspect = (ln_a_scale - ln_b_scale).exp();
                for step in 0..=720 {
                    let theta = std::f64::consts::PI * f64::from(step) / 720.0;
                    let (sin, cos) = theta.sin_cos();
                    let a = (ln_a_scale + cos.abs().ln(), cos < 0.0);
                    let b = (ln_b_scale + sin.abs().ln(), sin < 0.0);
                    let ratio = aspect * cos / sin;
                    let by_ratio = form.ln_on_boundary(a, b, ratio);
                    let by_logs = form.ln_at(a, b);
                    let within =
                        ratio.abs() >= form.least_ratio && ratio.abs() <= form.least_ratio.recip();
                    if !within {
                        by_the_logarithms += 1;
                        assert_eq!(by_ratio.to_bits(), by_logs.to_bits(), "θ {theta}");
                        continue;
                    }
                    by_the_ratio += 1;
                    // Both sum terms of the size of the largest: they agree
                    // to rounding on that scale, whatever cancels.
                    let largest = form.ln_largest + form.degree() * a.0.max(b.0);
                    let tolerance = 1e-12 * (largest - by_logs.min(by_ratio)).exp().max(1.0);
                    assert!(
                        (by_ratio - by_logs).abs() <= tolerance,
                        "ln s {ln_skew}, θ {theta}: {by_ratio} against {by_logs}"
                    );
                }
            }
            assert!(by_the_ratio > 3_000 && by_the_logarithms > 0);
        }
    }

    /// The boundary is taken where the norms vanish: `E` over the angles
    /// of the pair's directions is its mean over a quarter of a million
    /// equal angles, to two parts in ten thousand within a factor of five
    /// of the skew of least mean norm, which is where a search works, and
    /// to two in a thousand a thousandfold from it, where the directions
    /// crowd to one end of the half turn and one arc is nearly all of
    /// it. And the angles' shares sum to one.
    #[test]
    fn the_boundary_is_taken_where_the_norms_vanish() {
        let (f, g, yardstick) = sized_pair();
        let boundary = BoundaryMean::of(&f).expect("roots");
        let singular = Singular::of(&boundary, &g);
        let best = boundary.best_ln_skew().exp();
        const EQUAL: usize = 250_000;
        let equal: Vec<(f64, f64)> = (0..EQUAL)
            .map(|k| {
                (
                    std::f64::consts::PI * (k as f64 + 0.5) / EQUAL as f64,
                    1.0 / EQUAL as f64,
                )
            })
            .collect();
        let alphas = (-3.1, 0.4);
        for (factor, within) in [
            (1.0e-3, 2.0e-3),
            (1.0e-2, 2.0e-3),
            (0.2, 2.0e-4),
            (0.5, 2.0e-4),
            (1.0, 2.0e-4),
            (2.0, 2.0e-4),
            (5.0, 2.0e-4),
            (1.0e2, 2.0e-3),
            (1.0e3, 2.0e-3),
        ] {
            let skew = best * factor;
            let angles = singular.angles(f64::ln(skew));
            let shares: f64 = angles.iter().map(|&(_, share)| share).sum();
            assert!((shares - 1.0).abs() < 1e-12, "shares {shares}");
            assert!(angles.iter().all(|&(theta, _)| theta.is_finite()));
            let e = murphy_e_at(&f, &g, yardstick, skew, alphas.0, alphas.1, &singular);
            let converged = written_out((&f, &g, yardstick), skew, alphas, &equal);
            assert!(
                (e / converged - 1.0).abs() < within,
                "at {factor} of the best skew: {e} against {converged}"
            );
        }
    }

    #[test]
    fn a_linear_root_at_zero_keeps_its_singular_direction() {
        let f = PolyZ::from_i64_slice(&[-2, 0, 1]);
        let g = PolyZ::from_i64_slice(&[0, 1]);
        let boundary = BoundaryMean::of(&f).expect("roots");
        let singular = Singular::of(&boundary, &g);
        assert!(singular
            .0
            .iter()
            .any(|&(radius, _)| radius == f64::NEG_INFINITY));
        let angles = singular.angles(0.0);
        assert!(angles
            .iter()
            .all(|&(angle, weight)| angle.is_finite() && weight.is_finite()));
        assert!((angles.iter().map(|&(_, weight)| weight).sum::<f64>() - 1.0).abs() < 1e-12);
    }

    /// With no non-centrality the sum is its first term, the central
    /// chi-squared's density, however few the degrees: at `k = 2⁻⁵⁴` the
    /// mode's formula rounds to the second term, which is zero.
    #[test]
    fn the_density_without_noncentrality_is_the_central_one() {
        let (k, y) = (2.0f64.powi(-54), 1.0);
        let central =
            (-0.5 - entropy::math::ln_gamma(k / 2.0) - (k / 2.0) * std::f64::consts::LN_2).exp();
        for density in [
            noncentral_chi_squared_density(y, k, 0.0),
            smooth_part_density(k, 2.0 * k)(y),
        ] {
            assert!(
                (density / central - 1.0).abs() < 1e-12,
                "{density:e} for {central:e}"
            );
        }
    }

    /// The density against its definition on a fine midpoint sum: it
    /// integrates to one with mean `k + λ` and variance `2k + 4λ`, from no
    /// non-centrality to one whose first Poisson weight, `e⁻²⁵⁰⁰`, is below
    /// every double.
    #[test]
    fn the_density_has_the_moments_of_the_chi_squared_it_names() {
        for (k, lambda) in [(3.0f64, 0.0f64), (2.5, 4.0), (7.0, 30.0), (4.0, 5000.0)] {
            let (mean, variance) = (k + lambda, 2.0 * k + 4.0 * lambda);
            let top = mean + 40.0 * variance.sqrt();
            let nodes = 400_000;
            let width = top / f64::from(nodes);
            let mut moments = [0.0f64; 3];
            for node in 0..nodes {
                let y = (f64::from(node) + 0.5) * width;
                let weight = noncentral_chi_squared_density(y, k, lambda) * width;
                moments[0] += weight;
                moments[1] += weight * y;
                moments[2] += weight * (y - mean) * (y - mean);
            }
            let close = |got: f64, want: f64| (got - want).abs() <= 1e-6 * want;
            assert!(close(moments[0], 1.0), "k {k}, λ {lambda}: {moments:?}");
            assert!(close(moments[1], mean), "k {k}, λ {lambda}: {moments:?}");
            assert!(
                close(moments[2], variance),
                "k {k}, λ {lambda}: {moments:?}"
            );
        }
    }

    /// Where a sum from `j = 0` reaches, the sum from the mode is that sum:
    /// each term through its own logarithm, four hundred of them.
    #[test]
    fn the_sum_from_the_mode_is_the_sum_from_zero() {
        use entropy::math::ln_gamma;
        for (k, lambda) in [(0.5f64, 0.0f64), (3.0, 1.0), (9.0, 14.0), (20.0, 60.0)] {
            for y in [0.01f64, 0.5, 3.0, 11.0, 40.0, 150.0] {
                let (half, x) = (lambda / 2.0, y / 2.0);
                let plain: f64 = (0..400)
                    .map(|j| {
                        let j = f64::from(j);
                        let poisson = if j == 0.0 {
                            -half
                        } else {
                            j * half.ln() - half - ln_gamma(j + 1.0)
                        };
                        let shape = k / 2.0 + j;
                        let chi = (shape - 1.0) * x.ln() - x - ln_gamma(shape);
                        (poisson + chi - std::f64::consts::LN_2).exp()
                    })
                    .sum();
                let got = noncentral_chi_squared_density(y, k, lambda);
                assert!(
                    (got - plain).abs() <= 1e-12 * plain,
                    "k {k}, λ {lambda}, y {y}: {got} against {plain}"
                );
            }
        }
    }
}
