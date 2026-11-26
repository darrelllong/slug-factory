//! The root sieve of Bai, Brent and Thomé. Among the rotations a pair's
//! size allows, it ranks those that give the pair the most roots modulo
//! small primes.

use super::super::config::CONFIG;
use super::super::lattice_geometry::{norm_bits_at_skew, skew_for};
use super::super::polynomial_selection::{self, Yardstick};
use super::size::{l2_form, translate_descent};
use super::MIN_DEGREE;
use rump::polynomial::PolyZ;
use rump::{BigInt, BigUint};

/// The largest `|u|` or `|v|` the root sieve's region search doubles to.
const ROTATION_EXTENT_LIMIT: i64 = 1 << CONFIG.root_sieve.rotation_extent_bits;

/// The bits the size cost's widest exact form product keeps when brought
/// to doubles: enough that the cost cannot overflow one. The cost is
/// `ff + 2u·fx + 2v·fg + u²·xx + 2uv·xg + v²·gg` with `|u|` and `|v|`
/// below `2^E`, `E` = `CONFIG.root_sieve.rotation_extent_bits`, so its terms sum to at
/// most `(1 + |u| + |v|)² < 2^(2E+3)` times the widest form, and a form
/// of these bits keeps that below `2¹⁰²⁴`.
const SIZE_COST_FORM_BITS: usize =
    (f64::MAX_EXP as u32 - 2 * CONFIG.root_sieve.rotation_extent_bits - 3) as usize;

/// One prime's table for the root sieve: `E[v_p]` of `f + (u·x + v)·g`
/// for every rotation class `(u, v)` modulo `p^e`, filled by lifting the
/// roots instead of scoring each class.
///
/// For a residue `x` with `p ∤ g(x)`, the classes at which `x` is a root
/// of `F_{u,v} = f + (u·x + v)·g` modulo `p^k` are the line
/// `v ≡ −f(x)/g(x) − u·x (mod p^k)`: one class per `u`. A simple root —
/// `F'_{u,v}(x) ≢ 0 (mod p)`, a property of the class modulo `p` — lifts
/// uniquely forever and is worth `p/(p² − 1)`, Murphy's expected valuation
/// (*Polynomial selection for the number field sieve integer factorisation
/// algorithm*, PhD thesis, Australian National University, 1999, ch. 3); a
/// multiple root is worth `p/(p^k(p + 1))` at each level `k` it reaches,
/// the lifted valuation of Bai, Brent & Thomé (*Root optimization of
/// polynomials in the number field sieve*, Math. Comp. 84 (2015),
/// 2447–2457), and its lifts modulo
/// `p^{k+1}` are enumerated over the `p` residues above `x` and the `p²`
/// classes above `(u, v)`, up to `p^e`, beyond which the class does not
/// determine them. Where `p | g(x)` the rotation cannot move `F(x)`
/// modulo `p`, so `x` is a root for every class or none. The `p/(p + 1)`
/// carried by both weights is the proportion of affine points among the
/// `p + 1` points of `ℙ¹(𝔽_p)`. The projective root, present when
/// `p | a_d`, is the root `y = 0` of the reversed polynomial, whose
/// rotation terms sit at `y^{d−2}`, `y^{d−1}` and `y^d`; it is simple when
/// the reversed derivative at 0, the coefficient `a_{d−1}` as rotated, is
/// a unit, which at degree three the rotation's `u·g₁` moves class by
/// class; else it lifts the same way. Scoring each class by the full `α`
/// instead would cost a root-finding and a lift per entry.
pub(super) fn root_sieve_table(f: &PolyZ, g: &PolyZ, prime: u64, modulus: u64) -> Vec<f64> {
    let side = modulus as usize;
    let mut values = vec![0.0f64; side * side];
    let d = f.degree().expect("a non-zero algebraic side");
    assert!(
        d >= MIN_DEGREE,
        "the rotation terms overlap the top coefficients below degree three"
    );
    let m_big = BigUint::from_u64(modulus);
    let reduce = |poly: &PolyZ| -> Vec<u64> {
        poly.coefficients()
            .iter()
            .map(|c| c.rem_euclid(&m_big).to_u64().expect("a residue fits"))
            .collect()
    };
    let (fc, gc) = (reduce(f), reduce(g));
    let (g0, g1) = (gc[0], gc.get(1).copied().unwrap_or(0));
    let p = prime as f64;
    let horner = |coefficients: &[u64], x: u64, m: u64| -> u64 {
        coefficients.iter().rev().fold(0u128, |acc, &c| {
            (acc * u128::from(x) + u128::from(c)) % u128::from(m)
        }) as u64
    };
    // F_{u,v}(x) and its reversed form F*_{u,v}(y), modulo m.
    let affine_value = |x: u64, u: u64, v: u64, m: u64| -> u64 {
        let rotation = (u128::from(u) * u128::from(x) + u128::from(v)) % u128::from(m);
        ((u128::from(horner(&fc, x, m)) + rotation * u128::from(horner(&gc, x, m))) % u128::from(m))
            as u64
    };
    let projective_value = |y: u64, u: u64, v: u64, m: u64| -> u64 {
        let mm = u128::from(m);
        // Only the first three coefficients change. Their forward order
        // evaluates the reversed form, without copying the polynomial.
        let rotated = [
            (u128::from(fc[0]) + u128::from(v) * u128::from(g0)) % mm,
            (u128::from(fc[1]) + u128::from(u) * u128::from(g0) + u128::from(v) * u128::from(g1))
                % mm,
            (u128::from(fc[2]) + u128::from(u) * u128::from(g1)) % mm,
        ];
        rotated
            .into_iter()
            .chain(fc[3..].iter().map(|&c| u128::from(c)))
            .fold(0u128, |acc, c| (acc * u128::from(y) + c) % mm) as u64
    };
    // Add `share` to every entry of the class (u, v) modulo p^k.
    let add = |values: &mut [f64], u: u64, v: u64, pk: u64, share: f64| {
        let mut uu = u % pk;
        while uu < modulus {
            let mut vv = v % pk;
            while vv < modulus {
                values[(uu * modulus + vv) as usize] += share;
                vv += pk;
            }
            uu += pk;
        }
    };
    // Multiple roots: level by level, to the table's modulus.
    /// `F_{u,v}(x)` modulo `m`, as `(x, u, v, m)`.
    type Value<'a> = &'a dyn Fn(u64, u64, u64, u64) -> u64;
    /// Add a share to the class `(u, v)` modulo `p^k`, as
    /// `(values, u, v, p^k, share)`.
    type Add<'a> = &'a dyn Fn(&mut [f64], u64, u64, u64, f64);
    struct Lifter<'a> {
        values: &'a mut [f64],
        value: Value<'a>,
        add: Add<'a>,
        prime: u64,
        modulus: u64,
    }
    impl Lifter<'_> {
        /// The root `x` of the class `(u, v)` modulo `k_power = p^k`: its
        /// share at this level, then its lifts one level up.
        fn lift(&mut self, k_power: u64, x: u64, u: u64, v: u64) {
            let p = self.prime as f64;
            (self.add)(self.values, u, v, k_power, p / (k_power as f64 * (p + 1.0)));
            let next_power = k_power * self.prime;
            if next_power > self.modulus {
                return;
            }
            for j in 0..self.prime {
                let x_next = x + j * k_power;
                for du in 0..self.prime {
                    for dv in 0..self.prime {
                        let (u_next, v_next) = (u + du * k_power, v + dv * k_power);
                        if (self.value)(x_next, u_next, v_next, next_power) == 0 {
                            self.lift(next_power, x_next, u_next, v_next);
                        }
                    }
                }
            }
        }
    }
    let simple_share = p / (p * p - 1.0);
    // Affine roots, from the classes modulo p.
    let f_mod_p: Vec<u64> = fc.iter().map(|&c| c % prime).collect();
    let g_mod_p: Vec<u64> = gc.iter().map(|&c| c % prime).collect();
    let derivative = |coefficients: &[u64]| -> Vec<u64> {
        coefficients
            .iter()
            .enumerate()
            .skip(1)
            .map(|(i, &c)| (u128::from(c) * i as u128 % u128::from(prime)) as u64)
            .collect()
    };
    let (f_prime, g_prime) = (derivative(&f_mod_p), derivative(&g_mod_p));
    for x in 0..prime {
        let (fx, gx) = (horner(&f_mod_p, x, prime), horner(&g_mod_p, x, prime));
        let (fpx, gpx) = (horner(&f_prime, x, prime), horner(&g_prime, x, prime));
        // The classes (u, v) modulo p at which x is a root.
        let classes: Vec<(u64, u64)> = if gx != 0 {
            let inverse = rump::modular::mod_inverse_u64(gx, prime).expect("a unit");
            (0..prime)
                .map(|u| {
                    let v = ((u128::from(prime) - u128::from(fx)) % u128::from(prime)
                        * u128::from(inverse)
                        + u128::from(prime) * u128::from(prime)
                        - u128::from(u) * u128::from(x) % u128::from(prime))
                        % u128::from(prime);
                    (u, v as u64)
                })
                .collect()
        } else if fx == 0 {
            (0..prime)
                .flat_map(|u| (0..prime).map(move |v| (u, v)))
                .collect()
        } else {
            Vec::new()
        };
        for (u, v) in classes {
            // F'(x) = f'(x) + u·g(x) + (u·x + v)·g'(x), modulo p.
            let slope = (u128::from(fpx)
                + u128::from(u) * u128::from(gx)
                + (u128::from(u) * u128::from(x) + u128::from(v)) % u128::from(prime)
                    * u128::from(gpx))
                % u128::from(prime);
            if slope != 0 {
                add(&mut values, u, v, prime, simple_share);
            } else {
                Lifter {
                    values: &mut values,
                    value: &affine_value,
                    add: &add,
                    prime,
                    modulus,
                }
                .lift(prime, x, u, v);
            }
        }
    }
    // The projective root, when p divides the leading coefficient: simple
    // in the classes where a_{d−1} as rotated, the reversed form's
    // derivative at 0, is a unit, else lifted as y = 0 of the reversed
    // form. The rotation reaches a_{d−1} at degree three only, by u·g₁.
    if f_mod_p[d] == 0 {
        for u in 0..prime {
            let rotated_top_below = if d == 3 {
                (u128::from(f_mod_p[d - 1]) + u128::from(u) * u128::from(g_mod_p[1]))
                    % u128::from(prime)
            } else {
                u128::from(f_mod_p[d - 1])
            };
            for v in 0..prime {
                if rotated_top_below != 0 {
                    add(&mut values, u, v, prime, simple_share);
                } else {
                    Lifter {
                        values: &mut values,
                        value: &projective_value,
                        add: &add,
                        prime,
                        modulus,
                    }
                    .lift(prime, 0, u, v);
                }
            }
        }
    }
    values
}

pub(super) struct RootSieveTable {
    pub(super) modulus: i64,
    pub(super) weight: f64,
    pub(super) values: Vec<f64>,
    /// A table at the level the sublattice modulus fixes, for the
    /// stage-one score: see the partition below.
    pub(super) low: bool,
}

/// The tables' weighted sum at every point `(u, v)` of the grid
/// `u_start..=u_max × v_start..=v_limit` in steps of `stride`, to
/// `visit`. Each table is read along the row of `u` at residues of
/// `v` that advance with the stride: an add and a wrap per table per
/// point, not a remainder.
fn walk_root_sieve_grid(
    tables: &[&RootSieveTable],
    u_start: i64,
    u_max: i64,
    v_start: i64,
    v_limit: i64,
    stride: i64,
    mut visit: impl FnMut(i64, i64, f64),
) {
    // Per table: the row's base, the residue of `v`, the stride's
    // residue, the modulus.
    let mut rows: Vec<(usize, i64, i64, i64)> = tables
        .iter()
        .map(|t| (0, 0, stride.rem_euclid(t.modulus), t.modulus))
        .collect();
    let mut u = u_start;
    while u <= u_max {
        for (row, residue, _, m) in rows.iter_mut() {
            *row = (u.rem_euclid(*m) * *m) as usize;
            *residue = v_start.rem_euclid(*m);
        }
        let mut v = v_start;
        while v <= v_limit {
            let mut score = 0.0;
            for (table, (row, residue, step, m)) in tables.iter().zip(rows.iter_mut()) {
                score += table.values[*row + *residue as usize] * table.weight;
                let advanced = *residue + *step;
                // Branch-free wrap: the residue stays below the modulus.
                *residue = advanced - (*m & -i64::from(advanced >= *m));
            }
            visit(u, v, score);
            v += stride;
        }
        u += stride;
    }
}

/// `entry` into `best` if it is among the `count` highest seen, which
/// `best` holds in descending order.
fn keep_root_sieve_best(best: &mut Vec<(f64, i64, i64)>, count: usize, entry: (f64, i64, i64)) {
    if best.len() >= count && entry.0 <= best[count - 1].0 {
        return;
    }
    let at = best.partition_point(|kept| kept.0 >= entry.0);
    best.insert(at, entry);
    best.truncate(count);
}

/// A tuple of indices into the four sorted low tables. Scores are finite
/// and nonnegative. Heap tie order is immaterial: selection below visits
/// the whole boundary tie and orders it by the full CRT coordinates.
#[derive(Debug, Clone)]
struct RootSieveNode {
    score: f64,
    index: [usize; 4],
}

impl PartialEq for RootSieveNode {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for RootSieveNode {}

impl PartialOrd for RootSieveNode {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RootSieveNode {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then(self.index.cmp(&other.index))
    }
}

/// Highest stage-one scores, with row-major `(u, v)` order on ties.
pub(super) fn root_sieve_classes(
    tables: &[&RootSieveTable],
    modulus: i64,
    count: usize,
) -> Vec<(f64, i64, i64)> {
    bounded_root_sieve_classes(tables, modulus, count, CONFIG.root_sieve.class_nodes)
        .unwrap_or_else(|| stream_root_sieve_classes(tables, modulus, count))
}

/// The highest stage-one scores among the classes that have a point in
/// the region of extents `u_max` and `v_max` about the origin. A
/// coordinate whose extent spans the modulus has every residue. One that
/// does not has only the integers within its extent, each its own class:
/// a class of any other residue has no point in the region (Bai, Brent &
/// Thomé, section 5.1: the pairs with `u₀` past the bound are discarded,
/// and a line sieve over `v` is what is left). In row-major order on
/// ties.
pub(super) fn root_sieve_classes_meeting(
    tables: &[&RootSieveTable],
    modulus: i64,
    count: usize,
    u_max: i64,
    v_max: i64,
) -> Vec<(f64, i64, i64)> {
    let span = |extent: i64| {
        if 2 * extent + 1 >= modulus {
            (0, modulus - 1)
        } else {
            (-extent, extent)
        }
    };
    let ((u_low, u_high), (v_low, v_high)) = (span(u_max), span(v_max));
    if (u_low, v_low) == (0, 0) {
        return root_sieve_classes(tables, modulus, count);
    }
    let mut best = Vec::with_capacity(count + 1);
    if count > 0 {
        walk_root_sieve_grid(tables, u_low, u_high, v_low, v_high, 1, |u, v, score| {
            keep_root_sieve_best(&mut best, count, (score, u, v));
        });
    }
    best
}

/// The exhaustive selector; also owns inputs outside the shortcut's
/// numerical/shape contract. Streaming needs only the retained leaders.
pub(super) fn stream_root_sieve_classes(
    tables: &[&RootSieveTable],
    modulus: i64,
    count: usize,
) -> Vec<(f64, i64, i64)> {
    if count == 0 {
        return Vec::new();
    }
    let mut best = Vec::with_capacity(count + 1);
    walk_root_sieve_grid(tables, 0, modulus - 1, 0, modulus - 1, 1, |u, v, score| {
        keep_root_sieve_best(&mut best, count, (score, u, v));
    });
    best
}

/// Select from four coprime low tables without visiting the whole CRT grid.
/// For L component entries and at most B admitted tuples, extra element
/// storage is O(L+B+count); selection work is O(B (log(B+1)+count)),
/// including leader insertion, after O(L log L) component sorting.
/// Every allocation is reserved fallibly before enumeration;
/// unstable sorts use no extra allocation. `None` drops all partial state
/// before the caller runs the stream. The returned leaders keep their
/// reserved capacity; container/allocator overhead is not an RSS bound.
pub(super) fn bounded_root_sieve_classes(
    tables: &[&RootSieveTable],
    modulus: i64,
    count: usize,
    budget: usize,
) -> Option<Vec<(f64, i64, i64)>> {
    if count == 0 {
        return Some(Vec::new());
    }
    if tables.len() != 4
        || !(1..=CONFIG.root_sieve.sublattice_modulus).contains(&modulus)
        || budget == 0
    {
        return None;
    }
    let mut product = 1i64;
    for table in tables {
        if !(2..=modulus).contains(&table.modulus)
            || table.values.len() != (table.modulus * table.modulus) as usize
            || !table.weight.is_finite()
            || table.weight < 0.0
        {
            return None;
        }
        product = product.checked_mul(table.modulus)?;
    }
    if product != modulus {
        return None;
    }
    // coefficient[k] is 1 modulo m_k and 0 modulo each other modulus.
    // An absent inverse declines non-coprime tables. With M <= 2520,
    // these products and the four-term coordinate sums fit in i64.
    let mut coefficient = [0i64; 4];
    for (k, table) in tables.iter().enumerate() {
        let part = modulus / table.modulus;
        let inverse = (1..table.modulus).find(|a| a * part % table.modulus == 1)?;
        coefficient[k] = part * inverse;
    }

    let mut components: [Vec<(f64, i64, i64)>; 4] = std::array::from_fn(|_| Vec::new());
    for (table, entries) in tables.iter().zip(&mut components) {
        entries.try_reserve_exact(table.values.len()).ok()?;
        for (i, &value) in table.values.iter().enumerate() {
            let score = value * table.weight;
            if !value.is_finite() || value < 0.0 || !score.is_finite() {
                return None;
            }
            entries.push((score, i as i64 / table.modulus, i as i64 % table.modulus));
        }
        entries
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    }
    let node = |index: [usize; 4]| RootSieveNode {
        // Keep walk_root_sieve_grid's initial zero and addition order.
        score: (0..4).fold(0.0, |sum, k| sum + components[k][index[k]].0),
        index,
    };
    let first = node([0; 4]);
    if !first.score.is_finite() {
        return None;
    }
    let mut heap = std::collections::BinaryHeap::new();
    heap.try_reserve_exact(budget).ok()?;
    let mut best: Vec<(f64, i64, i64)> = Vec::new();
    best.try_reserve_exact(count.checked_add(1)?).ok()?;
    heap.push(first);
    let mut admitted = 1;
    while let Some(next) = heap.peek() {
        // Floating addition is monotone for these finite, nonnegative
        // terms. Every descendant has a score no larger than its parent.
        // Strict inequality is essential: later equal scores may have
        // earlier full (u, v) coordinates than the current last leader.
        if best.len() == count && next.score < best[count - 1].0 {
            break;
        }
        let next = heap.pop().expect("peeked node");
        let u = (0..4)
            .map(|k| components[k][next.index[k]].1 * coefficient[k])
            .sum::<i64>()
            % modulus;
        let v = (0..4)
            .map(|k| components[k][next.index[k]].2 * coefficient[k])
            .sum::<i64>()
            % modulus;
        let entry = (next.score, u, v);
        let at = best.partition_point(|kept| {
            kept.0 > entry.0 || (kept.0 == entry.0 && (kept.1, kept.2) < (u, v))
        });
        best.insert(at, entry);
        best.truncate(count);

        // Unique parent: decrement the rightmost nonzero coordinate.
        // Hence a node's children increment that coordinate or one to
        // its right (all four at zero). Every tuple is reached once;
        // there is no visited set. Count total admissions, not heap size,
        // to bound work even on a flat score plateau.
        let rightmost = next.index.iter().rposition(|&i| i != 0).unwrap_or(0);
        for k in rightmost..4 {
            let mut index = next.index;
            index[k] += 1;
            if index[k] == components[k].len() {
                continue;
            }
            if admitted == budget {
                return None;
            }
            heap.push(node(index));
            admitted += 1;
        }
    }
    Some(best)
}

/// The root sieve of Bai, Brent & Thomé (*Root optimization of polynomials
/// in the number field sieve*, Math. Comp. 84 (2015), 2447–2457), over the
/// rotations `f + (u·x + v)·g`.
///
/// The share of `α` a prime `p` gives a rotation depends only on the
/// rotation's class modulo `p^e` for the level `e` the valuation is
/// followed to, so it is tabulated once per prime over all `(u, v)`
/// classes modulo `p^e` and read back per grid point. Two stages, as in
/// the paper: the small prime powers that make up
/// `CONFIG.root_sieve.sublattice_modulus` score every class modulo that
/// modulus, and the best classes that meet the region become the
/// sublattices ([`root_sieve_classes_meeting`]); the remaining
/// primes below `CONFIG.root_sieve.table_modulus` score the grid points
/// inside those sublattices, over a region whose extent the size allows
/// (`CONFIG.root_sieve.size_tolerance_nats`). The leaders are then re-scored
/// exactly — size and the full `α` — and the best rotation is kept.
///
/// Unlike the paper, stage two reads a table per prime per point rather
/// than striding through `v` for each `(p, root, u)`: at the regions the
/// size tolerance allows this fits the point budget and is simpler.
/// Rotations of degree above one are not searched.
#[must_use]
pub fn root_optimize(f: &PolyZ, g: &PolyZ, yardstick: Yardstick) -> (PolyZ, PolyZ) {
    let rotated = |f: &PolyZ, u: i64, v: i64| -> PolyZ {
        let rotation = PolyZ::new(vec![BigInt::from_i64(v), BigInt::from_i64(u)]).mul(g);
        f.add(&rotation)
    };
    // The region: the largest |u| and |v| whose rotation alone stays within
    // the size tolerance, by doubling then bisection on the size objective.
    let Some(skew) = skew_for(f) else {
        return (f.clone(), g.clone());
    };
    let base_size = norm_bits_at_skew(f, skew) * std::f64::consts::LN_2;
    let within = |u: i64, v: i64| -> bool {
        let candidate = rotated(f, u, v);
        candidate.degree() == f.degree()
            && norm_bits_at_skew(&candidate, skew) * std::f64::consts::LN_2 - base_size
                <= CONFIG.root_sieve.size_tolerance_nats
    };
    let extent = |probe: &dyn Fn(i64) -> bool| -> i64 {
        let mut high = 1i64;
        while high < ROTATION_EXTENT_LIMIT && probe(high) {
            high *= 2;
        }
        let mut low = high / 2;
        while high - low > 1 {
            let mid = low + (high - low) / 2;
            if probe(mid) {
                low = mid;
            } else {
                high = mid;
            }
        }
        low
    };
    let u_max = extent(&|u| within(u, 0) && within(-u, 0)).max(1);
    let v_max = extent(&|v| within(0, v) && within(0, -v)).max(1);

    // Tables: for each prime below the bound, the exact expected valuation
    // of the rotation at each class (u mod p^e, v mod p^e).
    let primes = rump::number_theory::primes_below(CONFIG.root_sieve.table_modulus);
    // Each prime's table at the largest power within the table modulus,
    // and, for the primes dividing the sublattice modulus, a second table
    // at the power that divides it. A stage-one class `(u, v) mod 2520`
    // fixes residues modulo 8, 9, 5 and 7 and nothing above, so its score
    // must come from the low tables, which every representative shares;
    // the scan within a sublattice reads the full tables.
    let full_modulus = |p: u64| {
        let mut modulus = p;
        while modulus * p <= CONFIG.root_sieve.table_modulus {
            modulus *= p;
        }
        modulus
    };
    let low_modulus = |p: u64| {
        let mut modulus = p;
        while (CONFIG.root_sieve.sublattice_modulus as u64).is_multiple_of(modulus * p) {
            modulus *= p;
        }
        modulus
    };
    let mut tables: Vec<RootSieveTable> = Vec::new();
    for &p in &primes {
        let full = full_modulus(p);
        tables.push(RootSieveTable {
            modulus: full as i64,
            weight: (p as f64).ln(),
            values: root_sieve_table(f, g, p, full),
            low: false,
        });
        if (CONFIG.root_sieve.sublattice_modulus as u64).is_multiple_of(p) {
            // The mean of the full table over the class's refinements:
            // what a sublattice's points read on average. A table built
            // at the lower level is not used: its tail estimate is not
            // that mean.
            let low = low_modulus(p);
            let full_values = &tables.last().expect("just pushed").values;
            let ratio = (full / low) as i64;
            let (low_i, full_i) = (low as i64, full as i64);
            let mut values = vec![0.0f64; (low * low) as usize];
            for u in 0..low_i {
                for v in 0..low_i {
                    let mut total = 0.0;
                    for k in 0..ratio {
                        for l in 0..ratio {
                            total +=
                                full_values[((u + k * low_i) * full_i + (v + l * low_i)) as usize];
                        }
                    }
                    values[(u * low_i + v) as usize] = total / (ratio * ratio) as f64;
                }
            }
            tables.push(RootSieveTable {
                modulus: low as i64,
                weight: (p as f64).ln(),
                values,
                low: true,
            });
        }
    }
    // The size cost of a rotation, in the same nats as the root gain:
    // half the log of the ratio of the rotated polynomial's L² norm under
    // the form to the original's. The norm is a quadratic in (u, v) —
    // six form products, taken exactly and brought to doubles by a
    // common shift — so each grid point pays a few flops for it. Leaders
    // are ranked by root gain less this.
    let size_cost = {
        let d = f.degree().unwrap_or(0);
        let form = l2_form(d, skew);
        let padded = |poly: &PolyZ| -> Vec<BigInt> {
            let mut c = poly.coefficients().to_vec();
            c.resize(d + 1, BigInt::zero());
            c
        };
        let f_c = padded(f);
        let g_c = padded(g);
        let xg_c = padded(&PolyZ::new(vec![BigInt::zero(), BigInt::one()]).mul(g));
        let product = |a: &[BigInt], b: &[BigInt]| -> BigInt {
            let mut total = BigInt::zero();
            for (i, x) in a.iter().enumerate() {
                if x.is_zero() {
                    continue;
                }
                for (j, y) in b.iter().enumerate() {
                    if !form[i][j].is_zero() && !y.is_zero() {
                        total = total.add(&x.mul(y).mul(&form[i][j]));
                    }
                }
            }
            total
        };
        let exact = [
            product(&f_c, &f_c),
            product(&f_c, &xg_c),
            product(&f_c, &g_c),
            product(&xg_c, &xg_c),
            product(&xg_c, &g_c),
            product(&g_c, &g_c),
        ];
        let widest = exact
            .iter()
            .map(|x| x.magnitude().bits())
            .max()
            .unwrap_or(0);
        let shift = widest.saturating_sub(SIZE_COST_FORM_BITS);
        let to_double = |x: &BigInt| {
            let mut magnitude = x.magnitude().clone();
            magnitude.shr_bits(shift);
            let value = magnitude.to_f64_lossy();
            if x.sign() == rump::Sign::Negative {
                -value
            } else {
                value
            }
        };
        let [ff, fx, fg, xx, xg, gg] = [
            to_double(&exact[0]),
            to_double(&exact[1]),
            to_double(&exact[2]),
            to_double(&exact[3]),
            to_double(&exact[4]),
            to_double(&exact[5]),
        ];
        move |u: i64, v: i64| -> f64 {
            let (u, v) = (u as f64, v as f64);
            let q = ff + 2.0 * u * fx + 2.0 * v * fg + u * u * xx + 2.0 * u * v * xg + v * v * gg;
            if q > 0.0 && ff > 0.0 {
                0.5 * (q / ff).ln()
            } else {
                f64::INFINITY
            }
        }
    };
    let stage_one: Vec<&RootSieveTable> = tables.iter().filter(|t| t.low).collect();
    debug_assert!(stage_one
        .iter()
        .all(|t| CONFIG.root_sieve.sublattice_modulus % t.modulus == 0));

    // A region within the point budget is scanned whole, every point
    // scored by every table. A larger one is scanned on sublattices, and
    // per sublattice it is narrowed to the point budget, in `u` where its
    // span alone passes it, then in `v`, so that the points visited are
    // within the budget whatever the extents.
    let m = CONFIG.root_sieve.sublattice_modulus;
    let whole_region = (2 * u_max as u128 + 1) * (2 * v_max as u128 + 1)
        <= u128::from(CONFIG.root_sieve.point_budget);
    let stride = if whole_region { 1 } else { m };
    let count = if whole_region {
        1
    } else {
        CONFIG.root_sieve.sublattices
    };
    let points_per_sublattice = (CONFIG.root_sieve.point_budget / count as u64).max(1);
    let u_limit = u_max.min(stride * ((points_per_sublattice as i64 - 1) / 2));
    let u_span = (2 * u_limit / stride + 1) as u64;
    let v_span = (points_per_sublattice / u_span).max(1);
    let v_limit = v_max.min(stride * ((v_span as i64 - 1) / 2));
    let u_max = u_limit;

    // Stage one: the classes modulo the sublattice modulus that have a
    // point in the region as narrowed, scored by the small prime powers;
    // the best are the sublattices.
    let sublattices: Vec<(i64, i64)> = if whole_region {
        vec![(0, 0)]
    } else {
        root_sieve_classes_meeting(&stage_one, m, count, u_max, v_limit)
            .iter()
            .map(|&(_, u0, v0)| (u0, v0))
            .collect()
    };

    // Stage two: the grid points of each sublattice within the region,
    // scored by every table.
    let mut leaders: Vec<(f64, i64, i64)> = Vec::new();
    let all_tables: Vec<&RootSieveTable> = tables.iter().filter(|t| !t.low).collect();
    for &(u0, v0) in &sublattices {
        let u_start = if whole_region {
            -u_max
        } else {
            -u_max + (u0 - (-u_max)).rem_euclid(m)
        };
        let v_start = if whole_region {
            -v_limit
        } else {
            -v_limit + (v0 - (-v_limit)).rem_euclid(m)
        };
        walk_root_sieve_grid(
            &all_tables,
            u_start,
            u_max,
            v_start,
            v_limit,
            stride,
            |u, v, roots| {
                keep_root_sieve_best(
                    &mut leaders,
                    CONFIG.root_sieve.leaders,
                    (roots - size_cost(u, v), u, v),
                );
            },
        );
    }

    // Exact re-scoring of the leaders by `E`, against the unrotated
    // polynomial. The best by `E` as rotated take a translation descent to
    // recover size — `α` is invariant under translation — and are scored
    // after it. The rational side moves with the translation, so the
    // winner carries its own `g`.
    let mut winner = (
        polynomial_selection::murphy_e(f, g, yardstick),
        f.clone(),
        g.clone(),
    );
    let mut scored: Vec<(f64, i64, i64)> = leaders
        .iter()
        .filter_map(|&(_, u, v)| {
            let candidate = rotated(f, u, v);
            (candidate.degree() == f.degree()).then(|| {
                (
                    polynomial_selection::murphy_e(&candidate, g, yardstick),
                    u,
                    v,
                )
            })
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    // Each leader competes as rotated and as descended, so a descent that
    // worsens the final score cannot lose the best observed rotation; the
    // winner is the best candidate seen, not shown to be a maximum of
    // anything.
    for &(e_rotated, u, v) in scored.iter().take(CONFIG.root_sieve.descents) {
        let candidate = rotated(f, u, v);
        if e_rotated > winner.0 {
            winner = (e_rotated, candidate.clone(), g.clone());
        }
        let (candidate, candidate_g) = translate_descent(
            &candidate,
            g,
            CONFIG.root_sieve.translation_step,
            &|f, g| -polynomial_selection::murphy_e_size_only(f, g, yardstick),
        );
        let e = polynomial_selection::murphy_e(&candidate, &candidate_g, yardstick);
        if e > winner.0 {
            winner = (e, candidate, candidate_g);
        }
    }
    (winner.1, winner.2)
}
