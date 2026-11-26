//! How many relations a configuration needs, from the sample's own mix
//! of large primes.
//!
//! A relation that carries a large prime is a row of the matrix only
//! once that prime is shared: the singleton filter removes every
//! relation whose large prime appears nowhere else, and a shared prime
//! is a column of its own. So the relations a run needs depend on how
//! many carry large primes, on how wide the windows those primes fall in
//! are, and on the birthday arithmetic of their meeting — the count of
//! Lenstra & Manasse, *Factoring with two large primes*, Math. Comp. 63
//! (1994), 785–798, §3, where the expected number of matched partial
//! relations is worked out from the distribution of large primes. A fixed
//! share of the window's primes as columns is not used: the true share
//! varies by nearly tenfold across bases and misranks configurations.
//!
//! The model. On a side with window `[B, C]` — base bound to cap — a
//! large prime lands on `p` with probability `1/(p·Λ)`, `Λ = Σ 1/p` over
//! the window (the primes that divide a random norm are distributed as
//! `1/p`; `Λ ≈ ln(ln C / ln B)` by Mertens). Among `R` relations the
//! sample's mix says what fraction carry `k` large primes on each side,
//! so the number landing on `p` is Poisson with mean `λ_p = R·k̄/(p·Λ)`,
//! `k̄` the mean count per relation. A relation's prime at `p` is shared
//! with probability `1 − e^{−λ_p}`; averaged over `p` that is `μ`, and a
//! relation with `k_r` rational and `k_a` algebraic large primes survives
//! the filter with probability `μ_r^{k_r}·μ_a^{k_a}`. The primes shared
//! at all — `n_p ≥ 2`, probability `1 − e^{−λ_p}(1 + λ_p)` — are the
//! columns the survivors must cover, with the base's and the special
//! `q`'s (one a lattice, `R` over the yield per `q`). The need is the
//! least `R` whose survivors exceed those columns by the margin.
//!
//! What it leaves out: the filter's cascade (a removed relation can make
//! another's prime a singleton), the two primes of one relation being
//! correlated, and the sieve's finding large primes at a rate that is
//! not exactly `1/p`. It is a model; its inputs are measured.

use super::config::CONFIG;
use super::relation::Relation;

/// A side's large-prime window: the base bound and the cap, as `f64`.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    /// The smoothness bound the base ends at.
    pub bound: f64,
    /// The largest prime a leftover may be; at or below the bound, no
    /// window.
    pub cap: f64,
}

/// The mix of large primes in a sample: the fraction of relations with
/// `k_r` rational and `k_a` algebraic large primes, `k ≤ 2`.
#[derive(Clone, Copy, Debug)]
pub struct Mix {
    share: [[f64; 3]; 3],
}

/// A relation the model does not hold: more than two large primes to an
/// odd power on a side, which confirmation never admits and an import
/// under smaller bases can carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsupported {
    /// Its rational large primes to an odd power.
    pub rational: usize,
    /// Its algebraic ones.
    pub algebraic: usize,
}

impl Mix {
    /// The mix of a sample, a sample of nothing being all smooth, or the
    /// first relation of it the model does not hold, declined rather than
    /// counted as two.
    ///
    /// # Errors
    ///
    /// A relation with more than two large primes to an odd power on a side.
    pub fn of(relations: &[Relation]) -> Result<Self, Unsupported> {
        let mut count = [[0usize; 3]; 3];
        for relation in relations {
            // Parity, as the matrix sees it: a leftover carried twice is a
            // square and no large prime.
            let rational = relation.odd_large_rationals().len();
            let algebraic = relation.odd_large_algebraics().len();
            if rational > 2 || algebraic > 2 {
                return Err(Unsupported {
                    rational,
                    algebraic,
                });
            }
            count[rational][algebraic] += 1;
        }
        let total = relations.len().max(1) as f64;
        let mut share = [[0.0f64; 3]; 3];
        for (r, row) in count.iter().enumerate() {
            for (a, &n) in row.iter().enumerate() {
                share[r][a] = n as f64 / total;
            }
        }
        if relations.is_empty() {
            share[0][0] = 1.0;
        }
        Ok(Self { share })
    }

    /// The mean count of large primes per relation on a side: rational
    /// for `0`, algebraic for `1`.
    fn mean(&self, side: usize) -> f64 {
        let mut total = 0.0;
        for (r, row) in self.share.iter().enumerate() {
            for (a, &s) in row.iter().enumerate() {
                total += s * [r, a][side] as f64;
            }
        }
        total
    }

    /// The fraction of relations that survive when a side's primes are
    /// shared with probability `shared[side]`.
    fn survival(&self, shared: [f64; 2]) -> f64 {
        let mut survivors = 0.0;
        for (r, row) in self.share.iter().enumerate() {
            for (a, &s) in row.iter().enumerate() {
                survivors += s * shared[0].powi(r as i32) * shared[1].powi(a as i32);
            }
        }
        survivors
    }
}

/// What the singleton filter is forecast to leave of `relations`: the
/// rows that survive it, and the columns beyond the base among them that
/// are large primes (the special `q`'s columns are the caller's).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Forecast {
    /// Rows forecast to survive.
    pub rows: f64,
    /// Large-prime columns forecast among them.
    pub columns: f64,
}

/// The forecast at `relations`, with the sides' large primes distributed as
/// `frequencies` say where given and by the `1/p` law otherwise.
#[must_use]
fn forecast(
    relations: f64,
    windows: [Window; 2],
    mix: &Mix,
    frequencies: Option<&[Frequencies; 2]>,
) -> Forecast {
    let sides = [0, 1].map(|t| {
        side(
            windows[t],
            relations * mix.mean(t),
            frequencies.map(|f| &f[t]),
        )
    });
    Forecast {
        rows: relations * mix.survival([sides[0].0, sides[1].0]),
        columns: sides[0].1 + sides[1].1,
    }
}

/// Where a side's large primes fall across its window, measured: the
/// fraction of a sample's incidences in each of the `CONFIG.need.nodes` bins of
/// `ln p`. The model's `1/p` law is what a random norm's prime divisors
/// obey; the primes of the norms the sieve *accepts* need not. Read from a
/// harvest, these stand in for the law.
#[derive(Clone, Copy, Debug)]
pub struct Frequencies {
    mass: [f64; CONFIG.need.nodes],
}

impl Frequencies {
    /// The frequencies of `primes` over `window`, the bound and the cap
    /// both inclusive: the base holds the primes strictly below the bound,
    /// so a leftover's prime is at or past it, and confirmation admits one
    /// up to the cap. Primes outside the window are not counted, and an
    /// empty sample is the `1/p` law.
    #[must_use]
    pub fn of(primes: impl IntoIterator<Item = u64>, window: Window) -> Self {
        let (lo, hi) = (window.bound.max(2.0).ln(), window.cap.ln());
        let mut mass = [0.0f64; CONFIG.need.nodes];
        let mut total = 0.0;
        if hi > lo {
            let step = (hi - lo) / CONFIG.need.nodes as f64;
            for prime in primes {
                let t = (prime as f64).ln();
                if t < lo || t > hi {
                    continue;
                }
                let node = (((t - lo) / step) as usize).min(CONFIG.need.nodes - 1);
                mass[node] += 1.0;
                total += 1.0;
            }
        }
        if total == 0.0 {
            return Self::law(window);
        }
        for m in &mut mass {
            *m /= total;
        }
        Self { mass }
    }

    /// The `1/p` law over the window: mass `dt/(t·Λ)` at `t = ln p`.
    fn law(window: Window) -> Self {
        let (lo, hi) = (window.bound.max(2.0).ln(), window.cap.ln());
        let mut mass = [0.0f64; CONFIG.need.nodes];
        if hi > lo {
            let lambda_total = (hi / lo).ln();
            let step = (hi - lo) / CONFIG.need.nodes as f64;
            for (node, m) in mass.iter_mut().enumerate() {
                let t = lo + (node as f64 + 0.5) * step;
                *m = step / (t * lambda_total);
            }
        }
        Self { mass }
    }
}

/// A side's share of the arithmetic at `slots` incidences: the probability
/// an incidence there is shared, and the expected primes that are columns,
/// those carried twice: for a prime carried `N ~ Poisson(λ)` times,
/// `P(N ≥ 2) = 1 − e^{−λ} − λ·e^{−λ}`. Under `frequencies` where given,
/// else the `1/p` law.
fn side(window: Window, slots: f64, frequencies: Option<&Frequencies>) -> (f64, f64) {
    let (lo, hi) = (window.bound.max(2.0).ln(), window.cap.ln());
    if hi <= lo || slots <= 0.0 {
        return (0.0, 0.0);
    }
    let law;
    let mass = match frequencies {
        Some(frequencies) => &frequencies.mass,
        None => {
            law = Frequencies::law(window);
            &law.mass
        }
    };
    let step = (hi - lo) / CONFIG.need.nodes as f64;
    let (mut shared, mut columns) = (0.0, 0.0);
    for (node, &mass) in mass.iter().enumerate() {
        let t = lo + (node as f64 + 0.5) * step;
        // The primes of the bin, by the density 1/ln p = 1/t over p = e^t,
        // sharing the bin's mass alike: each lands λ_p = slots·mass/primes.
        let primes = t.exp() * step / t;
        let lambda = slots * mass / primes;
        let matched = -(-lambda).exp_m1();
        shared += matched * mass;
        columns += (matched - lambda * (-lambda).exp()) * primes;
    }
    (shared, columns)
}

/// What a run is forecast to need: the relations, and the columns their
/// survivors must cover, the bases', the shared large primes' and the
/// special `q`'s, which is the matrix filtering starts from. Both infinite
/// ([`Need::NONE`]) when no count of relations covers its own columns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Need {
    pub relations: f64,
    pub columns: f64,
}

impl Need {
    /// No finite need, whatever the reason ([`need`] has three): the planner
    /// reads an infinite count as a parameter choice with no run behind it.
    pub const NONE: Self = Self {
        relations: f64::INFINITY,
        columns: f64::INFINITY,
    };
}

/// What the need is asked for: the matrix's fixed demand and the sample
/// the forecast models, each in its units.
#[derive(Clone, Copy)]
pub struct Demand<'a> {
    /// Columns the bases fix: the primes and ideals below the bounds, the
    /// characters, a count.
    pub columns: f64,
    /// Rows wanted past the columns, a count: the over-determination.
    pub extra: f64,
    /// The leftover windows a side, rational then algebraic, in primes.
    pub windows: [Window; 2],
    /// The sample's mix of large primes, shares summing to one.
    pub mix: &'a Mix,
    /// Relations a special `q`, a positive finite rate.
    pub relations_per_q: f64,
    /// Lattices whose `q` lies in the base, which cost no column, a count.
    pub in_base_lattices: f64,
    /// Measured frequencies in place of the `1/p` law, where given.
    pub frequencies: Option<&'a [Frequencies; 2]>,
}

/// The least number of relations whose survivors of the singleton filter
/// cover the columns by `extra`: `columns` of the bases, the shared large
/// primes, and one for each special `q` above the base. Lattices come at
/// `relations_per_q`; the first `in_base_lattices` carry no special-`q`
/// column. `frequencies`, where given, replace the `1/p` law. The planner uses
/// one pass with measured frequencies.
///
/// [`Need::NONE`] where there is none: no yield, no bracket, or no number.
#[must_use]
pub fn need(demand: &Demand<'_>) -> Need {
    let &Demand {
        columns,
        extra,
        windows,
        mix,
        relations_per_q,
        in_base_lattices,
        frequencies,
    } = demand;
    // The yield a `q` is not a positive number: no lattice count follows
    // from it, and no yield of one is put in its place.
    if !(relations_per_q > 0.0 && relations_per_q.is_finite()) {
        return Need::NONE;
    }
    // The rows and the columns they must cover, of one forecast.
    let sides = |relations: f64| -> (f64, f64) {
        let Forecast {
            rows,
            columns: shared,
        } = forecast(relations, windows, mix, frequencies);
        let special = (relations / relations_per_q - in_base_lattices).max(0.0);
        (rows, columns + extra + shared + special)
    };
    let surplus = |relations: f64| -> f64 {
        let (rows, covered) = sides(relations);
        rows - covered
    };
    // Bisection for the root of the surplus, which rises from negative
    // at few relations: linear in R against columns that grow slower.
    //
    // The bracket's upper end doubles until it covers, and no further than
    // a double can tell: once the fixed columns are under the spacing of
    // doubles at `high`, rows less columns no longer holds them, and a
    // surplus of zero there is the rounding and not a root.
    let fixed = (columns + extra).max(1.0);
    let (mut low, mut high) = (0.0f64, fixed);
    while surplus(high) < 0.0 {
        low = high;
        high *= 2.0;
        // The surplus is not positive anywhere the bracket reaches: every
        // relation costs the columns it brings, as a sample of one relation
        // a special `q` above the base does, and the fixed columns never
        // gain.
        if high * f64::EPSILON >= fixed {
            return Need::NONE;
        }
    }
    // A surplus that is not a number covers nothing.
    if surplus(high).is_nan() {
        return Need::NONE;
    }
    // Stop when no double lies between the endpoints. Every other
    // midpoint strictly shrinks the bracket; adding the endpoints before
    // halving could overflow even when both and their midpoint are finite.
    loop {
        let mid = low.midpoint(high);
        if mid == low || mid == high {
            break;
        }
        if surplus(mid) >= 0.0 {
            high = mid;
        } else {
            low = mid;
        }
    }
    Need {
        relations: high,
        columns: sides(high).1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A relation carrying each leftover twice is a square on both sides and
    /// counts as smooth.
    #[test]
    fn a_square_leftover_is_no_large_prime_in_the_mix() {
        use crate::gnfs::factor_bases::AlgebraicPrime;
        let ideal = AlgebraicPrime {
            prime: 103,
            root: 5,
        };
        let square = Relation {
            a: 1,
            b: 1,
            rational_negative: false,
            norm_negative: false,
            rational: vec![],
            algebraic: vec![],
            large_rationals: vec![101, 101],
            large_algebraics: vec![ideal, ideal],
            special_q: None,
        };
        let mix = Mix::of(&[square]).expect("two a side at most");
        assert!((mix.share[0][0] - 1.0).abs() < f64::EPSILON);
        // Three to an odd power on a side is outside the model and is
        // declined, not counted as two.
        let three = Relation {
            a: 1,
            b: 1,
            rational_negative: false,
            norm_negative: false,
            rational: vec![],
            algebraic: vec![],
            large_rationals: vec![3, 5, 7],
            large_algebraics: vec![],
            special_q: None,
        };
        assert_eq!(
            Mix::of(&[three]).map(|_| ()),
            Err(Unsupported {
                rational: 3,
                algebraic: 0
            })
        );
    }

    #[test]
    fn in_base_lattices_cost_no_column() {
        let charged = need(&Demand {
            columns: 50_000.0,
            extra: 500.0,
            windows: WINDOWS,
            mix: &smooth(),
            relations_per_q: 50.0,
            in_base_lattices: 0.0,
            frequencies: None,
        })
        .relations;
        let partly = need(&Demand {
            columns: 50_000.0,
            extra: 500.0,
            windows: WINDOWS,
            mix: &smooth(),
            relations_per_q: 50.0,
            in_base_lattices: 500.0,
            frequencies: None,
        })
        .relations;
        let free = need(&Demand {
            columns: 50_000.0,
            extra: 500.0,
            windows: WINDOWS,
            mix: &smooth(),
            relations_per_q: 50.0,
            in_base_lattices: f64::INFINITY,
            frequencies: None,
        })
        .relations;
        assert!(
            free < partly && partly < charged,
            "{free}, {partly}, {charged}"
        );
        // All smooth and nothing charged for q: the columns plus the extra.
        assert!((free - 50_500.0).abs() < 1.0, "{free}");
    }

    fn smooth() -> Mix {
        let mut share = [[0.0; 3]; 3];
        share[0][0] = 1.0;
        Mix { share }
    }

    fn mixed(one_rational: f64, one_algebraic: f64, both: f64) -> Mix {
        let mut share = [[0.0; 3]; 3];
        share[1][0] = one_rational;
        share[0][1] = one_algebraic;
        share[1][1] = both;
        share[0][0] = 1.0 - one_rational - one_algebraic - both;
        Mix { share }
    }

    const WINDOWS: [Window; 2] = [
        Window {
            bound: 350_000.0,
            cap: 1_050_000.0,
        },
        Window {
            bound: 250_000.0,
            cap: 2_000_000.0,
        },
    ];

    /// All smooth: the need is the columns, the margin, and a column per
    /// special q, and nothing for the windows.
    #[test]
    fn a_smooth_sample_needs_the_columns_and_the_special_qs() {
        let need = need(&Demand {
            columns: 50_000.0,
            extra: 500.0,
            windows: WINDOWS,
            mix: &smooth(),
            relations_per_q: 50.0,
            in_base_lattices: 0.0,
            frequencies: None,
        })
        .relations;
        // R = 50 500 + R/50  →  R = 50 500 · 50/49.
        let expected = 50_500.0 * 50.0 / 49.0;
        assert!((need - expected).abs() < 2.0, "{need} against {expected}");
    }

    /// One relation a special `q` above the base: `R ≥ 11 + R` has no
    /// solution, and the need says so.
    #[test]
    fn a_relation_a_special_q_has_no_finite_need() {
        let none = need(&Demand {
            columns: 10.0,
            extra: 1.0,
            windows: WINDOWS,
            mix: &smooth(),
            relations_per_q: 1.0,
            in_base_lattices: 0.0,
            frequencies: None,
        });
        assert_eq!(none, Need::NONE);
        // The same sample with its first lattices inside the base is still
        // a column a relation past them.
        let none = need(&Demand {
            columns: 10.0,
            extra: 1.0,
            windows: WINDOWS,
            mix: &smooth(),
            relations_per_q: 1.0,
            in_base_lattices: 5.0,
            frequencies: None,
        });
        assert_eq!(none, Need::NONE);
    }

    /// Just over a relation a special `q`, the need is finite, large, and
    /// the root of its own equation: `R = c + R/y` at `R = c·y/(y − 1)`.
    #[test]
    fn a_need_near_the_boundary_is_finite_and_exact() {
        for yield_per_q in [1.001, 1.01, 1.5, 2.0] {
            let found = need(&Demand {
                columns: 50_000.0,
                extra: 500.0,
                windows: WINDOWS,
                mix: &smooth(),
                relations_per_q: yield_per_q,
                in_base_lattices: 0.0,
                frequencies: None,
            });
            let expected = 50_500.0 * yield_per_q / (yield_per_q - 1.0);
            assert!(
                (found.relations - expected).abs() <= 1e-9 * expected,
                "{} against {expected} at {yield_per_q} a q",
                found.relations
            );
            // The columns returned are the ones the relations cover.
            assert!((found.columns - found.relations).abs() <= 1e-9 * expected);
        }
    }

    /// The returned upper endpoint covers; the adjacent value below does
    /// not. Include a bracket whose endpoint sum would overflow.
    #[test]
    fn a_need_stops_at_the_last_distinguishable_bracket() {
        for columns in [1.0, 50_500.0, f64::MAX / 2.5] {
            let found = need(&Demand {
                columns,
                extra: 0.0,
                windows: WINDOWS,
                mix: &smooth(),
                relations_per_q: 3.0,
                in_base_lattices: 0.0,
                frequencies: None,
            });
            assert!(found.relations.is_finite());
            assert!(found.relations >= found.columns);
            let below = found.relations.next_down();
            assert!(below < columns + below / 3.0, "{found:?} at {columns}");
        }
    }

    /// A forecast that is not a number has no need, and not a small one.
    #[test]
    fn a_need_that_is_not_a_number_is_none() {
        let none = need(&Demand {
            columns: f64::NAN,
            extra: 1.0,
            windows: WINDOWS,
            mix: &smooth(),
            relations_per_q: 50.0,
            in_base_lattices: 0.0,
            frequencies: None,
        });
        assert_eq!(none, Need::NONE);
    }

    /// More large primes, more relations; and a wider window, more still.
    #[test]
    fn large_primes_and_wider_windows_cost_relations() {
        let base = need(&Demand {
            columns: 50_000.0,
            extra: 500.0,
            windows: WINDOWS,
            mix: &smooth(),
            relations_per_q: 50.0,
            in_base_lattices: 0.0,
            frequencies: None,
        })
        .relations;
        let some = need(&Demand {
            columns: 50_000.0,
            extra: 500.0,
            windows: WINDOWS,
            mix: &mixed(0.3, 0.3, 0.1),
            relations_per_q: 50.0,
            in_base_lattices: 0.0,
            frequencies: None,
        })
        .relations;
        let more = need(&Demand {
            columns: 50_000.0,
            extra: 500.0,
            windows: WINDOWS,
            mix: &mixed(0.2, 0.4, 0.3),
            relations_per_q: 50.0,
            in_base_lattices: 0.0,
            frequencies: None,
        })
        .relations;
        assert!(base < some && some < more, "{base} {some} {more}");
        let wider = [
            Window {
                bound: 350_000.0,
                cap: 4_200_000.0,
            },
            Window {
                bound: 250_000.0,
                cap: 8_000_000.0,
            },
        ];
        let wide = need(&Demand {
            columns: 50_000.0,
            extra: 500.0,
            windows: wider,
            mix: &mixed(0.3, 0.3, 0.1),
            relations_per_q: 50.0,
            in_base_lattices: 0.0,
            frequencies: None,
        })
        .relations;
        assert!(wide > some, "{wide} against {some}");
    }

    /// A window closed at the bound admits no large prime: a leftover the
    /// mix claims on a closed window never matches.
    #[test]
    fn a_closed_window_matches_nothing() {
        let closed = Window {
            bound: 350_000.0,
            cap: 350_000.0,
        };
        assert_eq!(side(closed, 1e6, None), (0.0, 0.0));
    }

    /// Measured frequencies that are the law give the law's arithmetic,
    /// and frequencies bunched at the window's bottom share more and
    /// make fewer columns than the law spread over it.
    #[test]
    fn measured_frequencies_stand_in_for_the_law() {
        let window = WINDOWS[1];
        let law = Frequencies::law(window);
        let (shared, columns) = side(window, 2e5, None);
        let (shared_law, columns_law) = side(window, 2e5, Some(&law));
        assert!((shared - shared_law).abs() < 1e-12 && (columns - columns_law).abs() < 1e-9);
        let bunched = Frequencies::of(
            (0..10_000u64).map(|k| window.bound as u64 + 1 + k * 7),
            window,
        );
        let (shared_bunched, columns_bunched) = side(window, 2e5, Some(&bunched));
        assert!(shared_bunched > shared, "{shared_bunched} against {shared}");
        assert!(
            columns_bunched < columns,
            "{columns_bunched} against {columns}"
        );
        // An empty sample is the law.
        let (s, c) = side(
            window,
            2e5,
            Some(&Frequencies::of(std::iter::empty(), window)),
        );
        assert!((s - shared).abs() < 1e-12 && (c - columns).abs() < 1e-9);
    }

    /// The side arithmetic: with many relations every prime is shared and
    /// every window prime is a column; with few, neither.
    #[test]
    fn the_side_saturates_and_starves() {
        let window = WINDOWS[1];
        let (shared, columns) = side(window, 1e12, None);
        // The primes in the window counted as the model counts them, by
        // the density 1/ln p, on a fine grid: li(C) − li(B).
        let primes_in_window = {
            let (lo, hi) = (window.bound.ln(), window.cap.ln());
            let fine = 1 << 16;
            let step = (hi - lo) / fine as f64;
            (0..fine)
                .map(|k| {
                    let t = lo + (k as f64 + 0.5) * step;
                    t.exp() / t * step
                })
                .sum::<f64>()
        };
        let counted = rump::number_theory::primes_below(window.cap as u64)
            .into_iter()
            .filter(|&p| p as f64 > window.bound)
            .count() as f64;
        assert!(shared > 0.999, "{shared}");
        assert!(
            (columns - primes_in_window).abs() < 0.01 * primes_in_window,
            "{columns} against {primes_in_window}"
        );
        assert!(
            (columns - counted).abs() < 0.03 * counted,
            "{columns} against {counted} primes counted"
        );
        let (shared, columns) = side(window, 1.0, None);
        assert!(shared < 1e-4 && columns < 1e-3, "{shared} {columns}");
    }
}
