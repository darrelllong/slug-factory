//! Compile-time defaults of the number field sieve and of a run, gathered in one
//! place: numbers the stages named here take as given and do not derive, each said
//! to be set by hand or measured where it is, with what it was set on.
//!
//! The list is not complete. The sieve kernel's layout, some stages' own constants
//! and literals without a name are still where they are used. A caller cannot set
//! any of these yet.
//!
//! [`CONFIG`] is the one value. It is a constant, so a field can size an array or
//! stand in a generic argument as the constant it replaced did. That keeps those
//! expressions constant; it is not a measurement of speed.

use std::time::Duration;

/// The configuration: a group a stage.
pub(crate) struct GnfsConfig {
    /// The sieve's parameters by size: bounds, region, large-prime caps, first special `q`.
    pub(crate) schedule: Schedule,
    /// The polynomial search: degree, leading coefficients, prime bands.
    pub(crate) search: Search,
    /// Size optimisation of a raw candidate.
    pub(crate) size: SizeOptimisation,
    /// The root sieve over rotations.
    pub(crate) root_sieve: RootSieve,
    /// The scores a pair is ranked by: Murphy's `E` and `E′`, and the smooth-part tables.
    pub(crate) score: Score,
    /// The forecast of the relations a run needs.
    pub(crate) need: Need,
    /// The sample sieve a configuration is projected from.
    pub(crate) probe: Probe,
    /// The race of the finalists on sampled lattices.
    pub(crate) race: Race,
    /// Relation collection: batches of lattices and rounds.
    pub(crate) collection: Collection,
    /// The checks a norm model is admitted by.
    pub(crate) norm_model: NormModelChecks,
    /// The factor bases.
    pub(crate) bases: Bases,
    /// The sieve region's thresholds.
    pub(crate) region: Region,
    /// The checks and searches a polynomial pair is admitted by.
    pub(crate) pair: Pair,
    /// A run over hosts: its intervals, its ranges and its protocol's limits.
    pub(crate) run: Run,
}

/// The sieve's parameters by size: bounds, region, large-prime caps, first special `q`.
pub(crate) struct Schedule {
    /// The column weight up to which filtering will plan an elimination.
    ///
    /// Whether a column merges is decided by its fill: rump's filter stops at
    /// the first elimination that would raise the solver's `rows · nonzeros`.
    /// This caps the members of a tree, since planning one costs the square of
    /// that. Filtering is Cavallar's (*Strategies in filtering in the number
    /// field sieve*, ANTS-IV, LNCS 1838, 2000, 209–231); its parallel form is
    /// Bouillaguet & Zimmermann, *Parallel structured Gaussian elimination for
    /// the number field sieve*, Mathematical Cryptology 1 (2021), 22–39.
    ///
    /// Sixteen: a larger bound leaves the same matrix, the fill refusing the
    /// larger trees, and plans for longer; measured at 100 and 105 digits.
    pub(crate) merge_bound: usize,
    /// The size the search family's schedule is anchored at, in decimal digits: its four
    /// anchor values are the plan there, scaled above it. Set by hand as a bundle.
    pub(crate) anchor_digits: usize,
    /// The rational bound at the anchor size. Set by hand.
    pub(crate) anchor_rational: f64,
    /// The algebraic bound at the anchor size. Set by hand.
    pub(crate) anchor_algebraic: f64,
    /// The region's half-width at the anchor size. Set by hand.
    pub(crate) anchor_i_bound: f64,
    /// The first special `q` at the anchor size. Set by hand.
    pub(crate) anchor_q_lower: f64,
    /// The cubic family's schedule, `(most digits, rational bound, i_bound)`:
    /// the first row whose most digits covers the size, the last covering every
    /// size to `search.quartic_digits`.
    ///
    /// Each row sits at the measured minimum of sieve plus matrix time for the
    /// middle of its range: a smaller base collapses the yield per `q`, a larger
    /// one inflates the matrix. Rows are measured through 49 digits and
    /// extrapolated above, the base doubling about every five digits and the
    /// region about every ten.
    pub(crate) cubic_schedule: [(usize, u64, i64); 11],
    /// The cubic family's algebraic bound as a multiple of its rational bound:
    /// the algebraic norms are the larger of the two and want the wider base.
    /// Not measured; set by hand.
    pub(crate) cubic_algebraic_ratio: u64,
    /// The least special-`q` budget of either family's schedule.
    ///
    /// A termination rail that must never bind before the target or the yield
    /// projection; the base scales it past this. Not derived; set by hand.
    pub(crate) q_budget_floor: usize,
    /// The search family's rational large-prime cap, in multiples of the rational bound,
    /// below `wider_window_digits`; doubled from there. Measured, not derived.
    pub(crate) search_rational_multiplier: u64,
    /// The search family's algebraic large-prime cap, in multiples of the algebraic bound,
    /// below `wider_window_digits`; doubled from there. Measured, not derived.
    pub(crate) search_algebraic_multiplier: u64,
    /// The size from which the search family's window is doubled: the first
    /// size measured where the doubling pays (see `search_multipliers`).
    pub(crate) wider_window_digits: usize,
    /// The search family's sieve slack, in bits: none.
    ///
    /// The slack covers what the logarithms miss of the smooth part's bits. With
    /// every prime and power sieved on every lattice (`Stride::restricted`),
    /// the logarithm is within a bit of the exact smooth part on nine relations
    /// in ten and three bits short on one in three hundred, so a slack admits
    /// candidates the bound refuses and few relations with them: the
    /// candidates fall severalfold from a slack of six to none and the
    /// relations by under a third of a per cent, with one large prime a side
    /// and with two. No smoothness guarantee: a relation whose logarithms fall
    /// short by more than the scan's allowance is lost.
    pub(crate) search_tolerance: u8,
    /// The search family's least sieved prime: two, the least prime, so every
    /// prime and prime power is sieved. Measured with `search_tolerance`.
    pub(crate) search_floor: u64,
    /// The scheduled first special `q` is the algebraic bound over this: a
    /// quarter of the base.
    ///
    /// On a `q`-lattice the cofactor is about `N/q`, so yield concentrates at
    /// large `q`. Measured at 44 and 49 digits, where a quarter beat a
    /// sixteenth; a heuristic above them.
    pub(crate) q_lower_depth: u64,
    /// The yardstick's typical special `q`, as a multiple of the first: taken
    /// for the middle of the run's range. Not derived; set by hand.
    pub(crate) q_typical_multiple: f64,
    /// Widening's growth per attempt: each bound doubled, and the region's area
    /// quadrupled, by doubling both sides while the row can widen and
    /// quadrupling the rows (`widen_side²`) once it cannot; the slack two bits
    /// looser. Not measured; set by hand.
    pub(crate) widen_bound: u64,
    /// Widening's growth of each side of the region per attempt, with `widen_bound`. Not
    /// measured; set by hand.
    pub(crate) widen_side: i64,
    /// Widening's loosening of the slack per attempt, in bits, with `widen_bound`. Not
    /// measured; set by hand.
    pub(crate) widen_tolerance: u8,
    /// The compact shape's bases, as divisors of the row's. With the caps and
    /// the region below they put it at 5.5 M/7.8 M, caps 286 M/565 M, region
    /// 4 096 at 130 digits and 2.7 M/3.8 M, 138 M/273 M, 2 048 at 120: the
    /// shapes whose whole runs took the least CPU at those two sizes. Not
    /// measured between or beyond them.
    pub(crate) compact_rational_divisor: u64,
    /// As `compact_rational_divisor`, for the algebraic bound.
    pub(crate) compact_algebraic_divisor: u64,
    /// Its caps, as multiples of its bases, with a second prime a side.
    pub(crate) compact_rational_multiplier: u64,
    /// As `compact_rational_multiplier`, for the algebraic cap.
    pub(crate) compact_algebraic_multiplier: u64,
    /// Its region's side, the power of two nearest the row's over this.
    pub(crate) compact_region_divisor: f64,
    /// Its first `q`, its rational bound over this.
    pub(crate) compact_first_q_divisor: u64,
    /// Bits under the cap for the pair's product bound. Three: in whole runs
    /// at 140 digits two bits under raised the relations needed and the sieve
    /// with them. Not measured at other sizes.
    pub(crate) second_prime_margin_bits: u32,
    /// The smallest input, in decimal digits, planned from the compact shape
    /// (`Parameters::compact`). Set by hand between two measurements: at 110
    /// and 120 digits the schedule's own parameters ran whole in less, and from
    /// 130 digits only the compact
    /// shape has been run whole.
    pub(crate) compact_from_digits: usize,
}

/// The polynomial search: degree, leading coefficients, prime bands.
pub(crate) struct Search {
    /// The step between leading coefficients: `60 = 2²·3·5`, so every `a_d` is
    /// divisible by 2, 3 and 5 and has a projective root at each.
    pub(crate) leading_step: u64,
    /// The largest leading coefficient below `wide_leading_from_digits`.
    ///
    /// Measured at seventy digits, where the winners lay below it.
    pub(crate) narrow_leading_max: u64,
    /// The largest leading coefficient from `wide_leading_from_digits`.
    ///
    /// Measured at 90 to 110 digits: a narrower range loses sieving rate and
    /// a wider one adds nothing over the wider prime band.
    pub(crate) wide_leading_max: u64,
    /// The smallest input, in decimal digits, searched to `wide_leading_max`.
    ///
    /// Set by hand between the 70-digit measurement of `narrow_leading_max`
    /// and the 90-digit one of `wide_leading_max`; the sizes between are not
    /// measured.
    pub(crate) wide_leading_from_digits: usize,
    /// The auxiliary primes' band `[P, 2P)` below `wide_band_from_digits`.
    ///
    /// Set by hand; halving it loses sieving rate at 90 to 110 digits.
    pub(crate) narrow_prime_bound: u64,
    /// The auxiliary primes' band `[P, 2P)` from `wide_band_from_digits`.
    ///
    /// Measured at 90 to 110 digits: the wider band's pairs sieve faster, by
    /// more than its longer search costs from a hundred digits.
    pub(crate) wide_prime_bound: u64,
    /// The smallest input, in decimal digits, whose band starts at
    /// `wide_prime_bound`: where the budget study found the wider band paying
    /// for its search.
    pub(crate) wide_band_from_digits: usize,
    /// The auxiliary primes' band `[P, 2P)` from `wider_band_from_digits`.
    ///
    /// Measured at 120, 130 and 140 digits over bounds from 6 000 to 65 000:
    /// the best `E` of a search peaks at 20 000 to 28 000 at 130 digits, and
    /// 20 000 is as good as any at the other two.
    pub(crate) wider_prime_bound: u64,
    /// The smallest input, in decimal digits, whose band starts at
    /// `wider_prime_bound`. Set by hand between the measurements at 120
    /// digits, where it does not pay, and at 130, where it does.
    pub(crate) wider_band_from_digits: usize,
    /// How far past the midpoint the calibrated degree may lie for its lower
    /// neighbour to be searched too. Set by hand.
    pub(crate) degree_race_margin: f64,
    /// What the degree formula `(3 ln n / ln ln n)^{1/3}` is lowered by before rounding. Set
    /// by hand: the formula is asymptotic and the search's coefficients are well under `n^{1/d}`.
    pub(crate) degree_calibration: f64,
    /// The decimal size from which Kleinjung's search and the non-monic
    /// families replace the monic base-`m` cubic.
    ///
    /// A quartic's coefficients are about `n^{1/4}` where the cubic's are
    /// `n^{1/3}`; sixty digits is where that outweighs the cubic's lower degree
    /// by the size proxy.
    pub(crate) quartic_digits: usize,
    /// Leading coefficients tried for the non-monic family, ascending.
    ///
    /// A leading coefficient rich in small primes helps: each `p | f_d` gives `f`
    /// a projective root modulo `p`, which lowers `α`. Hence highly composite
    /// numbers; one keeps the monic polynomial in the family.
    pub(crate) fallback_leading_coefficients: [u64; 12],
    /// Primes summed for `α`.
    ///
    /// `α`'s terms carry `log p / (p−1)`, so the small primes dominate and the
    /// tail is worth less than the time to root-count it. Roots are counted by
    /// trying every residue, which is `O(p·d)` and beats a general root-finder at
    /// this size.
    pub(crate) alpha_bound: u64,
}

/// Size optimisation of a raw candidate.
pub(crate) struct SizeOptimisation {
    /// The rotation descent's first step as a multiple of `a_1/m`. Set by hand.
    pub(crate) rotation_first_step_multiple: f64,
    /// The polish step of the descents: the exact optima are of the `L²`
    /// norm and are rounded to integers, and the objective ranked by is `E`;
    /// a short integer descent from here reconciles the two.
    /// Set by hand.
    pub(crate) polish_step: u64,
    /// The smallest skew a reduction is run at, as a power of ten; the
    /// reductions run at every decade from it to the raw candidate's own
    /// mean-log skew. The reduced basis is the same over a wide range of
    /// `s` (Bai, Bouvier, Kruppa & Zimmermann, *Better polynomials for
    /// GNFS*, Math. Comp. 85 (2016), 861–873, §3.3, who take four decades),
    /// and the optimum lies far below the raw's skew, which the tiny leading
    /// coefficients set. Two decades below the lowest skew seen to matter on
    /// the one raw examined; not derived.
    pub(crate) reduction_skew_decade_least: i32,
    /// How many reduced candidates a raw polynomial has scored by `E`, taken
    /// best first by the `L²` norm at their own skew. Set by hand; no
    /// measurement is recorded.
    pub(crate) reduction_scored: usize,
}

/// The root sieve over rotations.
pub(crate) struct RootSieve {
    /// The largest prime power a residue-class table is built modulo.
    ///
    /// A table has `(p^e)²` entries, each the expected valuation of one
    /// rotation class, so this bounds the table's cost. The primes are
    /// those below this same limit; a table's modulus is at least its prime.
    /// Set by hand.
    pub(crate) table_modulus: u64,
    /// The stage-one modulus: the product of prime powers the sublattice
    /// classes are chosen modulo. `8·9·5·7 = 2 520`, so every class of the
    /// grid can be scored — `2 520²` is six million lookups — and the best
    /// carry the small primes' share into stage two.
    pub(crate) sublattice_modulus: i64,
    /// How many stage-one sublattices stage two scans.
    /// Set by hand.
    pub(crate) sublattices: usize,
    /// Grid points stage two will scan directly, across all sublattices,
    /// before the region is narrowed; beyond it the per-sublattice region is
    /// shrunk to fit. Set by hand.
    pub(crate) point_budget: u64,
    /// How much the size may grow, in nats, for a rotation to be considered:
    /// the bounds `U` and `V` of the region are where `u·x·g` and `v·g` alone
    /// cost this much. Set by hand: a budget for the search. That a rotation
    /// costing more cannot pay for itself is not shown.
    pub(crate) size_tolerance_nats: f64,
    /// Leaders re-scored exactly at the end: all of them by `E` as rotated,
    /// and the best `descents` of those after a translation
    /// descent that recovers what size the rotation cost. The descent is
    /// forty times the cost of scoring, and running it on every leader found
    /// no better winner.
    pub(crate) leaders: usize,
    /// Leaders that get the translation descent.
    /// Set by hand.
    pub(crate) descents: usize,
    /// The translation step the leaders' descent starts from. A leader is a
    /// size-optimised polynomial plus a rotation that moved its size by at
    /// most the tolerance, so the shift that repairs it is small.
    /// Set by hand.
    pub(crate) translation_step: u64,
    /// The bits of the largest `|u|` or `|v|` the root sieve's region search
    /// doubles to. Set by hand.
    pub(crate) rotation_extent_bits: u32,
    /// Maximum number of tuples admitted by the stage-one CRT search. This is
    /// an internal work/storage limit, not a measured optimum: a larger search
    /// falls back to the original stream and returns the same classes.
    /// At the current four moduli, 219 components, 512 nodes and 33 leader
    /// slots request 26,528 element bytes on a 64-bit target, before overhead.
    pub(crate) class_nodes: usize,
}

/// The scores a pair is ranked by: Murphy's `E` and `E′`, and the smooth-part tables.
pub(crate) struct Score {
    /// Resolution in units of `u = ln value / ln base`.
    pub(crate) smooth_table_resolution: f64,
    /// The `u` of the smooth part past which the table is cut, where
    /// `ρ(40) < 10⁻⁵⁰`. A value's large primes take up to
    /// `large · ln cap / ln base` more of its `u` before that, so the table
    /// reaches that much further; a table cut at a fixed `u` would read
    /// zero where a base small against its cap still has a smooth part.
    ///
    /// The cut is an approximation, not a bound on the ranking: for a
    /// nonnegative decreasing `ρ` with `r = ln cap / ln base ≥ 1`, the
    /// tail the cut omits is at most `ρ(40)` times `1`, `1 + ln r` and
    /// `1 + ln r + (ln r)²/2` at `large` 0, 1 and 2, the integrals of the
    /// large primes' share; the errors of evaluating `ρ` numerically, of
    /// interpolating between entries at `smooth_table_resolution`, and what
    /// either does to the order of two candidates, are separate and not
    /// bounded here.
    pub(crate) smooth_table_largest_u: f64,
    /// The order of the Gauss–Laguerre rule both integrals of `E` are taken
    /// by: along a ray inward (`rings`) and along the boundary on each side
    /// of a direction where a norm vanishes or dips (`Singular::angles`).
    /// The least order at which the rule agrees with the integral itself to
    /// about a part in 10⁴: inward, against 4 096 equal steps, to a part in
    /// 10⁵ on 32 pairs of degree 4 and 5 from 70 to 130 digits; along the
    /// boundary, against 256 000 equal angles, to 1.2 parts in 10⁴ at the
    /// worst of 192 evaluations, 64 pairs of RSA-155 at three skews each.
    /// Measurements of the integrands met, not bounds on the rule's error.
    pub(crate) e_order: usize,
    /// The nodes of the midpoint sum `E′` is taken over, out to the mean plus eight deviations
    /// of the smooth part's size. Set by hand.
    pub(crate) e_prime_nodes: usize,
    /// Points per dimension of the semismoothness integrals' grid.
    ///
    /// Not derived; set by hand. The tests check the probabilities at this
    /// grid against forty thousand trial-divided 48-bit numbers, within a fifth.
    pub(crate) semismooth_grid: usize,
}

/// The forecast of the relations a run needs.
pub(crate) struct Need {
    /// Quadrature nodes over `ln p` across a window.
    ///
    /// Not derived; set by hand. The tests check that the saturated side's
    /// columns at this node count come within one per cent of `li(C) − li(B)`
    /// on a 2¹⁶-node grid, for one window.
    pub(crate) nodes: usize,
}

/// The sample sieve a configuration is projected from.
pub(crate) struct Probe {
    /// How many special `q` a parameter probe asks of one collection (at least
    /// one a worker).
    pub(crate) q: usize,
    /// Lattices a worker prepares together in a probe. A run prepares eight and
    /// shares their inversions; four recover most of that sharing at half the
    /// sieving.
    pub(crate) lattices_per_worker: usize,
    /// When to sample the middle again: a probe places its middle by the `q` its
    /// first sample estimates the run will reach, and if the yield measured there
    /// estimates a reach more than this many times that one, a quarter further,
    /// it samples again at the middle of the new estimate. Measured at 70, 90,
    /// and 100 digits; the value itself is set by hand.
    pub(crate) reach_resampled: f64,
    /// Target relation count for reading a probe's rate. Under an independent
    /// Poisson model, count noise alone would be about `1/√N`; actual projection
    /// uncertainty includes timing, correlation, and relation-need model error.
    pub(crate) relations: usize,
    /// A sample starts no batch once it has spent this many special `q`, so it
    /// can pass this by a batch.
    pub(crate) most_q: usize,
    /// How many samples a probe takes in the middle of its reach: a second only
    /// where `reach_resampled` says.
    pub(crate) middle_samples: usize,
    /// The least argument of the logarithm in `q_after`: three, the least
    /// integer whose natural logarithm is at least one, so a step past the top
    /// is at least one integer. Not documented further.
    pub(crate) least_log_argument: f64,
}

/// The race of the finalists on sampled lattices.
pub(crate) struct Race {
    /// The chance the race is allowed of ever cutting its fastest arm, under
    /// the model of `contenders`: one in twenty, spent across every
    /// comparison of every look.
    pub(crate) alpha: f64,
    /// The finalist race's bands per round, evenly spaced over its reach.
    ///
    /// Four blocks a round give at least `(2 − 1)(4 − 1) = 3` degrees of freedom
    /// after one round, so the first look comes after
    /// one round.
    pub(crate) bands: u64,
    /// The finalist race's reach is the span from the first `q` to the
    /// algebraic bound over this: collection ends well inside the base. Not
    /// derived; set by hand.
    pub(crate) reach_share: u64,
    /// Added to a block's relation count before its logarithm is taken. For a
    /// Poisson count `k` of mean `λ`, `E[ln(k + c)] = ln λ + (c − ½)/λ + O(1/λ²)`,
    /// so `c = ½` removes the first-order bias and keeps a block with no
    /// relations finite (Anscombe, Biometrika 35, 1948).
    pub(crate) anscombe_offset: f64,
    /// The special `q` an arm sieves on a band in a round, whatever its share
    /// of the workers.
    pub(crate) q_per_round: usize,
    /// The rounds a race runs at the most. Set by hand.
    pub(crate) most_rounds: usize,
}

/// Relation collection: batches of lattices and rounds.
pub(crate) struct Collection {
    /// The most rounds on the board: the one being finished, the one begun and
    /// the one unbegun. A bound on what waits to be merged behind a straggler,
    /// in memory and in work a stop would drop.
    pub(crate) most_rounds: usize,
    /// A worker's share of a chunk of relations made into lines at once: a
    /// chunk's lines are all of a range's that stand at one time.
    pub(crate) lines_a_worker_a_chunk: usize,
}

/// The checks a norm model is admitted by.
pub(crate) struct NormModelChecks {
    /// How far a root may be wrong, measured where it matters: sieve positions.
    ///
    /// A root error `Δ` displaces the modelled dip by `b·Δ` positions, so the
    /// test is whether `b·Δ` stays under one position at the largest `b` the
    /// sieve uses. A fixed backward-error threshold is not used: it does not scale
    /// with the size of `f`.
    pub(crate) root_position_error: f64,
    /// How far the model may stray from the exact norm before it is discarded.
    ///
    /// A correct model disagrees by under one bit, all of it the
    /// `bits() = ⌊log₂⌋ + 1` offset. Two bits leaves one bit of headroom; more
    /// would admit models uniformly wrong by several bits, while the
    /// misresolutions that matter are wrong by tens.
    pub(crate) agreement_bits: f64,
    /// Offsets from a feature at which `near` probes. Set by hand; no
    /// measurement is recorded.
    pub(crate) probe_offsets: [i64; 5],
    /// Points probed by `NormModel::agrees_with` whatever the model: the
    /// small integers about zero and a pair far out on either side. Set by hand.
    pub(crate) fixed_probes: [i64; 7],
}

/// The factor bases.
pub(crate) struct Bases {
    /// The most lifts of a projective root kept at one power: a branching
    /// root doubles its lifts a level at `p = 2`, and each is a stride of the
    /// sweep. A power of two, a policy: at 256 the strides of one level cost
    /// as much as a prime's at a thirty-second of its modulus.
    pub(crate) most_reversed_roots: usize,
    /// How far above the algebraic bound the quadratic characters start, as a
    /// multiple of it.
    ///
    /// Not immediately above: special-`q` yield falls as `q` climbs, so the
    /// ideals just above the bound are the most productive lattices, while a
    /// character works equally well at any simple root beyond the base. The
    /// characters move up and the sieve keeps the band that pays. Where the
    /// special-`q` range still reaches the characters, `Bases::is_character`
    /// keeps them apart.
    pub(crate) character_window: u64,
}

/// The sieve region's thresholds.
pub(crate) struct Region {
    /// Bits of slack for the numeric model's own error.
    pub(crate) model_slack: f64,
    /// Strides whose modulus is below this are not sieved with: the primes 2,
    /// 3, 5 and 7 and their powers below it, while the powers at or above it,
    /// 16, 25, 27 and 49, are. The gate is the stride's modulus
    /// (`sieved_strides`), so a power restricted to a smaller stride, 16 cut
    /// to 4, is dropped with the primes.
    ///
    /// A prime `p` writes to one position in `p`, so sieving costs `Σ 1/p` writes
    /// per position and the small primes dominate: over a base to 128000, the
    /// primes 2, 3, 5, 7 are 43% of the writes for the smallest logarithms.
    ///
    /// Their logarithms are not added back: what they would add is usually a few
    /// bits, inside `tolerance`. A position leaning on them for more than the
    /// tolerance is lost; the test
    /// `the_sieve_floor_costs_a_bounded_share_of_the_yield` bounds that loss on
    /// its two fixtures, and claims no bound beyond them.
    pub(crate) sieve_floor: u64,
    /// Default bits of slack below each threshold.
    ///
    /// The sieve adds `⌊log₂ p⌉` for each prime or prime power it sieves, so
    /// the added total misses the true bit-length by the rounding and the
    /// unsieved primes; the tolerance covers that gap. Sieving with rounded
    /// logarithms against a threshold is Silverman's (*The multiple polynomial
    /// quadratic sieve*, Math. Comp. 48 (1987), 329–339). Too small and relations
    /// are skipped, too large and every position is trial-divided. At 16, with
    /// the floor down, the sieve found everything an exhaustive scan found on
    /// the tests' rectangles; a value whose rounded logs fall short by more
    /// than the slack, or that `q²` divides, can still go unseen, and the tests
    /// say which cases they leave out.
    pub(crate) tolerance: u8,
}

/// The checks and searches a polynomial pair is admitted by.
pub(crate) struct Pair {
    /// The width in `ln s` at which `skew_for`'s search stops: `√ε = 2⁻²⁶`
    /// for the double's `ε = 2⁻⁵²`.
    ///
    /// A minimum is located to no better than `√ε` relative (Brent, *Algorithms
    /// for Minimization without Derivatives*, 1973, ch. 5): near it the objective
    /// moves by the square of the step, and moves below `ε` of its value are
    /// rounding. A relative width in `s` is an absolute one in `ln s`.
    pub(crate) skew_search_width: f64,
    /// Bound on the primes tried when certifying `f` irreducible. Set by hand; no
    /// measurement is recorded.
    pub(crate) irreducibility_prime_bound: u64,
}

/// A run over hosts: its intervals, its ranges and its protocol's limits.
pub(crate) struct Run {
    /// The poll: the longest the coordinator waits between polls when no
    /// worker speaks, and the grace a session has to end after `stop` before
    /// its pipes are closed.
    pub(crate) poll: Duration,
    /// Between tries of a write the store refused: a range's bytes a minute,
    /// which costs a transfer and never a computation. In time, not polls,
    /// since a poll comes whenever a worker speaks.
    pub(crate) retry_wait: Duration,
    /// How long a lock is tried for before it is held by another: a process
    /// forked by a holder's neighbour, `df` or a worker, holds a copy of the
    /// lock for the instant between its fork and its exec, which closes it;
    /// a coordinator holds it for its life.
    pub(crate) lock_patience: Duration,
    /// How often, between polls, the coordinator looks for a worker having
    /// spoken and for a control request.
    pub(crate) listen: Duration,
    /// The open files the coordinator has beside its sessions' pipes and its
    /// own worker's: the standard streams, the journal, the two locks, the
    /// control socket and its own worker's pipes are a dozen, and this leaves
    /// room for as many again and the pipes of a session being started.
    pub(crate) open_files_own: u64,
    /// The longest request the control socket takes.
    pub(crate) request_bytes: usize,
    /// The ranges a run is divided into, at the least: a range is one in this
    /// many of the relations the gather's forecast says the matrix needs, at
    /// the yield the last range had, and one in more on many hosts
    /// (`RANGES_A_HOST`). The ranges in hand are counted before a new one
    /// starts, so the harvest passes what the forecast expects by one range at
    /// the most, as far as the estimates hold.
    pub(crate) ranges: u64,
    /// The ranges a host sieves of a run, at the least: a run on so many hosts
    /// that `RANGES` would give each fewer is divided into this many a host.
    /// Every host then has a range in hand until what is kept and in hand
    /// reaches what the forecast expects; at the end the hosts wait for the
    /// last ranges in hand, each one part in this many of a host's sieving;
    /// and a host that is lost takes one such part of its work with it. Set by
    /// hand, to what `RANGES` gives each of four hosts.
    pub(crate) ranges_a_host: u64,
    /// The sieve ranges a host has in hand at the most: the one whose
    /// relations it is writing, the one its threads are in and the one they
    /// go on to, as a crew's board holds three rounds
    /// (`collection.most_rounds`). A host told its next range only when
    /// it says one done has its threads wait out that range's slowest
    /// lattice, its lines and its sync, about half of a range of some fifty
    /// special `q`; the ranges ahead are
    /// numbers, and the relations in memory are still one range's and the
    /// board's.
    pub(crate) ranges_in_hand: u64,
    /// How many times one job may be lost before it is held for the operator: a
    /// passing fault costs at most this many of the job.
    pub(crate) losses_allowed: usize,
    /// The most bytes a line of the protocol may hold. The longest line is a
    /// job's, which names an input a path, `outputs/<attempt>/result` at
    /// most 36 bytes with a decimal `u64` attempt: this holds 466 000 of them,
    /// the ranges of a run on fourteen thousand hosts at
    /// `ranges_a_host` each. A line past this
    /// is no message of the protocol, and a reader does not hold more of one
    /// than this.
    pub(crate) line_bytes_most: u64,
}

/// The configuration every run takes.
pub(crate) const CONFIG: GnfsConfig = GnfsConfig {
    schedule: Schedule {
        merge_bound: 16,
        anchor_digits: 70,
        anchor_rational: 350_000.0,
        anchor_algebraic: 250_000.0,
        anchor_i_bound: 1_024.0,
        anchor_q_lower: 20_000.0,
        cubic_schedule: [
            // Small inputs want a small base: a lattice there yields about one
            // relation, so a large base's column count is a target out of reach.
            (12, 300, 128),
            (16, 700, 128),
            (21, 4_000, 256),
            (26, 8_000, 256),
            (31, 8_000, 512),
            (36, 16_000, 1_024),
            (41, 32_000, 2_048),
            (46, 64_000, 2_048),
            (52, 128_000, 4_096),
            (58, 256_000, 4_096),
            // Fifty-nine digits, the cubic family's last row.
            (usize::MAX, 512_000, 8_192),
        ],
        cubic_algebraic_ratio: 2,
        q_budget_floor: 200_000,
        search_rational_multiplier: 8,
        search_algebraic_multiplier: 16,
        wider_window_digits: 105,
        search_tolerance: 0,
        search_floor: 2,
        q_lower_depth: 4,
        q_typical_multiple: 2.0,
        widen_bound: 2,
        widen_side: 2,
        widen_tolerance: 2,
        compact_rational_divisor: 10,
        compact_algebraic_divisor: 5,
        compact_rational_multiplier: 52,
        compact_algebraic_multiplier: 72,
        compact_region_divisor: 3.5,
        compact_first_q_divisor: 8,
        second_prime_margin_bits: 3,
        compact_from_digits: 130,
    },
    search: Search {
        leading_step: 60,
        narrow_leading_max: 24_000,
        wide_leading_max: 96_000,
        wide_leading_from_digits: 80,
        narrow_prime_bound: 3_000,
        wide_prime_bound: 6_000,
        wide_band_from_digits: 100,
        wider_prime_bound: 20_000,
        wider_band_from_digits: 125,
        degree_race_margin: 0.15,
        degree_calibration: 0.6,
        quartic_digits: 60,
        fallback_leading_coefficients: [1, 2, 6, 12, 30, 60, 120, 210, 420, 840, 2520, 5040],
        alpha_bound: 500,
    },
    size: SizeOptimisation {
        rotation_first_step_multiple: 4.0,
        polish_step: 16,
        reduction_skew_decade_least: 2,
        reduction_scored: 8,
    },
    root_sieve: RootSieve {
        table_modulus: 64,
        sublattice_modulus: 2_520,
        sublattices: 32,
        point_budget: 4_000_000,
        size_tolerance_nats: 1.5,
        leaders: 32,
        descents: 4,
        translation_step: 1 << 10,
        rotation_extent_bits: 40,
        class_nodes: 512,
    },
    score: Score {
        smooth_table_resolution: 0.01,
        smooth_table_largest_u: 40.0,
        e_order: 8,
        e_prime_nodes: 64,
        semismooth_grid: 96,
    },
    need: Need { nodes: 64 },
    probe: Probe {
        q: 16,
        lattices_per_worker: 4,
        reach_resampled: 1.25,
        relations: 1_000,
        most_q: 512,
        middle_samples: 2,
        least_log_argument: 3.0,
    },
    race: Race {
        alpha: 0.05,
        bands: 4,
        reach_share: 2,
        anscombe_offset: 0.5,
        q_per_round: 8,
        most_rounds: 16,
    },
    collection: Collection {
        most_rounds: 3,
        lines_a_worker_a_chunk: 1024,
    },
    norm_model: NormModelChecks {
        root_position_error: 1.0,
        agreement_bits: 2.0,
        probe_offsets: [-3, -1, 0, 1, 3],
        fixed_probes: [0, 1, -1, 2, -2, 1_000, -1_000],
    },
    bases: Bases {
        most_reversed_roots: 256,
        character_window: 4,
    },
    region: Region {
        model_slack: 2.0,
        sieve_floor: 10,
        tolerance: 16,
    },
    pair: Pair {
        skew_search_width: 1.0 / (1u64 << 26) as f64,
        irreducibility_prime_bound: 200,
    },
    run: Run {
        poll: Duration::from_secs(5),
        retry_wait: Duration::from_secs(60),
        lock_patience: Duration::from_millis(250),
        listen: Duration::from_millis(100),
        open_files_own: 32,
        request_bytes: 16,
        ranges: 128,
        ranges_a_host: 32,
        ranges_in_hand: 3,
        losses_allowed: 3,
        line_bytes_most: 1 << 24,
    },
};
