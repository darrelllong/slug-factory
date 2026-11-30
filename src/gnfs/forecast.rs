//! Whether a harvest holds the relations its matrix needs, from samples of it.

use super::attempt::read_relations;
use super::parameters::Parameters;
use super::polynomial_pair::PolynomialPair;
use super::probe::relation_target;
use super::{factor_bases, harvest, relation, relation_io};
use crate::progress;
use crate::Parallelism;

/// The ask's forecast over a harvest: `relations` its estimated number of
/// lines; `distinct` the distinct relations among them, from a byte
/// sample weighted by inverse line length; `forecast` the distinct
/// relations the matrix is forecast to need, from a contiguous block of
/// lines. A coordinator uses the forecast to decide when to gather; an
/// explicit gather reads and filters the harvest even when its own sample
/// forecasts a shortfall.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct HarvestForecast {
    /// The harvest's estimated number of lines, from the weighted byte sample.
    pub relations: usize,
    /// The distinct relations forecast among them.
    pub distinct: f64,
    /// The distinct relations the matrix is forecast to need.
    pub forecast: f64,
    /// The bytes a relation takes placed for the matrix (its pair, its
    /// row within the bases and its names beyond them), the mean over the
    /// need's sample rounded up. This is an estimate, not an upper bound
    /// on the bytes of another relation.
    pub placed_bytes: usize,
    /// The bytes the layout takes a relation while it is laid, the names'
    /// values twice over as the sample sort holds them
    /// (`Parallelism::sorted_distinct`), the mean over the need's sample
    /// rounded up. This is an estimate, not a bound on the whole layout.
    pub layout_bytes: usize,
}

impl HarvestForecast {
    /// The estimated relations with the legacy allowance added. This is
    /// not a bound on the storage the harvest will actually require.
    #[must_use]
    pub fn expected(&self) -> usize {
        (self.distinct * (1.0 + DISTINCT_MARGIN)) as usize
    }
}

/// The forecast over `carried`, observed as a milestone whether or not the
/// harvest is then read on, since a coordinator cuts its ranges from it.
/// The estimated line count selects up to [`NEED_SAMPLE_LINES`] whole
/// lines from the start for a small harvest, or from the middle byte
/// otherwise. This contiguous sample need not represent the whole harvest.
///
/// # Errors
///
/// The harvest could not be read.
pub(super) fn forecast_harvest(
    carried: &harvest::Harvest,
    bases: &factor_bases::Bases,
    pair: &PolynomialPair,
    parameters: Parameters,
    workers: Parallelism,
    observer: &dyn progress::Observer,
    seed: u64,
) -> std::io::Result<HarvestForecast> {
    let spread = carried.spread(
        DISTINCT_SAMPLE_LINES,
        workers,
        &mut crate::rng::seeded_rng(seed),
    )?;
    // Empty and invalid draws contribute zero but remain in the denominator.
    // Repeated hits on one line keep their multiplicity; read_relations
    // would deduplicate them and change the sampling distribution.
    let scale = carried.bytes() as f64 / spread.len().max(1) as f64;
    let draws = parse_draws(&spread, bases, pair, workers);
    drop(spread);
    let lines = (scale * draws.iter().map(|(_, weight)| weight).sum::<f64>()).round() as usize;
    let middle = if lines <= NEED_SAMPLE_LINES {
        carried.lines_after(0, NEED_SAMPLE_LINES)?
    } else {
        carried.middle_lines(NEED_SAMPLE_LINES)?
    };
    let (sample, _) = read_relations(&middle, bases, pair, workers)?;
    drop(middle);
    let lattices = sample
        .iter()
        .filter_map(|relation| relation.special_q.as_ref().map(|q| (q.prime, q.root)))
        .collect::<std::collections::HashSet<_>>()
        .len();
    let forecast = relation_target(parameters, bases, &sample, lattices).relations;
    let sample_count = sample.len().max(1);
    let (placed_bytes, layout_bytes) = {
        // Consume the sample, keeping only one placement live at a time.
        let (bytes, names) = sample.into_iter().fold((0, 0), |(bytes, names), relation| {
            let placed = relation::Placed::of(relation, bases);
            (bytes + placed.bytes(), names + placed.names())
        });
        (
            bytes.div_ceil(sample_count),
            (2 * names * std::mem::size_of::<(u64, u64)>()).div_ceil(sample_count),
        )
    };
    let distinct = scale * weighted_distinct(&draws, carried, bases, pair)?;
    observer.observe(
        progress::Algorithm::NumberFieldSieve,
        progress::Milestone::HarvestForecast {
            relations: lines,
            distinct,
            forecast,
        },
    );
    Ok(HarvestForecast {
        relations: lines,
        distinct,
        forecast,
        placed_bytes,
        layout_bytes,
    })
}

/// Parse every successful draw in order, retaining its coordinates and inverse
/// byte length. Drop its factor lists once the full line has been validated.
/// Failed parses have zero weight; the caller retains the original draw count.
fn parse_draws(
    draws: &[Option<String>],
    bases: &factor_bases::Bases,
    pair: &PolynomialPair,
    workers: Parallelism,
) -> Vec<((i128, i128), f64)> {
    workers
        .map_ordered(draws, |_, line| {
            let line = line.as_ref()?;
            let parsed = relation_io::from_line(line, bases, pair).ok()?;
            Some(((parsed.a, parsed.b), 1.0 / (line.len() + 1) as f64))
        })
        .into_iter()
        .flatten()
        .collect()
}

/// Maximum lines in the contiguous sample used to estimate the relation
/// need and mean storage. This is a legacy work allowance with no derived
/// accuracy guarantee; neither the sample count nor its means bound the
/// storage required by the harvest.
const NEED_SAMPLE_LINES: usize = 1 << 20;

/// Byte draws used to estimate relation totals. This sample count is a
/// legacy work allowance, not a derived accuracy guarantee. Each draw is
/// weighted by inverse line length, and the generator is assumed to supply
/// independent uniform draws; a fixed seed alone cannot prove that model
/// for every possible input. The caller supplies a replayable seed.
const DISTINCT_SAMPLE_LINES: usize = 1 << 16;

/// Legacy relative allowance, still unsupported. The .006 came from
/// observed duplicate-model bias. The .002
/// was an absolute-share iid error bound applied as a relative error,
/// and neither it nor the multiplier three bounds this weighted estimator
/// or the duplicate model. Sampling repair does not make this a memory bound.
const DISTINCT_MARGIN: f64 = 0.006 + 3.0 * 0.002;

/// The sampled distinct contributions using actual valid multiplicities.
/// For a fixed harvest, a valid line of length L is drawn with probability
/// L/B. If its exact pair occurs m times, its contribution 1/(L*m), scaled
/// by B, has expectation 1/m. Summed over those m lines it counts that pair
/// once. The K draws estimate the total as (B/K) * sum(1/(L*m)); uniform
/// independent draws remain a model assumption, not a fixed-seed guarantee.
///
/// One streaming pass counts only the sampled pairs, validating matching
/// lines by the same parser as the draws. Deduplication inside a source,
/// missing ranges and differing line lengths therefore need no model.
/// Counts assume the measured sources' contents remain unchanged. This is
/// still a sample estimate, not a capacity bound or a derived margin.
fn weighted_distinct(
    sample: &[((i128, i128), f64)],
    carried: &harvest::Harvest,
    bases: &factor_bases::Bases,
    pair: &PolynomialPair,
) -> std::io::Result<f64> {
    let pairs: Vec<_> = sample.iter().map(|(coordinates, _)| *coordinates).collect();
    let counts = carried.multiplicities(&pairs, |line| {
        relation_io::from_line(line, bases, pair).is_ok()
    })?;
    sample
        .iter()
        .zip(counts)
        .map(|((_, weight), count)| {
            if count == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "a sampled relation no longer occurs in the measured harvest",
                ));
            }
            Ok(weight / count as f64)
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::super::{
        confirmation, lattice_geometry, lattice_sieve, polynomial_selection, relation_collection,
        special_q,
    };
    use super::*;

    /// Two shares sieved apart, each dropping its own duplicates: a
    /// relation is in their harvest once a share whose `q` holds one of its
    /// finders. Actual multiplicities count each pair once.
    #[test]
    fn actual_multiplicities_count_each_pair_once() {
        let pair =
            polynomial_selection::selected_pair("16460086406462558636263720979084051803025449");
        let bases = factor_bases::build(&pair, 8_000, 16_000, 32, Parallelism::Available);
        let plan = relation_collection::LatticeSievePlan {
            region: lattice_sieve::Region {
                floor: 0,
                ..lattice_sieve::Region::of(256, 256)
            },
            skew: lattice_geometry::exact_skew(&pair).expect("a skew"),
            leftovers: confirmation::Leftovers {
                rational: 16_000 * 8,
                algebraic: 32_000 * 8,
                ..confirmation::Leftovers::default()
            },
        };
        let q_lower = 16_000;
        let share = |from| {
            relation_collection::sweep(
                &pair,
                &bases,
                &plan,
                from,
                Parallelism::Available,
                relation_collection::first_qs(64, |lower, wanted| {
                    special_q::special_qs(pair.algebraic(), &bases, lower, wanted)
                }),
                &progress::Silent,
                &mut Vec::new(),
            )
        };
        let first = share(q_lower);
        let second = share(first.highest_q + 1);
        let harvest: Vec<relation::Relation> = first
            .relations
            .into_iter()
            .chain(second.relations)
            .collect();
        let mut pairs: Vec<(i128, i128)> = harvest.iter().map(|r| (r.a, r.b)).collect();
        pairs.sort_unstable();
        pairs.dedup();
        assert!(
            pairs.len() < harvest.len(),
            "the shares found some pair twice"
        );
        let weighted: Vec<_> = harvest
            .iter()
            .map(|relation| ((relation.a, relation.b), 1.0))
            .collect();
        let lines: Vec<_> = harvest
            .iter()
            .map(|relation| relation_io::to_line(relation, &bases))
            .collect();
        let carried = harvest::Harvest::of_lines(&lines);
        let estimate = weighted_distinct(&weighted, &carried, &bases, &pair).expect("read");
        assert!(
            (estimate - pairs.len() as f64).abs() < 1e-8,
            "{estimate} against {}: actual within-share multiplicity counts each pair once",
            pairs.len()
        );
        // Enumerate every byte draw analytically: each line's L offsets
        // contribute L times 1/(L*m). Differing spellings and lengths of
        // valid duplicate lines, and invalid copies of the same pair, must
        // not alter the total. These are actual parsed lines, not a mock
        // multiplicity model.
        let mut duplicated = vec![lines[0].clone(), format!(" {}", lines[0]), lines[1].clone()];
        duplicated.push(format!("{},{}:invalid", harvest[0].a, harvest[0].b));
        let duplicate_harvest = harvest::Harvest::of_lines(&duplicated);
        let raw_draws: Vec<_> = duplicated.iter().cloned().map(Some).collect();
        let parsed = parse_draws(&raw_draws, &bases, &pair, Parallelism::Available);
        assert_eq!(parsed.len(), 3);
        let per_line = parsed
            .iter()
            .zip(&duplicated)
            .map(|((coordinates, weight), line)| {
                weighted_distinct(
                    &[(*coordinates, *weight)],
                    &duplicate_harvest,
                    &bases,
                    &pair,
                )
                .expect("read")
                    * (line.len() + 1) as f64
            })
            .sum::<f64>();
        assert!(
            (per_line - 2.0).abs() < 1e-12,
            "each exact pair once: {per_line}"
        );
        // The spread parser must not invoke the gather's deduplication.
        let line = relation_io::to_line(&harvest[0], &bases);
        let bytes = line.len() + 1;
        let draws = vec![
            Some(line.clone()),
            None,
            Some(line),
            Some("invalid".to_owned()),
        ];
        let parsed = parse_draws(&draws, &bases, &pair, Parallelism::Available);
        assert_eq!(
            parsed.len(),
            2,
            "both hits survive; empty and invalid draws do not"
        );
        assert_eq!(parsed[0].0, (harvest[0].a, harvest[0].b));
        assert_eq!(parsed[0].0, parsed[1].0);
        assert!(parsed
            .iter()
            .all(|(_, weight)| *weight == 1.0 / bytes as f64));
        let one_line = harvest::Harvest::of_lines(&[relation_io::to_line(&harvest[0], &bases)]);
        let one = forecast_harvest(
            &one_line,
            &bases,
            &pair,
            Parameters::for_digits(44),
            Parallelism::Available,
            &progress::Silent,
            42,
        )
        .expect("a complete relation line reads");
        assert!((one.distinct - 1.0).abs() < 1e-12);
        assert_eq!(
            one.relations, 1,
            "repeated draws of one line count one line"
        );
    }
}
