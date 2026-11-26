//! A plan as text: the file names it is kept under, and its settings, which
//! `--set` takes too. Every setting is one row of a table: its key, how
//! `KEY=VALUE` is read into the overrides, and, for a value the plan chooses,
//! how the plan writes it.

use std::path::Path;

use crate::algorithms::number_field_sieve::{PolynomialPair, SieveOverrides, SievePlan, Solver};

/// The pair a run sieves.
pub const PAIR: &str = "pair.poly";

/// The parameters it sieves under, a `--set` setting a line.
pub const PARAMETERS: &str = "parameters";

/// What a search slice made, as a sample, beside its finalists
/// ([`crate::SearchPool`]).
pub const POOL: &str = "pool";

/// The sieve a pricing projected, in seconds of CPU, and the best `E` of
/// the pool it was projected for: the pricing after it takes the two as
/// its own until its answer needs a new projection.
pub const PROJECTION: &str = "projection";

/// The block of special primes a pricing asks the next round of slices
/// for: how many are passed over, and how many taken.
pub const MORE: &str = "more";

/// A finalist's file in a slice's directory ends so.
pub const FINALIST: &str = ".poly";

/// The smallest degree `--set search-degree` accepts, the polynomial search's
/// own floor: its translation that cancels `a_{d−2}` needs `d ≥ 3`.
const MIN_SEARCH_DEGREE: usize = 3;

/// One setting: its key, how its value is read, and how a plan writes it
/// where the plan chooses it.
struct Setting {
    key: &'static str,
    /// The value read into the overrides; `false` where it is not one the
    /// key takes.
    read: fn(&mut SieveOverrides, &str) -> bool,
    /// The plan's value, for the settings a plan publishes: every chosen
    /// value, so that a worker reads the plan and derives nothing. `None`
    /// for a setting the schedule has no value for in the plan.
    show: Option<fn(&SievePlan) -> String>,
}

/// `value` parsed, where `admit` allows it, into `field`.
fn read_into<T: std::str::FromStr>(
    field: &mut Option<T>,
    value: &str,
    admit: impl Fn(&T) -> bool,
) -> bool {
    match value.parse::<T>() {
        Ok(parsed) if admit(&parsed) => {
            *field = Some(parsed);
            true
        }
        _ => false,
    }
}

/// Every setting, in the order a plan writes the ones it chooses.
const SETTINGS: [Setting; 22] = [
    Setting {
        key: "rational-bound",
        read: |o, v| read_into(&mut o.rational_bound, v, |_| true),
        show: Some(|p| p.rational_bound.to_string()),
    },
    Setting {
        key: "algebraic-bound",
        read: |o, v| read_into(&mut o.algebraic_bound, v, |_| true),
        show: Some(|p| p.algebraic_bound.to_string()),
    },
    Setting {
        key: "region",
        read: |o, v| {
            read_into(&mut o.region_bound, v, |&bound: &i64| {
                bound > 0 && (bound as u64).is_power_of_two()
            })
        },
        show: Some(|p| p.region.to_string()),
    },
    Setting {
        key: "rows",
        read: |o, v| read_into(&mut o.rows, v, |&rows| rows > 0),
        show: Some(|p| p.rows.to_string()),
    },
    Setting {
        key: "q-lower",
        read: |o, v| read_into(&mut o.q_lower, v, |_| true),
        show: Some(|p| p.q_lower.to_string()),
    },
    Setting {
        key: "rational-cap",
        read: |o, v| read_into(&mut o.rational_cap, v, |_| true),
        show: Some(|p| p.rational_cap.to_string()),
    },
    Setting {
        key: "algebraic-cap",
        read: |o, v| read_into(&mut o.algebraic_cap, v, |_| true),
        show: Some(|p| p.algebraic_cap.to_string()),
    },
    Setting {
        key: "pair-bits",
        read: |o, v| read_into(&mut o.pair_bits, v, |_| true),
        show: Some(|p| p.pair_bits.to_string()),
    },
    Setting {
        key: "tolerance",
        read: |o, v| read_into(&mut o.tolerance, v, |_| true),
        show: Some(|p| p.tolerance.to_string()),
    },
    Setting {
        key: "floor",
        read: |o, v| read_into(&mut o.floor, v, |_| true),
        show: Some(|p| p.floor.to_string()),
    },
    Setting {
        key: "merge-bound",
        read: |o, v| read_into(&mut o.merge_bound, v, |_| true),
        show: Some(|p| p.merge_bound.to_string()),
    },
    Setting {
        key: "roots",
        read: |o, v| read_into(&mut o.roots, v, |&roots| roots > 0),
        show: None,
    },
    Setting {
        key: "solver",
        read: |o, v| {
            o.solver = Some(match v {
                "lanczos" => Solver::Lanczos,
                "wiedemann" => Solver::Wiedemann,
                _ => return false,
            });
            true
        },
        show: None,
    },
    Setting {
        key: "search-leading-max",
        read: |o, v| read_into(&mut o.search_leading_max, v, |_| true),
        show: None,
    },
    Setting {
        key: "search-leading-min",
        read: |o, v| read_into(&mut o.search_leading_min, v, |_| true),
        show: None,
    },
    Setting {
        key: "search-leading-step",
        read: |o, v| read_into(&mut o.search_leading_step, v, |&step| step > 0),
        show: None,
    },
    Setting {
        key: "search-keep",
        read: |o, v| read_into(&mut o.search_keep, v, |_| true),
        show: None,
    },
    Setting {
        key: "search-root-optimize",
        read: |o, v| read_into(&mut o.search_root_optimize, v, |_| true),
        show: None,
    },
    Setting {
        key: "search-prime-bound",
        read: |o, v| read_into(&mut o.search_prime_bound, v, |_| true),
        show: None,
    },
    Setting {
        key: "search-special-primes",
        read: |o, v| read_into(&mut o.search_special_primes, v, |_| true),
        show: None,
    },
    Setting {
        key: "search-special-first",
        read: |o, v| read_into(&mut o.search_special_first, v, |_| true),
        show: None,
    },
    Setting {
        key: "search-degree",
        read: |o, v| {
            read_into(&mut o.search_degree, v, |&degree| {
                degree >= MIN_SEARCH_DEGREE
            })
        },
        show: None,
    },
];

/// The settings a published plan may carry besides the ones it chooses: how
/// the run's later stages go, which an expert may choose and the schedule
/// has no value for in the plan.
pub const PLAN_OPTIONAL_KEYS: [&str; 2] = ["roots", "solver"];

/// Every key `--set` takes, in the table's order.
pub fn setting_keys() -> impl Iterator<Item = &'static str> {
    SETTINGS.iter().map(|setting| setting.key)
}

/// The keys of a published plan's parameters, in [`plan_settings`]' order.
pub fn plan_keys() -> impl Iterator<Item = &'static str> {
    SETTINGS
        .iter()
        .filter(|setting| setting.show.is_some())
        .map(|setting| setting.key)
}

/// Reads one `KEY=VALUE` override into the set, reporting whether it was
/// understood. An unknown key or bad value is refused, not ignored, so a
/// measurement never silently runs the schedule instead.
pub fn apply_override(overrides: &mut SieveOverrides, setting: &str) -> bool {
    let Some((key, value)) = setting.split_once('=') else {
        return false;
    };
    SETTINGS
        .iter()
        .find(|setting| setting.key == key)
        .is_some_and(|setting| (setting.read)(overrides, value))
}

/// The plan as a worker and its coordinator hold it: the pair and every
/// chosen setting.
pub struct Plan {
    /// The pair.
    pub pair: PolynomialPair,
    /// The settings, every one chosen.
    pub overrides: SieveOverrides,
}

/// The plan from its two files, or why not: each read, the pair parsed
/// for `n` and every chosen setting given ([`read_plan_settings`]).
///
/// # Errors
///
/// A file that cannot be read, a pair that does not parse for `n`, or a
/// setting missing or malformed, each saying which file.
pub fn read_plan_files(pair: &Path, parameters: &Path, n: &rump::BigUint) -> Result<Plan, String> {
    let read = |path: &Path| {
        std::fs::read_to_string(path)
            .map_err(|error| format!("the plan's `{}`: {error}", path.display()))
    };
    let parsed = PolynomialPair::parse_cado(&read(pair)?, n)
        .map_err(|error| format!("the plan's `{}`: {error}", pair.display()))?;
    let overrides = read_plan_settings(&read(parameters)?)
        .map_err(|why| format!("the plan's `{}`: {why}", parameters.display()))?;
    Ok(Plan {
        pair: parsed,
        overrides,
    })
}

/// The plan kept in `directory`, an attempt's output directory, by its two
/// files ([`PAIR`] and [`PARAMETERS`]).
///
/// # Errors
///
/// [`read_plan_files`]'s.
pub fn read_plan_directory(directory: &Path, n: &rump::BigUint) -> Result<Plan, String> {
    read_plan_files(&directory.join(PAIR), &directory.join(PARAMETERS), n)
}

/// A published plan's parameters, or why not: each of [`plan_keys`] exactly
/// once, any of [`PLAN_OPTIONAL_KEYS`] at most once, and nothing else. A
/// missing value is refused, not filled from the schedule, so the plan run
/// is the plan chosen.
///
/// # Errors
///
/// The first line not a plan setting, a key given twice, or the keys missing.
pub fn read_plan_settings(text: &str) -> Result<SieveOverrides, String> {
    let mut read = SieveOverrides::default();
    let mut seen = Vec::new();
    for setting in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let key = setting.split_once('=').map_or(setting, |(key, _)| key);
        if !plan_keys().any(|k| k == key) && !PLAN_OPTIONAL_KEYS.contains(&key) {
            return Err(format!("`{setting}` is not a plan setting"));
        }
        if seen.contains(&key) {
            return Err(format!("`{key}` is given twice"));
        }
        if !apply_override(&mut read, setting) {
            return Err(format!("`{setting}` is not a value `{key}` takes"));
        }
        seen.push(key);
    }
    let missing: Vec<&str> = plan_keys().filter(|key| !seen.contains(key)).collect();
    if missing.is_empty() {
        Ok(read)
    } else {
        Err(format!("the plan does not give {}", missing.join(", ")))
    }
}

/// The chosen parameters as `KEY=VALUE` lines, shared by `--plan` and
/// `--work`.
#[must_use]
pub fn plan_settings(plan: &SievePlan) -> Vec<String> {
    SETTINGS
        .iter()
        .filter_map(|setting| Some(format!("{}={}", setting.key, setting.show?(plan))))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rump::BigUint;

    /// A published plan is read whole or refused: the round trip gives every
    /// chosen value, the optional settings pass, and a missing, unknown or
    /// repeated key, or an empty file, is refused by name.
    #[test]
    fn a_published_plan_is_read_whole_or_refused() {
        let text = [
            "rational-bound=6000",
            "algebraic-bound=4000",
            "region=256",
            "rows=32",
            "q-lower=4001",
            "rational-cap=96000",
            "algebraic-cap=64000",
            "pair-bits=0",
            "tolerance=6",
            "floor=30",
            "merge-bound=16",
        ];
        assert_eq!(
            text.map(|line| line.split('=').next().expect("a key"))
                .to_vec(),
            plan_keys().collect::<Vec<_>>()
        );
        let read = read_plan_settings(&text.join("\n")).expect("complete");
        assert_eq!(read.rows, Some(32));
        assert_eq!(read.rational_cap, Some(96_000));
        let with_roots = format!("{}\nroots=4\nsolver=wiedemann", text.join("\n"));
        assert_eq!(
            read_plan_settings(&with_roots).expect("optional").roots,
            Some(4)
        );
        for (missing, key) in plan_keys().enumerate() {
            let partial: Vec<&str> = text
                .iter()
                .enumerate()
                .filter(|&(at, _)| at != missing)
                .map(|(_, line)| *line)
                .collect();
            let why = read_plan_settings(&partial.join("\n")).expect_err("one missing");
            assert!(why.contains(key), "{why}");
        }
        assert!(read_plan_settings("").is_err(), "an empty plan");
        let unknown = format!("{}\nsearch-keep=8", text.join("\n"));
        assert!(read_plan_settings(&unknown).is_err(), "a search setting");
        let twice = format!("{}\nrows=64", text.join("\n"));
        assert!(read_plan_settings(&twice)
            .expect_err("twice")
            .contains("twice"));
    }

    /// Every setting's value is checked as its key says: a region that is
    /// not a power of two, a count of none, a degree below the search's
    /// floor and a solver by another name are refused, and nothing else
    /// moves.
    #[test]
    fn a_value_a_key_does_not_take_is_refused() {
        for setting in [
            "region=100",
            "region=0",
            "rows=0",
            "roots=0",
            "search-leading-step=0",
            "search-degree=2",
            "solver=gauss",
            "tolerance=x",
            "unknown=1",
            "no-value",
        ] {
            let mut overrides = SieveOverrides::default();
            assert!(!apply_override(&mut overrides, setting), "{setting}");
            assert_eq!(overrides, SieveOverrides::default(), "{setting}");
        }
        let mut overrides = SieveOverrides::default();
        for setting in ["region=128", "search-degree=3", "solver=lanczos", "roots=2"] {
            assert!(apply_override(&mut overrides, setting), "{setting}");
        }
        assert_eq!(overrides.region_bound, Some(128));
        assert_eq!(overrides.search_degree, Some(3));
        assert_eq!(overrides.solver, Some(Solver::Lanczos));
        assert_eq!(overrides.roots, Some(2));
    }

    #[test]
    fn chosen_large_prime_settings_replace_the_starting_settings() {
        let n = BigUint::from_u64(8_051);
        let pair = PolynomialPair::parse_cado("c0: 51\nc1: 0\nc2: 0\nc3: 1\nY0: -20\nY1: 1\n", &n)
            .expect("20^3 + 51 = 8051");
        let plan = SievePlan {
            pair,
            rational_bound: 27_464_603,
            algebraic_bound: 19_617_574,
            region: 8_192,
            rows: 4_176,
            q_lower: 3_138_811,
            rational_cap: 8 << 27,
            algebraic_cap: 16 << 27,
            pair_bits: 26,
            tolerance: 3,
            floor: 30,
            merge_bound: 25,
        };
        let mut overrides = SieveOverrides {
            rational_cap: Some(32),
            algebraic_cap: Some(64),
            pair_bits: Some(0),
            tolerance: Some(9),
            ..SieveOverrides::default()
        };
        for setting in plan_settings(&plan) {
            assert!(apply_override(&mut overrides, &setting));
        }
        assert_eq!(
            overrides,
            SieveOverrides {
                rational_bound: Some(27_464_603),
                algebraic_bound: Some(19_617_574),
                region_bound: Some(8_192),
                rows: Some(4_176),
                q_lower: Some(3_138_811),
                rational_cap: Some(8 << 27),
                algebraic_cap: Some(16 << 27),
                pair_bits: Some(26),
                tolerance: Some(3),
                floor: Some(30),
                merge_bound: Some(25),
                ..SieveOverrides::default()
            }
        );
    }
}
