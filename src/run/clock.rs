//! The user seconds a process has spent, the currency of every receipt
//! (RUN-PROTOCOL.md, section 7): this
//! process's own user time, not its system time and not its children's.
//! Without a crate or unsafe code for `getrusage`, it is read from what the
//! system keeps: `/proc/self/stat` on Linux, in clock ticks, and `ps` on
//! macOS.

use std::process::Command;

/// The process's user seconds so far, or NaN where the system cannot say:
/// it survives subtraction and a receipt, so an unknown cost is never read
/// as a cost of nothing.
#[must_use]
pub fn user_seconds() -> f64 {
    read_user_seconds().unwrap_or(f64::NAN)
}

#[cfg(target_os = "linux")]
fn read_user_seconds() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let ticks = ticks_per_second()?;
    user_ticks(&stat).map(|user| user as f64 / ticks as f64)
}

/// The fourteenth field of `proc(5)`'s stat line, after the parenthesised
/// name, which may hold spaces: user time in clock ticks.
#[cfg(any(target_os = "linux", test))]
fn user_ticks(stat: &str) -> Option<u64> {
    let (_, after_name) = stat.rsplit_once(')')?;
    // The fields after the name begin with the state, field 3.
    after_name
        .split_whitespace()
        .nth(14 - 3)
        .and_then(|field| field.parse().ok())
}

/// `CLK_TCK`, read once from `getconf`: a positive count, or `None` where
/// `getconf` failed or said otherwise.
#[cfg(target_os = "linux")]
fn ticks_per_second() -> Option<u64> {
    use std::sync::OnceLock;
    static TICKS: OnceLock<Option<u64>> = OnceLock::new();
    *TICKS.get_or_init(|| {
        let output = Command::new("getconf").arg("CLK_TCK").output().ok()?;
        if !output.status.success() {
            return None;
        }
        String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse()
            .ok()
            .filter(|&ticks| ticks > 0)
    })
}

#[cfg(target_os = "macos")]
fn read_user_seconds() -> Option<f64> {
    let output = Command::new("ps")
        .args(["-o", "utime=", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    parse_ps_time(String::from_utf8_lossy(&output.stdout).trim())
}

/// `ps`'s time, `[[H:]M:]S[.ss]`, each part a finite count.
#[cfg(any(target_os = "macos", test))]
fn parse_ps_time(text: &str) -> Option<f64> {
    let mut seconds = 0.0;
    for part in text.split(':') {
        let part = part.trim().parse::<f64>().ok()?;
        if !part.is_finite() || part < 0.0 {
            return None;
        }
        seconds = seconds * 60.0 + part;
    }
    (!text.is_empty()).then_some(seconds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_seconds_are_read_and_do_not_go_down() {
        let before = user_seconds();
        let mut spin = 0u64;
        for i in 0..5_000_000u64 {
            spin = spin.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(i);
        }
        assert!(spin != 1, "the work is not optimised away");
        let after = user_seconds();
        assert!(after >= before, "{before} then {after}");
        assert!(after >= 0.0);
    }

    #[test]
    fn stat_lines_and_ps_times_are_read() {
        let stat = "12345 (factor run work) S 1 1 1 0 -1 4194560 100 0 0 0 4200 17 0 0 20 0 1 0 1000 1 2 3";
        assert_eq!(user_ticks(stat), Some(4200));
        assert_eq!(user_ticks("garbage"), None);
        assert_eq!(parse_ps_time("0:00.01"), Some(0.01));
        assert_eq!(parse_ps_time("12:34.50"), Some(754.5));
        assert_eq!(parse_ps_time("1:02:03"), Some(3723.0));
        assert_eq!(parse_ps_time(""), None);
        assert_eq!(parse_ps_time("x"), None);
        for wrong in ["-1", "1:-2", "inf", "NaN", "1:inf"] {
            assert_eq!(parse_ps_time(wrong), None, "`{wrong}`");
        }
    }
}
