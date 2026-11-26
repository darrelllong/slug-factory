//! What the store asks of a file system: its free space, read once for the
//! allowance (RUN-PROTOCOL.md, section 6), and its directories made durable
//! and brought into view. The standard library has no call for free space,
//! this crate takes no crate and no unsafe code for one, so it comes from
//! `df -P -k`, whose form POSIX fixes.

use std::io;
use std::path::Path;
use std::process::Command;

/// The bytes free to an unprivileged writer on the file system `path` is
/// on, from the last line of `df -P -k PATH`.
///
/// # Errors
///
/// `df` could not be run, or said nothing of the path.
pub fn free(path: &Path) -> io::Result<u64> {
    let output = Command::new("df").arg("-P").arg("-k").arg(path).output()?;
    if !output.status.success() {
        return Err(io::Error::other(format!(
            "df {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let line = text
        .lines()
        .last()
        .ok_or_else(|| io::Error::other("df printed nothing"))?;
    parse_df(line).ok_or_else(|| io::Error::other(format!("df said `{line}`")))
}

/// The free bytes of one `df -P -k` line, `source total used free capacity
/// mount`: the source and the mount may hold spaces, so the capacity is the
/// first field ending in `%` that three counts precede, and the free
/// kilobytes are the count just before it. A source whose own words are
/// three counts and a percentage is read wrong; nothing in the line could
/// tell it apart.
fn parse_df(line: &str) -> Option<u64> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    let count = |field: &str| field.parse::<u64>().ok();
    let free = fields.windows(4).find_map(|window| {
        let [total, used, free, capacity] = window else {
            return None;
        };
        (capacity.ends_with('%') && count(total).is_some() && count(used).is_some())
            .then(|| count(free))
            .flatten()
    })?;
    free.checked_mul(1024)
}

/// The directory's entries made durable: the renames into it reach the
/// disk before the caller goes on.
///
/// # Errors
///
/// The directory could not be opened or synced.
pub fn sync_directory(directory: &Path) -> io::Result<()> {
    std::fs::File::open(directory)?.sync_all()
}

/// What another host made under `directory` brought into view. An NFS
/// client may answer a lookup from its cache of names it has found absent
/// until the directory is read, every entry of it; so a name a worker has just made
/// is looked for only
/// after this. A workaround for that behaviour, observed on one client, not
/// a guarantee every file system needs or honours.
///
/// # Errors
///
/// The directory could not be read.
pub fn refresh(directory: &Path) -> io::Result<()> {
    for entry in std::fs::read_dir(directory)? {
        entry?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_temporary_directory_has_room() {
        assert!(free(&std::env::temp_dir()).expect("df reads it") > 0);
    }

    #[test]
    fn a_missing_path_is_an_error() {
        assert!(free(Path::new("/no/such/path/at/all")).is_err());
    }

    #[test]
    fn df_lines_are_read_past_spaces() {
        assert_eq!(parse_df("/dev/sda1 1000 400 600 40% /"), Some(600 * 1024));
        assert_eq!(
            parse_df("nas:/my volume 1000 400 600 40% /mnt/with space"),
            Some(600 * 1024)
        );
        assert_eq!(parse_df("no capacity here"), None);
        assert_eq!(
            parse_df("nas:/50% 1000 400 600 40% /"),
            Some(600 * 1024),
            "a percentage in the source"
        );
        assert_eq!(parse_df("/dev/sda1 1000 x 600 40% /"), None);
    }

    #[test]
    fn a_directory_can_be_synced() {
        sync_directory(&std::env::temp_dir()).expect("the directory syncs");
    }
}
