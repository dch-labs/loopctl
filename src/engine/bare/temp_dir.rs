//! Session temp directories shared by every loop of one session.
//!
//! A loop's tool contexts write under `loopctl-{session_id}`, and a loop
//! resumed from a checkpoint writes under the same directory as the paused
//! loop it continues. Both loops are alive at once in a host that keeps the
//! paused one around, so neither may remove the directory on its own:
//! [`TempDirLease`] is each loop's hold on the directory, and the directory
//! is removed when the last lease on it drops.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};

use crate::error::recover_guard;

/// The live leases, one weak token per directory path.
///
/// A lease upgrades its path's token to share it with every other loop of
/// the session, and installs a fresh one when none is left; the map is
/// locked across a release's removal so a lease acquired after it can
/// only be a fresh one, never a hold on a directory about to disappear.
static LEASES: Mutex<Option<HashMap<PathBuf, Weak<()>>>> = Mutex::new(None);

/// A loop's hold on its session's temp directory.
///
/// Dropping the last lease on a path removes the directory; a lease that
/// drops while another loop still holds one leaves the directory and its
/// files in place, which is what keeps a resumed loop's files safe when
/// the paused loop is dropped first.
#[derive(Debug)]
pub(super) struct TempDirLease {
    /// The directory this lease is on.
    ///
    /// The session's `loopctl-{session_id}` path as the loop computed it;
    /// it is what the last lease removes, files included.
    path: PathBuf,

    /// The shared token counting the leases on that directory.
    ///
    /// One token per live directory, held strongly by every lease on it
    /// and weakly by the registry, so a lease can tell whether it is the
    /// last by counting the strong holds.
    token: Arc<()>,
}

impl TempDirLease {
    /// Take a lease on `path`, sharing it with every live lease on the
    /// same path.
    pub(super) fn acquire(path: PathBuf) -> Self {
        let mut leases = recover_guard(LEASES.lock());
        let leases = leases.get_or_insert_with(HashMap::new);
        let token = leases
            .get(&path)
            .and_then(Weak::upgrade)
            .unwrap_or_else(|| {
                let token = Arc::new(());
                leases.insert(path.clone(), Arc::downgrade(&token));
                token
            });
        Self { path, token }
    }
}

impl Drop for TempDirLease {
    /// Let this lease go, removing the directory when it was the last.
    ///
    /// The registry keeps a path while any lease on it is live, so a lease
    /// taken later joins the holders that remain rather than starting a
    /// count of its own beside them.
    fn drop(&mut self) {
        let Self { path, token } = self;
        let mut leases = recover_guard(LEASES.lock());
        let Some(leases) = leases.as_mut() else {
            return;
        };
        if Arc::strong_count(token) != 1 {
            return;
        }
        leases.remove(path.as_path());
        if let Err(e) = std::fs::remove_dir_all(&path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(
                path = %path.display(),
                error = %e,
                "failed to clean up session temp dir"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "loopctl-lease-test-{name}-{}",
            uuid::Uuid::new_v4()
        ))
    }

    #[test]
    fn the_directory_stays_until_the_last_lease_drops() {
        let dir = scratch_dir("shared");
        std::fs::create_dir_all(&dir).expect("the directory is created");
        std::fs::write(dir.join("kept"), b"still wanted").expect("a file lands");
        let paused = TempDirLease::acquire(dir.clone());
        let resumed = TempDirLease::acquire(dir.clone());

        drop(paused);
        assert!(
            dir.join("kept").exists(),
            "the paused loop's drop leaves the directory the resumed loop still holds"
        );
        drop(resumed);
        assert!(
            !dir.exists(),
            "the last lease removes the directory and its files"
        );
    }

    #[test]
    fn a_lease_taken_after_the_last_release_is_fresh() {
        let dir = scratch_dir("renewed");
        std::fs::create_dir_all(&dir).expect("the directory is created");
        let first = TempDirLease::acquire(dir.clone());
        drop(first);
        assert!(!dir.exists(), "the first lease was alone");

        std::fs::create_dir_all(&dir).expect("the directory is recreated");
        let second = TempDirLease::acquire(dir.clone());
        let third = TempDirLease::acquire(dir.clone());
        drop(second);
        assert!(dir.exists(), "a fresh lease is shared with the next one");
        let late = TempDirLease::acquire(dir.clone());
        drop(third);
        assert!(
            dir.exists(),
            "a lease taken while another is still live joins it instead of counting alone"
        );
        drop(late);
        assert!(!dir.exists());
    }
}
