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
use std::sync::Mutex;

use crate::error::recover_guard;

/// The live leases: how many hold each directory path.
///
/// A lease counts itself in when it is taken and out when it drops, each
/// under the lock, so the count is never a moment behind the leases it
/// describes. The map is locked across a release's removal too, so a
/// lease acquired after it can only be a fresh one, never a hold on a
/// directory about to disappear.
static LEASES: Mutex<Option<HashMap<PathBuf, usize>>> = Mutex::new(None);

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
    /// The session's `loopctl-{session_id}` path as the loop computed it.
    /// It is the key this lease is counted under, and what the last lease
    /// removes, files included.
    path: PathBuf,
}

impl TempDirLease {
    /// Take a lease on `path`, counted beside every live lease on the
    /// same path.
    ///
    /// The count is raised under the registry lock, so a lease taken
    /// while another is being released either joins the holders that
    /// remain or starts a fresh count on a directory already removed.
    pub(super) fn acquire(path: PathBuf) -> Self {
        let mut leases = recover_guard(LEASES.lock());
        let holders = leases
            .get_or_insert_with(HashMap::new)
            .entry(path.clone())
            .or_insert(0);
        *holders = holders.saturating_add(1);
        Self { path }
    }
}

impl Drop for TempDirLease {
    /// Let this lease go, removing the directory when it was the last.
    ///
    /// The count is the leases' own bookkeeping and this lease takes
    /// itself out of it here, under the registry lock: two last leases
    /// dropping at once cannot each see the other and stand down,
    /// because whichever gets in second finds no holders left. Nothing
    /// is left to the lease's fields to do afterwards.
    fn drop(&mut self) {
        let mut leases = recover_guard(LEASES.lock());
        let Some(leases) = leases.as_mut() else {
            return;
        };
        let Some(holders) = leases.get_mut(&self.path) else {
            return;
        };
        *holders = holders.saturating_sub(1);
        if *holders != 0 {
            return;
        }
        leases.remove(&self.path);
        if let Err(e) = std::fs::remove_dir_all(&self.path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            tracing::warn!(
                path = %self.path.display(),
                error = %e,
                "failed to clean up session temp dir"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::{Arc, Barrier};

    fn scratch_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "loopctl-lease-test-{name}-{}",
            uuid::Uuid::new_v4()
        ))
    }

    /// How many leases the registry counts on `path`, or `None` when it
    /// holds no entry for it.
    fn holders_of(path: &Path) -> Option<usize> {
        recover_guard(LEASES.lock())
            .as_ref()
            .and_then(|leases| leases.get(path).copied())
    }

    /// Drops `lease` on a thread of its own, once every waiter has
    /// reached `gate` — so two last leases drop at the same instant.
    fn drop_beside(lease: TempDirLease, gate: &Arc<Barrier>) -> std::thread::JoinHandle<()> {
        let gate = Arc::clone(gate);
        std::thread::spawn(move || {
            gate.wait();
            drop(lease);
        })
    }

    #[test]
    fn the_directory_stays_until_the_last_lease_drops() {
        let dir = scratch_dir("shared");
        std::fs::create_dir_all(&dir).expect("the directory is created");
        std::fs::write(dir.join("kept"), b"still wanted").expect("a file lands");
        let paused = TempDirLease::acquire(dir.clone());
        let resumed = TempDirLease::acquire(dir.clone());
        assert_eq!(
            holders_of(&dir),
            Some(2),
            "the registry counts both leases from the moment they are taken"
        );

        drop(paused);
        assert!(
            dir.join("kept").exists(),
            "the paused loop's drop leaves the directory the resumed loop still holds"
        );
        assert_eq!(holders_of(&dir), Some(1));
        drop(resumed);
        assert!(
            !dir.exists(),
            "the last lease removes the directory and its files"
        );
        assert_eq!(
            holders_of(&dir),
            None,
            "and takes the path's entry with it: no dead entry outlives the directory"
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

    #[test]
    fn the_registry_counts_exactly_the_live_leases() {
        let dir = scratch_dir("counted");
        std::fs::create_dir_all(&dir).expect("the directory is created");
        let first = TempDirLease::acquire(dir.clone());
        let second = TempDirLease::acquire(dir.clone());
        let third = TempDirLease::acquire(dir.clone());
        assert_eq!(holders_of(&dir), Some(3));

        drop(second);
        assert_eq!(
            holders_of(&dir),
            Some(2),
            "whichever lease drops takes itself out, not the one taken last"
        );
        assert!(dir.exists());
        drop(first);
        assert_eq!(holders_of(&dir), Some(1));
        assert!(
            dir.exists(),
            "one holder is still enough to keep the directory"
        );

        drop(third);
        assert_eq!(
            holders_of(&dir),
            None,
            "the last lease out takes the path's entry with it"
        );
        assert!(!dir.exists());
    }

    #[test]
    fn the_last_two_leases_dropped_at_once_remove_the_directory() {
        // The paused and the resumed loop dropped from two threads in the
        // same instant: whichever lease's drop gets through the registry
        // second must find itself the last, every time. A check that
        // looked to the other lease's token instead of the registry's
        // count loses this only in a narrow window — about one round in
        // a thousand here, wider under load — so the loop is long, and
        // such a regression fails nearly every run.
        let rounds = 4_000;
        for round in 0..rounds {
            let dir = scratch_dir(&format!("together-{round}"));
            std::fs::create_dir_all(&dir).expect("the directory is created");
            std::fs::write(dir.join("kept"), b"still wanted").expect("a file lands");
            let paused = TempDirLease::acquire(dir.clone());
            let resumed = TempDirLease::acquire(dir.clone());
            let gate = Arc::new(Barrier::new(3));

            let first = drop_beside(paused, &gate);
            let second = drop_beside(resumed, &gate);
            gate.wait();
            first.join().expect("the first dropper finishes");
            second.join().expect("the second dropper finishes");

            assert!(
                !dir.exists(),
                "round {round}: two last leases dropped together leave no directory behind"
            );
            assert_eq!(
                holders_of(&dir),
                None,
                "round {round}: and no entry in the registry"
            );
        }
    }

    #[test]
    fn a_lease_taken_as_the_last_one_drops_ends_clean() {
        // A loop resumed exactly as the paused loop is dropped. The
        // registry lock makes the two one after the other — the new lease
        // either joins the old count or starts a fresh one on a directory
        // already removed — and either way nothing outlives the last of
        // them.
        let rounds = 500;
        for round in 0..rounds {
            let dir = scratch_dir(&format!("racing-{round}"));
            std::fs::create_dir_all(&dir).expect("the directory is created");
            let paused = TempDirLease::acquire(dir.clone());
            let gate = Arc::new(Barrier::new(3));

            let dropper = drop_beside(paused, &gate);
            let taker = {
                let gate = Arc::clone(&gate);
                let taken = dir.clone();
                std::thread::spawn(move || {
                    gate.wait();
                    TempDirLease::acquire(taken)
                })
            };
            gate.wait();
            dropper.join().expect("the dropper finishes");
            let resumed = taker.join().expect("the taker finishes");
            assert_eq!(
                holders_of(&dir),
                Some(1),
                "round {round}: the resumed loop is the one holder left"
            );

            drop(resumed);
            assert!(
                !dir.exists(),
                "round {round}: the last lease removes the directory"
            );
            assert_eq!(holders_of(&dir), None, "round {round}: and its entry");
        }
    }
}
