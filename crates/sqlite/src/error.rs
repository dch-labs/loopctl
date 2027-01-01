//! The crate's one error type, [`SqliteMemoryError`].
//!
//! Every fallible entry point of the crate raises it — the memory store
//! ([`SqliteMemoryStore`](crate::SqliteMemoryStore)) and, behind the
//! `sqlite-vec` feature, the vector index (`SqliteVectorIndex`). Contention
//! keeps a variant of its own, [`Busy`](SqliteMemoryError::Busy), so a host
//! can tell a lock worth retrying from a failure that is not, and the
//! `LoopError` conversion at the trait boundary keeps that split.

use loopctl::error::LoopError;

/// Errors raised by [`SqliteMemoryStore`](crate::SqliteMemoryStore) and by
/// the crate's vector index (`SqliteVectorIndex`, feature `sqlite-vec`).
///
/// The constructors of both types return this type directly, so a host
/// setting up its store sees the concrete cause; the `LoopMemory` and
/// `VectorIndex` trait methods convert to [`LoopError::Memory`] (or
/// [`LoopError::MemoryBusy`]) at the boundary, where the trait's error type
/// is fixed.
#[derive(Debug, thiserror::Error)]
pub enum SqliteMemoryError {
    /// A SQLite operation failed.
    ///
    /// Wraps the `rusqlite` error verbatim — schema bootstrap, statement
    /// execution, or a row conversion failure. A lock the operation's
    /// busy budget could not win is [`Busy`](Self::Busy) instead, so a
    /// host can tell contention from everything here.
    #[error("sqlite error: {0}")]
    Sqlite(#[source] rusqlite::Error),

    /// Serializing or deserializing an entry failed.
    ///
    /// Entry tags and categories round-trip through JSON text columns;
    /// a malformed value there surfaces as this variant rather than a
    /// raw SQLite type error.
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    /// A stored row does not decode into a valid entry or vector.
    ///
    /// A memory entry's `id` is not a UUID, its `category` is not one of the
    /// known names, or — through the vector index — a stored id is not a
    /// UUID or its vector is not the index's dimension: damage only an
    /// external writer can introduce, since this crate writes only valid
    /// values.
    #[error("invalid stored entry: {0}")]
    InvalidEntry(String),

    /// The blocking worker running a database operation did not
    /// complete.
    ///
    /// Database work runs on `tokio::task::spawn_blocking`; this is a
    /// panic inside that worker, a task the runtime cancelled, or an
    /// operation its caller abandoned before it took the connection —
    /// reported like any other store failure rather than poisoning the
    /// caller's poll. An abandoned operation's result is never observed,
    /// since the caller that would have read it is gone.
    #[error("the database worker task failed: {0}")]
    Worker(String),

    /// Another writer holds the database's lock, and the wait ran out.
    ///
    /// `SQLITE_BUSY` and `SQLITE_LOCKED` after the operation's busy
    /// budget — five seconds for a write, a tenth of a second for a
    /// retrieval's stamps. Contention rather than damage: the store is
    /// intact, and the same operation succeeds once the other writer
    /// lets go, so a host retries this with backoff where it would not
    /// retry a [`Sqlite`](Self::Sqlite) failure. The store holds no
    /// retry of its own, so the decision stays the host's.
    #[error("the database is locked by another writer: {0}")]
    Busy(String),

    /// The file holds a vector index this open cannot adopt.
    ///
    /// Raised by the vector index's `open` before anything is written: the
    /// requested dimension is outside the range `sqlite-vec` indexes, or the
    /// file already carries an index whose schema version, dimension or
    /// metric disagrees with the one asked for, or carries half of the
    /// metadata-and-table set, or a `vector_index_vectors` or
    /// `vector_index_unscored` that is not the table this build writes.
    /// Nothing is written before the decision, so a refused open leaves the
    /// existing data — and the file's journal mode — exactly as it was.
    #[error("incompatible vector index: {0}")]
    IncompatibleIndex(String),

    /// The embedded `sqlite-vec` extension is not usable on the connection.
    ///
    /// Raised by the vector index's `open`: the extension's entry point
    /// answered a non-zero SQLite code, or its
    /// `vec_version()` did not answer with a version string. The extension
    /// is statically linked, so this is a build or ABI problem rather than a
    /// missing file — there is no extension path to configure and nothing is
    /// downloaded at run time.
    #[error("the sqlite-vec extension is unavailable: {0}")]
    ExtensionUnavailable(String),
}

impl From<rusqlite::Error> for SqliteMemoryError {
    fn from(error: rusqlite::Error) -> Self {
        let contention = matches!(
            error.sqlite_error_code(),
            Some(rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked)
        );
        if contention {
            Self::Busy(error.to_string())
        } else {
            Self::Sqlite(error)
        }
    }
}

impl From<SqliteMemoryError> for LoopError {
    fn from(error: SqliteMemoryError) -> Self {
        match error {
            SqliteMemoryError::Busy(_) => LoopError::MemoryBusy {
                backend: "loopctl-sqlite".to_string(),
            },
            other => LoopError::Memory(format!("sqlite memory store: {other}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SqliteMemoryError;

    #[test]
    fn a_sqlite_failure_keeps_its_source_and_a_busy_one_is_its_own_variant() {
        let failure = rusqlite::Error::InvalidParameterName("missing".to_string());
        let error = SqliteMemoryError::from(failure);
        assert!(
            matches!(error, SqliteMemoryError::Sqlite(_)),
            "an ordinary SQLite failure stays the Sqlite variant"
        );
        let source = std::error::Error::source(&error).expect("the rusqlite error is the source");
        assert_eq!(
            source.to_string(),
            "Invalid parameter name: missing",
            "a consumer that walks the chain reaches the driver's own words"
        );
        assert!(
            matches!(
                error,
                SqliteMemoryError::Sqlite(rusqlite::Error::InvalidParameterName(_))
            ),
            "and the variant still carries the typed error for a match"
        );
    }
}
