//! Embedded SQLite vector index — `sqlite-vec` behind a database file.
//!
//! [`SqliteVectorIndex`] implements loopctl's [`VectorIndex`] over a local
//! SQLite database: vectors live in a `vec0` virtual table of the
//! **statically linked** [`sqlite-vec`](https://github.com/asg017/sqlite-vec)
//! extension, and nearest-neighbour search runs *inside* SQLite — either
//! through the extension's `KNN` operator or, past its `k` ceiling, through
//! its scalar cosine distance sorted by SQLite. Either way the whole set is
//! never fetched into Rust: what crosses the boundary is the candidate rows,
//! bounded by `k`.
//!
//! # Example
//!
//! Add `loopctl-sqlite` with the `sqlite-vec` feature. The extension is
//! embedded — no download, no extension path, no service, no API key — and
//! the C source is built by the `cc` crate, so a C compiler is needed at
//! build time:
//!
//! ```toml
//! [dependencies]
//! loopctl = { version = "0.7", features = ["vector_memory"] }
//! loopctl-sqlite = { version = "0.7", features = ["sqlite-vec"] }
//! ```
//!
//! ```
//! use loopctl::memory::vector::{Embedding, VectorIndex};
//! use loopctl_sqlite::SqliteVectorIndex;
//! use uuid::Uuid;
//!
//! # tokio::runtime::Runtime::new().unwrap().block_on(async {
//! # let path = std::env::temp_dir().join(format!("loopctl-doctest-{}.db", std::process::id()));
//! let index = SqliteVectorIndex::open(&path, 3)?;
//! let id = Uuid::new_v4();
//! index.add(id, Embedding::from_slice(&[0.1, 0.9, 0.0])).await?;
//! let hits = index.search(&Embedding::from_slice(&[0.0, 1.0, 0.0]), 5).await?;
//! assert_eq!(hits.first().map(|hit| hit.id), Some(id));
//! # let _ = std::fs::remove_file(&path);
//! # Ok::<(), loopctl::error::LoopError>(())
//! # });
//! ```
//!
//! Run the bundled example (writes vectors, drops the handle, reopens and
//! searches):
//!
//! ```text
//! cargo run -p loopctl-sqlite --features sqlite-vec --example vector_index
//! ```
//!
//! # Search: exact, not approximate
//!
//! Every query is answered **exactly**: `vec0` is a flat index, so its KNN
//! operator scores every stored row and returns the true `k` nearest — there
//! is no graph, no quantization, no recall ceiling. The work is O(n) per
//! query inside the extension, exactly like
//! [`LinearVectorIndex`](loopctl::memory::vector::LinearVectorIndex), with
//! the scan in C over chunked blobs instead of a Rust `Vec`. Reach for
//! [`loopctl-hnsw`](https://docs.rs/loopctl-hnsw) when the collection
//! outgrows a brute-force scan and approximate recall is an acceptable
//! trade; reach for this when the durable, file-backed, exact answer is what
//! matters.
//!
//! The extension's cosine **distance** is `1 - similarity` (its
//! `distance_metric=cosine` column and its `vec_distance_cosine` function
//! both report it, in `0.0..=2.0`), and the score the trait asks for is the
//! similarity itself. Rather than take `1 - distance` on faith, candidate
//! rows come back with their stored vectors and are rescored with
//! [`cosine_similarity`] in Rust — the function the reference index scores
//! with, which also clamps to `-1.0..=1.0` and gives an undefined cosine
//! `0.0` — and then ordered by descending score with an ascending id
//! tiebreak. Scores, ordering and ids therefore match `LinearVectorIndex` to
//! within **`1e-6`** (the rounding of the store-time rescaling described
//! below) instead of inheriting the extension's own `f32` accumulation.
//!
//! One regime differs, and it is worth naming: `cosine_similarity` rescales
//! both vectors by their joint largest component, so a pair whose magnitudes
//! differ by more than about `1e19` — a stored `[1e30, 0.0]` answered against
//! a `[1.0, 0.0]` query — underflows its norms and scores `0.0` there. This
//! index stores and rescores each vector in its own scale, so it reports the
//! true cosine (`1.0`) instead. Both answers are finite and deterministic;
//! they part company only at that magnitude ratio, which no embedding model
//! of the sort this layer serves produces.
//!
//! # What is stored, and what survives a restart
//!
//! Three tables, all prefixed `vector_index_` so they coexist with
//! [`SqliteMemoryStore`](crate::SqliteMemoryStore) in the same file (see the
//! `schema` module):
//!
//! - `vector_index_meta` — schema version, dimension and metric.
//! - `vector_index_vectors` — the `vec0` table: one `FLOAT[dim]` row per id.
//! - `vector_index_unscored` — ids of zero-norm and non-finite vectors,
//!   which have no direction and score `0.0` against everything.
//!
//! Each vector is stored **rescaled by its largest absolute component**
//! (cosine is scale-invariant, so no similarity changes), which keeps every
//! component inside `-1.0..=1.0` and the extension's `f32` accumulation from
//! ever overflowing or underflowing — the same robustness
//! `cosine_similarity` gets from its own rescaling. Ids are the entries'
//! `Uuid`s in canonical hyphenated form, preserved losslessly, and the
//! `vec0` table takes that text as its primary key — the extension emulates
//! one over its integer rowid — so there is no separate id-mapping table to
//! keep in step: the id *is* the vector row's key. The id, its vector row
//! and its unscored row are written in one transaction, so a replace can
//! never leave a stale vector behind.
//!
//! **Reopening the index restores vectors and ids — nothing else.** The
//! `VectorIndex` trait carries no payload, so `VectorMemoryStore` (loopctl's
//! `vector_memory` feature) holds its
//! [`MemoryEntry`](loopctl::memory::MemoryEntry) payloads (text, category,
//! tags, relevance, access counts) in memory and joins matches to them by
//! id: after a restart, a store built over a reopened index joins its
//! *empty* payload map to the matches and returns nothing, however intact
//! the vectors are. Durable semantic recall therefore needs the caller to
//! keep the payloads durably too — for example in a
//! [`SqliteMemoryStore`](crate::SqliteMemoryStore) in the same file, keyed by
//! the same `Uuid` — and the restore path is
//! `VectorMemoryStore::store`: re-storing a payload under its original id
//! re-embeds it and upserts over the vector the index already holds, so the
//! payload map and the vectors meet again under one id. A caller that needs
//! only the index's answers can instead read the ids and scores this type
//! returns and join them to its own durable records by id, without a
//! `VectorMemoryStore` at all. Reopening this index is what makes the
//! *vectors* survive; it is not, on its own, a durable semantic memory.
//!
//! # Writer model
//!
//! One `rusqlite` connection per index, behind a mutex, in WAL mode with
//! `synchronous = NORMAL` and a five-second busy timeout — the
//! [`SqliteMemoryStore`](crate::SqliteMemoryStore) shape, but simpler: no
//! abandonment fence and no write-lock probe. The rules that follow:
//!
//! - The index is `Send + Sync` and safe to share as
//!   `Arc<dyn VectorIndex>`. Every mutation is a `BEGIN IMMEDIATE`
//!   transaction, so writers serialize; readers see a consistent snapshot.
//! - Database work runs on `tokio::task::spawn_blocking` inside a tokio
//!   runtime and on the polling thread outside one. No synchronous lock is
//!   ever held across an `await`: the connection mutex is taken and released
//!   inside the blocking closure.
//! - `len` is synchronous by the trait's shape and takes the connection
//!   directly, counting rows in the database; on a failure it reports the
//!   last count a committed write through this handle produced. Call it
//!   between operations rather than while a write is in flight on a
//!   single-threaded runtime.
//! - Several indexes, or several processes, may open the same file: SQLite's
//!   locking coordinates them (WAL readers never block the writer), and a
//!   writer that meets a held lock waits up to the busy timeout and then
//!   fails with [`LoopError::MemoryBusy`] rather than retrying forever. The
//!   count `len` reads is always the database's, so another handle's commits
//!   are visible to it.
//! - A mutation whose caller drops the future after it reached the database
//!   still commits: the write is a transaction, and nothing aborts it once
//!   it holds the lock. Nothing here reads back a timed-out write.
//!
//! # Limits
//!
//! - **Dimension**: `1..=8192`, the ceiling `sqlite-vec` declares a `vec0`
//!   column for. Checked before any DDL is built.
//! - **`k`**: the KNN operator refuses `k` above 4096
//!   (`SQLITE_VEC_VEC0_K_MAX`). A larger `k` is not truncated: the search
//!   switches to the extension's scalar `vec_distance_cosine` ranked inside
//!   SQLite, which is exact for any `k` and still returns at most `k` rows
//!   to Rust.
//! - **Ties at the `k`-th boundary**: rows with equal scores are ordered by
//!   id among the candidates the query returned; when a tie straddles the
//!   boundary, *which* tied ids make the cut is decided by the extension's
//!   own ordering, not by id. Ask for a larger `k` when the exact cut
//!   matters.
//! - **Unscored vectors**: a zero-norm or non-finite vector is kept in
//!   `vector_index_unscored` and scored `0.0` against every query — matching
//!   `cosine_similarity`, and the reason such rows never reach the extension,
//!   which would rank their `NaN` distance first.
//! - **Platforms**: the extension is C compiled by the `cc` crate and linked
//!   statically into the binary; SQLite comes from `rusqlite`'s `bundled`
//!   feature, so no system library is needed either — but a C compiler for
//!   the *target* is, which is what a cross build of this feature needs
//!   too. Verified on Linux `x86_64`; the `cc` crate covers macOS and MSVC,
//!   neither exercised here, and the crate's `make ci` legs run the feature
//!   on the host target only.
//! - **`sqlite-vec` version**: `0.1.9`. The extension's version is read back
//!   from every opened connection (`vec_version`) and verified before any
//!   statement runs.
//!
//! [`VectorIndex`]: loopctl::memory::vector::VectorIndex
//! [`cosine_similarity`]: loopctl::memory::vector::cosine_similarity
//! [`LoopError::MemoryBusy`]: loopctl::error::LoopError::MemoryBusy

mod encode;
mod schema;

use std::cmp::Ordering;
use std::future::Future;
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use loopctl::error::{LoopError, recover_guard};
use loopctl::memory::vector::{Embedding, VectorIndex, VectorMatch};
use rusqlite::{Connection, TransactionBehavior, params};
use uuid::Uuid;

use crate::error::SqliteMemoryError;
use crate::vector::encode::{Prepared, score};
use crate::vector::schema::{
    COUNT_ROWS, DELETE_UNSCORED, DELETE_VECTOR, INSERT_UNSCORED, INSERT_VECTOR,
    SELECT_EXACT_RANKED, SELECT_IDS_IN_ORDER, SELECT_KNN, SELECT_UNSCORED_IDS,
};

/// How long a statement waits for another connection's lock.
///
/// Installed on the connection with `sqlite3_busy_timeout`, so a writer that
/// meets a held lock waits rather than failing at once, and a lock that
/// never releases surfaces as [`SqliteMemoryError::Busy`] — the crate's typed
/// contention error, mapped to [`LoopError::MemoryBusy`] at the trait
/// boundary — rather than an unbounded wait.
const BUSY_TIMEOUT: Duration = Duration::from_millis(5000);

/// How long one retry of the journal-mode switch waits before trying again.
///
/// Short enough that a released lock is taken up almost at once, long enough
/// that the wait does not spin a core for the whole budget.
const WAL_RETRY_GAP: Duration = Duration::from_millis(10);

/// The largest `k` `sqlite-vec`'s KNN operator accepts.
///
/// `SQLITE_VEC_VEC0_K_MAX` in the extension's source: `k` above it is an
/// error, not a silent clamp, so a larger request takes
/// [`SELECT_EXACT_RANKED`] instead.
const KNN_K_MAX: usize = 4096;

/// The extension's entry point, with the signature its C source declares.
///
/// `int sqlite3_vec_init(sqlite3 *db, char **pzErrMsg, const
/// sqlite3_api_routines *pApi)`. The crate builds the C with `SQLITE_CORE`
/// defined, so the entry point registers its functions on `db` directly and
/// ignores `pApi`; called once per opened connection, it is what puts
/// `vec0` and the `vec*` functions on that connection alone.
type VecInit =
    unsafe extern "C" fn(*mut rusqlite::ffi::sqlite3, *mut *mut c_char, *const c_void) -> c_int;

/// A durable, embedded [`VectorIndex`] over a SQLite database file.
///
/// Vectors live in the statically linked `sqlite-vec` extension's `vec0`
/// table and are searched inside SQLite; see the [module docs](self) for the
/// storage layout, what survives a restart, the writer model, the `k` and
/// dimension limits, the `1e-6` score tolerance against
/// [`LinearVectorIndex`](loopctl::memory::vector::LinearVectorIndex), and the
/// example.
///
/// Construction takes the database path and the fixed dimension, and both
/// constructors verify the extension on the connection they open — the
/// constructor fails rather than handing back an index whose every query
/// would fail later.
pub struct SqliteVectorIndex {
    /// The index's single connection, behind a mutex.
    ///
    /// `rusqlite::Connection` is `Send` but not `Sync`; the mutex is what
    /// makes the index shareable. It is taken only inside a blocking
    /// closure, never across an `await`, and shared behind an `Arc` so each
    /// operation can move a handle onto the blocking pool.
    conn: Arc<Mutex<Connection>>,

    /// The fixed dimension every vector in this index carries.
    ///
    /// Set at construction and recorded in the file's metadata, so a reopen
    /// with another dimension is refused before anything is read or written.
    dim: usize,

    /// The last count a committed mutation or a completed [`len`](VectorIndex::len)
    /// observed.
    ///
    /// Only a fallback: `len` counts the database's own rows and reports this
    /// value when that count fails, so the synchronous accessor never invents
    /// a number the file never held.
    count: Arc<AtomicUsize>,

    /// The `sqlite-vec` version the connection was verified with.
    ///
    /// Read from `vec_version()` at open, which is the same check that
    /// proves the extension registered on this connection.
    extension: String,
}

impl SqliteVectorIndex {
    /// Open a vector index over the SQLite database at `path`, creating it
    /// if it is not there.
    ///
    /// The index is provisioned on first open — its tables and the schema
    /// version, dimension and metric that describe them — and validated on
    /// every later one. A file holding an index with a different dimension,
    /// metric or schema version is refused with
    /// [`SqliteMemoryError::IncompatibleIndex`] and left untouched: nothing
    /// is written before that decision, the journal-mode switch to `WAL`
    /// included, so the existing data — and the file's own journal mode — is
    /// never modified by a refused open.
    ///
    /// # Errors
    ///
    /// [`SqliteMemoryError::IncompatibleIndex`] when `dim` is outside
    /// `1..=8192`, or when the file already holds an index this shape cannot
    /// adopt: a different dimension, metric or schema version, half of the
    /// metadata and table set, a `vector_index_vectors` that is not the
    /// `vec0` table this build writes, or a `vector_index_unscored` that is
    /// missing or not this build's.
    /// [`SqliteMemoryError::ExtensionUnavailable`] when the embedded
    /// `sqlite-vec` extension fails to initialize on the new connection or
    /// does not answer `vec_version()`. Any other failure is the database's
    /// own — [`SqliteMemoryError::Busy`] when another writer held the lock
    /// past the busy timeout.
    pub fn open(path: impl AsRef<Path>, dim: usize) -> Result<Self, SqliteMemoryError> {
        schema::check_dimension(dim)?;
        let conn = Connection::open(path)?;
        Self::configure(conn, dim)
    }

    /// Open a private in-memory vector index.
    ///
    /// The same index over a database that lives and dies with the handle:
    /// useful for tests, for a scratch index, and for a host that has its own
    /// durable copy of the vectors. Nothing touches the filesystem.
    ///
    /// # Errors
    ///
    /// The same as [`open`](Self::open), minus the file: an unusable
    /// dimension, an extension that does not initialize, or a schema that
    /// cannot be created.
    pub fn in_memory(dim: usize) -> Result<Self, SqliteMemoryError> {
        schema::check_dimension(dim)?;
        let conn = Connection::open_in_memory()?;
        Self::configure(conn, dim)
    }

    /// The version of the embedded `sqlite-vec` extension this index's
    /// connection was verified with.
    ///
    /// Read from the extension's own `vec_version()` at open, so it names
    /// the build actually linked into the binary rather than a version the
    /// crate asked for.
    #[must_use]
    pub fn extension_version(&self) -> &str {
        &self.extension
    }

    /// Configure a fresh connection: pragmas, the extension, the schema.
    ///
    /// Both constructors differ only in how they obtain the connection;
    /// everything after it is this one path. The journal-mode switch is the
    /// one persistent change an open makes, so it follows the schema
    /// decision: a file this open refuses keeps the journal mode it had.
    ///
    /// # Errors
    ///
    /// Any pragma, extension initialization, provisioning or count failure.
    fn configure(mut conn: Connection, dim: usize) -> Result<Self, SqliteMemoryError> {
        conn.busy_timeout(BUSY_TIMEOUT)?;
        let extension = install_extension(&conn)?;
        schema::provision(&mut conn, dim)?;
        switch_to_wal(&conn)?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        let count = count_rows(&conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            dim,
            count: Arc::new(AtomicUsize::new(count)),
            extension,
        })
    }

    /// Run a synchronous database operation off the polling thread.
    ///
    /// SQLite calls here block: they take the connection mutex, wait out the
    /// busy timeout against a competing writer, and touch the filesystem.
    /// Inside a tokio runtime the closure goes to `tokio::task::spawn_blocking`
    /// so a runtime worker is never stalled; outside one it runs on the
    /// polling thread, as the memory store's operations do. The caller's
    /// tracing dispatcher and current span travel with the closure.
    ///
    /// # Errors
    ///
    /// The closure's own failure, or the worker task's (a panic inside it, or
    /// cancellation), which surfaces as [`SqliteMemoryError::Worker`] rather
    /// than a panicking poll.
    async fn run_blocking<T, F>(conn: Arc<Mutex<Connection>>, work: F) -> Result<T, LoopError>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> Result<T, SqliteMemoryError> + Send + 'static,
    {
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let span = tracing::Span::current();
        let run = move || {
            tracing::dispatcher::with_default(&dispatch, move || {
                let _in_the_callers_span = span.enter();
                let mut guard = recover_guard(conn.lock());
                work(&mut guard)
            })
        };
        let outcome = match tokio::runtime::Handle::try_current() {
            Ok(runtime) => runtime
                .spawn_blocking(run)
                .await
                .map_err(|error| LoopError::from(SqliteMemoryError::Worker(error.to_string())))?,
            Err(_) => run(),
        };
        outcome.map_err(LoopError::from)
    }

    /// Search the stored vectors, with the query as the caller passed it.
    ///
    /// A degenerate query — one whose cosine is undefined, so every stored
    /// entry scores `0.0` against it — is answered in id order without
    /// asking the extension to rank vectors it cannot score. Any other query
    /// is ranked in SQLite, then rescored and reordered here.
    ///
    /// # Errors
    ///
    /// The database's own failures, and
    /// [`SqliteMemoryError::InvalidEntry`] for a stored id that is not a
    /// UUID or a stored vector whose blob is not `dim` components.
    fn search_rows(
        conn: &mut Connection,
        prepared: Option<&Prepared>,
        k: usize,
        dim: usize,
    ) -> Result<Vec<VectorMatch>, SqliteMemoryError> {
        let tx = conn.transaction_with_behavior(TransactionBehavior::Deferred)?;
        let mut matches = match prepared {
            Some(vector) => {
                let mut candidates = ranked_candidates(&tx, vector, k, dim)?;
                candidates.extend(id_only_matches(&tx, SELECT_UNSCORED_IDS, k)?);
                candidates
            }
            None => id_only_matches(&tx, SELECT_IDS_IN_ORDER, k)?,
        };
        matches.sort_by(|left, right| compare_matches(*left, *right));
        matches.dedup_by_key(|hit| hit.id);
        matches.truncate(k);
        tx.commit().map_err(SqliteMemoryError::from)?;
        Ok(matches)
    }
}

impl VectorIndex for SqliteVectorIndex {
    /// Returns the fixed dimension every vector in this index carries.
    ///
    /// Set at construction and recorded in the file; a vector of any other
    /// dimension is rejected by [`add`](VectorIndex::add) and a query of any
    /// other dimension by [`search`](VectorIndex::search), never truncated
    /// or padded.
    fn dim(&self) -> usize {
        self.dim
    }

    /// Insert or replace one vector under `id`, atomically.
    ///
    /// Upsert semantics: the id's row is deleted and rewritten inside one
    /// write transaction, so a replacement leaves exactly one row and never a
    /// stale vector, and a replacement that fails half-way rolls back to the
    /// vector it was replacing. The id and its vector row move together —
    /// which table holds the row depends only on whether the vector has a
    /// direction to store (see the [module docs](self)).
    ///
    /// # Errors
    ///
    /// [`LoopError::Memory`] naming the dimension when `vector.dim()` is not
    /// the index's. A database failure surfaces as [`LoopError::Memory`],
    /// and contention past the busy timeout as
    /// [`LoopError::MemoryBusy`].
    fn add(
        &self,
        id: Uuid,
        vector: Embedding,
    ) -> Pin<Box<dyn Future<Output = Result<(), LoopError>> + Send + '_>> {
        let dim = self.dim;
        let conn = Arc::clone(&self.conn);
        let count = Arc::clone(&self.count);
        Box::pin(async move {
            let got = vector.dim();
            if got != dim {
                return Err(LoopError::Memory(format!(
                    "vector dimension mismatch: index is {dim}, got {got}"
                )));
            }
            let prepared = Prepared::new(vector.as_slice());
            let id_text = id.to_string();
            Self::run_blocking(conn, move |conn| {
                upsert(conn, &id_text, prepared.as_ref(), &count)
            })
            .await
        })
    }

    /// Answer the `k` nearest vectors to `query`, most similar first.
    ///
    /// The ranking runs inside SQLite — the `sqlite-vec` KNN operator, or the
    /// exact scalar distance for a `k` past its ceiling — and the returned
    /// candidates are rescored with
    /// [`cosine_similarity`](loopctl::memory::vector::cosine_similarity) so
    /// that scores, ordering and ids match
    /// [`LinearVectorIndex`](loopctl::memory::vector::LinearVectorIndex)
    /// within `1e-6`. `k = 0` answers no matches without a query, a `k`
    /// larger than the collection answers every vector, and ties are ordered
    /// by ascending id among the candidates returned (see the
    /// [module docs](self) for the `k`-th-boundary case). Emits one
    /// `loopctl.vector.index.search` metric event per successful call.
    ///
    /// # Errors
    ///
    /// [`LoopError::Memory`] naming the dimension when the query's
    /// dimensionality differs from the index's; a database failure as
    /// [`LoopError::Memory`], contention past the busy timeout as
    /// [`LoopError::MemoryBusy`].
    fn search(
        &self,
        query: &Embedding,
        k: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<VectorMatch>, LoopError>> + Send + '_>> {
        let components = query.as_slice().to_vec();
        let conn = Arc::clone(&self.conn);
        let dim = self.dim;
        Box::pin(async move {
            let started = Instant::now();
            if components.len() != dim {
                return Err(LoopError::Memory(format!(
                    "query dimension mismatch: index is {dim}, got {}",
                    components.len()
                )));
            }
            if k == 0 {
                emit_search_metric(k, &[], started);
                return Ok(Vec::new());
            }
            let prepared = Prepared::new(&components);
            let matches = Self::run_blocking(conn, move |conn| {
                SqliteVectorIndex::search_rows(conn, prepared.as_ref(), k, dim)
            })
            .await?;
            emit_search_metric(k, &matches, started);
            Ok(matches)
        })
    }

    /// Drop the vector stored under `id`, if any.
    ///
    /// Idempotent: the delete is a no-op for an id that is not there, and for
    /// an id that never was, so teardown never needs to know what was
    /// indexed. Both tables are cleared in one transaction, so an id cannot
    /// survive in the other.
    ///
    /// # Errors
    ///
    /// A database failure as [`LoopError::Memory`], contention past the busy
    /// timeout as
    /// [`LoopError::MemoryBusy`].
    fn remove(&self, id: Uuid) -> Pin<Box<dyn Future<Output = Result<(), LoopError>> + Send + '_>> {
        let conn = Arc::clone(&self.conn);
        let count = Arc::clone(&self.count);
        Box::pin(async move {
            let id_text = id.to_string();
            Self::run_blocking(conn, move |conn| delete(conn, &id_text, &count)).await
        })
    }

    /// Returns the number of stored ids, counting the database.
    ///
    /// Reads the count from the file — the same boundary the memory store's
    /// `len` draws — so it is exact after opening, after this handle's
    /// commits, after a
    /// failed write, and after another handle's commits. When the count
    /// itself fails, the last count a committed mutation or a completed
    /// `len` observed is reported rather than a number the file never held.
    fn len(&self) -> usize {
        let conn = recover_guard(self.conn.lock());
        match count_rows(&conn) {
            Ok(count) => {
                self.count.store(count, AtomicOrdering::Release);
                count
            }
            Err(error) => {
                let fallback = self.count.load(AtomicOrdering::Acquire);
                tracing::warn!(
                    %error,
                    reported = fallback,
                    "vector index count failed; reporting the last count observed"
                );
                fallback
            }
        }
    }
}

/// Register the embedded extension on `conn` and prove it answers.
///
/// `sqlite-vec` is compiled statically into the binary (no path, no download,
/// no `load_extension` call), and its entry point registers the `vec0`
/// module and the `vec*` functions on one connection. The `vec_version()`
/// round trip after it is the verification that the registration took: an
/// index whose connection cannot answer it is refused at construction rather
/// than at its first query.
///
/// # Errors
///
/// [`SqliteMemoryError::ExtensionUnavailable`] when the entry point returns a
/// non-zero SQLite code, or when `vec_version()` does not answer with a
/// version string.
fn install_extension(conn: &Connection) -> Result<String, SqliteMemoryError> {
    // SAFETY: `sqlite3_vec_init` is the `sqlite-vec` entry point, linked
    // statically by the `sqlite-vec` crate, with the C signature `VecInit`
    // declares; the crate's own binding spells it without parameters, so the
    // pointer is retyped here. `conn.handle()` is a live connection for the
    // call, and the C reads neither the error out-parameter nor `pApi` when
    // it is built with `SQLITE_CORE`, so both are null.
    let init: VecInit = unsafe { std::mem::transmute(sqlite_vec::sqlite3_vec_init as *const ()) };
    // SAFETY: the same entry point, called with the live connection handle.
    let code = unsafe { init(conn.handle(), std::ptr::null_mut(), std::ptr::null()) };
    if code != 0 {
        return Err(SqliteMemoryError::ExtensionUnavailable(format!(
            "sqlite3_vec_init answered SQLite code {code} for this connection"
        )));
    }
    let version: String = conn
        .query_row("SELECT vec_version()", [], |row| row.get(0))
        .map_err(|error| SqliteMemoryError::ExtensionUnavailable(error.to_string()))?;
    if !version.starts_with('v') {
        return Err(SqliteMemoryError::ExtensionUnavailable(format!(
            "vec_version answered {version:?}, which is not an sqlite-vec version"
        )));
    }
    Ok(version)
}

/// Write one entry, replacing whatever the id held before.
///
/// The deletes and the insert share one write transaction, so the id
/// survives in exactly one table. The count the write leaves behind is read
/// inside that transaction — the file's own rows, never this handle's last
/// guess at them, since another handle may have changed them — and published
/// under the connection mutex after the commit, so two mutations cannot
/// interleave their bookkeeping.
///
/// # Errors
///
/// Any statement or the commit fails; the transaction rolls back with the
/// previous row intact.
fn upsert(
    conn: &mut Connection,
    id: &str,
    prepared: Option<&Prepared>,
    count: &AtomicUsize,
) -> Result<(), SqliteMemoryError> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    if let Some(vector) = prepared {
        tx.execute(DELETE_UNSCORED, params![id])?;
        tx.execute(DELETE_VECTOR, params![id])?;
        tx.execute(INSERT_VECTOR, params![id, vector.blob()])?;
    } else {
        tx.execute(DELETE_VECTOR, params![id])?;
        tx.execute(INSERT_UNSCORED, params![id])?;
    }
    let total: i64 = tx.query_row(COUNT_ROWS, [], |row| row.get(0))?;
    tx.commit().map_err(SqliteMemoryError::from)?;
    count.store(
        usize::try_from(total).unwrap_or(usize::MAX),
        AtomicOrdering::Release,
    );
    Ok(())
}

/// Delete one entry from whichever table holds it.
///
/// The count the delete leaves behind is read inside the transaction and
/// published under the connection mutex after the commit, the way
/// [`upsert`]'s is: what a later failed count falls back on is a count the
/// file answered, never an adjustment of a stale figure another handle has
/// moved on from.
///
/// # Errors
///
/// Any statement or the commit fails; the transaction rolls back.
fn delete(conn: &mut Connection, id: &str, count: &AtomicUsize) -> Result<(), SqliteMemoryError> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    tx.execute(DELETE_VECTOR, params![id])?;
    tx.execute(DELETE_UNSCORED, params![id])?;
    let total: i64 = tx.query_row(COUNT_ROWS, [], |row| row.get(0))?;
    tx.commit().map_err(SqliteMemoryError::from)?;
    count.store(
        usize::try_from(total).unwrap_or(usize::MAX),
        AtomicOrdering::Release,
    );
    Ok(())
}

/// Put the database in WAL mode, retrying a refused lock upgrade within the
/// busy budget.
///
/// SQLite skips the connection's busy handler when a read lock has to be
/// upgraded to a write lock — the upgrade is deadlock-prone, so the answer is
/// `SQLITE_BUSY` at once while another connection holds a write reservation
/// on the file — and the journal-mode pragma is exactly such an upgrade on a
/// first open. The budget is spent here instead, one retry at a time: see
/// [`switch_to_wal_within`], which every call delegates to with
/// [`BUSY_TIMEOUT`] and whose restore leaves the connection's own busy
/// timeout in place for what `configure` runs after it.
///
/// # Errors
///
/// [`SqliteMemoryError::Busy`] when the budget ends under a competing
/// connection's lock, or whatever other failure the pragma reports.
fn switch_to_wal(conn: &Connection) -> Result<(), SqliteMemoryError> {
    switch_to_wal_within(conn, BUSY_TIMEOUT)
}

/// Put the database in WAL mode within `budget`, each attempt waiting no
/// longer than what is left of it.
///
/// The connection's busy timeout is set to the remaining budget before every
/// attempt: a statement that starts a moment before the deadline would
/// otherwise wait the connection's whole [`BUSY_TIMEOUT`] in SQLite's busy
/// handler and double the wait this budget promises. Once nothing is left,
/// the last contention refusal — or an explicit [`SqliteMemoryError::Busy`]
/// when none was recorded — comes back as the answer, and the connection's
/// busy timeout is [`BUSY_TIMEOUT`] again on every return, since its caller
/// reuses the connection.
///
/// # Errors
///
/// [`SqliteMemoryError::Busy`] when the budget ends under a competing
/// connection's lock, or whatever other failure the pragma reports.
fn switch_to_wal_within(conn: &Connection, budget: Duration) -> Result<(), SqliteMemoryError> {
    let outcome = (|| -> Result<(), SqliteMemoryError> {
        let deadline = Instant::now().checked_add(budget);
        let mut last: Option<rusqlite::Error> = None;
        loop {
            let left = deadline.map_or(Duration::ZERO, |end| {
                end.saturating_duration_since(Instant::now())
            });
            if left.is_zero() {
                return Err(last.map_or_else(
                    || {
                        SqliteMemoryError::Busy(
                            "the journal-mode switch outlasted the busy budget".to_string(),
                        )
                    },
                    SqliteMemoryError::from,
                ));
            }
            conn.busy_timeout(left)?;
            match conn.query_row("PRAGMA journal_mode=WAL", [], |row| row.get::<_, String>(0)) {
                Ok(_) => return Ok(()),
                Err(error) if is_contention(&error) => {
                    last = Some(error);
                    std::thread::sleep(WAL_RETRY_GAP.min(left));
                }
                Err(error) => return Err(error.into()),
            }
        }
    })();
    conn.busy_timeout(BUSY_TIMEOUT)?;
    outcome
}

/// Whether SQLite refused a statement because another connection held the
/// lock.
///
/// The two codes the crate's error conversion maps to
/// [`SqliteMemoryError::Busy`], read off the failure itself so a retry loop
/// and the error mapping agree on what contention is.
fn is_contention(error: &rusqlite::Error) -> bool {
    matches!(
        error,
        rusqlite::Error::SqliteFailure(cause, _)
            if matches!(
                cause.code,
                rusqlite::ErrorCode::DatabaseBusy | rusqlite::ErrorCode::DatabaseLocked
            )
    )
}

/// Count the stored ids in the database.
///
/// # Errors
///
/// The count query fails.
fn count_rows(conn: &Connection) -> Result<usize, SqliteMemoryError> {
    let count: i64 = conn.query_row(COUNT_ROWS, [], |row| row.get(0))?;
    Ok(usize::try_from(count).unwrap_or(usize::MAX))
}

/// Rank the vector table's rows against a query, inside SQLite.
///
/// Picks the operator by `k`: the extension's KNN query up to its ceiling,
/// the exact ranked scalar scan above it. Both return at most `k` rows, each
/// with the stored vector, which is rescored here — the query as [`Prepared`]
/// rescaled it against the vector as stored, both in one scale — so the
/// score the caller sees is the reference index's own, and a query of huge
/// or tiny magnitude still scores `1.0` against itself.
///
/// # Errors
///
/// The query fails, or a returned row is not a UUID-carrying `dim`-vector.
fn ranked_candidates(
    conn: &Connection,
    prepared: &Prepared,
    k: usize,
    dim: usize,
) -> Result<Vec<VectorMatch>, SqliteMemoryError> {
    let statement_text = if k <= KNN_K_MAX {
        SELECT_KNN
    } else {
        SELECT_EXACT_RANKED
    };
    let limit = i64::try_from(k).unwrap_or(i64::MAX);
    let mut statement = conn.prepare(statement_text)?;
    let rows = statement.query_map(params![prepared.blob(), limit], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, Vec<u8>>(1)?))
    })?;
    let mut matches = Vec::new();
    for row in rows {
        let (id_text, blob) = row?;
        matches.push(VectorMatch {
            id: parse_id(&id_text)?,
            score: score(prepared.components(), &blob, dim)?,
        });
    }
    Ok(matches)
}

/// The ids a given statement selects, each scored `0.0`.
///
/// Two callers: the unscored table's ids, which have no direction to score
/// against any query, and — for a query that has none either — every stored
/// id. Both statements select ids alone, ordered by id and capped at `k`, so
/// nothing but `k` rows crosses the boundary.
///
/// # Errors
///
/// The query fails, or a stored id is not a UUID.
fn id_only_matches(
    conn: &Connection,
    statement_text: &str,
    k: usize,
) -> Result<Vec<VectorMatch>, SqliteMemoryError> {
    let limit = i64::try_from(k).unwrap_or(i64::MAX);
    let mut statement = conn.prepare(statement_text)?;
    let rows = statement.query_map(params![limit], |row| row.get::<_, String>(0))?;
    let mut matches = Vec::new();
    for row in rows {
        matches.push(VectorMatch {
            id: parse_id(&row?)?,
            score: 0.0,
        });
    }
    Ok(matches)
}

/// The match ordering the trait promises: score descending, id ascending.
///
/// The comparator [`LinearVectorIndex`](loopctl::memory::vector::LinearVectorIndex)
/// sorts with, so equal scores land in the same order here.
fn compare_matches(left: VectorMatch, right: VectorMatch) -> Ordering {
    right
        .score
        .partial_cmp(&left.score)
        .unwrap_or(Ordering::Equal)
        .then_with(|| left.id.cmp(&right.id))
}

/// Read a stored id back as the `Uuid` it was written from.
///
/// # Errors
///
/// [`SqliteMemoryError::InvalidEntry`] when the text is not a UUID — damage
/// only a writer other than this index can introduce, since the index writes
/// only canonical `Uuid` strings.
fn parse_id(text: &str) -> Result<Uuid, SqliteMemoryError> {
    Uuid::parse_str(text).map_err(|error| {
        SqliteMemoryError::InvalidEntry(format!("{text:?} is not a UUID: {error}"))
    })
}

/// Emit the `loopctl.vector.index.search` metric event for one completed
/// search.
///
/// One event per successful call, the degenerate successes (`k = 0`, an
/// empty index) included, so the event stream matches
/// [`LinearVectorIndex`](loopctl::memory::vector::LinearVectorIndex)'s
/// one-event-per-success contract. The shape is the reference emitter's
/// own: the descriptor declares no labels, so the event carries none, and
/// its one scalar is the explicit `value` the catalog reads the histogram
/// sample from — the remaining numerics ride as diagnostics.
fn emit_search_metric(k: usize, matches: &[VectorMatch], started: Instant) {
    let top_score = matches.first().map_or(0.0, |hit| hit.score);
    tracing::debug!(
        target: "loopctl::metrics",
        metric = "loopctl.vector.index.search",
        value = %started.elapsed().as_millis(),
        k,
        returned = matches.len(),
        top_score = %top_score,
        duration_ms = %started.elapsed().as_millis(),
        "vector index search complete"
    );
}

#[cfg(test)]
mod tests {
    use super::{SqliteVectorIndex, compare_matches};
    use loopctl::memory::vector::{VectorIndex, VectorMatch};
    use uuid::Uuid;

    #[test]
    fn the_index_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<SqliteVectorIndex>();
    }

    #[test]
    fn an_unusable_dimension_is_refused_before_a_database_is_opened() {
        let zero = SqliteVectorIndex::open("/nonexistent-directory/index.db", 0);
        assert!(
            matches!(zero, Err(crate::SqliteMemoryError::IncompatibleIndex(_))),
            "a zero dimension is refused as an incompatible index"
        );
        let huge = SqliteVectorIndex::in_memory(9000);
        assert!(
            matches!(huge, Err(crate::SqliteMemoryError::IncompatibleIndex(_))),
            "a dimension past the extension's ceiling is refused"
        );
    }

    #[test]
    fn matches_order_by_score_descending_then_id_ascending() {
        let first = Uuid::from_u128(1);
        let second = Uuid::from_u128(2);
        let mut matches = [
            VectorMatch {
                id: second,
                score: 0.5,
            },
            VectorMatch {
                id: first,
                score: 0.5,
            },
            VectorMatch {
                id: second,
                score: 0.9,
            },
        ];
        matches.sort_by(|left, right| compare_matches(*left, *right));
        assert_eq!(matches[0].id, second, "the highest score leads");
        assert_eq!(matches[1].id, first, "equal scores order by id ascending");
        assert_eq!(matches[2].id, second, "the lowest score trails");
    }

    #[test]
    fn an_open_in_memory_index_reports_the_embedded_extension_version() {
        let index = SqliteVectorIndex::in_memory(3).expect("the extension initializes");
        assert!(
            index.extension_version().starts_with('v'),
            "the connection answered vec_version: {}",
            index.extension_version()
        );
        assert_eq!(index.len(), 0, "a fresh index holds nothing");
    }

    /// One scratch database file this test owns, removed with its `WAL`
    /// sidecars when the guard drops.
    struct ScratchDb(std::path::PathBuf);

    impl ScratchDb {
        /// A fresh path for `tag`, cleared of whatever an earlier run left.
        fn new(tag: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "loopctl-sqlite-wal-{}-{tag}.db",
                std::process::id()
            ));
            let _unused = Self::remove(&path);
            Self(path)
        }

        /// Remove the file and the two `WAL` sidecars SQLite leaves beside
        /// it.
        fn remove(path: &std::path::Path) -> std::io::Result<()> {
            for suffix in ["", "-wal", "-shm"] {
                let target = format!("{}{suffix}", path.display());
                match std::fs::remove_file(&target) {
                    Ok(()) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                }
            }
            Ok(())
        }
    }

    impl Drop for ScratchDb {
        fn drop(&mut self) {
            let _unused = Self::remove(&self.0);
        }
    }

    #[test]
    fn a_journal_switch_within_a_budget_waits_no_longer_than_it_and_restores_the_busy_timeout() {
        use super::{BUSY_TIMEOUT, switch_to_wal_within};
        use std::time::{Duration, Instant};

        let db = ScratchDb::new("budget");
        let holder = rusqlite::Connection::open(&db.0).unwrap();
        holder.execute_batch("BEGIN EXCLUSIVE").unwrap();
        let conn = rusqlite::Connection::open(&db.0).unwrap();
        conn.busy_timeout(BUSY_TIMEOUT).unwrap();

        let started = Instant::now();
        let refusal = switch_to_wal_within(&conn, Duration::from_millis(100));
        let waited = started.elapsed();
        holder.execute_batch("ROLLBACK").unwrap();

        assert!(
            matches!(&refusal, Err(crate::SqliteMemoryError::Busy(_))),
            "the budget ends under the held lock: {:?}",
            refusal.err()
        );
        assert!(
            waited < Duration::from_secs(1),
            "an attempt waits only the remainder of the budget — the connection's whole \
             busy timeout would be five seconds: {waited:?}"
        );
        let restored: i64 = conn
            .query_row("PRAGMA busy_timeout", [], |row| row.get(0))
            .unwrap();
        assert_eq!(
            restored,
            i64::try_from(BUSY_TIMEOUT.as_millis()).unwrap(),
            "and the busy timeout is the connection's own again for what configure runs next"
        );
    }

    #[test]
    fn a_journal_switch_leaves_the_connection_on_the_full_busy_timeout() {
        use super::{BUSY_TIMEOUT, switch_to_wal};

        let db = ScratchDb::new("restore");
        let conn = rusqlite::Connection::open(&db.0).unwrap();
        conn.busy_timeout(BUSY_TIMEOUT).unwrap();
        switch_to_wal(&conn).expect("a fresh file switches to WAL");
        let restored: i64 = conn
            .query_row("PRAGMA busy_timeout", [], |row| row.get(0))
            .unwrap();
        assert_eq!(
            restored,
            i64::try_from(BUSY_TIMEOUT.as_millis()).unwrap(),
            "the switch restores the budget it trimmed per attempt"
        );
    }

    #[tokio::test]
    async fn count_rows_agrees_with_the_vec0_tables_own_count() {
        use super::SqliteVectorIndex;
        use super::schema::COUNT_ROWS;
        use loopctl::memory::vector::Embedding;

        let db = ScratchDb::new("count-agrees");
        let index = SqliteVectorIndex::open(&db.0, 2).unwrap();
        let first = Uuid::from_u128(1);
        let second = Uuid::from_u128(2);
        let third = Uuid::from_u128(3);
        index
            .add(first, Embedding::from_slice(&[1.0, 0.0]))
            .await
            .unwrap();
        index
            .add(second, Embedding::from_slice(&[0.0, 0.0]))
            .await
            .unwrap();
        index
            .add(third, Embedding::from_slice(&[0.5, 0.5]))
            .await
            .unwrap();
        index
            .add(first, Embedding::from_slice(&[0.0, 1.0]))
            .await
            .unwrap();
        index
            .add(second, Embedding::from_slice(&[1.0, 1.0]))
            .await
            .unwrap();
        index
            .add(third, Embedding::from_slice(&[0.0, 0.0]))
            .await
            .unwrap();
        index.remove(first).await.unwrap();

        let conn = rusqlite::Connection::open(&db.0).unwrap();
        super::install_extension(&conn).expect("the extension registers on the probe's connection");
        let shared: i64 = conn.query_row(COUNT_ROWS, [], |row| row.get(0)).unwrap();
        let direct: i64 = conn
            .query_row(
                "SELECT (SELECT COUNT(*) FROM vector_index_vectors) \
                 + (SELECT COUNT(*) FROM vector_index_unscored)",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(
            COUNT_ROWS.contains("vector_index_vectors_rowids"),
            "the count stays on the extension's rowid shadow table rather than \
             stepping the vec0 table: {COUNT_ROWS}"
        );
        assert_eq!(
            shared, direct,
            "the shadow table's count agrees with COUNT(*) over the vec0 table"
        );
        assert_eq!(shared, 2, "one scored id and one unscored id are left");
        assert_eq!(index.len(), 2, "and the index answers the same count");
    }
}
