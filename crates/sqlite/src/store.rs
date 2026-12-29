//! SQLite-backed [`LoopMemory`] — durable, indexed, concurrent.
//!
//! [`SqliteMemoryStore`] persists each
//! [`MemoryEntry`](loopctl::memory::MemoryEntry) as a row in a local
//! SQLite database (WAL mode, `rusqlite` with the `bundled` feature so
//! no system SQLite is required) and retrieves by reading every entry in
//! rowid order and ranking it in Rust with the shared
//! [`score_entry`](loopctl::memory::score::score_entry), keeping only the
//! best `limit` in memory — the same entries match, in the same order with
//! the same tie-breaking, as the other backends. An FTS5 index is
//! maintained on every write; see [`schema`](crate::schema) for its role.
//!
//! Add `loopctl-sqlite` as a direct dependency; do not enable any
//! feature on `loopctl` itself. Inside a tokio runtime the store's async
//! methods run their database work on the blocking pool; outside one they
//! run on the polling thread, as they always did.

use crate::error::SqliteMemoryError;
use crate::schema::{
    CREATE_CORE_TABLE, CREATE_FTS_TABLE, CREATE_SEQUENCE_TABLE, CREATE_STAMPS_TABLE,
    add_missing_column,
};
use loopctl::error::{LoopError, recover_guard};
use loopctl::memory::LoopMemory;
use loopctl::memory::consolidate::{ConsolidationConfig, consolidate_entries};
use loopctl::memory::entry::{ConsolidationStats, MemoryCategory, MemoryEntry};
use loopctl::memory::score::score_entry;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use std::collections::{BinaryHeap, HashMap};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use uuid::Uuid;

/// A [`LoopMemory`] backend backed by a SQLite database file.
///
/// Holds a single connection (WAL mode, five-second busy timeout) behind
/// a mutex, so the store is `Send + Sync` and safe to share via
/// `Arc<SqliteMemoryStore>` within one process. For multi-connection or
/// multi-process concurrency, open several stores against the same file
/// — WAL coordinates them — rather than pooling inside one.
///
/// # Retrieval shape
///
/// Retrieval reads every entry in rowid order and ranks it with the shared
/// [`score_entry`](loopctl::memory::score::score_entry), keeping only the
/// best `limit` in memory — the same results, ordering, and tie-breaking
/// as the flat backends (reading in rowid order matches their
/// insertion-order stable sort, so even baseline ties deliver identically).
/// The FTS5 index is maintained on every write but not consulted by
/// retrieval: ranking every entry is what guarantees the cross-backend
/// parity contract.
///
/// # Runtime
///
/// `store`, `retrieve`, and `consolidate` run their database work off the
/// polling thread: inside a tokio runtime on its blocking pool, outside
/// one on the polling thread itself, as they always did — a host on its
/// own executor keeps the backend. `len` is synchronous and takes the
/// connection directly, like the constructors.
///
/// A write never commits once its caller has abandoned its future. The
/// abandonment is a flag the awaiting side sets on drop; the worker reads
/// it under the connection, and the work reads it again once it holds the
/// database's write lock — so a replacement made through *any* connection
/// on the file, this store's or a separately opened one's, either
/// committed before the abandoned write took the lock (and the write sees
/// the flag) or waits for that lock (and commits after a write that was
/// not yet abandoned). A write that already held the lock when its caller
/// let go completes, exactly as it did when the whole write ran inside a
/// single poll. A retrieval follows the same rule for its access stamps:
/// abandoned before they take the lock, it counts no access. The caller's
/// tracing dispatcher and current span travel with the work, so a scoped
/// subscriber on the polling thread still receives what an operation
/// logs, filed under the span the caller was in.
///
/// # What a timeout tells the caller
///
/// Nothing, on its own. A store attempt whose future was dropped before
/// the write-lock check left the database untouched; one dropped after it
/// committed — and from the awaiting side the two look the same. A timed-out
/// store is therefore *indeterminate*, and a read-back settles it only
/// behind a completion boundary: an awaited `retrieve` or `store`, or a
/// completed synchronous `len`, through this same store — each takes the
/// connection the worker holds until it has committed or declined, so the
/// answer arrives after the write's outcome is fixed. A read through a
/// separately opened store is no boundary — in WAL mode it does not wait for
/// this store's open transaction, and can answer "nothing there" while the
/// write is still about to land — and must never be read as proof that the
/// write failed.
/// The alternative needs no read: the next write under the same id upserts
/// over whatever landed. A timed-out retrieval or consolidation either
/// completed or changed nothing; a consolidation's outcome is in its commit
/// event.
///
/// # Example
///
/// ```rust
/// use loopctl_sqlite::SqliteMemoryStore;
/// use loopctl::memory::{LoopMemory, MemoryEntry, MemoryCategory};
///
/// # tokio::runtime::Runtime::new().unwrap().block_on(async {
/// let store = SqliteMemoryStore::in_memory().unwrap();
/// store
///     .store(MemoryEntry::new(MemoryCategory::Fact, "grip the file with both hands"))
///     .await
///     .unwrap();
/// assert_eq!(store.len(), 1);
/// # });
/// ```
pub struct SqliteMemoryStore {
    /// The single SQLite connection, WAL mode, behind a mutex.
    ///
    /// `rusqlite::Connection` is `Send` but not `Sync`; the mutex is
    /// what makes the store shareable. It is the only lock the store
    /// holds — access stamps live in the database itself, shared with
    /// every other store on the same file.
    ///
    /// Shared behind an `Arc` so each database operation can move a
    /// handle onto the blocking pool rather than locking on the
    /// runtime thread that is polling the future.
    conn: Arc<Mutex<Connection>>,

    /// The configuration driving this store's consolidation pass.
    ///
    /// Defaults to the same configuration
    /// [`InMemoryStore`](loopctl::memory::builtin::InMemoryStore) uses;
    /// set per store with
    /// [`with_consolidation`](Self::with_consolidation).
    consolidation: ConsolidationConfig,
}

/// The column list every entry SELECT uses, in decode order.
///
/// Kept in one place so the raw-row reader and every loader agree on
/// column indexes; `read_entry_row` maps positionally onto it.
const ENTRY_COLUMNS: &str = "id, category, memory, tags, created_at, relevance, access_count, validated, last_accessed, last_decayed";

/// One raw database row, before decoding into a [`MemoryEntry`].
///
/// Tags and category are still JSON text here; decoding is fallible
/// (bad JSON, unknown category, malformed UUID) and happens in
/// [`decode_entry`].
struct EntryRow {
    /// The entry's UUID, as text.
    ///
    /// Decoded back into a `Uuid` after the row loads; a value that
    /// does not parse is an `InvalidEntry`.
    id: String,

    /// The category's serde name (`snake_case`).
    ///
    /// Round-trips through the same serde renaming the enum serializes
    /// with, so no second name mapping can drift.
    category: String,

    /// The memory text.
    ///
    /// Duplicated into the FTS5 index row for retrieval; the core
    /// column remains the source of truth.
    memory: String,

    /// The tags as a compact JSON array.
    ///
    /// One `serde_json` round trip per store/load; tag matching itself
    /// happens in Rust during re-scoring.
    tags: String,

    /// Creation time, milliseconds since the Unix epoch.
    ///
    /// The lossless-if-millisecond storage form for `SystemTime`;
    /// pre-epoch stamps clamp to zero on the way in.
    created_at: i64,

    /// The relevance score.
    ///
    /// Rides SQLite's `REAL` column; the 0.0–1.0 range round-trips
    /// through the wider float type without loss.
    relevance: f32,

    /// How often the entry was surfaced by retrieval.
    ///
    /// Widened from `usize` on the way in and rejected on the way out
    /// when it does not fit back — a foreign writer's negative or
    /// oversized count is corruption, surfaced like any malformed
    /// field instead of panicking or inventing a value.
    access_count: i64,

    /// Whether the entry is validated, 0 or 1.
    ///
    /// SQLite has no boolean affinity; the mapping is the conventional
    /// nonzero-is-true.
    validated: i64,

    /// Last retrieval time, milliseconds, or `NULL`.
    ///
    /// `NULL` is the entry's never-retrieved state, matching the
    /// `Option<SystemTime>` it decodes into.
    last_accessed: Option<i64>,

    /// Last decay time, milliseconds, or `NULL`.
    ///
    /// Stamped by the shared consolidation pass; `NULL` means decay
    /// has not run since the field existed.
    last_decayed: Option<i64>,
}

impl SqliteMemoryStore {
    /// Open (or create) the database at `path`, bootstrap the schema.
    ///
    /// Idempotent: every DDL statement is `IF NOT EXISTS`, so opening an
    /// existing database is safe and leaves its rows untouched. Enables
    /// WAL journaling (concurrent readers with one writer), `NORMAL`
    /// sync, and a busy handler that waits out a competing writer — five
    /// seconds for a write, a tenth of a second for a retrieval's stamps —
    /// installed before the schema is touched so that every wait the
    /// bootstrap may need is covered: a contended writer waits rather than
    /// failing immediately.
    ///
    /// # Errors
    ///
    /// [`SqliteMemoryError`] if the database cannot be opened or the
    /// schema bootstrap fails — the concrete cause before the
    /// `LoopError` boundary; the trait methods convert there.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SqliteMemoryError> {
        let mut conn = Connection::open(path)?;
        conn.busy_handler(Some(keep_waiting))?;
        Self::configure(&mut conn)?;
        Ok(Self::from_connection(conn))
    }

    /// Open a private in-memory database.
    ///
    /// Useful for tests and throwaway stores; nothing touches the
    /// filesystem, and the data dies with the store.
    ///
    /// # Errors
    ///
    /// [`SqliteMemoryError`] if the database or its schema cannot be
    /// created (in practice, only on allocation failure) — the concrete
    /// cause before the `LoopError` boundary.
    pub fn in_memory() -> Result<Self, SqliteMemoryError> {
        let mut conn = Connection::open_in_memory()?;
        conn.busy_handler(Some(keep_waiting))?;
        Self::configure(&mut conn)?;
        Ok(Self::from_connection(conn))
    }

    /// Set the configuration driving this store's consolidation pass.
    ///
    /// Builder-style, mirroring
    /// [`InMemoryStore::with_consolidation`](loopctl::memory::builtin::InMemoryStore::with_consolidation);
    /// the config is read-only after construction.
    #[must_use]
    pub fn with_consolidation(mut self, config: ConsolidationConfig) -> Self {
        self.consolidation = config;
        self
    }

    /// Assemble a store around an already-configured connection.
    ///
    /// Both constructors differ only in how they obtain the connection;
    /// everything after it is this one path.
    fn from_connection(conn: Connection) -> Self {
        Self {
            conn: Arc::new(Mutex::new(conn)),
            consolidation: ConsolidationConfig::default(),
        }
    }

    /// Apply pragmas and create the schema on a fresh connection.
    ///
    /// Takes the connection as the constructors leave it, busy timeout
    /// included: nothing here replaces the busy handler, so a caller that
    /// arms its own before calling keeps it. What it does clear is the
    /// thread's lock-wait deadline, since the bootstrap is a connection
    /// entered: the fallback an earlier unarmed wait stored there belongs
    /// to that wait and not to these statements.
    /// WAL on an in-memory database reports `memory` instead — the
    /// pragma statement still succeeds, and journaling is irrelevant
    /// without a file. Columns a database written before them lacks are
    /// added under one write lock, taken before the schema is read and held
    /// through the last alteration: two processes opening such a file
    /// together would otherwise both see a column missing, and the second
    /// `ALTER` would fail on the column the first just added. The busy
    /// timeout covers the wait. The same transaction starts the generation
    /// sequence from the generations on file when the file has no sequence
    /// row — see [`Self::seed_generation_sequence`].
    ///
    /// # Errors
    ///
    /// Any pragma statement, DDL batch, or migration failure, mapped from
    /// [`rusqlite`](rusqlite).
    fn configure(conn: &mut Connection) -> Result<(), SqliteMemoryError> {
        clear_lock_wait();
        let _journal: String = Self::bootstrap(conn, |conn| {
            conn.query_row("PRAGMA journal_mode=WAL", [], |row| row.get(0))
        })?;
        Self::bootstrap(conn, |conn| {
            conn.pragma_update(None, "synchronous", "NORMAL")
        })?;
        Self::bootstrap(conn, |conn| conn.execute_batch(CREATE_CORE_TABLE))?;
        Self::bootstrap(conn, |conn| conn.execute_batch(CREATE_FTS_TABLE))?;
        Self::bootstrap(conn, |conn| conn.execute_batch(CREATE_STAMPS_TABLE))?;
        Self::bootstrap(conn, |conn| conn.execute_batch(CREATE_SEQUENCE_TABLE))?;
        let previous = arm_lock_wait(WRITE_BUSY_TIMEOUT);
        let migration = conn.transaction_with_behavior(TransactionBehavior::Immediate);
        restore_lock_wait(previous);
        let migration = migration.map_err(SqliteMemoryError::from)?;
        add_missing_column(
            &migration,
            "memory_entries",
            "generation",
            "INTEGER NOT NULL DEFAULT 0",
        )
        .map_err(SqliteMemoryError::from)?;
        add_missing_column(
            &migration,
            "access_stamps",
            "generation",
            "INTEGER NOT NULL DEFAULT 0",
        )
        .map_err(SqliteMemoryError::from)?;
        Self::seed_generation_sequence(&migration)?;
        migration.commit().map_err(SqliteMemoryError::from)?;
        Ok(())
    }

    /// Run one bootstrap statement under its own lock-wait budget.
    ///
    /// The statements [`configure`](Self::configure) runs before the
    /// migration arms anything are each given the full write budget and hand
    /// the thread's deadline back afterwards, so no statement inherits the
    /// one before it: an unarmed statement's first retry sets a fallback
    /// deadline in the cell, and a statement that waited most of its budget
    /// out would leave the next one giving up on its first busy callback —
    /// a refusal nobody asked for, mid-bootstrap. Arming here is what makes
    /// each `PRAGMA` and `CREATE` wait as long as the write it is.
    ///
    /// # Errors
    ///
    /// The statement's own failure, mapped from [`rusqlite`](rusqlite).
    fn bootstrap<T>(
        conn: &Connection,
        statement: impl FnOnce(&Connection) -> Result<T, rusqlite::Error>,
    ) -> Result<T, SqliteMemoryError> {
        let previous = arm_lock_wait(WRITE_BUSY_TIMEOUT);
        let result = statement(conn);
        restore_lock_wait(previous);
        result.map_err(SqliteMemoryError::from)
    }

    /// Start the generation sequence from the generations already on file,
    /// when the file has no sequence of its own.
    ///
    /// A database written before the sequence holds rows and stamps the
    /// sequence never allocated: a database from before the columns sits at
    /// the default `0` throughout. Seeding from the highest of them, inside
    /// the migration's transaction, makes a store on such a file allocate
    /// above every number it holds — so an id pruned before the file's first
    /// store and restored afterwards never takes back the generation a
    /// delayed stamp still names. A file with no row and no stamp seeds
    /// nothing: its first store allocates `0`, as a fresh database's does.
    /// A file with a sequence row already is left alone, since its sequence
    /// stands above anything on file.
    ///
    /// # Errors
    ///
    /// The seed fails.
    fn seed_generation_sequence(tx: &Connection) -> Result<(), SqliteMemoryError> {
        tx.execute(
            "INSERT OR IGNORE INTO generation_sequence (singleton, generation) \
             SELECT 1, max(generation) FROM ( \
                 SELECT generation FROM memory_entries \
                 UNION ALL \
                 SELECT generation FROM access_stamps) \
             HAVING count(*) > 0",
            [],
        )
        .map_err(SqliteMemoryError::from)?;
        Ok(())
    }

    /// Run a synchronous database operation off the polling thread.
    ///
    /// SQLite calls here block: they take the connection mutex, wait
    /// out the busy timeout against a competing writer, and touch the
    /// filesystem. Doing that inside a polled future stalls a runtime
    /// worker (and every task sharing it); inside a tokio runtime the
    /// closure goes to `tokio::task::spawn_blocking`, which keeps the
    /// executor free while the operation waits. Outside one it runs on
    /// the polling thread, as it did before the offload, rather than
    /// panicking for want of a pool.
    ///
    /// The caller's tracing dispatcher and current span travel with the
    /// closure, so a scoped subscriber on the polling thread still
    /// receives what the operation logs, filed under the span the caller
    /// was in. An operation whose caller drops its future before the
    /// worker takes the connection never runs: the awaiting side sets a
    /// flag on drop, the worker reads it under the connection lock and
    /// hands it to the work, which reads it again once it holds the
    /// database's write lock — the fence that reaches a replacement made
    /// through any other connection on the file. The contract is
    /// documented on the store.
    ///
    /// # Errors
    ///
    /// The closure's own failure, or the worker task's (a panic inside
    /// it, or cancellation), which surfaces as
    /// [`SqliteMemoryError::Worker`] rather than a panicking poll.
    async fn run_blocking<T, F>(conn: Arc<Mutex<Connection>>, work: F) -> Result<T, LoopError>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection, &AtomicBool) -> Result<T, SqliteMemoryError> + Send + 'static,
    {
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let span = tracing::Span::current();
        let abandoned = Arc::new(AtomicBool::new(false));
        let seen_by_worker = Arc::clone(&abandoned);
        let run = move || {
            tracing::dispatcher::with_default(&dispatch, move || {
                let _in_the_callers_span = span.enter();
                let mut guard = recover_guard(conn.lock());
                clear_lock_wait();
                if seen_by_worker.load(Ordering::Acquire) {
                    tracing::debug!(
                        target: "loopctl_sqlite",
                        "a store operation was abandoned before it took the connection"
                    );
                    return Err(SqliteMemoryError::Worker(ABANDONED_OPERATION.into()));
                }
                work(&mut guard, &seen_by_worker)
            })
        };
        let _on_drop = Abandoned(abandoned);
        let result = match tokio::runtime::Handle::try_current() {
            Ok(runtime) => runtime
                .spawn_blocking(run)
                .await
                .map_err(|error| LoopError::from(SqliteMemoryError::Worker(error.to_string())))?,
            Err(_) => run(),
        };
        result.map_err(LoopError::from)
    }

    /// The error an operation reports when its caller abandoned it before
    /// it took the database's write lock.
    ///
    /// Shared by the write paths, which all run their check at that one
    /// point; the retrieval's stamps are best-effort and decline silently.
    fn abandoned_before_write_lock() -> SqliteMemoryError {
        tracing::debug!(
            target: "loopctl_sqlite",
            "a store write was abandoned before it took the database's write lock"
        );
        SqliteMemoryError::Worker(ABANDONED_OPERATION.into())
    }

    /// Take the database's write lock for a write, or `None` once the
    /// operation's caller has abandoned it meanwhile.
    ///
    /// `BEGIN IMMEDIATE` is the lock: a competing writer on any connection
    /// waits here, and the flag is read only once the lock is this
    /// transaction's, so a replacement either committed before (and the
    /// flag is set) or waits behind a write that was not yet abandoned.
    /// The transaction drops open, rolled back, when the flag is set.
    ///
    /// The wait for the lock is bounded by `budget`, the deadline the
    /// connection's busy handler reads while the statement waits: an
    /// ordinary write passes [`WRITE_BUSY_TIMEOUT`], a retrieval's stamps
    /// [`STAMP_BUSY_TIMEOUT`], and the budget is lifted again once the
    /// statement has answered either way.
    ///
    /// # Errors
    ///
    /// The `BEGIN IMMEDIATE` fails — as [`SqliteMemoryError::Busy`] when
    /// SQLite answers `SQLITE_BUSY` or `SQLITE_LOCKED`, whether the budget
    /// passed under a writer that still holds the lock or the code came back
    /// at once, and as [`SqliteMemoryError::Sqlite`] for any other failure.
    fn write_lock_or_abandoned<'a>(
        conn: &'a mut Connection,
        abandoned: &AtomicBool,
        budget: Duration,
    ) -> Result<Option<rusqlite::Transaction<'a>>, SqliteMemoryError> {
        let previous = arm_lock_wait(budget);
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate);
        restore_lock_wait(previous);
        let tx = tx.map_err(SqliteMemoryError::from)?;
        if abandoned.load(Ordering::Acquire) {
            drop(tx);
            return Ok(None);
        }
        Ok(Some(tx))
    }

    /// Score every stored entry and keep only the best `limit`.
    ///
    /// Streams the table in rowid (insertion) order, decoding and
    /// scoring one row at a time, and keeps a bounded heap of the best
    /// candidates instead of materializing the whole table. Ordering is
    /// identical to the flat backends' stable descending sort — equal
    /// scores keep rowid order — so the cross-backend ranking contract
    /// holds while memory beyond the result set stays O(`limit`).
    ///
    /// # Errors
    ///
    /// The SELECT fails, or any stored row does not decode into a valid
    /// entry (the first malformed row wins, whether or not it would
    /// have ranked).
    fn top_entries(
        conn: &Connection,
        trimmed: &str,
        words: &[&str],
        limit: usize,
    ) -> Result<Vec<(bool, MemoryEntry, i64)>, SqliteMemoryError> {
        let sql = format!("SELECT {ENTRY_COLUMNS}, generation FROM memory_entries ORDER BY rowid");
        let mut statement = conn.prepare(&sql).map_err(SqliteMemoryError::from)?;
        let mut rows = statement.query([]).map_err(SqliteMemoryError::from)?;
        let mut heap: BinaryHeap<Ranked> = BinaryHeap::new();
        let mut order: usize = 0;
        while let Some(row) = rows.next().map_err(SqliteMemoryError::from)? {
            let raw = read_entry_row(row).map_err(SqliteMemoryError::from)?;
            let generation = row.get(10).map_err(SqliteMemoryError::from)?;
            let entry = decode_entry(&raw)?;
            let (score, matched) = score_entry(&entry, trimmed, words);
            heap.push(Ranked {
                score,
                order,
                matched,
                generation,
                entry,
            });
            if heap.len() > limit {
                heap.pop();
            }
            order = order.saturating_add(1);
        }
        let mut ranked: Vec<Ranked> = heap.into_vec();
        ranked.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.order.cmp(&b.order))
        });
        Ok(ranked
            .into_iter()
            .map(|candidate| (candidate.matched, candidate.entry, candidate.generation))
            .collect())
    }

    /// Load every entry with its row's generation, in insertion (rowid)
    /// order.
    ///
    /// Insertion order is what the flat backends' stable sort ties break
    /// on, so loading in rowid order keeps equal-score ordering
    /// identical across backends. The generation rides beside each entry
    /// so a consolidation pass can count only the stamps that saw the
    /// content now stored, and rewrite each survivor at its own generation.
    ///
    /// # Errors
    ///
    /// The SELECT fails, or any stored row does not decode into a valid
    /// entry (first malformed row wins).
    fn load_all_entries(conn: &Connection) -> Result<Vec<(MemoryEntry, i64)>, SqliteMemoryError> {
        let sql = format!("SELECT {ENTRY_COLUMNS}, generation FROM memory_entries ORDER BY rowid");
        let mut statement = conn.prepare(&sql).map_err(SqliteMemoryError::from)?;
        let rows = statement
            .query_map([], |row| Ok((read_entry_row(row)?, row.get::<_, i64>(10)?)))
            .map_err(SqliteMemoryError::from)?;
        let mut entries = Vec::new();
        for row in rows {
            let (raw, generation) = row.map_err(SqliteMemoryError::from)?;
            entries.push((decode_entry(&raw)?, generation));
        }
        Ok(entries)
    }

    /// Record retrieval access stamps as pending rows in the database.
    ///
    /// One row per entry id, keeping the newest stamp — the same
    /// max-rule the in-memory side log used. Because the rows live in
    /// the database, stamps are visible to every `SqliteMemoryStore` on
    /// the same file and survive a process restart. A stamp and its time
    /// move together: one for an older generation than the row already
    /// holds is ignored, one for a newer generation replaces both, and
    /// only stamps of the same generation compete on time — so a delayed
    /// stamp that saw replaced content never lends its time to the
    /// replacement's stamp.
    ///
    /// Takes the connection the caller holds inside its blocking
    /// operation; no lock is taken here, so the stamps land in the same
    /// checkout as the read that chose them. They take the database's
    /// write lock first, and a retrieval its caller abandoned while it
    /// waited for that lock writes none: an access nobody received is
    /// not an access. The wait for that lock is [`STAMP_BUSY_TIMEOUT`],
    /// not the connection's own [`WRITE_BUSY_TIMEOUT`]: a caller waiting
    /// on the retrieval's answer should not sit out a writer that can
    /// hold the lock for seconds, and the stamp it then loses is the loss
    /// this function already reports as best-effort — the connection's
    /// timeout is restored whatever the outcome. Each stamp carries the
    /// generation of the row its
    /// retrieval read, so a stamp that lands after another connection
    /// replaced the entry under the same id never counts for the
    /// replacement.
    ///
    /// # Errors
    ///
    /// The transaction or the upsert statement fails.
    fn record_access_stamps(
        conn: &mut Connection,
        accesses: &[(Uuid, i64)],
        abandoned: &AtomicBool,
    ) -> Result<(), SqliteMemoryError> {
        if accesses.is_empty() {
            return Ok(());
        }
        Self::write_access_stamps(conn, accesses, abandoned)
    }

    /// Write `accesses` as pending stamp rows, under the stamp budget.
    ///
    /// One `BEGIN IMMEDIATE`, one statement per id, committed together, so
    /// either every stamp of the retrieval lands or none does; the lock is
    /// waited for under [`STAMP_BUSY_TIMEOUT`] and the thread's deadline
    /// is lifted again before this answers, whatever it answers.
    ///
    /// # Errors
    ///
    /// The transaction or the upsert statement fails.
    fn write_access_stamps(
        conn: &mut Connection,
        accesses: &[(Uuid, i64)],
        abandoned: &AtomicBool,
    ) -> Result<(), SqliteMemoryError> {
        let Some(tx) = Self::write_lock_or_abandoned(conn, abandoned, STAMP_BUSY_TIMEOUT)? else {
            tracing::debug!(
                target: "loopctl_sqlite",
                "a retrieval was abandoned before its access stamps took the write lock"
            );
            return Ok(());
        };
        let now = time_to_millis(SystemTime::now());
        {
            let mut statement = tx
                .prepare(
                    "INSERT INTO access_stamps (id, stamped_at, generation) VALUES (?1, ?2, ?3) \
                     ON CONFLICT(id) DO UPDATE SET \
                       stamped_at = CASE \
                         WHEN excluded.generation > generation THEN excluded.stamped_at \
                         ELSE max(stamped_at, excluded.stamped_at) END, \
                       generation = max(generation, excluded.generation) \
                     WHERE excluded.generation >= generation",
                )
                .map_err(SqliteMemoryError::from)?;
            for (id, generation) in accesses {
                statement
                    .execute(params![id.to_string(), now, generation])
                    .map_err(SqliteMemoryError::from)?;
            }
        }
        tx.commit().map_err(SqliteMemoryError::from)
    }

    /// The generation a store of `id` writes, allocated from the file's
    /// generation sequence.
    ///
    /// Zero for the first store of a file that held nothing; afterwards the
    /// larger of the row's current generation and the sequence's last
    /// allocation, plus one — in a file only this version has written, the
    /// sequence's last allocation plus one, since every generation a row held
    /// came from it; the row's own number covers a file that keeps higher
    /// ones. A file from before the sequence is seeded on open with the
    /// highest generation on file, so its first store already allocates above
    /// them. The
    /// sequence is one row that no prune touches, so the numbers keep
    /// rising after a consolidation pass removes the row: a host that
    /// re-stores the same id under new content never reuses a generation
    /// an older stamp still names. The read and the allocation happen
    /// inside the store's own transaction, under the write lock, so no two
    /// stores can compute the same generation.
    ///
    /// # Errors
    ///
    /// The SELECT or the sequence's write fails.
    fn next_generation(tx: &Connection, id: Uuid) -> Result<i64, SqliteMemoryError> {
        let from_row: Option<i64> = tx
            .query_row(
                "SELECT generation FROM memory_entries WHERE id = ?1",
                [id.to_string()],
                |row| row.get::<_, i64>(0),
            )
            .optional()
            .map_err(SqliteMemoryError::from)?;
        let allocated: Option<i64> = tx
            .query_row(
                "SELECT generation FROM generation_sequence WHERE singleton = 1",
                [],
                |row| row.get::<_, i64>(0),
            )
            .optional()
            .map_err(SqliteMemoryError::from)?;
        let generation = from_row
            .into_iter()
            .chain(allocated)
            .max()
            .map_or(0, |highest| highest.saturating_add(1));
        tx.execute(
            "INSERT OR REPLACE INTO generation_sequence (singleton, generation) VALUES (1, ?1)",
            [generation],
        )
        .map_err(SqliteMemoryError::from)?;
        Ok(generation)
    }

    /// Clear `id`'s pending access stamps, inside the transaction that
    /// replaces its entry.
    ///
    /// Stamps are keyed by id, so a replacement under the same id would
    /// otherwise inherit the old content's pending access recency and
    /// count. The generation on every stamp is the backstop for one that
    /// lands after this commit: consolidation counts it only if it
    /// carries the replacement's generation, which it cannot.
    ///
    /// # Errors
    ///
    /// The delete fails.
    fn clear_access_stamps(tx: &Connection, id: Uuid) -> Result<(), SqliteMemoryError> {
        tx.execute("DELETE FROM access_stamps WHERE id = ?1", [id.to_string()])
            .map(|_| ())
            .map_err(SqliteMemoryError::from)
    }

    /// Load all pending access stamps within the consolidation transaction.
    ///
    /// The caller holds the transaction, so the load and the consume
    /// delete see the same snapshot: a stamp committed before this pass
    /// is folded and deleted, one committed after survives as a row for
    /// the next pass — no stamp can be lost in between. Each stamp comes
    /// back with the generation of the row it saw, for the pass to count
    /// it only against a row still at that generation.
    ///
    /// # Errors
    ///
    /// The SELECT fails, or a stamp row holds an unreadable id.
    fn load_access_stamps(
        tx: &Connection,
    ) -> Result<HashMap<Uuid, (SystemTime, i64)>, SqliteMemoryError> {
        let mut statement = tx
            .prepare("SELECT id, stamped_at, generation FROM access_stamps")
            .map_err(SqliteMemoryError::from)?;
        let rows = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            })
            .map_err(SqliteMemoryError::from)?;
        let mut stamps = HashMap::new();
        for row in rows {
            let (id, stamped_at, generation) = row.map_err(SqliteMemoryError::from)?;
            let id = Uuid::parse_str(&id)
                .map_err(|e| SqliteMemoryError::InvalidEntry(format!("stamp id: {e}")))?;
            stamps.insert(id, (millis_to_time(stamped_at), generation));
        }
        Ok(stamps)
    }

    /// Write one entry's core row and FTS row inside the given transaction.
    ///
    /// The core write is `INSERT OR REPLACE` keyed by the entry's UUID,
    /// so re-storing an entry (post-consolidation rewrite, dedup) keeps
    /// one row — the last stored copy, at the end of insertion order.
    /// Storing the same id twice is therefore a documented divergence
    /// from the flat backends, which append and keep both copies; a
    /// duplicate-id store here collapses to the newest copy. A
    /// non-finite `relevance` is rejected loudly here as well: SQLite
    /// stores NaN as `NULL` against the `NOT NULL` column, so the
    /// constraint failure names the field's table — the same
    /// refuse-the-input class the file backend guards before its
    /// append. The FTS
    /// row is deleted-then-inserted by the same id —
    /// the standalone index is keyed by UUID, not by the core table's
    /// rowid, which `INSERT OR REPLACE` would change. The row's
    /// `generation` is written as given: a store that replaces an entry
    /// under its id passes the previous generation plus one, and a
    /// consolidation pass passes each survivor's own.
    ///
    /// # Errors
    ///
    /// Either statement fails, or the entry's tags or category cannot
    /// be serialized.
    fn insert_entry(
        tx: &Connection,
        entry: &MemoryEntry,
        generation: i64,
    ) -> Result<(), SqliteMemoryError> {
        let tags = serde_json::to_string(&entry.tags).map_err(SqliteMemoryError::from)?;
        let category = category_name(entry.category)?;
        tx.execute(
            "INSERT OR REPLACE INTO memory_entries \
             (id, category, memory, tags, created_at, relevance, access_count, validated, \
              last_accessed, last_decayed, generation) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
            params![
                entry.id.to_string(),
                category,
                entry.memory,
                tags,
                time_to_millis(entry.created_at),
                entry.relevance,
                access_count_column(entry.access_count),
                i64::from(entry.validated),
                entry.last_accessed.map(time_to_millis),
                entry.last_decayed.map(time_to_millis),
                generation,
            ],
        )
        .map_err(SqliteMemoryError::from)?;
        tx.execute(
            "DELETE FROM memory_fts WHERE id = ?1",
            params![entry.id.to_string()],
        )
        .map_err(SqliteMemoryError::from)?;
        tx.execute(
            "INSERT INTO memory_fts (memory, id) VALUES (?1, ?2)",
            params![entry.memory, entry.id.to_string()],
        )
        .map_err(SqliteMemoryError::from)?;
        Ok(())
    }
}

/// One scored candidate in the streaming top-K heap.
///
/// The `Ord` is inverted for `BinaryHeap`: the greatest value is the
/// *worst* candidate — lowest score, and on a tied score the later
/// rowid — so `Heap::pop` drops exactly the candidate a bounded top-K
/// cannot keep. Ties break on rowid order, matching the stable sort of
/// the flat backends.
struct Ranked {
    /// Composite relevance from the shared scorer, a dimensionless `f32`.
    ///
    /// Read once per row by [`score_entry`]; compared first by [`Ord`],
    /// where a lower score is the worse candidate.
    score: f32,

    /// Position in rowid (insertion) order, zero-based.
    ///
    /// Counted as the rows stream in; it breaks a tied score the way the
    /// flat backends' stable sort does, the earlier row ranking first.
    order: usize,

    /// Whether the entry matched the query terms, for the access stamp.
    ///
    /// Carried out beside the entry so `retrieve` stamps exactly the
    /// delivered entries that matched, as the flat backends do.
    matched: bool,

    /// The generation of the row the entry was read from.
    ///
    /// Written into the entry's access stamp, so a stamp only ever counts
    /// for the content the retrieval actually saw.
    generation: i64,

    /// The decoded entry itself.
    ///
    /// Returned to the caller as read from the row; nothing about it is
    /// rewritten on the way through the heap.
    entry: MemoryEntry,
}

impl PartialEq for Ranked {
    /// Equal exactly when `cmp` orders them equal.
    ///
    /// Derived from [`Ord`] rather than from the fields, so the two
    /// orderings cannot disagree on a tied score.
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for Ranked {}

impl Ord for Ranked {
    /// Order worse candidates greater so the heap's top is the one to
    /// evict.
    ///
    /// A lower score is worse, and an equal score is worse the later its
    /// rowid — the same tie the flat backends' stable sort breaks.
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| self.order.cmp(&other.order))
    }
}

impl PartialOrd for Ranked {
    /// The [`Ord`] ordering, total as far as the score allows.
    ///
    /// Always `Some`: where the scores cannot be ordered the comparison
    /// falls back to rowid order, so the heap never sees an unordered pair.
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// The text an operation abandoned before it started reports.
///
/// Nobody reads it — the caller that would have is gone — so it names the
/// one thing that happened and nothing about the operation itself.
const ABANDONED_OPERATION: &str = "the caller dropped the operation before it took the connection";

/// Marks a store operation abandoned when its caller drops the future.
///
/// Alive for exactly as long as the awaiting side of
/// [`run_blocking`](SqliteMemoryStore::run_blocking): dropped when the
/// future completes, which is harmless, and dropped when the caller
/// abandons it, which is the case the flag exists for. The worker reads
/// the flag once it holds the connection, so an operation that already
/// started is never cut short.
struct Abandoned(Arc<AtomicBool>);

impl Drop for Abandoned {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Read one row of the entry table into its raw form.
///
/// # Errors
///
/// Any column is of the wrong type or the row is incomplete — the
/// mapping layer's failure, not the data's.
fn read_entry_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<EntryRow> {
    Ok(EntryRow {
        id: row.get(0)?,
        category: row.get(1)?,
        memory: row.get(2)?,
        tags: row.get(3)?,
        created_at: row.get(4)?,
        relevance: row.get(5)?,
        access_count: row.get(6)?,
        validated: row.get(7)?,
        last_accessed: row.get(8)?,
        last_decayed: row.get(9)?,
    })
}

/// Decode one raw row into a [`MemoryEntry`].
///
/// # Errors
///
/// The stored id is not a UUID, the category name is unknown, the
/// tags column is not a JSON array of strings, or the access count
/// does not fit a `usize` (a negative value, or past the platform's
/// width).
fn decode_entry(row: &EntryRow) -> Result<MemoryEntry, SqliteMemoryError> {
    let id = Uuid::parse_str(&row.id)
        .map_err(|e| SqliteMemoryError::InvalidEntry(format!("stored id is not a UUID: {e}")))?;
    let category = category_from_name(&row.category)?;
    let tags: Vec<String> = serde_json::from_str(&row.tags).map_err(SqliteMemoryError::from)?;
    let access_count = usize::try_from(row.access_count).map_err(|_| {
        SqliteMemoryError::InvalidEntry(format!(
            "stored access count is not a valid usize: {}",
            row.access_count
        ))
    })?;
    let mut entry = MemoryEntry::new(category, row.memory.clone())
        .with_id(id)
        .with_tags(tags)
        .with_created_at(millis_to_time(row.created_at))
        .with_relevance(row.relevance)
        .with_access_count(access_count)
        .with_last_accessed(row.last_accessed.map(millis_to_time))
        .with_last_decayed(row.last_decayed.map(millis_to_time));
    if row.validated != 0 {
        entry = entry.validated();
    }
    Ok(entry)
}

/// Serialize a category to its `snake_case` serde name.
///
/// # Errors
///
/// Serialization fails, or the category did not serialize to a string
/// (unreachable for the closed enum, guarded anyway).
fn category_name(category: MemoryCategory) -> Result<String, SqliteMemoryError> {
    match serde_json::to_value(category).map_err(SqliteMemoryError::from)? {
        serde_json::Value::String(name) => Ok(name),
        other => Err(SqliteMemoryError::InvalidEntry(format!(
            "category did not serialize to a string: {other}"
        ))),
    }
}

/// Parse a category from its `snake_case` serde name.
///
/// # Errors
///
/// The name is not one of the known categories.
fn category_from_name(name: &str) -> Result<MemoryCategory, SqliteMemoryError> {
    serde_json::from_value(serde_json::Value::String(name.to_string()))
        .map_err(SqliteMemoryError::from)
}

/// Wall-clock time to milliseconds since the Unix epoch.
///
/// Times before the epoch clamp to zero — SQLite stores millis as a
/// signed integer, and a pre-epoch stamp has no meaning worth
/// preserving. Values beyond `i64` saturate.
fn time_to_millis(time: SystemTime) -> i64 {
    match time.duration_since(UNIX_EPOCH) {
        Ok(elapsed) => i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX),
        Err(_) => 0,
    }
}

/// Milliseconds since the Unix epoch back to wall-clock time.
///
/// Negative values (not written by this store) clamp to the epoch; the
/// sub-millisecond remainder of a round trip is at most one millisecond.
fn millis_to_time(millis: i64) -> SystemTime {
    u64::try_from(millis).map_or(UNIX_EPOCH, |m| {
        UNIX_EPOCH
            .checked_add(Duration::from_millis(m))
            .unwrap_or(UNIX_EPOCH)
    })
}

/// Access count to its INTEGER column value, saturating at `i64::MAX`.
///
/// The saturation is invisible in practice — a count that large needs
/// more retrievals than the universe has time for — and keeps the
/// conversion total so the write path never panics.
fn access_count_column(count: usize) -> i64 {
    i64::try_from(count).unwrap_or(i64::MAX)
}

impl LoopMemory for SqliteMemoryStore {
    /// Upsert the entry and its full-text row in one transaction, and
    /// start the stored id's access history over.
    ///
    /// Both writes commit or roll back together, so the index can never
    /// reference a row the table does not hold. The transaction takes the
    /// database's write lock up front and reads the abandonment flag only
    /// then, so a write whose caller let go while it waited for that lock
    /// never commits; the transaction runs off the polling thread
    /// (`run_blocking`), so waiting on the connection or a competing
    /// writer's lock never parks the executor that polled this future.
    /// A write under an id the store already holds replaces the entry,
    /// clears the access stamps pending for that id, and moves the row to
    /// the next generation, all in the same transaction, so a replaced
    /// entry starts with no access history. Every stamp carries the
    /// generation its retrieval read, and consolidation counts a stamp only
    /// against a row still at that generation: a retrieval that selected
    /// the old content and stamps after this commit — from another store on
    /// the file — lands a stamp the replacement never gets credit for.
    fn store(
        &self,
        entry: MemoryEntry,
    ) -> Pin<Box<dyn Future<Output = Result<(), LoopError>> + Send + '_>> {
        let conn = Arc::clone(&self.conn);
        Box::pin(async move {
            Self::run_blocking(conn, move |conn, abandoned| {
                let Some(tx) = Self::write_lock_or_abandoned(conn, abandoned, WRITE_BUSY_TIMEOUT)?
                else {
                    return Err(Self::abandoned_before_write_lock());
                };
                let generation = Self::next_generation(&tx, entry.id)?;
                Self::insert_entry(&tx, &entry, generation)?;
                Self::clear_access_stamps(&tx, entry.id)?;
                tx.commit().map_err(SqliteMemoryError::from)?;
                Ok(())
            })
            .await
        })
    }

    /// Rank the store with the shared scorer, streaming the best
    /// `limit` — identical to the flat backends.
    ///
    /// Scores each entry with
    /// [`score_entry`](loopctl::memory::score::score_entry) as it is
    /// read in rowid order and keeps only the best `limit` candidates
    /// (memory beyond the results is O(`limit`), not O(entries)); the
    /// kept candidates are ordered by descending composite score, with
    /// equal scores in rowid order. Results, ordering, and tie-breaking
    /// therefore match
    /// [`InMemoryStore`](loopctl::memory::builtin::InMemoryStore)
    /// (and, under loopctl's `file_memory` feature,
    /// `FileMemoryStore`) — then stamps the access log for delivered
    /// query-matched entries, each stamp carrying the generation of the
    /// row its retrieval read — unless the caller abandoned the retrieval
    /// before the stamps took the write lock, in which case none are
    /// written. Reading, scoring, and stamping all run off the polling
    /// thread (`run_blocking`), so a busy database never parks an executor
    /// worker; the stamps wait a bounded tenth of a second for a competing
    /// writer, so a retrieval answers promptly even while one holds the
    /// lock, filing the stamps it can and losing the rest to the
    /// best-effort path above.
    fn retrieve<'a>(
        &'a self,
        query: &'a str,
        limit: usize,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<MemoryEntry>, LoopError>> + Send + 'a>> {
        let query = query.to_string();
        let conn = Arc::clone(&self.conn);
        Box::pin(async move {
            let query_lower = query.to_lowercase();
            let trimmed = query_lower.trim().to_string();
            let words: Vec<String> = query_lower.split_whitespace().map(str::to_string).collect();
            Self::run_blocking(conn, move |conn, abandoned| {
                let word_refs: Vec<&str> = words.iter().map(String::as_str).collect();
                let selected = Self::top_entries(conn, &trimmed, &word_refs, limit)?;
                let stamped: Vec<(Uuid, i64)> = selected
                    .iter()
                    .filter(|(matched, _, _)| *matched)
                    .map(|(_, entry, generation)| (entry.id, *generation))
                    .collect();
                if let Err(error) = Self::record_access_stamps(conn, &stamped, abandoned) {
                    tracing::warn!(%error, "recording access stamps failed; best-effort");
                }
                Ok(selected.into_iter().map(|(_, entry, _)| entry).collect())
            })
            .await
        })
    }

    /// Run the shared consolidation pass and rewrite the survivors.
    ///
    /// Consumes the pending access stamps — every row, from any store
    /// instance on this file and from before any restart — inside the
    /// transaction, folds them into
    /// [`last_accessed`](MemoryEntry::last_accessed) and
    /// [`access_count`](MemoryEntry::access_count), then delegates to
    /// [`consolidate_entries`](loopctl::memory::consolidate::consolidate_entries)
    /// — the same decay, merge, and prune pass every backend runs — and
    /// rewrites the table and the full-text index in the same
    /// transaction, so pruned entries stay gone after a restart. The
    /// transaction takes the database's write lock before any read: a
    /// concurrent writer's commit either precedes this pass or follows
    /// it, so a stamp can never be lost to a retrieve racing this pass —
    /// it is either folded here or survives as a row for the next pass.
    /// A stamp counts only for a row still at the generation the stamp
    /// saw, so one that a retrieval of replaced content landed late never
    /// credits the replacement; the survivors are rewritten at their own
    /// generations, so a stamp racing this pass keeps its meaning. A pass
    /// whose caller abandoned it while it waited for that lock
    /// rewrites nothing. One whose caller drops its future *after* the
    /// lock was taken still commits — its prunes and merges are durable —
    /// and its statistics reach that caller no more; no call retrieves
    /// them afterwards, so a host that needs them keeps the future until
    /// it answers. The outcome stays observable either way: the pass logs
    /// its statistics under target `loopctl_sqlite` when it commits,
    /// through the caller's dispatcher. The transaction runs off the
    /// polling thread (`run_blocking`), so the executor stays free while
    /// it holds the connection.
    fn consolidate(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<ConsolidationStats, LoopError>> + Send + '_>> {
        let conn = Arc::clone(&self.conn);
        let consolidation = self.consolidation.clone();
        Box::pin(async move {
            Self::run_blocking(conn, move |conn, abandoned| {
                let now = SystemTime::now();
                let Some(tx) = Self::write_lock_or_abandoned(conn, abandoned, WRITE_BUSY_TIMEOUT)?
                else {
                    return Err(Self::abandoned_before_write_lock());
                };
                let loaded = Self::load_all_entries(&tx)?;
                let stamps = Self::load_access_stamps(&tx)?;
                let mut generations: HashMap<Uuid, i64> = HashMap::new();
                let mut entries = Vec::with_capacity(loaded.len());
                for (mut entry, generation) in loaded {
                    if let Some((stamp, seen)) = stamps.get(&entry.id)
                        && *seen == generation
                    {
                        entry.last_accessed = entry.last_accessed.max(Some(*stamp));
                        entry.access_count = entry.access_count.saturating_add(1);
                    }
                    generations.insert(entry.id, generation);
                    entries.push(entry);
                }
                tx.execute("DELETE FROM access_stamps", [])
                    .map_err(SqliteMemoryError::from)?;
                let stats = consolidate_entries(&mut entries, &consolidation, now);
                tx.execute("DELETE FROM memory_entries", [])
                    .map_err(SqliteMemoryError::from)?;
                tx.execute("DELETE FROM memory_fts", [])
                    .map_err(SqliteMemoryError::from)?;
                for entry in &entries {
                    let generation = generations.get(&entry.id).copied().unwrap_or_default();
                    Self::insert_entry(&tx, entry, generation)?;
                }
                tx.commit().map_err(SqliteMemoryError::from)?;
                tracing::debug!(
                    target: "loopctl_sqlite",
                    entries_before = stats.entries_before,
                    entries_after = stats.entries_after,
                    pruned = stats.pruned,
                    merged = stats.merged,
                    "consolidation pass committed"
                );
                Ok(stats)
            })
            .await
        })
    }

    /// Number of entries currently in the table.
    ///
    /// A single `COUNT(*)` under the connection lock — no rows are
    /// materialized. The trait's `len` is infallible, so a database that
    /// errors under the count (busy past the timeout, corruption) reads
    /// as zero with a warning — treat a sudden zero on a known-loaded
    /// store as an error signal, not as emptiness.
    ///
    /// Synchronous, and it waits for the connection a blocking worker
    /// holds for its whole operation, busy wait included: on a
    /// current-thread runtime that parks every task on the executor until
    /// the worker answers, where `store`, `retrieve` and `consolidate`
    /// would have handed their wait to the blocking pool. That is the
    /// completion boundary the CHANGELOG describes — a `len` that returns
    /// has seen every earlier write settle — and the price of it; call it
    /// between operations, never on a single-threaded runtime while a
    /// write is in flight.
    fn len(&self) -> usize {
        let conn = recover_guard(self.conn.lock());
        clear_lock_wait();
        match conn.query_row("SELECT COUNT(*) FROM memory_entries", [], |row| {
            row.get::<_, i64>(0)
        }) {
            Ok(count) => usize::try_from(count).unwrap_or(usize::MAX),
            Err(error) => {
                tracing::warn!(%error, "memory count failed; reporting zero");
                0
            }
        }
    }
}

/// How long an ordinary write waits for the database's write lock.
///
/// The budget a `store`, a `consolidate` or the column migration hands
/// [`SqliteMemoryStore::write_lock_or_abandoned`]: the connection's busy
/// handler keeps waiting for a competing writer until a deadline that
/// long out, then answers `SQLITE_BUSY`, so a contended writer waits
/// rather than failing at once. Describes those statements only — a
/// retrieval's access stamps take the shorter [`STAMP_BUSY_TIMEOUT`],
/// since a read the caller is waiting on must not sit out a writer that
/// can hold the lock for seconds.
const WRITE_BUSY_TIMEOUT: Duration = Duration::from_millis(5000);

/// How long a retrieval's access stamps wait for the write lock.
///
/// The same lock as an ordinary write, for a fraction of the wait: a
/// retrieval has already read its rows and is only filing what it saw,
/// so it is better to lose the stamp — which `consolidate` counts as no
/// access, exactly as an abandoned retrieval is — than to hold the
/// caller for the whole [`WRITE_BUSY_TIMEOUT`] behind a writer that
/// happens to hold the lock. The stamps are best-effort by construction
/// (their failure is logged and the retrieval's answer returned), so the
/// shorter wait trades a silent, expected loss for an answer the caller
/// gets promptly.
const STAMP_BUSY_TIMEOUT: Duration = Duration::from_millis(100);

thread_local! {
    /// When the lock wait the current thread is in must give up, if one is.
    ///
    /// Set by [`arm_lock_wait`] before a statement that may wait for the
    /// lock and restored by [`restore_lock_wait`] once it has returned or
    /// failed, so a budget never leaks past the statement it was meant
    /// for — and cleared by [`clear_lock_wait`] where a connection is
    /// entered, so the fallback [`keep_waiting`] stores for an unarmed
    /// statement never reaches the next one. The busy handler runs on the
    /// thread that is waiting, which is
    /// what makes a thread-local the right home for it: two stores waiting
    /// on two threads never read each other's deadline.
    static LOCK_DEADLINE: std::cell::Cell<Option<std::time::Instant>> =
        const { std::cell::Cell::new(None) };
}

/// Bound the lock wait the current thread is about to enter to `budget`.
///
/// Returns the deadline that was in force, for
/// [`restore_lock_wait`]; a wait that began with none in force
/// (a statement outside every budgeted transaction) is bounded by
/// [`WRITE_BUSY_TIMEOUT`] from its first retry.
fn arm_lock_wait(budget: Duration) -> Option<std::time::Instant> {
    LOCK_DEADLINE.with(|deadline| deadline.replace(Some(deadline_after(budget))))
}

/// `budget` from now, or as far ahead as the clock reaches.
///
/// An `Instant` plus a `Duration` can overflow, and the crate denies
/// arithmetic that might panic. Every budget in this crate is a few
/// seconds, so the sum cannot overflow on any platform; were one to, the
/// budget steps down by half until the clock accepts it, which for a
/// budget that large is still a wait nobody outlives — never an early
/// give-up, which a saturating `now` would be.
fn deadline_after(budget: Duration) -> std::time::Instant {
    let now = std::time::Instant::now();
    let mut candidate = budget;
    let mut deadline = now.checked_add(candidate);
    while deadline.is_none() {
        candidate = candidate.div_f64(0.5);
        deadline = now.checked_add(candidate);
    }
    deadline.unwrap_or(now)
}

/// Put `previous` back as the thread's lock-wait deadline.
///
/// The counterpart of [`arm_lock_wait`], run whether the statement
/// succeeded or failed, so one transaction's short budget never shortens
/// the next one's wait. A fallback that [`keep_waiting`] set for the
/// statement goes with it: the cell returns to `previous` exactly, so a
/// wait that armed nothing and one that armed a budget both leave the
/// thread as they found it.
fn restore_lock_wait(previous: Option<std::time::Instant>) {
    LOCK_DEADLINE.with(|deadline| deadline.set(previous));
}

/// Start a fresh lock-wait episode on the thread entering a connection.
///
/// The fallback deadline [`keep_waiting`] writes for an unarmed statement
/// is stored in the cell above, and no statement ends by clearing it: a
/// thread that has waited once carries that deadline into whatever it runs
/// next. Nothing would refuse earlier — until the deadline passes, which
/// it does once the wait it was minted for is over — and then the next
/// unarmed statement on the thread, another connection's bootstrap
/// `CREATE` or a `PRAGMA` of its own, reads an expired deadline and
/// answers `SQLITE_BUSY` on its first callback: a refusal under contention
/// that nobody asked for. So the cell is cleared where a connection is
/// entered — [`SqliteMemoryStore::configure`],
/// [`SqliteMemoryStore::run_blocking`] and [`SqliteMemoryStore::len`], the
/// three places this crate runs a statement — and the fallback bounds the
/// operation that set it, never the one after.
fn clear_lock_wait() {
    LOCK_DEADLINE.with(|deadline| deadline.set(None));
}

/// The connection's busy handler: wait out a competing writer, within
/// the thread's deadline.
///
/// Installed once by the constructors and never replaced, so a test that
/// installs its own handler to observe the wait replaces a handler, not a
/// timeout set per statement. Each retry sleeps a millisecond — a busy
/// loop would spin the thread the waiter is blocking — and the wait ends
/// when the deadline in force passes. The deadline is the one
/// [`arm_lock_wait`] set for the statement, or, for a statement that armed
/// nothing — the bootstrap's `CREATE` statements, a `PRAGMA`, a read that
/// met a writer before any budget — one this handler sets on its first
/// retry and then keeps for the rest of the episode: it is written back
/// into the cell, not computed anew on every retry, so the wait is bounded
/// by [`WRITE_BUSY_TIMEOUT`] from the first retry and the statement that
/// waits without a budget cannot wait forever. An explicitly armed budget
/// is never replaced: the fallback fills an empty cell and nothing else.
/// Write-back into the cell is what keeps the wait bounded, and the
/// cell is cleared when a connection is entered
/// ([`clear_lock_wait`]), so a fallback bounds one operation's unarmed
/// wait and is never inherited by the statement after it.
fn keep_waiting(_count: i32) -> bool {
    std::thread::sleep(Duration::from_millis(1));
    let deadline = LOCK_DEADLINE.with(|deadline| {
        if deadline.get().is_none() {
            deadline.set(Some(deadline_after(WRITE_BUSY_TIMEOUT)));
        }
        deadline.get()
    });
    let Some(deadline) = deadline else {
        return false;
    };
    std::time::Instant::now() < deadline
}

#[cfg(test)]
mod tests {
    use super::{
        EntryRow, LOCK_DEADLINE, SqliteMemoryStore, WRITE_BUSY_TIMEOUT, access_count_column,
        arm_lock_wait, category_from_name, category_name, decode_entry, keep_waiting,
        millis_to_time, restore_lock_wait, time_to_millis,
    };
    use crate::error::SqliteMemoryError;
    use loopctl::memory::consolidate::ConsolidationConfig;
    use loopctl::memory::{LoopMemory, MemoryCategory, MemoryEntry};
    use rusqlite::{OptionalExtension, params};
    use std::future::Future;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, UNIX_EPOCH};
    use tracing_subscriber::layer::SubscriberExt;
    use uuid::Uuid;

    fn valid_row() -> EntryRow {
        EntryRow {
            id: "0b9a2c78-6d1e-4a3f-8f2c-9c5a6b7d8e9f".to_string(),
            category: "strategy".to_string(),
            memory: "verify the diff compiles".to_string(),
            tags: "[\"editing\"]".to_string(),
            created_at: 1_234_567_890_000,
            relevance: 0.42,
            access_count: 7,
            validated: 1,
            last_accessed: Some(1_234_567_891_000),
            last_decayed: None,
        }
    }

    #[test]
    fn decode_entry_rebuilds_every_field() {
        let entry = decode_entry(&valid_row()).unwrap();
        assert_eq!(entry.memory, "verify the diff compiles");
        assert_eq!(entry.category, MemoryCategory::Strategy);
        assert_eq!(entry.tags, vec!["editing".to_string()]);
        assert!((entry.relevance - 0.42).abs() < 1e-6);
        assert_eq!(entry.access_count, 7);
        assert!(entry.validated);
        assert_eq!(
            entry.created_at,
            UNIX_EPOCH + Duration::from_secs(1_234_567_890)
        );
        assert_eq!(entry.last_decayed, None);
    }

    #[test]
    fn decode_entry_rejects_a_non_uuid_id() {
        let mut row = valid_row();
        row.id = "not-a-uuid".to_string();
        assert!(matches!(
            decode_entry(&row),
            Err(SqliteMemoryError::InvalidEntry(_))
        ));
    }

    #[test]
    fn decode_entry_rejects_an_unknown_category() {
        let mut row = valid_row();
        row.category = "no_such_category".to_string();
        assert!(decode_entry(&row).is_err());
    }

    #[test]
    fn decode_entry_rejects_malformed_tags_json() {
        let mut row = valid_row();
        row.tags = "not json".to_string();
        assert!(decode_entry(&row).is_err());
    }

    #[test]
    fn decode_entry_rejects_a_negative_access_count() {
        let mut row = valid_row();
        row.access_count = -5;
        let decoded = decode_entry(&row);
        assert!(
            matches!(decoded, Err(SqliteMemoryError::InvalidEntry(_))),
            "a negative stored count is foreign corruption — rejected on \
            load like a malformed id or category, never surfaced as a \
            value"
        );
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn decode_entry_loads_the_largest_count_the_write_path_can_store() {
        let mut row = valid_row();
        row.access_count = i64::MAX;
        let entry = decode_entry(&row).unwrap();
        assert_eq!(
            entry.access_count,
            usize::try_from(i64::MAX).unwrap(),
            "the write path saturates at i64::MAX, so the ceiling a \
            legitimate store can produce loads back exactly — the \
            rejection bites only what no legitimate writer writes"
        );
    }

    #[test]
    fn category_names_round_trip_through_the_serde_form() {
        for category in [
            MemoryCategory::Fact,
            MemoryCategory::Strategy,
            MemoryCategory::ErrorPattern,
        ] {
            let name = category_name(category).unwrap();
            assert_eq!(category_from_name(&name).unwrap(), category);
        }
        assert!(category_from_name("unknown").is_err());
    }

    #[test]
    fn time_conversions_round_trip_at_millisecond_resolution() {
        let stamp = UNIX_EPOCH + Duration::from_millis(1_724_000_000_123);
        assert_eq!(millis_to_time(time_to_millis(stamp)), stamp);
    }

    #[test]
    fn pre_epoch_times_clamp_to_zero_and_negatives_to_the_epoch() {
        let before = UNIX_EPOCH - Duration::from_secs(10);
        assert_eq!(time_to_millis(before), 0);
        assert_eq!(millis_to_time(-1), UNIX_EPOCH);
    }

    #[test]
    fn huge_durations_saturate_instead_of_panicking() {
        let enormous = UNIX_EPOCH + Duration::from_millis(u64::MAX);
        assert_eq!(time_to_millis(enormous), i64::MAX);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn the_widest_access_count_saturates_to_the_column_ceiling() {
        assert_eq!(
            access_count_column(usize::MAX),
            i64::MAX,
            "a count past the column's width saturates at the ceiling — \
            never panics, never truncates"
        );
    }

    /// A subscriber that keeps the message of every event it is given.
    #[derive(Clone, Default)]
    struct Messages(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

    impl tracing::Subscriber for Messages {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _attributes: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _id: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _id: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            struct Keep(Option<String>);
            impl tracing::field::Visit for Keep {
                fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                    if field.name() == "message" {
                        self.0 = Some(value.to_string());
                    }
                }

                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if field.name() == "message" {
                        self.0 = Some(format!("{value:?}"));
                    }
                }
            }
            let mut keep = Keep(None);
            event.record(&mut keep);
            if let Some(message) = keep.0 {
                self.0.lock().unwrap().push(message);
            }
        }

        fn enter(&self, _id: &tracing::span::Id) {}

        fn exit(&self, _id: &tracing::span::Id) {}
    }

    /// The text of an event's `message` field, if it carries one.
    fn message_of(event: &tracing::Event<'_>) -> Option<String> {
        struct Keep(Option<String>);
        impl tracing::field::Visit for Keep {
            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                if field.name() == "message" {
                    self.0 = Some(value.to_string());
                }
            }

            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.0 = Some(format!("{value:?}"));
                }
            }
        }
        let mut keep = Keep(None);
        event.record(&mut keep);
        keep.0
    }

    /// A layer that keeps, for every event, the span entered on its thread
    /// when it fired beside the message.
    #[derive(Clone, Default)]
    struct Spanned(std::sync::Arc<std::sync::Mutex<KeptEvents>>);

    /// What [`Spanned`] keeps: each event's `(entered span's name, message)`.
    type KeptEvents = Vec<(Option<String>, String)>;

    impl<S> tracing_subscriber::Layer<S> for Spanned
    where
        S: tracing::Subscriber + for<'a> tracing_subscriber::registry::LookupSpan<'a>,
    {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if let Some(message) = message_of(event) {
                let span = ctx.lookup_current().map(|span| span.name().to_string());
                self.0.lock().unwrap().push((span, message));
            }
        }
    }

    /// Arm a store's connection with a probe that flips the first time
    /// SQLite refuses it a lock and asks whether to wait.
    ///
    /// The signal a write-lock test needs: the worker has passed the
    /// connection-time abandonment check and reached the database's write
    /// lock, which a competing writer holds. Owning the connection mutex
    /// says less — a worker can take it and pause before that check — and
    /// a test that drops the future in that pause watches the worker decline
    /// at the first fence instead. Install before the worker exists: the
    /// handler replaces the store's own, so it also bounds its own retries,
    /// and a transaction's short stamp budget no longer applies to it.
    fn arm_write_lock_probe(conn: &std::sync::Mutex<rusqlite::Connection>) -> Arc<AtomicBool> {
        let waiting = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&waiting);
        let mut attempts = 0_usize;
        conn.lock()
            .unwrap()
            .busy_handler(Some(move |_count: i32| {
                flag.store(true, Ordering::SeqCst);
                attempts = attempts.saturating_add(1);
                std::thread::sleep(Duration::from_millis(1));
                attempts < 5_000
            }))
            .expect("the probe installs");
        waiting
    }

    /// Wait, bounded, until the probe flips.
    fn wait_for_the_write_lock_wait(waiting: &AtomicBool) {
        let deadline = std::time::Instant::now()
            .checked_add(Duration::from_secs(3))
            .expect("three seconds fit on the clock");
        while !waiting.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the worker never reached the database's write-lock wait"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// A layer that keeps every field of every event, as `(name, value)`.
    #[derive(Clone, Default)]
    struct Fields(std::sync::Arc<std::sync::Mutex<Vec<FieldList>>>);

    /// What [`Fields`] keeps for one event: every field, rendered.
    type FieldList = Vec<(String, String)>;

    impl<S> tracing_subscriber::Layer<S> for Fields
    where
        S: tracing::Subscriber,
    {
        fn register_callsite(
            &self,
            _metadata: &'static tracing::Metadata<'static>,
        ) -> tracing::subscriber::Interest {
            tracing::subscriber::Interest::always()
        }

        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            struct Keep(FieldList);
            impl tracing::field::Visit for Keep {
                fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                    self.0.push((field.name().to_string(), value.to_string()));
                }

                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    self.0
                        .push((field.name().to_string(), format!("{value:?}")));
                }

                fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
                    self.0.push((field.name().to_string(), value.to_string()));
                }

                fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
                    self.0.push((field.name().to_string(), value.to_string()));
                }

                fn record_bool(&mut self, field: &tracing::field::Field, value: bool) {
                    self.0.push((field.name().to_string(), value.to_string()));
                }
            }
            let mut keep = Keep(Vec::new());
            event.record(&mut keep);
            self.0.lock().unwrap().push(keep.0);
        }
    }

    /// A fresh directory and the database path inside it.
    fn scratch_dir(tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        let dir =
            std::env::temp_dir().join(format!("loopctl-sqlite-unit-{}-{tag}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("memory.db");
        (dir, path)
    }

    #[test]
    fn an_operation_abandoned_before_its_worker_takes_the_connection_never_runs() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let store = SqliteMemoryStore::in_memory().unwrap();
        let held = store.conn.lock().unwrap();
        let (ran_tx, ran_rx) = std::sync::mpsc::channel::<()>();
        let messages = Messages::default();
        {
            let _scoped = tracing::subscriber::set_default(messages.clone());
            // A callsite's interest is cached process-wide from whichever
            // thread first reaches it; without a subscriber that is "never",
            // and the notice this test waits for would never be constructed.
            tracing::callsite::rebuild_interest_cache();
            runtime.block_on(async {
                let mut write = std::pin::pin!(SqliteMemoryStore::run_blocking(
                    std::sync::Arc::clone(&store.conn),
                    move |_conn, _abandoned| {
                        ran_tx.send(()).expect("the test is still listening");
                        Ok(())
                    },
                ));
                let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
                assert!(
                    write.as_mut().poll(&mut cx).is_pending(),
                    "the first poll hands the work off and answers at once"
                );
            });
        }
        drop(held);
        // The worker takes the connection, finds the operation abandoned —
        // its future went with the block above — and says so through the
        // dispatcher its caller had: the notice is the positive signal,
        // since "the work never ran" cannot be waited for.
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while !messages
            .0
            .lock()
            .unwrap()
            .iter()
            .any(|message| message.contains("abandoned"))
        {
            assert!(
                std::time::Instant::now() < deadline,
                "the worker never declined the abandoned operation; it ran the work: {}",
                ran_rx.try_recv().is_ok()
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            ran_rx.try_recv().is_err(),
            "the abandoned operation's work never ran"
        );
    }

    #[test]
    fn a_store_polled_outside_any_tokio_runtime_runs_its_work_on_the_polling_thread() {
        let store = SqliteMemoryStore::in_memory().unwrap();
        let mut write = std::pin::pin!(store.store(MemoryEntry::new(
            MemoryCategory::Fact,
            "polled with no runtime behind it",
        )));
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(
            matches!(write.as_mut().poll(&mut cx), std::task::Poll::Ready(Ok(()))),
            "with no runtime entered the write runs to completion inside its poll, as it did before the offload"
        );
        assert_eq!(store.len(), 1);
    }

    #[test]
    fn a_write_abandoned_while_it_waits_for_the_write_lock_never_commits_whatever_another_store_wrote()
     {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("abandoned-write-lock");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let other = SqliteMemoryStore::open(&path).unwrap();
        let entry = MemoryEntry::new(MemoryCategory::Fact, "the write its caller abandons");
        let id = entry.id;
        // The bootstrap's own writes (the full-text shadow tables) are this
        // connection's baseline; the abandoned write must add nothing to it.
        let before = store.conn.lock().unwrap().total_changes();
        let saboteur = rusqlite::Connection::open(&path).unwrap();
        saboteur.execute_batch("BEGIN IMMEDIATE").unwrap();
        let waiting = arm_write_lock_probe(&store.conn);
        runtime.block_on(async {
            let mut write = std::pin::pin!(store.store(entry));
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(
                write.as_mut().poll(&mut cx).is_pending(),
                "the first poll hands the write off and answers at once"
            );
            // The worker holds the connection — so it has passed the
            // connection-time check, since the flag is not set yet — and
            // is waiting for the write lock the saboteur holds. Its caller
            // then gives up on it, and the lock is released: only the
            // write-lock-time check stands between the flag and the commit.
            wait_for_the_write_lock_wait(&waiting);
        });
        saboteur.execute_batch("ROLLBACK").unwrap();
        drop(store.conn.lock().unwrap());
        let changes = store.conn.lock().unwrap().total_changes();
        assert_eq!(
            changes, before,
            "a write its caller abandoned while it waited for the write lock never commits"
        );

        let mut replacement = MemoryEntry::new(MemoryCategory::Fact, "the replacement");
        replacement.id = id;
        runtime.block_on(other.store(replacement)).unwrap();
        let kept = runtime.block_on(store.retrieve("replacement", 5)).unwrap();
        assert_eq!(
            kept.len(),
            1,
            "the replacement written through a separately opened store is the row that remains: {kept:?}"
        );
        assert_eq!(kept[0].memory, "the replacement");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_retrieval_abandoned_while_it_waits_for_the_write_lock_counts_no_access() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("abandoned-stamps");
        let store = SqliteMemoryStore::open(&path).unwrap();
        runtime
            .block_on(store.store(MemoryEntry::new(
                MemoryCategory::Fact,
                "an entry the query word reaches",
            )))
            .unwrap();
        let saboteur = rusqlite::Connection::open(&path).unwrap();
        saboteur.execute_batch("BEGIN IMMEDIATE").unwrap();
        let waiting = arm_write_lock_probe(&store.conn);
        runtime.block_on(async {
            let mut read = std::pin::pin!(store.retrieve("reaches", 5));
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(read.as_mut().poll(&mut cx).is_pending());
            // As below: the worker holds the connection with the flag
            // still unset, so it has passed the connection-time check, and
            // waits for the write lock to stamp; only the write-lock-time
            // check can still see the flag its caller is about to set.
            wait_for_the_write_lock_wait(&waiting);
        });
        saboteur.execute_batch("ROLLBACK").unwrap();
        drop(store.conn.lock().unwrap());
        let stamps: i64 = store
            .conn
            .lock()
            .unwrap()
            .query_row("SELECT COUNT(*) FROM access_stamps", [], |row| row.get(0))
            .unwrap();
        assert_eq!(
            stamps, 0,
            "an access nobody received is not an access: the abandoned retrieval left no stamps"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_warning_from_the_worker_is_filed_under_the_span_its_caller_was_in() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("spanned-warning");
        let store = SqliteMemoryStore::open(&path).unwrap();
        runtime
            .block_on(store.store(MemoryEntry::new(
                MemoryCategory::Fact,
                "an entry the query word reaches",
            )))
            .unwrap();
        let saboteur = rusqlite::Connection::open(&path).unwrap();
        saboteur.execute_batch("DROP TABLE access_stamps").unwrap();
        let seen = Spanned::default();
        let subscriber = tracing_subscriber::Registry::default().with(seen.clone());
        {
            let _scoped = tracing::subscriber::set_default(subscriber);
            // As in the abandonment test: the callsite's interest was cached
            // by whichever thread reached it first, maybe without a subscriber.
            tracing::callsite::rebuild_interest_cache();
            let span = tracing::info_span!(target: "loopctl_sqlite", "the_callers_span");
            let _in = span.enter();
            runtime.block_on(store.retrieve("reaches", 5)).unwrap();
        }
        let events = seen.0.lock().unwrap();
        let warning = events
            .iter()
            .find(|(_, message)| message.contains("recording access stamps failed"))
            .expect("the worker's warning reached the caller's subscriber");
        assert_eq!(
            warning.0.as_deref(),
            Some("the_callers_span"),
            "filed under the span the caller was in on the polling thread"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_consolidation_pass_reports_its_statistics_when_it_commits() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("consolidation-outcome");
        let store = SqliteMemoryStore::open(&path).unwrap();
        for text in [
            "the first entry a consolidation pass will see",
            "the second entry a consolidation pass will see",
        ] {
            runtime
                .block_on(store.store(MemoryEntry::new(MemoryCategory::Fact, text)))
                .unwrap();
        }
        let seen = Fields::default();
        let stats = {
            let _scoped = tracing::subscriber::set_default(
                tracing_subscriber::Registry::default().with(seen.clone()),
            );
            // The commit event's callsite may already be cached as "never"
            // by a test that reached it without a subscriber; rebuild so
            // this one's subscriber decides.
            tracing::callsite::rebuild_interest_cache();
            runtime.block_on(store.consolidate()).unwrap()
        };
        let events = seen.0.lock().unwrap();
        let committed = events
            .iter()
            .find(|fields| {
                fields.contains(&(
                    "message".to_string(),
                    "consolidation pass committed".to_string(),
                ))
            })
            .unwrap_or_else(|| panic!("no commit event reached the subscriber: {events:?}"));
        for (name, value) in [
            ("entries_before", stats.entries_before),
            ("entries_after", stats.entries_after),
            ("pruned", stats.pruned),
            ("merged", stats.merged),
        ] {
            assert!(
                committed.contains(&(name.to_string(), value.to_string())),
                "{name} rides the commit event: {committed:?}"
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_write_past_the_write_lock_check_commits_whatever_its_caller_does_afterwards() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let store = SqliteMemoryStore::in_memory().unwrap();
        let entry = MemoryEntry::new(
            MemoryCategory::Fact,
            "a write its caller lets go of after the check",
        );
        let stored = runtime.block_on(SqliteMemoryStore::run_blocking(
            std::sync::Arc::clone(&store.conn),
            move |conn, abandoned| {
                let Some(tx) = SqliteMemoryStore::write_lock_or_abandoned(
                    conn,
                    abandoned,
                    WRITE_BUSY_TIMEOUT,
                )?
                else {
                    return Err(SqliteMemoryError::Worker("unreachable".into()));
                };
                // The caller lets go exactly here: the check has passed
                // and the write lock is this transaction's. What it does
                // from now on cannot reach the write.
                abandoned.store(true, std::sync::atomic::Ordering::Release);
                SqliteMemoryStore::insert_entry(&tx, &entry, 0)?;
                tx.commit().map_err(SqliteMemoryError::from)
            },
        ));
        assert!(
            stored.is_ok(),
            "the write past the check completes: {stored:?}"
        );
        assert_eq!(
            store.len(),
            1,
            "a caller that dropped after the check finds the write landed — the timeout was indeterminate, not a failure"
        );
    }

    #[test]
    fn a_read_back_through_the_same_store_waits_for_the_timed_out_write_to_settle() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("read-back-boundary");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let before = store.conn.lock().unwrap().total_changes();
        let saboteur = rusqlite::Connection::open(&path).unwrap();
        saboteur.execute_batch("BEGIN IMMEDIATE").unwrap();
        let waiting = arm_write_lock_probe(&store.conn);
        runtime.block_on(async {
            let mut write = std::pin::pin!(store.store(MemoryEntry::new(
                MemoryCategory::Fact,
                "the write that times out",
            )));
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(write.as_mut().poll(&mut cx).is_pending());
            wait_for_the_write_lock_wait(&waiting);
        });
        // The read-back starts at once, through the same store. Its worker
        // cannot take the connection the write's worker holds — which it
        // holds until it has committed or declined, and cannot while the
        // competing writer holds the database — so the answer cannot arrive
        // before the write's outcome is fixed.
        let mut read = std::pin::pin!(store.retrieve("times out", 5));
        // Polled inside the runtime's context, so the read takes the
        // blocking pool like any other; outside one it would run inline.
        let (first, second) = runtime.block_on(async {
            let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
            let first = read.as_mut().poll(&mut cx).is_pending();
            std::thread::sleep(Duration::from_millis(50));
            (first, read.as_mut().poll(&mut cx).is_pending())
        });
        assert!(first, "the read-back is held behind the write's worker");
        assert!(
            second,
            "and still is while the competing writer holds the database"
        );
        saboteur.execute_batch("ROLLBACK").unwrap();
        let outcome = runtime.block_on(read);
        assert_eq!(
            outcome.unwrap().len(),
            0,
            "the answer arrives once the worker declined the abandoned write: nothing was written"
        );
        assert_eq!(
            store.conn.lock().unwrap().total_changes(),
            before,
            "and the database agrees"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_replaced_entry_starts_with_no_access_history() {
        // The consolidation pass logs its statistics at a callsite a
        // sibling test reads under its own subscriber; a callsite's interest
        // is registered once, from the first thread to reach it, with that
        // thread's dispatcher. Reaching it here with no dispatcher would
        // cache "never" for the sibling, so this test keeps a dispatcher.
        let _scoped = tracing::subscriber::set_default(tracing_subscriber::Registry::default());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("replaced-stamps");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let mut replacement =
            MemoryEntry::new(MemoryCategory::Fact, "the content nobody was delivered");
        let id = replacement.id;
        runtime.block_on(store.store(replacement.clone())).unwrap();
        // A retrieval that matches stamps the id — and its caller is about
        // to be shown nothing of what replaced it.
        runtime
            .block_on(store.retrieve("delivered", 5))
            .expect("the first retrieval answers");
        replacement.memory = "the replacement under the same id".to_string();
        runtime.block_on(store.store(replacement)).unwrap();
        runtime.block_on(store.consolidate()).unwrap();
        let kept = runtime
            .block_on(store.retrieve("replacement", 5))
            .expect("the replacement answers");
        assert_eq!(kept.len(), 1);
        assert_eq!(
            kept[0].access_count, 0,
            "the stamp left for the old content never counts for the replacement"
        );
        assert_eq!(
            kept[0].last_accessed, None,
            "nor does its recency: a replaced entry starts with no access history"
        );
        assert_eq!(kept[0].id, id);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_stamp_that_saw_a_replaced_version_never_counts_for_the_replacement() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("stale-stamp");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let other = SqliteMemoryStore::open(&path).unwrap();
        let id = Uuid::new_v4();
        let mut old =
            MemoryEntry::new(MemoryCategory::Fact, "the old content nobody was delivered");
        old.id = id;
        runtime.block_on(store.store(old)).unwrap();

        // A retrieval selects the old row and reads its generation — then
        // pauses before stamping.
        let seen = {
            let conn = store.conn.lock().unwrap();
            let selected = SqliteMemoryStore::top_entries(&conn, "old", &["old"], 5).unwrap();
            assert_eq!(selected.len(), 1);
            selected[0].2
        };
        assert_eq!(seen, 0, "the first version of the row is generation zero");

        // Another connection replaces the entry under the same id, clearing
        // the stamps pending for it.
        let mut replacement = MemoryEntry::new(MemoryCategory::Fact, "the replacement");
        replacement.id = id;
        runtime.block_on(other.store(replacement)).unwrap();

        // The first retrieval's stamp lands afterwards, carrying the
        // generation it saw.
        let flag = AtomicBool::new(false);
        {
            let mut conn = store.conn.lock().unwrap();
            SqliteMemoryStore::record_access_stamps(&mut conn, &[(id, seen)], &flag).unwrap();
        }
        runtime.block_on(store.consolidate()).unwrap();
        let kept = runtime.block_on(store.retrieve("replacement", 5)).unwrap();
        assert_eq!(kept.len(), 1);
        assert_eq!(
            kept[0].access_count, 0,
            "a stamp for the replaced version is no access for the replacement"
        );
        assert_eq!(kept[0].last_accessed, None, "nor its recency");

        // The control: a stamp carrying the row's current generation counts.
        let current = {
            let conn = store.conn.lock().unwrap();
            conn.query_row(
                "SELECT generation FROM memory_entries WHERE id = ?1",
                [id.to_string()],
                |row| row.get::<_, i64>(0),
            )
            .unwrap()
        };
        assert_eq!(current, 1, "the replacement bumped the generation");
        {
            let mut conn = store.conn.lock().unwrap();
            SqliteMemoryStore::record_access_stamps(&mut conn, &[(id, current)], &flag).unwrap();
        }
        runtime.block_on(store.consolidate()).unwrap();
        let kept = runtime.block_on(store.retrieve("replacement", 5)).unwrap();
        assert_eq!(
            kept[0].access_count, 1,
            "a stamp that saw the current content is counted as that content's access"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_older_generation_stamp_leaves_the_newer_stamp_s_time_alone() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("stamp-pairing");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let other = SqliteMemoryStore::open(&path).unwrap();
        let id = Uuid::new_v4();
        let mut first = MemoryEntry::new(MemoryCategory::Fact, "the replaced content");
        first.id = id;
        runtime.block_on(store.store(first)).unwrap();
        let mut replacement = MemoryEntry::new(MemoryCategory::Fact, "the current content");
        replacement.id = id;
        runtime.block_on(other.store(replacement)).unwrap();

        // A stamp for the current generation is on file at a known time,
        // then a delayed stamp that saw the replaced content lands later.
        let stamped_at = time_to_millis(UNIX_EPOCH + Duration::from_secs(1_000));
        store
            .conn
            .lock()
            .unwrap()
            .execute(
                "INSERT INTO access_stamps (id, stamped_at, generation) VALUES (?1, ?2, 1)",
                params![id.to_string(), stamped_at],
            )
            .unwrap();
        let flag = AtomicBool::new(false);
        {
            let mut conn = store.conn.lock().unwrap();
            SqliteMemoryStore::record_access_stamps(&mut conn, &[(id, 0)], &flag).unwrap();
        }
        let (kept_time, kept_generation): (i64, i64) = store
            .conn
            .lock()
            .unwrap()
            .query_row(
                "SELECT stamped_at, generation FROM access_stamps WHERE id = ?1",
                [id.to_string()],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(
            (kept_time, kept_generation),
            (stamped_at, 1),
            "the older generation's stamp neither replaces the time nor the generation"
        );
        runtime.block_on(store.consolidate()).unwrap();
        let kept = runtime.block_on(store.retrieve("current", 5)).unwrap();
        assert_eq!(
            kept[0].last_accessed,
            Some(UNIX_EPOCH + Duration::from_secs(1_000)),
            "the replacement's recency is the stamp that saw it, not the later one that did not"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_restored_id_continues_its_generations_after_a_prune() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("generation-counter");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let id = Uuid::new_v4();
        let mut entry = MemoryEntry::new(MemoryCategory::Fact, "the content before the prune");
        entry.id = id;
        runtime.block_on(store.store(entry.clone())).unwrap();
        let generation = |id: Uuid| -> i64 {
            store
                .conn
                .lock()
                .unwrap()
                .query_row(
                    "SELECT generation FROM memory_entries WHERE id = ?1",
                    [id.to_string()],
                    |row| row.get(0),
                )
                .optional()
                .unwrap()
                .unwrap_or(-1)
        };
        assert_eq!(generation(id), 0);

        // A consolidation pass that prunes everything removes the row.
        let pruning =
            SqliteMemoryStore::open(&path)
                .unwrap()
                .with_consolidation(ConsolidationConfig {
                    prune_floor: 1.0,
                    ..ConsolidationConfig::default()
                });
        runtime.block_on(pruning.consolidate()).unwrap();
        assert_eq!(generation(id), -1, "the prune removed the row");

        // The host re-stores the retained id under new content: the numbers
        // continue, so no stamp that names an old generation can match.
        entry.memory = "the content restored after the prune".to_string();
        runtime.block_on(store.store(entry)).unwrap();
        assert_eq!(
            generation(id),
            1,
            "a restored id never reuses a generation an older stamp may still name"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_newer_generation_stamp_takes_its_own_time_with_it() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("stamp-newer");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let id = Uuid::new_v4();
        let mut first = MemoryEntry::new(MemoryCategory::Fact, "the replaced content");
        first.id = id;
        runtime.block_on(store.store(first)).unwrap();
        let mut replacement = MemoryEntry::new(MemoryCategory::Fact, "the current content");
        replacement.id = id;
        runtime.block_on(store.store(replacement)).unwrap();

        // The stamp on file is for an older generation but carries a later
        // time than any stamp written now; a stamp for the current
        // generation replaces both fields rather than losing on time.
        let later_than_now = time_to_millis(UNIX_EPOCH + Duration::from_secs(10_000_000_000));
        store
            .conn
            .lock()
            .unwrap()
            .execute(
                "INSERT INTO access_stamps (id, stamped_at, generation) VALUES (?1, ?2, 0)",
                params![id.to_string(), later_than_now],
            )
            .unwrap();
        let flag = AtomicBool::new(false);
        let stamp = |flag: &AtomicBool| {
            let mut conn = store.conn.lock().unwrap();
            SqliteMemoryStore::record_access_stamps(&mut conn, &[(id, 1)], flag).unwrap();
            let (stamped_at, generation): (i64, i64) = conn
                .query_row(
                    "SELECT stamped_at, generation FROM access_stamps WHERE id = ?1",
                    [id.to_string()],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .unwrap();
            (stamped_at, generation)
        };
        let (first_time, first_generation) = stamp(&flag);
        assert_eq!(
            (first_time < later_than_now, first_generation),
            (true, 1),
            "the newer generation's stamp brings its own time, earlier than the older stamp's"
        );
        let (second_time, second_generation) = stamp(&flag);
        assert_eq!(
            (second_time >= first_time, second_generation),
            (true, 1),
            "two stamps of the same generation keep the later time"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_migration_racing_another_connection_waits_for_the_lock_and_finds_the_column() {
        // A database written before the `generation` columns, with every
        // other object the bootstrap makes already in place, so the
        // migration's own transaction is the first statement of an open
        // that needs the write lock. Another connection holds that lock
        // mid-migration, both columns added and uncommitted, while this one
        // is opened: the probe flips only when SQLite refuses the open the
        // lock and asks whether to wait — the signal a sleep cannot give —
        // and the open then finds both columns there. An unlocked migration
        // reads the schema first, meets the lock at its own ALTER, and
        // fails on the column the holder committed meanwhile.
        let (dir, path) = scratch_dir("migration-race");
        {
            let store = SqliteMemoryStore::open(&path).unwrap();
            store
                .conn
                .lock()
                .unwrap()
                .execute_batch(
                    "ALTER TABLE memory_entries DROP COLUMN generation;
                     ALTER TABLE access_stamps DROP COLUMN generation;",
                )
                .unwrap();
        }
        let holder = rusqlite::Connection::open(&path).unwrap();
        holder
            .execute_batch(
                "BEGIN IMMEDIATE;
                 ALTER TABLE memory_entries ADD COLUMN generation INTEGER NOT NULL DEFAULT 0;
                 ALTER TABLE access_stamps ADD COLUMN generation INTEGER NOT NULL DEFAULT 0;",
            )
            .unwrap();
        let opener = std::sync::Mutex::new(rusqlite::Connection::open(&path).unwrap());
        let waiting = arm_write_lock_probe(&opener);
        let opening =
            std::thread::spawn(move || SqliteMemoryStore::configure(&mut opener.lock().unwrap()));
        wait_for_the_write_lock_wait(&waiting);
        holder.execute_batch("COMMIT").unwrap();
        opening
            .join()
            .unwrap()
            .expect("the open succeeds once the holder commits, not a duplicate column name");
        let probe = rusqlite::Connection::open(&path).unwrap();
        for table in ["memory_entries", "access_stamps"] {
            let columns: i64 = probe
                .query_row(
                    &format!(
                        "SELECT count(*) FROM pragma_table_info('{table}') WHERE name = 'generation'"
                    ),
                    [],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(columns, 1, "{table} carries one generation column, not two");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_prune_leaves_nothing_behind_per_id() {
        // Generations come from one sequence row that no prune touches, so
        // the file's logical state stays bounded by its live entries:
        // however many ids a store has held and pruned, nothing is kept per
        // id — the tables are the three the bootstrap names, and the
        // sequence is one row holding the last generation any of them
        // allocated.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("generation-sequence");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let ids: [Uuid; 8] = std::array::from_fn(|_| Uuid::new_v4());
        for id in &ids {
            let mut entry = MemoryEntry::new(MemoryCategory::Fact, "content the prune removes");
            entry.id = *id;
            runtime.block_on(store.store(entry)).unwrap();
        }
        let pruning =
            SqliteMemoryStore::open(&path)
                .unwrap()
                .with_consolidation(ConsolidationConfig {
                    prune_floor: 1.0,
                    ..ConsolidationConfig::default()
                });
        runtime.block_on(pruning.consolidate()).unwrap();
        let conn = store.conn.lock().unwrap();
        let mut statement = conn
            .prepare(
                "SELECT name FROM sqlite_master WHERE type = 'table' \
                 AND name NOT LIKE 'memory_fts%' ORDER BY name",
            )
            .unwrap();
        let tables: Vec<String> = statement
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            tables,
            ["access_stamps", "generation_sequence", "memory_entries"],
            "one table each for entries, stamps and the sequence; nothing per id"
        );
        drop(statement);
        let live: (i64, i64, i64) = conn
            .query_row(
                "SELECT (SELECT count(*) FROM memory_entries),
                        (SELECT count(*) FROM generation_sequence),
                        (SELECT generation FROM generation_sequence WHERE singleton = 1)",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        drop(conn);
        assert_eq!(
            live,
            (0, 1, 7),
            "the prune removed every row; the sequence is one row at the last allocation, the eighth store's 7"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_pre_generation_binarys_writes_bypass_the_generation_rule_after_a_handback() {
        // Characterizes a database handed back to a binary from before the
        // generation columns — why the handback is unsupported — by running
        // that binary's statements verbatim. Its stamp upsert moves a pending
        // stamp's time with no regard for the generation it names, so this
        // version then counts the older binary's access for the content at
        // that generation. Its store replaces the row without the column, so
        // the row is at generation 0 again, and it clears no stamps, so one
        // pending from before the handback counts for the content the older
        // binary wrote, which nobody retrieved.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("handback");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let moved = Uuid::new_v4();
        let mut first = MemoryEntry::new(
            MemoryCategory::Fact,
            "the content replaced before the handback",
        );
        first.id = moved;
        runtime.block_on(store.store(first)).unwrap();
        let mut replacement =
            MemoryEntry::new(MemoryCategory::Fact, "the replacement at generation one");
        replacement.id = moved;
        runtime.block_on(store.store(replacement)).unwrap();
        let reset = Uuid::new_v4();
        let mut before = MemoryEntry::new(
            MemoryCategory::Fact,
            "the content the older binary replaces",
        );
        before.id = reset;
        runtime.block_on(store.store(before)).unwrap();
        let later = UNIX_EPOCH + Duration::from_secs(10_000_000_000);
        {
            let mut conn = store.conn.lock().unwrap();
            SqliteMemoryStore::record_access_stamps(
                &mut conn,
                &[(moved, 1), (reset, 0)],
                &AtomicBool::new(false),
            )
            .unwrap();
            conn.execute(
                "INSERT INTO access_stamps (id, stamped_at) VALUES (?1, ?2) \
                 ON CONFLICT(id) DO UPDATE SET stamped_at = max(stamped_at, excluded.stamped_at)",
                params![moved.to_string(), time_to_millis(later)],
            )
            .unwrap();
            let stamp: (i64, i64) = conn
                .query_row(
                    "SELECT stamped_at, generation FROM access_stamps WHERE id = ?1",
                    [moved.to_string()],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .unwrap();
            assert_eq!(
                stamp,
                (time_to_millis(later), 1),
                "the older binary moved the time of the generation-1 stamp and left its generation"
            );
            conn.execute(
                "INSERT OR REPLACE INTO memory_entries \
                 (id, category, memory, tags, created_at, relevance, access_count, validated, \
                  last_accessed, last_decayed) \
                 VALUES (?1, 'fact', ?2, '[]', ?3, 1.0, 0, 1, NULL, NULL)",
                params![
                    reset.to_string(),
                    "the content the older binary wrote",
                    time_to_millis(UNIX_EPOCH + Duration::from_secs(1_700_000_000))
                ],
            )
            .unwrap();
            let after: (i64, i64) = conn
                .query_row(
                    "SELECT (SELECT generation FROM memory_entries WHERE id = ?1),
                            (SELECT count(*) FROM access_stamps WHERE id = ?1)",
                    [reset.to_string()],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .unwrap();
            assert_eq!(
                after,
                (0, 1),
                "the older binary's store put the row back at generation 0 and cleared no stamp"
            );
        }
        runtime.block_on(store.consolidate()).unwrap();
        let hits = runtime
            .block_on(store.retrieve("generation one", 5))
            .unwrap();
        let credited = hits
            .iter()
            .find(|hit| hit.id == moved)
            .expect("the replacement survived the pass");
        assert_eq!(
            (credited.access_count, credited.last_accessed),
            (1, Some(later)),
            "the older binary's later time counts for the generation it never named"
        );
        let hits = runtime
            .block_on(store.retrieve("older binary wrote", 5))
            .unwrap();
        let credited = hits
            .iter()
            .find(|hit| hit.id == reset)
            .expect("the older binary's content survived the pass");
        assert_eq!(
            credited.access_count, 1,
            "a stamp pending from before the handback counts for content nobody retrieved"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_migrated_database_seeds_its_sequence_so_a_restored_id_rejects_a_stale_stamp() {
        // A database written before the generation columns holds every row
        // at generation 0, and its sequence has allocated nothing. A
        // retrieval of one such row reads generation 0 and pauses before
        // stamping; another connection prunes the row; the host restores the
        // id under new content — and the delayed stamp, still generation 0,
        // must not count for the replacement. The open seeds the sequence
        // from the generations on file, so the restoration takes generation 1
        // and the stamp's generation no longer matches.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("migrated-sequence");
        let id = Uuid::new_v4();
        let mut entry = MemoryEntry::new(MemoryCategory::Fact, "the migrated content");
        entry.id = id;
        {
            let store = SqliteMemoryStore::open(&path).unwrap();
            runtime.block_on(store.store(entry.clone())).unwrap();
            store
                .conn
                .lock()
                .unwrap()
                .execute_batch(
                    "DELETE FROM generation_sequence;
                     ALTER TABLE memory_entries DROP COLUMN generation;
                     ALTER TABLE access_stamps DROP COLUMN generation;",
                )
                .unwrap();
        }
        let store = SqliteMemoryStore::open(&path).unwrap();

        let pruning =
            SqliteMemoryStore::open(&path)
                .unwrap()
                .with_consolidation(ConsolidationConfig {
                    prune_floor: 1.0,
                    ..ConsolidationConfig::default()
                });
        runtime.block_on(pruning.consolidate()).unwrap();
        entry.memory = "the content restored after the prune".to_string();
        runtime.block_on(store.store(entry)).unwrap();
        let generation: i64 = store
            .conn
            .lock()
            .unwrap()
            .query_row(
                "SELECT generation FROM memory_entries WHERE id = ?1",
                [id.to_string()],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            generation, 1,
            "a restored id on a migrated file never reuses generation 0"
        );
        SqliteMemoryStore::record_access_stamps(
            &mut store.conn.lock().unwrap(),
            &[(id, 0)],
            &AtomicBool::new(false),
        )
        .unwrap();
        runtime.block_on(store.consolidate()).unwrap();
        let hits = runtime
            .block_on(store.retrieve("restored after the prune", 5))
            .unwrap();
        let restored = hits
            .iter()
            .find(|hit| hit.id == id)
            .expect("the restored row survived the pass");
        assert_eq!(
            (restored.access_count, restored.last_accessed),
            (0, None),
            "the stale generation-0 stamp never counts for the replacement"
        );
        let seeded: i64 = store
            .conn
            .lock()
            .unwrap()
            .query_row(
                "SELECT generation FROM generation_sequence WHERE singleton = 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            seeded, 1,
            "the open seeded the sequence from the file's highest generation, 0, and the one store since took 1"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_without_a_sequence_row_seeds_from_its_stamps_too() {
        // Generations can outlive their rows only in stamps: a file that
        // carries numbers but no sequence row — one written by a build
        // before the sequence — has its highest in a stamp for a row already
        // pruned. The seed reads both tables, so the next store allocates
        // above the stamp and not merely above the rows.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("stamped-sequence");
        let pruned = Uuid::new_v4();
        {
            let store = SqliteMemoryStore::open(&path).unwrap();
            store
                .conn
                .lock()
                .unwrap()
                .execute_batch(&format!(
                    "INSERT INTO memory_entries \
                         (id, category, memory, tags, created_at, relevance, access_count, validated, \
                          generation) \
                     VALUES ('{}', 'fact', 'a row the file keeps', '[]', 1, 1.0, 0, 1, 3);
                     INSERT INTO access_stamps (id, stamped_at, generation) VALUES ('{pruned}', 5, 5);
                     DELETE FROM generation_sequence;",
                    Uuid::new_v4()
                ))
                .unwrap();
        }
        let store = SqliteMemoryStore::open(&path).unwrap();
        let entry = MemoryEntry::new(MemoryCategory::Fact, "the first store after the seed");
        runtime.block_on(store.store(entry)).unwrap();
        let generation: i64 = store
            .conn
            .lock()
            .unwrap()
            .query_row(
                "SELECT generation FROM memory_entries WHERE memory = 'the first store after the seed'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            generation, 6,
            "seeded from the stamp's 5, above the rows' 3, the store allocated once more"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_with_its_own_sequence_is_not_reseeded_on_open() {
        // A file this version has written keeps its sequence: it stands above
        // the rows once a prune has removed the highest of them. Reseeding
        // from the rows on open would lower it, and a restored id would take
        // back the generation its own earlier content had — the reuse the
        // sequence exists to prevent. The row with the highest generation is
        // removed here the way a prune removes it, and a lower row stays, so
        // a reseed from the rows would lower the sequence.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("kept-sequence");
        let mut entry = MemoryEntry::new(
            MemoryCategory::Fact,
            "the content with the highest generation",
        );
        let id = entry.id;
        {
            let store = SqliteMemoryStore::open(&path).unwrap();
            runtime
                .block_on(store.store(MemoryEntry::new(
                    MemoryCategory::Fact,
                    "a row of a lower generation",
                )))
                .unwrap();
            runtime.block_on(store.store(entry.clone())).unwrap();
            store
                .conn
                .lock()
                .unwrap()
                .execute("DELETE FROM memory_entries WHERE id = ?1", [id.to_string()])
                .unwrap();
        }
        let store = SqliteMemoryStore::open(&path).unwrap();
        entry.memory = "the content restored after the reopen".to_string();
        runtime.block_on(store.store(entry)).unwrap();
        let generation: i64 = store
            .conn
            .lock()
            .unwrap()
            .query_row(
                "SELECT generation FROM memory_entries WHERE id = ?1",
                [id.to_string()],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            generation, 2,
            "the reopen left the sequence at the removed row's 1, and the restoration took the generation after it, not the row's own again"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_fresh_database_opens_with_its_sequence_unseeded() {
        // Nothing on file, nothing to seed from: the first store allocates
        // generation 0 as it always did, on the first open and on every
        // reopen of a database still without rows.
        let (dir, path) = scratch_dir("unseeded-sequence");
        for _ in 0..2 {
            let store = SqliteMemoryStore::open(&path).unwrap();
            let rows: i64 = store
                .conn
                .lock()
                .unwrap()
                .query_row("SELECT count(*) FROM generation_sequence", [], |row| {
                    row.get(0)
                })
                .unwrap();
            assert_eq!(rows, 0, "an empty database seeds no sequence row");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_stale_stamp_the_older_consolidator_folded_stays_folded_after_a_re_upgrade() {
        // Characterizes what a handback leaves behind that no later pass
        // undoes. The older binary's consolidation folds every pending stamp
        // by id alone — no generation to compare — into whatever row carries
        // the id, and deletes it: a stamp pending from before the handback is
        // thereby counted for the content the older binary stored in the
        // meantime. This version then finds no stamp to refuse, and corrects
        // nothing — the replacement keeps the access count and time of
        // content nobody retrieved.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("folded-stamp");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let id = Uuid::new_v4();
        let mut before = MemoryEntry::new(
            MemoryCategory::Fact,
            "the content retrieved before the handback",
        );
        before.id = id;
        runtime.block_on(store.store(before)).unwrap();
        let stamped = UNIX_EPOCH + Duration::from_secs(10_000_000_000);
        {
            let conn = store.conn.lock().unwrap();
            conn.execute(
                "INSERT INTO access_stamps (id, stamped_at, generation) VALUES (?1, ?2, 0)",
                params![id.to_string(), time_to_millis(stamped)],
            )
            .unwrap();
            conn.execute(
                "INSERT OR REPLACE INTO memory_entries \
                 (id, category, memory, tags, created_at, relevance, access_count, validated, \
                  last_accessed, last_decayed) \
                 VALUES (?1, 'fact', 'the content the older binary stored', '[]', ?2, 1.0, 0, 1, \
                         NULL, NULL)",
                params![
                    id.to_string(),
                    time_to_millis(UNIX_EPOCH + Duration::from_secs(1_700_000_000))
                ],
            )
            .unwrap();
            conn.execute_batch(
                "UPDATE memory_entries \
                 SET access_count = access_count + 1, \
                     last_accessed = max(coalesce(last_accessed, 0), \
                                         (SELECT stamped_at FROM access_stamps \
                                          WHERE id = memory_entries.id)) \
                 WHERE id IN (SELECT id FROM access_stamps); \
                 DELETE FROM access_stamps;",
            )
            .unwrap();
        }
        runtime.block_on(store.consolidate()).unwrap();
        let hits = runtime
            .block_on(store.retrieve("older binary stored", 5))
            .unwrap();
        let folded = hits
            .iter()
            .find(|hit| hit.id == id)
            .expect("the older binary's content survived the pass");
        assert_eq!(
            (folded.access_count, folded.last_accessed),
            (1, Some(stamped)),
            "a fold the older consolidator made is not this version's to undo"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_retrieval_under_a_held_write_lock_answers_without_waiting_out_the_write_timeout() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("retrieval-held-lock");
        let store = SqliteMemoryStore::open(&path).unwrap();
        runtime
            .block_on(store.store(MemoryEntry::new(
                MemoryCategory::Fact,
                "content a writer is holding",
            )))
            .unwrap();
        let saboteur = rusqlite::Connection::open(&path).unwrap();
        saboteur.execute_batch("BEGIN IMMEDIATE").unwrap();
        let started = std::time::Instant::now();
        let hits = runtime
            .block_on(store.retrieve("content a writer is holding", 5))
            .unwrap();
        let waited = started.elapsed();
        assert_eq!(hits.len(), 1, "the read itself does not wait for a writer");
        assert!(
            waited < Duration::from_secs(1),
            "the access stamps wait their own short timeout, not the store's five seconds: {waited:?}"
        );
        let stamps: i64 = store
            .conn
            .lock()
            .unwrap()
            .query_row("SELECT count(*) FROM access_stamps", [], |row| row.get(0))
            .unwrap();
        assert_eq!(
            stamps, 0,
            "the stamp the retrieval could not file under the held lock is absent, the documented best-effort loss"
        );
        saboteur.execute_batch("ROLLBACK").unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_skipped_stamp_write_leaves_the_write_timeout_for_the_next_write() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("stamp-timeout-restored");
        let store = SqliteMemoryStore::open(&path).unwrap();
        runtime
            .block_on(store.store(MemoryEntry::new(MemoryCategory::Fact, "the first row")))
            .unwrap();
        let saboteur = rusqlite::Connection::open(&path).unwrap();
        saboteur.execute_batch("BEGIN IMMEDIATE").unwrap();
        runtime
            .block_on(store.retrieve("the first row", 5))
            .unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            saboteur.execute_batch("ROLLBACK").unwrap();
        });
        let started = std::time::Instant::now();
        runtime
            .block_on(store.store(MemoryEntry::new(
                MemoryCategory::Fact,
                "after the skipped stamp",
            )))
            .expect("the write waits for the lock with the store's own timeout, not the stamps'");
        let waited = started.elapsed();
        assert!(
            waited >= Duration::from_millis(250),
            "the write sat out the holder rather than failing on the stamp timeout: {waited:?}"
        );
        releaser.join().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_lock_wait_ends_when_its_budget_passes_and_the_next_one_is_fresh() {
        let (dir, path) = scratch_dir("lock-budget");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let saboteur = rusqlite::Connection::open(&path).unwrap();
        saboteur.execute_batch("BEGIN IMMEDIATE").unwrap();
        let flag = AtomicBool::new(false);
        let mut conn = store.conn.lock().unwrap();
        let started = std::time::Instant::now();
        let refused =
            SqliteMemoryStore::write_lock_or_abandoned(&mut conn, &flag, Duration::from_millis(80))
                .expect_err("a budget that passes under a holder refuses the lock");
        let waited = started.elapsed();
        assert!(
            matches!(refused, SqliteMemoryError::Busy(_)),
            "the refusal is the store's own busy error: {refused:?}"
        );
        assert!(
            waited >= Duration::from_millis(70) && waited < Duration::from_secs(2),
            "the wait lasted about its budget, not the five-second default: {waited:?}"
        );
        drop(conn);
        std::thread::sleep(Duration::from_millis(20));
        saboteur.execute_batch("ROLLBACK").unwrap();
        let mut conn = store.conn.lock().unwrap();
        let started = std::time::Instant::now();
        SqliteMemoryStore::write_lock_or_abandoned(&mut conn, &flag, Duration::from_millis(80))
            .expect("with the holder gone the lock is taken at once");
        assert!(
            started.elapsed() < Duration::from_millis(70),
            "a fresh wait is never shortened by the budget before it: {:?}",
            started.elapsed()
        );
        drop(conn);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_statement_outside_every_budget_waits_the_ordinary_timeout() {
        // The budgeted wait before this one passed under the holder, so its
        // deadline is in the past: a statement that arms nothing must not
        // inherit it, or the holder's release 300 ms later would come too
        // late for a wait that gave up at once.
        let (dir, path) = scratch_dir("lock-default-budget");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let saboteur = rusqlite::Connection::open(&path).unwrap();
        saboteur.execute_batch("BEGIN IMMEDIATE").unwrap();
        let flag = AtomicBool::new(false);
        let mut conn = store.conn.lock().unwrap();
        SqliteMemoryStore::write_lock_or_abandoned(&mut conn, &flag, Duration::from_millis(80))
            .expect_err("the first wait passes under the holder");
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            saboteur.execute_batch("ROLLBACK").unwrap();
        });
        let started = std::time::Instant::now();
        conn.busy_timeout(Duration::from_millis(0))
            .expect("a plain timeout installs");
        conn.busy_handler(Some(keep_waiting))
            .expect("and the store's handler is back");
        let tx = conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .expect("a statement with no deadline in force waits the holder out");
        let waited = started.elapsed();
        assert!(
            waited >= Duration::from_millis(250),
            "the wait ran to the holder's release, under the default budget: {waited:?}"
        );
        drop(tx);
        drop(conn);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_refused_write_surfaces_as_busy_and_succeeds_once_the_holder_lets_go() {
        use crate::error::SqliteMemoryError;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (dir, path) = scratch_dir("busy-variant");
        let store = SqliteMemoryStore::open(&path).unwrap();
        let saboteur = rusqlite::Connection::open(&path).unwrap();
        saboteur.execute_batch("BEGIN IMMEDIATE").unwrap();
        let flag = AtomicBool::new(false);
        let mut conn = store.conn.lock().unwrap();
        let refused =
            SqliteMemoryStore::write_lock_or_abandoned(&mut conn, &flag, Duration::from_millis(80))
                .expect_err("the holder keeps the lock past the budget");
        drop(conn);
        assert!(
            matches!(&refused, SqliteMemoryError::Busy(message) if message.contains("locked")),
            "contention is its own variant, naming the lock: {refused:?}"
        );
        let crossed: loopctl::error::LoopError = refused.into();
        assert!(
            matches!(
                &crossed,
                loopctl::error::LoopError::MemoryBusy { backend } if backend == "loopctl-sqlite"
            ),
            "and across the trait boundary a host matches the variant, not a string: {crossed:?}"
        );
        assert!(
            serde_json::to_string(&crossed)
                .expect("the error serializes")
                .contains("MemoryBusy"),
            "the variant's name rides its serialized form"
        );
        saboteur.execute_batch("ROLLBACK").unwrap();
        let mut entry = MemoryEntry::new(MemoryCategory::Fact, "written after the holder let go");
        entry.id = Uuid::new_v4();
        let id = entry.id;
        runtime.block_on(store.store(entry)).unwrap();
        let hits = runtime
            .block_on(store.retrieve("after the holder let go", 5))
            .unwrap();
        assert_eq!(
            hits.iter().filter(|hit| hit.id == id).count(),
            1,
            "the store is intact: the same operation succeeds once the lock is free"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_wait_that_arms_nothing_gets_one_fallback_deadline_and_keeps_it() {
        restore_lock_wait(None);
        assert!(
            keep_waiting(0),
            "the first retry of an unbudgeted wait keeps waiting"
        );
        let first = LOCK_DEADLINE
            .with(std::cell::Cell::get)
            .expect("the handler stored its fallback in the cell, not in a copy");
        let until = first.saturating_duration_since(std::time::Instant::now());
        assert!(
            until <= WRITE_BUSY_TIMEOUT
                && until > WRITE_BUSY_TIMEOUT.saturating_sub(Duration::from_secs(1)),
            "bounded by the write timeout from the first retry: {until:?}"
        );
        std::thread::sleep(Duration::from_millis(20));
        assert!(keep_waiting(1), "a later retry keeps waiting");
        let again = LOCK_DEADLINE.with(std::cell::Cell::get).expect("still set");
        assert_eq!(
            first, again,
            "and the deadline is the one the first retry set, never recomputed, or the wait would never end"
        );
        restore_lock_wait(None);
        assert!(
            LOCK_DEADLINE.with(|deadline| deadline.get().is_none()),
            "and restoring clears the fallback with the budget, so the next episode starts afresh"
        );
    }

    #[test]
    fn a_fallback_never_replaces_an_armed_budget() {
        restore_lock_wait(None);
        let previous = arm_lock_wait(Duration::from_millis(60));
        assert!(previous.is_none(), "the cell was empty before arming");
        assert!(keep_waiting(0));
        let deadline = LOCK_DEADLINE
            .with(std::cell::Cell::get)
            .expect("a deadline is in force");
        let until = deadline.saturating_duration_since(std::time::Instant::now());
        assert!(
            until <= Duration::from_millis(60),
            "the armed short budget stands; the fallback did not widen it to five seconds: {until:?}"
        );
        restore_lock_wait(None);
    }

    #[test]
    fn each_bootstrap_statement_gets_its_own_lock_wait_budget() {
        // `configure` runs its pragmas and DDL batches before the migration
        // arms anything. Each one is armed with the full write budget and
        // hands the thread's deadline back afterwards, so a statement that
        // spent its wait cannot leave the next one an expired deadline to
        // give up on at its first busy callback — which is what an unarmed
        // statement inheriting the residue would do.
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        let expired = std::time::Instant::now()
            .checked_sub(Duration::from_secs(1))
            .expect("the clock reaches a second back");
        restore_lock_wait(Some(expired));
        let in_force = SqliteMemoryStore::bootstrap(&conn, |conn| {
            let deadline = LOCK_DEADLINE.with(std::cell::Cell::get);
            conn.execute_batch("CREATE TABLE probe (x INTEGER)")?;
            Ok(deadline)
        })
        .expect("the statement runs");
        let until = in_force
            .expect("the statement runs under a budget of its own, not the expired residue")
            .saturating_duration_since(std::time::Instant::now());
        assert!(
            until <= WRITE_BUSY_TIMEOUT
                && until > WRITE_BUSY_TIMEOUT.saturating_sub(Duration::from_secs(1)),
            "with the full write budget counted from now: {until:?}"
        );
        assert_eq!(
            LOCK_DEADLINE.with(std::cell::Cell::get),
            Some(expired),
            "and the deadline the thread had is handed back once the statement answered"
        );
        restore_lock_wait(None);
    }

    #[test]
    fn an_expired_fallback_never_reaches_the_next_operation() {
        // The residue of an unarmed wait: keep_waiting writes its fallback
        // into the cell, and no statement ends by clearing it. Left there it
        // outlives the wait it was minted for, and the next unarmed
        // statement on the thread — another connection's bootstrap CREATE, a
        // PRAGMA, a count — reads an expired deadline and answers
        // SQLITE_BUSY on its first callback. Entering a connection clears
        // it, so the fallback bounds one operation and never the next.
        let expired = std::time::Instant::now()
            .checked_sub(Duration::from_secs(1))
            .expect("the clock reaches a second back");
        restore_lock_wait(Some(expired));
        assert!(
            !keep_waiting(0),
            "premise: an expired deadline refuses the very first retry"
        );

        let mut conn = rusqlite::Connection::open_in_memory().unwrap();
        SqliteMemoryStore::configure(&mut conn).unwrap();
        assert!(
            LOCK_DEADLINE.with(std::cell::Cell::get).is_none(),
            "a connection's bootstrap starts its own episode: another statement's expired deadline is not inherited"
        );
        drop(conn);

        let store = SqliteMemoryStore::in_memory().unwrap();
        restore_lock_wait(Some(expired));
        assert_eq!(store.len(), 0, "the count runs a statement of its own");
        assert!(
            LOCK_DEADLINE.with(std::cell::Cell::get).is_none(),
            "and clears the residue as it takes the connection"
        );

        // An operation on the blocking pool, on a pool of one worker thread:
        // the residue one operation leaves there is the residue the next one
        // finds, whichever thread that turns out to be.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        let planted = runtime.block_on(SqliteMemoryStore::run_blocking(
            Arc::clone(&store.conn),
            move |_conn, _abandoned| {
                restore_lock_wait(Some(expired));
                Ok(())
            },
        ));
        assert!(
            planted.is_ok(),
            "the residue is planted on the worker thread: {planted:?}"
        );
        let seen = runtime.block_on(SqliteMemoryStore::run_blocking(
            Arc::clone(&store.conn),
            |_conn, _abandoned| Ok(LOCK_DEADLINE.with(std::cell::Cell::get)),
        ));
        assert_eq!(
            seen.expect("the second operation runs"),
            None,
            "an operation that takes the connection begins with no deadline of the last one's"
        );

        assert!(
            keep_waiting(0),
            "so a wait that starts afresh is given a fallback of its own rather than an expired one"
        );
        let fresh = LOCK_DEADLINE
            .with(std::cell::Cell::get)
            .expect("the handler stored its fallback");
        let until = fresh.saturating_duration_since(std::time::Instant::now());
        assert!(
            until <= WRITE_BUSY_TIMEOUT
                && until > WRITE_BUSY_TIMEOUT.saturating_sub(Duration::from_secs(1)),
            "bounded by the write timeout again, from this retry: {until:?}"
        );
        restore_lock_wait(None);
        drop(runtime);
    }
}
