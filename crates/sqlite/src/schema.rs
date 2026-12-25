//! SQL schema for the SQLite memory store.
//!
//! One core table holding one row per
//! [`MemoryEntry`](loopctl::memory::MemoryEntry), plus a full-text index
//! over the memory text. All statements are idempotent
//! (`IF NOT EXISTS`), so opening an existing database is safe.

/// Creates the core entry table and its secondary indexes.
///
/// Columns map one-to-one onto [`MemoryEntry`](loopctl::memory::MemoryEntry)
/// fields: `tags` is a compact JSON array (one `serde_json` round trip —
/// the shared scorer handles tag matching in Rust, so a join table buys
/// nothing), `created_at` / `last_accessed` / `last_decayed` are
/// milliseconds since the Unix epoch (`SystemTime` has no SQLite
/// affinity), `validated` is 0/1, and `relevance` rides the REAL column
/// as an `f32`.
pub const CREATE_CORE_TABLE: &str = "CREATE TABLE IF NOT EXISTS memory_entries (
    id            TEXT PRIMARY KEY,
    category      TEXT NOT NULL,
    memory        TEXT NOT NULL,
    tags          TEXT NOT NULL,
    created_at    INTEGER NOT NULL,
    relevance     REAL NOT NULL,
    access_count  INTEGER NOT NULL,
    validated     INTEGER NOT NULL,
    last_accessed INTEGER,
    last_decayed  INTEGER,
    generation    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_memory_relevance ON memory_entries(relevance);
CREATE INDEX IF NOT EXISTS idx_memory_category  ON memory_entries(category);";

/// Creates the full-text index over the memory text.
///
/// A standalone FTS5 table carrying the owning entry's `id` as an
/// unindexed column, keyed by that id rather than by the core table's
/// rowid — `INSERT OR REPLACE` on the core table assigns a fresh rowid,
/// which would silently desynchronize a rowid-linked external-content
/// index. The porter unicode61 tokenizer gives stemming and
/// case-folding. Retrieval ranks every entry in Rust with the shared
/// [`score_entry`](loopctl::memory::score::score_entry) for exact
/// parity with the flat backends, so this index is maintained on every
/// write but not consulted by retrieval.
pub const CREATE_FTS_TABLE: &str = "CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(memory, id UNINDEXED, tokenize='porter unicode61')";

/// Creates the pending access-stamp table.
///
/// One row per entry id, holding the newest retrieval stamp. Writes are
/// upserts from `retrieve`; consolidation reads, folds, and deletes the
/// rows inside its transaction — so stamps are shared across every store
/// instance on the same file, survive a process restart, and can never
/// be lost to a retrieve racing a consolidate.
pub const CREATE_STAMPS_TABLE: &str = "CREATE TABLE IF NOT EXISTS access_stamps (
    id         TEXT PRIMARY KEY,
    stamped_at INTEGER NOT NULL,
    generation INTEGER NOT NULL DEFAULT 0
);";

/// Creates the generation sequence: one row, the last generation allocated
/// to any entry.
///
/// Every `store` allocates from it, so an id's numbers rise for as long as
/// the file lives, whatever prune removed its row in between — a stamp that
/// names an older generation never matches the content that replaced it.
/// One row for the whole file: nothing is kept per id, so a store that
/// prunes does not leave a counter behind for every id it has ever held.
/// The `CHECK` pins the row to `singleton = 1`.
pub const CREATE_SEQUENCE_TABLE: &str = "CREATE TABLE IF NOT EXISTS generation_sequence (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    generation INTEGER NOT NULL
)";

/// Add `column` to `table` when a database written before the column
/// existed is opened, so a file never has to be recreated to be read.
///
/// `CREATE TABLE IF NOT EXISTS` leaves an older table's shape alone, so
/// every column the engine has gained since the file was made is added here
/// with the default the fresh table would have given it.
///
/// # Errors
///
/// The table cannot be inspected, or the alteration is refused.
pub fn add_missing_column(
    conn: &rusqlite::Connection,
    table: &str,
    column: &str,
    definition: &str,
) -> Result<(), rusqlite::Error> {
    let present = conn
        .prepare(&format!("SELECT name FROM pragma_table_info('{table}')"))
        .and_then(|mut statement| {
            let names = statement.query_map([], |row| row.get::<_, String>(0))?;
            Ok(names.filter_map(Result::ok).any(|name| name == column))
        })?;
    if present {
        return Ok(());
    }
    conn.execute_batch(&format!(
        "ALTER TABLE {table} ADD COLUMN {column} {definition}"
    ))
}
