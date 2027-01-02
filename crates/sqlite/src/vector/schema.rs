//! Schema provisioning and the statements the SQLite vector index runs.
//!
//! Three namespaced tables, provisioned once in one transaction and
//! validated on every open (see [`provision`]):
//!
//! | Table | Kind | Holds |
//! |---|---|---|
//! | `vector_index_meta` | ordinary | the schema version, dimension and metric the index was created with |
//! | `vector_index_vectors` | `vec0` virtual | one `FLOAT[dim]` row per id whose cosine is defined |
//! | `vector_index_unscored` | ordinary | ids of zero-norm and non-finite vectors, which score `0.0` against every query |
//!
//! Every name carries the `vector_index_` prefix so the index can share a
//! database file with [`SqliteMemoryStore`](crate::SqliteMemoryStore) — its
//! `memory_entries`, `memory_fts`, `access_stamps` and `generation_sequence`
//! tables, and the shadow tables `sqlite-vec` creates for the virtual table
//! (`vector_index_vectors_*`), are untouched, and the memory store's
//! bootstrap never sees these.
//!
//! The statements are held here, as constants, so the SQL the index runs is
//! reviewable in one place — the memory store's [`schema`](crate::schema)
//! convention. Values always travel as bound parameters: the only text ever
//! interpolated into a statement is the dimension, a `usize` that
//! [`provision`] validates against [`MAX_DIMENSION`] before it reaches the
//! DDL.

use std::collections::BTreeMap;

use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};

use crate::error::SqliteMemoryError;

/// The schema version this crate provisions.
///
/// Written into [`META_TABLE`] as `schema_version` and compared on every
/// open: a file carrying another version is refused rather than
/// reinterpreted, so a later layout can never be read as this one.
pub const SCHEMA_VERSION: &str = "1";

/// The distance metric every provisioned index is built with.
///
/// Written into [`META_TABLE`] as `metric`. Only `cosine` exists today —
/// the [`VectorIndex`](loopctl::memory::vector::VectorIndex) contract fixes
/// the scoring metric — so a file declaring another metric is refused rather
/// than scored with the wrong one.
pub const METRIC: &str = "cosine";

/// The largest dimension `sqlite-vec` declares a `vec0` column for.
///
/// The extension refuses `FLOAT[n]` above this
/// (`SQLITE_VEC_VEC0_MAX_DIMENSIONS`), so [`provision`] rejects it before
/// any DDL is built rather than letting the extension answer mid-`open`.
pub const MAX_DIMENSION: usize = 8192;

/// The table holding the index's schema version, dimension and metric.
///
/// One row per key (`schema_version`, `dim`, `metric`), read on every open.
/// Ordinary SQLite table, namespaced with the index's other tables.
pub const META_TABLE: &str = "vector_index_meta";

/// The `vec0` virtual table holding one unit-scaled vector per id.
///
/// Its `id` is the entry's `Uuid` in canonical hyphenated form — lossless,
/// and the key a [`VectorMemoryStore`](loopctl::memory::vector_memory::VectorMemoryStore)
/// joins back to its payloads. The vector column is declared `FLOAT[dim]`
/// with `distance_metric=cosine`; `sqlite-vec` creates the shadow tables
/// that back it (`vector_index_vectors_chunks`, `_rowids`, `_info`,
/// `_vector_chunks00`).
pub const VECTORS_TABLE: &str = "vector_index_vectors";

/// The table holding the ids whose cosine is undefined.
///
/// A zero-norm or non-finite vector scores `0.0` against every query under
/// [`cosine_similarity`](loopctl::memory::vector::cosine_similarity), and
/// `sqlite-vec` scores it `NaN` — stored as `NULL` and ordered *first* by a
/// KNN query. Keeping those ids here instead leaves the vector table holding
/// only rows the extension can rank, and the search merges this table's ids
/// back in at `0.0`. Normally empty: only a caller that indexes such a
/// vector puts a row here.
pub const UNSCORED_TABLE: &str = "vector_index_unscored";

/// The DDL for the metadata table: one row per key, each value text.
///
/// The name interpolated is the crate's own [`META_TABLE`] constant, never a
/// caller's text, and `IF NOT EXISTS` keeps a second open from touching a
/// table that is already there.
#[must_use]
fn create_meta_table() -> String {
    format!("CREATE TABLE IF NOT EXISTS {META_TABLE} (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
}

/// The DDL for the unscored-id table.
///
/// One text column: the id itself, which is all a row with no direction
/// needs.
#[must_use]
fn create_unscored_table() -> String {
    format!("CREATE TABLE IF NOT EXISTS {UNSCORED_TABLE} (id TEXT PRIMARY KEY)")
}

/// Drops `id`'s vector row, if any.
///
/// One row at most: the id is the `vec0` table's primary key, so the
/// statement removes everything the id holds and answers the row count the
/// caller uses to keep its cached count honest.
pub const DELETE_VECTOR: &str = "DELETE FROM vector_index_vectors WHERE id = ?1";

/// Drops `id`'s unscored row, if any.
///
/// The sibling of [`DELETE_VECTOR`] for an id whose vector has no direction
/// to score; the two run in one transaction, so an id never survives in the
/// other table after a replace or a removal.
pub const DELETE_UNSCORED: &str = "DELETE FROM vector_index_unscored WHERE id = ?1";

/// Inserts one vector row — what the upsert runs once [`DELETE_VECTOR`]
/// has cleared the id's old row.
///
/// `sqlite-vec` refuses `INSERT OR REPLACE` on a `vec0` table, so a replace
/// is a delete and this insert; both run inside the upsert's one write
/// transaction, so a reader never sees the id missing in between.
pub const INSERT_VECTOR: &str = "INSERT INTO vector_index_vectors(id, embedding) VALUES (?1, ?2)";

/// Inserts one unscored id, tolerating a row that is already there.
///
/// `OR IGNORE` rather than a bare insert: an upsert of a zero-norm vector
/// reaches here with the id already present, and a failure would abort a
/// replace that has nothing to change.
pub const INSERT_UNSCORED: &str = "INSERT OR IGNORE INTO vector_index_unscored(id) VALUES (?1)";

/// Counts every stored entry, both tables together.
///
/// The two sub-selects are the whole answer for
/// [`len`](loopctl::memory::vector::VectorIndex::len): an id lives in exactly
/// one of them, so the sum is the number of distinct ids the index holds.
/// The vector half counts the extension's own rowid shadow table — one row
/// per stored vector — rather than the `vec0` virtual table, whose
/// `COUNT(*)` steps every row through the module with no count shortcut:
/// counting that way inside each write transaction would make N one-row
/// writes cost O(N²). The shadow table's name is the extension's, so the
/// unit suite pins the two counts equal.
pub const COUNT_ROWS: &str = "SELECT (SELECT COUNT(*) FROM vector_index_vectors_rowids) \
     + (SELECT COUNT(*) FROM vector_index_unscored)";

/// The extension's KNN operator over the vector table.
///
/// `?1` is the query blob and `?2` the `k` the operator caps its result at
/// (`SQLITE_VEC_VEC0_K_MAX`, 4096, is its ceiling). The row's vector comes
/// back beside its id so the caller can rescore it with `cosine_similarity`
/// instead of trusting the extension's `f32` distance.
pub const SELECT_KNN: &str = "SELECT id, embedding FROM vector_index_vectors \
     WHERE embedding MATCH ?1 AND k = ?2";

/// The exact ranked scan, for a `k` past the KNN operator's ceiling.
///
/// SQLite evaluates the extension's scalar cosine distance once per row and
/// sorts, so the ordering is exact for any `k` and the result never grows
/// beyond `k` rows. `COALESCE(…, 1.0)` ranks a row whose distance came back
/// as SQLite's `NULL` (an undefined cosine) at similarity `0.0`, the value
/// the trait's scoring contract gives it.
pub const SELECT_EXACT_RANKED: &str = "SELECT id, embedding FROM vector_index_vectors \
     ORDER BY COALESCE(vec_distance_cosine(embedding, ?1), 1.0) ASC, id ASC LIMIT ?2";

/// The unscored ids, in id order, capped at the requested `k`.
///
/// The search merges these in at a similarity of `0.0`, which is what
/// `cosine_similarity` gives a vector with no direction against any query;
/// the cap keeps the merge bounded by `k` whatever the table holds.
pub const SELECT_UNSCORED_IDS: &str =
    "SELECT id FROM vector_index_unscored ORDER BY id ASC LIMIT ?1";

/// Every stored id — vector rows and unscored rows together — in id order.
///
/// The answer to a query whose own cosine is undefined: every stored entry
/// scores `0.0` against it, which is what
/// [`LinearVectorIndex`](loopctl::memory::vector::LinearVectorIndex) returns
/// for such a query, ordered by id. `UNION` (not `UNION ALL`) collapses an
/// id that somehow reached both tables.
pub const SELECT_IDS_IN_ORDER: &str = "SELECT id FROM (SELECT id FROM vector_index_vectors \
     UNION SELECT id FROM vector_index_unscored) ORDER BY id ASC LIMIT ?1";

/// The `vec0` DDL for one dimension.
///
/// `dim` is interpolated because SQLite cannot bind a column type or a
/// vector length; [`provision`] has already checked it against
/// [`MAX_DIMENSION`] and `dim >= 1`, so the only characters it can
/// contribute are digits.
#[must_use]
pub fn create_vectors_table(dim: usize) -> String {
    format!(
        "CREATE VIRTUAL TABLE IF NOT EXISTS {VECTORS_TABLE} USING vec0(\
         id TEXT PRIMARY KEY, embedding FLOAT[{dim}] distance_metric=cosine)"
    )
}

/// The `sqlite_master` text [`create_vectors_table`] leaves for `dim`.
///
/// SQLite stores the statement without its `IF NOT EXISTS` clause and with
/// the spacing as written, so this is the one `sql` value a table this build
/// created carries — what [`check_vectors_table`] compares an adopted table's
/// definition against.
#[must_use]
fn stored_vectors_table(dim: usize) -> String {
    create_vectors_table(dim).replacen(" IF NOT EXISTS", "", 1)
}

/// The `sqlite_master` text [`create_unscored_table`] leaves.
///
/// The same normalisation [`stored_vectors_table`] does for the vector
/// table: SQLite stores the statement without its `IF NOT EXISTS` clause.
#[must_use]
fn stored_unscored_table() -> String {
    create_unscored_table().replacen(" IF NOT EXISTS", "", 1)
}

/// Provision the schema for a `dim`-dimensional index, or validate one that
/// is already there.
///
/// Idempotent, and decided inside one write transaction so two connections
/// opening a fresh file at once cannot both create it. A file holding none
/// of the index's tables gets the three tables and the three metadata rows;
/// a file with a validated index takes no writes at all; a file whose index
/// disagrees with the requested dimension — or carries another schema
/// version, another metric, half of the pair, a vector table that is not
/// the `vec0` table this build writes, an unscored table that is not this
/// build's, or an unscored table standing alone with no metadata beside it
/// — is refused with [`SqliteMemoryError::IncompatibleIndex`] and left
/// exactly as it was, because nothing is written before the decision.
///
/// # Errors
///
/// [`SqliteMemoryError::IncompatibleIndex`] when `dim` is outside
/// `1..=MAX_DIMENSION`, or when the file holds an index this shape cannot
/// adopt; any other failure is the transaction's own, mapped from
/// [`rusqlite`](rusqlite) — [`SqliteMemoryError::Busy`] when another writer
/// held the lock past the connection's busy timeout.
pub fn provision(conn: &mut Connection, dim: usize) -> Result<(), SqliteMemoryError> {
    check_dimension(dim)?;
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let stored = read_meta(&tx)?;
    let table = table_ddl(&tx, VECTORS_TABLE)?;
    let unscored = table_ddl(&tx, UNSCORED_TABLE)?;
    match (stored.is_empty(), table.is_some()) {
        (true, false) => match unscored.as_deref() {
            None => {
                write_schema(&tx, dim)?;
                tx.commit().map_err(SqliteMemoryError::from)
            }
            Some(ddl) => {
                check_unscored_table(Some(ddl))?;
                drop(tx);
                Err(SqliteMemoryError::IncompatibleIndex(format!(
                    "{UNSCORED_TABLE} is present with no metadata or {VECTORS_TABLE} table \
                     beside it, so what made this file's index is not this crate"
                )))
            }
        },
        (false, true) => {
            check_meta(&stored, dim)?;
            check_vectors_table(table.as_deref().unwrap_or_default(), dim)?;
            check_unscored_table(unscored.as_deref())?;
            tx.commit().map_err(SqliteMemoryError::from)
        }
        (true, true) => {
            drop(tx);
            Err(SqliteMemoryError::IncompatibleIndex(format!(
                "{VECTORS_TABLE} is present with no metadata beside it, so what made this \
                 file's index is not this crate"
            )))
        }
        (false, false) => {
            drop(tx);
            Err(SqliteMemoryError::IncompatibleIndex(format!(
                "the index's metadata is present and its {VECTORS_TABLE} table is missing"
            )))
        }
    }
}

/// Reject a dimension no index can be provisioned for.
///
/// `0` has no cosine to compare components against, and
/// [`MAX_DIMENSION`] is the ceiling `sqlite-vec` itself enforces — both are
/// refused here, before any DDL built from the number exists.
///
/// # Errors
///
/// [`SqliteMemoryError::IncompatibleIndex`] naming the offending dimension
/// and the range a valid one falls in.
pub fn check_dimension(dim: usize) -> Result<(), SqliteMemoryError> {
    if dim == 0 {
        return Err(SqliteMemoryError::IncompatibleIndex(
            "a vector index dimension must be at least 1".to_string(),
        ));
    }
    if dim > MAX_DIMENSION {
        return Err(SqliteMemoryError::IncompatibleIndex(format!(
            "dimension {dim} is larger than the {MAX_DIMENSION} sqlite-vec indexes"
        )));
    }
    Ok(())
}

/// Read the metadata rows, or an empty map when the table is not there yet.
///
/// # Errors
///
/// The metadata table exists and cannot be read.
fn read_meta(conn: &Connection) -> Result<BTreeMap<String, String>, SqliteMemoryError> {
    let mut meta = BTreeMap::new();
    if !table_exists(conn, META_TABLE)? {
        return Ok(meta);
    }
    let mut statement = conn.prepare("SELECT key, value FROM vector_index_meta")?;
    let rows = statement.query_map([], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    for row in rows {
        let (key, value) = row?;
        meta.insert(key, value);
    }
    Ok(meta)
}

/// One table's own DDL text from `sqlite_master`, or `None` when the table
/// is not there.
///
/// Read so the decision to provision — or to adopt what is already there —
/// is taken before anything is created or changed.
///
/// # Errors
///
/// `sqlite_master` cannot be read.
fn table_ddl(conn: &Connection, table: &str) -> Result<Option<String>, SqliteMemoryError> {
    conn.query_row(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?1",
        params![table],
        |row| row.get::<_, Option<String>>(0),
    )
    .optional()
    .map(Option::flatten)
    .map_err(SqliteMemoryError::from)
}

/// Whether `table` exists.
///
/// # Errors
///
/// `sqlite_master` cannot be read.
fn table_exists(conn: &Connection, table: &str) -> Result<bool, SqliteMemoryError> {
    let found: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
        params![table],
        |row| row.get(0),
    )?;
    Ok(found)
}

/// Check a stored index against the dimension this open asks for.
///
/// The whole shape is compared: schema version, dimension and metric must
/// all be present and agree, so a file made by another version, another
/// metric, or another dimension is refused with the reason it gave. The
/// metadata alone cannot say what made the vector table, though — see
/// [`check_vectors_table`].
///
/// # Errors
///
/// [`SqliteMemoryError::IncompatibleIndex`] naming the key that disagrees.
fn check_meta(meta: &BTreeMap<String, String>, dim: usize) -> Result<(), SqliteMemoryError> {
    let stored_version = required(meta, "schema_version")?;
    if stored_version != SCHEMA_VERSION {
        return Err(SqliteMemoryError::IncompatibleIndex(format!(
            "the index's schema version is {stored_version}, and this build writes {SCHEMA_VERSION}"
        )));
    }
    let stored_metric = required(meta, "metric")?;
    if stored_metric != METRIC {
        return Err(SqliteMemoryError::IncompatibleIndex(format!(
            "the index scores with {stored_metric}, and this build scores with {METRIC}"
        )));
    }
    let stored_dim = required(meta, "dim")?;
    if stored_dim != dim.to_string() {
        return Err(SqliteMemoryError::IncompatibleIndex(format!(
            "the index is {stored_dim}-dimensional and was opened as {dim}-dimensional"
        )));
    }
    Ok(())
}

/// Refuse a `vector_index_vectors` table that is not the `vec0` table this
/// build writes for `dim`.
///
/// The metadata rows cannot say what made the table: an ordinary table under
/// the same name passes the presence check and then fails the first KNN
/// query with `no such column: k`. The definition SQLite stored is what can,
/// so a table whose `sql` is not this build's own — another dimension's,
/// another metric's, a plain table's — is refused before it is adopted.
///
/// # Errors
///
/// [`SqliteMemoryError::IncompatibleIndex`] naming the table and the
/// definition that disagreed with the `vec0` table a `dim`-dimensional
/// index writes.
fn check_vectors_table(ddl: &str, dim: usize) -> Result<(), SqliteMemoryError> {
    if ddl == stored_vectors_table(dim) {
        return Ok(());
    }
    Err(SqliteMemoryError::IncompatibleIndex(format!(
        "the {VECTORS_TABLE} table is not the vec0 table a {dim}-dimensional {METRIC} index \
         writes: {ddl}"
    )))
}

/// Refuse a `vector_index_unscored` table that is not the table this build
/// writes.
///
/// The third table every count reads: a file without it passes the metadata
/// and vector-table checks, and would then switch to `WAL` and fail its own
/// count with a raw SQLite error — a damaged file, refused by name here
/// instead, before the journal mode moves.
///
/// # Errors
///
/// [`SqliteMemoryError::IncompatibleIndex`] when the table is missing or its
/// stored definition is not the one [`create_unscored_table`] leaves.
fn check_unscored_table(ddl: Option<&str>) -> Result<(), SqliteMemoryError> {
    match ddl {
        Some(text) if text == stored_unscored_table() => Ok(()),
        Some(text) => Err(SqliteMemoryError::IncompatibleIndex(format!(
            "the {UNSCORED_TABLE} table is not the table a {METRIC} index writes: {text}"
        ))),
        None => Err(SqliteMemoryError::IncompatibleIndex(format!(
            "the index's metadata and {VECTORS_TABLE} table are present and its \
             {UNSCORED_TABLE} table is missing"
        ))),
    }
}

/// One metadata value, refused when the key is absent.
///
/// # Errors
///
/// [`SqliteMemoryError::IncompatibleIndex`] naming the missing key.
fn required<'a>(
    meta: &'a BTreeMap<String, String>,
    key: &str,
) -> Result<&'a str, SqliteMemoryError> {
    meta.get(key).map(String::as_str).ok_or_else(|| {
        SqliteMemoryError::IncompatibleIndex(format!(
            "the index's metadata carries no {key} row, so its shape cannot be checked"
        ))
    })
}

/// Create the three tables and their metadata rows.
///
/// The transaction is the caller's, so a failure part-way leaves nothing
/// behind.
///
/// # Errors
///
/// Any DDL or metadata insert fails — the caller's transaction rolls back
/// with it.
fn write_schema(conn: &Connection, dim: usize) -> Result<(), SqliteMemoryError> {
    conn.execute_batch(&create_meta_table())?;
    conn.execute_batch(&create_vectors_table(dim))?;
    conn.execute_batch(&create_unscored_table())?;
    insert_meta(conn, "schema_version", SCHEMA_VERSION)?;
    insert_meta(conn, "dim", &dim.to_string())?;
    insert_meta(conn, "metric", METRIC)?;
    Ok(())
}

/// Insert one metadata row, bound as a value.
///
/// # Errors
///
/// The insert fails.
fn insert_meta(conn: &Connection, key: &str, value: &str) -> Result<(), SqliteMemoryError> {
    conn.execute(
        "INSERT INTO vector_index_meta(key, value) VALUES (?1, ?2)",
        params![key, value],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{MAX_DIMENSION, META_TABLE, check_dimension, create_vectors_table};

    #[test]
    fn a_dimension_outside_the_supported_range_is_refused() {
        assert!(check_dimension(0).is_err(), "zero dimensions has no cosine");
        assert!(check_dimension(1).is_ok(), "one dimension is a direction");
        assert!(
            check_dimension(MAX_DIMENSION).is_ok(),
            "the extension's ceiling is inclusive"
        );
        assert!(
            check_dimension(MAX_DIMENSION.saturating_add(1)).is_err(),
            "past the extension's ceiling is refused before any DDL"
        );
    }

    #[test]
    fn the_vectors_ddl_declares_the_dimension_and_the_cosine_metric() {
        let ddl = create_vectors_table(3);
        assert!(ddl.contains("FLOAT[3]"), "the dimension is declared: {ddl}");
        assert!(
            ddl.contains("distance_metric=cosine"),
            "the metric is declared: {ddl}"
        );
        assert!(
            ddl.contains("id TEXT PRIMARY KEY"),
            "the uuid is the primary key: {ddl}"
        );
    }

    #[test]
    fn the_metadata_table_name_is_the_namespaced_one() {
        assert_eq!(META_TABLE, "vector_index_meta");
    }
}
