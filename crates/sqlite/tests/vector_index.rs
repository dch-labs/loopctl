//! `SqliteVectorIndex` integration suite — the real `sqlite-vec`
//! extension over temporary database files, compared against
//! `LinearVectorIndex` and driven through `VectorMemoryStore`.
//!
//! Run: `cargo test -p loopctl-sqlite --features sqlite-vec --test vector_index`
//!
//! No network: every embedding is deterministic, every database is a temp
//! file this suite creates and removes, and no API key is read.

#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::missing_panics_doc,
    clippy::arithmetic_side_effects,
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use loopctl::error::LoopError;
use loopctl::memory::vector::{
    Embedding, HashingEmbedder, LinearVectorIndex, VectorIndex, VectorMatch, cosine_similarity,
};
use loopctl::memory::vector_memory::{GoldenSet, VectorMemoryStore, golden_set};
use loopctl::memory::{LoopMemory, MemoryCategory, MemoryEntry};
use loopctl_sqlite::{SqliteMemoryError, SqliteMemoryStore, SqliteVectorIndex};
use uuid::Uuid;

/// How far a score may sit from the reference index's and still count as the
/// same number.
///
/// The store-time rescaling divides each vector by its largest component;
/// the rounding that introduces is a few units in the last place of an `f32`
/// cosine, three orders of magnitude inside this bound.
const TOLERANCE: f32 = 1e-6;

static DIR_SEQ: AtomicUsize = AtomicUsize::new(0);

/// A per-test directory, removed when the guard drops.
///
/// Created exclusively ([`std::fs::create_dir`], never `create_dir_all`), so
/// a leftover from a run whose pid was reused fails the test instead of
/// being opened with the stale rows an earlier run wrote. Every test binds
/// the guard before the handles it opens inside the directory, so the
/// directory is removed only after they have closed.
struct TempDir(PathBuf);

impl TempDir {
    /// The directory's path.
    fn path(&self) -> &Path {
        &self.0
    }

    /// The database file this test owns inside the directory.
    fn db(&self) -> PathBuf {
        self.0.join("vectors.db")
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _unused = std::fs::remove_dir_all(&self.0);
    }
}

/// Create a fresh temp directory unique to this test invocation.
///
/// The guard removes the directory when it drops; a name a leftover already
/// holds fails the test's own [`std::fs::create_dir`] rather than being
/// reused.
fn temp_dir(tag: &str) -> TempDir {
    let seq = DIR_SEQ.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "loopctl-sqlite-vec-{}-{tag}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir(&dir).expect("the test's own temp directory is free");
    TempDir(dir)
}

/// A deterministic corpus: `count` ids and `dim`-component vectors.
///
/// Ids are small numeric UUIDs so their string order is their numeric order,
/// and the components come from a seeded linear-congruential generator, so
/// every run of the suite compares the same numbers.
fn seeded_corpus(seed: u64, count: usize, dim: usize) -> Vec<(Uuid, Embedding)> {
    let mut state = seed;
    let mut corpus = Vec::with_capacity(count);
    for slot in 0..count {
        corpus.push((
            Uuid::from_u128(u128::try_from(slot).unwrap() + 1),
            Embedding::new(
                (0..dim)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1_442_695_040_888_963_407);
                        let unit = (state >> 40) as f32 / (1_u64 << 24) as f32;
                        unit * 2.0 - 1.0
                    })
                    .collect(),
            ),
        ));
    }
    corpus
}

/// Build the reference and the subject over the same corpus.
async fn both_indexes(
    corpus: &[(Uuid, Embedding)],
    dim: usize,
    tag: &str,
) -> (LinearVectorIndex, SqliteVectorIndex, TempDir) {
    let linear = LinearVectorIndex::new(dim);
    let dir = temp_dir(tag);
    let sqlite = SqliteVectorIndex::open(dir.db(), dim).unwrap();
    for (id, vector) in corpus {
        linear.add(*id, vector.clone()).await.unwrap();
        sqlite.add(*id, vector.clone()).await.unwrap();
    }
    (linear, sqlite, dir)
}

/// Assert the two indexes answer one query with the same ids, order and
/// scores.
async fn assert_same_answer(
    linear: &LinearVectorIndex,
    sqlite: &SqliteVectorIndex,
    query: &Embedding,
    k: usize,
) {
    let expected = linear.search(query, k).await.unwrap();
    let actual = sqlite.search(query, k).await.unwrap();
    assert_eq!(
        ids(&actual),
        ids(&expected),
        "k={k} over query {:?}: the sqlite index ranks the same ids in the same order",
        query.as_slice()
    );
    for (found, want) in actual.iter().zip(expected.iter()) {
        assert!(
            (found.score - want.score).abs() <= TOLERANCE,
            "k={k}: score {} is within {TOLERANCE} of the reference {}",
            found.score,
            want.score
        );
    }
}

/// Just the ids of a result list, for an equality assertion that names both.
fn ids(matches: &[VectorMatch]) -> Vec<Uuid> {
    matches.iter().map(|hit| hit.id).collect()
}

/// The journal mode a fresh connection reports for the file at `path`.
fn journal_mode(path: &Path) -> String {
    let conn = rusqlite::Connection::open(path).unwrap();
    conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))
        .unwrap()
}

#[tokio::test]
async fn a_stored_vector_is_its_own_best_match() {
    let dir = temp_dir("self-match");
    let index = SqliteVectorIndex::open(dir.db(), 3).unwrap();
    let id = Uuid::new_v4();
    index
        .add(id, Embedding::from_slice(&[0.1, 0.9, 0.0]))
        .await
        .unwrap();
    let query = Embedding::from_slice(&[0.0, 1.0, 0.0]);
    let hits = index.search(&query, 5).await.unwrap();
    assert_eq!(hits.len(), 1, "the one stored vector is the one match");
    assert_eq!(hits[0].id, id, "the id round-trips");
    let expected = cosine_similarity(query.as_slice(), &[0.1, 0.9, 0.0]);
    assert!(
        (hits[0].score - expected).abs() <= TOLERANCE,
        "score {} is the cosine {expected}",
        hits[0].score
    );
    assert_eq!(index.len(), 1, "one id is stored once");
}

#[tokio::test]
async fn ids_ordering_and_scores_match_the_linear_index_over_a_deterministic_corpus() {
    let dim = 8;
    let corpus = seeded_corpus(0x5eed, 40, dim);
    let (linear, sqlite, _dir) = both_indexes(&corpus, dim, "corpus").await;
    for seed in 0..5_u64 {
        let query = seeded_corpus(0x1000 + seed, 1, dim).remove(0).1;
        for k in [1, 3, 5, 17, 40, 100] {
            assert_same_answer(&linear, &sqlite, &query, k).await;
        }
    }
    assert_eq!(sqlite.len(), 40, "every vector counts once");
}

#[tokio::test]
async fn parallel_orthogonal_and_opposite_vectors_rank_like_the_linear_index() {
    let planted = [
        (Uuid::from_u128(1), vec![1.0_f32, 0.0]),
        (Uuid::from_u128(2), vec![-1.0_f32, 0.0]),
        (Uuid::from_u128(3), vec![0.0_f32, 1.0]),
        (Uuid::from_u128(4), vec![0.0_f32, -1.0]),
    ];
    let corpus: Vec<(Uuid, Embedding)> = planted
        .iter()
        .map(|(id, components)| (*id, Embedding::from_slice(components)))
        .collect();
    let (linear, sqlite, _dir) = both_indexes(&corpus, 2, "axes").await;
    let query = Embedding::from_slice(&[1.0, 0.0]);
    assert_same_answer(&linear, &sqlite, &query, 4).await;
    let hits = sqlite.search(&query, 4).await.unwrap();
    assert!(
        (hits[0].score - 1.0).abs() <= TOLERANCE,
        "parallel scores one"
    );
    assert!(
        hits.iter()
            .any(|hit| (hit.score - (-1.0)).abs() <= TOLERANCE),
        "opposite scores minus one: {hits:?}"
    );
    assert!(
        hits.iter()
            .filter(|hit| hit.score.abs() <= TOLERANCE)
            .count()
            == 2,
        "both orthogonal vectors score zero: {hits:?}"
    );
}

#[tokio::test]
async fn equal_vectors_are_tied_and_ordered_by_id_ascending() {
    let dim = 2;
    let corpus: Vec<(Uuid, Embedding)> = [9_u128, 3, 7, 1]
        .iter()
        .map(|slot| {
            (
                Uuid::from_u128(*slot),
                Embedding::from_slice(&[1.0_f32, 0.0]),
            )
        })
        .collect();
    let (linear, sqlite, _dir) = both_indexes(&corpus, dim, "ties").await;
    let query = Embedding::from_slice(&[1.0, 0.0]);
    assert_same_answer(&linear, &sqlite, &query, 4).await;
    assert_same_answer(&linear, &sqlite, &query, 10).await;
    let hits = sqlite.search(&query, 4).await.unwrap();
    assert_eq!(
        ids(&hits),
        vec![
            Uuid::from_u128(1),
            Uuid::from_u128(3),
            Uuid::from_u128(7),
            Uuid::from_u128(9)
        ],
        "four equal scores come back in id order"
    );
}

#[tokio::test]
async fn a_tie_that_straddles_the_cut_returns_the_reference_scores() {
    let dim = 2;
    let corpus: Vec<(Uuid, Embedding)> = (1..=6_u128)
        .map(|slot| {
            (
                Uuid::from_u128(slot),
                Embedding::from_slice(&[1.0_f32, 0.0]),
            )
        })
        .collect();
    let linear = LinearVectorIndex::new(dim);
    let dir = temp_dir("tie-cut");
    let sqlite = SqliteVectorIndex::open(dir.db(), dim).unwrap();
    for (id, vector) in &corpus {
        linear.add(*id, vector.clone()).await.unwrap();
        sqlite.add(*id, vector.clone()).await.unwrap();
    }
    let query = Embedding::from_slice(&[1.0, 0.0]);
    let expected = linear.search(&query, 3).await.unwrap();
    let actual = sqlite.search(&query, 3).await.unwrap();
    assert_eq!(actual.len(), 3, "the cut still returns k matches");
    assert_eq!(
        actual.iter().map(|hit| hit.score).collect::<Vec<_>>(),
        expected.iter().map(|hit| hit.score).collect::<Vec<_>>(),
        "the scores a cut through a tie returns are the reference's scores"
    );
    assert!(
        actual
            .iter()
            .all(|hit| corpus.iter().any(|(id, _)| *id == hit.id)),
        "every returned id is one of the tied vectors: {actual:?}"
    );
    assert!(
        actual
            .iter()
            .all(|hit| (hit.score - 1.0).abs() <= TOLERANCE),
        "and every one of them scores what a tied vector scores: {actual:?}"
    );
}

#[tokio::test]
async fn a_zero_vector_scores_zero_against_every_query_like_the_linear_index() {
    let corpus = vec![
        (Uuid::from_u128(1), Embedding::from_slice(&[1.0_f32, 0.0])),
        (Uuid::from_u128(2), Embedding::from_slice(&[0.0_f32, 0.0])),
        (Uuid::from_u128(3), Embedding::from_slice(&[-1.0_f32, 0.0])),
    ];
    let (linear, sqlite, _dir) = both_indexes(&corpus, 2, "zero-stored").await;
    assert_eq!(
        sqlite.len(),
        3,
        "the zero vector is stored like any other id"
    );
    let query = Embedding::from_slice(&[1.0, 0.0]);
    assert_same_answer(&linear, &sqlite, &query, 3).await;
    assert_same_answer(&linear, &sqlite, &query, 2).await;
    let hits = sqlite.search(&query, 3).await.unwrap();
    let zero = hits
        .iter()
        .find(|hit| hit.id == Uuid::from_u128(2))
        .expect("the zero vector is among the matches");
    assert!(
        zero.score.abs() <= TOLERANCE,
        "the zero vector scores zero: {zero:?}"
    );
}

#[tokio::test]
async fn a_zero_query_returns_every_row_in_id_order_scored_zero() {
    let corpus = seeded_corpus(11, 5, 4);
    let (linear, sqlite, _dir) = both_indexes(&corpus, 4, "zero-query").await;
    let zero = Embedding::from_slice(&[0.0, 0.0, 0.0, 0.0]);
    assert_same_answer(&linear, &sqlite, &zero, 5).await;
    assert_same_answer(&linear, &sqlite, &zero, 3).await;
    assert_same_answer(&linear, &sqlite, &zero, 10).await;
}

#[tokio::test]
async fn a_non_finite_vector_is_stored_and_scores_zero_like_the_reference() {
    let corpus = vec![
        (Uuid::from_u128(1), Embedding::from_slice(&[1.0_f32, 0.0])),
        (Uuid::from_u128(2), Embedding::from_slice(&[f32::NAN, 1.0])),
    ];
    let (linear, sqlite, _dir) = both_indexes(&corpus, 2, "non-finite").await;
    let query = Embedding::from_slice(&[1.0, 0.0]);
    assert_same_answer(&linear, &sqlite, &query, 2).await;
    assert_same_answer(&linear, &sqlite, &query, 1).await;
}

#[tokio::test]
async fn a_huge_magnitude_vector_is_scored_in_its_own_scale() {
    let corpus = vec![
        (Uuid::from_u128(1), Embedding::from_slice(&[1e30_f32, 0.0])),
        (Uuid::from_u128(2), Embedding::from_slice(&[0.0, 1e30_f32])),
    ];
    let (linear, sqlite, _dir) = both_indexes(&corpus, 2, "huge").await;
    let query = Embedding::from_slice(&[1.0, 0.0]);
    let hits = sqlite.search(&query, 2).await.unwrap();
    assert_eq!(
        hits[0].id,
        Uuid::from_u128(1),
        "the direction survives a magnitude the extension's f32 accumulation could not carry"
    );
    assert!(
        (hits[0].score - 1.0).abs() <= TOLERANCE,
        "the true cosine is one: {}",
        hits[0].score
    );
    let reference = linear.search(&query, 2).await.unwrap();
    assert!(
        reference.iter().all(|hit| hit.score.abs() <= TOLERANCE),
        "the reference index rescales both vectors by their joint maximum and underflows \
         to zero at this magnitude ratio — the documented divergence: {reference:?}"
    );
}

#[tokio::test]
async fn a_huge_or_tiny_query_scores_one_against_itself() {
    // Rescoring uses the prepared query, so the query and the stored vector
    // share one scale. The raw slice would make the product of the two
    // scales underflow in `f32` and the cosine come back `0.0` where the
    // direction is identical.
    let dir = temp_dir("magnitude");
    let index = SqliteVectorIndex::open(dir.db(), 2).unwrap();
    let huge = Uuid::from_u128(1);
    let tiny = Uuid::from_u128(2);
    index
        .add(huge, Embedding::from_slice(&[1e30, 0.0]))
        .await
        .unwrap();
    index
        .add(tiny, Embedding::from_slice(&[0.0, 1e-30]))
        .await
        .unwrap();
    let huge_hit = index
        .search(&Embedding::from_slice(&[1e30, 0.0]), 1)
        .await
        .unwrap();
    assert_eq!(huge_hit[0].id, huge, "the huge query finds its own vector");
    assert!(
        (huge_hit[0].score - 1.0).abs() <= TOLERANCE,
        "a huge query scores one against itself: {}",
        huge_hit[0].score
    );
    let tiny_hit = index
        .search(&Embedding::from_slice(&[0.0, 1e-30]), 1)
        .await
        .unwrap();
    assert_eq!(tiny_hit[0].id, tiny, "the tiny query finds its own vector");
    assert!(
        (tiny_hit[0].score - 1.0).abs() <= TOLERANCE,
        "a tiny query scores one against itself: {}",
        tiny_hit[0].score
    );
}

#[tokio::test]
async fn a_dimension_mismatch_on_add_is_rejected_and_nothing_is_stored() {
    let dir = temp_dir("dim-add");
    let index = SqliteVectorIndex::open(dir.db(), 2).unwrap();
    let rejection = index
        .add(Uuid::new_v4(), Embedding::from_slice(&[1.0, 0.0, 0.0]))
        .await;
    match rejection {
        Err(LoopError::Memory(message)) => {
            assert!(
                message.to_lowercase().contains("dim"),
                "the rejection names the dimension: {message}"
            );
        }
        other => panic!("a wrong-dimension add must be a Memory error, got {other:?}"),
    }
    assert_eq!(index.len(), 0, "the rejected vector stored nothing");
}

#[tokio::test]
async fn a_dimension_mismatch_on_search_is_rejected() {
    let dir = temp_dir("dim-search");
    let index = SqliteVectorIndex::open(dir.db(), 2).unwrap();
    index
        .add(Uuid::new_v4(), Embedding::from_slice(&[1.0, 0.0]))
        .await
        .unwrap();
    let rejection = index
        .search(&Embedding::from_slice(&[1.0, 0.0, 0.0]), 3)
        .await;
    match rejection {
        Err(LoopError::Memory(message)) => {
            assert!(
                message.to_lowercase().contains("dim"),
                "the rejection names the dimension: {message}"
            );
        }
        other => panic!("a wrong-dimension search must be a Memory error, got {other:?}"),
    }
}

#[tokio::test]
async fn reopening_with_another_dimension_is_refused_and_leaves_the_vectors_intact() {
    let dir = temp_dir("dim-reopen");
    let path = dir.db();
    let id = Uuid::from_u128(42);
    {
        let index = SqliteVectorIndex::open(&path, 3).unwrap();
        index
            .add(id, Embedding::from_slice(&[0.0, 1.0, 0.0]))
            .await
            .unwrap();
    }
    let refusal = SqliteVectorIndex::open(&path, 4);
    assert!(
        matches!(refusal, Err(SqliteMemoryError::IncompatibleIndex(_))),
        "another dimension is refused at open: {:?}",
        refusal.err()
    );
    let reopened = SqliteVectorIndex::open(&path, 3).expect("the original shape still opens");
    assert_eq!(reopened.len(), 1, "the refused open changed nothing");
    let hits = reopened
        .search(&Embedding::from_slice(&[0.0, 1.0, 0.0]), 1)
        .await
        .unwrap();
    assert_eq!(hits[0].id, id, "the stored vector is still there");
}

/// The value [`SqliteVectorIndex::open`] itself writes for a metadata key.
fn original(key: &str) -> &'static str {
    match key {
        "schema_version" => "1",
        "metric" => "cosine",
        _ => "2",
    }
}

#[tokio::test]
async fn a_schema_version_or_metric_this_build_does_not_write_is_refused() {
    for (key, value, needle) in [
        ("schema_version", "2", "schema version"),
        ("metric", "l2", "scores with"),
        ("dim", "not-a-number", "dimensional"),
    ] {
        let dir = temp_dir("meta-refusal");
        let path = dir.db();
        {
            let index = SqliteVectorIndex::open(&path, 2).unwrap();
            index
                .add(Uuid::from_u128(1), Embedding::from_slice(&[1.0, 0.0]))
                .await
                .unwrap();
        }
        let tamperer = rusqlite::Connection::open(&path).unwrap();
        tamperer
            .execute(
                "UPDATE vector_index_meta SET value = ?1 WHERE key = ?2",
                rusqlite::params![value, key],
            )
            .unwrap();
        drop(tamperer);
        let refusal = SqliteVectorIndex::open(&path, 2);
        match refusal {
            Err(SqliteMemoryError::IncompatibleIndex(message)) => {
                assert!(
                    message.contains(needle),
                    "the refusal names what disagreed ({needle}): {message}"
                );
            }
            other => panic!("a tampered {key} must be refused, got {:?}", other.err()),
        }
        let restorer = rusqlite::Connection::open(&path).unwrap();
        restorer
            .execute(
                "UPDATE vector_index_meta SET value = ?1 WHERE key = ?2",
                rusqlite::params![original(key), key],
            )
            .unwrap();
        drop(restorer);
        let reopened = SqliteVectorIndex::open(&path, 2)
            .expect("the original shape still opens once the file is put back");
        assert_eq!(reopened.len(), 1, "the refused open changed nothing");
        let hits = reopened
            .search(&Embedding::from_slice(&[1.0, 0.0]), 1)
            .await
            .unwrap();
        assert_eq!(
            hits[0].id,
            Uuid::from_u128(1),
            "the stored vector is still there"
        );
    }
}

#[tokio::test]
async fn metadata_without_a_vector_table_is_refused_rather_than_repaired() {
    let dir = temp_dir("half-index");
    let path = dir.db();
    let squatter = rusqlite::Connection::open(&path).unwrap();
    squatter
        .execute_batch(
            "CREATE TABLE vector_index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);\
             INSERT INTO vector_index_meta(key, value) VALUES \
             ('schema_version', '1'), ('dim', '2'), ('metric', 'cosine')",
        )
        .unwrap();
    drop(squatter);
    let refusal = SqliteVectorIndex::open(&path, 2);
    assert!(
        matches!(refusal, Err(SqliteMemoryError::IncompatibleIndex(_))),
        "metadata with no vector table is refused: {:?}",
        refusal.err()
    );
    assert_eq!(
        journal_mode(&path),
        "delete",
        "and the refused open left the file's journal mode alone — the WAL switch follows the schema decision"
    );
}

#[tokio::test]
async fn a_mutation_caches_the_count_it_observed_not_a_stale_adjustment() {
    // Another handle can change the rows between this handle's writes: the
    // count a failed query falls back on must be one the file answered
    // inside the write, never this handle's last figure moved by one.
    let dir = temp_dir("count-observer");
    let path = dir.db();
    let first = SqliteVectorIndex::open(&path, 2).unwrap();
    for slot in 1..=5_u128 {
        first
            .add(Uuid::from_u128(slot), Embedding::from_slice(&[1.0, 0.0]))
            .await
            .unwrap();
    }
    let second = SqliteVectorIndex::open(&path, 2).unwrap();
    for slot in 1..=5_u128 {
        second.remove(Uuid::from_u128(slot)).await.unwrap();
    }
    let fresh = Uuid::from_u128(9);
    first
        .add(fresh, Embedding::from_slice(&[0.0, 1.0]))
        .await
        .unwrap();

    let saboteur = rusqlite::Connection::open(&path).unwrap();
    saboteur
        .execute_batch("DROP TABLE vector_index_unscored")
        .unwrap();
    assert_eq!(
        first.len(),
        1,
        "the count a failed query falls back on is the one the write observed, not six"
    );
}

#[tokio::test]
async fn a_fresh_open_leaves_the_file_in_wal() {
    let dir = temp_dir("fresh-wal");
    let path = dir.db();
    let _index = SqliteVectorIndex::open(&path, 2).unwrap();
    assert_eq!(
        journal_mode(&path),
        "wal",
        "the open this file adopted switches it to WAL"
    );
}

#[tokio::test]
async fn a_vectors_table_without_metadata_is_refused() {
    let dir = temp_dir("stray-table");
    let path = dir.db();
    let squatter = rusqlite::Connection::open(&path).unwrap();
    squatter
        .execute_batch("CREATE TABLE vector_index_vectors (id TEXT PRIMARY KEY)")
        .unwrap();
    drop(squatter);
    let refusal = SqliteVectorIndex::open(&path, 2);
    assert!(
        matches!(refusal, Err(SqliteMemoryError::IncompatibleIndex(_))),
        "a vector table nobody provisioned metadata for is refused: {:?}",
        refusal.err()
    );
}

#[tokio::test]
async fn metadata_beside_an_ordinary_vectors_table_is_refused() {
    // The metadata rows alone cannot say what made the table: an ordinary
    // table of the same name passes a presence check and then fails the
    // first KNN query with `no such column: k`. The stored definition is
    // compared against the `vec0` table this build writes.
    let dir = temp_dir("plain-table");
    let path = dir.db();
    let squatter = rusqlite::Connection::open(&path).unwrap();
    squatter
        .execute_batch(
            "CREATE TABLE vector_index_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);\
             INSERT INTO vector_index_meta(key, value) VALUES \
             ('schema_version', '1'), ('dim', '2'), ('metric', 'cosine');\
             CREATE TABLE vector_index_vectors (id TEXT PRIMARY KEY, embedding BLOB)",
        )
        .unwrap();
    drop(squatter);
    let refusal = SqliteVectorIndex::open(&path, 2);
    assert!(
        matches!(
            &refusal,
            Err(SqliteMemoryError::IncompatibleIndex(message)) if message.contains("vec0")
        ),
        "a table that is not the vec0 table the index writes is refused: {:?}",
        refusal.err()
    );
}

#[tokio::test]
async fn a_missing_unscored_table_is_refused_before_the_journal_mode_changes() {
    // The third table a count reads: a file carrying valid metadata and a
    // valid `vec0` table but no unscored table is damaged, and the refusal
    // comes by name — before the open's one persistent change, so a
    // rollback-journal file stays one.
    let dir = temp_dir("no-unscored");
    let path = dir.db();
    {
        let index = SqliteVectorIndex::open(&path, 2).unwrap();
        index
            .add(Uuid::from_u128(1), Embedding::from_slice(&[1.0, 0.0]))
            .await
            .unwrap();
    }
    let saboteur = rusqlite::Connection::open(&path).unwrap();
    saboteur
        .execute_batch("DROP TABLE vector_index_unscored; PRAGMA journal_mode=DELETE")
        .unwrap();
    drop(saboteur);
    let refusal = SqliteVectorIndex::open(&path, 2);
    assert!(
        matches!(
            &refusal,
            Err(SqliteMemoryError::IncompatibleIndex(message))
                if message.contains("vector_index_unscored")
        ),
        "a file missing its unscored table is refused by name: {:?}",
        refusal.err()
    );
    assert_eq!(
        journal_mode(&path),
        "delete",
        "and the refused open left the file's journal mode alone"
    );
}

#[tokio::test]
async fn an_unscored_table_that_is_not_this_builds_is_refused() {
    let dir = temp_dir("wrong-unscored");
    let path = dir.db();
    {
        let index = SqliteVectorIndex::open(&path, 2).unwrap();
        index
            .add(Uuid::from_u128(1), Embedding::from_slice(&[1.0, 0.0]))
            .await
            .unwrap();
    }
    let saboteur = rusqlite::Connection::open(&path).unwrap();
    saboteur
        .execute_batch(
            "DROP TABLE vector_index_unscored;\
             CREATE TABLE vector_index_unscored (id TEXT, note TEXT)",
        )
        .unwrap();
    drop(saboteur);
    let refusal = SqliteVectorIndex::open(&path, 2);
    assert!(
        matches!(
            &refusal,
            Err(SqliteMemoryError::IncompatibleIndex(message))
                if message.contains("vector_index_unscored")
        ),
        "an unscored table of another shape is refused by name: {:?}",
        refusal.err()
    );
}

#[tokio::test]
async fn a_lone_unscored_table_is_refused_rather_than_provisioned_over() {
    // A file holding this build's own unscored table and nothing else is a
    // partial index, not an empty file: provisioning over it would adopt a
    // table nothing vouches for, so the open is refused by name and creates
    // no table beside it.
    let dir = temp_dir("lone-unscored");
    let path = dir.db();
    let squatter = rusqlite::Connection::open(&path).unwrap();
    squatter
        .execute_batch(
            "CREATE TABLE vector_index_unscored (id TEXT PRIMARY KEY);\
             PRAGMA journal_mode=DELETE",
        )
        .unwrap();
    drop(squatter);
    let refusal = SqliteVectorIndex::open(&path, 2);
    assert!(
        matches!(
            &refusal,
            Err(SqliteMemoryError::IncompatibleIndex(message))
                if message.contains("vector_index_unscored") && message.contains("no metadata")
        ),
        "a lone unscored table is refused as a partial index: {:?}",
        refusal.err()
    );
    let inspector = rusqlite::Connection::open(&path).unwrap();
    let provisioned: i64 = inspector
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' \
             AND name IN ('vector_index_meta', 'vector_index_vectors')",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(
        provisioned, 0,
        "and nothing was created beside the refused table"
    );
    drop(inspector);
    assert_eq!(
        journal_mode(&path),
        "delete",
        "and the refused open left the file's journal mode alone"
    );
}

#[tokio::test]
async fn an_unscored_table_without_a_unique_id_is_refused_on_an_empty_file() {
    // A pre-existing table under the index's unscored name that does not
    // carry this build's `id TEXT PRIMARY KEY` — the uniqueness the upserts
    // lean on — is refused as not this build's, not provisioned over.
    let dir = temp_dir("pkless-unscored");
    let path = dir.db();
    let squatter = rusqlite::Connection::open(&path).unwrap();
    squatter
        .execute_batch("CREATE TABLE vector_index_unscored (id TEXT)")
        .unwrap();
    drop(squatter);
    let refusal = SqliteVectorIndex::open(&path, 2);
    assert!(
        matches!(
            &refusal,
            Err(SqliteMemoryError::IncompatibleIndex(message))
                if message.contains("vector_index_unscored")
                    && message.contains("not the table")
        ),
        "an unscored table without the unique id is refused as not this build's: {:?}",
        refusal.err()
    );
}

#[tokio::test]
async fn an_untouched_file_is_provisioned_once_and_both_handles_share_it() {
    let dir = temp_dir("idempotent");
    let path = dir.db();
    let first = SqliteVectorIndex::open(&path, 2).unwrap();
    let second = SqliteVectorIndex::open(&path, 2).expect("a second open is idempotent");
    let id = Uuid::from_u128(5);
    second
        .add(id, Embedding::from_slice(&[0.0, 1.0]))
        .await
        .unwrap();
    let hits = first
        .search(&Embedding::from_slice(&[0.0, 1.0]), 1)
        .await
        .unwrap();
    assert_eq!(hits[0].id, id, "the first handle sees the second's write");
    assert_eq!(first.len(), 1, "and counts it");
}

#[tokio::test]
async fn replacing_an_id_leaves_one_row_and_no_stale_vector() {
    let dir = temp_dir("upsert");
    let path = dir.db();
    let index = SqliteVectorIndex::open(&path, 2).unwrap();
    let id = Uuid::from_u128(9);
    index
        .add(id, Embedding::from_slice(&[1.0, 0.0]))
        .await
        .unwrap();
    index
        .add(id, Embedding::from_slice(&[0.0, 1.0]))
        .await
        .unwrap();
    assert_eq!(index.len(), 1, "one id is one row");
    let rows: i64 = {
        let inspector = rusqlite::Connection::open(&path).unwrap();
        inspector
            .query_row(
                "SELECT COUNT(*) FROM vector_index_vectors_rowids",
                [],
                |row| row.get(0),
            )
            .unwrap()
    };
    assert_eq!(rows, 1, "the database holds one vector row for the id");
    let hits = index
        .search(&Embedding::from_slice(&[0.0, 1.0]), 2)
        .await
        .unwrap();
    assert_eq!(hits.len(), 1, "the replaced row is the only match");
    assert_eq!(hits[0].id, id, "under the same id");
    assert!(
        (hits[0].score - 1.0).abs() <= TOLERANCE,
        "the new vector's own query scores one: {}",
        hits[0].score
    );
    let old = index
        .search(&Embedding::from_slice(&[1.0, 0.0]), 2)
        .await
        .unwrap();
    assert!(
        old[0].score.abs() <= TOLERANCE,
        "the old neighborhood no longer answers: {old:?}"
    );
}

#[tokio::test]
async fn a_rejected_add_leaves_the_row_count_and_the_vectors_as_they_were() {
    let dir = temp_dir("failed-write");
    let path = dir.db();
    let index = SqliteVectorIndex::open(&path, 2).unwrap();
    let stored = Uuid::from_u128(1);
    index
        .add(stored, Embedding::from_slice(&[1.0, 0.0]))
        .await
        .unwrap();
    let refused = index
        .add(Uuid::from_u128(2), Embedding::from_slice(&[1.0, 0.0, 0.0]))
        .await;
    assert!(refused.is_err(), "the wrong-dimension add is refused");
    assert_eq!(index.len(), 1, "a failed write leaves the count alone");
    let hits = index
        .search(&Embedding::from_slice(&[1.0, 0.0]), 5)
        .await
        .unwrap();
    assert_eq!(ids(&hits), vec![stored], "the stored vector is untouched");
}

#[tokio::test]
async fn a_failed_replacement_rolls_back_to_the_vector_it_was_replacing() {
    let dir = temp_dir("rollback");
    let path = dir.db();
    let index = SqliteVectorIndex::open(&path, 2).unwrap();
    let id = Uuid::from_u128(0xa);
    index
        .add(id, Embedding::from_slice(&[1.0, 0.0]))
        .await
        .unwrap();
    let saboteur = rusqlite::Connection::open(&path).unwrap();
    saboteur
        .execute_batch(
            "CREATE TRIGGER refuse_unscored BEFORE INSERT ON vector_index_unscored \
             BEGIN SELECT RAISE(ABORT, 'refused by the test'); END",
        )
        .unwrap();
    let failed = index.add(id, Embedding::from_slice(&[0.0, 0.0])).await;
    assert!(
        failed.is_err(),
        "the refused replacement must not answer Ok"
    );
    assert_eq!(
        index.len(),
        1,
        "a failed replacement leaves the count as it was"
    );
    let hits = index
        .search(&Embedding::from_slice(&[1.0, 0.0]), 5)
        .await
        .unwrap();
    assert_eq!(hits.len(), 1, "the previous vector is still the only row");
    assert!(
        (hits[0].score - 1.0).abs() <= TOLERANCE,
        "the vector that was being replaced is intact: {}",
        hits[0].score
    );
}

#[tokio::test]
async fn a_zero_vector_replaces_an_id_and_the_id_replaces_its_zero_vector() {
    let dir = temp_dir("upsert-tables");
    let index = SqliteVectorIndex::open(dir.db(), 2).unwrap();
    let id = Uuid::from_u128(3);
    index
        .add(id, Embedding::from_slice(&[0.0, 1.0]))
        .await
        .unwrap();
    index
        .add(id, Embedding::from_slice(&[0.0, 0.0]))
        .await
        .unwrap();
    assert_eq!(index.len(), 1, "the id moved tables without duplicating");
    let zero_query = index
        .search(&Embedding::from_slice(&[1.0, 0.0]), 5)
        .await
        .unwrap();
    assert_eq!(ids(&zero_query), vec![id], "the id is still one row");
    assert!(
        zero_query[0].score.abs() <= TOLERANCE,
        "and now scores zero: {zero_query:?}"
    );
    index
        .add(id, Embedding::from_slice(&[1.0, 1.0]))
        .await
        .unwrap();
    assert_eq!(index.len(), 1, "and back again without duplicating");
    let hits = index
        .search(&Embedding::from_slice(&[1.0, 1.0]), 5)
        .await
        .unwrap();
    assert!(
        (hits[0].score - 1.0).abs() <= TOLERANCE,
        "the vector's own query scores one again: {hits:?}"
    );
}

#[tokio::test]
async fn removing_an_id_is_idempotent_and_the_count_stays_accurate() {
    let dir = temp_dir("remove");
    let index = SqliteVectorIndex::open(dir.db(), 2).unwrap();
    let kept = Uuid::from_u128(1);
    let removed = Uuid::from_u128(2);
    index
        .add(kept, Embedding::from_slice(&[1.0, 0.0]))
        .await
        .unwrap();
    index
        .add(removed, Embedding::from_slice(&[1.0, 0.0]))
        .await
        .unwrap();
    assert_eq!(index.len(), 2, "both vectors count");
    index.remove(removed).await.unwrap();
    assert_eq!(index.len(), 1, "the removed id leaves the count");
    index.remove(removed).await.unwrap();
    index.remove(Uuid::from_u128(999)).await.unwrap();
    assert_eq!(index.len(), 1, "removing an absent id changes nothing");
    let hits = index
        .search(&Embedding::from_slice(&[1.0, 0.0]), 10)
        .await
        .unwrap();
    assert_eq!(ids(&hits), vec![kept], "the removed id never returns");
    index.remove(kept).await.unwrap();
    assert_eq!(index.len(), 0, "and the last removal empties the index");
    assert!(index.is_empty(), "the trait's default agrees");
}

#[tokio::test]
async fn a_zero_vector_is_removed_like_any_other() {
    let dir = temp_dir("remove-zero");
    let index = SqliteVectorIndex::open(dir.db(), 2).unwrap();
    let id = Uuid::from_u128(8);
    index
        .add(id, Embedding::from_slice(&[0.0, 0.0]))
        .await
        .unwrap();
    assert_eq!(index.len(), 1, "the unscored id counts");
    index.remove(id).await.unwrap();
    assert_eq!(index.len(), 0, "and leaves the count when removed");
    let hits = index
        .search(&Embedding::from_slice(&[1.0, 0.0]), 5)
        .await
        .unwrap();
    assert!(
        hits.is_empty(),
        "nothing returns from an empty index: {hits:?}"
    );
}

#[tokio::test]
async fn k_zero_returns_no_matches_and_a_large_k_returns_every_vector() {
    let corpus = seeded_corpus(21, 3, 2);
    let dir = temp_dir("k-range");
    let index = SqliteVectorIndex::open(dir.db(), 2).unwrap();
    for (id, vector) in &corpus {
        index.add(*id, vector.clone()).await.unwrap();
    }
    let query = Embedding::from_slice(&[1.0, 0.0]);
    assert!(
        index.search(&query, 0).await.unwrap().is_empty(),
        "k = 0 answers no matches"
    );
    let all = index.search(&query, 1000).await.unwrap();
    assert_eq!(all.len(), 3, "a k past the collection answers every vector");
}

#[tokio::test]
async fn a_k_past_the_extension_limit_returns_the_whole_ranking() {
    let dim = 4;
    let corpus = seeded_corpus(31, 8, dim);
    let (linear, sqlite, _dir) = both_indexes(&corpus, dim, "large-k").await;
    let query = seeded_corpus(77, 1, dim).remove(0).1;
    assert_same_answer(&linear, &sqlite, &query, 5000).await;
    assert_same_answer(&linear, &sqlite, &query, 4097).await;
    assert_same_answer(&linear, &sqlite, &query, 4096).await;
    assert_eq!(
        sqlite.search(&query, 5000).await.unwrap().len(),
        8,
        "a k past the extension's KNN ceiling is answered in full, not truncated"
    );
}

#[tokio::test]
async fn search_on_an_empty_index_returns_no_matches() {
    let dir = temp_dir("empty");
    let index = SqliteVectorIndex::open(dir.db(), 2).unwrap();
    let hits = index
        .search(&Embedding::from_slice(&[1.0, 0.0]), 5)
        .await
        .unwrap();
    assert!(hits.is_empty(), "an empty index answers nothing: {hits:?}");
    assert!(index.is_empty(), "and counts nothing");
}

#[tokio::test]
async fn closing_and_reopening_the_index_keeps_every_vector() {
    let dim = 6;
    let corpus = seeded_corpus(41, 12, dim);
    let dir = temp_dir("reopen");
    let path = dir.db();
    {
        let index = SqliteVectorIndex::open(&path, dim).unwrap();
        for (id, vector) in &corpus {
            index.add(*id, vector.clone()).await.unwrap();
        }
        assert_eq!(index.len(), 12, "twelve vectors were written");
    }
    let reopened = SqliteVectorIndex::open(&path, dim).unwrap();
    assert_eq!(reopened.len(), 12, "the reopened index counts them");
    let linear = LinearVectorIndex::new(dim);
    for (id, vector) in &corpus {
        linear.add(*id, vector.clone()).await.unwrap();
    }
    for seed in 0..3_u64 {
        let query = seeded_corpus(0x2000 + seed, 1, dim).remove(0).1;
        assert_same_answer(&linear, &reopened, &query, 5).await;
    }
}

#[tokio::test]
async fn uuids_round_trip_losslessly() {
    let dir = temp_dir("uuids");
    let index = SqliteVectorIndex::open(dir.db(), 2).unwrap();
    let stored = [Uuid::nil(), Uuid::from_u128(u128::MAX), Uuid::new_v4()];
    for (slot, id) in stored.iter().enumerate() {
        let component = f32::from(u8::try_from(slot + 1).unwrap());
        index
            .add(*id, Embedding::from_slice(&[component, 0.0]))
            .await
            .unwrap();
    }
    assert_eq!(index.len(), stored.len(), "every id is stored");
    let hits = index
        .search(&Embedding::from_slice(&[1.0, 0.0]), 10)
        .await
        .unwrap();
    let mut found = ids(&hits);
    let mut expected = stored.to_vec();
    found.sort();
    expected.sort();
    assert_eq!(
        found, expected,
        "every uuid comes back exactly as it went in"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_writers_and_searchers_keep_the_index_consistent() {
    let dim = 4;
    let corpus = seeded_corpus(51, 24, dim);
    let dir = temp_dir("concurrent");
    let index = std::sync::Arc::new(SqliteVectorIndex::open(dir.db(), dim).unwrap());
    let mut writers = Vec::new();
    for (slot, (id, vector)) in corpus.iter().enumerate() {
        let writer = std::sync::Arc::clone(&index);
        let id = *id;
        let vector = vector.clone();
        writers.push(tokio::spawn(async move {
            writer.add(id, vector).await.unwrap();
            if slot % 3 == 0 {
                let hits = writer
                    .search(&Embedding::from_slice(&[1.0, 0.0, 0.0, 0.0]), 5)
                    .await
                    .unwrap();
                assert!(hits.len() <= 5, "a concurrent search respects k");
            }
        }));
    }
    for writer in writers {
        writer.await.unwrap();
    }
    assert_eq!(
        index.len(),
        corpus.len(),
        "every concurrent write landed once"
    );
    let linear = LinearVectorIndex::new(dim);
    for (id, vector) in &corpus {
        linear.add(*id, vector.clone()).await.unwrap();
    }
    let query = seeded_corpus(0x3000, 1, dim).remove(0).1;
    assert_same_answer(&linear, &index, &query, 10).await;
}

#[test]
fn a_write_waits_out_a_competing_writer_and_then_lands() {
    let dir = temp_dir("contention");
    let path = dir.db();
    let index = SqliteVectorIndex::open(&path, 2).unwrap();
    let (locked, waiting) = std::sync::mpsc::channel();
    let holder = std::thread::spawn(move || {
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute_batch("BEGIN IMMEDIATE").unwrap();
        locked.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(200));
        conn.execute_batch("COMMIT").unwrap();
    });
    waiting.recv().unwrap();
    let started = std::time::Instant::now();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let id = Uuid::from_u128(7);
    runtime
        .block_on(index.add(id, Embedding::from_slice(&[1.0, 0.0])))
        .expect("the write waits for the lock and then lands");
    let waited = started.elapsed();
    holder.join().unwrap();
    assert!(
        waited >= Duration::from_millis(100),
        "the write waited out the competing writer instead of landing at once: {waited:?}"
    );
    assert_eq!(index.len(), 1, "the waited-for write is the only row");
    let hits = runtime
        .block_on(index.search(&Embedding::from_slice(&[1.0, 0.0]), 1))
        .unwrap();
    assert_eq!(hits[0].id, id, "and it is searchable");
}

#[test]
fn a_contended_write_carries_the_typed_contention_error() {
    let busy = rusqlite::Error::SqliteFailure(
        rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
        Some("database is locked".to_string()),
    );
    let error = SqliteMemoryError::from(busy);
    assert!(
        matches!(error, SqliteMemoryError::Busy(_)),
        "a SQLITE_BUSY keeps the typed contention variant: {error:?}"
    );
    let mapped = LoopError::from(error);
    assert!(
        matches!(mapped, LoopError::MemoryBusy { .. }),
        "and reaches the trait boundary as MemoryBusy: {mapped:?}"
    );
}

#[test]
fn a_contended_first_open_waits_out_the_journal_switch_and_then_lands() {
    // The journal-mode switch is a lock upgrade SQLite answers `BUSY` at
    // once — without consulting the busy handler — while another connection
    // holds a write reservation, so the open spends its busy budget
    // retrying the switch rather than failing the first open of a contended
    // file.
    let dir = temp_dir("first-open");
    let path = dir.db();
    let (reserved, waiting) = std::sync::mpsc::channel();
    let holder_path = path.clone();
    let holder = std::thread::spawn(move || {
        let conn = rusqlite::Connection::open(&holder_path).unwrap();
        conn.execute_batch("BEGIN IMMEDIATE").unwrap();
        reserved.send(()).unwrap();
        std::thread::sleep(Duration::from_millis(250));
        conn.execute_batch("COMMIT").unwrap();
    });
    waiting.recv().unwrap();
    let started = std::time::Instant::now();
    let index = SqliteVectorIndex::open(&path, 2)
        .expect("the first open waits out the journal switch under the reservation");
    let waited = started.elapsed();
    holder.join().unwrap();
    assert!(
        waited >= Duration::from_millis(150),
        "the open waited for the reserved lock instead of failing at once: {waited:?}"
    );
    assert_eq!(
        index.len(),
        0,
        "and the index is provisioned once the reservation lifts"
    );
}

#[tokio::test]
async fn the_shared_vector_contract_holds_over_the_sqlite_index() {
    let dir = temp_dir("contract");
    let root = dir.path().to_path_buf();
    let make: loopctl_vector::contract::IndexFactory = Box::new(move |name, dim| {
        let path = root.join(format!("{name}.db"));
        Box::pin(async move {
            let index = SqliteVectorIndex::open(&path, dim).expect("the contract's index opens");
            Box::new(index) as Box<dyn VectorIndex>
        })
    });
    loopctl_vector::contract::upsert_replaces_without_leaking(&make)
        .await
        .unwrap();
    loopctl_vector::contract::search_orders_by_cosine_and_respects_k(&make)
        .await
        .unwrap();
    loopctl_vector::contract::zero_k_returns_empty(&make)
        .await
        .unwrap();
    loopctl_vector::contract::remove_then_len_shrinks_and_id_is_gone(&make)
        .await
        .unwrap();
    loopctl_vector::contract::dim_mismatch_rejects_at_add(&make)
        .await
        .unwrap();
    loopctl_vector::contract::provisioning_is_idempotent(&make)
        .await
        .unwrap();
}

#[tokio::test]
async fn the_vector_memory_store_retrieves_over_the_sqlite_index() {
    let dim = 128;
    let dir = temp_dir("store");
    let path = dir.db();
    let store = VectorMemoryStore::new(
        Box::new(HashingEmbedder::new(dim)),
        Box::new(SqliteVectorIndex::open(&path, dim).unwrap()),
    );
    store
        .store(MemoryEntry::new(
            MemoryCategory::Strategy,
            "prefer glob over opening every directory when listing many files",
        ))
        .await
        .unwrap();
    store
        .store(MemoryEntry::new(
            MemoryCategory::Fact,
            "a 429 response needs exponential backoff and the rate headers",
        ))
        .await
        .unwrap();
    let hits = store
        .retrieve("how do I list many files quickly", 2)
        .await
        .unwrap();
    assert_eq!(
        hits.len(),
        2,
        "both entries are candidates over the vector channel"
    );
    assert!(
        hits[0].memory.contains("glob"),
        "the semantic channel ranks the glob entry first: {hits:?}"
    );
    assert_eq!(store.len(), 2, "the store counts its payloads");
}

#[tokio::test]
async fn the_golden_set_precision_survives_the_sqlite_backend() {
    let set = golden_set();
    let dim = 128;
    let dir = temp_dir("golden");
    let store = VectorMemoryStore::new(
        Box::new(HashingEmbedder::new(dim)),
        Box::new(SqliteVectorIndex::open(dir.db(), dim).unwrap()),
    );
    for fixture_entry in &set.entries {
        store.store(fixture_entry.clone()).await.unwrap();
    }
    let mut hits: Vec<bool> = Vec::with_capacity(set.queries.len());
    for (index, query) in set.queries.iter().enumerate() {
        let relevant = set.relevant_ids(index);
        let returned = store.retrieve(query.text, 3).await.unwrap();
        hits.push(returned.iter().any(|entry| relevant.contains(&entry.id)));
    }
    let precision = GoldenSet::precision_ratio(&hits);
    assert!(
        precision >= 0.8,
        "golden-set precision {precision:.2} over the sqlite backend is below the 80% gate"
    );
}

#[tokio::test]
async fn reopening_the_index_does_not_restore_the_stores_payloads() {
    let dim = 64;
    let dir = temp_dir("payloads");
    let path = dir.db();
    let entries = [
        MemoryEntry::new(MemoryCategory::Fact, "the wal checkpoint bounds the log"),
        MemoryEntry::new(MemoryCategory::Strategy, "glob expands patterns quickly"),
    ];
    let stored_ids: Vec<Uuid> = {
        let store = VectorMemoryStore::new(
            Box::new(HashingEmbedder::new(dim)),
            Box::new(SqliteVectorIndex::open(&path, dim).unwrap()),
        );
        for entry in &entries {
            store.store(entry.clone()).await.unwrap();
        }
        entries.iter().map(|entry| entry.id).collect()
    };
    let reopened = SqliteVectorIndex::open(&path, dim).unwrap();
    assert_eq!(
        reopened.len(),
        entries.len(),
        "the vectors survived the restart"
    );
    let query = HashingEmbedder::new(dim).embed_sync("glob expands patterns quickly");
    let hits = reopened.search(&query, 4).await.unwrap();
    assert_eq!(
        hits.len(),
        entries.len(),
        "the reopened index still answers with its ids: {hits:?}"
    );
    assert!(
        hits.iter().all(|hit| stored_ids.contains(&hit.id)),
        "and with the ids the payloads were stored under: {hits:?}"
    );
    let store = VectorMemoryStore::new(Box::new(HashingEmbedder::new(dim)), Box::new(reopened));
    let recovered = store
        .retrieve("glob expands patterns quickly", 4)
        .await
        .unwrap();
    assert!(
        recovered.is_empty(),
        "a store over the reopened index holds no payloads, so joining its empty \
         map returns nothing: {recovered:?}"
    );
}

#[tokio::test]
async fn a_memory_store_and_a_vector_index_share_one_file() {
    let dim = 64;
    let dir = temp_dir("shared-file");
    let path = dir.db();
    let memory = SqliteMemoryStore::open(&path).unwrap();
    let index = SqliteVectorIndex::open(&path, dim).unwrap();
    let embedder = HashingEmbedder::new(dim);
    let entry = MemoryEntry::new(
        MemoryCategory::Strategy,
        "prefer glob over manual directory listing when searching files",
    );
    memory.store(entry.clone()).await.unwrap();
    index
        .add(entry.id, embedder.embed_sync(&entry.memory))
        .await
        .unwrap();

    let recalled = memory.retrieve("glob directory listing", 3).await.unwrap();
    assert_eq!(
        recalled.len(),
        1,
        "the memory store still retrieves its entry"
    );
    assert_eq!(
        recalled[0].id, entry.id,
        "under the same id the index holds"
    );

    let vector_hits = index
        .search(&embedder.embed_sync("glob directory listing"), 1)
        .await
        .unwrap();
    assert_eq!(
        vector_hits[0].id, entry.id,
        "the index answers with that id too"
    );

    let fts: i64 = {
        let inspector = rusqlite::Connection::open(&path).unwrap();
        inspector
            .query_row(
                "SELECT COUNT(*) FROM memory_fts WHERE memory_fts MATCH 'glob'",
                [],
                |row| row.get(0),
            )
            .unwrap()
    };
    assert_eq!(fts, 1, "the FTS5 index over the memory text still matches");
    assert_eq!(memory.len(), 1, "and the memory table holds its one entry");
    assert_eq!(index.len(), 1, "beside the index's one vector");
}

#[tokio::test]
async fn a_memory_store_opened_after_the_index_still_bootstraps() {
    let dir = temp_dir("order");
    let path = dir.db();
    {
        let index = SqliteVectorIndex::open(&path, 4).unwrap();
        index
            .add(
                Uuid::from_u128(1),
                Embedding::from_slice(&[1.0, 0.0, 0.0, 0.0]),
            )
            .await
            .unwrap();
    }
    let memory = SqliteMemoryStore::open(&path).expect("the memory store bootstraps beside it");
    memory
        .store(MemoryEntry::new(
            MemoryCategory::Fact,
            "the index's tables are not its own",
        ))
        .await
        .unwrap();
    let reopened = SqliteVectorIndex::open(&path, 4).unwrap();
    assert_eq!(reopened.len(), 1, "the index is intact");
    assert_eq!(memory.len(), 1, "and so is the memory store");
}

#[tokio::test]
async fn the_extension_reports_its_version_on_every_opened_connection() {
    let dir = temp_dir("version");
    let path = dir.db();
    let first = SqliteVectorIndex::open(&path, 2).unwrap();
    let version = first.extension_version().to_string();
    assert!(
        version.starts_with('v'),
        "vec_version answered a version: {version}"
    );
    drop(first);
    let second = SqliteVectorIndex::open(&path, 2).unwrap();
    assert_eq!(
        second.extension_version(),
        version,
        "a second connection is verified too"
    );
    assert!(
        version.contains("0.1"),
        "the pinned extension is the one linked: {version}"
    );
}
