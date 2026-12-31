//! The search metric's emitted shape, through the real `MetricsLayer`.
//!
//! Run: `cargo test -p loopctl-sqlite --features sqlite-vec --test
//! vector_index_metrics`
//!
//! One test in a binary of its own: the layer is installed as a scoped
//! default subscriber, and a callsite that another thread evaluates with no
//! subscriber installed caches itself as never-enabled, which would silence
//! this emitter's event under a shared suite.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::missing_panics_doc
)]

use std::sync::Arc;

use loopctl::memory::vector::{Embedding, VectorIndex};
use loopctl::metrics::{MetricsLayer, MetricsRegistry, SeriesValue};
use loopctl_sqlite::SqliteVectorIndex;
use tracing_subscriber::layer::SubscriberExt as _;
use uuid::Uuid;

#[tokio::test(flavor = "current_thread")]
async fn a_search_emits_the_cataloged_metric_with_no_drift() {
    // The descriptor declares no labels and the histogram reads its sample
    // from the explicit `value`: an undeclared `provider` label or an
    // ambiguous scalar is drift the layer counts instead of recording the
    // sample.
    let store = Arc::new(MetricsRegistry::default());
    let subscriber = tracing_subscriber::registry().with(MetricsLayer::new(Arc::clone(&store)));
    let path =
        std::env::temp_dir().join(format!("loopctl-sqlite-metric-{}.db", std::process::id()));
    remove_database(&path);
    let index = SqliteVectorIndex::open(&path, 2).unwrap();
    index
        .add(Uuid::from_u128(1), Embedding::from_slice(&[1.0, 0.0]))
        .await
        .unwrap();
    let guard = tracing::subscriber::set_default(subscriber);
    index
        .search(&Embedding::from_slice(&[1.0, 0.0]), 1)
        .await
        .unwrap();
    drop(guard);
    let snapshot = store.snapshot();
    remove_database(&path);
    assert_eq!(
        snapshot.unknown_labels, 0,
        "the search emission carries no undeclared label"
    );
    assert_eq!(
        snapshot.ambiguous_scalar, 0,
        "and its sample resolves from the explicit value"
    );
    let series = snapshot
        .series
        .iter()
        .find(|series| series.name == "loopctl.vector.index.search")
        .expect("the search emitted its cataloged metric");
    assert!(
        matches!(series.value, SeriesValue::Histogram { .. }),
        "the descriptor asks for a histogram: {:?}",
        series.value
    );
}

/// Remove the database file and the two `WAL` sidecars SQLite leaves beside
/// it.
///
/// A file that is not there is a fine outcome — the test removes whatever an
/// earlier run left, and closes with the same call.
fn remove_database(path: &std::path::Path) {
    for suffix in ["", "-wal", "-shm"] {
        let target = format!("{}{suffix}", path.display());
        let _unused = std::fs::remove_file(&target);
    }
}
