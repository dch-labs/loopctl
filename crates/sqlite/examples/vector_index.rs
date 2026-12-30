//! Write vectors into a SQLite file, drop the handle, reopen it and search
//! again — the durable round trip, with no service and no API key.
//!
//! Run: `cargo run -p loopctl-sqlite --features sqlite-vec --example vector_index`
//!
//! The ids are the keys a memory store joins its payloads on: the index
//! answers with a `Uuid` and a cosine similarity, and what that id means is
//! the caller's record, kept wherever the caller keeps it.

use std::error::Error;
use std::path::Path;

use loopctl::memory::vector::{Embedding, VectorIndex};
use loopctl_sqlite::SqliteVectorIndex;
use uuid::Uuid;

/// The entries this run indexes: an id, a label, and the vector itself.
///
/// The tuple is the shape a caller keeps beside its own index — the id is
/// the key a memory store joins its payloads on, and the label is what the
/// results at the end of the run print — and the three directions are
/// nearly orthogonal, so the query is nearest the `files` vector and still
/// answers with every stored id.
fn planted() -> [(Uuid, &'static str, [f32; 4]); 3] {
    [
        (Uuid::from_u128(1), "files", [0.9, 0.1, 0.0, 0.0]),
        (Uuid::from_u128(2), "backoff", [0.0, 0.9, 0.1, 0.0]),
        (Uuid::from_u128(3), "embeddings", [0.0, 0.0, 0.9, 0.1]),
    ]
}

/// Remove a database file and the two `WAL` sidecars SQLite leaves beside it.
///
/// A file that is not there is a fine outcome — the run removes whatever an
/// earlier attempt left and says nothing about an absence — so only a real
/// removal failure is reported.
fn remove_database(path: &Path) {
    for suffix in ["", "-wal", "-shm"] {
        let target = format!("{}{suffix}", path.display());
        if let Err(error) = std::fs::remove_file(&target)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            println!("could not remove {target}: {error}");
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::temp_dir().join(format!("loopctl-vector-index-{}.db", std::process::id()));
    remove_database(&path);

    {
        let index = SqliteVectorIndex::open(&path, 4)?;
        println!("embedded extension: {}", index.extension_version());
        for (id, label, vector) in planted() {
            index.add(id, Embedding::from_slice(&vector)).await?;
            println!("wrote {id} ({label})");
        }
        println!("stored {} vectors; dropping the handle", index.len());
    }

    let index = SqliteVectorIndex::open(&path, 4)?;
    println!("reopened: {} vectors survived the drop", index.len());

    let query = Embedding::from_slice(&[0.8, 0.2, 0.0, 0.0]);
    let hits = index.search(&query, 3).await?;
    let entries = planted();
    for (rank, hit) in hits.iter().enumerate() {
        let label = entries
            .iter()
            .find(|(id, _, _)| *id == hit.id)
            .map_or("unknown", |(_, label, _)| *label);
        println!(
            "{}. {} {label} cosine {:.4}",
            rank.saturating_add(1),
            hit.id,
            hit.score
        );
    }
    if hits.first().map(|hit| hit.id) != Some(Uuid::from_u128(1)) {
        return Err("the files vector should be the nearest to the query".into());
    }
    if hits.len() != 3 {
        return Err("one query should answer with every stored vector".into());
    }

    remove_database(&path);
    Ok(())
}
