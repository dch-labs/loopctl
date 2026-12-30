//! SQLite-backed [`LoopMemory`] for loopctl — durable, indexed,
//! concurrent.
//!
//! [`SqliteMemoryStore`] implements loopctl's memory trait over a local
//! SQLite database (`rusqlite` with the `bundled` feature, so no system
//! SQLite is required): WAL journaling for concurrent readers with one
//! writer, and retrieval that loads every entry and ranks it in Rust
//! with loopctl's shared scorer — the same entries match, in the same
//! order with the same tie-breaking, as the in-memory and file
//! backends. An FTS5 index is maintained on every write; retrieval
//! does not consult it — ranking every entry is what guarantees the
//! parity contract. Durability here is transactional: a committed
//! write survives a process crash, but WAL with
//! `synchronous = NORMAL` may lose the most recent commits to power
//! loss — the same process-crash/power-loss distinction the file
//! backend draws between its appends and its synced rewrites.
//!
//! With the **`sqlite-vec`** feature the crate also ships
//! `SqliteVectorIndex`, a durable vector index for loopctl's semantic memory
//! over the same kind of file: vectors live in a `vec0` table of the
//! statically linked `sqlite-vec` extension and nearest-neighbour search runs
//! inside SQLite. Its tables are namespaced `vector_index_*`, so an index and
//! a memory store can share one database. The feature is off by default and
//! pulls the extension's C source into the build; `default = []` stays empty,
//! and no other feature of this crate enables it.
//!
//! Add this crate as a direct dependency; no feature on `loopctl`
//! itself is required:
//!
//! ```toml
//! [dependencies]
//! loopctl = "0.5"
//! loopctl-sqlite = "0.5"
//! ```
//!
//! ```no_run
//! use loopctl_sqlite::SqliteMemoryStore;
//! # fn main() -> Result<(), loopctl_sqlite::SqliteMemoryError> {
//! let store = SqliteMemoryStore::open("agent-memory.db")?;
//! # Ok(())
//! # }
//! ```
//!
//! [`LoopMemory`]: loopctl::memory::LoopMemory

#![warn(missing_docs)]
#![cfg_attr(
    test,
    allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing,
        clippy::missing_panics_doc,
        clippy::missing_errors_doc,
        clippy::unnecessary_wraps,
        clippy::clone_on_ref_ptr,
        clippy::doc_markdown,
        clippy::field_reassign_with_default,
        clippy::used_underscore_items,
        clippy::wildcard_imports,
    )
)]

mod error;
mod schema;
mod store;
#[cfg(feature = "sqlite-vec")]
pub mod vector;

pub use error::SqliteMemoryError;
pub use store::SqliteMemoryStore;
#[cfg(feature = "sqlite-vec")]
pub use vector::SqliteVectorIndex;
