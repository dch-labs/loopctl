//! The docs that say which wires carry a document agree with the wires.
//!
//! The OpenAI, Anthropic and Gemini clients carry a `MessagePart::Document`
//! in a user message and Bedrock refuses it before the wire; the goldens in
//! `tests/golden_requests.rs` pin the bytes and this file pins the prose
//! beside them. A sentence claiming that no wire, or no client in the crate,
//! carries a document — or that the wire refuses the part — is banned from
//! every source file's prose and from the README, since a reader of docs.rs
//! would be told the crate refuses what it sends. A text scan in the shape
//! of `tests/provider_wires.rs`, read with comment markers and line wraps
//! erased, because doc sentences wrap.
//!
//! Run: `cargo test --test media_doc_claims`

#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::missing_panics_doc,
    clippy::panic
)]

use std::fs;
use std::path::{Path, PathBuf};

/// The claims the docs must not make, lower-cased.
///
/// Each is a sentence as it was written — "no provider wire carries a
/// document", "no client in this crate carries a document part" — so a
/// paragraph carried over from an older tree fails by its own words; a new
/// wording of the same falsehood is review's to catch, not this scan's.
const STALE_CLAIMS: [&str; 6] = [
    "no provider wire carries",
    "no client in this crate carries",
    "no client in the crate carries",
    "no wire carries a document",
    "until a provider wire carries",
    "the wire refuses the part by name",
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Collect every `.rs` file under `dir`, recursively.
///
/// A directory that cannot be opened fails the scan: silently skipping one
/// is how a stale claim hides.
fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).unwrap_or_else(|e| {
        panic!(
            "cannot scan {}: {e} (an unreadable directory is not a clean scan)",
            dir.display()
        )
    });
    for entry in entries {
        let entry =
            entry.unwrap_or_else(|e| panic!("cannot read an entry of {}: {e}", dir.display()));
        let path = entry.path();
        if path.is_dir() {
            rust_sources(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

/// Reads a file, naming the path on failure.
///
/// An unreadable file is not a clean scan, so it fails the test rather
/// than passing as a file with nothing to find.
fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| {
        panic!(
            "cannot read {}: {e} (an unreadable file is not a clean scan)",
            path.display()
        )
    })
}

/// `text` with its comment markers and line wraps erased, lower-cased.
///
/// A doc sentence wraps across `///` lines, so the markers go before the
/// whitespace collapses: "No provider\n/// wire carries" has to read as
/// one sentence for the scan to see the claim it makes.
fn prose(text: &str) -> String {
    text.replace("///", " ")
        .replace("//!", " ")
        .replace("//", " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Every stale claim in `text`, each with the words around it.
///
/// Read off the erased prose, so a claim split across `///` lines is one
/// sentence; the context is what a failure prints, for the reader to see
/// the sentence as the scan saw it.
fn claims_in(text: &str) -> Vec<(&'static str, String)> {
    let prose = prose(text);
    STALE_CLAIMS
        .iter()
        .filter_map(|claim| {
            let index = prose.find(claim)?;
            let before: String = prose[..index]
                .chars()
                .rev()
                .take(30)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            let after: String = prose[index + claim.len()..].chars().take(40).collect();
            Some((*claim, format!("…{before}{claim}{after}…")))
        })
        .collect()
}

#[test]
fn test_no_doc_claims_a_wire_carries_no_document() {
    let root = root();
    let mut files = Vec::new();
    rust_sources(&root.join("src"), &mut files);
    files.push(root.join("README.md"));
    files.sort();
    let mut hits = Vec::new();
    for path in &files {
        let text = read(path);
        let shown = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .display()
            .to_string();
        for (claim, context) in claims_in(&text) {
            hits.push(format!("  {shown} claims \"{claim}\": {context}"));
        }
    }
    assert!(
        hits.is_empty(),
        "a doc says no wire carries a document; the OpenAI, Anthropic and Gemini wires carry one \
         and Bedrock refuses it by name:\n{}",
        hits.join("\n")
    );
}

#[test]
fn test_the_scan_reads_wrapped_doc_lines_and_keeps_every_claim_live() {
    let wrapped = "/// Like an image, a\n/// document part is only valid in user messages. No provider\n/// wire carries a document: a request that includes one is refused.\n";
    let found = claims_in(wrapped);
    assert_eq!(
        found.len(),
        1,
        "a claim split across doc lines is one sentence to the scan: {found:?}"
    );
    assert_eq!(found[0].0, "no provider wire carries");
    for claim in STALE_CLAIMS {
        let sentence = format!(
            "/// Some prose.\n///\n/// The crate {claim} anything, and says so.\nfn f() {{}}\n"
        );
        assert_eq!(
            claims_in(&sentence).len(),
            1,
            "`{claim}` is still a sentence the scan sees"
        );
    }
    let message = prose(&read(&root().join("src/message.rs")));
    assert!(
        message.contains("where the openai, anthropic and gemini wires carry it"),
        "the Document variant's own doc states the shipped answer, read across its line wraps"
    );
    let readme = prose(&read(&root().join("README.md")));
    assert!(
        readme.contains("which the openai, anthropic and gemini wires carry"),
        "the README's Documents section states the shipped answer, read across its line wraps"
    );
}
