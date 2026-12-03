//! Dialect vendors reuse the shared wires; nobody hand-rolls a completion model.
//!
//! A vendor that speaks the OpenAI or Anthropic dialect gets its client by
//! configuring the shared builder (`ollama_builder`, `zai_builder`, …), so
//! one wire implementation serves every vendor on it and a wire fix reaches
//! them all. That rule lived in review only; this file makes it a check in
//! the shape of `tests/registry_emission_audit.rs` — a text scan, no
//! dependency on `syn`, because the rule is about where code lives:
//!
//! - **`impl ApiClient for`** exists in production code only in the four
//!   wire files (`provider/{openai,anthropic,gemini,bedrock}.rs`) and the
//!   `testing` feature's mock (`testing.rs`). The crate's own test doubles
//!   implement the trait by the dozen, so code inside a `cfg(test)`-gated
//!   module — located by its matching brace, so code after the module is
//!   production code again — and files that are test modules by
//!   declaration (`tests.rs`, anything under a `tests/` directory) are not
//!   counted; a doc-comment mention is prose and is not either.
//! - **Every `pub fn <name>_builder(` in `provider.rs`** returns one of the
//!   two shared builders, `OpenAiClientBuilder` or `AnthropicClientBuilder`,
//!   so a vendor constructor can only hand back a configured shared wire.
//! - **A stream decoder lives only in the shared wires**: the SSE reader,
//!   AWS's binary event-stream framing, or a decoder built from scratch
//!   (`Stream`/`FromStr` impls, the stream media types) appear in
//!   `src/provider/` only in the four wire files and the shared `sse.rs`.
//!   The markers are held against the wires themselves, so a marker that
//!   stopped matching real decoders fails here instead of passing in
//!   silence.
//!
//! Run: `cargo test --all-features --test provider_wires`

#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::missing_panics_doc,
    clippy::panic
)]

use std::collections::BTreeSet;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// The four shared wire implementations and the testing feature's mock.
const ALLOWED_API_CLIENT_SITES: [&str; 5] = [
    "src/provider/anthropic.rs",
    "src/provider/gemini.rs",
    "src/provider/bedrock.rs",
    "src/provider/openai.rs",
    "src/testing.rs",
];

/// The wire files and the shared SSE reader — the only places a stream
/// decoder may live.
const ALLOWED_DECODER_SITES: [&str; 5] = [
    "src/provider/anthropic.rs",
    "src/provider/gemini.rs",
    "src/provider/bedrock.rs",
    "src/provider/openai.rs",
    "src/provider/sse.rs",
];

/// The builders a dialect constructor may return.
const SHARED_BUILDERS: [&str; 2] = ["OpenAiClientBuilder", "AnthropicClientBuilder"];

/// The idioms a hand-rolled stream decoder takes in this crate: the shared
/// SSE reader, AWS's binary event-stream framing (Bedrock's wire), and the
/// generic shapes a decoder built from scratch would wear.
const DECODER_MARKERS: [&str; 7] = [
    "SseReader",
    "EventStreamDecoder",
    "fn decode_frame(",
    "impl Stream for",
    "impl FromStr for",
    "text/event-stream",
    "vnd.amazon.eventstream",
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Collect every `.rs` file under `dir`, recursively.
///
/// Traversal is loud: a present directory that cannot be opened, or an
/// entry the OS refuses to name, fails the scan — silently skipping either
/// is how a forbidden site hides. A missing directory is the one quiet
/// outcome: it holds nothing to find.
fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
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
fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|e| {
        panic!(
            "cannot read {}: {e} (an unreadable file is not a clean scan)",
            path.display()
        )
    })
}

/// The repository-relative spelling of `path`, with forward slashes.
fn relative(path: &Path) -> String {
    path.strip_prefix(root())
        .unwrap_or_else(|_| panic!("{} is not under the crate root", path.display()))
        .to_string_lossy()
        .replace('\\', "/")
}

/// A file that is a test module by declaration: `tests.rs`, or anything
/// under a `tests/` directory, is included by its parent under `cfg(test)`
/// and never compiles into a production build.
fn is_test_only_file(relative: &str) -> bool {
    relative.rsplit('/').next() == Some("tests.rs") || relative.contains("/tests/")
}

/// The index of the first line of the file's test module, if it has one.
///
/// The crate keeps one canonical test module per file, gated by an
/// attribute naming `test` (`cfg(test)`, `cfg(all(test, feature = …))`)
/// and possibly followed by further attributes before the `mod` line. An
/// attribute that gates something else — a `use`, a single item — does not
/// open a module and is not a test module.
fn test_module_start(lines: &[&str]) -> Option<usize> {
    lines
        .iter()
        .position(|line| {
            let trimmed = line.trim_start();
            trimmed.starts_with("#[cfg(") && trimmed.contains("test")
        })
        .and_then(|attribute| {
            lines[attribute + 1..]
                .iter()
                .position(|line| {
                    let trimmed = line.trim_start();
                    !trimmed.is_empty() && !trimmed.starts_with("#[")
                })
                .map(|offset| attribute + 1 + offset)
        })
        .filter(|&mod_line| lines[mod_line].trim_start().starts_with("mod "))
}

/// Counts braces in Rust text, skipping what cannot hold one that counts.
///
/// Comments, string and raw-string literals, and character literals carry
/// braces that do not nest code — a test's JSON fixture holds `{` by the
/// dozen — so the scanner walks the literal grammars instead of the
/// characters. Block comments and raw strings may span lines, so their
/// state rides from one line to the next; a lifetime's `'` is told from a
/// character literal by what follows it and never opens anything.
#[derive(Default)]
struct BraceScanner {
    /// Nesting depth of an open `/* */` comment; zero outside one.
    block_comment: usize,
    /// The number of `#` around an open raw string; `None` outside one.
    raw_hashes: Option<usize>,
}

impl BraceScanner {
    /// The net brace delta of one line of code.
    fn line(&mut self, line: &str) -> i64 {
        let chars: Vec<char> = line.chars().collect();
        let mut delta = 0_i64;
        let mut index = 0;
        while index < chars.len() {
            let here = chars[index];
            let next = chars.get(index + 1).copied();
            if self.block_comment > 0 {
                match (here, next) {
                    ('/', Some('*')) => {
                        self.block_comment += 1;
                        index += 2;
                    }
                    ('*', Some('/')) => {
                        self.block_comment -= 1;
                        index += 2;
                    }
                    _ => index += 1,
                }
                continue;
            }
            if let Some(hashes) = self.raw_hashes {
                let closes =
                    here == '"' && chars[index + 1..].iter().take(hashes).all(|c| *c == '#');
                if closes {
                    self.raw_hashes = None;
                    index += 1 + hashes;
                } else {
                    index += 1;
                }
                continue;
            }
            match (here, next) {
                ('/', Some('/')) => break,
                ('/', Some('*')) => {
                    self.block_comment = 1;
                    index += 2;
                }
                ('"', _) => index += Self::skip_string(&chars, index),
                ('r', Some('#' | '"')) if opens_raw_string(&chars, index) => {
                    let hashes = chars[index + 1..].iter().take_while(|c| **c == '#').count();
                    self.raw_hashes = Some(hashes);
                    index += 2 + hashes;
                }
                ('\\', Some(_)) => index += 2,
                ('\'', _) if opens_char_literal(&chars, index) => {
                    index += Self::skip_char(&chars, index);
                }
                ('{', _) => {
                    delta += 1;
                    index += 1;
                }
                ('}', _) => {
                    delta -= 1;
                    index += 1;
                }
                _ => index += 1,
            }
        }
        delta
    }

    /// The length of a `"…"` literal starting at `index`, escapes included.
    fn skip_string(chars: &[char], index: usize) -> usize {
        let mut cursor = index + 1;
        while cursor < chars.len() {
            match chars[cursor] {
                '\\' => cursor += 2,
                '"' => return cursor + 1 - index,
                _ => cursor += 1,
            }
        }
        chars.len() - index
    }

    /// The length of a character literal starting at `index`.
    fn skip_char(chars: &[char], index: usize) -> usize {
        let mut cursor = index + 1;
        while cursor < chars.len() {
            match chars[cursor] {
                '\\' => cursor += 2,
                '\'' => return cursor + 1 - index,
                _ => cursor += 1,
            }
        }
        chars.len() - index
    }
}

/// Whether the `r` at `index` opens a raw string (`r"`, `r#"`, `br#"`)
/// rather than continuing an identifier such as `reader` or `for`.
fn opens_raw_string(chars: &[char], index: usize) -> bool {
    let identifier_before =
        |at: usize| at > 0 && (chars[at - 1].is_alphanumeric() || chars[at - 1] == '_');
    match chars.get(index.wrapping_sub(1)) {
        Some('b') => !identifier_before(index - 1),
        Some(_) => !identifier_before(index),
        None => true,
    }
}

/// Whether the `'` at `index` opens a character literal rather than a
/// lifetime: `'x'` or an escape, never `'a` followed by a non-quote.
fn opens_char_literal(chars: &[char], index: usize) -> bool {
    match chars.get(index + 1) {
        Some('\\') => true,
        Some(_) => chars.get(index + 2) == Some(&'\''),
        None => false,
    }
}

/// The half-open line range of the file's test module, if it has one.
///
/// Opens at the `mod` line and closes just past the module's matching
/// brace, so code after the module is production code again. A declaration
/// without a body (`mod tests;`) names a file and opens nothing here — that
/// file is recognised by name instead. A module that never closes takes
/// the rest of the file: malformed either way, and never silently shorter.
fn test_module_span(lines: &[&str]) -> Option<Range<usize>> {
    let start = test_module_start(lines)?;
    if lines[start].trim_end().ends_with(';') {
        return None;
    }
    let mut scanner = BraceScanner::default();
    let mut depth = 0_i64;
    for (offset, line) in lines[start..].iter().enumerate() {
        depth += scanner.line(line);
        if depth <= 0 {
            return (offset > 0).then(|| start..start + offset + 1);
        }
    }
    Some(start..lines.len())
}

/// The production lines of one file: not comment lines, and not test code.
fn production_lines<'a>(
    relative_path: &str,
    text: &'a str,
) -> impl Iterator<Item = (usize, &'a str)> + 'a {
    let lines: Vec<&str> = text.lines().collect();
    let test_span = test_module_span(&lines);
    let test_only = is_test_only_file(relative_path);
    lines
        .into_iter()
        .enumerate()
        .filter(move |(index, _)| {
            !test_only && !test_span.as_ref().is_some_and(|span| span.contains(index))
        })
        .filter(|(_, line)| !line.trim_start().starts_with("//"))
        .map(|(index, line)| (index + 1, line))
}

/// Every production line under `dir` (or in the one file `dir` names) that
/// contains `needle`, as `(path, line number, trimmed line)`.
fn production_sites(dir: &Path, needle: &str) -> Vec<(String, usize, String)> {
    let mut sources = Vec::new();
    if dir.is_dir() {
        rust_sources(dir, &mut sources);
    } else {
        sources.push(dir.to_path_buf());
    }
    let mut found = Vec::new();
    for path in sources {
        let text = read(&path);
        let relative_path = relative(&path);
        for (number, line) in production_lines(&relative_path, &text) {
            if line.contains(needle) {
                found.push((relative_path.clone(), number, line.trim().to_string()));
            }
        }
    }
    found.sort();
    found
}

fn files_of(sites: &[(String, usize, String)]) -> BTreeSet<String> {
    sites.iter().map(|(path, _, _)| path.clone()).collect()
}

#[test]
fn test_only_the_four_wires_implement_api_client() {
    let sites = production_sites(&root().join("src"), "impl ApiClient for");
    let allowed: BTreeSet<String> = ALLOWED_API_CLIENT_SITES
        .iter()
        .map(ToString::to_string)
        .collect();
    assert_eq!(
        files_of(&sites),
        allowed,
        "production `impl ApiClient for` sites must be exactly the four wires and the testing mock; found:\n{}",
        sites
            .iter()
            .map(|(path, number, line)| format!("  {path}:{number}: {line}"))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn test_dialect_constructors_return_shared_builders() {
    let text = read(&root().join("src/provider.rs"));
    let lines: Vec<&str> = text.lines().collect();
    let mut constructors = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with("pub fn ") || !trimmed.contains("_builder(") {
            continue;
        }
        let name = trimmed
            .trim_start_matches("pub fn ")
            .split('(')
            .next()
            .unwrap_or("");
        let mut signature = String::new();
        for line in &lines[index..] {
            signature.push_str(line.trim());
            if line.contains('{') {
                break;
            }
        }
        let returns = signature
            .split("->")
            .nth(1)
            .unwrap_or("")
            .split('{')
            .next()
            .unwrap_or("")
            .trim()
            .to_string();
        constructors.push((name.to_string(), returns));
    }
    assert!(
        !constructors.is_empty(),
        "no `pub fn *_builder(` found in src/provider.rs — the scan lost the constructors"
    );
    for (name, returns) in &constructors {
        assert!(
            SHARED_BUILDERS.contains(&returns.as_str()),
            "{name} returns {returns:?}; a dialect constructor may only return one of {SHARED_BUILDERS:?}"
        );
    }
}

#[test]
fn test_stream_decoders_live_only_in_the_shared_wires() {
    let provider_dir = root().join("src/provider");
    for marker in DECODER_MARKERS {
        let sites = production_sites(&provider_dir, marker);
        let files = files_of(&sites);
        let strays: Vec<&String> = files
            .iter()
            .filter(|path| !ALLOWED_DECODER_SITES.contains(&path.as_str()))
            .collect();
        assert!(
            strays.is_empty(),
            "`{marker}` (a stream-decoder idiom) appears outside the shared wires: {strays:?}"
        );
    }
    for wire in ALLOWED_DECODER_SITES.iter().take(4) {
        let carried = DECODER_MARKERS
            .iter()
            .filter(|marker| !production_sites(&root().join(wire), marker).is_empty())
            .count();
        assert!(
            carried > 0,
            "`{wire}` is a shared wire but carries none of the decoder idioms {DECODER_MARKERS:?} — the markers no longer match the wires they guard"
        );
    }
}
