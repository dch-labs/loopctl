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
//! The scanner's own rules — what counts as production code and what is
//! prose or test code — are pinned over synthetic trees, so the guard's
//! failure on a stray `impl`, constructor, or decoder is a test rather than
//! a check done once by hand.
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

/// The idioms a stream decoder takes in this crate's production code: the
/// shared SSE reader, and AWS's binary event-stream framing (Bedrock's
/// wire). Each is held to match at least one production site, so a marker
/// that stops describing a real decoder fails the guard instead of
/// passing silently.
const DECODER_MARKERS: [&str; 3] = ["SseReader", "EventStreamDecoder", "fn decode_frame("];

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
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
        Err(error) => panic!(
            "cannot scan {}: {error} (an unreadable directory is not a clean scan)",
            dir.display()
        ),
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

/// The spelling of `path` relative to `root`, with forward slashes.
///
/// A path outside `root` is a scan pointed at the wrong tree, so it is
/// refused by name rather than reported with a prefix left on.
fn relative_to(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or_else(|_| panic!("{} is not under {}", path.display(), root.display()))
        .to_string_lossy()
        .replace('\\', "/")
}

/// A file that is a test module by declaration: `tests.rs`, or anything
/// under a `tests/` directory, is included by its parent under `cfg(test)`
/// and never compiles into a production build.
fn is_test_only_file(relative: &str) -> bool {
    relative.rsplit('/').next() == Some("tests.rs") || relative.contains("/tests/")
}

/// Whether an attribute line is a `cfg` that is true only in test builds.
///
/// The verdict is read from the expression's structure, not its spelling:
/// the expression is evaluated with `test` set and with it unset, over
/// every feature configuration, and a line is test code only when no
/// configuration makes it true without `test`. So `all(test, feature = "x")`
/// is test-only while `any(test, feature = "x")` also compiles whenever
/// that feature is on and gates production code; `not(…)` inverts its
/// operand, so `not(test)` is production-only and `not(not(test))`
/// test-only, while `not(all(not(test), feature = "x"))` — true in
/// production whenever the feature is off — is production code, not a
/// flipped test gate. A feature whose name contains the word
/// (`feature = "testing"`) is a plain predicate that holds in either kind
/// of build.
fn gates_test(attribute: &str) -> bool {
    let inner = cfg_inner(attribute).map_or_else(String::new, unquote);
    test_gate(&inner) == TestGate::OnlyInTest
}

/// The text between a line's opening `#[cfg(` and its matching `)`,
/// wherever the attribute sits on the line.
fn cfg_inner(attribute: &str) -> Option<&str> {
    let rest = attribute.trim().strip_prefix("#[cfg(")?;
    let mut depth = 1_usize;
    for (index, c) in rest.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&rest[..index]);
                }
            }
            _ => {}
        }
    }
    None
}

/// The expression with its quoted values dropped, so a value can never be
/// mistaken for a predicate.
fn unquote(expression: &str) -> String {
    expression
        .split('"')
        .enumerate()
        .filter(|(position, _)| position % 2 == 0)
        .map(|(_, segment)| segment)
        .collect()
}

/// Whether a `cfg` expression is true only in test builds, only outside
/// them, or in either.
#[derive(Debug, PartialEq)]
enum TestGate {
    /// True only when `test` is set: the module never ships.
    OnlyInTest,
    /// True only when `test` is unset: production code, though not
    /// necessarily in every configuration.
    ///
    /// `all(not(test), feature = "x")` lands here and still compiles only
    /// with the feature on, so the verdict excludes nothing — it only says
    /// the line is never test code.
    OnlyOutsideTest,
    /// True in either kind of build, depending on other predicates.
    Either,
}

/// What a `cfg` expression comes to under one setting of `test`, read over
/// every feature configuration: true for all of them, false for all of
/// them, or dependent on features.
///
/// Kept apart per setting of `test`, so a negation flips each side on its
/// own; a conjunction is only as true as its least-true operand and a
/// disjunction as its most-true, which is all the classification needs.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Rung {
    Always,
    Never,
    Depends,
}

impl Rung {
    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Never, _) | (_, Self::Never) => Self::Never,
            (Self::Always, Self::Always) => Self::Always,
            _ => Self::Depends,
        }
    }

    fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::Always, _) | (_, Self::Always) => Self::Always,
            (Self::Never, Self::Never) => Self::Never,
            _ => Self::Depends,
        }
    }

    fn not(self) -> Self {
        match self {
            Self::Always => Self::Never,
            Self::Never => Self::Always,
            Self::Depends => Self::Depends,
        }
    }
}

/// The verdict for one `cfg` expression.
///
/// The expression is evaluated twice — with `test` set and with it unset —
/// feature predicates reading as dependent either way, so a line is test
/// code only when no feature configuration makes it true without `test`.
/// An expression true in no configuration at all is filed as test-only:
/// it ships nothing either way.
fn test_gate(expression: &str) -> TestGate {
    let (test, production) = evaluate(expression);
    match (test, production) {
        (_, Rung::Never) => TestGate::OnlyInTest,
        (Rung::Never, _) => TestGate::OnlyOutsideTest,
        _ => TestGate::Either,
    }
}

/// An expression's rung with `test` set and with it unset.
///
/// Recurses over the expression's shape — `not`, `all`, `any`, `test`, and
/// a bare feature predicate — without evaluating any feature, so the
/// answer holds for every configuration at once.
fn evaluate(expression: &str) -> (Rung, Rung) {
    let expression = expression.trim();
    let operands = |opener: &str| {
        expression
            .strip_prefix(opener)
            .and_then(|rest| rest.strip_suffix(')'))
            .map(split_operands)
    };
    if let Some(operand) = expression
        .strip_prefix("not(")
        .and_then(|rest| rest.strip_suffix(')'))
    {
        let (test, production) = evaluate(operand);
        return (test.not(), production.not());
    }
    if let Some(parts) = operands("all(") {
        return parts
            .iter()
            .fold((Rung::Always, Rung::Always), |(test, production), part| {
                (test.and(part.0), production.and(part.1))
            });
    }
    if let Some(parts) = operands("any(") {
        return parts
            .iter()
            .fold((Rung::Never, Rung::Never), |(test, production), part| {
                (test.or(part.0), production.or(part.1))
            });
    }
    if expression == "test" {
        (Rung::Always, Rung::Never)
    } else {
        (Rung::Depends, Rung::Depends)
    }
}

/// The operands of an `all(…)` or `any(…)`, each with its pair of rungs.
///
/// Splits on the commas at the bracket's own depth, so a nested `all(…)`
/// inside an `any(…)` stays one operand.
fn split_operands(inner: &str) -> Vec<(Rung, Rung)> {
    let mut parts = Vec::new();
    let mut depth = 0_i64;
    let mut start = 0;
    for (index, c) in inner.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            ',' if depth == 0 => {
                parts.push(evaluate(&inner[start..index]));
                start = index + 1;
            }
            _ => {}
        }
    }
    parts.push(evaluate(&inner[start..]));
    parts
}

/// The index of the first line of the file's test module, if it has one.
///
/// The crate keeps one canonical test module per file, gated by an
/// attribute that gates on `test` and possibly followed by further
/// attributes before the `mod` line. Every such attribute is considered
/// in turn: one that gates something else — a `use`, a helper function,
/// a feature-gated production module — is stepped over, so a test-support
/// item above the tests module never hides the module below it.
fn test_module_start(lines: &[&str]) -> Option<usize> {
    lines
        .iter()
        .enumerate()
        .filter(|(_, line)| {
            let trimmed = line.trim_start();
            trimmed.starts_with("#[cfg(") && gates_test(trimmed)
        })
        .find_map(|(attribute, _)| {
            let mod_line = lines[attribute + 1..]
                .iter()
                .position(|line| {
                    let trimmed = line.trim_start();
                    !(trimmed.is_empty() || trimmed.starts_with("#[") || trimmed.starts_with("//"))
                })
                .map(|offset| attribute + 1 + offset)?;
            lines[mod_line]
                .trim_start()
                .starts_with("mod ")
                .then_some(mod_line)
        })
}

/// Counts braces in Rust text, skipping what cannot hold one that counts.
///
/// Comments, string and raw-string literals, and character literals carry
/// braces that do not nest code — a test's JSON fixture holds `{` by the
/// dozen — so the scanner walks the literal grammars instead of the
/// characters. Block comments, raw strings, and ordinary strings continued
/// through a trailing backslash may span lines, so their state rides from
/// one line to the next; a lifetime's `'` is told from a character literal
/// by what follows it and never opens anything.
#[derive(Default)]
struct BraceScanner {
    /// Nesting depth of an open `/* */` comment; zero outside one.
    block_comment: usize,
    /// The number of `#` around an open raw string; `None` outside one.
    raw_hashes: Option<usize>,
    /// Whether an ordinary `"…"` literal is open, continued from an earlier
    /// line through a trailing backslash; a literal always closes within a
    /// line otherwise.
    in_string: bool,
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
            if self.in_string {
                match here {
                    '\\' => index += 2,
                    '"' => {
                        self.in_string = false;
                        index += 1;
                    }
                    _ => index += 1,
                }
                continue;
            }
            match (here, next) {
                ('/', Some('/')) => break,
                ('/', Some('*')) => {
                    self.block_comment = 1;
                    index += 2;
                }
                ('"', _) => {
                    self.in_string = true;
                    index += 1;
                }
                ('r', Some('#' | '"')) if opens_raw_string(&chars, index) => {
                    let hashes = chars[index + 1..].iter().take_while(|c| **c == '#').count();
                    self.raw_hashes = Some(hashes);
                    index += 2 + hashes;
                }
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

    /// The length of a character literal starting at `index`; a character
    /// literal never spans lines.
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
    production_sites_under(&root(), dir, needle)
}

/// [`production_sites`] over a tree of the caller's choosing, paths spelled
/// relative to `root`.
///
/// The guards scan the crate; the pins scan a synthetic tree written for the
/// occasion, so the rules that decide what counts are exercised on sources
/// whose every line is known.
fn production_sites_under(root: &Path, dir: &Path, needle: &str) -> Vec<(String, usize, String)> {
    let mut sources = Vec::new();
    if dir.is_dir() {
        rust_sources(dir, &mut sources);
    } else {
        sources.push(dir.to_path_buf());
    }
    let mut found = Vec::new();
    for path in sources {
        let text = read(&path);
        let relative_path = relative_to(root, &path);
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

/// Every `pub fn <name>_builder(` in `text` with the type its signature
/// names after `->`, in order, as `(name, return type)`.
///
/// A signature may wrap, so the text is read on until the line that opens
/// the body; the return type is what stands between `->` and that brace.
fn builder_returns(text: &str) -> Vec<(String, String)> {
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
    constructors
}

#[test]
fn test_dialect_constructors_return_shared_builders() {
    let constructors = builder_returns(&read(&root().join("src/provider.rs")));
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
fn test_the_test_gate_reads_the_predicate_not_the_substring() {
    for gating in [
        "#[cfg(test)]",
        "#[cfg(all(test, feature = \"streaming\"))]",
        "#[cfg(all(feature = \"hooks\", test))]",
        "#[cfg(not(not(test)))]",
        "#[cfg(any(test, all(test, feature = \"x\")))]",
        "#[cfg(all(test, not(feature = \"x\")))]",
        "#[cfg(not(any(not(test), feature = \"x\")))]",
    ] {
        assert!(gates_test(gating), "{gating} gates test code");
    }
    for not_gating in [
        "#[cfg(feature = \"testing\")]",
        "#[cfg(not(test))]",
        "#[cfg(all(not(test), feature = \"x\"))]",
        "#[cfg(all(not(test), not(feature = \"x\")))]",
        "#[cfg(not(all(not(test), feature = \"x\")))]",
        "#[cfg(any(test, feature = \"testing\"))]",
        "#[cfg(all(feature = \"testing\", feature = \"hooks\"))]",
    ] {
        assert!(
            !gates_test(not_gating),
            "{not_gating} gates production code"
        );
    }
    assert_eq!(
        test_gate("not(all(not(test), feature = \"x\"))"),
        TestGate::Either,
        "a negated conjunction is read by what it can be, not by flipping its parts: it holds in test builds and in production with the feature off"
    );
    assert_eq!(
        test_gate("all(test, not(test))"),
        TestGate::OnlyInTest,
        "an expression true in no configuration ships nothing, like test-only code"
    );
    assert_eq!(
        test_module_span(&[
            "#[cfg(any(test, feature = \"testing\"))]",
            "mod support {",
            "    const SHAPE: u8 = 1;",
            "}",
        ]),
        None,
        "a module that also compiles outside test builds is production code, not a test module"
    );
    assert_eq!(
        test_module_span(&["#[cfg(all(test, feature = \"x\"))]", "mod tests {", "}"]),
        Some(1..3),
        "a module that compiles only in test builds is the test module, opened at its `mod` line"
    );
}

#[test]
fn test_the_scanner_keeps_a_continued_string_open_across_lines() {
    let mut scanner = BraceScanner::default();
    let lines = [
        "const SHAPE: &str = \"first line {\\",
        "    second line }\",",
        "fn plain() {}",
    ];
    let deltas: Vec<i64> = lines.iter().map(|line| scanner.line(line)).collect();
    assert_eq!(
        deltas,
        vec![0, 0, 0],
        "a brace inside a string continued across lines is text, not code, and the balanced fn after it nets zero"
    );
    assert_eq!(
        scanner.line("fn opens() {"),
        1,
        "the string closed; code counts again"
    );
}

#[test]
fn test_stream_decoders_live_only_in_the_shared_wires() {
    let provider_dir = root().join("src/provider");
    for marker in DECODER_MARKERS {
        let sites = production_sites(&provider_dir, marker);
        assert!(
            !sites.is_empty(),
            "`{marker}` matches no file under src/provider/ — it no longer describes a decoder the wires use"
        );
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
    for wire in ALLOWED_DECODER_SITES
        .iter()
        .filter(|path| !path.ends_with("/sse.rs"))
    {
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

/// A synthetic tree for the scanner pins: the files, by path under `src/`,
/// and their text.
///
/// Written under a fresh temporary directory that stands in for the crate
/// root, so every line the scan sees is one the pin put there.
fn synthetic_tree(files: &[(&str, &str)]) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("a temporary tree writes");
    for (path, text) in files {
        let full = root.path().join(path);
        fs::create_dir_all(full.parent().expect("a path has a parent"))
            .expect("the synthetic directories create");
        fs::write(&full, text).expect("a synthetic file writes");
    }
    root
}

#[test]
fn test_the_scan_counts_a_stray_impl_and_no_prose_or_test_code() {
    let root = synthetic_tree(&[
        (
            "src/provider/rogue.rs",
            "pub struct Rogue;\nimpl ApiClient for Rogue {}\n",
        ),
        (
            "src/provider/prose.rs",
            "/// An `impl ApiClient for` mention in a doc comment is prose.\n",
        ),
        ("src/provider/tests.rs", "impl ApiClient for Double {}\n"),
        (
            "src/provider/doubled.rs",
            "#[cfg(test)]\nmod tests {\n    impl ApiClient for Double {}\n}\n\npub fn shipped() {\n    impl ApiClient for After {}\n}\n",
        ),
        ("src/testing.rs", "impl ApiClient for Mock {}\n"),
    ]);
    let sites = production_sites_under(root.path(), &root.path().join("src"), "impl ApiClient for");
    let found: Vec<(&str, usize)> = sites
        .iter()
        .map(|(path, number, _)| (path.as_str(), *number))
        .collect();
    assert_eq!(
        found,
        vec![
            ("src/provider/doubled.rs", 7),
            ("src/provider/rogue.rs", 2),
            ("src/testing.rs", 1),
        ],
        "the stray impl and the one after the test module count; the doc mention and the tests.rs double do not"
    );
    let allowed: BTreeSet<String> = ALLOWED_API_CLIENT_SITES
        .iter()
        .map(ToString::to_string)
        .collect();
    assert!(
        !files_of(&sites).is_subset(&allowed),
        "a synthetic impl under src/provider/ is not among the allowed sites, so the guard fails on it"
    );
}

#[test]
fn test_the_scan_reads_each_constructor_s_return_type() {
    let constructors = builder_returns(
        "pub fn ollama_builder() -> OpenAiClientBuilder {\n    OpenAiClientBuilder::default()\n}\n\
         pub fn zai_builder(\n    profile: Profile,\n) -> AnthropicClientBuilder {\n    AnthropicClientBuilder::default()\n}\n\
         pub fn rogue_builder() -> RogueBuilder { RogueBuilder }\n\
         pub fn listing() -> Vec<ModelInfo> { Vec::new() }\n\
         // pub fn commented_builder() -> RogueBuilder {}\n\
         /// pub fn documented_builder() -> RogueBuilder {}\n",
    );
    assert_eq!(
        constructors,
        vec![
            (
                "ollama_builder".to_string(),
                "OpenAiClientBuilder".to_string()
            ),
            (
                "zai_builder".to_string(),
                "AnthropicClientBuilder".to_string()
            ),
            ("rogue_builder".to_string(), "RogueBuilder".to_string()),
        ],
        "wrapped or not, each constructor's return type is read; other functions and comments are not constructors"
    );
    let shared: Vec<bool> = constructors
        .iter()
        .map(|(_, returns)| SHARED_BUILDERS.contains(&returns.as_str()))
        .collect();
    assert_eq!(
        shared,
        vec![true, true, false],
        "the two shared builders pass the guard and the private one fails it"
    );
}

#[test]
fn test_the_scan_finds_a_decoder_outside_the_shared_wires() {
    let root = synthetic_tree(&[
        (
            "src/provider/rogue.rs",
            "fn decode_frame(frame: &[u8]) -> Option<Frame> {\n    None\n}\n",
        ),
        (
            "src/provider/prose.rs",
            "/// `SseReader` is the shared reader, by name only.\n",
        ),
    ]);
    let provider = root.path().join("src/provider");
    let frames = production_sites_under(root.path(), &provider, "fn decode_frame(");
    assert_eq!(
        frames,
        vec![(
            "src/provider/rogue.rs".to_string(),
            1,
            "fn decode_frame(frame: &[u8]) -> Option<Frame> {".to_string()
        )],
        "the decoder idiom is found where it is defined, at its line"
    );
    assert!(
        production_sites_under(root.path(), &provider, "SseReader").is_empty(),
        "a doc-comment mention of the shared reader is prose"
    );
    assert!(
        !ALLOWED_DECODER_SITES.contains(&frames[0].0.as_str()),
        "the file carrying the decoder is not one of the shared wires, so the guard names it as a stray"
    );
}
