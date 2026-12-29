//! Pins for `loopctl::cassette`, the record/replay engine behind the
//! `cassette` feature.
//!
//! The engine is the harness's scrubber, scanner, and format moved into the
//! crate, so these pins hold it to three things at once: every committed
//! fixture parses as it lies on disk; the scanner is byte-for-byte the
//! version the harness ran before the move, proven against a copy of it;
//! and the replay index and recorder keep the harness's rules — body bytes,
//! query order, contract headers by presence, credentials never written.
//!
//! Run: `cargo test --features cassette --test cassette_engine`

#![cfg(feature = "cassette")]
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing
)]

use std::path::{Path, PathBuf};

use loopctl::cassette::format::{CassetteError, CassetteFile, FORMAT_VERSION, Interaction, Pair};
use loopctl::cassette::scrub::{
    CASSETTE_KEY, keep_request_headers, keep_response_headers, scrub, scrubbed_query,
};
use loopctl::cassette::{Miss, Recorder, ReplayIndex, scan_for_secrets};
use loopctl::transport::{Header, Method, TransportRequest, TransportResponse};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Every committed cassette under `tests/cassettes/<provider>/<scenario>.yaml`.
///
/// Read straight off the disk, so a fixture added or renamed is seen here
/// without any list to maintain.
fn committed_cassettes() -> Vec<PathBuf> {
    let mut files = Vec::new();
    let corpus = root().join("tests/cassettes");
    for provider in std::fs::read_dir(&corpus).expect("the cassette corpus lists") {
        let provider = provider.expect("a provider directory reads").path();
        if provider.is_dir() {
            for entry in std::fs::read_dir(&provider).expect("a provider's cassettes list") {
                let path = entry.expect("a cassette entry reads").path();
                if path.extension().is_some_and(|ext| ext == "yaml") {
                    files.push(path);
                }
            }
        }
    }
    files.sort();
    files
}

fn pair(name: &str, value: &str) -> Pair {
    Pair {
        name: name.to_string(),
        value: value.to_string(),
    }
}

/// A POST of `body` to `url`, carrying `headers`.
///
/// Built field by field rather than through a constructor, so the test says
/// exactly what goes on the wire.
fn post(url: &str, headers: &[(&str, &str)], body: &str) -> TransportRequest {
    TransportRequest {
        method: Method::Post,
        url: url.to_string(),
        headers: headers
            .iter()
            .map(|(name, value)| Header::new(*name, *value))
            .collect(),
        body: body.as_bytes().to_vec(),
        deadline: None,
    }
}

/// One recorded exchange: `POST` to `url` with `query`, allowlisted
/// `headers`, and `request_body`, answered with `status`, `response_headers`,
/// and `response_body`.
///
/// The path is read from the URL the way the recorder reads it, so a cassette
/// built here routes exactly as one written to disk would.
fn interaction(
    url: &str,
    query: Option<Vec<Pair>>,
    request_headers: Option<Vec<Pair>>,
    request_body: &str,
    status: u16,
    response_headers: Option<Vec<Pair>>,
    response_body: &str,
) -> Interaction {
    let path = loopctl::cassette::scrub::path_of(url);
    Interaction {
        when: loopctl::cassette::format::WhenSpec {
            method: Some("POST".to_string()),
            path: Some(path.to_string()),
            origin: None,
            query_param: query,
            header: request_headers,
            body: Some(request_body.to_string()),
            body_base64: None,
        },
        then: loopctl::cassette::format::ThenSpec {
            status: Some(status),
            header: response_headers,
            body: Some(response_body.to_string()),
            body_base64: None,
            body_complete: None,
        },
    }
}

#[test]
fn test_every_committed_cassette_parses() {
    let files = committed_cassettes();
    assert!(
        !files.is_empty(),
        "the committed corpus is not empty — a scan that found nothing proves nothing"
    );
    for path in &files {
        let file =
            CassetteFile::read(path).unwrap_or_else(|e| panic!("{} parses: {e}", path.display()));
        assert_eq!(
            file.version,
            FORMAT_VERSION,
            "{} names version 1",
            path.display()
        );
        let directory = path
            .parent()
            .and_then(Path::file_name)
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        assert_eq!(
            file.provider,
            directory,
            "{}: a bare sequence takes its provider from its directory",
            path.display()
        );
        assert!(
            !file.interactions.is_empty(),
            "{} holds at least one interaction",
            path.display()
        );
    }
}

#[test]
fn test_cassette_read_refuses_a_file_past_the_bound_without_reading_it() {
    let directory = tempfile::tempdir().expect("a scratch directory writes");
    let path = directory.path().join("gemini").join("huge.yaml");
    std::fs::create_dir_all(path.parent().expect("the path has a directory"))
        .expect("the provider directory creates");
    let cassette = CassetteFile {
        version: FORMAT_VERSION,
        provider: "gemini".to_string(),
        interactions: Vec::new(),
        refusals: None,
    };
    std::fs::write(&path, cassette.to_yaml().expect("serializes")).expect("a cassette writes");
    let handle = std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .expect("the cassette opens");
    handle
        .set_len(CassetteFile::READ_LIMIT + 1)
        .expect("it grows one byte past the bound, sparsely");
    drop(handle);
    let refused = CassetteFile::read(&path).expect_err("one byte past the bound is refused");
    assert!(
        matches!(
            &refused,
            CassetteError::TooLarge { size, limit }
                if *size == CassetteFile::READ_LIMIT + 1 && *limit == CassetteFile::READ_LIMIT
        ),
        "by name, with both figures: {refused:?}"
    );
    assert!(
        refused.to_string().contains("bytes, more than the"),
        "and the message says so in words an operator can read: {refused}"
    );
    assert!(
        std::error::Error::source(&refused).is_none(),
        "no underlying error: the file was measured, never read"
    );
}

#[test]
fn test_cassette_read_takes_a_file_at_the_bound_whole() {
    let directory = tempfile::tempdir().expect("a scratch directory writes");
    let path = directory.path().join("gemini").join("bound.yaml");
    std::fs::create_dir_all(path.parent().expect("the path has a directory"))
        .expect("the provider directory creates");
    let cassette = CassetteFile {
        version: FORMAT_VERSION,
        provider: "gemini".to_string(),
        interactions: Vec::new(),
        refusals: None,
    };
    let text = cassette.to_yaml().expect("serializes");
    let padding = CassetteFile::READ_LIMIT.saturating_sub(text.len() as u64) as usize;
    let line = "#\n".repeat(padding / 2);
    let mut padded = String::with_capacity(text.len() + padding);
    padded.push_str(&text);
    padded.push_str(&line);
    while (padded.len() as u64) < CassetteFile::READ_LIMIT {
        padded.push('#');
    }
    padded.truncate(CassetteFile::READ_LIMIT as usize);
    std::fs::write(&path, &padded).expect("a cassette exactly at the bound writes");
    let read = CassetteFile::read(&path).expect("a file at the bound is read whole and parses");
    assert_eq!(
        read.provider, "gemini",
        "the padding is comments, so the cassette still parses"
    );
    assert!(read.interactions.is_empty());
}

#[test]
fn test_cassette_round_trips_through_yaml() {
    let file = CassetteFile {
        version: FORMAT_VERSION,
        provider: "gemini".to_string(),
        interactions: vec![
            interaction(
                "https://x/v1beta/models/m:streamGenerateContent?alt=sse&key=cassette-key",
                Some(vec![pair("alt", "sse"), pair("key", CASSETTE_KEY)]),
                Some(vec![
                    pair("content-type", "application/json"),
                    pair("accept", "*/*"),
                ]),
                r#"{"contents":[]}"#,
                200,
                Some(vec![
                    pair("content-type", "text/event-stream"),
                    pair("retry-after", "7"),
                ]),
                "data: {}",
            ),
            Interaction {
                when: loopctl::cassette::format::WhenSpec {
                    body_base64: Some("AAEC".to_string()),
                    ..Default::default()
                },
                then: loopctl::cassette::format::ThenSpec {
                    body_base64: Some("AAEC".to_string()),
                    ..Default::default()
                },
            },
        ],
        refusals: None,
    };
    let yaml = file.to_yaml().expect("a cassette serializes");
    assert_eq!(
        CassetteFile::parse(&yaml, "ignored").expect("it parses back"),
        file,
        "a framed cassette round-trips; the provider named inside wins over the directory"
    );

    let unknown = "version: 1\nprovider: openai\ninteractions: []\nbogus: true\n";
    match CassetteFile::parse(unknown, "openai") {
        Err(CassetteError::Parse(error)) => assert!(
            error.to_string().contains("unknown field"),
            "a field the format does not define is refused by name: {error}"
        ),
        other => panic!("an unknown field must not parse: {other:?}"),
    }
    match CassetteFile::parse("version: 2\nprovider: openai\ninteractions: []\n", "openai") {
        Err(CassetteError::Version { found, supported }) => {
            assert_eq!(
                (found, supported),
                (2, FORMAT_VERSION),
                "the version is refused with both figures"
            );
        }
        other => panic!("a newer format version must not parse: {other:?}"),
    }
    let legacy = "- when:\n    method: POST\n    path: /v1/messages\n  then:\n    status: 200\n";
    let parsed = CassetteFile::parse(legacy, "anthropic").expect("a bare sequence parses");
    assert_eq!(
        parsed.version, FORMAT_VERSION,
        "a bare sequence is version 1"
    );
    assert_eq!(
        parsed.provider, "anthropic",
        "from the directory it lies in"
    );
}

#[test]
fn test_find_matches_body_bytes_and_query_order_insensitively() {
    let query = vec![pair("key", CASSETTE_KEY), pair("alt", "sse")];
    let index = ReplayIndex::new(CassetteFile {
        version: FORMAT_VERSION,
        provider: "anthropic".to_string(),
        interactions: vec![interaction(
            "https://x/v1/messages?alt=sse&key=cassette-key",
            Some(query),
            Some(vec![pair("content-type", "application/json")]),
            r#"{"model":"m","messages":[]}"#,
            200,
            None,
            "ok",
        )],
        refusals: None,
    });

    let reordered = post(
        "https://x/v1/messages?key=cassette-key&alt=sse",
        &[
            ("content-type", "application/json"),
            ("x-api-key", "k"),
            ("anthropic-version", "v"),
        ],
        r#"{"model":"m","messages":[]}"#,
    );
    let found = index.find(&reordered).expect("query order does not matter");
    assert_eq!(found.then.body.as_deref(), Some("ok"));

    let drifted = post(
        "https://x/v1/messages?key=cassette-key&alt=sse",
        &[
            ("content-type", "application/json"),
            ("x-api-key", "k"),
            ("anthropic-version", "v"),
        ],
        r#"{"model":"m","messages":[ ]}"#,
    );
    assert_eq!(
        index.find(&drifted),
        Err(Miss::BodyMismatch { candidates: 1 }),
        "one changed body byte misses, naming how many interactions looked like the request"
    );

    let elsewhere = post(
        "https://x/v1/other?key=cassette-key&alt=sse",
        &[("x-api-key", "k"), ("anthropic-version", "v")],
        r#"{"model":"m","messages":[]}"#,
    );
    assert_eq!(
        index.find(&elsewhere),
        Err(Miss::NoRoute),
        "another path is no route"
    );

    let other_key = post(
        "https://x/v1/messages?key=other&alt=sse",
        &[("x-api-key", "k"), ("anthropic-version", "v")],
        r#"{"model":"m","messages":[]}"#,
    );
    assert_eq!(
        index.find(&other_key),
        Err(Miss::QueryMismatch {
            name: "key".to_string()
        }),
        "a recorded sensitive pair the request spells with another value than the dummy is a query mismatch naming it"
    );

    let with_extra = post(
        "https://x/v1/messages?key=cassette-key&alt=sse&extra=1",
        &[
            ("content-type", "application/json"),
            ("x-api-key", "k"),
            ("anthropic-version", "v"),
        ],
        r#"{"model":"m","messages":[]}"#,
    );
    let found = index.find(&with_extra);
    assert!(
        found.is_ok(),
        "a query pair the request adds beyond the recording is not a drift: a new option alone does not miss, so a pin that cares about it asserts on the request itself: {found:?}"
    );
}

#[test]
fn test_path_of_routes_on_the_path_alone() {
    use loopctl::cassette::scrub::path_of;
    assert_eq!(
        path_of("https://api.openai.com/v1/chat/completions?key=x"),
        "/v1/chat/completions",
        "the host is where the recording was made, never where it replays"
    );
    assert_eq!(
        path_of("http://cassette.local/v1/chat/completions"),
        "/v1/chat/completions"
    );
    assert_eq!(
        path_of("https://host"),
        "/",
        "a URL whose authority ends the string routes on the root"
    );
    assert_eq!(
        path_of("/v1/messages?alt=sse"),
        "/v1/messages",
        "a URL spelled without a scheme is a path already"
    );
}

#[test]
fn test_a_recorded_wildcard_accept_is_satisfied_by_no_accept_header() {
    let index = ReplayIndex::new(CassetteFile {
        version: FORMAT_VERSION,
        provider: "openai".to_string(),
        interactions: vec![interaction(
            "https://x/v1/chat/completions",
            None,
            Some(vec![
                pair("content-type", "application/json"),
                pair("accept", "*/*"),
            ]),
            "{}",
            200,
            None,
            "ok",
        )],
        refusals: None,
    });
    let mut without = post(
        "https://x/v1/chat/completions",
        &[
            ("authorization", "any"),
            ("content-type", "application/json"),
        ],
        "{}",
    );
    assert!(
        index.find(&without).is_ok(),
        "a carrier that injects no accept header is not drifting from a recorded */*"
    );
    without
        .headers
        .push(Header::new("accept", "application/json"));
    assert_eq!(
        index.find(&without),
        Err(Miss::HeaderMismatch {
            name: "accept".to_string()
        }),
        "an explicit, narrower accept is a different request, named for the header"
    );
}

#[test]
fn test_find_requires_recorded_contract_headers_by_presence() {
    let index = ReplayIndex::new(CassetteFile {
        version: FORMAT_VERSION,
        provider: "anthropic".to_string(),
        interactions: vec![interaction(
            "https://x/v1/messages",
            None,
            Some(vec![pair("content-type", "application/json")]),
            "{}",
            200,
            None,
            "ok",
        )],
        refusals: None,
    });
    let body = "{}";
    let present = post(
        "https://x/v1/messages",
        &[
            ("x-api-key", "any"),
            ("anthropic-version", "2023-06-01"),
            ("content-type", "application/json"),
        ],
        body,
    );
    assert!(
        index.find(&present).is_ok(),
        "both contract headers present"
    );

    let other_version = post(
        "https://x/v1/messages",
        &[
            ("x-api-key", "any"),
            ("anthropic-version", "2099-01-01"),
            ("content-type", "application/json"),
        ],
        body,
    );
    assert!(
        index.find(&other_version).is_ok(),
        "a contract header's value is never matched — presence is the assertion"
    );

    let missing = post(
        "https://x/v1/messages",
        &[("x-api-key", "any"), ("content-type", "application/json")],
        body,
    );
    assert_eq!(
        index.find(&missing),
        Err(Miss::HeaderMissing("anthropic-version".to_string())),
        "the first absent contract header names itself"
    );

    let wrong_allowlisted = post(
        "https://x/v1/messages",
        &[
            ("x-api-key", "any"),
            ("anthropic-version", "v"),
            ("content-type", "text/plain"),
        ],
        body,
    );
    assert_eq!(
        index.find(&wrong_allowlisted),
        Err(Miss::HeaderMismatch {
            name: "content-type".to_string()
        }),
        "a recorded allowlist header built differently is its own miss, named for the header"
    );
}

#[test]
fn test_scrub_replaces_credentials_and_drops_other_headers() {
    let request = post(
        "https://generativelanguage.googleapis.com/v1beta/models/m:streamGenerateContent?alt=sse&key=AIzaRealKey0123456789",
        &[
            ("content-type", "application/json"),
            ("accept", "*/*"),
            ("authorization", "Bearer sk-RealKey0123456789"),
            ("x-goog-api-key", "AIzaRealKey0123456789"),
            ("x-amz-date", "20260101T000000Z"),
            ("x-request-id", "abc"),
        ],
        "{}",
    );
    let url_before = request.url.clone();
    let kept = keep_request_headers(&request.headers);
    assert_eq!(
        kept,
        vec![
            pair("content-type", "application/json"),
            pair("accept", "*/*")
        ],
        "the request allowlist is kept and the credential headers — including the AWS signature set — never are"
    );
    assert_eq!(
        request.url, url_before,
        "the live request is read, never rewritten"
    );
    let query = scrubbed_query(&request.url);
    assert_eq!(
        query,
        vec![pair("alt", "sse"), pair("key", CASSETTE_KEY)],
        "the credential in the query is replaced by the value replay clients send"
    );

    let response = TransportResponse::from_bytes(
        200,
        vec![
            Header::new("content-type", "text/event-stream"),
            Header::new("x-request-id", "abc"),
            Header::new("set-cookie", "session=1"),
        ],
        b"data: {}".to_vec(),
    );
    let kept = keep_response_headers(&response);
    assert_eq!(
        kept,
        vec![pair("content-type", "text/event-stream")],
        "x-request-id is absent: the response allowlist keeps content-type and retry-after alone"
    );

    let mut interactions = vec![interaction(
        "https://x/v1/messages",
        Some(vec![pair("key", "real"), pair("token", "real")]),
        Some(vec![
            pair("content-type", "application/json"),
            pair("authorization", "Bearer x"),
            pair("x-amz-token", "t"),
        ]),
        "{}",
        200,
        Some(vec![
            pair("content-type", "application/json"),
            pair("x-request-id", "abc"),
        ]),
        r#"{"id":"msg_real0123456789"}"#,
    )];
    scrub(&mut interactions);
    let scrubbed = CassetteFile {
        version: FORMAT_VERSION,
        provider: "anthropic".to_string(),
        interactions,
        refusals: None,
    };
    let when = &scrubbed.interactions[0].when;
    assert_eq!(
        when.query_param.as_deref(),
        Some([pair("key", CASSETTE_KEY), pair("token", CASSETTE_KEY)].as_slice())
    );
    assert_eq!(
        when.header.as_deref(),
        Some([pair("content-type", "application/json")].as_slice()),
        "forbidden request headers are dropped, not redacted in place"
    );
    assert_eq!(
        scrubbed.interactions[0].then.header.as_deref(),
        Some([pair("content-type", "application/json")].as_slice())
    );
    assert_eq!(
        scrubbed.interactions[0].then.body.as_deref(),
        Some(r#"{"id":"msg_cassette_1"}"#),
        "a generated id becomes a deterministic placeholder"
    );
    let yaml = scrubbed
        .to_yaml()
        .expect("the scrubbed cassette serializes");
    assert!(
        scan_for_secrets(&yaml).is_empty(),
        "nothing the scanner hunts survives the scrub: {yaml}"
    );
}

/// The harness's scanner as it stood before the move, verbatim — the parity
/// oracle for [`scan_for_secrets`] over the committed corpus and a set of
/// dirty texts the corpus cannot contain.
///
/// It indexes and slices as the harness was allowed to; this file allows the
/// same lints so the two bodies stay line-for-line comparable. It spells a
/// key finding with the whole token, which the crate's scanner withholds, so
/// the parity compares findings through [`finding_shape`].
fn pre_move_scan_for_secrets(text: &str) -> Vec<String> {
    const FORBIDDEN_HEADERS: [&str; 4] = ["authorization", "x-api-key", "api-key", "cookie"];
    let mut violations = Vec::new();
    let lowercase = text.to_ascii_lowercase();
    for forbidden in FORBIDDEN_HEADERS
        .iter()
        .copied()
        .chain(std::iter::once("x-amz-security-token"))
    {
        let needle = format!("name: {forbidden}");
        if lowercase.contains(&needle) {
            violations.push(format!("forbidden header {forbidden:?} present"));
        }
    }
    if lowercase.contains("bearer ") {
        violations.push("bearer token present".to_string());
    }
    for (needle, what) in [
        ("sk-", "OpenAI-style key"),
        ("AIza", "Google-style key"),
        ("AKIA", "AWS-style key"),
    ] {
        let mut from = 0;
        while let Some(found) = text[from..].find(needle) {
            let start = from + found + needle.len();
            let run: String = text[start..]
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                .collect();
            let needle_start = from + found;
            let mid_token = text
                .as_bytes()
                .get(needle_start.wrapping_sub(1))
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-');
            if run.len() >= 16 && !mid_token {
                violations.push(format!("{what} present ({needle}{run})"));
                break;
            }
            from = start;
        }
    }
    violations
}

/// A finding reduced to what both scanners must agree on: the shape and the
/// token's prefix, with the token itself cut away.
///
/// The crate's scanner withholds the token after the prefix; the harness's
/// spelled it out. Cutting both at the prefix compares every decision either
/// scanner made — which shapes, where, how many — without either log or
/// assertion carrying a credential. The shapes the crate added after the
/// move are cut the same way, so a finding of theirs is comparable too.
fn finding_shape(finding: &str) -> &str {
    ["sk-", "AIza", "AKIA", "ghp_", "github_pat_", "xoxb-"]
        .iter()
        .find_map(|needle| finding.find(needle).map(|at| &finding[..at + needle.len()]))
        .unwrap_or(finding)
}

/// Whether every finding of `harness` has its shape in `crate`, in order:
/// the crate's scanner finds at least what the harness's did.
///
/// The parity the move promised, stated as a superset rather than an
/// equality — the crate's scanner has since learned shapes the harness
/// never had, and a cassette the harness flagged must still be flagged,
/// while a cassette it passed may now be refused for the new shapes alone.
fn finds_at_least(found: &[&str], harness: &[&str]) -> bool {
    harness
        .iter()
        .all(|shape| found.iter().any(|candidate| candidate == shape))
}

/// Both scanners' findings for `text`, reduced through [`finding_shape`].
fn shapes(findings: &[String]) -> Vec<&str> {
    findings
        .iter()
        .map(String::as_str)
        .map(finding_shape)
        .collect()
}

#[test]
fn test_scan_for_secrets_finds_the_shapes_the_harness_missed() {
    for (text, expected) in [
        ("authorization: Bearer\tabc.def.ghi", "bearer token present"),
        ("Authorization: bearer\tabc", "bearer token present"),
        (
            "authorization: Basic dXNlcjpwYXNz",
            "basic credential present",
        ),
        (
            "Proxy-Authorization: basic dXNlcjpwYXNz",
            "basic credential present",
        ),
        (
            "api_key=ghp_16C7e42F292c6912E7710c838347Ae589",
            "GitHub token present",
        ),
        (
            "token=github_pat_11ABCDEFG0abcdefghijklmnopqrstuvwxyz1234567890",
            "GitHub fine-grained token present",
        ),
        (
            "SLACK_BOT_TOKEN=xoxb-123456789012-abcdefghij",
            "Slack bot token present",
        ),
    ] {
        let findings = scan_for_secrets(text);
        assert!(
            findings.iter().any(|finding| finding.contains(expected)),
            "{text:?} should yield {expected:?}: {findings:?}"
        );
        assert!(
            findings
                .iter()
                .all(|finding| !finding.contains(text.split_whitespace().last().unwrap_or(""))),
            "no finding carries the credential itself: {findings:?}"
        );
    }
    for (text, expected) in [
        (
            r#"{"content":"\nBearer abc.def.ghi"}"#,
            "bearer token present",
        ),
        (
            r#"{"content":"\tBearer abc.def.ghi"}"#,
            "bearer token present",
        ),
        (
            r#"{"content":"\r\nBearer abc.def.ghi"}"#,
            "bearer token present",
        ),
        (
            "Authorization: Basic\tdXNlcjpwYXNzd29yZA==",
            "basic credential present",
        ),
    ] {
        let findings = scan_for_secrets(text);
        assert!(
            findings.iter().any(|finding| finding.contains(expected)),
            "{text:?} should yield {expected:?}: {findings:?}"
        );
    }
    for clean in [
        "bearertoken abc",
        "unbearable basic",
        "basic",
        "Bearer",
        "ghp_short",
        "xoxb-1234567",
        "the basics of it\n",
        "Give a basic example of the flow",
        "a basic auth header goes here: Basic short",
        "this is quite basic really",
    ] {
        assert!(
            scan_for_secrets(clean).is_empty(),
            "{clean:?} is not a credential: {:?}",
            scan_for_secrets(clean)
        );
    }
}

#[test]
fn test_a_scheme_credential_is_found_however_the_separator_and_credential_are_spelled() {
    // One table for the scheme gate: every spelling of the separator and of
    // the credential, and the prose a `basic` in a sentence must not trip
    // over. A fix for one spelling has to keep the others green.
    for (text, expected) in [
        ("Authorization: Bearer x", "bearer token present"),
        ("Authorization: Bearer\tx", "bearer token present"),
        (r#"{"content":"\nBearer x"}"#, "bearer token present"),
        ("Authorization: Bearer  x", "bearer token present"),
        ("x_bearer abc.def.ghi", "bearer token present"),
        ("2bearer abc.def.ghi", "bearer token present"),
        (
            "authorization: Basic dXNlcjpwYXNz",
            "basic credential present",
        ),
        (
            "authorization: Basic OnNlY3JldA==",
            "basic credential present",
        ),
        (
            "authorization: Basic  dXNlcjpwYXNz",
            "basic credential present",
        ),
        (
            "Authorization: Basic\tdXNlcjpwYXNzd29yZA==",
            "basic credential present",
        ),
        (
            r#"{"content":"Basic\n\ndXNlcjpwYXNz"}"#,
            "basic credential present",
        ),
        ("authorization: Basic dTpw", "basic credential present"),
        ("authorization: Basic dTo=", "basic credential present"),
    ] {
        let findings = scan_for_secrets(text);
        assert!(
            findings.iter().any(|finding| finding.contains(expected)),
            "{text:?} should yield {expected:?}: {findings:?}"
        );
    }
    for clean in [
        "a basic example of the flow",
        "the basic authentication scheme",
        "the basic characterization of the flow",
        "this is quite basic really",
        "the basics of it",
        "Basic short",
    ] {
        assert!(
            scan_for_secrets(clean).is_empty(),
            "{clean:?} is no credential: {:?}",
            scan_for_secrets(clean)
        );
    }
}

#[test]
fn test_an_escaped_bearer_in_a_json_body_is_refused_at_publication() {
    // A recorded response body is JSON text, so a newline before a scheme
    // reaches the file as the two bytes `\\n`. The scan reads the file, and
    // the publication refuses on it exactly as it would a header: the
    // credential never lands on disk, and the earlier cassette is removed
    // rather than renamed, since this is a secrets refusal.
    let directory = tempfile::tempdir().expect("a scratch directory writes");
    let path = directory.path().join("openai").join("escaped.yaml");
    std::fs::create_dir_all(path.parent().expect("the path has a directory"))
        .expect("the provider directory creates");
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &TransportRequest {
                method: Method::Post,
                url: "https://api.openai.com/v1/chat/completions".to_string(),
                headers: vec![Header::new("content-type", "application/json")],
                body: b"{}".to_vec(),
                deadline: None,
            },
            200,
            &[Header::new("content-type", "application/json")],
            br#"{"choices":[{"message":{"content":"\nBearer abc.def.ghi"}}]}"#,
        )
        .expect("the exchange records");
    let refused = recorder
        .write(&path)
        .expect_err("the escaped credential refuses the write");
    assert!(
        matches!(&refused, CassetteError::Secrets(findings) if findings.iter().any(|f| f == "bearer token present")),
        "as a bearer finding, through the escaped separator: {refused:?}"
    );
    assert!(!path.exists(), "and nothing is published");
    let checked = recorder.finish_checked();
    assert!(
        matches!(checked, Err(CassetteError::Secrets(_))),
        "the checked handoff refuses the same capture"
    );
}

#[test]
fn test_scan_for_secrets_is_the_harness_version() {
    let files = committed_cassettes();
    let mut compared = 0;
    for path in &files {
        let text = std::fs::read_to_string(path).expect("a committed cassette reads");
        let crate_findings = scan_for_secrets(&text);
        let harness_findings = pre_move_scan_for_secrets(&text);
        let (crate_shapes, harness_shapes) = (shapes(&crate_findings), shapes(&harness_findings));
        assert!(
            finds_at_least(&crate_shapes, &harness_shapes),
            "{}: the crate finds at least the harness's shapes: {crate_shapes:?} vs {harness_shapes:?}",
            path.display()
        );
        compared += 1;
    }
    for dirty in [
        "header:\n- name: authorization\n  value: Bearer x\n",
        "- name: x-amz-security-token\n  value: abc",
        "- name: Cookie\n  value: s=1",
        "data: Authorization: bearer tok",
        r#"{"key":"sk-abcdefghijklmnopqrstuvwxyz0123"}"#,
        "key=AIzaSyA1234567890abcdefghijklmnop&alt=json",
        "x-amz-credential=AKIAIOSFODNN7EXAMPLE/20260101/us-east-1",
        "sk-short",
        "blobabcdefghijklmnopqrstuvwxyzsk-abcdefghijklmnopqrstuvwxyz0123",
        "AKIA1234",
        "AIza mid sk-abcdefghijklmnopqrstuvwxyz0123",
        "",
    ] {
        let crate_findings = scan_for_secrets(dirty);
        let harness_findings = pre_move_scan_for_secrets(dirty);
        let (crate_shapes, harness_shapes) = (shapes(&crate_findings), shapes(&harness_findings));
        assert!(
            finds_at_least(&crate_shapes, &harness_shapes),
            "the crate finds at least the harness's shapes on {dirty:?}: {crate_shapes:?} vs {harness_shapes:?}"
        );
        assert!(
            crate_findings.is_empty() == harness_findings.is_empty(),
            "and on the harness's own dirty set the two still agree on whether there is a finding: {dirty:?}"
        );
    }
    assert!(
        !scan_for_secrets("key=AIzaSyA1234567890abcdefghijklmnop&alt=json").is_empty(),
        "the dirty set is not clean — a parity over texts neither scanner flags proves nothing"
    );
    assert_eq!(
        compared,
        files.len(),
        "every committed cassette was compared"
    );
}

#[test]
fn test_recorder_refuses_a_file_with_a_secret() {
    let directory = tempfile::tempdir().expect("a scratch directory writes");
    let path = directory.path().join("anthropic").join("leak.yaml");
    let recorder = Recorder::new("anthropic");
    recorder
        .record(
            &post(
                "https://api.anthropic.com/v1/messages",
                &[
                    ("x-api-key", "sk-ant-real"),
                    ("content-type", "application/json"),
                ],
                "{}",
            ),
            200,
            &[Header::new("content-type", "application/json")],
            b"the server echoed: Authorization: Bearer sk-abcdefghijklmnopqrstuvwxyz0123"
                .as_slice(),
        )
        .expect("a text exchange records");
    match recorder.write(&path) {
        Err(CassetteError::Secrets(violations)) => assert!(
            violations.iter().any(|finding| finding.contains("bearer")),
            "the refusal carries the scan's findings: {violations:?}"
        ),
        other => panic!("a cassette carrying a secret is refused: {other:?}"),
    }
    assert!(!path.exists(), "nothing was written");
    let staged = std::fs::read_dir(path.parent().expect("the path has a directory"))
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter(|entry| {
                    let name = entry.file_name();
                    name.to_string_lossy().starts_with(".cassette-")
                })
                .count()
        })
        .unwrap_or(0);
    assert_eq!(staged, 0, "and no staging entry was left behind");
}

#[test]
fn test_recorder_writes_what_replay_reads() {
    let directory = tempfile::tempdir().expect("a scratch directory writes");
    let path = directory.path().join("gemini").join("minimal.yaml");
    let recorder = Recorder::new("gemini");
    recorder
        .record(
            &post(
                "https://generativelanguage.googleapis.com/v1beta/models/m:streamGenerateContent?alt=sse&key=AIzaRealKey0123456789",
                &[("x-goog-api-key", "AIzaRealKey0123456789"), ("content-type", "application/json"), ("accept", "*/*")],
                r#"{"contents":[]}"#,
            ),
            200,
            &[
                Header::new("content-type", "text/event-stream"),
                Header::new("x-request-id", "abc"),
            ],
            br#"data: {"responseId":"msg_real0123456789"}"#.as_slice(),
        )
        .expect("a text exchange records");
    recorder.write(&path).expect("a clean cassette writes");

    let file = CassetteFile::read(&path).expect("the written cassette reads back");
    assert_eq!(file.version, FORMAT_VERSION);
    assert_eq!(
        file.provider, "gemini",
        "the written file names its provider"
    );
    assert_eq!(file.interactions.len(), 1);
    let when = &file.interactions[0].when;
    assert_eq!(
        when.query_param.as_deref(),
        Some([pair("alt", "sse"), pair("key", CASSETTE_KEY)].as_slice())
    );
    assert_eq!(
        when.header.as_deref(),
        Some(
            [
                pair("content-type", "application/json"),
                pair("accept", "*/*")
            ]
            .as_slice()
        ),
        "the credential header never entered the file"
    );
    assert_eq!(
        file.interactions[0].then.body.as_deref(),
        Some(r#"data: {"responseId":"msg_cassette_1"}"#)
    );

    let index = ReplayIndex::new(file);
    let replayed = post(
        "https://generativelanguage.googleapis.com/v1beta/models/m:streamGenerateContent?alt=sse&key=cassette-key",
        &[
            ("x-goog-api-key", CASSETTE_KEY),
            ("content-type", "application/json"),
            ("accept", "*/*"),
        ],
        r#"{"contents":[]}"#,
    );
    let found = index
        .find(&replayed)
        .expect("a replay client built as the scrub left it hits");
    let served = ReplayIndex::serve(found);
    assert_eq!(served.status, 200);
    assert_eq!(served.header("content-type"), Some("text/event-stream"));
    assert_eq!(
        served.header("x-request-id"),
        None,
        "the response allowlist is what is served"
    );

    let binary = post(
        "https://generativelanguage.googleapis.com/v1beta/x",
        &[],
        "{}",
    );
    let mut binary = binary;
    binary.body = vec![0xff, 0xfe];
    assert!(
        matches!(
            recorder.record(&binary, 200, &[], b"ok"),
            Err(CassetteError::BinaryBody)
        ),
        "a binary body is refused by name rather than recorded without it"
    );
    assert_eq!(
        recorder.finish().interactions.len(),
        1,
        "and nothing was recorded for it"
    );

    let mut binary_cassette = CassetteFile::parse(
        &index_interactions_yaml(&[interaction(
            "https://x/v1/binary",
            None,
            None,
            "{}",
            200,
            None,
            "ok",
        )]),
        "openai",
    )
    .expect("it parses");
    binary_cassette.interactions[0].when.body_base64 = Some("AAEC".to_string());
    let binary_index = ReplayIndex::new(binary_cassette);
    assert_eq!(
        binary_index.find(&post(
            "https://x/v1/binary",
            &[("authorization", "any")],
            "{}"
        )),
        Err(Miss::BinaryBody),
        "a base64 body is refused at replay, never matched as nothing"
    );
}

#[test]
fn test_body_mismatch_counts_only_the_candidates_whose_headers_matched() {
    let json = Some(vec![pair("content-type", "application/json")]);
    let plain = Some(vec![pair("content-type", "text/plain")]);
    let index = ReplayIndex::new(CassetteFile {
        version: FORMAT_VERSION,
        provider: "anthropic".to_string(),
        interactions: vec![
            interaction(
                "https://x/v1/messages",
                None,
                plain,
                r#"{"model":"a"}"#,
                200,
                None,
                "first",
            ),
            interaction(
                "https://x/v1/messages",
                None,
                json.clone(),
                r#"{"model":"b"}"#,
                200,
                None,
                "second",
            ),
            interaction(
                "https://x/v1/messages",
                None,
                json,
                r#"{"model":"c"}"#,
                200,
                None,
                "third",
            ),
        ],
        refusals: None,
    });
    let request = post(
        "https://x/v1/messages",
        &[
            ("x-api-key", "any"),
            ("anthropic-version", "v"),
            ("content-type", "application/json"),
        ],
        r#"{"model":"none"}"#,
    );
    assert_eq!(
        index.find(&request),
        Err(Miss::BodyMismatch { candidates: 2 }),
        "two candidates had the request's headers and differed only in the body; the one whose recorded content-type differed never got as far as its body"
    );
}

#[test]
fn test_a_binary_response_body_is_refused_like_a_binary_request() {
    let mut cassette = CassetteFile::parse(
        &index_interactions_yaml(&[interaction(
            "https://x/v1/binary",
            None,
            None,
            "{}",
            200,
            None,
            "ok",
        )]),
        "openai",
    )
    .expect("it parses");
    cassette.interactions[0].when.body_base64 = None;
    cassette.interactions[0].then.body = None;
    cassette.interactions[0].then.body_base64 = Some("AAEC".to_string());
    let index = ReplayIndex::new(cassette);
    assert_eq!(
        index.find(&post(
            "https://x/v1/binary",
            &[("authorization", "any")],
            "{}"
        )),
        Err(Miss::BinaryBody),
        "a binary response body is refused by name, never served as an ordinary response with its body missing"
    );
}

#[test]
fn test_a_percent_encoded_sensitive_query_name_is_scrubbed_but_spelled_as_sent() {
    let pairs = scrubbed_query("https://x/v1/y?%61ccess_token=ya29.real-secret-012345&keep=1");
    assert_eq!(
        pairs[0].name, "%61ccess_token",
        "the recorded pair keeps the spelling the client sent"
    );
    assert_eq!(
        pairs[0].value, CASSETTE_KEY,
        "and the value is scrubbed all the same"
    );
    assert_eq!(pairs[1], pair("keep", "1"), "a neighbour is untouched");
    let escaped = scrubbed_query("https://x/v1/y?access%5Ftoken=ya29.real-secret-012345");
    assert_eq!(
        escaped[0].value, CASSETTE_KEY,
        "an escaped underscore decodes the same way"
    );
    let malformed = scrubbed_query("https://x/v1/y?token%zz=abc&token%=abc");
    assert_eq!(
        malformed[0],
        pair("token%zz", "abc"),
        "a name the client could not have meant as an escape is compared as spelled"
    );
    assert_eq!(malformed[1], pair("token%", "abc"));
}

#[test]
fn test_the_scanner_keeps_what_it_does_not_recognize() {
    // The README's warning rests on this: a secret inside a body, or a token
    // of a shape the scanner does not know, is kept — the policy drops
    // credential headers and scrubs sensitive query names, and the scanner
    // refuses only the shapes it can name, so a cassette's bodies are
    // reviewed by whoever recorded it before it is shared.
    let body_secret = r#"{"messages":[{"role":"user","content":"my password is hunter2 and the combination is 1234"}]}"#;
    assert!(
        scan_for_secrets(body_secret).is_empty(),
        "a secret in a body is not the scanner's to know"
    );
    let unknown_token = "Authorization: Token dGhpc19pc19ub3RfYV9rbm93bl9zaGFwZQ==";
    assert!(
        scan_for_secrets(unknown_token).is_empty(),
        "nor is a token of a shape it does not know — `Token`, not `Bearer`"
    );
    assert!(
        !scan_for_secrets("Authorization: Bearer dGhpc19pc19ub3RfYV9rbm93bl9zaGFwZQ==").is_empty(),
        "a bearer token is"
    );
}

#[test]
fn test_a_header_marked_sensitive_is_dropped_whatever_its_name() {
    let mut request = post(
        "https://x/v1/messages",
        &[("content-type", "application/json"), ("accept", "*/*")],
        "{}",
    );
    request.headers[0].sensitive = true;
    let kept = keep_request_headers(&request.headers);
    assert_eq!(
        kept,
        vec![pair("accept", "*/*")],
        "an allowlisted request header the host marked sensitive is dropped, mark and value"
    );
    let mut response = TransportResponse::from_bytes(
        200,
        vec![
            Header::new("content-type", "text/event-stream"),
            Header::new("retry-after", "7"),
        ],
        Vec::new(),
    );
    response.headers[1].sensitive = true;
    assert_eq!(
        keep_response_headers(&response),
        vec![pair("content-type", "text/event-stream")],
        "and so is an allowlisted response header: the mark outranks the name on both sides"
    );
}

#[test]
fn test_a_binary_candidate_is_skipped_so_a_text_exchange_on_the_same_route_replays() {
    let mut binary = interaction("https://x/v1/messages", None, None, "{}", 200, None, "ok");
    binary.then.body = None;
    binary.then.body_base64 = Some("AAEC".to_string());
    let text = interaction(
        "https://x/v1/messages",
        None,
        Some(vec![pair("content-type", "application/json")]),
        "{\"model\":\"m\"}",
        200,
        None,
        "served",
    );
    let index = ReplayIndex::new(CassetteFile {
        version: FORMAT_VERSION,
        provider: "anthropic".to_string(),
        interactions: vec![binary, text],
        refusals: None,
    });
    let request = post(
        "https://x/v1/messages",
        &[
            ("x-api-key", "any"),
            ("anthropic-version", "v"),
            ("content-type", "application/json"),
        ],
        "{\"model\":\"m\"}",
    );
    let found = index
        .find(&request)
        .expect("the binary candidate is skipped, and the text one behind it replays");
    assert_eq!(found.then.body.as_deref(), Some("served"));

    let mut only_binary = interaction("https://x/v1/only", None, None, "{}", 200, None, "ok");
    only_binary.when.body_base64 = Some("AAEC".to_string());
    let index = ReplayIndex::new(CassetteFile {
        version: FORMAT_VERSION,
        provider: "anthropic".to_string(),
        interactions: vec![only_binary],
        refusals: None,
    });
    assert_eq!(
        index.find(&post(
            "https://x/v1/only",
            &[("x-api-key", "any"), ("anthropic-version", "v")],
            "{}"
        )),
        Err(Miss::BinaryBody),
        "a route that was binary all along is still refused by name"
    );
}

#[test]
fn test_a_name_escaped_more_than_once_is_the_documented_limit() {
    let pairs = scrubbed_query("https://x/v1/y?%2561pi_key=ya29.real-secret-012345");
    assert_eq!(
        pairs[0],
        pair("%2561pi_key", "ya29.real-secret-012345"),
        "the scrubber decodes once, as a URL parser does; a twice-escaped name is not recognised, and its value is kept for a person to review"
    );
}

#[test]
fn test_a_tab_inside_a_sensitive_query_name_does_not_evade_the_scrub() {
    // A URL parser strips tab, line feed, and carriage return from a URL
    // before sending it, so `access_` + tab + `token` reaches the provider as
    // `access_token`; the scrubber has to read the name the same way or the
    // credential is recorded under a name that only looks different.
    for ignored in ["\t", "\n", "\r"] {
        let pairs = scrubbed_query(&format!(
            "https://x/v1/y?access_{ignored}token=ya29.real-secret-012345&keep=1"
        ));
        assert_eq!(
            pairs[0].value, CASSETTE_KEY,
            "a {ignored:?} inside the name is ignored, as the carrier ignores it"
        );
        assert_eq!(
            pairs[0].name,
            format!("access_{ignored}token"),
            "and the recorded pair keeps the spelling as sent"
        );
        assert_eq!(pairs[1], pair("keep", "1"), "a neighbour is untouched");
    }
    let escaped = scrubbed_query("https://x/v1/y?access_%0Atoken=ya29.real-secret-012345");
    assert_eq!(
        escaped[0].value, CASSETTE_KEY,
        "a line feed spelled as an escape decodes to the same name"
    );
    let inside_escape = scrubbed_query("https://x/v1/y?%6\t1pi_key=ya29.real-secret-012345&keep=1");
    assert_eq!(
        inside_escape[0].value, CASSETTE_KEY,
        "a tab inside a percent escape is removed before the decoding, as the parser removes it before it decodes: the provider sees api_key"
    );
    assert_eq!(
        inside_escape[0].name, "%6\t1pi_key",
        "and the recorded pair keeps the spelling as sent"
    );
    assert_eq!(inside_escape[1], pair("keep", "1"));
    let twice = scrubbed_query("https://x/v1/y?%25\t61pi_key=ya29.real-secret-012345");
    assert_eq!(
        twice[0].value, "ya29.real-secret-012345",
        "a name escaped more than once is still the documented limit, tab or no tab"
    );
    let neighbour = scrubbed_query("https://x/v1/y?key\ts=abc&keep=1");
    assert_eq!(
        neighbour[0],
        pair("key\ts", "abc"),
        "a name that is no sensitive name once the tab is gone is kept: only the sensitive set is scrubbed"
    );
    let mut recorded = interaction(
        "https://x/v1/y",
        Some(vec![
            pair("access_\ttoken", "ya29.real-secret-012345"),
            pair("%6\t1pi_key", "ya29.real-secret-012345"),
            pair("keep", "1"),
        ]),
        None,
        "{}",
        200,
        None,
        "ok",
    );
    scrub(std::slice::from_mut(&mut recorded));
    let queries = recorded.when.query_param.expect("the query pairs are kept");
    assert_eq!(
        queries,
        vec![
            pair("access_\ttoken", CASSETTE_KEY),
            pair("%6\t1pi_key", CASSETTE_KEY),
            pair("keep", "1")
        ],
        "the whole-file pass scrubs the same names, so a cassette recorded before the rule is cleaned the same way"
    );
}

#[test]
fn test_path_of_skips_the_slashes_after_the_scheme_so_userinfo_stays_out_of_the_path() {
    use loopctl::cassette::scrub::path_of;
    // A URL parser skips every slash between the scheme and the authority, so
    // `https:////user:pw@host/v1` is a request to `host` carrying the userinfo
    // `user:pw`, routed on `/v1`. Read any other way, the userinfo lands in a
    // recorded path and in a miss message. A leading `//` with no scheme at all
    // is an authority the same way, and has to be read as one — or its userinfo
    // comes back as a path verbatim.
    assert_eq!(
        path_of("https:////user:opaque-value@host/v1/chat/completions?x=1"),
        "/v1/chat/completions",
        "the authority is found behind every slash, and the userinfo stays in it"
    );
    assert_eq!(
        path_of("//user:opaque-value@host/v1/chat/completions?x=1"),
        "/v1/chat/completions",
        "a leading // with no scheme is an authority too: its userinfo stays in it"
    );
    assert_eq!(
        path_of("//host/v1"),
        "/v1",
        "and its authority ends at its first slash"
    );
    assert_eq!(
        path_of("https://user:opaque-value@host/v1"),
        "/v1",
        "the canonical spelling is unchanged"
    );
    assert_eq!(
        path_of("https:\\\\user:opaque-value@host\\v1"),
        "/v1",
        "a backslash is a slash to the parser, and is one here"
    );
    assert_eq!(
        path_of("https:\\\\host\\v1\\chat"),
        "/v1/chat",
        "every backslash in the path is the slash the carrier routes on, not only the first"
    );
    assert_eq!(
        path_of("https://host/v1%5Cchat"),
        "/v1%5Cchat",
        "an encoded backslash is a byte to the provider, and stays encoded"
    );
    assert_eq!(
        path_of("foo://host/a\\b"),
        "/a\\b",
        "a scheme a parser reads literally keeps its backslashes"
    );
    assert_eq!(
        path_of("foo:bar"),
        "foo:bar",
        "and has no authority without `//`, so its text is a path of its own"
    );
    assert_eq!(
        path_of("https:///v1/messages"),
        "/messages",
        "three slashes make `v1` the host, as the parser reads it"
    );
    assert_eq!(
        path_of("v1/messages:latest"),
        "v1/messages:latest",
        "a path with a colon in it is not a scheme and a rest"
    );
}

#[test]
fn test_a_recorded_empty_request_body_is_matched_byte_for_byte_while_an_omitted_one_matches_any() {
    // A recording that saw no request bytes used to leave the body out, and an
    // omitted body matches any request — the looseness a hand-written fixture
    // may want and a recording must never assume. A recording spells the empty
    // body out; a fixture that leaves it out keeps its meaning.
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &post("https://x/v1/messages", &headers, ""),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"ok",
        )
        .expect("an empty request body records");
    let file = recorder.finish();
    assert_eq!(
        file.interactions[0].when.body.as_deref(),
        Some(""),
        "spelled out as the empty string, not left out"
    );
    let index = ReplayIndex::new(file);
    assert!(
        index
            .find(&post("https://x/v1/messages", &headers, ""))
            .is_ok(),
        "the empty request replays"
    );
    assert_eq!(
        index.find(&post("https://x/v1/messages", &headers, "{}")),
        Err(Miss::BodyMismatch { candidates: 1 }),
        "a body where none was recorded is a drift, not a match"
    );

    let mut handwritten = interaction("https://x/v1/other", None, None, "", 200, None, "ok");
    handwritten.when.body = None;
    let index = ReplayIndex::new(CassetteFile {
        version: FORMAT_VERSION,
        provider: "openai".to_string(),
        interactions: vec![handwritten],
        refusals: None,
    });
    assert!(
        index
            .find(&post("https://x/v1/other", &headers, "{}"))
            .is_ok(),
        "a fixture that leaves the body out still matches any body: the looseness is the author's to choose"
    );
}

#[test]
fn test_a_version_1_cassette_recorded_with_an_absolute_path_replays_its_requests() {
    // The previous recorder spelled `when.path` as the whole request URL and
    // looked requests up by that same string. A cassette it wrote is still
    // version 1, so it must replay the requests it did when it was made: the
    // index keys a recorded path by what it routes on, whatever its spelling,
    // and holds the recording to the origin it named, as that lookup did.
    // The text is the fixture as that recorder wrote it, not a cassette this
    // code produced.
    let recorded = "- when:\n    method: POST\n    path: https://example.test/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: ok\n";
    let index = ReplayIndex::new(
        CassetteFile::parse(recorded, "openai").expect("the version-1 text parses"),
    );
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    let found = index
        .find(&post("https://example.test/v1", &headers, "{}"))
        .expect("a recorded absolute URL routes on its path, from its own host");
    assert_eq!(
        found.then.body.as_deref(),
        Some("ok"),
        "and the exchange it recorded is the one served"
    );
    assert_eq!(
        index.find(&post("https://example.test/v1/other", &headers, "{}")),
        Err(Miss::NoRoute),
        "while the path it routes on is still matched exactly"
    );

    let wildcard = "- when:\n    method: POST\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: anywhere\n";
    let index =
        ReplayIndex::new(CassetteFile::parse(wildcard, "openai").expect("the wildcard parses"));
    let found = index
        .find(&post("https://other.example/anywhere", &headers, "{}"))
        .expect("an absent recorded path stays the wildcard it was");
    assert_eq!(found.then.body.as_deref(), Some("anywhere"));
}

#[test]
fn test_a_fragment_is_not_part_of_the_recorded_request() {
    use loopctl::cassette::scrub::{path_of, query_pairs};
    // A URL's fragment never leaves the client: a carrier drops it, and a
    // cassette must not record what the provider never saw. Everything from
    // the first `#` goes before the path and the query are read — a `?` inside
    // the fragment included, which is not a query — while an encoded `#` is
    // the provider's own byte and stays.
    assert_eq!(
        path_of("https://example.test/v1#local"),
        "/v1",
        "the fragment stays out of the path"
    );
    assert_eq!(
        path_of("https://example.test/v1#f?x=1"),
        "/v1",
        "even a fragment carrying a question mark"
    );
    assert_eq!(
        path_of("https://example.test/v1%23x"),
        "/v1%23x",
        "an encoded # is a byte of the path"
    );
    assert!(
        query_pairs("https://example.test/v1#f?x=1").is_empty(),
        "a question mark inside a fragment is not a query"
    );
    assert_eq!(
        query_pairs("https://example.test/v1?x=1#frag"),
        vec![("x".to_string(), "1".to_string())],
        "the query before a fragment is still read"
    );
}

#[test]
fn test_a_legacy_recording_whose_path_carried_a_fragment_keeps_its_saved_pairs() {
    // The previous recorder read a URL's query after the first `?` wherever
    // it sat — inside a fragment included — and saved those pairs. Its
    // recording routes on the path alone now, but the request must still be
    // read the way that recorder read it, or the saved pairs go unsatisfied
    // and a request that always matched misses. Dropping the pairs instead
    // would replay requests the recording refused.
    let recorded = "- when:\n    method: POST\n    path: https://example.test/v1#note\n    query_param:\n    - name: tag\n      value: one\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: ok\n";
    let index = ReplayIndex::new(
        CassetteFile::parse(recorded, "openai").expect("the version-1 text parses"),
    );
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    let found = index
        .find(&post(
            "https://example.test/v1#note?tag=one",
            &headers,
            "{}",
        ))
        .expect("the saved pair, read where that recorder read it, is satisfied");
    assert_eq!(found.then.body.as_deref(), Some("ok"));
    assert_eq!(
        index.find(&post(
            "https://example.test/v1#note?tag=two",
            &headers,
            "{}"
        )),
        Err(Miss::NoRoute),
        "a different value still misses"
    );
    assert_eq!(
        index.find(&post("https://example.test/v1", &headers, "{}")),
        Err(Miss::NoRoute),
        "and so does the bare path the recording refused"
    );
}

#[test]
fn test_a_direct_record_refusal_leaves_the_recorder_publishable() {
    // A host recording through `Recorder::record` decides for itself what to
    // do with a binary exchange: the refusal is returned to it, nothing is
    // counted, and the text exchanges it accepted still publish. Only a
    // recording transport counts its refusals, since nobody is there to
    // decide.
    let directory = tempfile::tempdir().expect("a scratch directory writes");
    let path = directory.path().join("openai").join("chosen.yaml");
    let recorder = Recorder::new("openai");
    assert!(
        matches!(
            recorder.record(&post("https://x/v1", &[], "{}"), 200, &[], &[0xFF, 0xFE]),
            Err(CassetteError::BinaryBody)
        ),
        "the binary exchange is refused by name"
    );
    recorder
        .record(
            &post("https://x/v1", &[], "{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"accepted",
        )
        .expect("a text exchange records");
    assert_eq!(
        recorder.refusals(),
        0,
        "a direct refusal is the caller's to act on, not a hole in the capture"
    );
    recorder
        .write(&path)
        .expect("the accepted exchanges publish as the whole of what the host chose");
    assert_eq!(
        CassetteFile::read(&path)
            .expect("the cassette reads")
            .interactions
            .len(),
        1
    );
}

#[test]
fn test_a_legacy_recording_whose_fragment_followed_the_query_keeps_its_saved_pair() {
    // The previous recorder split a URL's query at the first `?` and read on
    // through any `#`, so a fragment after the query was saved as part of
    // the pair's value: `tag=one#note`. The saved path carries no fragment
    // here — the marker sits in the value — so "legacy" cannot be read off a
    // `#` in the path; it is read off the path being an absolute URL, which
    // is how that recorder spelled every path. The identical request hits, a
    // changed value misses, and so does the pair without its fragment.
    let recorded = "- when:\n    method: POST\n    path: https://example.test/v1\n    query_param:\n    - name: tag\n      value: one#note\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: ok\n";
    let index = ReplayIndex::new(
        CassetteFile::parse(recorded, "openai").expect("the version-1 text parses"),
    );
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    let found = index
        .find(&post(
            "https://example.test/v1?tag=one#note",
            &headers,
            "{}",
        ))
        .expect("the saved pair, read where that recorder read it, is satisfied");
    assert_eq!(found.then.body.as_deref(), Some("ok"));
    assert_eq!(
        index.find(&post(
            "https://example.test/v1?tag=two#note",
            &headers,
            "{}"
        )),
        Err(Miss::NoRoute),
        "a changed value still misses"
    );
    assert_eq!(
        index.find(&post("https://example.test/v1?tag=one", &headers, "{}")),
        Err(Miss::NoRoute),
        "and so does the pair without the fragment the recording saved"
    );
}

#[test]
fn test_legacy_recordings_keep_their_authority_while_path_only_ones_route_anywhere() {
    // The previous recorder's lookup compared the whole URL minus the query,
    // so two hosts on one path were two routes. Indexing such a recording by
    // its path alone would merge them and serve host A's response to a
    // request to host B. A legacy recording keeps its origin: the request's
    // scheme and authority must match, compared without regard to case as a
    // parser compares them. A path-only recording never kept one, and still
    // routes wherever it is replayed.
    let two_hosts = "- when:\n    method: POST\n    path: https://host-a.example/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from host a\n- when:\n    method: POST\n    path: https://host-b.example/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from host b\n";
    let index =
        ReplayIndex::new(CassetteFile::parse(two_hosts, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for (url, body) in [
        ("https://host-a.example/v1", "from host a"),
        ("https://host-b.example/v1", "from host b"),
        ("HTTPS://HOST-A.EXAMPLE/v1", "from host a"),
    ] {
        let found = index
            .find(&post(url, &headers, "{}"))
            .unwrap_or_else(|miss| panic!("{url} is a route: {miss:?}"));
        assert_eq!(
            found.then.body.as_deref(),
            Some(body),
            "each host is served its own recording, whatever the case of its spelling"
        );
    }
    assert_eq!(
        index.find(&post("https://host-c.example/v1", &headers, "{}")),
        Err(Miss::NoRoute),
        "a host the recording never spoke to is no route"
    );

    let path_only = "- when:\n    method: POST\n    path: /v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from anywhere\n";
    let index =
        ReplayIndex::new(CassetteFile::parse(path_only, "openai").expect("the text parses"));
    for url in ["https://host-a.example/v1", "https://host-c.example/v1"] {
        let found = index
            .find(&post(url, &headers, "{}"))
            .unwrap_or_else(|miss| panic!("a path-only recording routes anywhere: {miss:?}"));
        assert_eq!(found.then.body.as_deref(), Some("from anywhere"));
    }
}

#[test]
fn test_legacy_recordings_that_differ_only_in_the_case_of_their_userinfo_stay_apart() {
    // The previous recorder compared a URL up to its `?` as one string, so
    // `user:Pass@host` and `user:pass@host` were two recordings. Scheme and
    // host fold to one origin; the userinfo keeps its bytes, and each request
    // is served the recording that carries its own spelling of the password.
    let two = "- when:\n    method: POST\n    path: https://user:Pass@host.example/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: capitalized\n- when:\n    method: POST\n    path: https://user:pass@host.example/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: lowercase\n";
    let index = ReplayIndex::new(CassetteFile::parse(two, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for (url, body) in [
        ("https://user:Pass@HOST.example/v1", "capitalized"),
        ("https://user:pass@host.example/v1", "lowercase"),
    ] {
        let found = index
            .find(&post(url, &headers, "{}"))
            .unwrap_or_else(|miss| panic!("{url} is a route: {miss:?}"));
        assert_eq!(
            found.then.body.as_deref(),
            Some(body),
            "each spelling of the password is served its own recording, whatever the case of the host"
        );
    }
}

#[test]
fn test_legacy_recordings_that_differ_only_in_a_pre_query_fragment_stay_two_routes() {
    // The previous recorder saved a URL up to its `?`, a fragment included when
    // it came first, and looked the request up by that string: `…/v1#a` and
    // `…/v1#b` were two routes. Both are keyed by the path they route on, as
    // now, and held apart by the fragment each saved there; a request without
    // the fragment matched neither before and matches neither now.
    let two = "- when:\n    method: POST\n    path: https://example.test/v1#a\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: fragment a\n- when:\n    method: POST\n    path: https://example.test/v1#b\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: fragment b\n";
    let index = ReplayIndex::new(CassetteFile::parse(two, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for (url, body) in [
        ("https://example.test/v1#a", "fragment a"),
        ("https://example.test/v1#b", "fragment b"),
    ] {
        let found = index
            .find(&post(url, &headers, "{}"))
            .unwrap_or_else(|miss| panic!("{url} is a route: {miss:?}"));
        assert_eq!(
            found.then.body.as_deref(),
            Some(body),
            "each pre-query fragment is served its own recording"
        );
    }
    assert!(
        matches!(
            index.find(&post("https://example.test/v1", &headers, "{}")),
            Err(Miss::NoRoute)
        ),
        "a request without either fragment matched neither recording before, and matches neither now"
    );
}

#[test]
fn test_a_tab_before_the_authority_routes_like_the_parser_and_an_unreadable_authority_leaks_nothing()
 {
    use loopctl::cassette::scrub::path_of;
    // A parser removes tab, line feed, and carriage return from a URL and trims
    // C0 control bytes and spaces from its ends before it reads anything, so
    // `https:\t//user:pw@host/v1` and ` https://user:pw@host/v1` are both a
    // request to `host` carrying that userinfo; the path is read the same way,
    // and the userinfo stays out of it. For a special scheme the separators are
    // optional, as they are to the parser, so `https:user:pw@host/v1` is read
    // the same. A spelling that claims an authority and still cannot be read —
    // a control byte in the scheme — routes on `/` alone: its text may carry
    // userinfo, which no recorded path or miss message may hold. A path spelled
    // without a scheme comes back as it came.
    assert_eq!(
        path_of("https:\t//user:opaque-value@host/v1"),
        "/v1",
        "the ignored byte is removed before the authority is read, so the userinfo is not"
    );
    assert_eq!(
        path_of("https:\n//host/v1/chat?x=1#f"),
        "/v1/chat",
        "and the rest of the path, query, and fragment are read as ever"
    );
    assert_eq!(
        path_of(" https://user:opaque-value@host/v1?x=1"),
        "/v1",
        "a leading space is trimmed as a parser trims it, before the scheme is read"
    );
    assert_eq!(
        path_of("https:user:opaque-value@host/v1"),
        "/v1",
        "a special scheme's authority is read without its separators, as a parser reads it"
    );
    assert_eq!(
        path_of("ht\u{1}tps://user:opaque-value@host/v1"),
        "/",
        "a spelling that claims an authority and cannot be read routes on the root, never on its own text"
    );
    assert_eq!(
        path_of("https:host.example/v1"),
        "/v1",
        "and one that can, routes on its path"
    );
    assert_eq!(path_of("/v1/chat"), "/v1/chat");
    assert_eq!(path_of("v1/chat"), "v1/chat");
    assert_eq!(path_of("foo:bar"), "foo:bar");
}

#[test]
fn test_legacy_recordings_on_special_scheme_urls_without_separators_stay_apart() {
    // The previous recorder saved `https:host-a.example/v1` as it was spelled —
    // a special scheme's separators are optional — and looked the request up by
    // that string, so two such hosts were two recordings. The path they route
    // on is `/v1` for both; the key keeps them apart.
    let two = "- when:\n    method: POST\n    path: https:host-a.example/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from host a\n- when:\n    method: POST\n    path: https:host-b.example/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from host b\n";
    let index = ReplayIndex::new(CassetteFile::parse(two, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for (url, body) in [
        ("https:host-a.example/v1", "from host a"),
        ("https:host-b.example/v1", "from host b"),
    ] {
        let found = index
            .find(&post(url, &headers, "{}"))
            .unwrap_or_else(|miss| panic!("{url} is a route: {miss:?}"));
        assert_eq!(found.then.body.as_deref(), Some(body));
    }
}

#[test]
fn test_a_path_only_recording_yields_to_the_exact_legacy_recording_for_an_absolute_request() {
    // A fixture may hold both kinds. A path-only recording routes wherever it
    // is replayed, but the previous engine's literal lookup never considered
    // it for an absolute request: the recording made for that URL is served
    // when there is one, and the path-only one only when there is not.
    let mixed = "- when:\n    method: POST\n    path: /v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: portable\n- when:\n    method: POST\n    path: https://example.test/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: exact\n";
    let index = ReplayIndex::new(CassetteFile::parse(mixed, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for (url, body) in [
        ("https://example.test/v1", "exact"),
        ("https://other.example/v1", "portable"),
    ] {
        let found = index
            .find(&post(url, &headers, "{}"))
            .unwrap_or_else(|miss| panic!("{url} is a route: {miss:?}"));
        assert_eq!(
            found.then.body.as_deref(),
            Some(body),
            "the exact legacy recording wins for its own URL; a path-only one serves the rest"
        );
    }
}

#[test]
fn test_legacy_recordings_keep_an_empty_path_apart_from_a_slash() {
    // The previous recorder compared `https://host.example` with
    // `https://host.example/` as strings and kept two recordings; both route on
    // `/`, and the key keeps the path's own spelling.
    let two = "- when:\n    method: POST\n    path: https://host.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: no slash\n- when:\n    method: POST\n    path: https://host.example/\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: slash\n";
    let index = ReplayIndex::new(CassetteFile::parse(two, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for (url, body) in [
        ("https://host.example", "no slash"),
        ("https://host.example/", "slash"),
    ] {
        let found = index
            .find(&post(url, &headers, "{}"))
            .unwrap_or_else(|miss| panic!("{url} is a route: {miss:?}"));
        assert_eq!(found.then.body.as_deref(), Some(body));
    }
}

#[test]
fn test_a_secrets_refusal_names_the_shape_and_never_the_token() {
    // The explicit writer hands its refusal back to the host, and a host that
    // must know publication succeeded is told to check that result — which a
    // host may log. The finding names the shape, the token's prefix, and the
    // token's length; the token itself stays in the cassette text the host
    // already holds.
    let directory = tempfile::tempdir().expect("a scratch directory writes");
    let path = directory.path().join("openai").join("leak.yaml");
    let token = "sk-abcdefghijklmnopqrstuvwxyz0123";
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &post("https://x/v1", &[], "{}"),
            200,
            &[Header::new("content-type", "text/plain")],
            format!("the server echoed: Authorization: Bearer {token}").as_bytes(),
        )
        .expect("a text exchange records");
    let error = recorder
        .write(&path)
        .expect_err("a cassette carrying a secret is refused");
    assert!(
        matches!(error, CassetteError::Secrets(_)),
        "refused by name: {error:?}"
    );
    let spelled = error.to_string();
    let tail = token.strip_prefix("sk-").expect("the shape's prefix");
    assert!(
        spelled.contains("OpenAI-style key")
            && spelled.contains("sk-")
            && spelled.contains(&format!("{} more characters", tail.len())),
        "the finding names the shape, the prefix, and the length: {spelled}"
    );
    assert!(
        !spelled.contains(tail),
        "and never the token a log would carry: {spelled}"
    );
    assert!(!path.exists(), "and nothing was written");
}

#[test]
fn test_a_wildcard_recording_stays_a_candidate_under_an_exact_legacy_match() {
    // A path-only recording yields to the exact legacy recording for an
    // absolute request. That precedence is not the wildcard's: a recording
    // with no path at all was keyed separately by the previous engine and
    // must still serve a request the exact legacy recording cannot — here one
    // whose body differs, and one the exact entry's own saved query pair rules
    // out.
    let fixture = "- when:\n    method: POST\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: wildcard\n- when:\n    method: POST\n    path: https://example.test/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: other\n  then:\n    status: 200\n    body: exact for another body\n- when:\n    method: POST\n    path: https://paired.example/v1\n    query_param:\n    - name: tag\n      value: one\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: exact for a tagged request\n";
    let index = ReplayIndex::new(CassetteFile::parse(fixture, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for url in ["https://example.test/v1", "https://paired.example/v1"] {
        let found = index
            .find(&post(url, &headers, "{}"))
            .unwrap_or_else(|miss| panic!("the wildcard serves {url}: {miss:?}"));
        assert_eq!(
            found.then.body.as_deref(),
            Some("wildcard"),
            "the exact legacy recording cannot serve it, and the wildcard still can"
        );
    }
}

#[test]
fn test_a_wildcard_recording_first_in_the_file_yields_to_a_matching_absolute_recording_later() {
    // The shape a version-1 fixture can carry: a wildcard recording and,
    // later in the file, an absolute one that also matches the request. The
    // previous engine served the first match in file order — the wildcard.
    // The default policy ranks a matching absolute recording ahead of a
    // wildcard whichever comes first in the file, and the wildcard still
    // serves what the absolute one cannot.
    let fixture = "- when:\n    method: POST\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: wildcard\n- when:\n    method: POST\n    path: https://example.test/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: absolute\n";
    let index = ReplayIndex::new(CassetteFile::parse(fixture, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    let found = index
        .find(&post("https://example.test/v1", &headers, "{}"))
        .expect("both recordings match the request");
    assert_eq!(
        found.then.body.as_deref(),
        Some("absolute"),
        "the matching absolute recording answers, though the wildcard came first in the file"
    );
    let found = index
        .find(&post("https://other.example/v2", &headers, "{}"))
        .expect("only the wildcard matches this one");
    assert_eq!(
        found.then.body.as_deref(),
        Some("wildcard"),
        "and the wildcard still serves what the absolute one cannot"
    );
}

#[test]
fn test_two_origins_on_one_path_under_different_methods_are_told_apart() {
    // The recorder saves method, path, and origin. Judged per method-and-path
    // bucket, two hosts reached on one path by different methods made two
    // single-origin routes — each "portable", so a request to the host that
    // never served that method got the other host's recording. The question
    // is about the path: two origins anywhere on it are two destinations.
    let recorder = Recorder::new("openai");
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    let get = |host: &str| {
        TransportRequest::get(
            format!("https://{host}/v1"),
            vec![Header::new("authorization", "any")],
        )
    };
    let response = [Header::new("content-type", "application/json")];
    recorder
        .record(&get("a.test"), 200, &response, b"get from a")
        .expect("a text exchange records");
    recorder
        .record(
            &post("https://b.test/v1", &headers, "{}"),
            200,
            &response,
            b"post from b",
        )
        .expect("a text exchange records");
    let index = ReplayIndex::new(recorder.finish());
    let found = index
        .find(&get("a.test"))
        .expect("GET /v1 was recorded against a.test");
    assert_eq!(found.then.body.as_deref(), Some("get from a"));
    assert_eq!(
        index.find(&get("b.test")),
        Err(Miss::NoRoute),
        "GET /v1 was never recorded against b.test: a.test's recording is another destination's answer"
    );
    let found = index
        .find(&post("https://b.test/v1", &headers, "{}"))
        .expect("POST /v1 was recorded against b.test");
    assert_eq!(found.then.body.as_deref(), Some("post from b"));
    assert_eq!(
        index.find(&post("https://a.test/v1", &headers, "{}")),
        Err(Miss::NoRoute),
        "POST /v1 was never recorded against a.test"
    );
}

#[test]
fn test_two_wildcard_origins_are_told_apart_whatever_the_request_path() {
    // Wildcard recordings are keyed under the empty path, so the origin
    // question for them is asked there: two hosts recorded with no path are
    // two destinations on every path, and a request to one is never answered
    // from the other's recording because the requested path itself recorded
    // no origins.
    let fixture = "- when:\n    method: POST\n    origin: https://host-a.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from a\n- when:\n    method: POST\n    origin: https://host-b.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from b\n";
    let index = ReplayIndex::new(CassetteFile::parse(fixture, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for (host, body) in [("host-a.example", "from a"), ("host-b.example", "from b")] {
        let found = index
            .find(&post(&format!("https://{host}/v1"), &headers, "{}"))
            .unwrap_or_else(|miss| panic!("{host} is a route: {miss:?}"));
        assert_eq!(
            found.then.body.as_deref(),
            Some(body),
            "the wildcard recorded against {host} answers its own host"
        );
    }
}

#[test]
fn test_a_single_origin_route_can_be_held_to_its_host_on_request() {
    // A route recorded against one host is portable by default: it replays
    // wherever the cassette is, and a request to another host is served.
    // A host that uses replay to catch a wrong destination asks for the
    // opposite — every recorded origin held to the request's — and a
    // recording that kept no origin stays eligible either way.
    let fixture = "- when:\n    method: POST\n    path: /v1\n    origin: https://host-a.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from a\n- when:\n    method: POST\n    path: /anywhere\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: no origin recorded\n";
    let file = CassetteFile::parse(fixture, "openai").expect("the text parses");
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    let portable = ReplayIndex::new(file.clone());
    let found = portable
        .find(&post("https://host-b.example/v1", &headers, "{}"))
        .expect("portable by default: the other host is served the single-origin route");
    assert_eq!(found.then.body.as_deref(), Some("from a"));
    let strict = ReplayIndex::new(file).require_origin_match();
    assert_eq!(
        strict.find(&post("https://host-b.example/v1", &headers, "{}")),
        Err(Miss::NoRoute),
        "with the origin held, a host the recording never spoke to is no route"
    );
    let found = strict
        .find(&post("https://host-a.example/v1", &headers, "{}"))
        .expect("the recorded host is served under the same rule");
    assert_eq!(found.then.body.as_deref(), Some("from a"));
    let found = strict
        .find(&post("https://host-b.example/anywhere", &headers, "{}"))
        .expect("a recording that kept no origin still matches anywhere");
    assert_eq!(found.then.body.as_deref(), Some("no origin recorded"));
}

#[test]
fn test_a_strict_origin_holds_the_legacy_fallback_too() {
    // A legacy recording keyed on a path the live reader keeps a trailing
    // space on is reached through the legacy fallback, whose bucket a
    // single-origin rule leaves unbound. Strict mode binds that bucket too:
    // a request to the host the recording never spoke to is no route, while
    // the recorded host is still served.
    let fixture = "- when:\n    method: POST\n    path: \"https://host-a.example/v1 \"\n    origin: https://host-b.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from b\n";
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    let request = post("https://host-a.example/v1 ?x=1", &headers, "{}");
    let portable =
        ReplayIndex::new(CassetteFile::parse(fixture, "openai").expect("the text parses"));
    let found = portable
        .find(&request)
        .expect("portable by default: the legacy fallback serves the other host's recording");
    assert_eq!(found.then.body.as_deref(), Some("from b"));
    let strict = ReplayIndex::new(CassetteFile::parse(fixture, "openai").expect("the text parses"))
        .require_origin_match();
    assert_eq!(
        strict.find(&request),
        Err(Miss::NoRoute),
        "strict mode binds the legacy fallback: the other host's recording is no route"
    );
    let own = fixture.replace(
        "origin: https://host-b.example",
        "origin: https://host-a.example",
    );
    let strict_own =
        ReplayIndex::new(CassetteFile::parse(&own, "openai").expect("the text parses"))
            .require_origin_match();
    let found = strict_own
        .find(&request)
        .expect("the recorded host is served under the same rule, through the same fallback");
    assert_eq!(found.then.body.as_deref(), Some("from b"));
}

#[test]
fn test_an_explicit_body_complete_true_round_trips_as_written() {
    // `Some(true)` means what `None` means, and the recorder never writes
    // it — but a file that carries it keeps it through parsing and back, so
    // a hand-edited cassette is not rewritten behind its author's back.
    let fixture = "- when:\n    method: POST\n    path: /v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: whole\n    body_complete: true\n";
    let file = CassetteFile::parse(fixture, "openai").expect("the text parses");
    assert_eq!(file.interactions[0].then.body_complete, Some(true));
    let text = file.to_yaml().expect("the file writes back");
    assert!(
        text.contains("body_complete: true"),
        "an explicit true stays in the file as written: {text}"
    );
    let without = fixture.replace("    body_complete: true\n", "");
    let file = CassetteFile::parse(&without, "openai").expect("the text parses");
    assert_eq!(file.interactions[0].then.body_complete, None);
    assert!(
        !file
            .to_yaml()
            .expect("writes back")
            .contains("body_complete"),
        "and an absent field stays absent"
    );
}

#[test]
fn test_a_wildcard_from_a_third_host_does_not_answer_a_path_with_two_origins() {
    // A wildcard has no path of its own, but it does not slip past a path's
    // origin check by having none: on a path that recorded two hosts, a
    // wildcard from a third host is another destination's answer, even when
    // it comes first in the file.
    let fixture = "- when:\n    method: POST\n    origin: https://host-c.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: wildcard from c\n- when:\n    method: POST\n    path: /v1\n    origin: https://host-a.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from a\n- when:\n    method: POST\n    path: /v1\n    origin: https://host-b.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from b\n";
    let index = ReplayIndex::new(CassetteFile::parse(fixture, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for (host, body) in [("host-a.example", "from a"), ("host-b.example", "from b")] {
        let found = index
            .find(&post(&format!("https://{host}/v1"), &headers, "{}"))
            .unwrap_or_else(|miss| panic!("{host} is a route: {miss:?}"));
        assert_eq!(
            found.then.body.as_deref(),
            Some(body),
            "{host}'s own recording answers on the path it recorded, not the third host's wildcard"
        );
    }
}

#[test]
fn test_a_legacy_key_keeps_the_raw_spelling_of_a_url_that_needs_cleaning() {
    // The path reader reads a URL as a parser does — a tab in the scheme, a
    // space at either end, removed — so `ht\ttps://host-a.example/v1` routes
    // on `/v1` like any spelling of that URL. The key must not call such a
    // recording path-only, or it would be eligible for any host: it is the raw
    // spelling, up to the `?`, unfolded, so only a request spelled the very
    // same way matches it, as the previous engine's raw compare matched, and
    // one spelled cleanly for another host — or for the same one — does not.
    let fixture = "- when:\n    method: POST\n    path: \"ht\\ttps://host-a.example/v1\"\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: raw tab\n- when:\n    method: POST\n    path: \" https://host-b.example/v1\"\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: raw space\n";
    let index = ReplayIndex::new(CassetteFile::parse(fixture, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for (url, body) in [
        ("ht\ttps://host-a.example/v1", "raw tab"),
        (" https://host-b.example/v1", "raw space"),
    ] {
        let found = index
            .find(&post(url, &headers, "{}"))
            .unwrap_or_else(|miss| panic!("the identical raw spelling matches: {miss:?}"));
        assert_eq!(
            found.then.body.as_deref(),
            Some(body),
            "a request spelled the very same way finds its recording"
        );
    }
    for url in [
        "https://host-a.example/v1",
        "https://host-b.example/v1",
        "https://host-c.example/v1",
    ] {
        assert_eq!(
            index.find(&post(url, &headers, "{}")),
            Err(Miss::NoRoute),
            "a cleanly spelled request matches none of the raw keys: {url}"
        );
    }
}

#[test]
fn test_a_legacy_key_is_decided_on_the_pre_query_spelling() {
    // The key covers a URL only up to its `?`, so whether it must be kept raw
    // is decided on that same text. A space that lives only in the query is
    // not part of the key: a request whose host would fold must fold, or a
    // recording made for it — folded at index time — could never be equal.
    // A tab in the scheme is part of the key, and still keeps it raw.
    let folded = "- when:\n    method: POST\n    path: https://EXAMPLE.test/v1\n    query_param:\n    - name: x\n      value: '1 '\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: folded\n";
    let index = ReplayIndex::new(CassetteFile::parse(folded, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for host in ["EXAMPLE.test", "example.test"] {
        let url = format!("https://{host}/v1?x=1 ");
        let found = index
            .find(&post(&url, &headers, "{}"))
            .unwrap_or_else(|miss| {
                panic!("the identical request matches, host folded alike on both sides: {miss:?}")
            });
        assert_eq!(found.then.body.as_deref(), Some("folded"));
    }

    let raw = "- when:\n    method: POST\n    path: \"ht\\ttps://host-a.example/v1\"\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: raw\n";
    let index = ReplayIndex::new(CassetteFile::parse(raw, "openai").expect("the text parses"));
    let found = index
        .find(&post("ht\ttps://host-a.example/v1?x=1 ", &headers, "{}"))
        .expect("a tab in the scheme keeps the key raw, query or no query");
    assert_eq!(found.then.body.as_deref(), Some("raw"));
    assert_eq!(
        index.find(&post("https://host-a.example/v1?x=1 ", &headers, "{}")),
        Err(Miss::NoRoute),
        "and a cleanly spelled request still does not match it"
    );
}

#[test]
fn test_a_route_with_several_origins_serves_each_host_its_own_recording() {
    // A capture may speak to two hosts on one path with everything else
    // identical, and the carrier told them apart by the origin. Each
    // exchange's origin is recorded beside its path, and a route holding
    // more than one origin requires a recording's to equal the request's,
    // so each host is served its own response. A route with one origin asks
    // nothing and replays wherever the cassette is replayed, and a recording
    // that kept no origin stays eligible beside recorded ones.
    let two_hosts = "- when:\n    method: POST\n    path: /v1\n    origin: https://host-a.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from a\n- when:\n    method: POST\n    path: /v1\n    origin: https://host-b.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from b\n";
    let index =
        ReplayIndex::new(CassetteFile::parse(two_hosts, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for (url, body) in [
        ("https://host-a.example/v1", "from a"),
        ("https://host-b.example/v1", "from b"),
        ("HTTPS://HOST-A.EXAMPLE/v1", "from a"),
    ] {
        let found = index
            .find(&post(url, &headers, "{}"))
            .unwrap_or_else(|miss| panic!("{url} is a route: {miss:?}"));
        assert_eq!(
            found.then.body.as_deref(),
            Some(body),
            "each origin is served its own recording, whatever the case of its spelling"
        );
    }
    assert_eq!(
        index.find(&post("https://host-c.example/v1", &headers, "{}")),
        Err(Miss::NoRoute),
        "a host the route never recorded is no route"
    );

    let one_host = "- when:\n    method: POST\n    path: /single\n    origin: https://api.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: portable\n";
    let index = ReplayIndex::new(CassetteFile::parse(one_host, "openai").expect("the text parses"));
    let found = index
        .find(&post("https://cassette.local/single", &headers, "{}"))
        .expect("a route with one origin still replays wherever the cassette is replayed");
    assert_eq!(found.then.body.as_deref(), Some("portable"));

    let beside = "- when:\n    method: POST\n    path: /v1\n    origin: https://host-a.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from a\n- when:\n    method: POST\n    path: /v1\n    origin: https://host-b.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from b\n- when:\n    method: POST\n    path: /v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: kept no origin\n";
    let index = ReplayIndex::new(CassetteFile::parse(beside, "openai").expect("the text parses"));
    let found = index
        .find(&post("https://host-c.example/v1", &headers, "{}"))
        .expect("a recording that kept no origin stays eligible beside recorded ones");
    assert_eq!(found.then.body.as_deref(), Some("kept no origin"));
}

#[test]
fn test_a_recorded_origin_leaves_the_userinfo_out() {
    // The origin is a destination a cassette may keep; a userinfo is not.
    // One is left out when the origin is read, never recorded and never
    // scrubbed afterwards, so no file ever holds it.
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &post("https://user:opaque-value@Host.Example:8443/v1", &[], "{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"ok",
        )
        .expect("a text exchange records");
    let file = recorder.finish();
    assert_eq!(
        file.interactions[0].when.origin.as_deref(),
        Some("https://host.example:8443"),
        "the scheme, host, and port, folded, with the userinfo left out"
    );
    let yaml = file.to_yaml().expect("the cassette serializes");
    assert!(
        !yaml.contains("opaque-value") && !yaml.contains("user:"),
        "and nothing of the userinfo is in the text: {yaml}"
    );
}

#[test]
fn test_an_exact_route_stays_portable_beside_a_wildcard_recorded_against_another_origin() {
    // Origins are told apart only where more than one was recorded on the
    // same route. A route that recorded one host is portable whatever a
    // wildcard beside it recorded: the two never shared a route, so the
    // wildcard's origin must not make the exact route origin-bound and turn
    // a request from a third host into no route.
    let fixture = "- when:\n    method: POST\n    path: /single\n    origin: https://host-a.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: portable\n- when:\n    method: POST\n    origin: https://host-b.example\n    header:\n    - name: content-type\n      value: application/json\n    body: other\n  then:\n    status: 200\n    body: wildcard\n";
    let index = ReplayIndex::new(CassetteFile::parse(fixture, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    let found = index
        .find(&post("https://cassette.local/single", &headers, "{}"))
        .expect("a single-origin exact route is portable beside a wildcard from another host");
    assert_eq!(found.then.body.as_deref(), Some("portable"));
    let found = index
        .find(&post("https://cassette.local/other", &headers, "other"))
        .expect("the wildcard itself still serves its own body");
    assert_eq!(found.then.body.as_deref(), Some("wildcard"));
}

#[test]
fn test_a_backslash_in_a_password_never_reaches_a_recorded_origin() {
    // For a scheme a parser reads literally, a backslash is an ordinary byte:
    // part of a password, not the end of the authority. Cutting the authority
    // there would leave `user:pw` with no `@` to strip at, and a password
    // prefix would be recorded as the origin. The authority runs on to the
    // slash instead and the userinfo goes at its `@`, as for any spelling.
    // For a special scheme the backslash does end the authority, and what is
    // left is no destination a carrier could reach — a host with a port that
    // is not a number — so nothing of it is recorded at all.
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &post("foo://user:opaque-value\\ss@host.example/v1", &[], "{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"literal scheme",
        )
        .expect("a text exchange records");
    recorder
        .record(
            &post("https://user:opaque-value\\ss@host.example/v1", &[], "{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"special scheme",
        )
        .expect("a text exchange records");
    let file = recorder.finish();
    assert_eq!(
        file.interactions[0].when.origin.as_deref(),
        Some("foo://host.example"),
        "the authority runs past the backslash and the userinfo is cut at its @"
    );
    assert_eq!(
        file.interactions[1].when.origin, None,
        "a host with a port that is not a number is no destination: no origin"
    );
    let yaml = file.to_yaml().expect("the cassette serializes");
    assert!(
        !yaml.contains("opaque-value") && !yaml.contains("user:"),
        "and nothing of either userinfo is in the text: {yaml}"
    );
}

#[test]
fn test_a_default_port_is_no_port_to_an_origin() {
    // A carrier treats `a.example:443` over `https` as `a.example`, so the
    // origin drops the scheme's default port and the recorded and requested
    // keys agree for one destination. Any other port stays and keeps the
    // destination apart, a scheme with no registered default keeps every
    // port, and a bracketed IPv6 literal keeps its own colons.
    let recorder = Recorder::new("openai");
    let mut expected = Vec::new();
    for (url, origin) in [
        ("https://a.example:443/v1", Some("https://a.example")),
        ("http://a.example:80/v1", Some("http://a.example")),
        ("ftp://a.example:21/v1", Some("ftp://a.example")),
        ("https://a.example:8443/v1", Some("https://a.example:8443")),
        ("https://a.example/v1", Some("https://a.example")),
        ("foo://a.example:443/v1", Some("foo://a.example:443")),
        ("https://[::1]:443/v1", Some("https://[::1]")),
        ("https://[::1]:8443/v1", Some("https://[::1]:8443")),
        ("/v1", None),
    ] {
        recorder
            .record(
                &post(url, &[], "{}"),
                200,
                &[Header::new("content-type", "text/event-stream")],
                b"ok",
            )
            .expect("a text exchange records");
        expected.push(origin.map(str::to_string));
    }
    let file = recorder.finish();
    let recorded: Vec<Option<String>> = file
        .interactions
        .iter()
        .map(|interaction| interaction.when.origin.clone())
        .collect();
    assert_eq!(recorded, expected, "each spelling's origin, in order");

    let two_hosts = "- when:\n    method: POST\n    path: /v1\n    origin: https://a.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from a\n- when:\n    method: POST\n    path: /v1\n    origin: https://b.example\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: from b\n";
    let index =
        ReplayIndex::new(CassetteFile::parse(two_hosts, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    let found = index
        .find(&post("https://a.example:443/v1", &headers, "{}"))
        .expect("the default-port spelling is the recorded destination");
    assert_eq!(found.then.body.as_deref(), Some("from a"));
    assert_eq!(
        index.find(&post("https://a.example:8443/v1", &headers, "{}")),
        Err(Miss::NoRoute),
        "another port is another destination"
    );
}

#[test]
fn test_a_legacy_recording_spelled_exactly_as_the_request_wins_over_a_case_folded_twin() {
    // Legacy keys fold scheme and host so a request spelled in another case
    // still finds its host's recording. Two recordings that differed only in
    // case therefore key alike, and file order would serve the first to both.
    // The recording whose saved spelling equals the request's byte for byte
    // goes first — the one the previous engine's literal lookup would have
    // served — and the folded twin is the fallback.
    let fixture = "- when:\n    method: POST\n    path: HTTPS://Host.example/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: upper\n- when:\n    method: POST\n    path: https://host.example/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: lower\n";
    let index = ReplayIndex::new(CassetteFile::parse(fixture, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    for (url, body) in [
        ("https://host.example/v1", "lower"),
        ("HTTPS://HOST.EXAMPLE/v1", "upper"),
    ] {
        let found = index
            .find(&post(url, &headers, "{}"))
            .unwrap_or_else(|miss| panic!("{url} is a route: {miss:?}"));
        assert_eq!(
            found.then.body.as_deref(),
            Some(body),
            "each case spelling is served its own recording"
        );
    }
}

#[test]
fn test_a_portable_recording_serves_when_the_exact_legacy_recording_cannot_answer() {
    // Precedence is decided when a candidate is known to answer, not when its
    // key matches. A legacy recording for one body on the exact URL must not
    // remove a path-only recording for another body before anyone has looked
    // at the body: the legacy candidate goes first and, when it cannot answer,
    // replay falls through to the portable one instead of reporting a miss.
    let fixture = "- when:\n    method: POST\n    path: https://example.test/v1\n    header:\n    - name: content-type\n      value: application/json\n    body: other\n  then:\n    status: 200\n    body: legacy\n- when:\n    method: POST\n    path: /v1\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: portable\n";
    let index = ReplayIndex::new(CassetteFile::parse(fixture, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    let found = index
        .find(&post("https://example.test/v1", &headers, "other"))
        .expect("the exact legacy recording answers its own request first");
    assert_eq!(found.then.body.as_deref(), Some("legacy"));
    let found = index
        .find(&post("https://example.test/v1", &headers, "{}"))
        .expect("a request the legacy recording cannot answer falls through to the portable one");
    assert_eq!(found.then.body.as_deref(), Some("portable"));
    assert_eq!(
        index.find(&post(
            "https://example.test/v1",
            &headers,
            r#"{"other":true}"#
        )),
        Err(Miss::BodyMismatch { candidates: 2 }),
        "and a body neither can answer is a mismatch naming both"
    );
}

#[test]
fn test_a_stored_path_beginning_with_two_slashes_is_keyed_as_saved() {
    // A live URL whose path begins with `//` reads as that path — the
    // authority ends at the first slash, and the rest is the path, two
    // slashes and all. Stored, it is a routing key, not a URL: re-reading it
    // as a scheme-less authority would re-key it under another route, so the
    // identical request would miss while a request to the shorter path would
    // be served the wrong recording.
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &post("https://host//v1/messages", &[], "{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"doubled",
        )
        .expect("a text exchange records");
    let file = recorder.finish();
    assert_eq!(
        file.interactions[0].when.path.as_deref(),
        Some("//v1/messages"),
        "the stored path keeps its two slashes"
    );
    let index = ReplayIndex::new(file);
    let headers = [("authorization", "any")];
    let found = index
        .find(&post("https://host//v1/messages", &headers, "{}"))
        .expect("the identical request routes on the key it was saved under");
    assert_eq!(found.then.body.as_deref(), Some("doubled"));
    assert_eq!(
        index.find(&post("https://host/messages", &headers, "{}")),
        Err(Miss::NoRoute),
        "and the shorter path it would have been re-keyed to is no route"
    );
}

#[test]
fn test_a_legacy_recording_with_a_trailing_space_in_its_path_still_replays_its_request() {
    // The legacy key is the saved URL up to the `?`, cleaned on that
    // boundary; the route must be read on the same boundary. A space at the
    // end of the path is trailing when the query is split off first, and
    // trimmed — but interior when the whole URL is cleaned, which keyed the
    // identical request under another route and hid the legacy exchange
    // before its key or query was ever compared.
    let recorded = "- when:\n    method: POST\n    path: \"https://host.example/v1 \"\n    header:\n    - name: content-type\n      value: application/json\n    body: '{}'\n  then:\n    status: 200\n    body: spaced\n";
    let index = ReplayIndex::new(CassetteFile::parse(recorded, "openai").expect("the text parses"));
    let headers = [
        ("authorization", "any"),
        ("content-type", "application/json"),
    ];
    let found = index
        .find(&post("https://host.example/v1 ?x=1", &headers, "{}"))
        .expect("the identical request, space and query included, is a route");
    assert_eq!(found.then.body.as_deref(), Some("spaced"));
    assert_eq!(
        index.find(&post("https://host.example/v1?x=1", &headers, "{}")),
        Err(Miss::NoRoute),
        "while the request without the space is a different key, as it was for that recorder"
    );
}

#[test]
fn test_a_space_before_the_query_stays_in_a_new_recordings_path() {
    // A byte the carrier keeps, the path keeps: a space just before the `?`
    // is interior to the URL the carrier acted on, so a new recording's
    // route holds it and a request without it is another route. Only a
    // legacy recording, whose key the previous recorder wrote up to the `?`,
    // is read on that boundary — the two readers want opposite things, and
    // the legacy one no longer decides for the live one.
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &post("https://host/v1 ?x=1", &[], "{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"spaced",
        )
        .expect("a text exchange records");
    let file = recorder.finish();
    assert_eq!(
        file.interactions[0].when.path.as_deref(),
        Some("/v1 "),
        "the recorded path keeps the space the carrier saw"
    );
    let index = ReplayIndex::new(file);
    let headers = [("authorization", "any")];
    let found = index
        .find(&post("https://host/v1 ?x=1", &headers, "{}"))
        .expect("the identical request, space and query included, is a route");
    assert_eq!(found.then.body.as_deref(), Some("spaced"));
    assert_eq!(
        index.find(&post("https://host/v1?x=1", &headers, "{}")),
        Err(Miss::NoRoute),
        "and the request without the space is another route, not served the first one's response"
    );
}

#[test]
fn test_a_space_before_the_query_does_not_reach_a_clean_recordings_route() {
    // The mirror of the pin above. Read on the legacy boundary, a spaced
    // request's path is the clean route's — and a portable recording of
    // that route is another route, not a fallback for this one. Only a
    // legacy recording is reached through the legacy boundary.
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &post("https://host/v1?x=1", &[], "{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"clean",
        )
        .expect("a text exchange records");
    let index = ReplayIndex::new(recorder.finish());
    let headers = [("authorization", "any")];
    assert_eq!(
        index.find(&post("https://host/v1 ?x=1", &headers, "{}")),
        Err(Miss::NoRoute),
        "the spaced request is not served the clean route's response"
    );
}

/// A bare-sequence rendering of `interactions`, for building an index
/// without touching the disk.
///
/// The committed fixtures' own framing, so what is parsed here is what a
/// fixture would be.
fn index_interactions_yaml(interactions: &[Interaction]) -> String {
    serde_yaml::to_string(interactions).expect("interactions serialize")
}
