//! Pins for the cassette transports: `ReplayTransport`, `RecordingTransport`,
//! and `Cassette::from_env` (`loopctl::cassette`, feature `cassette`).
//!
//! Replay is the outbound-drift guard as a transport — a committed cassette
//! serves a real `OpenAiClient` and a two-turn `BareLoop` run offline, and a
//! drifted request fails the exchange by name. Recording wraps a carrier and
//! keeps what the scrub policy allows: the same bytes replay, twice-recorded
//! sessions are byte-identical, a body dropped early records what was read,
//! and no credential reaches the file. The `openai` pins need the `openai`
//! feature. The `LOOPCTL_CASSETTE` switch pins set the variable only in
//! child processes, so this process's environment stays read-only and no
//! test's read can overlap another's write.
//!
//! Run: `cargo test --features cassette,openai --test cassette_transport`

#![cfg(feature = "cassette")]
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing
)]

#[path = "common/scripted_transport.rs"]
#[allow(dead_code)]
mod scripted_transport;

use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use loopctl::api::error::ApiError;
use loopctl::cassette::scrub::CASSETTE_KEY;
use loopctl::cassette::{
    CassetteError, CassetteFile, Recorder, RecordingTransport, ReplayPolicy, ReplayTransport,
    scan_for_secrets,
};
use loopctl::transport::{
    BodyStream, BoxSendFuture, Chunk, Header, HttpTransport, Method, TransportRequest,
    TransportResponse,
};
use scripted_transport::{Body, Scripted, ScriptedTransport};

/// The crate root, for the committed cassettes the `openai` pins replay.
///
/// Resolved from the manifest dir, so the pins find the fixtures wherever
/// cargo launches the binary.
#[cfg(feature = "openai")]
fn root() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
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

/// The request every recording and replay below is built around: an
/// OpenAI-style chat completion with a credential in both the header and
/// the query, so the scrub has something to do.
///
/// Sent as a client that holds the real key would send it; the replay side
/// sends [`replay_request`] instead.
fn chat_request(body: &str) -> TransportRequest {
    post(
        "https://api.openai.com/v1/chat/completions?key=AIzaRealKey0123456789&alt=sse",
        &[
            ("authorization", "Bearer sk-RealKey0123456789"),
            ("content-type", "application/json"),
            ("accept", "*/*"),
            ("x-request-id", "abc"),
        ],
        body,
    )
}

/// The same request as a replay client sends it: configured with the
/// scrubber's dummy, so the query and the header carry what the cassette
/// recorded, and the contract header is present.
///
/// Pointed at another host on purpose: the cassette routes on the path, never
/// on where the recording was made.
fn replay_request(body: &str) -> TransportRequest {
    post(
        "https://replay.invalid/v1/chat/completions?alt=sse&key=cassette-key",
        &[
            ("authorization", "Bearer anything"),
            ("content-type", "application/json"),
            ("accept", "*/*"),
        ],
        body,
    )
}

/// A carrier whose body yields `chunks` and then fails, the way a connection
/// drops mid-stream.
///
/// The status and headers say the exchange succeeded; only the body knows
/// otherwise.
#[derive(Debug)]
struct FailingCarrier {
    /// The chunks that arrive before the failure.
    ///
    /// One is enough for the pin: the client reads it, then the carrier fails.
    chunks: Vec<Vec<u8>>,
}

impl HttpTransport for FailingCarrier {
    fn send(
        &self,
        _request: TransportRequest,
    ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
        let mut items: Vec<Result<Chunk, ApiError>> =
            self.chunks.iter().map(|chunk| Ok(chunk.clone())).collect();
        items.push(Err(ApiError::http("the carrier failed mid-body")));
        let body: BodyStream = Box::pin(futures::stream::iter(items));
        Box::pin(async move {
            Ok(TransportResponse {
                status: 200,
                headers: vec![Header::new("content-type", "text/event-stream")],
                body,
            })
        })
    }

    fn name(&self) -> &'static str {
        "failing"
    }
}

/// A carrier whose body is the given chunks and one failure, the failure
/// first or last as `error_first` says.
///
/// Both orders of a cap overflow against a carrier error are one lost
/// exchange each, so a pin needs a carrier that can produce either.
#[derive(Debug)]
struct ItemsCarrier {
    /// The chunks that arrive, besides the failure.
    chunks: Vec<Vec<u8>>,

    /// Whether the failure comes before the chunks rather than after them.
    error_first: bool,
}

impl HttpTransport for ItemsCarrier {
    fn send(
        &self,
        _request: TransportRequest,
    ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
        let failure = Err(ApiError::http("the carrier failed mid-body"));
        let mut items: Vec<Result<Chunk, ApiError>> =
            self.chunks.iter().map(|chunk| Ok(chunk.clone())).collect();
        if self.error_first {
            items.insert(0, failure);
        } else {
            items.push(failure);
        }
        let body: BodyStream = Box::pin(futures::stream::iter(items));
        Box::pin(async move {
            Ok(TransportResponse {
                status: 200,
                headers: vec![Header::new("content-type", "text/event-stream")],
                body,
            })
        })
    }

    fn name(&self) -> &'static str {
        "items"
    }
}

/// A carrier that answers only once its gate lets a send through.
///
/// Holds a response back so a test can drop the transport while a send is
/// still pending, then let the send resolve; one `notify_one` per send it
/// should answer.
#[derive(Debug)]
struct GatedCarrier {
    /// Opened by the test, one permit per send it lets through.
    gate: Arc<tokio::sync::Notify>,
}

impl HttpTransport for GatedCarrier {
    fn send(
        &self,
        _request: TransportRequest,
    ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
        let gate = Arc::clone(&self.gate);
        Box::pin(async move {
            gate.notified().await;
            let body: BodyStream = Box::pin(futures::stream::iter(vec![Ok::<Chunk, ApiError>(
                b"data: [DONE]\n\n".to_vec(),
            )]));
            Ok(TransportResponse {
                status: 200,
                headers: vec![Header::new("content-type", "text/event-stream")],
                body,
            })
        })
    }

    fn name(&self) -> &'static str {
        "gated"
    }
}

/// A three-chunk SSE answer, as a streaming provider delivers one.
///
/// Carries a generated id in every chunk, so a recording that renames ids is
/// seen to do so.
fn sse_chunks() -> Vec<Vec<u8>> {
    [
        "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
        "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}]}\n\n",
        "data: [DONE]\n\n",
    ]
    .iter()
    .map(|chunk| chunk.as_bytes().to_vec())
    .collect()
}

/// A scripted carrier answering `chunks` as an SSE body with `content-type`
/// and a request id the recorder must drop.
///
/// One answer per carrier: every pin builds its own, so the pins cannot
/// consume each other's scripted exchanges.
fn sse_carrier(chunks: Vec<Vec<u8>>) -> Arc<dyn HttpTransport> {
    let scripted: Arc<ScriptedTransport> = ScriptedTransport::shared(vec![Scripted {
        status: 200,
        headers: vec![
            Header::new("content-type", "text/event-stream"),
            Header::new("x-request-id", "abc"),
        ],
        body: Body::Chunks(chunks),
    }]);
    scripted
}

/// The error a replay must answer with, or a panic naming what was served
/// instead — `TransportResponse` has no `Debug`, so `expect_err` cannot.
///
/// Every miss in this file goes through here, so a served request is always
/// reported as the surprise it is.
fn expect_miss(
    result: Result<TransportResponse, loopctl::api::error::ApiError>,
    what: &str,
) -> loopctl::api::error::ApiError {
    match result {
        Err(error) => error,
        Ok(_) => panic!("{what}: the request was served"),
    }
}

async fn read_body(response: &mut TransportResponse) -> Vec<u8> {
    let mut bytes = Vec::new();
    while let Some(chunk) = response.body.next().await {
        bytes.extend_from_slice(&chunk.expect("a chunk reads"));
    }
    bytes
}

/// A scratch cassette root with its `openai` directory in place.
///
/// The directory is what a written file names its provider by, so the pins
/// write under it exactly as a host would.
fn scratch() -> tempfile::TempDir {
    let directory = tempfile::tempdir().expect("a scratch directory writes");
    std::fs::create_dir_all(directory.path().join("openai"))
        .expect("the provider directory creates");
    directory
}

#[tokio::test]
async fn test_record_then_replay_serves_identical_status_headers_and_bytes() {
    let directory = scratch();
    let path = directory.path().join("openai").join("sse.yaml");
    let chunks = sse_chunks();
    let inner = sse_carrier(sse_chunks());
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(Arc::clone(&inner), Arc::clone(&recorder));
    let mut first = recording
        .send(chat_request(r#"{"model":"m","messages":[]}"#))
        .await
        .expect("the inner carrier answers");
    let recorded_bytes = read_body(&mut first).await;
    assert_eq!(
        recorded_bytes,
        chunks.concat(),
        "the caller reads the inner carrier's bytes unchanged while they are teed"
    );
    recorder.write(&path).expect("a clean cassette writes");

    let file = CassetteFile::read(&path).expect("the cassette reads back");
    assert_eq!(
        file.interactions[0].then.body_complete, None,
        "a body read to its end carries no marker: the field is absent, as in every cassette that predates it"
    );
    let replay = ReplayTransport::from_path(&path).expect("the cassette reads back");
    let mut second = replay
        .send(replay_request(r#"{"model":"m","messages":[]}"#))
        .await
        .expect("the same request replays from another host: the path routes, not the host");
    assert_eq!(second.status, first.status, "status is served as recorded");
    assert_eq!(
        second.header("content-type"),
        first.header("content-type"),
        "the load-bearing header is served as recorded"
    );
    assert_eq!(
        second.header("x-request-id"),
        None,
        "and the request id is not: the response allowlist is what a cassette keeps"
    );
    let replayed_bytes = read_body(&mut second).await;
    assert_eq!(
        String::from_utf8_lossy(&replayed_bytes).replace("chatcmpl-cassette_1", "chatcmpl-1"),
        String::from_utf8_lossy(&recorded_bytes),
        "the three chunks replay byte for byte, the generated id a placeholder as in any recording"
    );
    assert_eq!(replay.name(), "cassette-replay");
    assert_eq!(
        replay.cassette_name(),
        "openai/sse",
        "named by directory and stem"
    );
}

#[tokio::test]
async fn test_replay_miss_names_the_request_and_the_kind() {
    let directory = scratch();
    let path = directory.path().join("openai").join("miss.yaml");
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &chat_request(r#"{"model":"m","messages":[]}"#),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"data: [DONE]\n\n",
        )
        .expect("a text exchange records");
    recorder.write(&path).expect("a clean cassette writes");
    let replay = ReplayTransport::from_path(&path).expect("the cassette reads back");

    let drifted = expect_miss(
        replay
            .send(replay_request(r#"{"model":"m","messages":[ ]}"#))
            .await,
        "one changed body byte misses",
    );
    let loopctl::api::error::ApiError::Config(message) = &drifted else {
        panic!("a miss is a configuration error, got {drifted:?}");
    };
    for needle in [
        "cassette miss",
        "body mismatch",
        "POST /v1/chat/completions",
        "alt=…&key=…",
        "[openai/miss]",
    ] {
        assert!(
            message.contains(needle),
            "the miss names {needle:?}: {message}"
        );
    }
    assert!(
        !message.contains("AIzaRealKey") && !message.contains("alt=sse"),
        "the query is spelled by its names, every value elided: {message}"
    );

    let real_key = expect_miss(
        replay.send(chat_request("{}")).await,
        "a request carrying the real key misses: the recording holds the scrub dummy",
    );
    let text = real_key.to_string();
    assert!(
        text.contains("query mismatch") && text.contains("key=…") && !text.contains("AIzaRealKey"),
        "whichever way a request misses, no query value reaches the message: {text}"
    );

    let directory = scratch();
    let path = directory.path().join("openai").join("token.yaml");
    let tokens = "alt=sse&access_token=ya29.real-secret-0123456789&sig=abc-real";
    let oauth = |body: &str| {
        post(
            &format!("https://api.openai.com/v1/chat/completions?{tokens}"),
            &[
                ("authorization", "Bearer anything"),
                ("content-type", "application/json"),
                ("accept", "*/*"),
            ],
            body,
        )
    };
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(sse_carrier(sse_chunks()), Arc::clone(&recorder));
    let mut recorded = recording
        .send(oauth("{}"))
        .await
        .expect("the inner carrier answers");
    read_body(&mut recorded).await;
    recorder.write(&path).expect("a clean cassette writes");
    let file = std::fs::read_to_string(&path).expect("the cassette reads");
    assert!(
        file.contains("value: cassette-key")
            && !file.contains("ya29.real")
            && !file.contains("abc-real"),
        "every sensitive query name — access_token and sig included — is scrubbed in the recording: {file}"
    );
    let token_replay = ReplayTransport::from_path(&path).expect("the cassette reads back");
    let drifted = expect_miss(
        token_replay
            .send(oauth(r#"{"model":"m","messages":[ ]}"#))
            .await,
        "the real tokens are no route",
    );
    let text = drifted.to_string();
    assert!(
        text.contains("access_token=…") && text.contains("sig=…") && !text.contains("ya29.real"),
        "and the miss message spells their names and elides their values: {text}"
    );

    let elsewhere = expect_miss(
        replay
            .send(post(
                "https://api.openai.com/v1/other?alt=sse",
                &[
                    ("authorization", "any"),
                    ("content-type", "application/json"),
                ],
                "{}",
            ))
            .await,
        "another path is no route",
    );
    assert!(elsewhere.to_string().contains("no route"), "{elsewhere}");

    let no_credential_header = expect_miss(
        replay
            .send(post(
                "https://replay.invalid/v1/chat/completions?alt=sse&key=cassette-key",
                &[("content-type", "application/json")],
                "{}",
            ))
            .await,
        "a missing contract header names itself",
    );
    let text = no_credential_header.to_string();
    assert!(
        text.contains("header missing") && text.contains("authorization"),
        "the contract header is asserted by presence, and its absence by name: {text}"
    );

    let other_content_type = expect_miss(
        replay
            .send(post(
                "https://replay.invalid/v1/chat/completions?alt=sse&key=cassette-key",
                &[
                    ("authorization", "Bearer anything"),
                    ("content-type", "text/plain"),
                    ("accept", "*/*"),
                ],
                r#"{"model":"m","messages":[]}"#,
            ))
            .await,
        "a recorded allowlist header built differently misses",
    );
    let text = other_content_type.to_string();
    assert!(
        text.contains("header mismatch")
            && text.contains("content-type")
            && !text.contains("body mismatch"),
        "a header drift is named for the header, not for the body: {text}"
    );
}

#[tokio::test]
async fn test_recorded_file_carries_no_credentials() {
    let directory = scratch();
    let path = directory.path().join("openai").join("credentials.yaml");
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(sse_carrier(sse_chunks()), Arc::clone(&recorder));
    let mut response = recording
        .send(chat_request("{}"))
        .await
        .expect("the inner carrier answers");
    read_body(&mut response).await;
    recorder.write(&path).expect("a clean cassette writes");

    let text = std::fs::read_to_string(&path).expect("the cassette reads");
    assert!(
        !text.contains("authorization") && !text.contains("x-api-key"),
        "no credential header name reaches the file: {text}"
    );
    assert!(
        !text.contains("AIzaRealKey") && !text.contains("sk-RealKey"),
        "and no credential value does: {text}"
    );
    assert!(
        text.contains(&format!("value: {CASSETTE_KEY}")),
        "the query credential is replaced by the replay dummy: {text}"
    );
    assert!(
        scan_for_secrets(&text).is_empty(),
        "the scanner finds nothing: {text}"
    );
}

#[tokio::test]
async fn test_recording_twice_yields_identical_yaml() {
    let directory = scratch();
    let paths = [
        directory.path().join("openai").join("first.yaml"),
        directory.path().join("openai").join("second.yaml"),
    ];
    for path in &paths {
        let inner = sse_carrier(vec![
            br#"data: {"id":"msg_real0123456789","choices":[{"delta":{"content":"hi"}}]}"#.to_vec(),
            b"data: [DONE]\n\n".to_vec(),
        ]);
        let recorder = Arc::new(Recorder::new("openai"));
        let recording = RecordingTransport::new(inner, Arc::clone(&recorder));
        let mut response = recording
            .send(chat_request("{}"))
            .await
            .expect("the inner carrier answers");
        read_body(&mut response).await;
        recorder.write(path).expect("a clean cassette writes");
    }
    let first = std::fs::read_to_string(&paths[0]).expect("the first cassette reads");
    let second = std::fs::read_to_string(&paths[1]).expect("the second cassette reads");
    assert_eq!(
        first, second,
        "two recordings of one exchange are byte-identical: no timestamp, no raw id"
    );
    assert!(
        first.contains("msg_cassette_1"),
        "the generated id is a placeholder in both: {first}"
    );
}

#[tokio::test]
async fn test_recording_completes_when_the_caller_drops_the_body_early() {
    let directory = scratch();
    let path = directory.path().join("openai").join("early.yaml");
    let chunks = sse_chunks();
    tokio::time::timeout(Duration::from_secs(5), async {
        let inner = sse_carrier(sse_chunks());
        let recorder = Arc::new(Recorder::new("openai"));
        {
            let recording = RecordingTransport::new(inner, Arc::clone(&recorder));
            let mut response = recording
                .send(chat_request("{}"))
                .await
                .expect("the inner carrier answers");
            let first = response
                .body
                .next()
                .await
                .expect("a first chunk arrives")
                .expect("it reads");
            assert_eq!(first, chunks[0]);
            drop(response);
        }
        let file = recorder.finish();
        assert_eq!(
            file.interactions.len(),
            1,
            "the dropped body recorded what was read, with nothing waiting on a stream nobody polls"
        );
        let expected = String::from_utf8(chunks[0].clone())
            .expect("utf8")
            .replace("chatcmpl-1", "chatcmpl-cassette_1");
        assert_eq!(
            file.interactions[0].then.body.as_deref(),
            Some(expected.as_str()),
            "exactly the one chunk the caller read, its generated id placeholdered like any recording"
        );
        assert_eq!(file.interactions[0].then.status, Some(200));
        assert_eq!(
            file.interactions[0].then.body_complete,
            Some(false),
            "and the recording says the body was not read to its end, so the prefix never passes for the whole"
        );
    })
    .await
    .expect("recording a dropped body does not hang");

    {
        let inner = sse_carrier(sse_chunks());
        let recording = RecordingTransport::to_file(inner, &path);
        let mut response = recording
            .send(chat_request("{}"))
            .await
            .expect("the inner carrier answers");
        let _ = response
            .body
            .next()
            .await
            .expect("a first chunk arrives")
            .expect("it reads");
        drop(response);
    }
    let text = std::fs::read_to_string(&path).expect("dropping the transport wrote the cassette");
    assert!(
        text.contains("chatcmpl-cassette_1\"") && text.split("data:").count() == 2,
        "one chunk of the body is on disk: {text}"
    );
    assert!(
        text.contains("body_complete: false"),
        "and the marker is on disk with it: {text}"
    );
    let replay = ReplayTransport::from_path(&path).expect("the cassette reads back");
    let mut response = replay
        .send(replay_request("{}"))
        .await
        .expect("replay serves the recording as it is: the marker is for the reader of the file");
    assert_eq!(response.status, 200);
    let expected = String::from_utf8(chunks[0].clone())
        .expect("utf8")
        .replace("chatcmpl-1", "chatcmpl-cassette_1");
    assert_eq!(
        read_body(&mut response).await,
        expected.as_bytes(),
        "the prefix as the caller read it, scrubbed like any recording"
    );
}

#[tokio::test]
async fn test_a_body_that_outlives_the_transport_is_still_in_the_cassette() {
    let directory = scratch();
    let path = directory.path().join("openai").join("late_body.yaml");
    let chunks = sse_chunks();
    let mut response = {
        let inner = sse_carrier(sse_chunks());
        let recording = RecordingTransport::to_file(inner, &path);
        recording
            .send(chat_request("{}"))
            .await
            .expect("the inner carrier answers")
    };
    assert!(
        !path.exists(),
        "the transport is gone with the body still unread: nothing is written yet"
    );
    let read = read_body(&mut response).await;
    drop(response);
    let file = loopctl::cassette::CassetteFile::read(&path)
        .expect("the body's drop, the last holder, wrote the cassette");
    assert_eq!(
        file.interactions.len(),
        1,
        "the exchange reached the file after the transport was gone"
    );
    let expected = String::from_utf8(chunks.concat())
        .expect("utf8")
        .replace("chatcmpl-1", "chatcmpl-cassette_1");
    assert_eq!(
        file.interactions[0].then.body.as_deref(),
        Some(expected.as_str()),
        "recorded whole, since the body was read to its end"
    );
    assert_eq!(read, chunks.concat());
}

#[tokio::test]
async fn test_a_carrier_failure_mid_body_is_not_a_recording() {
    let directory = scratch();
    let path = directory.path().join("openai").join("failed_body.yaml");
    let recorder = Arc::new(Recorder::new("openai"));
    {
        let failing: Arc<dyn HttpTransport> = Arc::new(FailingCarrier {
            chunks: sse_chunks()[..1].to_vec(),
        });
        let recording = RecordingTransport::new(Arc::clone(&failing), Arc::clone(&recorder));
        let mut response = recording
            .send(chat_request("{}"))
            .await
            .expect("the carrier answers its head");
        let mut events = Vec::new();
        while let Some(item) = response.body.next().await {
            events.push(item.err().map(|_| "error").unwrap_or("chunk"));
        }
        assert_eq!(
            events,
            ["chunk", "error"],
            "the client sees the one good chunk, then the failure"
        );
    }
    assert!(
        recorder.finish().interactions.is_empty(),
        "a body the carrier failed to finish is not a recording of what the provider returned"
    );

    let written = {
        let failing: Arc<dyn HttpTransport> = Arc::new(FailingCarrier {
            chunks: sse_chunks()[..1].to_vec(),
        });
        let recording = RecordingTransport::to_file(failing, &path);
        let mut response = recording
            .send(chat_request("{}"))
            .await
            .expect("the carrier answers its head");
        while let Some(_item) = response.body.next().await {}
        drop(response);
        recording
    };
    drop(written);
    assert!(
        !path.exists(),
        "nothing was recorded, so nothing was written"
    );
}

#[tokio::test]
async fn test_a_carrier_failure_mid_body_leaves_the_capture_incomplete_so_nothing_is_published() {
    // The live reader sees the carrier's error and can stop. A publisher
    // holding only the recorder — the drop-time write, or a host through the
    // handle — could not tell that history from a clean one, and would publish
    // the rest as the whole session, or, with nothing else captured, take the
    // no-capture branch and leave the earlier cassette to replay as this
    // run's. The failure is counted like a binary refusal, so a write refuses
    // the capture and the drop-time write retires the earlier cassette.
    let directory = scratch();
    let path = directory.path().join("openai").join("incomplete.yaml");
    let earlier = Recorder::new("openai");
    earlier
        .record(
            &chat_request("{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"the earlier run",
        )
        .expect("a text exchange records");
    earlier.write(&path).expect("the earlier cassette writes");

    let recorder = Arc::new(Recorder::new("openai"));
    {
        let failing: Arc<dyn HttpTransport> = Arc::new(FailingCarrier {
            chunks: sse_chunks()[..1].to_vec(),
        });
        let recording = RecordingTransport::new(Arc::clone(&failing), Arc::clone(&recorder));
        let mut response = recording
            .send(chat_request("{}"))
            .await
            .expect("the carrier answers its head");
        while let Some(_item) = response.body.next().await {}
        drop(response);
    }
    assert_eq!(
        recorder.refusals(),
        1,
        "the lost exchange is counted, so the capture reads as incomplete"
    );
    assert!(
        matches!(
            recorder.write(&path),
            Err(loopctl::cassette::CassetteError::IncompleteCapture { refused: 1 })
        ),
        "a host publishing through the handle is refused, not handed a cassette missing the exchange"
    );
    assert!(
        path.exists(),
        "an explicit write never retires: the earlier cassette is the host's to deal with"
    );

    let recording = RecordingTransport::to_file(
        Arc::new(FailingCarrier {
            chunks: sse_chunks()[..1].to_vec(),
        }),
        &path,
    );
    let mut response = recording
        .send(chat_request("{}"))
        .await
        .expect("the carrier answers its head");
    while let Some(_item) = response.body.next().await {}
    drop(response);
    drop(recording);
    assert!(
        !path.exists(),
        "with nothing else captured the drop-time write still takes the publishing path: the capture is refused and the earlier cassette retired, not left to replay as this run's"
    );
}

#[tokio::test]
async fn test_a_failed_drop_time_write_never_retires_the_cassette_the_host_published() {
    // The handle is public: a host may publish through it while the session
    // records, and that write succeeded. When the drop-time write then fails —
    // here on a secret a later exchange carried — the file at the path is the
    // host's own publication, not a stale one, and is left in place. The
    // retirement runs under the recorder's turn as well, so a host write can
    // never land between a failed drop-time write and its removal.
    let directory = scratch();
    let path = directory.path().join("openai").join("ours.yaml");
    let inner: Arc<dyn HttpTransport> = ScriptedTransport::shared(vec![
        Scripted::status(
            200,
            vec![Header::new("content-type", "text/event-stream")],
            "clean",
        ),
        Scripted::status(
            200,
            vec![Header::new("content-type", "text/event-stream")],
            "the server echoed: Authorization: Bearer sk-abcdefghijklmnopqrstuvwxyz0123",
        ),
    ]);
    let recording = RecordingTransport::to_file(Arc::clone(&inner), &path);
    let mut first = recording
        .send(chat_request("{}"))
        .await
        .expect("the inner carrier answers");
    read_body(&mut first).await;
    drop(first);
    recording
        .recorder()
        .write(&path)
        .expect("the host publishes the clean exchange through the handle");
    let published = std::fs::read_to_string(&path).expect("the host's cassette reads");

    let mut second = recording
        .send(chat_request("{}"))
        .await
        .expect("the inner carrier answers again");
    read_body(&mut second).await;
    drop(second);
    drop(recording);
    assert_eq!(
        std::fs::read_to_string(&path).expect("the host's cassette still reads"),
        published,
        "a failed drop-time write retires only what the session did not publish itself"
    );
}

#[tokio::test]
async fn test_the_drop_time_write_refuses_a_cassette_that_carries_a_secret() {
    let directory = scratch();
    let path = directory.path().join("openai").join("leak.yaml");
    let inner: Arc<dyn HttpTransport> = ScriptedTransport::shared(vec![Scripted::status(
        200,
        vec![Header::new("content-type", "text/event-stream")],
        "the server echoed: Authorization: Bearer sk-abcdefghijklmnopqrstuvwxyz0123",
    )]);
    let recording = RecordingTransport::to_file(inner, &path);
    let mut response = recording
        .send(chat_request("{}"))
        .await
        .expect("the inner carrier answers");
    read_body(&mut response).await;
    drop(response);
    drop(recording);
    assert!(
        !path.exists(),
        "a refused write leaves nothing on disk, least of all the secret"
    );
    assert_eq!(
        staged_files_in(
            path.parent().expect("the cassette has a directory"),
            ".cassette-"
        ),
        0,
        "and no staging entry behind it"
    );
}

#[tokio::test]
async fn test_a_cancelled_send_releases_its_slot_so_completed_exchanges_publish() {
    let directory = scratch();
    let path = directory.path().join("openai").join("cancelled.yaml");
    let gate = Arc::new(tokio::sync::Notify::new());
    let carrier: Arc<dyn HttpTransport> = Arc::new(GatedCarrier {
        gate: Arc::clone(&gate),
    });
    let recording = RecordingTransport::to_file(Arc::clone(&carrier), &path);

    gate.notify_one();
    let mut first = recording
        .send(chat_request("{}"))
        .await
        .expect("the first send answers at once");
    read_body(&mut first).await;
    drop(first);

    let never_polled = recording.send(chat_request("{}"));
    drop(never_polled);
    drop(recording);
    let file = loopctl::cassette::CassetteFile::read(&path)
        .expect("a cancelled send released its slot, so the transport's drop published the completed exchange");
    assert_eq!(
        file.interactions.len(),
        1,
        "the exchange that completed is in the cassette; the cancelled one is nowhere"
    );
}

#[tokio::test]
async fn test_a_header_marked_sensitive_never_reaches_the_cassette() {
    let directory = scratch();
    let path = directory.path().join("openai").join("marked.yaml");
    let scripted: Arc<ScriptedTransport> = ScriptedTransport::shared(vec![Scripted {
        status: 200,
        headers: vec![loopctl::transport::Header::sensitive(
            "content-type",
            "text/event-stream",
        )],
        body: Body::Chunks(sse_chunks()),
    }]);
    let inner: Arc<dyn HttpTransport> = scripted;
    let recording = RecordingTransport::to_file(inner, &path);
    let mut request = chat_request("{}");
    request.headers[1].sensitive = true;
    let mut response = recording
        .send(request)
        .await
        .expect("the inner carrier answers");
    read_body(&mut response).await;
    drop(response);
    drop(recording);
    let file = std::fs::read_to_string(&path).expect("the cassette reads");
    assert!(
        !file.contains("name: content-type"),
        "a marked header on either side never reaches the file: {file}"
    );
}

#[tokio::test]
async fn test_a_send_pending_at_the_transport_drop_writes_nothing_until_it_resolves() {
    let directory = scratch();
    let path = directory.path().join("openai").join("pending.yaml");
    let gate = Arc::new(tokio::sync::Notify::new());
    let carrier: Arc<dyn HttpTransport> = Arc::new(GatedCarrier {
        gate: Arc::clone(&gate),
    });
    let recording = RecordingTransport::to_file(Arc::clone(&carrier), &path);

    gate.notify_one();
    let mut first = recording
        .send(chat_request("{}"))
        .await
        .expect("the first send answers at once");
    read_body(&mut first).await;
    drop(first);

    let mut pending = recording.send(chat_request("{}"));
    assert!(
        futures::poll!(&mut pending).is_pending(),
        "the second send is pending on the gate"
    );
    drop(recording);
    assert!(
        !path.exists(),
        "the transport is gone with a send pending: nothing is written, and nothing will be until the send resolves"
    );

    gate.notify_one();
    let mut second = pending
        .await
        .expect("the pending send resolves after the transport is gone");
    read_body(&mut second).await;
    drop(second);
    let file = loopctl::cassette::CassetteFile::read(&path)
        .expect("the last body's drop wrote the cassette");
    assert_eq!(
        file.interactions.len(),
        2,
        "and the final cassette carries both exchanges"
    );
}

#[tokio::test]
async fn test_a_miss_message_elides_every_query_value_whatever_its_name() {
    // A miss message ends up in a host's logs. The scrubber replaces the
    // values under the names it knows; a value under a name it does not know —
    // `note` here — or under a name escaped more than once is a value all the
    // same, so the message spells names alone.
    let directory = scratch();
    let path = directory.path().join("openai").join("elided.yaml");
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &replay_request("{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"ok",
        )
        .expect("a text exchange records");
    recorder.write(&path).expect("a clean cassette writes");
    let replay = ReplayTransport::from_path(&path).expect("the cassette reads back");
    let miss = expect_miss(
        replay
            .send(post(
                "https://replay.invalid/v1/chat/completions?alt=sse&key=not-the-key&note=hunter2&%2561pi_key=ya29.real-secret-012345",
                &[
                    ("authorization", "Bearer anything"),
                    ("content-type", "application/json"),
                ],
                "{}",
            ))
            .await,
        "a recorded sensitive pair carried with the host's real key is a query mismatch",
    );
    let text = miss.to_string();
    assert!(
        text.contains("(query mismatch)") && text.contains("\"key\" query pair differs"),
        "the miss names the pair the host has to change, and the kind says why: {text}"
    );
    assert!(
        text.contains("?alt=…&key=…&note=…&%2561pi_key=…") && !text.contains("alt=sse"),
        "every pair is named, in order, with its value elided: {text}"
    );
    for value in ["not-the-key", "hunter2", "ya29.real"] {
        assert!(
            !text.contains(value),
            "no query value reaches the message, not even {value:?}: {text}"
        );
    }
}

#[tokio::test]
async fn test_a_real_credential_in_a_scrubbed_pair_misses_by_name_and_the_dummy_replays() {
    // The scrub replaces a sensitive pair's value with the dummy before a
    // cassette is written, so a replay client must send the dummy there, not
    // its real key. A host that sends the real key used to get "no route"
    // with nothing pointing at the convention; the miss now names the pair.
    let directory = scratch();
    let path = directory.path().join("openai").join("dummy.yaml");
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &chat_request("{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"ok",
        )
        .expect("the recording holds the scrubbed key");
    recorder.write(&path).expect("a clean cassette writes");
    let cassette = CassetteFile::read(&path).expect("the cassette reads back");
    assert!(
        cassette.interactions[0]
            .when
            .query_param
            .as_deref()
            .is_some_and(|pairs| pairs
                .iter()
                .any(|pair| pair.name == "key" && pair.value == CASSETTE_KEY)),
        "the fixture holds the dummy, which is the convention the miss has to teach"
    );
    let replay = ReplayTransport::from_path(&path).expect("the cassette reads back");

    let miss = expect_miss(
        replay
            .send(post(
                "https://api.openai.com/v1/chat/completions?key=sk-RealKey0123456789&alt=sse",
                &[("content-type", "application/json"), ("accept", "*/*")],
                "{}",
            ))
            .await,
        "the real key where the cassette holds the dummy misses",
    );
    let text = miss.to_string();
    assert!(
        text.contains("cassette miss (query mismatch)")
            && text.contains("\"key\" query pair differs"),
        "the miss is the dedicated kind naming the pair: {text}"
    );
    assert!(
        text.contains("replay clients send the dummy in that pair") && !text.contains("sk-RealKey"),
        "and it states the convention without the credential: {text}"
    );

    let mut served = replay
        .send(replay_request("{}"))
        .await
        .expect("the dummy the replay client sends is what the cassette holds");
    assert_eq!(served.status, 200, "and the exchange replays");
    read_body(&mut served).await;

    let other = expect_miss(
        replay
            .send(post(
                "https://api.openai.com/v1/chat/completions?key=cassette-key&model=other",
                &[
                    ("authorization", "Bearer anything"),
                    ("content-type", "application/json"),
                    ("accept", "*/*"),
                ],
                "{}",
            ))
            .await,
        "a recorded non-sensitive pair carried with another value is still no route",
    );
    assert!(
        !other.to_string().contains("query mismatch") && other.to_string().contains("no route"),
        "a pair the scrub never touches is a different request, not a credential in the wrong spelling: {other}"
    );

    let edited = directory.path().join("openai").join("edited.yaml");
    let mut hand_edited = CassetteFile::read(&path).expect("the cassette reads back");
    for pair in hand_edited.interactions[0]
        .when
        .query_param
        .iter_mut()
        .flatten()
    {
        if pair.name == "key" {
            pair.value = "a-value-the-scrub-never-writes".to_string();
        }
    }
    hand_edited.to_yaml().expect("serializes");
    std::fs::write(&edited, hand_edited.to_yaml().expect("serializes"))
        .expect("the hand-edited cassette writes");
    let edited_replay = ReplayTransport::from_path(&edited).expect("the cassette reads back");
    let not_dummy = expect_miss(
        edited_replay
            .send(post(
                "https://api.openai.com/v1/chat/completions?key=cassette-key&alt=sse",
                &[
                    ("authorization", "Bearer anything"),
                    ("content-type", "application/json"),
                    ("accept", "*/*"),
                ],
                "{}",
            ))
            .await,
        "the dummy against a recording that holds some other value misses",
    );
    assert!(
        not_dummy.to_string().contains("no route")
            && !not_dummy.to_string().contains("query mismatch"),
        "only a recording that holds the dummy teaches the dummy: a sensitive name with any other value is a different request: {not_dummy}"
    );
}

#[tokio::test]
async fn test_a_tabbed_sensitive_query_name_never_reaches_a_cassette_or_a_miss() {
    // A URL parser strips tabs from a URL before sending it, so a request
    // spelled `access_` + tab + `token=` reaches the provider as
    // `access_token=`; the cassette has to scrub the value all the same, and
    // the miss message to elide it.
    let directory = scratch();
    let path = directory.path().join("openai").join("tabbed.yaml");
    let tabbed = |body: &str| {
        post(
            "https://api.openai.com/v1/chat/completions?access_\ttoken=ya29.real-secret-012345&alt=sse",
            &[
                ("authorization", "Bearer anything"),
                ("content-type", "application/json"),
            ],
            body,
        )
    };
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(sse_carrier(sse_chunks()), Arc::clone(&recorder));
    let mut recorded = recording
        .send(tabbed("{}"))
        .await
        .expect("the inner carrier answers");
    read_body(&mut recorded).await;
    recorder.write(&path).expect("a clean cassette writes");
    let file = std::fs::read_to_string(&path).expect("the cassette reads");
    assert!(
        file.contains("cassette-key") && !file.contains("ya29.real"),
        "the value is scrubbed under a name the carrier reads as access_token: {file}"
    );

    let replay = ReplayTransport::from_path(&path).expect("the cassette reads back");
    let miss = expect_miss(
        replay.send(tabbed(r#"{"model":"m","messages":[ ]}"#)).await,
        "the real key under a tabbed name is no route",
    );
    let text = miss.to_string();
    assert!(
        text.contains("access_\ttoken=…") && !text.contains("ya29.real"),
        "and the miss message names the pair as sent and elides the value: {text}"
    );
}

#[tokio::test]
async fn test_the_authoritys_userinfo_never_reaches_a_cassette_or_a_miss() {
    // A URL parser skips every slash between the scheme and the authority, so
    // `https:////user:pw@host/v1` is a request to `host` carrying the userinfo
    // `user:pw`, routed on `/v1`. Read any other way, the userinfo lands in
    // the recorded path and in a miss message — and the slashed spelling has
    // to route on the same path as the canonical one, or a cassette recorded
    // from either misses the other.
    let directory = scratch();
    let path = directory.path().join("openai").join("userinfo.yaml");
    let slashed = "https:////user:opaque-value@api.openai.com/v1/chat/completions?alt=sse&key=AIzaRealKey0123456789";
    let slashed_with_dummy_key = slashed.replace("AIzaRealKey0123456789", "cassette-key");
    let canonical = "https://replay.invalid/v1/chat/completions?alt=sse&key=cassette-key";
    let headers = [
        ("authorization", "Bearer anything"),
        ("content-type", "application/json"),
    ];
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(sse_carrier(sse_chunks()), Arc::clone(&recorder));
    let mut recorded = recording
        .send(post(slashed, &headers, "{}"))
        .await
        .expect("the inner carrier answers");
    read_body(&mut recorded).await;
    recorder.write(&path).expect("a clean cassette writes");
    let file = std::fs::read_to_string(&path).expect("the cassette reads");
    assert!(
        file.contains("path: /v1/chat/completions") && !file.contains("opaque-value"),
        "the recorded path is the path alone: {file}"
    );

    let replay = ReplayTransport::from_path(&path).expect("the cassette reads back");
    let mut served = replay
        .send(post(canonical, &headers, "{}"))
        .await
        .expect("the canonical spelling routes on the same path as the slashed one");
    let served_body =
        String::from_utf8(read_body(&mut served).await).expect("the recorded SSE is text");
    assert!(
        served_body.contains("\"content\":\"Hello\"") && served_body.ends_with("data: [DONE]\n\n"),
        "and is served the recording's body: {served_body}"
    );

    let mut tolerated = replay
        .send(post(
            &format!("{slashed_with_dummy_key}&extra=1"),
            &headers,
            "{}",
        ))
        .await
        .expect("an extra query pair is no drift: the slashed spelling with the dummy key serves");
    read_body(&mut tolerated).await;

    let miss = expect_miss(
        replay
            .send(post(&format!("{slashed}&extra=1"), &headers, "{}"))
            .await,
        "the slashed spelling carrying the real key is no route",
    );
    let text = miss.to_string();
    assert!(
        text.contains("POST /v1/chat/completions?") && !text.contains("opaque-value"),
        "the miss names the path and never the userinfo: {text}"
    );
}

#[test]
fn test_writes_through_one_recorder_take_turns_on_the_staging_file() {
    // Two writers on one recorder — a host publishing through the handle while
    // a `to_file` transport's drop publishes the same path. Each stages under
    // a name of its own, so they cannot share a staging file; what the
    // recorder's lock still owes is order — no writer commits a snapshot
    // older than one already published — and order is visible from outside:
    // a staging file exists only while its writer holds the lock, so while
    // one writer's staging file is on disk, no other writer's is.
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let directory = scratch();
    let path = directory.path().join("openai").join("turns.yaml");
    let recorder = Arc::new(Recorder::new("openai"));
    let big = "x".repeat(4 * 1024);
    for _ in 0..16 {
        recorder
            .record(
                &chat_request("{}"),
                200,
                &[Header::new("content-type", "text/event-stream")],
                big.as_bytes(),
            )
            .expect("a text exchange records");
    }
    let stop = Arc::new(AtomicBool::new(false));
    let overlaps = Arc::new(AtomicUsize::new(0));
    let watcher = {
        let stop = Arc::clone(&stop);
        let overlaps = Arc::clone(&overlaps);
        let beside = path
            .parent()
            .expect("the cassette has a directory")
            .to_path_buf();
        std::thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                let staged = staged_files_in(&beside, ".cassette-");
                if staged > 1 {
                    overlaps.fetch_add(1, Ordering::AcqRel);
                }
            }
        })
    };
    let barrier = Arc::new(std::sync::Barrier::new(16));
    let writers: Vec<_> = (0..16)
        .map(|_| {
            let recorder = Arc::clone(&recorder);
            let path = path.clone();
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                for _ in 0..4 {
                    recorder
                        .write(&path)
                        .expect("every write lands: the writers take turns");
                }
            })
        })
        .collect();
    for writer in writers {
        writer.join().expect("a writer did not panic");
    }
    stop.store(true, Ordering::Release);
    watcher.join().expect("the watcher did not panic");
    assert_eq!(
        overlaps.load(Ordering::Acquire),
        0,
        "two staging files were on disk at once: the writers did not take turns"
    );
    let file = loopctl::cassette::CassetteFile::read(&path).expect("the published cassette parses");
    assert_eq!(file.interactions.len(), 16, "and it carries every exchange");
    assert_eq!(
        staged_files_in(
            path.parent().expect("the cassette has a directory"),
            ".cassette-"
        ),
        0,
        "no staging file is left behind"
    );
}

/// How many entries in `directory` are staging entries whose name starts with
/// `prefix`.
///
/// Counted by listing, since a staging entry's name is nobody's to predict.
fn staged_files_in(directory: &std::path::Path, prefix: &str) -> usize {
    std::fs::read_dir(directory)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter(|entry| {
                    let name = entry.file_name();
                    name.to_string_lossy().starts_with(prefix)
                })
                .count()
        })
        .unwrap_or(0)
}

#[test]
fn test_the_staging_file_never_touches_a_file_it_did_not_create() {
    // A deterministic staging name is a name some other file may already
    // have: the previous scheme would have truncated `.<name>.tmp` on its
    // first write and renamed the replacement away, destroying whatever sat
    // there. The staging file is created exclusively under a name of its own
    // now, so whatever sits at the old name is nobody's to touch.
    let directory = scratch();
    let path = directory.path().join("openai").join("bystander.yaml");
    let bystander = path.with_file_name(".bystander.yaml.tmp");
    std::fs::write(&bystander, "someone else's artifact").expect("the bystander writes");
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &chat_request("{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"ok",
        )
        .expect("a text exchange records");
    recorder.write(&path).expect("a clean cassette writes");
    assert_eq!(
        std::fs::read_to_string(&bystander).expect("the bystander reads"),
        "someone else's artifact",
        "a file the write did not create is left exactly as it was"
    );
    assert_eq!(
        loopctl::cassette::CassetteFile::read(&path)
            .expect("the cassette parses")
            .interactions
            .len(),
        1,
        "and the cassette is published beside it"
    );
    let leftovers: Vec<String> =
        std::fs::read_dir(path.parent().expect("the cassette has a directory"))
            .expect("the directory lists")
            .filter_map(Result::ok)
            .map(|entry| {
                let name = entry.file_name();
                name.to_string_lossy().into_owned()
            })
            .filter(|name| name.ends_with(".tmp") || name.starts_with(".cassette-"))
            .collect();
    assert_eq!(
        leftovers,
        vec![".bystander.yaml.tmp".to_string()],
        "the only staging-looking entry beside the cassette is the bystander itself: nothing of the write's is left"
    );
}

#[cfg(unix)]
#[test]
fn test_a_cassette_name_that_is_not_unicode_publishes_under_its_own_bytes() {
    // The staging name used to come from a lossy spelling of the file name, so
    // two names that differed only in bytes no `str` spells staged to one
    // file. It is built from the name's own bytes now, and a cassette under
    // such a name publishes and reads back like any other.
    use std::os::unix::ffi::OsStringExt;
    let directory = scratch();
    let path = directory
        .path()
        .join("openai")
        .join(std::ffi::OsString::from_vec(b"bad\xFF.yaml".to_vec()));
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &chat_request("{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"ok",
        )
        .expect("a text exchange records");
    recorder
        .write(&path)
        .expect("a clean cassette writes under its own bytes");
    assert_eq!(
        loopctl::cassette::CassetteFile::read(&path)
            .expect("it reads back under the same bytes")
            .interactions
            .len(),
        1
    );
    let staged = std::fs::read_dir(directory.path().join("openai"))
        .expect("the directory lists")
        .filter_map(Result::ok)
        .filter(|entry| {
            let name = entry.file_name();
            name.to_string_lossy().starts_with(".cassette-")
        })
        .count();
    assert_eq!(staged, 0, "and nothing is left staged beside it");
}

#[tokio::test]
async fn test_from_env_is_off_by_default_and_replay_without_inner() {
    // The switch is read from the process's environment, and setting it here
    // would be a write this process's other tests may be reading across. So
    // each value is configured on a child process — unset, empty, `replay`,
    // `record`, and `record` with a cap handed to the automatic recorder —
    // and the child runs this same test for its one case.
    const CASE: &str = "LOOPCTL_TEST_FROM_ENV_CASE";
    if let Some(case) = std::env::var_os(CASE) {
        from_env_case(&case.to_string_lossy()).await;
        return;
    }
    let name = "test_from_env_is_off_by_default_and_replay_without_inner";
    for (case, value) in [
        ("off", None),
        ("empty", Some("")),
        ("replay", Some("replay")),
        ("record", Some("record")),
        ("record-capped", Some("record")),
        ("record-default-capped", Some("record")),
        ("replay-strict-origin", Some("replay")),
    ] {
        let mut child = std::process::Command::new(
            std::env::current_exe().expect("the test binary has a path"),
        );
        child
            .args(["--exact", name])
            .env(CASE, case)
            .env_remove("LOOPCTL_CASSETTE");
        if let Some(value) = value {
            child.env("LOOPCTL_CASSETTE", value);
        }
        let status = child.status().expect("the child test binary runs");
        assert!(
            status.success(),
            "the {case} case's assertions held; its output is above"
        );
    }
}

/// One `LOOPCTL_CASSETTE` case, as a child process sees it.
///
/// The child's environment carries the one value under test, so the
/// assertions here are the whole of the switch's contract, one case per
/// process.
async fn from_env_case(case: &str) {
    use loopctl::cassette::{Cassette, CassetteError, CassetteOptions};

    let directory = scratch();
    let path = directory.path().join("openai").join("switch.yaml");
    let recorder = Recorder::new("openai");
    recorder
        .record(
            &chat_request("{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"ok",
        )
        .expect("a text exchange records");
    recorder.write(&path).expect("a clean cassette writes");
    match case {
        "off" => assert!(
            Cassette::from_env(&path, None)
                .expect("unset is not an error")
                .is_none(),
            "unset means no cassette: a host that never heard of one runs unchanged"
        ),
        "empty" => assert!(
            Cassette::from_env(&path, None)
                .expect("empty is not an error")
                .is_none(),
            "empty reads as unset"
        ),
        "replay" => {
            let transport = Cassette::from_env(&path, None)
                .expect("replay reads the cassette")
                .expect("replay needs no inner transport");
            assert_eq!(transport.name(), "cassette-replay");
            let mut response = transport
                .send(replay_request("{}"))
                .await
                .expect("it replays");
            assert_eq!(
                read_body(&mut response).await,
                b"ok",
                "served from the file the switch named"
            );
        }
        "record" => {
            match Cassette::from_env(&path, None) {
                Err(CassetteError::RecordingWithoutTransport) => {}
                other => panic!("record with nothing to forward through is refused: {other:?}"),
            }
            let transport = Cassette::from_env(
                directory.path().join("openai").join("live.yaml"),
                Some(sse_carrier(sse_chunks())),
            )
            .expect("record wraps the inner transport")
            .expect("and yields one");
            assert_eq!(transport.name(), "cassette-record");
        }
        "record-capped" => {
            // The switch hands back an Arc<dyn HttpTransport>, so the cap
            // has to come in through the switch: with a zero cap, a response
            // of any size passes it, the capture is refused, nothing is
            // published — and the live response still arrives whole.
            let live = directory.path().join("openai").join("capped.yaml");
            let chunks = sse_chunks();
            let total: usize = chunks.iter().map(Vec::len).sum();
            let mut options = CassetteOptions::default();
            options.max_response_bytes = Some(0);
            let transport = Cassette::from_env_with(&live, Some(sse_carrier(chunks)), options)
                .expect("record wraps the inner transport")
                .expect("and yields one");
            let mut response = transport
                .send(chat_request("{}"))
                .await
                .expect("the inner carrier answers");
            let received = read_body(&mut response).await;
            assert_eq!(
                received.len(),
                total,
                "the cap never touches the live response"
            );
            drop(response);
            drop(transport);
            assert!(
                !live.exists(),
                "the response passed the cap, so the automatic recorder published nothing"
            );
        }
        "record-default-capped" => {
            // A host that turned the switch on and set no cap records under
            // the switch's default. The default is generous, so the proof
            // that it reached the transport is the explicit cap beside it:
            // the same code path resolves the one the host set, and this
            // case pins that an ordinary response records whole under the
            // default rather than being refused as past it.
            let live = directory.path().join("openai").join("default-capped.yaml");
            let transport = Cassette::from_env_with(
                &live,
                Some(sse_carrier(sse_chunks())),
                CassetteOptions::default(),
            )
            .expect("record wraps the inner transport")
            .expect("and yields one");
            let mut response = transport
                .send(chat_request("{}"))
                .await
                .expect("the inner carrier answers");
            read_body(&mut response).await;
            drop(response);
            drop(transport);
            let published = CassetteFile::read(&live)
                .expect("an ordinary response records under the default cap");
            assert_eq!(
                published.interactions.len(),
                1,
                "the default is a bound, not a refusal of everything"
            );
        }
        "replay-strict-origin" => {
            // The switch's recorder is portable by default, as the `replay`
            // case shows; a host that wants the destination checked asks the
            // switch for it, and a request to another host is then a miss.
            let mut options = CassetteOptions::default();
            options.require_origin_match = true;
            let transport = Cassette::from_env_with(&path, None, options)
                .expect("replay reads the cassette")
                .expect("replay needs no inner transport");
            expect_miss(
                transport.send(replay_request("{}")).await,
                "with the origin held, the other host is no route",
            );
            // The cassette keeps the scrubbed key, so the recorded host is
            // asked with the scrubbed spelling of its request.
            let recorded_host = post(
                "https://api.openai.com/v1/chat/completions?alt=sse&key=cassette-key",
                &[
                    ("authorization", "Bearer anything"),
                    ("content-type", "application/json"),
                    ("accept", "*/*"),
                ],
                "{}",
            );
            let mut response = transport
                .send(recorded_host)
                .await
                .expect("the recorded host is still served");
            assert_eq!(read_body(&mut response).await, b"ok");
        }
        other => panic!("no such case: {other}"),
    }
}

#[tokio::test]
async fn test_a_backslashed_url_records_the_path_the_carrier_routes_on() {
    // For an http(s) URL a parser reads a backslash as a slash, so a client
    // that spells `https:\\host\v1\chat` sends `/v1/chat`. The recording has
    // to route on that same path — only the first backslash used to be
    // normalized — or the canonical replay request finds no route.
    let directory = scratch();
    let path = directory.path().join("openai").join("backslashed.yaml");
    let backslashed =
        "https:\\\\api.openai.com\\v1\\chat\\completions?alt=sse&key=AIzaRealKey0123456789";
    let canonical = "https://replay.invalid/v1/chat/completions?alt=sse&key=cassette-key";
    let headers = [
        ("authorization", "Bearer anything"),
        ("content-type", "application/json"),
    ];
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(sse_carrier(sse_chunks()), Arc::clone(&recorder));
    let mut recorded = recording
        .send(post(backslashed, &headers, "{}"))
        .await
        .expect("the inner carrier answers");
    read_body(&mut recorded).await;
    recorder.write(&path).expect("a clean cassette writes");
    let file = std::fs::read_to_string(&path).expect("the cassette reads");
    assert!(
        file.contains("path: /v1/chat/completions"),
        "every backslash is recorded as the slash the carrier routes on: {file}"
    );

    let replay = ReplayTransport::from_path(&path).expect("the cassette reads back");
    let mut served = replay
        .send(post(canonical, &headers, "{}"))
        .await
        .expect("the canonical path replays the backslashed recording");
    let body = String::from_utf8(read_body(&mut served).await).expect("the SSE is text");
    assert!(
        body.contains("\"content\":\"Hello\""),
        "and is served the recording's body: {body}"
    );
}

#[tokio::test]
async fn test_a_recorded_empty_request_body_drifts_when_the_replay_sends_one() {
    // An empty request body used to be recorded as an absent matcher, and an
    // absent matcher matches any body — so a client that grew a body replayed
    // the old response. A recording spells the empty body out, and the replay
    // compares it byte for byte.
    let directory = scratch();
    let path = directory.path().join("openai").join("empty.yaml");
    let headers = [
        ("authorization", "Bearer anything"),
        ("content-type", "application/json"),
    ];
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(sse_carrier(sse_chunks()), Arc::clone(&recorder));
    let mut recorded = recording
        .send(post(
            "https://api.openai.com/v1/chat/completions?alt=sse&key=AIzaRealKey0123456789",
            &headers,
            "",
        ))
        .await
        .expect("the inner carrier answers");
    read_body(&mut recorded).await;
    recorder.write(&path).expect("a clean cassette writes");
    let file = std::fs::read_to_string(&path).expect("the cassette reads");
    assert!(
        file.contains("body: ''"),
        "the empty request body is spelled out, not left out: {file}"
    );

    let replay = ReplayTransport::from_path(&path).expect("the cassette reads back");
    let url = "https://replay.invalid/v1/chat/completions?alt=sse&key=cassette-key";
    let mut served = replay
        .send(post(url, &headers, ""))
        .await
        .expect("the empty request replays");
    read_body(&mut served).await;
    let grown = expect_miss(
        replay.send(post(url, &headers, "{}")).await,
        "a body where none was recorded is a drift, not a match",
    );
    assert!(
        grown.to_string().contains("body mismatch"),
        "and is named as one: {grown}"
    );
}

#[tokio::test]
async fn test_a_refused_drop_time_write_removes_the_earlier_cassette_so_it_is_not_replayed_as_this_runs()
 {
    // The drop-time write reports a refusal on stderr and to nobody else. An
    // earlier cassette left at the path would then replay as this run's
    // recording; it is removed instead, so the next replay fails to find a
    // cassette rather than silently serving the previous run.
    let directory = scratch();
    let path = directory.path().join("openai").join("stale.yaml");
    let earlier = Recorder::new("openai");
    earlier
        .record(
            &chat_request("{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"the earlier run",
        )
        .expect("a text exchange records");
    earlier.write(&path).expect("the earlier cassette writes");
    let inner: Arc<dyn HttpTransport> = ScriptedTransport::shared(vec![Scripted::status(
        200,
        vec![Header::new("content-type", "text/event-stream")],
        "the server echoed: Authorization: Bearer sk-abcdefghijklmnopqrstuvwxyz0123",
    )]);
    let recording = RecordingTransport::to_file(inner, &path);
    let mut response = recording
        .send(chat_request("{}"))
        .await
        .expect("the inner carrier answers");
    read_body(&mut response).await;
    drop(response);
    drop(recording);
    assert!(
        !path.exists(),
        "the refused publication leaves no cassette at the path, least of all the earlier run's"
    );
}

#[tokio::test]
async fn test_a_failed_drop_time_write_leaves_a_file_that_is_no_cassette_in_place() {
    // The destination may hold something the recording never wrote. A refusal
    // is decided from this session's own snapshot, before the file is read, and
    // says nothing about that entry: only a file that reads as a cassette is
    // retired, so an unrelated file is left alone and named in the notice.
    let directory = scratch();
    let path = directory.path().join("openai").join("unrelated.yaml");
    std::fs::create_dir_all(path.parent().expect("the path has a directory"))
        .expect("the provider directory creates");
    std::fs::write(&path, "not a cassette: a note the host keeps here")
        .expect("the unrelated file writes");
    let inner: Arc<dyn HttpTransport> = ScriptedTransport::shared(vec![Scripted::status(
        200,
        vec![Header::new("content-type", "text/event-stream")],
        "the server echoed: Authorization: Bearer sk-abcdefghijklmnopqrstuvwxyz0123",
    )]);
    let recording = RecordingTransport::to_file(inner, &path);
    let mut response = recording
        .send(chat_request("{}"))
        .await
        .expect("the inner carrier answers");
    read_body(&mut response).await;
    drop(response);
    drop(recording);
    assert_eq!(
        std::fs::read_to_string(&path).expect("the unrelated file still reads"),
        "not a cassette: a note the host keeps here",
        "a file that is no cassette is not this run's to retire, whatever the refusal was"
    );
}

#[tokio::test]
async fn test_a_session_that_records_nothing_leaves_the_earlier_cassette_as_it_was() {
    let directory = scratch();
    let path = directory.path().join("openai").join("quiet.yaml");
    let earlier = Recorder::new("openai");
    earlier
        .record(
            &chat_request("{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"the earlier run",
        )
        .expect("a text exchange records");
    earlier.write(&path).expect("the earlier cassette writes");
    let before = std::fs::read_to_string(&path).expect("the earlier cassette reads");
    let recording = RecordingTransport::to_file(sse_carrier(sse_chunks()), &path);
    drop(recording);
    assert_eq!(
        std::fs::read_to_string(&path).expect("the earlier cassette still reads"),
        before,
        "a session that never reached the provider neither writes nor removes"
    );
}

#[tokio::test]
async fn test_a_send_issued_but_never_polled_holds_the_write_until_it_is_dropped() {
    // A send counts from the moment it is issued, not from its first poll: a
    // host that drops the transport while a send it issued sits unpolled — a
    // stream nothing has started reading — must not see the cassette
    // published without that exchange and then rewritten under it. The slot
    // is reserved before the future is handed back, and released when the
    // future is dropped, polled or not.
    let directory = scratch();
    let path = directory.path().join("openai").join("unpolled.yaml");
    let recording = RecordingTransport::to_file(sse_carrier(sse_chunks()), &path);
    let mut first = recording
        .send(chat_request("{}"))
        .await
        .expect("the first send answers");
    read_body(&mut first).await;
    drop(first);
    let never_polled = recording.send(chat_request("{}"));
    drop(recording);
    assert!(
        !path.exists(),
        "the write waits for the issued send, polled or not"
    );
    drop(never_polled);
    let file = loopctl::cassette::CassetteFile::read(&path)
        .expect("the unpolled send's drop released the write");
    assert_eq!(
        file.interactions.len(),
        1,
        "and the completed exchange is in the cassette"
    );
}

#[tokio::test]
async fn test_a_cassette_missing_a_refused_exchange_is_not_published() {
    // A binary response body is refused by name and the live exchange goes
    // on, so the session succeeds while the capture grows a hole. A write of
    // that capture refuses too: an explicit write returns the refusal, so the
    // host learns the cassette would be incomplete, and nothing is published.
    let directory = scratch();
    let path = directory.path().join("openai").join("hole.yaml");
    let inner: Arc<dyn HttpTransport> = ScriptedTransport::shared(vec![
        Scripted::status(
            200,
            vec![Header::new("content-type", "text/event-stream")],
            "text",
        ),
        Scripted {
            status: 200,
            headers: vec![Header::new("content-type", "application/octet-stream")],
            body: Body::Chunks(vec![vec![0xFF, 0x00, 0xFE]]),
        },
    ]);
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(inner, Arc::clone(&recorder));
    for _ in 0..2 {
        let mut response = recording
            .send(chat_request("{}"))
            .await
            .expect("the live exchange succeeds, whatever the capture thinks of its body");
        read_body(&mut response).await;
    }
    assert_eq!(
        recorder.refusals(),
        1,
        "the refusal is counted, though the live session never saw it"
    );
    match recorder.write(&path) {
        Err(loopctl::cassette::CassetteError::IncompleteCapture { refused: 1 }) => {}
        other => panic!("a capture with a hole is refused by count: {other:?}"),
    }
    assert!(!path.exists(), "and nothing is published");
}

#[tokio::test]
async fn test_a_session_whose_every_exchange_was_refused_retires_the_earlier_cassette() {
    // With every exchange refused the recorder is empty, and an empty
    // recorder used to publish nothing and leave the path alone — so the
    // earlier cassette replayed as this run's. A session that reached the
    // provider and captured nothing usable retires it like any failed
    // publication. A binary body is not a secret, so the retirement moves
    // the earlier cassette aside instead of deleting it, and the refused
    // session's account lands beside it: the path is cleared, replay
    // misses, and the operator can still read both.
    let directory = scratch();
    let path = directory.path().join("openai").join("all_refused.yaml");
    let earlier = Recorder::new("openai");
    earlier
        .record(
            &chat_request("{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"the earlier run",
        )
        .expect("a text exchange records");
    earlier.write(&path).expect("the earlier cassette writes");
    let inner: Arc<dyn HttpTransport> = ScriptedTransport::shared(vec![Scripted {
        status: 200,
        headers: vec![Header::new("content-type", "application/octet-stream")],
        body: Body::Chunks(vec![vec![0xFF]]),
    }]);
    let recording = RecordingTransport::to_file(inner, &path);
    let mut response = recording
        .send(chat_request("{}"))
        .await
        .expect("the live exchange succeeds");
    read_body(&mut response).await;
    drop(response);
    drop(recording);
    assert!(
        !path.exists(),
        "the earlier cassette is not left to replay as a run that captured nothing usable"
    );
    let artifacts: Vec<std::path::PathBuf> =
        std::fs::read_dir(path.parent().expect("the directory"))
            .expect("the directory lists")
            .map(|entry| entry.expect("each entry reads").path())
            .filter(|candidate| candidate.to_string_lossy().contains("all_refused."))
            .collect();
    let stale = artifacts
        .iter()
        .find(|candidate| candidate.to_string_lossy().contains(".stale."))
        .expect("the earlier cassette survives under a stale name stamped for the attempt");
    let kept = CassetteFile::read(stale).expect("the stale copy is the cassette");
    assert_eq!(
        kept.interactions.len(),
        1,
        "yesterday's fixture is not lost to a transient, non-secret refusal"
    );
    let account_path = artifacts
        .iter()
        .find(|candidate| candidate.to_string_lossy().contains(".refused."))
        .expect("the refused account sits beside it, stamped for the same attempt");
    let refused = CassetteFile::read(account_path)
        .expect_err("the account is marked as one, and no reader takes it for a cassette");
    assert!(
        matches!(
            &refused,
            loopctl::cassette::CassetteError::IncompleteCapture { refused: 1 }
        ),
        "refused by name, with the count it was written for: {refused:?}"
    );
    let text = std::fs::read_to_string(account_path).expect("the account reads");
    assert!(
        text.contains("interactions: []"),
        "every exchange was refused, so the account records nothing — but it exists: {text}"
    );
}

#[tokio::test]
async fn test_a_fragment_never_reaches_the_cassette_or_the_miss_message() {
    // A fragment is the client's own and never reaches the provider, so it
    // is neither in a recorded path nor in a miss message — a fragment may
    // hold what a host would rather not commit, and it was never sent.
    let directory = scratch();
    let path = directory.path().join("openai").join("fragment.yaml");
    let headers = [
        ("authorization", "Bearer anything"),
        ("content-type", "application/json"),
    ];
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(sse_carrier(sse_chunks()), Arc::clone(&recorder));
    let mut recorded = recording
        .send(post(
            "https://api.openai.com/v1/chat/completions?alt=sse&key=AIzaRealKey0123456789#private-fragment",
            &headers,
            "{}",
        ))
        .await
        .expect("the inner carrier answers");
    read_body(&mut recorded).await;
    recorder.write(&path).expect("a clean cassette writes");
    let file = std::fs::read_to_string(&path).expect("the cassette reads");
    assert!(
        file.contains("path: /v1/chat/completions") && !file.contains("private-fragment"),
        "the recorded path is the path alone: {file}"
    );

    let replay = ReplayTransport::from_path(&path).expect("the cassette reads back");
    let miss = expect_miss(
        replay
            .send(post(
                "https://replay.invalid/v1/chat/completions?alt=sse&key=other#private-fragment",
                &headers,
                "{}",
            ))
            .await,
        "another key is no route",
    );
    let text = miss.to_string();
    assert!(
        text.contains("POST /v1/chat/completions?") && !text.contains("private-fragment"),
        "and the miss message names the path, never the fragment: {text}"
    );
}

/// A carrier that fails a send outright, before any response head exists —
/// the shape of a connection that never answered.
#[derive(Debug)]
struct RefusingCarrier;

impl HttpTransport for RefusingCarrier {
    fn send(
        &self,
        _request: TransportRequest,
    ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
        Box::pin(async { Err(ApiError::http("the carrier failed before the headers")) })
    }

    fn name(&self) -> &'static str {
        "refusing"
    }
}

#[tokio::test]
async fn test_a_carrier_failure_before_the_headers_leaves_the_capture_incomplete() {
    // The reader sees a carrier's error returned before the headers and moves
    // on; the publisher could not tell that history from a clean one. The
    // error does not establish that the provider never saw the request — a
    // timed-out send returns the same way — so the exchange counts as lost,
    // the capture as incomplete, and nothing is published as the whole.
    let directory = scratch();
    let path = directory.path().join("openai").join("no_head.yaml");
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(Arc::new(RefusingCarrier), Arc::clone(&recorder));
    let error = match recording.send(chat_request("{}")).await {
        Err(error) => error,
        Ok(_) => panic!("the carrier fails before the headers, so no response comes"),
    };
    assert!(
        error.to_string().contains("before the headers"),
        "the reader still hears the carrier's own error: {error}"
    );
    assert_eq!(
        recorder.refusals(),
        1,
        "and the publisher learns the capture lost an exchange"
    );
    assert!(
        matches!(
            recorder.write(&path),
            Err(loopctl::cassette::CassetteError::IncompleteCapture { refused: 1 })
        ),
        "so nothing is published as the whole session"
    );
}

#[tokio::test]
async fn test_a_send_dropped_before_its_first_poll_is_not_a_lost_exchange() {
    // A send the host cancels before the future ever runs never reached the
    // carrier, so the provider saw nothing. Its slot is released in silence:
    // nothing was lost from a capture the host chose to end, and the count
    // stays at zero so the completed exchanges still publish.
    let directory = scratch();
    let path = directory
        .path()
        .join("openai")
        .join("cancelled_silently.yaml");
    let gate = Arc::new(tokio::sync::Notify::new());
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(
        Arc::new(GatedCarrier {
            gate: Arc::clone(&gate),
        }),
        Arc::clone(&recorder),
    );
    let never_polled = recording.send(chat_request("{}"));
    drop(never_polled);
    assert_eq!(
        recorder.refusals(),
        0,
        "a send that never ran is a silent release, not a lost exchange"
    );
    assert!(
        recorder.write(&path).is_ok(),
        "and a capture that lost nothing still publishes"
    );
}

#[tokio::test]
async fn test_a_send_dropped_while_awaiting_the_headers_counts_as_lost() {
    // A send the host drops after the future has run — a stream abandoned
    // while the carrier is still waiting for the response head — may already
    // have reached the provider, and nothing comes back to say whether it
    // did. Dropping the future does not establish that no work was done, so
    // the exchange counts as lost exactly as a returned carrier error does:
    // the capture is incomplete, and nothing is published as the whole.
    let directory = scratch();
    let path = directory
        .path()
        .join("openai")
        .join("abandoned_while_pending.yaml");
    let gate = Arc::new(tokio::sync::Notify::new());
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(
        Arc::new(GatedCarrier {
            gate: Arc::clone(&gate),
        }),
        Arc::clone(&recorder),
    );
    let mut pending = recording.send(chat_request("{}"));
    assert!(
        futures::poll!(&mut pending).is_pending(),
        "the carrier has the request and has not answered"
    );
    drop(pending);
    assert_eq!(
        recorder.refusals(),
        1,
        "the provider may have observed the request, so the exchange is lost"
    );
    assert!(
        matches!(
            recorder.write(&path),
            Err(loopctl::cassette::CassetteError::IncompleteCapture { refused: 1 })
        ),
        "and nothing is published as the whole session"
    );
}

/// A carrier whose body yields two errors in a row, the way a connection
/// keeps failing once it has failed.
#[derive(Debug)]
struct TwiceFailingCarrier;

impl HttpTransport for TwiceFailingCarrier {
    fn send(
        &self,
        _request: TransportRequest,
    ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
        let items = vec![
            Err::<Chunk, ApiError>(ApiError::http("the carrier failed mid-body")),
            Err::<Chunk, ApiError>(ApiError::http("and again")),
        ];
        let body: BodyStream = Box::pin(futures::stream::iter(items));
        Box::pin(async move {
            Ok(TransportResponse {
                status: 200,
                headers: vec![Header::new("content-type", "text/event-stream")],
                body,
            })
        })
    }

    fn name(&self) -> &'static str {
        "twice-failing"
    }
}

#[tokio::test]
async fn test_a_body_that_fails_more_than_once_counts_as_one_lost_exchange() {
    // A carrier may yield error after error in one body, and the reader may
    // read them all. Each is forwarded unchanged; the exchange is one, and
    // the capture lost it once, so the refusal count names one lost exchange
    // and not the number of times the carrier said so.
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(Arc::new(TwiceFailingCarrier), Arc::clone(&recorder));
    let mut response = recording
        .send(chat_request("{}"))
        .await
        .expect("the carrier answers its head");
    let mut failures = 0;
    while let Some(item) = response.body.next().await {
        if item.is_err() {
            failures += 1;
        }
    }
    drop(response);
    assert_eq!(failures, 2, "every carrier error still reaches the reader");
    assert_eq!(
        recorder.refusals(),
        1,
        "and the exchange is counted lost once"
    );
}

#[tokio::test]
async fn test_a_backup_published_through_the_handle_does_not_shield_the_stale_automatic_cassette() {
    // A host may keep a backup of the clean exchanges so far by writing
    // through the handle to another path. That publication says nothing
    // about the automatic destination: when the drop-time write there fails
    // on a later exchange, the stale cassette at that path is still retired,
    // and the notice must not call it this session's own.
    let directory = scratch();
    let automatic = directory.path().join("openai").join("auto.yaml");
    let backup = directory.path().join("openai").join("backup.yaml");
    let earlier = Recorder::new("openai");
    earlier
        .record(
            &chat_request("{}"),
            200,
            &[Header::new("content-type", "text/event-stream")],
            b"the earlier run",
        )
        .expect("a text exchange records");
    earlier
        .write(&automatic)
        .expect("the earlier cassette sits at the automatic destination");
    let inner: Arc<dyn HttpTransport> = ScriptedTransport::shared(vec![
        Scripted::status(
            200,
            vec![Header::new("content-type", "text/event-stream")],
            "clean",
        ),
        Scripted::status(
            200,
            vec![Header::new("content-type", "text/event-stream")],
            "the server echoed: Authorization: Bearer sk-abcdefghijklmnopqrstuvwxyz0123",
        ),
    ]);
    let recording = RecordingTransport::to_file(Arc::clone(&inner), &automatic);
    let mut first = recording
        .send(chat_request("{}"))
        .await
        .expect("the inner carrier answers");
    read_body(&mut first).await;
    drop(first);
    recording
        .recorder()
        .write(&backup)
        .expect("the host keeps a backup of the clean exchange through the handle");

    let mut second = recording
        .send(chat_request("{}"))
        .await
        .expect("the inner carrier answers again");
    read_body(&mut second).await;
    drop(second);
    drop(recording);
    assert!(
        !automatic.exists(),
        "the stale cassette at the automatic destination is retired: the \\
         backup shielded nothing"
    );
    assert_eq!(
        loopctl::cassette::CassetteFile::read(&backup)
            .expect("the backup reads")
            .interactions
            .len(),
        1,
        "and the backup the host published is exactly what it wrote"
    );
}

#[tokio::test]
async fn test_a_relative_destination_is_bound_when_the_session_is_configured() {
    // The guide records to a relative path. It is resolved against the
    // working directory when the transport is built, not at teardown, so a
    // host that changes directory before its last release still publishes —
    // or, on a failure, retires — exactly where it meant to.
    let recording = RecordingTransport::to_file(sse_carrier(sse_chunks()), "openai/relative.yaml");
    let bound =
        std::path::absolute("openai/relative.yaml").expect("the working directory is known");
    assert_eq!(
        recording.to_string(),
        format!("cassette-record({})", bound.display()),
        "the destination is the absolute path from the moment the session is configured"
    );
}

#[tokio::test]
async fn test_a_bare_filename_takes_its_provider_from_the_directory_it_lands_in() {
    // A bare filename is bound against the working directory when the session
    // is configured, and the provider is read from that bound destination —
    // the directory its absolute spelling names — so both spellings record
    // the same wire contract and replay asserts the same header. The working
    // directory is process-wide and this suite has other tests with relative
    // paths, so the assertions run in a child whose working directory is the
    // `openai` directory itself.
    const CHILD: &str = "LOOPCTL_TEST_BARE_FILENAME_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let recording = RecordingTransport::to_file(sse_carrier(sse_chunks()), "capture.yaml");
        let mut response = recording
            .send(chat_request("{}"))
            .await
            .expect("the inner carrier answers");
        read_body(&mut response).await;
        drop(response);
        drop(recording);
        let file = loopctl::cassette::CassetteFile::read("capture.yaml")
            .expect("the cassette lands in the working directory");
        assert_eq!(
            file.provider, "openai",
            "named for the directory the bound destination sits in, as its \
             absolute spelling would be"
        );
        return;
    }
    let directory = scratch();
    let status =
        std::process::Command::new(std::env::current_exe().expect("the test binary has a path"))
            .args([
                "--exact",
                "test_a_bare_filename_takes_its_provider_from_the_directory_it_lands_in",
            ])
            .env(CHILD, "1")
            .current_dir(directory.path().join("openai"))
            .status()
            .expect("the child test binary runs");
    assert!(
        status.success(),
        "the child's assertions held; its output is above"
    );
}

#[tokio::test]
async fn test_a_capture_that_spans_two_hosts_on_one_path_replays_each_its_own() {
    // Two live destinations in one scenario, same path, headers, and body:
    // the carrier told them apart by the origin, and so must the cassette.
    // Each exchange records its origin beside its path, and on replay a
    // route holding both serves each host its own response, where indexing
    // by path alone served the first to both.
    let directory = scratch();
    let path = directory.path().join("openai").join("two_hosts.yaml");
    let inner: Arc<dyn HttpTransport> = ScriptedTransport::shared(vec![
        Scripted::status(
            200,
            vec![Header::new("content-type", "text/event-stream")],
            "from a",
        ),
        Scripted::status(
            200,
            vec![Header::new("content-type", "text/event-stream")],
            "from b",
        ),
    ]);
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(inner, Arc::clone(&recorder));
    for host in ["api-a.example", "api-b.example"] {
        let mut response = recording
            .send(post(
                &format!("https://{host}/v1/chat/completions?alt=sse&key=AIzaRealKey0123456789"),
                &[
                    ("authorization", "Bearer anything"),
                    ("content-type", "application/json"),
                ],
                "{}",
            ))
            .await
            .expect("the inner carrier answers");
        read_body(&mut response).await;
    }
    recorder.write(&path).expect("a clean cassette writes");
    let file = std::fs::read_to_string(&path).expect("the cassette reads");
    assert!(
        file.contains("origin: https://api-a.example")
            && file.contains("origin: https://api-b.example"),
        "each exchange's origin is in the file beside its path: {file}"
    );

    let replay = ReplayTransport::from_path(&path).expect("the cassette reads back");
    let headers = [
        ("authorization", "Bearer anything"),
        ("content-type", "application/json"),
    ];
    for (host, expected) in [("api-a.example", "from a"), ("api-b.example", "from b")] {
        let mut served = replay
            .send(post(
                &format!("https://{host}/v1/chat/completions?alt=sse&key=cassette-key"),
                &headers,
                "{}",
            ))
            .await
            .unwrap_or_else(|miss| panic!("{host} is a route: {miss:?}"));
        let body = String::from_utf8(read_body(&mut served).await).expect("text");
        assert_eq!(body, expected, "each host is served its own response");
    }
    let elsewhere = expect_miss(
        replay
            .send(post(
                "https://api-c.example/v1/chat/completions?alt=sse&key=cassette-key",
                &headers,
                "{}",
            ))
            .await,
        "a host the capture never spoke to is no route",
    );
    assert!(elsewhere.to_string().contains("no route"), "{elsewhere}");
}

#[cfg(unix)]
#[tokio::test]
async fn test_from_env_with_an_undecodable_switch_value_replays_like_a_typo() {
    // A process can hold a variable as bytes no `str` spells. Read as
    // "unset", such a value would hand a replay-intended host its live
    // carrier; it has to read as a value, and every value but `record`
    // replays. Holding such bytes soundly means setting them before the
    // process starts — `set_var` is `unsafe` against every reader the test
    // binary cannot account for — so the parent re-runs this test in a child
    // with the variable in place, and the child is where the assertions run.
    use std::os::unix::ffi::OsStringExt;
    const CHILD: &str = "LOOPCTL_TEST_UNDECODABLE_SWITCH_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let directory = scratch();
        let path = directory.path().join("openai").join("undecodable.yaml");
        let recorder = Recorder::new("openai");
        recorder
            .record(
                &chat_request("{}"),
                200,
                &[Header::new("content-type", "text/event-stream")],
                b"ok",
            )
            .expect("a text exchange records");
        recorder.write(&path).expect("a clean cassette writes");
        let transport =
            loopctl::cassette::Cassette::from_env(&path, Some(sse_carrier(sse_chunks())))
                .expect("an undecodable value is not an error")
                .expect("and is not an absence: the host's own carrier is never installed by bytes it could not decode");
        assert_eq!(
            transport.name(),
            "cassette-replay",
            "it replays, exactly as a typo does"
        );
        let mut response = transport
            .send(replay_request("{}"))
            .await
            .expect("it replays");
        assert_eq!(
            read_body(&mut response).await,
            b"ok",
            "served from the file the switch named"
        );
        return;
    }
    let status =
        std::process::Command::new(std::env::current_exe().expect("the test binary has a path"))
            .args([
                "--exact",
                "test_from_env_with_an_undecodable_switch_value_replays_like_a_typo",
            ])
            .env(CHILD, "1")
            .env(
                "LOOPCTL_CASSETTE",
                std::ffi::OsString::from_vec(vec![b'r', 0xFF, b'e', b'p', b'l', b'a', b'y']),
            )
            .status()
            .expect("the child test binary runs");
    assert!(
        status.success(),
        "the child's assertions held; its output is above"
    );
}

/// The README's "Record and replay" example, as the fence spells it.
///
/// Nothing in the gate compiles a README fence, so the example is kept
/// compiled here and the fence is pinned to this copy by text: the two cannot
/// drift apart, and a reader who pastes the README gets code that builds.
/// The replay half runs for real — the committed cassette is on disk and the
/// transport never reaches a network; the recording half needs a live key and
/// is compiled, not run.
#[cfg(feature = "openai")]
#[allow(unused)]
#[tokio::test]
async fn the_readme_record_and_replay_example_compiles() {
    // <readme-example>
    use futures::StreamExt;
    use loopctl::api::{ApiClient, StreamRequest};
    use loopctl::cassette::{Cassette, RecordingTransport, ReplayTransport};
    use loopctl::provider::OpenAiClient;
    use loopctl::provider::transport::ReqwestTransport;
    use loopctl::stream::{DeltaPart, StreamEvent};
    use loopctl::transport::HttpTransport;
    use std::sync::Arc;

    /// One chat completion, as every example below sends it.
    fn request() -> StreamRequest {
        StreamRequest::new(vec![loopctl::message::Message::user(
            "Say hello in exactly 3 words.",
        )])
    }

    /// The assistant's text from one streamed completion, polled to its end.
    async fn answer(client: &OpenAiClient, request: &StreamRequest) -> String {
        let mut text = String::new();
        let mut stream = client.stream_messages(request);
        while let Some(event) = stream.next().await {
            if let StreamEvent::IndexedDelta(delta) = event.expect("every event arrives")
                && let DeltaPart::Text { text: chunk } = &delta.delta
            {
                text.push_str(chunk);
            }
        }
        text
    }

    /// Replay a committed cassette: no network, dummy credentials, every request
    /// matched by bytes. The committed cassettes live in the loopctl repository
    /// under `tests/cassettes/<provider>/`; copy the one you want into your crate
    /// before running this.
    async fn replay_committed() -> String {
        let replay = Arc::new(
            ReplayTransport::from_path("tests/cassettes/openai/minimal_text.yaml")
                .expect("the cassette reads"),
        );
        let offline = OpenAiClient::builder()
            .with_api_key(loopctl::cassette::CASSETTE_KEY)
            .with_base_url("http://cassette.local/v1")
            .with_model("gpt-4.1-mini")
            .with_stream_usage(true)
            .with_transport(replay)
            .build()
            .expect("the client builds");
        answer(&offline, &request()).await
    }

    /// Record a live session: the client's own carrier inside (`ReqwestTransport`),
    /// the cassette written once the transport and every body it handed out are
    /// dropped — so the stream is read to its end and the client dropped here,
    /// before anything reads the file.
    async fn record_live() -> String {
        let inner: Arc<dyn HttpTransport> = Arc::new(ReqwestTransport::new(reqwest::Client::new()));
        let path = "tests/cassettes/openai/my_scenario.yaml";
        let recording = RecordingTransport::to_file(Arc::clone(&inner), path);
        let recording: Arc<dyn HttpTransport> = Arc::new(recording);
        let live = OpenAiClient::builder()
            .with_api_key(std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY is set"))
            .with_transport(Arc::clone(&recording))
            .build()
            .expect("the client builds");
        let text = answer(&live, &request()).await;
        drop(live);
        drop(recording);
        text
    }

    /// Or let the environment decide for both: unset is no cassette at all,
    /// `LOOPCTL_CASSETTE=record` records, `LOOPCTL_CASSETTE=replay` replays.
    /// With neither set, the client's own carrier is what gets installed.
    fn env_chosen(inner: Arc<dyn HttpTransport>) -> Arc<dyn HttpTransport> {
        Cassette::from_env(
            "tests/cassettes/openai/my_scenario.yaml",
            Some(Arc::clone(&inner)),
        )
        .expect("the cassette reads")
        .unwrap_or(inner)
    }
    // </readme-example>

    let replayed = replay_committed().await;
    assert!(
        replayed.contains("Hello"),
        "the README's replay example streams the recorded answer: {replayed:?}"
    );

    // With the switch unset, the example's env_chosen installs the client's
    // own carrier rather than panicking — the documented default. Unsetting
    // it here would be a write this process's other tests may be reading
    // across, so the child below is spawned without the variable and runs
    // this same test for that one assertion. (The set-switch branch is
    // `Cassette::from_env`, pinned by
    // `test_from_env_is_off_by_default_and_replay_without_inner`.)
    const CHILD: &str = "LOOPCTL_TEST_README_SWITCH_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let inner: Arc<dyn HttpTransport> = sse_carrier(sse_chunks());
        assert_eq!(
            env_chosen(Arc::clone(&inner)).name(),
            "scripted",
            "unset LOOPCTL_CASSETTE hands back the inner carrier"
        );
        return;
    }
    let status =
        std::process::Command::new(std::env::current_exe().expect("the test binary has a path"))
            .args(["--exact", "the_readme_record_and_replay_example_compiles"])
            .env(CHILD, "1")
            .env_remove("LOOPCTL_CASSETTE")
            .status()
            .expect("the child test binary runs");
    assert!(
        status.success(),
        "the unset-switch fallback held in the child; its output is above"
    );

    let readme = include_str!("../README.md");
    let section = readme
        .split("### Record and replay")
        .nth(1)
        .expect("the README has the section");
    let fence = section
        .split("```rust,no_run\n")
        .nth(1)
        .expect("the section opens a rust,no_run fence")
        .split("\n```")
        .next()
        .expect("the fence closes");
    let here = include_str!("cassette_transport.rs");
    let copy = here
        .split("// <readme-example>\n")
        .nth(1)
        .expect("the compiled copy opens")
        .split("// </readme-example>")
        .next()
        .expect("the compiled copy closes");
    let normalize = |text: &str| {
        text.lines()
            .map(str::trim_start)
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(
        normalize(copy),
        normalize(fence),
        "the README fence and the compiled copy are the same code"
    );
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn test_openai_client_replays_a_cassette_end_to_end() {
    use loopctl::api::ApiClient;

    let cassette = root().join("tests/cassettes/openai/minimal_text.yaml");
    let replay: Arc<dyn HttpTransport> =
        Arc::new(ReplayTransport::from_path(&cassette).expect("the committed cassette reads"));
    let client = loopctl::provider::OpenAiClient::builder()
        .with_api_key(CASSETTE_KEY)
        .with_base_url("http://cassette.local/v1")
        .with_model("gpt-4.1-mini")
        .with_stream_usage(true)
        .with_transport(replay)
        .build()
        .expect("the client builds");
    let request = loopctl::api::StreamRequest::new(vec![loopctl::message::Message::user(
        "Say hello in exactly 3 words.",
    )]);
    let mut stream = client.stream_messages(&request);
    let mut text = String::new();
    while let Some(event) = stream.next().await {
        if let loopctl::stream::StreamEvent::IndexedDelta(delta) =
            event.expect("every event replays")
            && let loopctl::stream::DeltaPart::Text { text: chunk } = &delta.delta
        {
            text.push_str(chunk);
        }
    }
    let recorded = loopctl::cassette::CassetteFile::read(&cassette).expect("the cassette reads");
    let recorded_body = recorded.interactions[0]
        .then
        .body
        .as_deref()
        .expect("a body");
    let recorded_text: Vec<String> = recorded_body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|payload| *payload != "[DONE]")
        .filter_map(|payload| serde_json::from_str::<serde_json::Value>(payload).ok())
        .filter_map(|frame| {
            frame["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_string)
        })
        .collect::<Vec<String>>();
    assert_eq!(
        text,
        recorded_text.concat(),
        "the client streams the recorded answer, offline"
    );
    assert!(!text.is_empty(), "the recorded answer says something");
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn test_bare_loop_runs_offline_against_a_cassette() {
    use std::pin::Pin;

    use loopctl::engine::RunConfig;
    use loopctl::engine::core::Loop;
    use loopctl::tool::{Tool, ToolContext, ToolError, ToolOutput, ToolSchema};
    use loopctl::{config::SessionConfig, engine::BareLoop, tool::ToolRegistry};

    /// The scenario's fixed tool, as the committed cassettes script it.
    ///
    /// It answers `42` whatever it is asked, so the recorded second turn's
    /// request is the same on every run.
    struct GetWeather;

    impl Tool for GetWeather {
        fn name(&self) -> &str {
            "get_weather"
        }
        fn description(&self) -> &str {
            "Get the current weather for a city."
        }
        fn schema(&self) -> ToolSchema {
            ToolSchema::new(
                "get_weather",
                "Get the current weather for a city.",
                serde_json::json!({
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"]
                }),
            )
        }
        fn call(
            &self,
            _input: serde_json::Value,
            _ctx: &ToolContext,
        ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + '_>> {
            Box::pin(async move { Ok(ToolOutput::text("42")) })
        }
    }

    let directory = scratch();
    let path = directory.path().join("openai").join("two_turns.yaml");
    let recorded = |scenario: &str| {
        let file = loopctl::cassette::CassetteFile::read(
            root()
                .join("tests/cassettes/openai")
                .join(format!("{scenario}.yaml")),
        )
        .expect("a committed cassette reads");
        file.interactions[0].then.body.clone().expect("a body")
    };
    let tool_call = recorded("tool_call_lifecycle");
    let answer = recorded("minimal_text");
    // Before its first turn the client probes the wire twice — a thinking
    // probe and a model listing — and takes an empty answer from each. They
    // are exchanges like any other: recorded ahead of the turns, replayed
    // ahead of them.
    let scripted: Arc<dyn HttpTransport> = ScriptedTransport::shared(vec![
        Scripted::ok(""),
        Scripted::ok(""),
        Scripted {
            status: 200,
            headers: vec![Header::new("content-type", "text/event-stream")],
            body: Body::Chunks(vec![tool_call.into_bytes()]),
        },
        Scripted {
            status: 200,
            headers: vec![Header::new("content-type", "text/event-stream")],
            body: Body::Chunks(vec![answer.into_bytes()]),
        },
    ]);

    let run_once = |transport: Arc<dyn HttpTransport>| async move {
        let client = loopctl::provider::OpenAiClient::builder()
            .with_api_key(CASSETTE_KEY)
            .with_base_url("http://cassette.local/v1")
            .with_model("gpt-4.1")
            .with_stream_usage(true)
            .with_transport(transport)
            .build()
            .expect("the client builds");
        let registry = ToolRegistry::new();
        registry.register(GetWeather);
        let mut agent = BareLoop::new(Arc::new(client), registry, SessionConfig::default());
        agent
            .run(
                "Use the get_weather tool to check the weather in Paris.",
                &RunConfig::default(),
            )
            .await
            .expect("the two-turn run completes")
    };

    let recorded_run = run_once(Arc::new(RecordingTransport::to_file(scripted, &path))).await;
    assert_eq!(
        recorded_run.turns.len(),
        2,
        "a tool-call turn, then the answer"
    );
    let cassette = loopctl::cassette::CassetteFile::read(&path)
        .expect("dropping the recording transport wrote the cassette");
    let chat_exchanges = cassette
        .interactions
        .iter()
        .filter(|interaction| interaction.when.path.as_deref() == Some("/v1/chat/completions"))
        .count();
    assert_eq!(
        chat_exchanges,
        2,
        "one chat exchange per turn, after the client's probes: {} recorded",
        cassette.interactions.len()
    );

    let replayed_run = run_once(Arc::new(
        ReplayTransport::from_path(&path).expect("the cassette reads back"),
    ))
    .await;
    assert_eq!(replayed_run.turns.len(), 2);
    assert_eq!(
        replayed_run.output.as_deref(),
        recorded_run.output.as_deref(),
        "the replayed run answers exactly what the recorded run did"
    );
    assert!(
        replayed_run
            .output
            .as_deref()
            .is_some_and(|text| !text.is_empty())
    );
}

#[tokio::test]
async fn test_a_response_within_the_recording_cap_records_whole() {
    let directory = scratch();
    let path = directory.path().join("openai").join("within-cap.yaml");
    let chunks = sse_chunks();
    let total: usize = chunks.iter().map(Vec::len).sum();
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(sse_carrier(sse_chunks()), Arc::clone(&recorder))
        .with_max_response_bytes(total);
    let mut response = recording
        .send(chat_request("{}"))
        .await
        .expect("the inner carrier answers");
    let received = read_body(&mut response).await;
    assert_eq!(
        received.len(),
        total,
        "the caller still receives every byte within the cap"
    );
    assert_eq!(recorder.refusals(), 0, "a body at the cap records whole");
    recorder.write(&path).expect("a clean cassette writes");

    let replayed = ReplayTransport::from_path(&path).expect("the cassette reads back");
    let mut served = replayed
        .send(replay_request("{}"))
        .await
        .expect("the recorded request replays");
    let body = read_body(&mut served).await;
    assert!(
        String::from_utf8_lossy(&body).contains("[DONE]"),
        "the replayed body is the one recorded whole at the cap"
    );
}

#[tokio::test]
async fn test_a_response_past_the_recording_cap_is_refused_while_the_caller_gets_every_chunk() {
    let chunks = sse_chunks();
    let total: usize = chunks.iter().map(Vec::len).sum();
    let cap = total.saturating_sub(1);
    let recorder = Arc::new(Recorder::new("openai"));
    let recording = RecordingTransport::new(sse_carrier(sse_chunks()), Arc::clone(&recorder))
        .with_max_response_bytes(cap);
    let mut response = recording
        .send(chat_request("{}"))
        .await
        .expect("the inner carrier answers");
    let mut received = Vec::new();
    while let Some(chunk) = response.body.next().await {
        received.push(chunk.expect("every chunk reads"));
    }
    assert_eq!(
        received, chunks,
        "the caller's stream is untouched by the recording cap"
    );
    assert!(
        recorder.is_empty(),
        "no truncated exchange is recorded as the whole body"
    );
    assert_eq!(
        recorder.refusals(),
        1,
        "the lost exchange is counted as a refusal"
    );
    let directory = scratch();
    let path = directory.path().join("openai").join("over-cap.yaml");
    assert!(
        recorder.write(&path).is_err(),
        "a capture that lost an exchange refuses to publish"
    );
    assert!(!path.exists(), "and nothing was written at the path");
}

#[tokio::test]
async fn test_sequential_replay_walks_identical_requests_through_the_recorded_sequence() {
    let directory = scratch();
    let path = directory.path().join("openai").join("retry-sequence.yaml");
    let recorder = Recorder::new("openai");
    let request = chat_request("{}");
    let json = [Header::new("content-type", "application/json")];
    recorder
        .record(&request, 429, &json, br#"{"error":"rate limited"}"#)
        .expect("the first exchange records");
    recorder
        .record(&request, 200, &json, br#"{"ok":true}"#)
        .expect("the second exchange records");
    recorder.write(&path).expect("the cassette writes");

    let first_match = ReplayTransport::from_path(&path).expect("the cassette reads back");
    let mut a = first_match
        .send(replay_request("{}"))
        .await
        .expect("the first call serves");
    assert_eq!(a.status, 429);
    read_body(&mut a).await;
    let mut b = first_match
        .send(replay_request("{}"))
        .await
        .expect("the second call serves");
    assert_eq!(
        b.status, 429,
        "first-match answers every identical request with the first recorded match"
    );
    read_body(&mut b).await;

    let sequential = ReplayTransport::from_path(&path)
        .expect("the cassette reads back")
        .with_policy(ReplayPolicy::Sequential);
    let mut first = sequential
        .send(replay_request("{}"))
        .await
        .expect("the recorded 429 serves first");
    assert_eq!(first.status, 429);
    read_body(&mut first).await;
    let mut second = sequential
        .send(replay_request("{}"))
        .await
        .expect("the recorded 200 serves next");
    assert_eq!(second.status, 200);
    read_body(&mut second).await;
    let exhausted = expect_miss(
        sequential.send(replay_request("{}")).await,
        "the sequence is spent, so the next identical request misses",
    );
    assert!(
        exhausted.to_string().contains("already been served"),
        "the miss names the spent sequence: {exhausted}"
    );
}

#[test]
fn test_identical_requests_arriving_together_never_share_one_recorded_answer() {
    const REQUESTS: usize = 16;
    const ROUNDS: usize = 200;
    let directory = scratch();
    let path = directory.path().join("openai").join("retry-sequence.yaml");
    let recorder = Recorder::new("openai");
    let json = [Header::new("content-type", "application/json")];
    recorder
        .record(
            &chat_request("{}"),
            429,
            &json,
            br#"{"error":"rate limited"}"#,
        )
        .expect("the first exchange records");
    recorder
        .record(&chat_request("{}"), 200, &json, br#"{"ok":true}"#)
        .expect("the second exchange records");
    recorder.write(&path).expect("the cassette writes");

    // Each round releases the same number of identical requests at one
    // barrier against a fresh sequential transport, so they all reach the
    // match loop together: exactly two of them may be answered, once each.
    let mut shared_rounds = 0_usize;
    let mut overserved = Vec::new();
    for round in 0..ROUNDS {
        let transport = Arc::new(
            ReplayTransport::from_path(&path)
                .expect("the cassette reads back")
                .with_policy(ReplayPolicy::Sequential),
        );
        let barrier = Arc::new(std::sync::Barrier::new(REQUESTS));
        let handles: Vec<_> = (0..REQUESTS)
            .map(|_| {
                let transport = Arc::clone(&transport);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    let request = replay_request("{}");
                    barrier.wait();
                    futures::executor::block_on(transport.send(request))
                        .ok()
                        .map(|response| response.status)
                })
            })
            .collect();
        let mut served: Vec<u16> = handles
            .into_iter()
            .filter_map(|handle| handle.join().expect("a request thread finishes"))
            .collect();
        served.sort_unstable();
        if served != [200, 429] {
            shared_rounds += 1;
            overserved.push((round, served));
        }
    }
    assert_eq!(
        shared_rounds, 0,
        "each recorded answer goes to exactly one of the {REQUESTS} requests; {shared_rounds} of {ROUNDS} rounds answered more: {overserved:?}"
    );
}

#[tokio::test]
async fn test_an_exchange_that_overflows_the_cap_and_then_fails_is_refused_once() {
    let recorder = Arc::new(Recorder::new("openai"));
    let failing: Arc<dyn HttpTransport> = Arc::new(FailingCarrier {
        chunks: sse_chunks()[..1].to_vec(),
    });
    let recording =
        RecordingTransport::new(failing, Arc::clone(&recorder)).with_max_response_bytes(0);
    let mut response = recording
        .send(chat_request("{}"))
        .await
        .expect("the carrier answers its head");
    while let Some(_item) = response.body.next().await {}
    assert_eq!(
        recorder.refusals(),
        1,
        "the cap and the carrier's failure lost one exchange between them, so they count once"
    );
}

#[tokio::test]
async fn test_an_exchange_that_fails_and_then_overflows_the_cap_is_refused_once() {
    let recorder = Arc::new(Recorder::new("openai"));
    let failing: Arc<dyn HttpTransport> = Arc::new(ItemsCarrier {
        chunks: sse_chunks()[..1].to_vec(),
        error_first: true,
    });
    let recording =
        RecordingTransport::new(failing, Arc::clone(&recorder)).with_max_response_bytes(0);
    let mut response = recording
        .send(chat_request("{}"))
        .await
        .expect("the carrier answers its head");
    let mut seen = Vec::new();
    while let Some(item) = response.body.next().await {
        seen.push(item.err().map(|_| "error").unwrap_or("chunk"));
    }
    assert_eq!(
        seen,
        ["error", "chunk"],
        "the failure and the chunk still reach the caller, in order"
    );
    assert_eq!(
        recorder.refusals(),
        1,
        "whichever comes first, the cap and the carrier's failure count once"
    );
}

#[tokio::test]
async fn test_an_unpolled_replay_answer_is_not_spent() {
    let directory = scratch();
    let path = directory.path().join("openai").join("retry-sequence.yaml");
    let recorder = Recorder::new("openai");
    let json = [Header::new("content-type", "application/json")];
    recorder
        .record(
            &chat_request("{}"),
            429,
            &json,
            br#"{"error":"rate limited"}"#,
        )
        .expect("the first exchange records");
    recorder
        .record(&chat_request("{}"), 200, &json, br#"{"ok":true}"#)
        .expect("the second exchange records");
    recorder.write(&path).expect("the cassette writes");
    let sequential = ReplayTransport::from_path(&path)
        .expect("the cassette reads back")
        .with_policy(ReplayPolicy::Sequential);

    // Like a never-polled send on the recording side, a replay nobody
    // polls has served nothing: the answer it took goes back to the
    // sequence when the future is dropped.
    drop(sequential.send(replay_request("{}")));
    let mut first = sequential
        .send(replay_request("{}"))
        .await
        .expect("the next send serves");
    assert_eq!(
        first.status, 429,
        "the dropped send did not spend the first answer"
    );
    read_body(&mut first).await;
    let mut second = sequential
        .send(replay_request("{}"))
        .await
        .expect("the second call serves");
    assert_eq!(second.status, 200, "and the sequence goes on from there");
    read_body(&mut second).await;
    let exhausted = expect_miss(
        sequential.send(replay_request("{}")).await,
        "the sequence is spent, so the next identical request misses",
    );
    assert!(
        exhausted.to_string().contains("already been served"),
        "the miss names the spent sequence: {exhausted}"
    );
}

#[tokio::test]
async fn test_a_sequential_answer_whose_body_is_dropped_unread_stays_spent() {
    let directory = scratch();
    let path = directory.path().join("openai").join("two-answers.yaml");
    let recorder = Recorder::new("openai");
    let json = [Header::new("content-type", "application/json")];
    recorder
        .record(
            &chat_request("{}"),
            429,
            &json,
            br#"{"error":"rate limited"}"#,
        )
        .expect("the first exchange records");
    recorder
        .record(&chat_request("{}"), 200, &json, br#"{"ok":true}"#)
        .expect("the second exchange records");
    recorder.write(&path).expect("the cassette writes");
    let sequential = ReplayTransport::from_path(&path)
        .expect("the cassette reads back")
        .with_policy(ReplayPolicy::Sequential);

    // Taken is final: the send was polled, so the lookup ran and the first
    // answer was taken, and dropping the response without reading its body
    // cannot put it back — the recording made one answer per attempt, and
    // a retry layer consumes exactly that many, read or not.
    let unread = sequential
        .send(replay_request("{}"))
        .await
        .expect("the first send serves");
    assert_eq!(unread.status, 429);
    drop(unread);
    let mut second = sequential
        .send(replay_request("{}"))
        .await
        .expect("the next identical request walks on to the second answer");
    assert_eq!(
        second.status, 200,
        "the unread first answer is not served again"
    );
    read_body(&mut second).await;
    let exhausted = expect_miss(
        sequential.send(replay_request("{}")).await,
        "two attempts spent two answers, read or not",
    );
    assert!(
        exhausted.to_string().contains("already been served"),
        "the miss names the spent sequence: {exhausted}"
    );
}

#[tokio::test]
async fn test_an_overlapping_send_polled_after_its_sibling_is_dropped_gets_the_restored_answer() {
    let directory = scratch();
    let path = directory.path().join("openai").join("one-answer.yaml");
    let recorder = Recorder::new("openai");
    let json = [Header::new("content-type", "application/json")];
    recorder
        .record(
            &chat_request("{}"),
            429,
            &json,
            br#"{"error":"rate limited"}"#,
        )
        .expect("the only exchange records");
    recorder.write(&path).expect("the cassette writes");
    let sequential = ReplayTransport::from_path(&path)
        .expect("the cassette reads back")
        .with_policy(ReplayPolicy::Sequential);

    // A send takes its answer when it is polled, not when it is prepared.
    // With one recorded answer, a second send prepared while the first
    // exists has nothing left to take; were its miss fixed at construction
    // it would report exhaustion for good, even after the first was dropped
    // unpolled and the answer was never taken by anyone.
    let first = sequential.send(replay_request("{}"));
    let second = sequential.send(replay_request("{}"));
    drop(first);
    let mut answer = second
        .await
        .expect("the second send serves once the first is gone");
    assert_eq!(
        answer.status, 429,
        "the lookup happened on the first poll, so the answer the dropped send never took is still there"
    );
    read_body(&mut answer).await;
    let exhausted = expect_miss(
        sequential.send(replay_request("{}")).await,
        "the sequence is spent, so the next identical request misses",
    );
    assert!(
        exhausted.to_string().contains("already been served"),
        "the miss names the spent sequence: {exhausted}"
    );
}

#[tokio::test]
async fn test_finish_checked_hands_over_only_a_complete_capture_in_one_read() {
    // The in-memory handoff: a host that hands a live recording straight to
    // replay cannot certify it with `refusals()` then `finish()`, since a
    // refusal may land between the two reads. `finish_checked` is one read.
    let recorder = Arc::new(Recorder::new("openai"));
    let json = [Header::new("content-type", "application/json")];
    recorder
        .record(&chat_request("{}"), 200, &json, b"ok")
        .expect("a text exchange records");
    let clean = recorder
        .finish_checked()
        .expect("a capture with no refusals hands over");
    assert_eq!(clean.interactions.len(), 1);
    assert_eq!(
        clean,
        recorder.finish(),
        "and it is the same file finish would have given a host that inspects it"
    );
    let replay = ReplayTransport::from_file(clean, "openai/handoff");
    let mut served = replay
        .send(replay_request("{}"))
        .await
        .expect("the handed-over cassette replays");
    assert_eq!(read_body(&mut served).await, b"ok");

    let failing: Arc<dyn HttpTransport> = Arc::new(FailingCarrier {
        chunks: sse_chunks()[..1].to_vec(),
    });
    let mut response = RecordingTransport::new(failing, Arc::clone(&recorder))
        .send(chat_request("{}"))
        .await
        .expect("the carrier answers its head");
    while let Some(_item) = response.body.next().await {}
    assert_eq!(recorder.refusals(), 1, "the carrier's failure counted");
    match recorder.finish_checked() {
        Err(CassetteError::IncompleteCapture { refused: 1 }) => {}
        other => panic!("a refused capture refuses the handoff by name: {other:?}"),
    }
    assert_eq!(
        recorder.finish().interactions.len(),
        1,
        "finish still hands the file to a host that will inspect it"
    );
}

#[tokio::test]
async fn test_finish_checked_refuses_a_secret_the_write_would_refuse() {
    // `write` scans the serialized cassette before anything touches a
    // filesystem. The checked handoff used to skip that scan, so a host could
    // obtain — and replay — body text `write` refuses. "Checked" is now both
    // of `write`'s checks: a response carrying a key is refused by name, with
    // the findings `write` reports, while `finish` still returns the file to
    // a host that inspects it; a capture without a secret hands over and
    // replays as before.
    let recorder = Arc::new(Recorder::new("openai"));
    let sse = [Header::new("content-type", "text/event-stream")];
    recorder
        .record(
            &chat_request("{}"),
            200,
            &sse,
            b"the server echoed: sk-abcdefghijklmnopqrstuvwxyz0123",
        )
        .expect("a text exchange records");
    let directory = scratch();
    let path = directory.path().join("openai").join("secret.yaml");
    let findings = |error: CassetteError| match error {
        CassetteError::Secrets(findings) => findings,
        other => panic!("a secret refuses by name: {other:?}"),
    };
    let written = recorder
        .write(&path)
        .expect_err("the write refuses a cassette that carries a secret");
    let handed = recorder
        .finish_checked()
        .expect_err("the checked handoff refuses the same cassette");
    assert_eq!(
        findings(handed),
        findings(written),
        "with the findings the write reports"
    );
    assert!(!path.exists(), "and the write published nothing");
    assert_eq!(
        recorder.finish().interactions.len(),
        1,
        "finish still hands the file to a host that will inspect it"
    );

    let clean = Recorder::new("openai");
    clean
        .record(&chat_request("{}"), 200, &sse, b"nothing secret here")
        .expect("a text exchange records");
    let handed = clean
        .finish_checked()
        .expect("a capture without a secret hands over");
    let replay = ReplayTransport::from_file(handed, "openai/handoff");
    let mut served = replay
        .send(replay_request("{}"))
        .await
        .expect("the handed-over cassette replays");
    assert_eq!(read_body(&mut served).await, b"nothing secret here");
}
