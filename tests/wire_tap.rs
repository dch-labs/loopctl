//! The wire tap over the in-process wire server: every exchange as it
//! happens, credentials redacted, bodies as received.
//!
//! A host installs a [`WireTap`] with `with_wire_tap` and the client
//! reports each exchange — the request's head and body bytes as sent, the
//! response's head, each streamed frame as it arrived, and one summary at
//! the end. These pins drive real clients against a local server that
//! records the exact request bytes it received, so the tap's word about
//! what left can be checked against the wire itself rather than against
//! the client's own account of it.
//!
//! Bedrock's wire cannot be pointed at a local server (its host is the
//! signed AWS endpoint), so its pin — raw frames as chunks with an empty
//! `event` — lives beside its decoder in `src/provider/bedrock.rs` as
//! `a_bedrock_exchange_is_tapped_with_raw_frames`.
//!
//! Run: `cargo test --features wire-tap,openai,anthropic,gemini --test wire_tap`

#![cfg(all(
    feature = "wire-tap",
    feature = "openai",
    feature = "anthropic",
    feature = "gemini"
))]
#![allow(
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing
)]

use std::sync::{Arc, Mutex};

use futures::StreamExt as _;
use loopctl::api::ApiClient;
use loopctl::api::StreamRequest;
use loopctl::message::Message;
use loopctl::provider::wire::{
    REDACTED_QUERY_VALUE, WireChunk, WireExchange, WireExchangeId, WireHeader, WireOutcome,
    WireRequestHead, WireResponseHead, WireTap,
};
use loopctl::provider::{AnthropicClient, GeminiClient, OpenAiClient};
use loopctl::stream::StreamEvent;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::{TcpListener, TcpStream};

/// One request as the tap saw it.
#[derive(Debug, Clone)]
struct SeenRequest {
    exchange: WireExchangeId,
    method: String,
    url: String,
    headers: Vec<(String, Option<String>)>,
    body: Vec<u8>,
}

/// One response head as the tap saw it.
#[derive(Debug, Clone)]
struct SeenResponse {
    exchange: WireExchangeId,
    status: u16,
    headers: Vec<(String, Option<String>)>,
}

/// One frame as the tap saw it.
#[derive(Debug, Clone)]
struct SeenChunk {
    exchange: WireExchangeId,
    event: String,
    data: Vec<u8>,
}

/// One exchange end as the tap saw it.
#[derive(Debug, Clone)]
struct SeenEnd {
    exchange: WireExchangeId,
    bytes_out: u64,
    bytes_in: u64,
    outcome: WireOutcome,
}

/// A tap that keeps everything it saw, in the order it saw it.
#[derive(Default)]
struct Recording {
    log: Mutex<Vec<String>>,
    requests: Mutex<Vec<SeenRequest>>,
    responses: Mutex<Vec<SeenResponse>>,
    chunks: Mutex<Vec<SeenChunk>>,
    ends: Mutex<Vec<SeenEnd>>,
}

impl Recording {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn note(&self, entry: String) {
        self.log.lock().expect("log lock").push(entry);
    }

    fn seen_header(name: &str, value: &WireHeader<'_>) -> (String, Option<String>) {
        let seen = match value {
            WireHeader::Redacted => None,
            WireHeader::Value(bytes) => Some(String::from_utf8_lossy(bytes).into_owned()),
        };
        (name.to_string(), seen)
    }
}

impl WireTap for Recording {
    fn on_request(&self, exchange: WireExchangeId, head: WireRequestHead<'_>) {
        self.note(format!("request {exchange:?}"));
        self.requests
            .lock()
            .expect("requests lock")
            .push(SeenRequest {
                exchange,
                method: head.method.to_string(),
                url: head.url.into_owned(),
                headers: head
                    .headers
                    .iter()
                    .map(|(name, value)| Self::seen_header(name, value))
                    .collect(),
                body: head.body.to_vec(),
            });
    }

    fn on_response(&self, exchange: WireExchangeId, head: WireResponseHead<'_>) {
        self.note(format!("response {exchange:?}"));
        self.responses
            .lock()
            .expect("responses lock")
            .push(SeenResponse {
                exchange,
                status: head.status,
                headers: head
                    .headers
                    .iter()
                    .map(|(name, value)| Self::seen_header(name, value))
                    .collect(),
            });
    }

    fn on_chunk(&self, exchange: WireExchangeId, chunk: WireChunk<'_>) {
        self.note(format!("chunk {exchange:?}"));
        self.chunks.lock().expect("chunks lock").push(SeenChunk {
            exchange,
            event: chunk.event.to_string(),
            data: chunk.data.to_vec(),
        });
    }

    fn on_exchange_end(&self, exchange: WireExchangeId, summary: WireExchange) {
        self.note(format!("end {exchange:?}"));
        self.ends.lock().expect("ends lock").push(SeenEnd {
            exchange,
            bytes_out: summary.bytes_out,
            bytes_in: summary.bytes_in,
            outcome: summary.outcome,
        });
    }
}

/// The recording as the trait object a builder takes.
fn as_tap(recording: &Arc<Recording>) -> Arc<dyn WireTap> {
    let clone: Arc<Recording> = Arc::clone(recording);
    clone
}

/// A local server answering every request with one canned response and
/// recording the exact request bytes it received.
struct WireServer {
    base_url: String,
    received: Arc<Mutex<Vec<Vec<u8>>>>,
}

/// Serve `body` with `status` and `headers` to `count` requests.
async fn serve(status: u16, headers: &[(&str, &str)], body: &str, count: usize) -> WireServer {
    serve_bytes(status, headers, body.as_bytes().to_vec(), count).await
}

/// [`serve`] over raw bytes, for a body that is not UTF-8.
async fn serve_bytes(
    status: u16,
    headers: &[(&str, &str)],
    body: Vec<u8>,
    count: usize,
) -> WireServer {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("an ephemeral port binds");
    let addr = listener.local_addr().expect("a bound address");
    let mut head = format!("HTTP/1.1 {status} X\r\nContent-Length: {}\r\n", body.len());
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("Connection: close\r\n\r\n");
    let mut response = head.into_bytes();
    response.extend_from_slice(&body);
    let received = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&received);
    tokio::spawn(async move {
        for _ in 0..count {
            let (mut sock, _) = listener.accept().await.expect("a client arrives");
            let raw = read_request(&mut sock).await;
            recorded.lock().expect("received lock").push(raw);
            sock.write_all(&response).await.expect("the answer leaves");
            sock.flush().await.expect("the answer flushes");
        }
    });
    WireServer {
        base_url: format!("http://{addr}"),
        received,
    }
}

/// Serve each request with the first route whose path appears in its
/// request line, for an endpoint that answers its routes differently.
///
/// Each route is `(path, status, body)`; a request matching no route gets
/// the first.
async fn serve_routing(routes: &[(&str, u16, &str)], count: usize) -> WireServer {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("an ephemeral port binds");
    let addr = listener.local_addr().expect("a bound address");
    let answers: Vec<(String, Vec<u8>)> = routes
        .iter()
        .map(|(path, status, body)| {
            let head = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            ((*path).to_string(), head.into_bytes().into_iter().chain(body.as_bytes().iter().copied()).collect())
        })
        .collect();
    let received = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&received);
    tokio::spawn(async move {
        for _ in 0..count {
            let (mut sock, _) = listener.accept().await.expect("a client arrives");
            let raw = read_request(&mut sock).await;
            recorded.lock().expect("received lock").push(raw.clone());
            let line = request_line(&raw);
            let response = answers
                .iter()
                .find(|(path, _)| line.contains(path.as_str()))
                .map_or_else(|| answers[0].1.clone(), |(_, response)| response.clone());
            sock.write_all(&response).await.expect("the answer leaves");
            sock.flush().await.expect("the answer flushes");
        }
    });
    WireServer {
        base_url: format!("http://{addr}"),
        received,
    }
}

/// Read one HTTP/1.1 request — head plus the `Content-Length` body — off
/// `sock`, returning the raw bytes.
async fn read_request(sock: &mut TcpStream) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 4096];
    loop {
        if let Some(head_end) = buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|at| at + 4)
        {
            let head = String::from_utf8_lossy(&buf[..head_end]).to_ascii_lowercase();
            let content_length = head
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())?
                })
                .unwrap_or(0);
            if buf.len() >= head_end + content_length {
                return buf;
            }
        }
        let n = sock.read(&mut chunk).await.unwrap_or(0);
        if n == 0 {
            return buf;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
}

/// The body of a recorded request: everything after the blank line.
fn body_of(raw: &[u8]) -> &[u8] {
    let head_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map_or(raw.len(), |at| at + 4);
    &raw[head_end..]
}

/// The first line of a recorded request: method and target.
fn request_line(raw: &[u8]) -> String {
    String::from_utf8_lossy(raw)
        .lines()
        .next()
        .unwrap_or("")
        .to_string()
}

/// An OpenAI chat client over `server`, reporting to `tap`.
fn openai_tapped(server: &WireServer, tap: &Arc<Recording>) -> OpenAiClient {
    OpenAiClient::builder()
        .with_api_key("sk-wire-secret")
        .with_base_url(format!("{}/v1", server.base_url))
        .with_model("wire-model")
        .with_wire_tap(as_tap(tap))
        .build()
        .expect("the openai client builds")
}

/// An Anthropic Messages client over `server`, reporting to `tap`.
fn anthropic_tapped(server: &WireServer, tap: &Arc<Recording>) -> AnthropicClient {
    AnthropicClient::builder()
        .with_api_key("anthropic-wire-secret")
        .with_base_url(format!("{}/v1", server.base_url))
        .with_model("wire-model")
        .with_wire_tap(as_tap(tap))
        .build()
        .expect("the anthropic client builds")
}

/// A Gemini client over `server`, reporting to `tap`.
fn gemini_tapped(server: &WireServer, tap: &Arc<Recording>) -> GeminiClient {
    GeminiClient::builder()
        .with_api_key("gemini-wire-secret")
        .with_base_url(format!("{}/v1beta", server.base_url))
        .with_model("wire-model")
        .with_wire_tap(as_tap(tap))
        .build()
        .expect("the gemini client builds")
}

/// The tapped client of one wire, by the names the pins use.
fn tapped(provider: &str, server: &WireServer, tap: &Arc<Recording>) -> Box<dyn ApiClient> {
    [
        (
            "openai",
            Box::new(openai_tapped(server, tap)) as Box<dyn ApiClient>,
        ),
        ("anthropic", Box::new(anthropic_tapped(server, tap))),
        ("gemini", Box::new(gemini_tapped(server, tap))),
    ]
    .into_iter()
    .find(|(name, _)| *name == provider)
    .map(|(_, client)| client)
    .expect("the wire has a tapped client")
}

/// Each wire's model listing as its endpoint serves it, with the id the
/// client reports for the entry.
fn listings() -> [(&'static str, &'static str, &'static str); 3] {
    [
        (
            "openai",
            r#"{"data":[{"id":"gpt-wire","object":"model","owned_by":"openai"}]}"#,
            "gpt-wire",
        ),
        (
            "anthropic",
            r#"{"data":[{"id":"claude-wire","display_name":"Claude Wire","created_at":"2025-01-01T00:00:00Z"}],"has_more":false}"#,
            "claude-wire",
        ),
        (
            "gemini",
            r#"{"models":[{"name":"models/gemini-wire","displayName":"Gemini Wire"}]}"#,
            "gemini-wire",
        ),
    ]
}

/// A completed OpenAI chat answer, the non-streaming body.
fn openai_completion() -> String {
    serde_json::json!({
        "id": "chatcmpl-wire",
        "object": "chat.completion",
        "model": "wire-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    })
    .to_string()
}

/// A completed Anthropic Messages answer, the non-streaming body.
///
/// One text block and the usage the client maps; `stop_reason` ends the
/// message, as a served answer does.
fn anthropic_completion() -> String {
    serde_json::json!({
        "id": "msg_wire",
        "type": "message",
        "role": "assistant",
        "model": "wire-model",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {"input_tokens": 1, "output_tokens": 1}
    })
    .to_string()
}

/// A completed Gemini answer, the non-streaming body.
fn gemini_completion() -> String {
    serde_json::json!({
        "candidates": [{
            "content": {"parts": [{"text": "hi"}], "role": "model"},
            "finishReason": "STOP",
            "index": 0
        }],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2}
    })
    .to_string()
}

/// The OpenAI chat-completions SSE shape: a content delta, a finish, and
/// the sentinel — three frames.
fn openai_stream() -> String {
    concat!(
        "data: {\"id\":\"c1\",\"model\":\"wire-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hi\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"c1\",\"model\":\"wire-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n",
    )
    .to_string()
}

/// The Anthropic Messages SSE shape, five frames, each named by its event.
fn anthropic_stream() -> String {
    concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_w\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"wire-model\",\"content\":[],\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
    )
    .to_string()
}

/// The Gemini `streamGenerateContent` SSE shape: two data frames.
fn gemini_stream() -> String {
    concat!(
        "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}],\"role\":\"model\"},\"index\":0}]}\n\n",
        "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\" there\"}],\"role\":\"model\"},\"finishReason\":\"STOP\",\"index\":0}]}\n\n",
    )
    .to_string()
}

/// Drain a stream to its end, holding every error instead of unwinding.
async fn drain(
    stream: impl futures::Stream<
        Item = Result<loopctl::stream::StreamEvent, loopctl::api::error::ApiError>,
    >,
) -> Vec<Result<loopctl::stream::StreamEvent, loopctl::api::error::ApiError>> {
    futures::pin_mut!(stream);
    let mut items = Vec::new();
    while let Some(item) = stream.next().await {
        items.push(item);
    }
    items
}

#[tokio::test]
async fn a_post_reaches_the_tap_with_its_request_head_and_body() {
    let server = serve(
        200,
        &[("Content-Type", "application/json")],
        &openai_completion(),
        1,
    )
    .await;
    let tap = Recording::new();
    let client = openai_tapped(&server, &tap);
    client
        .create_message(&StreamRequest::new(vec![Message::user("hello")]))
        .await
        .expect("the completion answers");

    let requests = tap.requests.lock().expect("requests lock");
    assert_eq!(requests.len(), 1, "one exchange, one request: {requests:?}");
    let request = &requests[0];
    assert_eq!(request.method, "POST");
    assert!(
        request.url.ends_with("/chat/completions"),
        "the tap names the route: {}",
        request.url
    );
    let received = server.received.lock().expect("received lock");
    assert_eq!(received.len(), 1);
    let wire_body = body_of(&received[0]);
    assert_eq!(
        request.body, wire_body,
        "the body the tap reports is the body the server received"
    );
    assert!(
        request.body.starts_with(b"{") && request.body.ends_with(b"}"),
        "the body is the exact JSON bytes: {}",
        String::from_utf8_lossy(&request.body)
    );
}

#[tokio::test]
async fn a_credential_header_arrives_redacted() {
    let server = serve(
        200,
        &[
            ("Content-Type", "application/json"),
            ("x-api-key", "response-secret"),
            ("Set-Cookie", "session=response-secret"),
            ("x-request-id", "req_w"),
        ],
        &openai_completion(),
        1,
    )
    .await;
    let tap = Recording::new();
    let client = openai_tapped(&server, &tap);
    client
        .create_message(&StreamRequest::new(vec![Message::user("hello")]))
        .await
        .expect("the completion answers");

    let requests = tap.requests.lock().expect("requests lock");
    let request = &requests[0];
    let header = |name: &str| {
        request
            .headers
            .iter()
            .find(|(seen, _)| seen.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.clone())
    };
    assert_eq!(
        header("authorization"),
        Some(None),
        "the bearer credential arrives as Redacted: {:?}",
        request.headers
    );
    assert_eq!(
        header("content-type"),
        Some(Some("application/json".to_string())),
        "a content type is not a credential"
    );
    let responses = tap.responses.lock().expect("responses lock");
    let response = &responses[0];
    assert_eq!(
        response.exchange, request.exchange,
        "the response head carries its request's exchange id"
    );
    let response_header = |name: &str| {
        response
            .headers
            .iter()
            .find(|(seen, _)| seen.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.clone())
    };
    assert_eq!(response_header("x-api-key"), Some(None));
    assert_eq!(response_header("set-cookie"), Some(None));
    assert_eq!(response_header("x-request-id"), Some(Some("req_w".into())));
}

#[tokio::test]
async fn a_key_like_query_value_arrives_redacted() {
    let server = serve(
        200,
        &[("Content-Type", "application/json")],
        &openai_completion(),
        1,
    )
    .await;
    let tap = Recording::new();
    let client = OpenAiClient::builder()
        .with_api_key("sk-wire-secret")
        .with_base_url(format!(
            "{}/v1?model=wire-model&key=sk-wire-secret",
            server.base_url
        ))
        .with_model("wire-model")
        .with_wire_tap(as_tap(&tap))
        .build()
        .expect("the openai client builds");
    drop(
        client
            .create_message(&StreamRequest::new(vec![Message::user("hello")]))
            .await,
    );

    let requests = tap.requests.lock().expect("requests lock");
    let url = &requests[0].url;
    assert!(
        url.contains(&format!("key={REDACTED_QUERY_VALUE}")),
        "the key parameter keeps its name and loses its value: {url}"
    );
    assert!(
        url.contains("model=wire-model"),
        "every other parameter stays: {url}"
    );
    assert!(
        !url.contains("sk-wire-secret"),
        "the credential never reaches the host: {url}"
    );
    let received = server.received.lock().expect("received lock");
    assert!(
        request_line(&received[0]).contains("key=sk-wire-secret"),
        "the wire still carries the real key: {}",
        request_line(&received[0])
    );
}

#[tokio::test]
async fn a_streamed_response_yields_a_chunk_per_frame_and_one_exchange() {
    let cases: [(&str, usize, String); 3] = [
        ("openai", 3, openai_stream()),
        ("anthropic", 5, anthropic_stream()),
        ("gemini", 2, gemini_stream()),
    ];
    for (provider, frames, body) in cases {
        let server = serve(200, &[("Content-Type", "text/event-stream")], &body, 1).await;
        let tap = Recording::new();
        let request = StreamRequest::new(vec![Message::user("hello")]);
        match provider {
            "openai" => {
                let client = openai_tapped(&server, &tap);
                drain(client.stream_messages(&request)).await;
            }
            "anthropic" => {
                let client = AnthropicClient::builder()
                    .with_api_key("anthropic-wire-secret")
                    .with_base_url(format!("{}/v1", server.base_url))
                    .with_model("wire-model")
                    .with_wire_tap(as_tap(&tap))
                    .build()
                    .expect("the anthropic client builds");
                drain(client.stream_messages(&request)).await;
            }
            _ => {
                let client = GeminiClient::builder()
                    .with_api_key("gemini-wire-secret")
                    .with_base_url(format!("{}/v1beta", server.base_url))
                    .with_model("wire-model")
                    .with_wire_tap(as_tap(&tap))
                    .build()
                    .expect("the gemini client builds");
                drain(client.stream_messages(&request)).await;
            }
        }

        let chunks = tap.chunks.lock().expect("chunks lock");
        assert_eq!(
            chunks.len(),
            frames,
            "{provider}: one chunk per frame the provider's loop consumed"
        );
        let ids: Vec<WireExchangeId> = chunks.iter().map(|chunk| chunk.exchange).collect();
        assert!(
            ids.windows(2).all(|pair| pair[0] == pair[1]),
            "{provider}: every frame carries its exchange's id"
        );
        let ends = tap.ends.lock().expect("ends lock");
        assert_eq!(ends.len(), 1, "{provider}: one exchange, one end");
        assert_eq!(ends[0].outcome, WireOutcome::Succeeded, "{provider}");
        assert_eq!(
            ends[0].exchange, ids[0],
            "{provider}: the end joins the frames"
        );
        assert!(
            ends[0].bytes_in > 0,
            "{provider}: the frames count toward the exchange's bytes in"
        );
    }
}

#[tokio::test]
async fn a_streamed_chunk_is_the_whole_frame_as_it_arrived() {
    let server = serve(
        200,
        &[("Content-Type", "text/event-stream")],
        &anthropic_stream(),
        1,
    )
    .await;
    let tap = Recording::new();
    let client = AnthropicClient::builder()
        .with_api_key("anthropic-wire-secret")
        .with_base_url(format!("{}/v1", server.base_url))
        .with_model("wire-model")
        .with_wire_tap(as_tap(&tap))
        .build()
        .expect("the anthropic client builds");
    drain(client.stream_messages(&StreamRequest::new(vec![Message::user("hello")]))).await;

    let chunks = tap.chunks.lock().expect("chunks lock");
    let delta = &chunks[2];
    assert_eq!(
        delta.event, "content_block_delta",
        "the event name is parsed for the host"
    );
    assert_eq!(
        String::from_utf8_lossy(&delta.data),
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n",
        "the chunk is the frame's raw lines, not the parsed payload"
    );
}

#[tokio::test]
async fn a_non_2xx_body_reaches_the_tap_whole() {
    let error = serde_json::json!({
        "error": {"message": "the request was malformed", "type": "invalid_request_error"}
    })
    .to_string();
    let server = serve(400, &[("Content-Type", "application/json")], &error, 1).await;
    let tap = Recording::new();
    let client = openai_tapped(&server, &tap);
    let outcome = client
        .create_message(&StreamRequest::new(vec![Message::user("hello")]))
        .await;
    assert!(outcome.is_err(), "the client reports the failure");

    let chunks = tap.chunks.lock().expect("chunks lock");
    assert_eq!(chunks.len(), 1, "the error body arrives once: {chunks:?}");
    assert_eq!(
        String::from_utf8_lossy(&chunks[0].data),
        error,
        "whole, as the server sent it"
    );
    let ends = tap.ends.lock().expect("ends lock");
    assert_eq!(ends.len(), 1);
    assert_eq!(ends[0].outcome, WireOutcome::Failed);
    let log = tap.log.lock().expect("log lock");
    let shapes: Vec<&str> = log
        .iter()
        .map(|entry| entry.split(' ').next().unwrap_or(""))
        .collect();
    assert_eq!(
        shapes,
        vec!["request", "response", "chunk", "end"],
        "the body reaches the host before the client's error ends the exchange"
    );
}

#[tokio::test]
async fn a_get_probe_is_tapped_without_a_body() {
    let server = serve(
        200,
        &[("Content-Type", "application/json")],
        "{\"data\":[]}",
        1,
    )
    .await;
    let tap = Recording::new();
    let client = openai_tapped(&server, &tap);
    client.ping().await.expect("the probe answers");

    let requests = tap.requests.lock().expect("requests lock");
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].method, "GET");
    assert!(requests[0].url.ends_with("/models"), "{}", requests[0].url);
    assert!(requests[0].body.is_empty(), "a probe sends no body");
    let received = server.received.lock().expect("received lock");
    assert!(
        body_of(&received[0]).is_empty(),
        "and neither does the wire"
    );
    let chunks = tap.chunks.lock().expect("chunks lock");
    assert!(
        chunks.is_empty(),
        "the listing's body is the probe's to read, not the tap's"
    );
    let responses = tap.responses.lock().expect("responses lock");
    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0].status, 200);
    let ends = tap.ends.lock().expect("ends lock");
    assert_eq!(ends.len(), 1);
    assert_eq!(ends[0].outcome, WireOutcome::Succeeded);
    assert_eq!(ends[0].bytes_out, 0);
}

#[tokio::test]
async fn an_untapped_client_sends_the_bytes_a_tapped_one_reports() {
    let body = openai_completion();
    let untapped_server = serve(200, &[("Content-Type", "application/json")], &body, 1).await;
    let tapped_server = serve(200, &[("Content-Type", "application/json")], &body, 1).await;

    let untapped = OpenAiClient::builder()
        .with_api_key("sk-wire-secret")
        .with_base_url(format!("{}/v1", untapped_server.base_url))
        .with_model("wire-model")
        .build()
        .expect("the untapped client builds");
    untapped
        .create_message(&StreamRequest::new(vec![Message::user("hello")]))
        .await
        .expect("the untapped client answers");

    let tap = Recording::new();
    let client = openai_tapped(&tapped_server, &tap);
    client
        .create_message(&StreamRequest::new(vec![Message::user("hello")]))
        .await
        .expect("the tapped client answers");

    let untapped_sent =
        body_of(&untapped_server.received.lock().expect("received lock")[0]).to_vec();
    let tapped_sent = body_of(&tapped_server.received.lock().expect("received lock")[0]).to_vec();
    let reported = tap.requests.lock().expect("requests lock")[0].body.clone();
    assert_eq!(
        untapped_sent, tapped_sent,
        "a tap does not change what leaves"
    );
    assert_eq!(reported, tapped_sent, "and the tap reports exactly that");
}

/// Each wire's model listing reaches the host whole and counts toward
/// the exchange's bytes in.
#[tokio::test]
async fn a_listing_body_reaches_the_tap_and_counts_toward_bytes_in() {
    {
        for (provider, document, id) in listings() {
            let server = serve(200, &[("Content-Type", "application/json")], document, 1).await;
            let tap = Recording::new();
            let client = tapped(provider, &server, &tap);
            let models = client.list_models().await.expect("the listing parses");
            assert_eq!(models.len(), 1, "{provider}: one entry: {models:?}");
            assert_eq!(models[0].id, id, "{provider}");

            let chunks = tap.chunks.lock().expect("chunks lock");
            assert_eq!(
                chunks.len(),
                1,
                "{provider}: the catalog arrives once: {chunks:?}"
            );
            assert_eq!(
                chunks[0].data,
                document.as_bytes(),
                "{provider}: whole, as the server sent it"
            );
            drop(chunks);
            let ends = tap.ends.lock().expect("ends lock");
            assert_eq!(ends[0].outcome, WireOutcome::Succeeded, "{provider}");
            assert_eq!(
                ends[0].bytes_in,
                document.len() as u64,
                "{provider}: the catalog counts toward the exchange's bytes in"
            );
        }
    }
}

/// A listing the client cannot parse is reported first and fails the
/// exchange after — the tap's outcome agrees with the caller's error.
#[tokio::test]
async fn a_listing_that_does_not_parse_fails_the_exchange_after_its_bytes_are_reported() {
    {
        for (provider, _, _) in listings() {
            let server = serve(
                200,
                &[("Content-Type", "application/json")],
                "not a catalog",
                1,
            )
            .await;
            let tap = Recording::new();
            let client = tapped(provider, &server, &tap);
            assert!(
                client.list_models().await.is_err(),
                "{provider}: the client refuses the catalog"
            );

            let chunks = tap.chunks.lock().expect("chunks lock");
            assert_eq!(
                chunks.len(),
                1,
                "{provider}: the body arrives once: {chunks:?}"
            );
            assert_eq!(chunks[0].data, b"not a catalog", "{provider}");
            drop(chunks);
            let ends = tap.ends.lock().expect("ends lock");
            assert_eq!(
                ends[0].outcome,
                WireOutcome::Failed,
                "{provider}: a body that does not parse is a failed exchange, never a completed one"
            );
            assert_eq!(
                ends[0].bytes_in,
                b"not a catalog".len() as u64,
                "{provider}"
            );
        }
    }
}

/// A completion body reaches the host before the exchange ends, and the
/// end says how decoding went: completed when it decoded, failed when not.
#[tokio::test]
async fn a_2xx_body_is_reported_before_the_exchange_ends_however_decoding_goes() {
    {
        for (provider, completion) in [
            ("openai", openai_completion()),
            ("anthropic", anthropic_completion()),
            ("gemini", gemini_completion()),
        ] {
            let request = StreamRequest::new(vec![Message::user("hello")]);

            // A body that decodes: its bytes, then a completed exchange.
            {
                let server =
                    serve(200, &[("Content-Type", "application/json")], &completion, 1).await;
                let tap = Recording::new();
                let client = tapped(provider, &server, &tap);
                client
                    .create_message(&request)
                    .await
                    .expect("the completion answers");
                let chunks = tap.chunks.lock().expect("chunks lock");
                assert_eq!(
                    chunks.len(),
                    1,
                    "{provider}: the body arrives once: {chunks:?}"
                );
                assert_eq!(chunks[0].data, completion.as_bytes(), "{provider}");
                drop(chunks);
                let ends = tap.ends.lock().expect("ends lock");
                assert_eq!(ends[0].outcome, WireOutcome::Succeeded, "{provider}");
                assert_eq!(ends[0].bytes_in, completion.len() as u64, "{provider}");
            }

            // One that does not: its bytes, then a failed exchange — the
            // client's error and the tap's outcome agree.
            let server = serve(
                200,
                &[("Content-Type", "application/json")],
                r#"{"choices": "#,
                1,
            )
            .await;
            let tap = Recording::new();
            let client = tapped(provider, &server, &tap);
            assert!(
                client.create_message(&request).await.is_err(),
                "{provider}: the client refuses the body"
            );
            let chunks = tap.chunks.lock().expect("chunks lock");
            assert_eq!(
                chunks.len(),
                1,
                "{provider}: the body arrives once: {chunks:?}"
            );
            assert_eq!(chunks[0].data, br#"{"choices": "#, "{provider}");
            drop(chunks);
            let ends = tap.ends.lock().expect("ends lock");
            assert_eq!(
                ends[0].outcome,
                WireOutcome::Failed,
                "{provider}: a 2xx body that does not decode is a failed exchange"
            );
            let log = tap.log.lock().expect("log lock");
            let shapes: Vec<&str> = log
                .iter()
                .map(|entry| entry.split(' ').next().unwrap_or(""))
                .collect();
            assert_eq!(
                shapes,
                vec!["request", "response", "chunk", "end"],
                "{provider}: the body reaches the host before the end reports the failure"
            );
        }
    }
}

/// Gemini's reader reports a frame at the blank line that ends it,
/// before its JSON filter: a frame whose data does not parse, and a last
/// frame the stream cut off before its blank line, are the host's too.
#[tokio::test]
async fn a_gemini_frame_whose_data_does_not_parse_still_reaches_the_tap() {
    let malformed = "data: {not json}\n";
    let valid = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}],\"role\":\"model\"},\"index\":0}]}\n";
    let last = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\" there\"}],\"role\":\"model\"},\"finishReason\":\"STOP\",\"index\":0}]}\n";
    // The stream stops on the last data line, without the blank line
    // that would close its frame.
    let body = format!("{malformed}\n{valid}\n{last}");
    let server = serve(200, &[("Content-Type", "text/event-stream")], &body, 1).await;
    let tap = Recording::new();
    let client = gemini_tapped(&server, &tap);
    let items =
        drain(client.stream_messages(&StreamRequest::new(vec![Message::user("hello")]))).await;
    assert!(
        items.iter().all(Result::is_ok) && !items.is_empty(),
        "the valid frames still reach the emitter: {items:?}"
    );

    let chunks = tap.chunks.lock().expect("chunks lock");
    assert_eq!(chunks.len(), 3, "every frame, parsed or not: {chunks:?}");
    assert_eq!(
        chunks[0].data,
        malformed.as_bytes(),
        "a frame the JSON filter skips is still the host's to see"
    );
    assert_eq!(chunks[1].data, valid.as_bytes());
    assert_eq!(
        chunks[2].data,
        last.as_bytes(),
        "a last frame the stream cut off before its blank line is handed over at the end"
    );
    drop(chunks);
    let ends = tap.ends.lock().expect("ends lock");
    assert_eq!(ends[0].outcome, WireOutcome::Succeeded);
    assert_eq!(
        ends[0].bytes_in,
        (malformed.len() + valid.len() + last.len()) as u64,
        "the frames count their own bytes; the blank lines belong to none of them"
    );
}

/// The redaction list is compared against decoded parameter names, so a
/// credential spelled `api%5Fkey` loses its value like `api_key` does.
#[tokio::test]
async fn an_encoded_credential_name_is_redacted_like_its_plain_spelling() {
    let server = serve(
        200,
        &[("Content-Type", "application/json")],
        &openai_completion(),
        1,
    )
    .await;
    let tap = Recording::new();
    let client = OpenAiClient::builder()
        .with_api_key("sk-wire-secret")
        .with_base_url(format!(
            "{}/v1?model=wire-model&api%5Fkey=sk-wire-secret",
            server.base_url
        ))
        .with_model("wire-model")
        .with_wire_tap(as_tap(&tap))
        .build()
        .expect("the openai client builds");
    drop(
        client
            .create_message(&StreamRequest::new(vec![Message::user("hello")]))
            .await,
    );

    let requests = tap.requests.lock().expect("requests lock");
    let url = &requests[0].url;
    assert!(
        url.contains(&format!("api%5Fkey={REDACTED_QUERY_VALUE}")),
        "a credential name spelled percent-encoded is read like `api_key`: {url}"
    );
    assert!(url.contains("model=wire-model"), "{url}");
    assert!(!url.contains("sk-wire-secret"), "{url}");
    let received = server.received.lock().expect("received lock");
    assert!(
        request_line(&received[0]).contains("api%5Fkey=sk-wire-secret"),
        "the wire still carries the real key: {}",
        request_line(&received[0])
    );
}

/// An error body that is not UTF-8 reaches the host as the bytes that
/// arrived, counted one byte per byte.
#[tokio::test]
async fn a_binary_error_body_reaches_the_tap_as_the_bytes_that_arrived() {
    let body = vec![0xff, 0x00, b'o', b'k'];
    let server = serve_bytes(
        500,
        &[("Content-Type", "application/octet-stream")],
        body.clone(),
        1,
    )
    .await;
    let tap = Recording::new();
    let client = openai_tapped(&server, &tap);
    assert!(
        client
            .create_message(&StreamRequest::new(vec![Message::user("hello")]))
            .await
            .is_err(),
        "the client reports the failure"
    );

    let chunks = tap.chunks.lock().expect("chunks lock");
    assert_eq!(chunks.len(), 1, "the error body arrives once: {chunks:?}");
    assert_eq!(
        chunks[0].data, body,
        "the host sees the bytes that arrived, not a lossy decoding of them"
    );
    drop(chunks);
    let ends = tap.ends.lock().expect("ends lock");
    assert_eq!(ends[0].outcome, WireOutcome::Failed);
    assert_eq!(
        ends[0].bytes_in, 4,
        "one byte in, one byte counted — not the three a replacement character would make"
    );
}

/// A document that decodes but is not the route's catalog fails the
/// exchange like one that does not decode.
///
/// A valid empty catalog completes it instead — on the primary route
/// and on OpenAI's `/api/tags` fallback alike.
#[tokio::test]
async fn a_listing_that_is_not_the_route_s_catalog_fails_the_exchange() {
    let empties: [(&str, &str); 3] = [
        ("openai", r#"{"data":[]}"#),
        ("anthropic", r#"{"data":[],"has_more":false}"#),
        ("gemini", r#"{"models":[]}"#),
    ];
    for (provider, empty) in empties {
        {
            let server = serve(200, &[("Content-Type", "application/json")], "{}", 1).await;
            let tap = Recording::new();
            let client = tapped(provider, &server, &tap);
            assert!(
                client.list_models().await.is_err(),
                "{provider}: the client refuses a document with no catalog"
            );
            let chunks = tap.chunks.lock().expect("chunks lock");
            assert_eq!(chunks.len(), 1, "{provider}: {chunks:?}");
            assert_eq!(chunks[0].data, b"{}", "{provider}");
            drop(chunks);
            let ends = tap.ends.lock().expect("ends lock");
            assert_eq!(
                ends[0].outcome,
                WireOutcome::Failed,
                "{provider}: decoded, but not the catalog this route serves"
            );
        }
        let server = serve(200, &[("Content-Type", "application/json")], empty, 1).await;
        let tap = Recording::new();
        let client = tapped(provider, &server, &tap);
        let models = client.list_models().await.expect("an empty catalog lists");
        assert!(models.is_empty(), "{provider}");
        let ends = tap.ends.lock().expect("ends lock");
        assert_eq!(
            ends[0].outcome,
            WireOutcome::Succeeded,
            "{provider}: a valid empty catalog completes the exchange"
        );
    }

    // The fallback route holds its exchange open through its own
    // catalog's validation too.
    let routes: [(&str, u16, &str); 2] = [("/v1/models", 404, ""), ("/api/tags", 200, "{}")];
    let server = serve_routing(&routes, 2).await;
    let tap = Recording::new();
    let client = tapped("openai", &server, &tap);
    assert!(client.list_models().await.is_err());
    let ends = tap.ends.lock().expect("ends lock");
    assert_eq!(
        ends.len(),
        2,
        "the refused primary and the fallback each end"
    );
    assert_eq!(
        ends[1].outcome,
        WireOutcome::Failed,
        "the fallback's catalog is validated too"
    );
}

/// A stream's exchange completes before its terminal event is handed
/// over.
///
/// A consumer that stops at the `MessageStop` and drops the stream
/// sees a completed exchange, never a cancelled one.
#[tokio::test]
async fn a_stream_dropped_after_its_terminal_event_completes_the_exchange() {
    let cases: [(&str, String); 3] = [
        ("openai", openai_stream()),
        ("anthropic", anthropic_stream()),
        ("gemini", gemini_stream()),
    ];
    for (provider, body) in cases {
        let server = serve(200, &[("Content-Type", "text/event-stream")], &body, 1).await;
        let tap = Recording::new();
        let client = tapped(provider, &server, &tap);
        let mut stream = client.stream_messages(&StreamRequest::new(vec![Message::user("hello")]));
        let mut stopped = false;
        while let Some(item) = stream.next().await {
            if matches!(item, Ok(StreamEvent::MessageStop)) {
                stopped = true;
                break;
            }
        }
        drop(stream);
        assert!(stopped, "{provider}: the fixture reaches a MessageStop");
        let ends = tap.ends.lock().expect("ends lock");
        assert_eq!(ends.len(), 1, "{provider}: {ends:?}");
        assert_eq!(
            ends[0].outcome,
            WireOutcome::Succeeded,
            "{provider}: the exchange was complete before the terminal event left"
        );
    }
}

/// A provider's in-band error frame reaches the host before the exchange
/// fails: Gemini ends its loop on the error before the frame's blank line
/// is read, so the frame in hand is handed over first.
///
/// The caller still receives the error and the tap still records a failed
/// exchange — the frame simply precedes the end, as every other frame does.
#[tokio::test]
async fn a_gemini_error_frame_reaches_the_tap_before_the_exchange_fails() {
    let error = concat!(
        "data: {\"error\":{\"code\":429,\"message\":\"quota exceeded\",\"status\":\"RESOURCE_EXHAUSTED\"}}\n",
        "\n",
        "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"never seen\"}],\"role\":\"model\"},\"index\":0}]}\n",
        "\n",
    );
    let server = serve(200, &[("Content-Type", "text/event-stream")], error, 1).await;
    let tap = Recording::new();
    let client = gemini_tapped(&server, &tap);
    let items =
        drain(client.stream_messages(&StreamRequest::new(vec![Message::user("hello")]))).await;
    assert!(
        items.iter().any(Result::is_err),
        "the caller receives the provider's error: {items:?}"
    );

    let chunks = tap.chunks.lock().expect("chunks lock");
    assert_eq!(
        chunks.len(),
        1,
        "the error frame, and nothing after it: {chunks:?}"
    );
    assert!(
        chunks[0].data.starts_with(b"data: {\"error\":"),
        "the provider's error body is the host's: {:?}",
        String::from_utf8_lossy(&chunks[0].data)
    );
    drop(chunks);
    let ends = tap.ends.lock().expect("ends lock");
    assert_eq!(ends[0].outcome, WireOutcome::Failed);
    assert_eq!(
        ends[0].bytes_in,
        chunks_len(error),
        "the error frame counts toward the exchange's bytes in"
    );
    let log = tap.log.lock().expect("log lock");
    let shapes: Vec<&str> = log
        .iter()
        .map(|entry| entry.split(' ').next().unwrap_or(""))
        .collect();
    assert_eq!(
        shapes,
        vec!["request", "response", "chunk", "end"],
        "the frame precedes the end that reports the failure"
    );
}

/// The bytes of the first frame in a stream fixture.
///
/// Everything before the blank line, which belongs to no frame, plus the
/// newline that ends the frame's last line.
fn chunks_len(stream: &str) -> u64 {
    stream
        .split("\n\n")
        .next()
        .map_or(0, |frame| frame.len() as u64 + 1)
}
