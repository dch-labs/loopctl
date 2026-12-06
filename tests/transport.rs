//! The transport seam from outside the crate, with no feature enabled.
//!
//! A host implements `HttpTransport` for its own type, holds it as a
//! trait object, sends a request through it, and reads the streamed body
//! back — the path a client takes through the seam. Every item is reached
//! by its public path and the data types are built by struct literal, so
//! a private field, a missing re-export, or a seam that needs a feature
//! fails here rather than in a host's build.

#![allow(
    dead_code,
    clippy::pedantic,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::redundant_clone
)]

use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use loopctl::api::error::{ApiError, ErrorCode};
use loopctl::transport::{
    BodyStream, BoxSendFuture, Chunk, Header, HttpTransport, Method, TransportRequest,
    TransportResponse,
};

/// A host-side transport: every send is recorded, and each is answered
/// with a fixed status and the fixed chunks of a body.
struct HostTransport {
    /// The status every answer carries.
    status: u16,
    /// The body every answer carries, split into these chunks.
    chunks: Vec<Chunk>,
    /// One entry per send, in order.
    sent: Mutex<Vec<TransportRequest>>,
}

impl fmt::Debug for HostTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostTransport")
            .field("status", &self.status)
            .field("chunks", &self.chunks.len())
            .finish_non_exhaustive()
    }
}

impl HostTransport {
    /// A transport answering `status` with `chunks`, in order.
    fn new(status: u16, chunks: &[&[u8]]) -> Self {
        Self {
            status,
            chunks: chunks.iter().map(|chunk| chunk.to_vec()).collect(),
            sent: Mutex::new(Vec::new()),
        }
    }
}

impl HttpTransport for HostTransport {
    fn send(
        &self,
        request: TransportRequest,
    ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
        self.sent
            .lock()
            .expect("the lock is never held")
            .push(request);
        let status = self.status;
        let chunks: Vec<Result<Chunk, ApiError>> =
            self.chunks.clone().into_iter().map(Ok).collect();
        Box::pin(async move {
            Ok(TransportResponse {
                status,
                headers: Vec::new(),
                body: Box::pin(futures::stream::iter(chunks)),
            })
        })
    }

    fn name(&self) -> &'static str {
        "host"
    }
}

/// A transport whose wire is down: every send fails before an answer.
#[derive(Debug)]
struct DeadTransport;

impl HttpTransport for DeadTransport {
    fn send(
        &self,
        _request: TransportRequest,
    ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
        Box::pin(async { Err(ApiError::http("connection refused")) })
    }

    fn name(&self) -> &'static str {
        "dead"
    }
}

/// A host transport beside the trait object a client would hold.
fn host_seam(status: u16, chunks: &[&[u8]]) -> (Arc<HostTransport>, Arc<dyn HttpTransport>) {
    let host = Arc::new(HostTransport::new(status, chunks));
    let shared: Arc<HostTransport> = Arc::clone(&host);
    let seam: Arc<dyn HttpTransport> = shared;
    (host, seam)
}

/// Collects a body stream to its bytes, failing the test on a read error.
async fn read_body(body: BodyStream) -> Vec<u8> {
    body.map(|chunk| chunk.expect("the chunk reads"))
        .concat()
        .await
}

#[tokio::test]
async fn a_host_transport_serves_a_request_through_a_trait_object() {
    let (host, transport) = host_seam(200, &[b"{\"ping\":", b"true}"]);
    assert_eq!(transport.name(), "host");

    let request = TransportRequest::post_json(
        "https://example.test/v1/messages",
        vec![Header::sensitive("x-api-key", "sk-live-1")],
        &serde_json::json!({"ping": true}),
    )
    .unwrap();
    let response = transport.send(request).await.unwrap();

    assert!(response.is_success());
    let chunks: Vec<Chunk> = response
        .body
        .map(|chunk| chunk.expect("the chunk reads"))
        .collect()
        .await;
    assert_eq!(
        chunks.len(),
        2,
        "the chunks arrive as the wire delivered them"
    );
    assert_eq!(chunks.concat(), b"{\"ping\":true}");

    let sent = host.sent.lock().unwrap();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].method, Method::Post);
    assert_eq!(sent[0].url, "https://example.test/v1/messages");
    assert_eq!(sent[0].header("X-Api-Key"), Some("sk-live-1"));
}

#[tokio::test]
async fn a_struct_literal_request_reaches_the_transport_with_every_field() {
    let (host, transport) = host_seam(503, &[]);
    let request = TransportRequest {
        method: Method::Post,
        url: "https://example.test/signed".to_string(),
        headers: vec![Header::new(
            "Content-Type",
            "application/vnd.amazon.eventstream",
        )],
        body: vec![0, 1, 2, 255],
        deadline: Some(Duration::from_millis(250)),
    };

    let response = transport.send(request.clone()).await.unwrap();

    assert!(!response.is_success());
    assert_eq!(response.status, 503);
    assert!(
        read_body(response.body).await.is_empty(),
        "a body with no chunks reads as empty"
    );
    let sent = host.sent.lock().unwrap();
    let arrived_as_expected = sent[0] == request;
    assert!(
        arrived_as_expected,
        "every field survives the trip, idle timeout included"
    );
}

#[tokio::test]
async fn a_transport_failure_is_an_http_error_that_never_got_a_status() {
    let transport: Arc<dyn HttpTransport> = Arc::new(DeadTransport);

    let error = transport
        .send(TransportRequest::get("https://example.test", Vec::new()))
        .await
        .err()
        .expect("the dead transport never answers");

    assert!(matches!(error, ApiError::Http(..)), "{error}");
    assert_eq!(error.code(), ErrorCode::HttpConnectionError);
    assert_eq!(
        error.http_status(),
        None,
        "a request that never got an answer has no status"
    );
}

#[test]
fn a_response_built_by_hand_reads_its_headers_and_length_without_case() {
    let response = TransportResponse {
        status: 429,
        headers: vec![
            Header::new("Content-Type", "application/json"),
            Header::new("Retry-After", "3"),
            Header::new("Content-Length", " 42 "),
        ],
        body: Box::pin(futures::stream::empty::<Result<Chunk, ApiError>>()),
    };

    assert!(!response.is_success());
    assert_eq!(response.header("content-type"), Some("application/json"));
    assert_eq!(response.header("RETRY-AFTER"), Some("3"));
    assert_eq!(response.header("X-Request-Id"), None);
    assert_eq!(response.content_length(), Some(42));
}
