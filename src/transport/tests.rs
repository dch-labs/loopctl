//! Tests for the transport seam: the request and response data types,
//! the redacting header, and the trait driven through a trait object.

use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use serde_json::json;

use super::{
    BodyStream, BoxSendFuture, Chunk, Header, HttpTransport, Method, TransportRequest,
    TransportResponse,
};
use crate::api::error::{ApiError, ErrorCode};

/// A transport that keeps the last request it is handed and answers a
/// fixed status and body.
struct ScriptedTransport {
    /// The status every answer carries.
    status: u16,
    /// The body every answer carries, as one chunk.
    body: Vec<u8>,
    /// The last request `send` received.
    seen: Mutex<Option<TransportRequest>>,
}

impl fmt::Debug for ScriptedTransport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScriptedTransport")
            .field("status", &self.status)
            .field("body_bytes", &self.body.len())
            .finish_non_exhaustive()
    }
}

impl ScriptedTransport {
    /// A transport answering `status` and `body` to whatever it is sent.
    fn new(status: u16, body: &[u8]) -> Self {
        Self {
            status,
            body: body.to_vec(),
            seen: Mutex::new(None),
        }
    }

    /// A copy of the last request received.
    fn last_request(&self) -> Option<TransportRequest> {
        self.seen.lock().expect("the lock is never held").clone()
    }
}

impl HttpTransport for ScriptedTransport {
    fn send(
        &self,
        request: TransportRequest,
    ) -> BoxSendFuture<Result<TransportResponse, ApiError>> {
        *self.seen.lock().expect("the lock is never held") = Some(request);
        let status = self.status;
        let body = self.body.clone();
        Box::pin(async move { Ok(TransportResponse::from_bytes(status, Vec::new(), body)) })
    }

    fn name(&self) -> &'static str {
        "scripted"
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

/// A `200` response whose only header is a `Content-Length` of `declared`.
fn response_declaring(declared: &str) -> TransportResponse {
    TransportResponse::from_bytes(
        200,
        vec![Header::new("Content-Length", declared)],
        Vec::new(),
    )
}

/// A header stored by struct literal, in whatever case `name` spells.
fn literal_header(name: &str, value: &str) -> Header {
    Header {
        name: name.to_string(),
        value: value.to_string(),
        sensitive: false,
    }
}

#[test]
fn test_header_debug_redacts_sensitive_values() {
    let secret = Header::sensitive("Authorization", "Bearer sk-live-123");
    let secret_debug = format!("{secret:?}");
    assert!(secret_debug.contains("[REDACTED]"), "{secret_debug}");
    assert!(!secret_debug.contains("sk-live-123"), "{secret_debug}");
    assert!(
        secret_debug.contains("authorization"),
        "the name stays readable: {secret_debug}"
    );

    let plain = Header::new("Accept", "application/json");
    let plain_debug = format!("{plain:?}");
    assert!(plain_debug.contains("application/json"), "{plain_debug}");
    assert!(!plain_debug.contains("[REDACTED]"), "{plain_debug}");
}

#[test]
fn test_header_new_lowercases_the_name_and_keeps_the_value() {
    let header = Header::new("X-Goog-Api-Key", " Key-with-Mixed-Case ");

    assert_eq!(header.name, "x-goog-api-key");
    assert_eq!(
        header.value, " Key-with-Mixed-Case ",
        "the value is stored verbatim"
    );
    assert!(!header.sensitive);
}

#[test]
fn test_header_sensitive_marks_the_flag_and_differs_from_a_plain_one() {
    let secret = Header::sensitive("X-Api-Key", "k");

    assert_eq!(secret.name, "x-api-key");
    assert_eq!(secret.value, "k");
    assert!(secret.sensitive);
    assert_ne!(
        secret,
        Header::new("x-api-key", "k"),
        "the flag is part of the header"
    );
    assert_eq!(
        secret,
        Header::sensitive("X-API-KEY", "k"),
        "either spelling stores the same"
    );
}

#[test]
fn test_header_serde_round_trips_and_defaults_sensitive_to_false() {
    let secret = Header::sensitive("X-Api-Key", "k");
    let secret_wire = serde_json::to_string(&secret).unwrap();
    assert_eq!(
        secret_wire,
        r#"{"name":"x-api-key","value":"k","sensitive":true}"#
    );
    assert_eq!(
        serde_json::from_str::<Header>(&secret_wire).unwrap(),
        secret
    );

    let plain = Header::new("Accept", "application/json");
    let plain_wire = serde_json::to_string(&plain).unwrap();
    assert_eq!(
        plain_wire,
        r#"{"name":"accept","value":"application/json","sensitive":false}"#
    );

    let written_before_the_flag = r#"{"name":"accept","value":"application/json"}"#;
    let read_back = serde_json::from_str::<Header>(written_before_the_flag).unwrap();
    assert_eq!(read_back, plain, "an absent flag reads as not sensitive");
}

#[test]
fn test_method_serializes_as_the_upper_case_verb_and_round_trips() {
    assert_eq!(serde_json::to_string(&Method::Get).unwrap(), r#""GET""#);
    assert_eq!(serde_json::to_string(&Method::Post).unwrap(), r#""POST""#);
    assert_eq!(
        serde_json::from_str::<Method>(r#""POST""#).unwrap(),
        Method::Post
    );
    assert_eq!(
        serde_json::from_str::<Method>(r#""GET""#).unwrap(),
        Method::Get
    );
    assert!(
        serde_json::from_str::<Method>(r#""PUT""#).is_err(),
        "the seam carries two verbs and no third"
    );
}

#[test]
fn test_method_hashes_and_compares_by_variant() {
    let mut methods = HashSet::new();
    assert!(methods.insert(Method::Get));
    assert!(methods.insert(Method::Post));
    assert!(
        !methods.insert(Method::Post),
        "the second Post is the same key"
    );
    assert_eq!(methods.len(), 2);

    assert_ne!(Method::Get, Method::Post);
    assert_eq!(Method::Post.clone(), Method::Post);
    assert_eq!(format!("{:?}", Method::Post), "Post");
}

#[test]
fn test_post_json_sets_content_type_and_serializes_once() {
    let body = json!({"model": "llm-1", "stream": true});

    let request =
        TransportRequest::post_json("https://example.test/v1/messages", Vec::new(), &body).unwrap();

    assert_eq!(request.method, Method::Post);
    assert_eq!(request.url, "https://example.test/v1/messages");
    assert_eq!(request.header("content-type"), Some("application/json"));
    assert_eq!(request.body, serde_json::to_vec(&body).unwrap());
    assert_eq!(request.headers.len(), 1, "only the content type was added");
    assert!(request.deadline.is_none());
}

#[test]
fn test_post_json_appends_content_type_after_the_callers_headers() {
    let headers = vec![
        Header::sensitive("x-api-key", "k"),
        Header::new("anthropic-version", "2023-06-01"),
    ];

    let request = TransportRequest::post_json("https://example.test", headers, &json!({})).unwrap();

    let names: Vec<&str> = request
        .headers
        .iter()
        .map(|header| header.name.as_str())
        .collect();
    assert_eq!(names, ["x-api-key", "anthropic-version", "content-type"]);
    assert_eq!(request.header("Anthropic-Version"), Some("2023-06-01"));
    assert_eq!(
        request.headers.first().map(|header| header.sensitive),
        Some(true),
        "a caller's sensitive mark survives the constructor"
    );
}

#[test]
fn test_post_json_keeps_a_caller_supplied_content_type_as_the_only_one() {
    let charset = Header::new("Content-Type", "application/json; charset=utf-8");

    let request =
        TransportRequest::post_json("https://example.test", vec![charset], &json!({})).unwrap();

    assert_eq!(request.headers.len(), 1, "no second content type is added");
    assert_eq!(
        request.header("content-type"),
        Some("application/json; charset=utf-8")
    );

    let upper_case = Header::new("CONTENT-TYPE", "application/json");
    let request =
        TransportRequest::post_json("https://example.test", vec![upper_case], &json!({})).unwrap();
    assert_eq!(request.headers.len(), 1, "the check finds any spelling");
}

#[test]
fn test_get_builds_an_empty_bodied_get() {
    let request = TransportRequest::get(
        "https://example.test/v1/models",
        vec![Header::sensitive("Authorization", "Bearer token")],
    );

    assert_eq!(request.method, Method::Get);
    assert_eq!(request.url, "https://example.test/v1/models");
    assert!(request.body.is_empty());
    assert_eq!(
        request.headers,
        vec![Header::sensitive("authorization", "Bearer token")]
    );
    assert_eq!(
        request.header("content-type"),
        None,
        "a GET has no content to describe"
    );
    assert!(request.deadline.is_none());
}

#[test]
fn test_header_lookup_is_case_insensitive() {
    let request = TransportRequest::get(
        "https://example.test",
        vec![Header::new("X-Goog-Api-Key", "key")],
    );

    assert_eq!(
        request.header("x-goog-api-key"),
        Some("key"),
        "the lower-case probe"
    );
    assert_eq!(
        request.header("X-GOOG-API-KEY"),
        Some("key"),
        "the upper-case probe"
    );
    assert_eq!(request.header("Authorization"), None, "an absent name");

    let mixed_case = TransportRequest {
        method: Method::Get,
        url: "https://example.test".to_string(),
        headers: vec![literal_header("X-Request-Id", "abc")],
        body: Vec::new(),
        deadline: Some(Duration::from_secs(5)),
    };
    assert_eq!(
        mixed_case.header("x-request-id"),
        Some("abc"),
        "a struct-literal header is found in any case"
    );
    assert_eq!(mixed_case.deadline, Some(Duration::from_secs(5)));

    let duplicated = TransportRequest::get(
        "https://example.test",
        vec![
            Header::new("accept", "first"),
            Header::new("ACCEPT", "second"),
        ],
    );
    assert_eq!(
        duplicated.header("Accept"),
        Some("first"),
        "the first match in send order wins"
    );
}

#[test]
fn test_is_success_covers_the_2xx_range() {
    for status in [200u16, 201, 204, 299] {
        let response = TransportResponse::from_bytes(status, Vec::new(), Vec::new());
        assert!(response.is_success(), "{status} is a success");
    }
    for status in [199u16, 300, 400, 401, 429, 500, 503] {
        let response = TransportResponse::from_bytes(status, Vec::new(), Vec::new());
        assert!(!response.is_success(), "{status} is not a success");
    }
}

#[test]
fn test_response_header_lookup_is_case_insensitive() {
    let headers = vec![
        Header::new("Retry-After", "3"),
        Header::new("Content-Type", "application/json"),
    ];
    let response = TransportResponse::from_bytes(429, headers, Vec::new());

    assert_eq!(response.header("retry-after"), Some("3"));
    assert_eq!(response.header("RETRY-AFTER"), Some("3"));
    assert_eq!(response.header("CONTENT-TYPE"), Some("application/json"));
    assert_eq!(response.header("x-request-id"), None);

    let stored_mixed = TransportResponse::from_bytes(
        200,
        vec![literal_header("X-Request-Id", "req_1")],
        Vec::new(),
    );
    assert_eq!(stored_mixed.header("x-request-id"), Some("req_1"));
}

#[test]
fn test_content_length_parses_and_ignores_garbage() {
    assert_eq!(
        response_declaring(" 12 ").content_length(),
        Some(12),
        "surrounding whitespace is tolerated"
    );
    assert_eq!(response_declaring("12").content_length(), Some(12));
    assert_eq!(
        response_declaring("0").content_length(),
        Some(0),
        "zero is a figure, not a missing one"
    );
    assert_eq!(response_declaring("twelve").content_length(), None);
    assert_eq!(
        response_declaring("12, 13").content_length(),
        None,
        "the list form is not one number"
    );
    assert_eq!(response_declaring("-1").content_length(), None);
    assert_eq!(
        response_declaring("+12").content_length(),
        None,
        "a sign is not a digit, whatever the integer parser accepts"
    );
    assert_eq!(response_declaring("1 2").content_length(), None);
    assert_eq!(response_declaring("0x10").content_length(), None);
    assert_eq!(response_declaring("").content_length(), None);
    assert_eq!(
        response_declaring("18446744073709551616").content_length(),
        None,
        "one past the u64 range does not fit"
    );
}

#[test]
fn test_content_length_absent_or_under_another_name_is_none() {
    let bare = TransportResponse::from_bytes(200, Vec::new(), Vec::new());
    assert_eq!(bare.content_length(), None);

    let other_header = TransportResponse::from_bytes(
        200,
        vec![Header::new("Content-Type", "application/json")],
        Vec::new(),
    );
    assert_eq!(
        other_header.content_length(),
        None,
        "another header is no length"
    );

    let lower_case =
        TransportResponse::from_bytes(200, vec![literal_header("content-length", "7")], Vec::new());
    assert_eq!(
        lower_case.content_length(),
        Some(7),
        "the lookup folds case"
    );
}

#[tokio::test]
async fn test_from_bytes_yields_the_body_in_one_chunk() {
    let headers = vec![Header::new("Content-Type", "application/json")];
    let response = TransportResponse::from_bytes(200, headers, b"{\"ok\":true}".to_vec());
    assert_eq!(response.status, 200);
    assert_eq!(
        response.headers,
        vec![Header::new("content-type", "application/json")]
    );

    let chunks: Vec<Chunk> = response
        .body
        .map(|chunk| chunk.expect("the chunk reads"))
        .collect()
        .await;
    assert_eq!(chunks.len(), 1, "one chunk, however it is read");
    assert_eq!(chunks, vec![b"{\"ok\":true}".to_vec()]);
}

#[tokio::test]
async fn test_from_bytes_with_an_empty_body_yields_no_chunks() {
    let response = TransportResponse::from_bytes(204, Vec::new(), Vec::new());
    let chunks: Vec<Chunk> = response
        .body
        .map(|chunk| chunk.expect("the chunk reads"))
        .collect()
        .await;
    assert!(
        chunks.is_empty(),
        "an empty body is zero chunks, not one empty chunk"
    );

    let again = TransportResponse::from_bytes(204, Vec::new(), Vec::new());
    let collected: Vec<u8> = again
        .body
        .map(|chunk| chunk.expect("the chunk reads"))
        .concat()
        .await;
    assert!(
        collected.is_empty(),
        "collected, the same body is zero bytes"
    );
}

#[tokio::test]
async fn test_transport_sends_through_a_trait_object_and_sees_the_request_intact() {
    let transport = Arc::new(ScriptedTransport::new(200, b"pong"));
    let shared: Arc<ScriptedTransport> = Arc::clone(&transport);
    let seam: Arc<dyn HttpTransport> = shared;
    assert_eq!(seam.name(), "scripted");

    let request = TransportRequest::post_json(
        "https://example.test/v1/messages",
        vec![Header::sensitive("x-api-key", "k")],
        &json!({"ping": true}),
    )
    .unwrap();
    let expected = request.clone();
    let response = seam.send(request).await.expect("the double always answers");

    assert!(response.is_success());
    assert_eq!(response.status, 200);
    let arrived_as_expected = transport.last_request() == Some(expected);
    assert!(arrived_as_expected, "the request arrives as it was built");
    let body: Vec<u8> = response
        .body
        .map(|chunk| chunk.expect("the chunk reads"))
        .concat()
        .await;
    assert_eq!(body, b"pong");
}

#[tokio::test]
async fn test_transport_failure_reaches_the_caller_as_an_http_error() {
    let seam: Arc<dyn HttpTransport> = Arc::new(DeadTransport);
    let request = TransportRequest::get("https://example.test", Vec::new());

    let error = seam
        .send(request)
        .await
        .err()
        .expect("the dead transport never answers");

    assert!(matches!(error, ApiError::Http(..)), "{error}");
    assert_eq!(error.code(), ErrorCode::HttpConnectionError);
    assert_eq!(error.http_status(), None, "no answer means no status");
}

#[test]
fn test_response_body_stream_and_send_future_are_send() {
    fn assert_send<T: Send>(_: &T) {}

    let transport = ScriptedTransport::new(200, b"");
    let response = TransportResponse::from_bytes(200, Vec::new(), Vec::new());
    assert_send(&response);

    let body: BodyStream = response.body;
    assert_send(&body);

    let future: BoxSendFuture<Result<TransportResponse, ApiError>> =
        transport.send(TransportRequest::get("https://example.test", Vec::new()));
    assert_send(&future);
}
