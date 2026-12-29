//! The provider clients' contract with the transport seam.
//!
//! Each test builds a real client over a scripted transport — no socket,
//! no server — and asserts the two halves of the seam: what the client
//! hands the transport (method, URL, headers with their sensitive marks,
//! the serialized body, a signature over exactly those bytes) and what it
//! makes of what comes back (the status classification, the bounded-body
//! cap on a stream with no `Content-Length`). The classification is the
//! one the clients have always produced; the seam must not move it.

#![cfg(any(feature = "openai", feature = "bedrock", feature = "anthropic"))]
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

#[path = "common/scripted_transport.rs"]
mod scripted_transport;

#[cfg(feature = "openai")]
use loopctl::api::error::{ApiError, ErrorCode};
use std::sync::Arc;

use loopctl::api::{ApiClient, StreamRequest};
use loopctl::message::Message;
#[cfg(feature = "openai")]
use loopctl::message::MessagePart;
#[cfg(any(feature = "openai", feature = "bedrock"))]
use loopctl::transport::Method;
use loopctl::transport::{Header, HttpTransport, TransportRequest};
use scripted_transport::{Scripted, ScriptedTransport};
#[cfg(feature = "openai")]
use std::sync::atomic::Ordering;
#[cfg(feature = "openai")]
use std::time::Duration;

#[cfg(feature = "anthropic")]
use futures::StreamExt as _;
#[cfg(feature = "anthropic")]
use loopctl::provider::AnthropicClient;
#[cfg(feature = "bedrock")]
use loopctl::provider::BedrockClient;
#[cfg(feature = "openai")]
use loopctl::provider::OpenAiClient;
#[cfg(feature = "anthropic")]
use loopctl::stream::StreamAccumulator;

/// A one-turn user request saying `text`.
fn saying(text: &str) -> StreamRequest {
    StreamRequest::new(vec![Message::user(text)])
}

/// The header named `name` on `request`, with its mark.
fn header<'a>(request: &'a TransportRequest, name: &str) -> Option<&'a Header> {
    request.headers.iter().find(|header| header.name == name)
}

/// A shared handle to the scripted transport as a client's carrier.
fn carrier(transport: &Arc<ScriptedTransport>) -> Arc<dyn HttpTransport> {
    let shared: Arc<ScriptedTransport> = Arc::clone(transport);
    shared
}

/// `bytes` as lower-case hex.
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// A chat-completion document the OpenAI wire accepts, answering "hi there".
#[cfg(feature = "openai")]
const COMPLETION: &str = r#"{"id":"chatcmpl-1","object":"chat.completion","choices":[{"index":0,
"message":{"role":"assistant","content":"hi there"},"finish_reason":"stop"}],
"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}"#;

#[cfg(feature = "openai")]
#[tokio::test]
async fn test_scripted_transport_sees_the_exact_request() {
    let transport = ScriptedTransport::shared(vec![Scripted::ok(COMPLETION)]);
    let client = OpenAiClient::builder()
        .with_api_key("sk-test")
        .with_base_url("https://example.test/v1")
        .with_model("test-model")
        .with_transport(carrier(&transport))
        .build()
        .expect("a client over a scripted transport needs only static fields");

    let response = client
        .create_message(&saying("hello"))
        .await
        .expect("the scripted completion parses");
    assert!(
        matches!(response.message.parts.as_slice(), [MessagePart::Text { text }] if text == "hi there"),
        "the answer reached the caller through the seam: {:?}",
        response.message.parts
    );

    let seen = transport.seen();
    assert_eq!(seen.len(), 1, "one completion is one request");
    let request = &seen[0];
    assert_eq!(request.method, Method::Post);
    assert_eq!(request.url, "https://example.test/v1/chat/completions");
    let authorization = header(request, "authorization").expect("the credential rides");
    assert_eq!(authorization.value, "Bearer sk-test");
    assert!(
        authorization.sensitive,
        "the credential is marked sensitive — out of debug output and of HTTP/2's header table"
    );
    assert_eq!(request.header("content-type"), Some("application/json"));
    let body: serde_json::Value =
        serde_json::from_slice(&request.body).expect("the body is the JSON the client built");
    assert_eq!(body["model"], "test-model");
    assert_eq!(body["messages"][0]["content"], "hello");
    assert_eq!(
        request.body,
        serde_json::to_vec(&body).expect("serializes again"),
        "the bytes are one compact serialization — what the wire tap reports is what leaves"
    );
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn test_error_classification_is_unchanged_through_the_seam() {
    let transport = ScriptedTransport::shared(vec![
        Scripted::status(
            401,
            Vec::new(),
            r#"{"error":{"message":"invalid api key"}}"#,
        ),
        Scripted::status(
            429,
            vec![Header::new("retry-after", "7")],
            r#"{"error":{"message":"slow down"}}"#,
        ),
        Scripted::status(500, Vec::new(), r#"{"error":{"message":"boom"}}"#),
    ]);
    let client = OpenAiClient::builder()
        .with_api_key("sk-test")
        .with_base_url("https://example.test/v1")
        .with_transport(carrier(&transport))
        .build()
        .expect("a client over a scripted transport needs only static fields");

    let refused = client
        .create_message(&saying("hi"))
        .await
        .expect_err("a 401 fails");
    assert!(matches!(refused, ApiError::Auth(..)), "{refused}");
    assert_eq!(refused.code(), ErrorCode::AuthInvalidKey);
    assert!(
        !refused.is_retryable(),
        "a credential rejection is permanent"
    );

    let throttled = client
        .create_message(&saying("hi"))
        .await
        .expect_err("a 429 fails");
    assert!(
        matches!(throttled, ApiError::RateLimit { retry_after: Some(delay), .. } if delay == Duration::from_secs(7)),
        "the server's `Retry-After` survives the seam: {throttled}"
    );
    assert!(throttled.is_retryable());

    let broken = client
        .create_message(&saying("hi"))
        .await
        .expect_err("a 500 fails");
    assert!(matches!(broken, ApiError::Http(..)), "{broken}");
    assert_eq!(
        broken.http_status(),
        Some(500),
        "the status is typed, never re-parsed"
    );
    assert_eq!(broken.code(), ErrorCode::HttpResponseError);
    assert!(
        broken.to_string().contains("boom"),
        "the diagnostic body rides: {broken}"
    );

    assert_eq!(
        transport.seen().len(),
        3,
        "each answer was consumed by its own request"
    );
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn test_bounded_body_cap_holds_without_content_length() {
    let (endless, polls) = Scripted::endless(vec![b'x'; 1024 * 1024]);
    assert!(
        endless.headers.is_empty(),
        "the answer declares no Content-Length"
    );
    let transport = ScriptedTransport::shared(vec![endless]);
    let client = OpenAiClient::builder()
        .with_api_key("sk-test")
        .with_base_url("https://example.test/v1")
        .with_transport(transport)
        .build()
        .expect("a client over a scripted transport needs only static fields");

    let error = client
        .create_message(&saying("hi"))
        .await
        .expect_err("an endless body cannot be read whole");
    assert!(error.to_string().contains("too large"), "{error}");

    assert_eq!(
        polls.load(Ordering::SeqCst),
        11,
        "ten one-MiB chunks fill the cap and the eleventh crosses it; the reader lets go there"
    );
}

#[cfg(feature = "bedrock")]
#[tokio::test]
async fn test_bedrock_signed_post_goes_through_the_transport() {
    use sha2::{Digest, Sha256};

    let transport = ScriptedTransport::shared(vec![Scripted::status(
        400,
        Vec::new(),
        r#"{"message":"rejected by the script"}"#,
    )]);
    let client = BedrockClient::builder()
        .region("us-east-1")
        .access_key_id("AKIA-test")
        .secret_access_key("test-secret")
        .session_token("session-token")
        .model("anthropic.claude-test")
        .with_transport(carrier(&transport))
        .build()
        .expect("a client over a scripted transport needs only static fields");

    let error = client
        .create_message(&saying("hello"))
        .await
        .expect_err("the scripted 400 fails");
    assert!(error.to_string().contains("400"), "{error}");

    let seen = transport.seen();
    assert_eq!(seen.len(), 1, "one invoke is one request");
    let request = &seen[0];
    assert_eq!(request.method, Method::Post);
    assert_eq!(
        request.url,
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/anthropic.claude-test/invoke",
        "the signed request addresses the invoke route the client chose"
    );

    let authorization = header(request, "authorization").expect("the signature rides");
    assert!(authorization.sensitive, "the signature is a credential");
    assert!(
        authorization
            .value
            .starts_with("AWS4-HMAC-SHA256 Credential=AKIA-test/"),
        "{}",
        authorization.value
    );
    assert!(
        authorization.value.contains(
            "SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date;x-amz-security-token"
        ),
        "the signed header list names the session token: {}",
        authorization.value
    );
    let token = header(request, "x-amz-security-token").expect("temporary credentials ride");
    assert_eq!(token.value, "session-token");
    assert!(token.sensitive, "the session token is a credential");

    assert_eq!(request.header("content-type"), Some("application/json"));
    let date = request
        .header("x-amz-date")
        .expect("the signing date rides");
    assert_eq!(date.len(), 16, "YYYYMMDD'T'HHMMSS'Z': {date}");
    assert_eq!(date.as_bytes()[8], b'T', "{date}");
    assert_eq!(
        header(request, "x-amz-date").map(|header| header.sensitive),
        Some(false),
        "the timestamp is not a credential"
    );

    let digest = hex(&Sha256::digest(&request.body));
    assert_eq!(
        request.header("x-amz-content-sha256"),
        Some(digest.as_str()),
        "the signed payload hash is the hash of the exact body bytes the transport was handed"
    );
    let body: serde_json::Value =
        serde_json::from_slice(&request.body).expect("the body is the JSON the client built");
    assert_eq!(body["anthropic_version"], "bedrock-2023-05-31");
    assert_eq!(
        body["messages"][0]["content"], "hello",
        "a one-part user turn rides as the Messages wire spells it, a bare string"
    );
    assert_eq!(
        request.body,
        serde_json::to_vec(&body).expect("serializes again"),
        "what was signed is what leaves: one compact serialization"
    );
}

/// An Anthropic Messages stream whose one turn runs the web search server
/// tool: a `server_tool_use` block, the `web_search_tool_result` it is
/// answered with, and the text that follows, each opened and closed in
/// turn, then the terminal `message_delta` and `message_stop`.
#[cfg(feature = "anthropic")]
const SERVER_TOOL_STREAM: &str = concat!(
    r#"event: message_start
data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-5","content":[],"stop_reason":null,"usage":{"input_tokens":12,"output_tokens":1}}}

"#,
    r#"event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"rust "}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"programming language\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[{"type":"web_search_result","url":"https://www.rust-lang.org","title":"Rust Programming Language","encrypted_content":"EkpXQ29udGVudDOj"}]}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: content_block_start
data: {"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"Rust is a systems programming language."}}

event: content_block_stop
data: {"type":"content_block_stop","index":2}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":12,"output_tokens":9}}

event: message_stop
data: {"type":"message_stop"}

"#
);

// A server-tool exchange through the seam becomes two provider events and
// the text, in order, and nothing for the loop to dispatch: the blocks are
// the provider's own work, carried whole into the history so the next
// request can replay them.
#[cfg(feature = "anthropic")]
#[tokio::test]
async fn test_server_tool_blocks_become_provider_events_without_dispatch() {
    let transport = ScriptedTransport::shared(vec![Scripted::status(
        200,
        vec![Header::new("content-type", "text/event-stream")],
        SERVER_TOOL_STREAM,
    )]);
    let client = AnthropicClient::builder()
        .with_api_key("sk-ant-test")
        .with_base_url("https://example.test")
        .with_model("claude-sonnet-4-5")
        .with_transport(carrier(&transport))
        .build()
        .expect("a client over a scripted transport needs only static fields");

    let mut stream = client.stream_messages(&saying("what is rust?"));
    let mut accumulated = StreamAccumulator::new();
    while let Some(event) = stream.next().await {
        accumulated
            .process(&event.expect("the replayed exchange completes"))
            .expect("every part assembles");
    }
    let message = accumulated.build();
    let kinds: Vec<Option<&str>> = message
        .parts
        .iter()
        .map(|part| part.as_provider_event().map(|(_, kind, _)| kind))
        .collect();
    assert_eq!(
        kinds,
        [
            Some("server_tool_use"),
            Some("web_search_tool_result"),
            None
        ],
        "two events, then the text: {:?}",
        message.parts
    );
    let (_, _, block) = message.parts[0]
        .as_provider_event()
        .expect("the first part is the server tool's use");
    assert_eq!(block["id"], "srvtoolu_1", "the block rides verbatim");
    assert_eq!(
        block["input"]["query"], "rust programming language",
        "and its input, streamed as fragments after the start, is assembled into the block"
    );
    assert!(
        message.tool_call_parts().is_empty(),
        "a server tool's blocks are nothing for the loop to dispatch"
    );
    assert!(
        message
            .text_content()
            .contains("systems programming language"),
        "the answer is the turn's text"
    );
}
