//! Golden request bytes: the refactoring gate for request construction.
//!
//! Each scenario drives a deterministic fixture — the engine against a
//! recording mock, or a provider client against a local server — and
//! compares the exact outbound request it builds against a committed
//! golden file under `tests/golden/`. A refactor that changes system
//! folding, tool schema emission, memory injection, option routing, or
//! any provider's wire body fails a golden diff instead of a review
//! round.
//!
//! Golden files are reviewed artifacts. When construction changes on
//! purpose, regenerate deliberately:
//!
//! ```text
//! UPDATE_GOLDENS=1 cargo test --all-features --test golden_requests
//! ```
//!
//! and review the diff like code. Without the variable set, any
//! difference — including a missing or corrupt golden — fails loudly,
//! naming the scenario.
//!
//! Requires the `streaming` and `testing` features; the provider wire
//! scenarios additionally need their provider features.

#![cfg(all(feature = "streaming", feature = "testing"))]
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

use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use futures::{Stream, StreamExt};
use loopctl::api::error::ApiError;
use loopctl::api::{ApiClient, NonStreamingResponse, StreamRequest};
use loopctl::config::SessionConfig;
use loopctl::engine::core::Loop;
use loopctl::engine::{BareLoop, RunConfig};
use loopctl::fallback::FallbackManager;
use loopctl::managers::LoopManagers;
use loopctl::memory::{InMemoryStore, LoopMemory, MemoryCategory, MemoryEntry};
use loopctl::message::{Message, MessagePart, Role};
use loopctl::stream::StreamEvent;
use loopctl::structured::{RequestOptions, ResponseFormat};
use loopctl::testing::{MockApiClient, MockResponse, MockToolCall};
use loopctl::tool::{Tool, ToolContext, ToolError, ToolOutput, ToolRegistry, ToolSchema};
use serde_json::{Value, json};

/// The scripted transport double the Bedrock refusal tests install.
///
/// Bedrock's builder takes no base URL, so a refusal is proven by what
/// reaches the double rather than by a closed port.
#[cfg(feature = "bedrock")]
#[path = "common/scripted_transport.rs"]
mod scripted_transport;

/// An [`ApiClient`] that records every outbound call verbatim.
///
/// Wraps a [`MockApiClient`] for response scripting while capturing the
/// exact request-and-options pair of each call, on both transports —
/// the pair the engine hands to the provider is precisely what the
/// golden files pin. An optional script of permanent auth failures
/// lets a call error before a response is served, without the response
/// queue advancing; the failed call is still recorded, exactly like a
/// served one.
struct RecordingClient {
    /// Serves the scripted responses for calls that succeed.
    ///
    /// The wrapper delegates every non-failing call to this client, so
    /// response scripting — text replies, queued tool-call turns —
    /// stays exactly as the mock defines it while the wrapper adds
    /// only the recording surface.
    inner: Arc<MockApiClient>,

    /// Every recorded call, oldest first.
    ///
    /// Each entry is the outbound request paired with the resolved
    /// request options, cloned at call time — before the stream is
    /// polled or the future is awaited — so a scenario reads the exact
    /// pair the engine handed the provider for that call.
    calls: Mutex<Vec<(StreamRequest, RequestOptions)>>,

    /// One entry per call.
    ///
    /// `Some(message)` fails that call with a permanent auth error —
    /// the kind the stream handler never retries, so one failed call
    /// is exactly one golden entry — while `None` delegates to the
    /// scripted responses. An exhausted script serves every further
    /// call normally, mirroring the mock's own error-script semantics.
    auth_failures: Mutex<Vec<Option<String>>>,
}

impl RecordingClient {
    /// Wrap `inner` for recording, optionally scripting failures.
    ///
    /// The failure script is consumed one entry per call, oldest
    /// first; pass an empty vector to record a run in which every
    /// call is served by the scripted responses.
    fn new(inner: MockApiClient, auth_failures: Vec<Option<String>>) -> Self {
        Self {
            inner: Arc::new(inner),
            calls: Mutex::new(Vec::new()),
            auth_failures: Mutex::new(auth_failures),
        }
    }

    /// A snapshot of every recorded call, oldest first.
    ///
    /// The vector is cloned out under the lock, so calls made after
    /// the snapshot cannot mutate what a scenario is asserting on.
    fn calls(&self) -> Vec<(StreamRequest, RequestOptions)> {
        self.calls.lock().expect("recorded calls lock").clone()
    }

    /// Record one call before it is served or failed.
    ///
    /// Capture happens ahead of the failure script on purpose: a
    /// failed call is recorded exactly like a served one, so the
    /// golden shows every outbound construction, including the ones
    /// that errored on the wire.
    fn record(&self, request: &StreamRequest, options: &RequestOptions) {
        self.calls
            .lock()
            .expect("recorded calls lock")
            .push((request.clone(), options.clone()));
    }

    /// Pop the next scripted auth failure, if the script still has one.
    ///
    /// An exhausted script yields `None` from then on, after which
    /// every call delegates to the mock's responses.
    fn next_auth_failure(&self) -> Option<String> {
        let mut script = self.auth_failures.lock().expect("auth failure script lock");
        if script.is_empty() {
            None
        } else {
            script.remove(0)
        }
    }
}

impl ApiClient for RecordingClient {
    fn model(&self) -> String {
        self.inner.model()
    }

    fn stream_messages(
        &self,
        request: &StreamRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<StreamEvent, ApiError>> + Send + 'static>> {
        self.stream_messages_with_options(request, RequestOptions::default())
    }

    fn stream_messages_with_options(
        &self,
        request: &StreamRequest,
        options: RequestOptions,
    ) -> Pin<Box<dyn Stream<Item = Result<StreamEvent, ApiError>> + Send + 'static>> {
        self.record(request, &options);
        if let Some(message) = self.next_auth_failure() {
            return Box::pin(futures::stream::iter(vec![Err(
                ApiError::auth_invalid_key(message),
            )]));
        }
        self.inner.stream_messages_with_options(request, options)
    }

    fn create_message(
        &self,
        request: &StreamRequest,
    ) -> Pin<Box<dyn Future<Output = Result<NonStreamingResponse, ApiError>> + Send + '_>> {
        self.create_message_with_options(request, RequestOptions::default())
    }

    fn create_message_with_options(
        &self,
        request: &StreamRequest,
        options: RequestOptions,
    ) -> Pin<Box<dyn Future<Output = Result<NonStreamingResponse, ApiError>> + Send + '_>> {
        self.record(request, &options);
        self.inner.create_message_with_options(request, options)
    }
}

/// Canonical JSON for one recorded outbound call.
///
/// Messages, parts, and tool schemas serialize through their serde
/// impls; object keys land sorted (serde_json maps are sorted maps), so
/// the golden pins content and array order, never struct field order.
fn call_to_value(request: &StreamRequest, options: &RequestOptions) -> Value {
    let messages: Vec<Value> = request
        .messages
        .iter()
        .map(|message| serde_json::to_value(message).expect("messages serialize"))
        .collect();
    let tools: Option<Vec<Value>> = request.tools.as_ref().map(|schemas| {
        schemas
            .iter()
            .map(|schema| serde_json::to_value(schema).expect("tool schemas serialize"))
            .collect()
    });
    json!({
        "request": {
            "system": request.system,
            "messages": messages,
            "tools": tools,
        },
        "options": options_to_value(options),
    })
}

/// Canonical JSON for the per-turn request options.
///
/// Hand-mapped because [`RequestOptions`] is not `Serialize`. The
/// `tool_constraint` rendering is the variant's `Debug` name, stable
/// for a `#[non_exhaustive]` enum of unit variants.
fn options_to_value(options: &RequestOptions) -> Value {
    let response_format = options.response_format.as_ref().map(|format| {
        json!({
            "name": format.name,
            "schema": format.schema,
            "strict": format.strict,
        })
    });
    let mut value = json!({
        "model": options.model,
        "response_format": response_format,
        "tool_constraint": format!("{:?}", options.tool_constraint),
    });
    if let Some(effort) = &options.effort {
        let object = value
            .as_object_mut()
            .expect("the options value is an object");
        object.insert("effort".to_string(), json!(format!("{:?}", effort)));
    }
    value
}

/// The committed golden directory, resolved against the crate root.
///
/// Anchored at `CARGO_MANIFEST_DIR` rather than the process working
/// directory, so the tests locate the goldens no matter where cargo
/// launches the test binary from.
fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("golden")
}

/// The golden file path for one scenario.
///
/// Scenario names map one-to-one onto file names, so a failure naming
/// its scenario points straight at the file to inspect or regenerate.
fn golden_path(scenario: &str) -> PathBuf {
    golden_dir().join(format!("{scenario}.json"))
}

/// Whether a raw `UPDATE_GOLDENS` value asks for regeneration.
///
/// Only the exact value `1` counts; every other setting — including
/// `yes` or an empty string — stays in compare mode, so a stray
/// variable never silently rewrites goldens. Split out as a pure
/// predicate so the meta-pins can cover every direction without
/// mutating the process environment.
fn is_update_mode(raw: Option<&str>) -> bool {
    raw == Some("1")
}

/// Whether the environment asks for golden regeneration.
///
/// The wiring seam between the `UPDATE_GOLDENS` variable and the
/// predicate that interprets it. Every golden assertion consults it at
/// call time, so the mode applies per run rather than per binary.
fn updating() -> bool {
    is_update_mode(std::env::var("UPDATE_GOLDENS").ok().as_deref())
}

/// The on-disk rendering: pretty JSON, one trailing newline.
///
/// Object keys arrive sorted by construction (serde_json maps are
/// sorted), so the rendering is canonical: two runs that build the
/// same value produce byte-identical files, which is what makes a
/// regenerated golden's diff reviewable.
fn render_canonical(value: &Value) -> String {
    let mut text = serde_json::to_string_pretty(value).expect("canonical JSON renders");
    text.push('\n');
    text
}

/// Compare `actual` against the golden at `path`.
///
/// Any difference — a drifted value, an unreadable file, or a golden
/// that is not valid JSON — panics with the scenario name and, for a
/// drift, both renderings, so the failure reads as a diff rather than
/// a bare inequality.
fn compare_golden(scenario: &str, path: &Path, actual: &Value) {
    let bytes = std::fs::read(path).unwrap_or_else(|error| {
        panic!("golden {scenario}: cannot read {}: {error}", path.display())
    });
    let expected: Value = serde_json::from_slice(&bytes).unwrap_or_else(|error| {
        panic!(
            "golden {scenario}: {} is not valid JSON: {error}",
            path.display()
        )
    });
    if expected != *actual {
        panic!(
            "golden {scenario} drifted: request construction changed; if the change is \
             intentional, regenerate with UPDATE_GOLDENS=1 and review the diff\n\n\
             committed golden:\n{}\n\nbuilt this run:\n{}",
            render_canonical(&expected),
            render_canonical(actual),
        );
    }
}

/// Write `value` as the golden at `path`.
///
/// Creates the containing directory when missing and renders exactly
/// what the comparison reads back, so a regeneration round cannot
/// leave a file the next compare run would reject.
fn write_golden(path: &Path, value: &Value) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("the golden directory is creatable");
    }
    std::fs::write(path, render_canonical(value)).expect("the golden file is writable");
    println!("updated golden {}", path.display());
}

/// The mode-dispatching core of [`assert_golden`], split out so the
/// meta-pins can drive both directions without touching the process
/// environment.
fn assert_golden_mode(scenario: &str, path: &Path, value: &Value, update: bool) {
    if update {
        write_golden(path, value);
    } else {
        compare_golden(scenario, path, value);
    }
}

/// Compare `value` against the committed golden for `scenario`, or
/// write it when the environment asked for regeneration.
///
/// The scenario-facing entry point: every scenario funnels through
/// here, so the compare and write modes cannot diverge per call site,
/// and the committed file is the only thing compare mode ever reads.
fn assert_golden(scenario: &str, value: &Value) {
    assert_golden_mode(scenario, &golden_path(scenario), value, updating());
}

/// Golden every call a client recorded, oldest first.
///
/// The array order is the call order, so a multi-turn scenario pins
/// not just each request's construction but the sequence of
/// constructions the engine issued to produce the run.
fn golden_calls(scenario: &str, calls: &[(StreamRequest, RequestOptions)]) {
    let value = Value::Array(
        calls
            .iter()
            .map(|(request, options)| call_to_value(request, options))
            .collect(),
    );
    assert_golden(scenario, &value);
}

/// A deterministic registry tool: fixed schema, fixed reply, no side
/// effects.
///
/// The engine scenarios need tools whose advertised schemas and
/// executed outputs are byte-stable across runs — everything a tool
/// contributes to a later request must be reproducible for a golden
/// to pin it.
struct FixtureTool {
    /// The name the registry and the request schemas carry.
    ///
    /// Registration order across fixture tools is part of what the
    /// `system_tools` golden pins, so the names are chosen and
    /// registered deliberately, never sorted.
    name: &'static str,

    /// The one-line description the schema advertises.
    ///
    /// Flows verbatim into the advertised `ToolSchema`, so the golden
    /// pins the description text exactly as the model would see it.
    description: &'static str,

    /// The reply served for every invocation, regardless of input.
    ///
    /// A fixed reply keeps the tool-result content deterministic in
    /// later turns — the next request's golden depends on it.
    reply: &'static str,
}

impl Tool for FixtureTool {
    fn name(&self) -> &'static str {
        self.name
    }

    fn description(&self) -> &'static str {
        self.description
    }

    fn schema(&self) -> ToolSchema {
        ToolSchema::new(
            self.name.to_string(),
            self.description.to_string(),
            json!({
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"]
            }),
        )
    }

    fn call(
        &self,
        _input: Value,
        _ctx: &ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + '_>> {
        let reply = self.reply;
        Box::pin(async move { Ok(ToolOutput::text(reply)) })
    }
}

/// The one conversation every provider converter renders to its native
/// wire body.
///
/// Carries a system prompt, a tool request, the assistant's tool call,
/// and the tool's result, so each dialect has to exercise its full
/// mapping surface — and all three wire goldens answer to the same
/// fixture, which keeps cross-provider comparisons meaningful.
fn shared_conversation() -> StreamRequest {
    StreamRequest::new(vec![
        Message::user("Check the weather in Paris with the weather tool."),
        Message::new(
            Role::Assistant,
            vec![MessagePart::tool_call(
                "call_gold_weather",
                "get_weather",
                json!({"city": "Paris"}),
            )],
        ),
        Message::new(
            Role::User,
            vec![MessagePart::tool_result(
                "call_gold_weather",
                "get_weather",
                "18 degrees, clear sky",
                false,
            )],
        ),
    ])
    .with_system(Some("You are a concise weather agent.".to_string()))
    .with_tools(Some(vec![ToolSchema::new(
        "get_weather".to_string(),
        "Look up the current weather for a city".to_string(),
        json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }),
    )]))
}

/// Capture the exact body a provider client puts on the wire for the
/// shared conversation, canonicalize it, and golden it under
/// `scenario`.
///
/// The local server mocks no response, so the client's request meets a
/// 404 — the body is already on the wire by then, the recording holds
/// it, and the client's error is expected and discarded.
async fn golden_wire_body<C: ApiClient>(scenario: &str, build_client: impl FnOnce(&str) -> C) {
    golden_wire_body_with_request(scenario, build_client, shared_conversation()).await;
}

/// The [`golden_wire_body`] shape over a caller-owned request, for
/// scenarios whose history is the thing under test.
async fn golden_wire_body_with_request<C: ApiClient>(
    scenario: &str,
    build_client: impl FnOnce(&str) -> C,
    request: StreamRequest,
) {
    let server = httpmock::MockServer::start_async().await;
    let recording = server
        .record_async(|rule| {
            rule.filter(|when| {
                when.any_request();
            });
        })
        .await;
    let client = build_client(&server.base_url());
    let mut stream = client.stream_messages(&request);
    // Drain to completion: the 404 arrives as an error event, and only
    // the request the client built matters here.
    while stream.next().await.is_some() {}
    let bytes = recording
        .export_async()
        .await
        .expect("the recording exports")
        .expect("the provider client sent its request");
    let body = first_recorded_request_body(&String::from_utf8_lossy(&bytes));
    let value: Value = serde_json::from_str(&body)
        .unwrap_or_else(|error| panic!("golden {scenario}: the wire body is not JSON: {error}"));
    assert_golden(scenario, &value);
}

/// The first textual request body in a recording export.
///
/// The export is a multi-document YAML stream with one interaction per
/// request, and a wire scenario sends exactly one request, so the
/// first `when.body` is the body under test. Panics when no document
/// carries a textual body — a binary body would mean the provider
/// serialized something other than the JSON a golden can canon.
fn first_recorded_request_body(export: &str) -> String {
    for document in serde_yaml::Deserializer::from_str(export) {
        let value: serde_yaml::Value =
            serde::Deserialize::deserialize(document).expect("the recording export parses");
        let body = value
            .get("when")
            .and_then(|when| when.get("body"))
            .and_then(|body| body.as_str());
        if let Some(body) = body {
            return body.to_string();
        }
    }
    panic!("the recording holds no textual request body");
}

#[test]
fn the_effort_key_appears_only_where_a_scenario_set_it() {
    let mut swept = 0usize;
    for entry in std::fs::read_dir(golden_dir()).expect("the golden directory lists") {
        let path = entry.expect("each golden entry reads").path();
        if path.extension().is_none_or(|ext| ext != "json") {
            continue;
        }
        swept = swept.saturating_add(1);
        let carries_effort = path
            .file_stem()
            .is_some_and(|stem| stem == "effort_injected");
        let text = std::fs::read_to_string(&path).expect("the golden file reads");
        let golden: serde_json::Value =
            serde_json::from_str(&text).expect("the golden parses as canonical JSON");
        let has_key = match &golden {
            serde_json::Value::Array(interactions) => interactions.iter().any(|interaction| {
                interaction
                    .get("options")
                    .is_some_and(|options| options.get("effort").is_some())
            }),
            serde_json::Value::Object(wire_body) => wire_body.contains_key("effort"),
            _ => false,
        };
        assert_eq!(
            carries_effort,
            has_key,
            "default inertness: {} must carry the \"effort\" options key exactly when its scenario set one — engine goldens carry it inside the options object, wire bodies carry no options-level key",
            path.display()
        );
    }
    assert!(
        swept > 0,
        "the sweep must have examined at least one golden to prove inertness"
    );
}

/// Capture the exact body a provider client puts on the wire for the
/// shared conversation under explicit per-request options, and golden it
/// under `scenario`.
///
/// The options-bearing sibling of [`golden_wire_body`]: the request goes
/// out through `stream_messages_with_options`, so the golden pins how a
/// per-request knob reaches each provider's native wire shape on top of
/// the shared conversation's conversion.
async fn golden_wire_body_with_options<C: ApiClient>(
    scenario: &str,
    build_client: impl FnOnce(&str) -> C,
    options: RequestOptions,
) {
    let server = httpmock::MockServer::start_async().await;
    let recording = server
        .record_async(|rule| {
            rule.filter(|when| {
                when.any_request();
            });
        })
        .await;
    let client = build_client(&server.base_url());
    let request = shared_conversation();
    let mut stream = client.stream_messages_with_options(&request, options);
    while stream.next().await.is_some() {}
    let bytes = recording
        .export_async()
        .await
        .expect("the recording exports")
        .expect("the provider client sent its request");
    let body = first_recorded_request_body(&String::from_utf8_lossy(&bytes));
    let value: Value = serde_json::from_str(&body)
        .unwrap_or_else(|error| panic!("golden {scenario}: the wire body is not JSON: {error}"));
    assert_golden(scenario, &value);
}

/// Capture the wire body for a caller-owned request under caller-owned
/// options, golden it under `scenario`, and hand the body back.
///
/// The general form the three helpers above specialize: for a scenario
/// whose history and options are both under test — a provider-tool
/// definition rides the options while the history carries the server-tool
/// events a wire echoes or drops — and the body comes back so the test can
/// assert what the golden holds beyond its bytes.
async fn golden_wire_body_for<C: ApiClient>(
    scenario: &str,
    build_client: impl FnOnce(&str) -> C,
    request: StreamRequest,
    options: RequestOptions,
) -> Value {
    let server = httpmock::MockServer::start_async().await;
    let recording = server
        .record_async(|rule| {
            rule.filter(|when| {
                when.any_request();
            });
        })
        .await;
    let client = build_client(&server.base_url());
    let mut stream = client.stream_messages_with_options(&request, options);
    while stream.next().await.is_some() {}
    let bytes = recording
        .export_async()
        .await
        .expect("the recording exports")
        .expect("the provider client sent its request");
    let body = first_recorded_request_body(&String::from_utf8_lossy(&bytes));
    let value: Value = serde_json::from_str(&body)
        .unwrap_or_else(|error| panic!("golden {scenario}: the wire body is not JSON: {error}"));
    assert_golden(scenario, &value);
    value
}

#[tokio::test]
async fn minimal_chat_request_is_golden() {
    let client = Arc::new(RecordingClient::new(
        MockApiClient::new("golden-model").with_text_response("ready"),
        Vec::new(),
    ));
    let mut agent = BareLoop::new(
        Arc::clone(&client),
        ToolRegistry::new(),
        SessionConfig::default(),
    );
    let run = agent
        .run("Reply with the single word: ready.", &RunConfig::default())
        .await;
    assert!(
        run.is_ok(),
        "golden minimal_chat: the scripted run must complete: {run:?}"
    );
    golden_calls("minimal_chat", &client.calls());
}

#[tokio::test]
async fn system_and_tool_schemas_are_golden() {
    let client = Arc::new(RecordingClient::new(
        MockApiClient::new("golden-model").with_text_response("probed"),
        Vec::new(),
    ));
    let registry = ToolRegistry::new();
    registry.register(FixtureTool {
        name: "read_note",
        description: "Read a saved note by title",
        reply: "note-body",
    });
    registry.register(FixtureTool {
        name: "search_notes",
        description: "Search saved notes for a term",
        reply: "note-hit",
    });
    registry.register(FixtureTool {
        name: "write_note",
        description: "Save a note with a title and body",
        reply: "written",
    });
    let mut agent = BareLoop::new(
        Arc::clone(&client),
        registry,
        SessionConfig::default().with_system_prompt("You are a deterministic fixture agent."),
    );
    let run = agent
        .run("Probe the registered note tools.", &RunConfig::default())
        .await;
    assert!(
        run.is_ok(),
        "golden system_tools: the scripted run must complete: {run:?}"
    );
    golden_calls("system_tools", &client.calls());
}

#[tokio::test]
async fn multi_turn_tool_results_are_golden() {
    let responses = vec![
        MockResponse {
            text: "calling the echo tool".to_string(),
            tool_call: Some(MockToolCall {
                id: "call_gold_echo".to_string(),
                name: "echo".to_string(),
                input: json!({"text": "ping"}),
            }),
            stop_reason: "tool_use".to_string(),
        },
        MockResponse {
            text: "echoed".to_string(),
            tool_call: None,
            stop_reason: "end_turn".to_string(),
        },
    ];
    let client = Arc::new(RecordingClient::new(
        MockApiClient::new("golden-model").with_responses(responses),
        Vec::new(),
    ));
    let registry = ToolRegistry::new();
    registry.register(FixtureTool {
        name: "echo",
        description: "Echo a word back",
        reply: "pong",
    });
    let mut agent = BareLoop::new(Arc::clone(&client), registry, SessionConfig::default());
    let run = agent
        .run(
            "Echo the word ping through the echo tool.",
            &RunConfig::default(),
        )
        .await;
    assert!(
        run.is_ok(),
        "golden multi_turn_tool_results: the scripted run must complete: {run:?}"
    );
    golden_calls("multi_turn_tool_results", &client.calls());
}

/// A scripted non-streaming client whose responses carry reasoning
/// traces.
///
/// The mock's response queue has no thinking lane, and this client's
/// scenario is exactly where thinking parts ride across turns — so it
/// serves hand-built assistant messages (a reasoning trace ahead of a
/// tool call, or ahead of the final text) on the non-streaming
/// transport while recording every outbound request, the same
/// request-and-options pair [`RecordingClient`] captures for the
/// mock-driven scenarios.
struct ReasoningScriptClient {
    /// One assistant message with its stop reason per turn, in order.
    ///
    /// Each `create_message`-family call pops the front entry; an
    /// exhausted script fails the call, which fails the scenario — a
    /// golden run must script every turn it drives.
    script: Mutex<Vec<(Message, loopctl::stream::StreamStopReason)>>,

    /// Every recorded call, oldest first.
    ///
    /// Each entry is the outbound request paired with the resolved
    /// request options, cloned at call time — the pair the engine
    /// hands the provider.
    calls: Mutex<Vec<(StreamRequest, RequestOptions)>>,
}

impl ReasoningScriptClient {
    /// Wrap a turn script for recording.
    fn new(script: Vec<(Message, loopctl::stream::StreamStopReason)>) -> Self {
        Self {
            script: Mutex::new(script),
            calls: Mutex::new(Vec::new()),
        }
    }

    /// A snapshot of every recorded call, oldest first.
    fn calls(&self) -> Vec<(StreamRequest, RequestOptions)> {
        self.calls.lock().expect("recorded calls lock").clone()
    }

    /// Record one call, then pop the next scripted response.
    ///
    /// An exhausted script fails the call with a typed error naming the
    /// fixture bug — never a panic, so a miscounted scenario reports its
    /// drift instead of poisoning the script lock.
    fn serve(&self, request: &StreamRequest) -> Result<NonStreamingResponse, ApiError> {
        self.calls
            .lock()
            .expect("recorded calls lock")
            .push((request.clone(), RequestOptions::default()));
        let mut script = self.script.lock().expect("response script lock");
        if script.is_empty() {
            return Err(ApiError::api(
                "reasoning script exhausted — the scenario drove more model calls than it scripted",
            ));
        }
        let (message, stop_reason) = script.remove(0);
        Ok(NonStreamingResponse {
            message,
            stop_reason,
            usage: None,
        })
    }
}

impl ApiClient for ReasoningScriptClient {
    fn model(&self) -> String {
        "reasoning-model".to_string()
    }

    fn stream_messages(
        &self,
        _request: &StreamRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<StreamEvent, ApiError>> + Send + 'static>> {
        Box::pin(futures::stream::empty())
    }

    fn create_message(
        &self,
        request: &StreamRequest,
    ) -> Pin<Box<dyn Future<Output = Result<NonStreamingResponse, ApiError>> + Send + '_>> {
        let request = request.clone();
        Box::pin(async move { self.serve(&request) })
    }
}

#[test]
fn an_exhausted_reasoning_script_fails_the_call_instead_of_panicking() {
    let client = ReasoningScriptClient::new(Vec::new());
    let error = client
        .serve(&StreamRequest::new(Vec::new()))
        .expect_err("an exhausted script must fail the call, never panic");
    assert!(
        error.to_string().contains("reasoning script exhausted"),
        "the failure names the fixture bug so the scenario's drift is readable: {error}"
    );
    assert!(
        client.serve(&StreamRequest::new(Vec::new())).is_err(),
        "a second call fails cleanly too — the script lock was never poisoned by a panic"
    );
}

/// A turn script entry: a reasoning trace ahead of a tool call.
fn reasoning_tool_turn(
    trace: &str,
    call_id: &str,
    input: &str,
) -> (Message, loopctl::stream::StreamStopReason) {
    (
        Message::new(
            Role::Assistant,
            vec![
                MessagePart::Thinking {
                    text: trace.to_string(),
                    signature: None,
                    redacted: None,
                },
                MessagePart::tool_call(call_id, "echo", json!({"text": input})),
            ],
        ),
        loopctl::stream::StreamStopReason::ToolCall,
    )
}

/// A turn script entry: a reasoning trace ahead of the final answer.
fn reasoning_final_turn(trace: &str, answer: &str) -> (Message, loopctl::stream::StreamStopReason) {
    (
        Message::new(
            Role::Assistant,
            vec![
                MessagePart::Thinking {
                    text: trace.to_string(),
                    signature: None,
                    redacted: None,
                },
                MessagePart::text(answer),
            ],
        ),
        loopctl::stream::StreamStopReason::EndTurn,
    )
}

#[tokio::test]
async fn session_scoped_reasoning_request_is_golden() {
    let client = Arc::new(ReasoningScriptClient::new(vec![
        reasoning_tool_turn(
            "weighing whether to echo first",
            "call_gold_reason_1",
            "first",
        ),
        reasoning_tool_turn(
            "the first echo landed; one more pass",
            "call_gold_reason_2",
            "second",
        ),
        reasoning_final_turn("both passes done; settling", "settled after two passes"),
    ]));
    let registry = ToolRegistry::new();
    registry.register(FixtureTool {
        name: "echo",
        description: "Echo a word back",
        reply: "pong",
    });
    let mut agent = BareLoop::new(Arc::clone(&client), registry, SessionConfig::default());
    agent.set_turn_mode(loopctl::engine::core::TurnMode::NonStreaming);
    let run = agent
        .run(
            "Reason through two echo passes, then settle.",
            &RunConfig::default(),
        )
        .await;
    assert!(
        run.is_ok(),
        "golden session_scoped_reasoning: the scripted run must complete: {run:?}"
    );
    golden_calls("session_scoped_reasoning", &client.calls());
}

#[tokio::test]
async fn fallback_routing_is_golden() {
    let manager = FallbackManager::new(1, 1);
    manager
        .set_original_model("primary-model".to_string())
        .unwrap();
    manager
        .set_fallback_model("fallback-model")
        .expect("the fallback model registers");
    let client = Arc::new(RecordingClient::new(
        MockApiClient::new("primary-model").with_text_response("served by the fallback"),
        vec![Some("scripted permanent auth failure".to_string())],
    ));
    let managers = LoopManagers::new().with_fallback(manager);
    let mut agent = BareLoop::new_with_managers(
        Arc::clone(&client),
        ToolRegistry::new(),
        SessionConfig::default(),
        managers,
    );
    let first = agent
        .run(
            "Route me to whichever model is healthy.",
            &RunConfig::default(),
        )
        .await;
    assert!(
        first.is_err(),
        "golden fallback_routed: the scripted failure must fail the first run"
    );
    let second = agent
        .run(
            "Route me to whichever model is healthy.",
            &RunConfig::default(),
        )
        .await;
    assert!(
        second.is_ok(),
        "golden fallback_routed: the fallback model serves the second run: {second:?}"
    );
    golden_calls("fallback_routed", &client.calls());
}

#[tokio::test]
async fn constrained_decode_is_golden() {
    let client = Arc::new(RecordingClient::new(
        MockApiClient::new("golden-model").with_text_response("{\"greeting\": \"hello\"}"),
        Vec::new(),
    ));
    let registry = ToolRegistry::new();
    registry.register(FixtureTool {
        name: "read_note",
        description: "Read a saved note by title",
        reply: "note-body",
    });
    let mut agent = BareLoop::new(Arc::clone(&client), registry, SessionConfig::default());
    agent.set_request_options(RequestOptions::new().with_response_format(ResponseFormat {
        name: "greeting".to_string(),
        schema: json!({
            "type": "object",
            "properties": {"greeting": {"type": "string"}},
            "required": ["greeting"],
            "additionalProperties": false
        }),
        strict: true,
    }));
    let run = agent
        .run("Return a greeting object.", &RunConfig::default())
        .await;
    assert!(
        run.is_ok(),
        "golden constrained_decode: the scripted run must complete: {run:?}"
    );
    golden_calls("constrained_decode", &client.calls());
}

#[tokio::test]
async fn memory_injection_is_golden() {
    let memory = Arc::new(InMemoryStore::new());
    memory
        .store(MemoryEntry::new(
            MemoryCategory::Insight,
            "catch request drift with committed golden bytes",
        ))
        .await
        .expect("the memory store accepts the fixture entry");
    memory
        .store(MemoryEntry::new(
            MemoryCategory::Strategy,
            "a refactor changes request construction only when its goldens change",
        ))
        .await
        .expect("the memory store accepts the fixture entry");
    let client = Arc::new(RecordingClient::new(
        MockApiClient::new("golden-model").with_text_response("caught"),
        Vec::new(),
    ));
    let managers = LoopManagers::new().with_memory(memory);
    let mut agent = BareLoop::new_with_managers(
        Arc::clone(&client),
        ToolRegistry::new(),
        SessionConfig::default(),
        managers,
    );
    let run = agent
        .run(
            "How should request drift be caught in a refactor of request construction?",
            &RunConfig::default(),
        )
        .await;
    assert!(
        run.is_ok(),
        "golden memory_injected: the scripted run must complete: {run:?}"
    );
    golden_calls("memory_injected", &client.calls());
}

#[tokio::test]
#[cfg(feature = "openai")]
async fn openai_wire_body_is_golden() {
    golden_wire_body("openai_wire", |base| {
        loopctl::provider::OpenAiClient::builder()
            .with_api_key("golden-key")
            .with_base_url(format!("{base}/v1"))
            .with_model("golden-model")
            .build()
            .expect("the openai client builds")
    })
    .await;
}

#[tokio::test]
#[cfg(feature = "anthropic")]
async fn anthropic_wire_body_is_golden() {
    golden_wire_body("anthropic_wire", |base| {
        loopctl::provider::AnthropicClient::builder()
            .with_api_key("golden-key")
            .with_base_url(base.to_string())
            .with_model("golden-model")
            .build()
            .expect("the anthropic client builds")
    })
    .await;
}

#[tokio::test]
#[cfg(feature = "gemini")]
async fn gemini_wire_body_is_golden() {
    golden_wire_body("gemini_wire", |base| {
        loopctl::provider::GeminiClient::builder()
            .with_api_key("golden-key")
            .with_base_url(format!("{base}/v1beta"))
            .with_model("golden-model")
            .build()
            .expect("the gemini client builds")
    })
    .await;
}

#[tokio::test]
#[cfg(feature = "gemini")]
async fn a_signed_thought_part_on_the_gemini_wire_is_golden() {
    let request = StreamRequest::new(vec![
        Message::user("Check the weather in Paris with the weather tool."),
        Message::new(
            Role::Assistant,
            vec![
                MessagePart::Thinking {
                    text: "pondering the request".into(),
                    signature: Some("golden-signature".into()),
                    redacted: None,
                },
                MessagePart::tool_call_with_signature(
                    "call_gold_weather",
                    "get_weather",
                    json!({"city": "Paris"}),
                    Some("golden-call-signature".into()),
                ),
            ],
        ),
        Message::new(
            Role::User,
            vec![MessagePart::tool_result(
                "call_gold_weather",
                "get_weather",
                "18 degrees, clear sky",
                false,
            )],
        ),
    ]);
    golden_wire_body_with_request(
        "gemini_wire_reasoning",
        |base| {
            loopctl::provider::GeminiClient::builder()
                .with_api_key("golden-key")
                .with_base_url(format!("{base}/v1beta"))
                .with_model("golden-model")
                .build()
                .expect("the gemini client builds")
        },
        request,
    )
    .await;
}

#[tokio::test]
#[cfg(feature = "openai")]
async fn a_high_effort_reaches_the_openai_wire() {
    golden_wire_body_with_options(
        "openai_wire_effort",
        |base| {
            loopctl::provider::OpenAiClient::builder()
                .with_api_key("golden-key")
                .with_base_url(format!("{base}/v1"))
                .with_model("golden-model")
                .build()
                .expect("the openai client builds")
        },
        RequestOptions::new().with_effort(loopctl::structured::ThinkingEffort::High),
    )
    .await;
}

#[tokio::test]
#[cfg(feature = "anthropic")]
async fn a_high_effort_reaches_the_anthropic_wire() {
    golden_wire_body_with_options(
        "anthropic_wire_effort",
        |base| {
            loopctl::provider::AnthropicClient::builder()
                .with_api_key("golden-key")
                .with_base_url(base.to_string())
                .with_model("golden-model")
                .build()
                .expect("the anthropic client builds")
        },
        RequestOptions::new().with_effort(loopctl::structured::ThinkingEffort::High),
    )
    .await;
}

#[tokio::test]
#[cfg(feature = "gemini")]
async fn a_high_effort_reaches_the_gemini_wire() {
    golden_wire_body_with_options(
        "gemini_wire_effort",
        |base| {
            loopctl::provider::GeminiClient::builder()
                .with_api_key("golden-key")
                .with_base_url(format!("{base}/v1beta"))
                .with_model("golden-model")
                .build()
                .expect("the gemini client builds")
        },
        RequestOptions::new().with_effort(loopctl::structured::ThinkingEffort::High),
    )
    .await;
}

#[tokio::test]
async fn effort_rides_the_model_override_seam() {
    let client = Arc::new(RecordingClient::new(
        MockApiClient::new("golden-model").with_text_response("done"),
        Vec::new(),
    ));
    let mut agent = BareLoop::new(
        Arc::clone(&client),
        ToolRegistry::new(),
        SessionConfig::default(),
    );
    agent.set_request_options(
        RequestOptions::new()
            .with_model("golden-effort-model")
            .with_effort(loopctl::structured::ThinkingEffort::High),
    );
    let run = agent
        .run("Reply with the single word: done.", &RunConfig::default())
        .await;
    assert!(
        run.is_ok(),
        "golden effort_injected: the scripted run must complete: {run:?}"
    );
    golden_calls("effort_injected", &client.calls());
}

/// A fresh scratch directory unique to this test process.
///
/// Uniqueness comes from the process id plus the tag, so parallel test
/// binaries never share a scratch path. The meta-pins own creation and
/// cleanup of their directory; scenario tests never touch scratch
/// space — their goldens live in the committed tree.
fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("loopctl-golden-pin-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the scratch directory is creatable");
    dir
}

/// The panic payload as text, for asserting on failure messages.
///
/// `catch_unwind` yields an opaque `Any` that carries either a `String`
/// or a `&str` depending on how the panic was formatted; this renders
/// either to owned text so a pin can assert that a failure named its
/// scenario without matching on the payload type first.
fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else if let Some(text) = payload.downcast_ref::<&str>() {
        (*text).to_string()
    } else {
        "<non-string panic payload>".to_string()
    }
}

#[test]
fn golden_diff_fails_loudly() {
    let dir = scratch_dir("diff");
    let path = dir.join("drifted.json");
    std::fs::write(&path, render_canonical(&json!({"answer": "frozen"})))
        .expect("the scratch golden writes");

    let drift = std::panic::catch_unwind(|| {
        compare_golden("drift_pin", &path, &json!({"answer": "rebuilt"}));
    })
    .expect_err("a drifted construction must fail the comparison");
    let message = panic_message(&drift);
    assert!(
        message.contains("drift_pin") && message.contains("drifted"),
        "the failure must name the scenario and the drift: {message}"
    );

    let missing = std::panic::catch_unwind(|| {
        compare_golden("absent_pin", &dir.join("absent.json"), &json!({}));
    })
    .expect_err("a missing golden must fail the comparison");
    let message = panic_message(&missing);
    assert!(
        message.contains("absent_pin"),
        "the missing-golden failure must name the scenario: {message}"
    );

    let corrupt = dir.join("corrupt.json");
    std::fs::write(&corrupt, "not json").expect("the corrupt golden writes");
    let corrupt_panic = std::panic::catch_unwind(|| {
        compare_golden("corrupt_pin", &corrupt, &json!({}));
    })
    .expect_err("a corrupt golden must fail the comparison");
    let message = panic_message(&corrupt_panic);
    assert!(
        message.contains("corrupt_pin"),
        "the corrupt-golden failure must name the scenario: {message}"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn update_goldens_is_explicit() {
    let dir = scratch_dir("explicit");
    let path = dir.join("explicit.json");
    let frozen = render_canonical(&json!({"mode": "frozen"}));
    std::fs::write(&path, &frozen).expect("the scratch golden writes");

    assert!(!is_update_mode(None), "an unset variable is compare mode");
    assert!(
        !is_update_mode(Some("yes")),
        "only the exact value 1 is update mode"
    );
    assert!(is_update_mode(Some("1")));

    let drift = std::panic::catch_unwind(|| {
        assert_golden_mode(
            "explicit_pin",
            &path,
            &json!({"mode": "regenerated"}),
            false,
        );
    })
    .expect_err("compare mode must fail a drift instead of writing it");
    let message = panic_message(&drift);
    assert!(
        message.contains("explicit_pin"),
        "the failure must name the scenario: {message}"
    );
    assert_eq!(
        std::fs::read_to_string(&path).expect("the scratch golden still reads"),
        frozen,
        "compare mode must leave the golden untouched"
    );

    assert_golden_mode("explicit_pin", &path, &json!({"mode": "regenerated"}), true);
    assert_eq!(
        std::fs::read_to_string(&path).expect("the regenerated golden reads"),
        render_canonical(&json!({"mode": "regenerated"})),
        "update mode rewrites the golden to the built value"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The structured-exclusivity claim, pinned at the wire: a
/// `response_format` option removes the tool array from the body the
/// provider built — a regression emitting both fails here instead of
/// only against the live API.
async fn constrained_wire_omits_tools<C: ApiClient>(build_client: impl FnOnce(&str) -> C) -> Value {
    let server = httpmock::MockServer::start_async().await;
    let recording = server
        .record_async(|rule| {
            rule.filter(|when| {
                when.any_request();
            });
        })
        .await;
    let client = build_client(&server.base_url());
    let request = shared_conversation();
    let options = loopctl::structured::RequestOptions::new().with_response_format(
        loopctl::structured::ResponseFormat {
            name: "out".to_string(),
            schema: serde_json::json!({"type": "object"}),
            strict: false,
        },
    );
    let mut stream = client.stream_messages_with_options(&request, options);
    while stream.next().await.is_some() {}
    let bytes = recording
        .export_async()
        .await
        .expect("the recording exports")
        .expect("the provider client sent its request");
    let body = first_recorded_request_body(&String::from_utf8_lossy(&bytes));
    let value: Value = serde_json::from_str(&body)
        .unwrap_or_else(|error| panic!("the constrained wire body is not JSON: {error}"));
    value
}

#[tokio::test]
#[cfg(feature = "openai")]
async fn openai_constrained_wire_omits_tools() {
    let value = constrained_wire_omits_tools(|base| {
        loopctl::provider::OpenAiClient::builder()
            .with_api_key("golden-key")
            .with_base_url(format!("{base}/v1"))
            .with_model("golden-model")
            .build()
            .expect("the openai client builds")
    })
    .await;
    assert!(
        value.get("tools").is_none(),
        "the openai-shaped body carries no tools array at all under a format"
    );
}

#[tokio::test]
#[cfg(feature = "anthropic")]
async fn anthropic_constrained_wire_omits_tools() {
    let value = constrained_wire_omits_tools(|base| {
        loopctl::provider::AnthropicClient::builder()
            .with_api_key("golden-key")
            .with_base_url(base.to_string())
            .with_model("golden-model")
            .build()
            .expect("the anthropic client builds")
    })
    .await;
    // Anthropic expresses the format as a forced tool: the registry's
    // tools are gone and exactly the forced entry remains.
    let tools = value
        .get("tools")
        .and_then(Value::as_array)
        .expect("the forced tool rides the tools array");
    assert_eq!(
        tools.len(),
        1,
        "one forced tool, not the registry: {tools:?}"
    );
    assert_eq!(
        tools[0].get("name").and_then(Value::as_str),
        Some("out"),
        "the forced entry is the format's own tool"
    );
}

#[tokio::test]
#[cfg(feature = "gemini")]
async fn gemini_constrained_wire_omits_tools() {
    let value = constrained_wire_omits_tools(|base| {
        loopctl::provider::GeminiClient::builder()
            .with_api_key("golden-key")
            .with_base_url(base.to_string())
            .with_model("golden-model")
            .build()
            .expect("the gemini client builds")
    })
    .await;
    assert!(
        value.get("tools").is_none(),
        "the gemini body carries no tools array at all under a format"
    );
}

/// The 1×1 transparent PNG every image scenario pins, as base64.
///
/// Small enough to read in a golden and unambiguous in its media type, so
/// the three wires' image shapes are compared on identical bytes.
const ONE_PIXEL_PNG: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";

/// A request whose user message carries a line of text, the one-pixel PNG,
/// and a second line of text.
///
/// The image sits between two text parts on purpose: a golden over this
/// request pins not only the image's wire shape but its place in part
/// order beside the text, on every wire.
fn image_request() -> StreamRequest {
    StreamRequest::new(vec![loopctl::message::Message::new(
        loopctl::message::Role::User,
        vec![
            loopctl::message::MessagePart::text("What is in this picture?"),
            loopctl::message::MessagePart::Image {
                source: loopctl::message::ImageSource::new_base64("image/png", ONE_PIXEL_PNG),
            },
            loopctl::message::MessagePart::text("Answer in one word."),
        ],
    )])
}

/// A request whose assistant message carries an image.
///
/// Providers reject one there, so every wire refuses it before the body is
/// built rather than dropping it as they used to.
fn assistant_image_request() -> StreamRequest {
    StreamRequest::new(vec![loopctl::message::Message::new(
        loopctl::message::Role::Assistant,
        vec![
            loopctl::message::MessagePart::text("Here is the chart I meant."),
            loopctl::message::MessagePart::Image {
                source: loopctl::message::ImageSource::new_base64("image/png", ONE_PIXEL_PNG),
            },
        ],
    )])
}

/// Drive every entry point of one wire with `request` and expect each to
/// refuse it with a configuration error naming the wire, before any request
/// leaves.
///
/// The base URL points at a closed port on purpose: a wire that let the
/// part through would answer with a transport error instead, which is not
/// the configuration error this asserts, so a regressed refusal fails here
/// rather than passing on a different error.
async fn assert_refused_on_every_entry_point<C: ApiClient>(
    request: &StreamRequest,
    wire: &str,
    build_client: impl FnOnce(&str) -> C,
    what: &str,
) {
    let client = build_client("http://127.0.0.1:9");
    let mut stream = client.stream_messages(request);
    let first = stream
        .next()
        .await
        .expect("a refusal is the stream's first item");
    let error = first.expect_err("the stream yields the refusal");
    assert!(
        matches!(&error, ApiError::Config(message) if message.contains(wire)),
        "{wire}: {what} is a configuration error naming the wire, got {error:?}"
    );
    let error = client
        .create_message(request)
        .await
        .expect_err("the non-streaming path refuses it too");
    assert!(
        matches!(&error, ApiError::Config(message) if message.contains(wire)),
        "{wire}: the non-streaming path names the wire too, got {error:?}"
    );
    // The options-bearing entry points guard separately on some wires, so
    // each is driven on its own.
    let mut stream = client.stream_messages_with_options(request, RequestOptions::default());
    let error = stream
        .next()
        .await
        .expect("the refusal is the options stream's first item")
        .expect_err("the options stream yields the refusal");
    assert!(
        matches!(&error, ApiError::Config(message) if message.contains(wire)),
        "{wire}: stream_messages_with_options names the wire, got {error:?}"
    );
    let error = client
        .create_message_with_options(request, RequestOptions::default())
        .await
        .expect_err("create_message_with_options refuses it too");
    assert!(
        matches!(&error, ApiError::Config(message) if message.contains(wire)),
        "{wire}: create_message_with_options names the wire, got {error:?}"
    );
}

/// All four entry points of one wire refuse an image in an assistant
/// message with a configuration error naming the wire, before any request
/// leaves.
async fn assert_assistant_image_is_refused<C: ApiClient>(
    wire: &str,
    build_client: impl FnOnce(&str) -> C,
) {
    assert_refused_on_every_entry_point(
        &assistant_image_request(),
        wire,
        build_client,
        "an image in an assistant message",
    )
    .await;
}

#[tokio::test]
#[cfg(feature = "openai")]
async fn test_openai_request_carries_image_url_data_urls() {
    golden_wire_body_with_request(
        "openai_wire_image",
        |base| {
            loopctl::provider::OpenAiClient::builder()
                .with_api_key("golden-key")
                .with_base_url(format!("{base}/v1"))
                .with_model("golden-model")
                .build()
                .expect("the openai client builds")
        },
        image_request(),
    )
    .await;
}

#[tokio::test]
#[cfg(feature = "anthropic")]
async fn test_anthropic_request_carries_image_blocks() {
    golden_wire_body_with_request(
        "anthropic_wire_image",
        |base| {
            loopctl::provider::AnthropicClient::builder()
                .with_api_key("golden-key")
                .with_base_url(base.to_string())
                .with_model("golden-model")
                .build()
                .expect("the anthropic client builds")
        },
        image_request(),
    )
    .await;
}

#[tokio::test]
#[cfg(feature = "gemini")]
async fn test_gemini_request_carries_inline_data_for_images() {
    golden_wire_body_with_request(
        "gemini_wire_image",
        |base| {
            loopctl::provider::GeminiClient::builder()
                .with_api_key("golden-key")
                .with_base_url(format!("{base}/v1beta"))
                .with_model("golden-model")
                .build()
                .expect("the gemini client builds")
        },
        image_request(),
    )
    .await;
}

#[tokio::test]
async fn test_assistant_image_part_is_refused() {
    #[cfg(feature = "openai")]
    assert_assistant_image_is_refused("openai", |base| {
        loopctl::provider::OpenAiClient::builder()
            .with_api_key("refusal-key")
            .with_base_url(format!("{base}/v1"))
            .with_model("refusal-model")
            .build()
            .expect("the openai client builds")
    })
    .await;
    #[cfg(feature = "anthropic")]
    assert_assistant_image_is_refused("anthropic", |base| {
        loopctl::provider::AnthropicClient::builder()
            .with_api_key("refusal-key")
            .with_base_url(base.to_string())
            .with_model("refusal-model")
            .build()
            .expect("the anthropic client builds")
    })
    .await;
    #[cfg(feature = "gemini")]
    assert_assistant_image_is_refused("gemini", |base| {
        loopctl::provider::GeminiClient::builder()
            .with_api_key("refusal-key")
            .with_base_url(format!("{base}/v1beta"))
            .with_model("refusal-model")
            .build()
            .expect("the gemini client builds")
    })
    .await;
}

/// The bytes every document scenario attaches, as base64: `%PDF-1.4`
/// and a newline.
///
/// A PDF-shaped prefix and nothing more — no objects, no `xref` — which
/// is all a golden needs: it compares the bytes the wire sends and never
/// asks a provider's parser to read them. The cassette scenarios carry a
/// real one-page PDF for the provider that does.
const ONE_PAGE_PDF: &str = "JVBERi0xLjQK";

/// The document part every document scenario attaches.
///
/// The PDF-shaped prefix under the title `a.pdf`, so a golden reads the
/// bytes and the name a wire sends without a real file in the fixture.
fn attached_document() -> MessagePart {
    MessagePart::document_pdf(Some("a.pdf"), ONE_PAGE_PDF)
}

/// A request whose user message carries a line of text, the one-page PDF,
/// and a second line of text.
///
/// The document sits between two text parts on purpose, as the image does in
/// [`image_request`]: a golden over this request pins the document's wire
/// shape and its place in part order beside the text, on every wire.
fn document_request() -> StreamRequest {
    StreamRequest::new(vec![Message::new(
        Role::User,
        vec![
            MessagePart::text("What does this document say?"),
            attached_document(),
            MessagePart::text("Answer in one word."),
        ],
    )])
}

/// A request whose assistant message carries a document.
///
/// No provider accepts a document there, so every wire refuses it before
/// the body is built.
fn assistant_document_request() -> StreamRequest {
    StreamRequest::new(vec![Message::new(
        Role::Assistant,
        vec![
            MessagePart::text("Here is the file I meant."),
            attached_document(),
        ],
    )])
}

/// A request whose user message carries a tool call beside the document.
///
/// No engine builds the shape — a tool call belongs in an assistant
/// message — and the OpenAI wire's tool-call branch would send the message
/// without the media; every carrying wire refuses it by name instead, so
/// the part is never stripped from a request.
fn tool_call_beside_document_request() -> StreamRequest {
    StreamRequest::new(vec![Message::new(
        Role::User,
        vec![
            MessagePart::tool_call("call_1", "echo", json!({})),
            MessagePart::text("run it"),
            attached_document(),
        ],
    )])
}

/// A request whose user message carries a tool call beside an image.
///
/// The image sibling of `tool_call_beside_document_request`, pinned on the
/// OpenAI wire alone.
#[cfg(feature = "openai")]
fn tool_call_beside_image_request() -> StreamRequest {
    StreamRequest::new(vec![Message::new(
        Role::User,
        vec![
            MessagePart::tool_call("call_1", "echo", json!({})),
            MessagePart::Image {
                source: loopctl::message::ImageSource::new_base64("image/png", ONE_PIXEL_PNG),
            },
        ],
    )])
}

/// A request whose user message carries a document and whose assistant
/// message, behind it, carries an image.
///
/// Bedrock's Anthropic path refuses both, by different rules — the
/// document by the wire, the image by its role — so the pair pins which
/// one the refusal names: the first in message order. A wire that carries
/// documents refuses only the image, which pins that the document passed.
#[cfg(any(feature = "anthropic", feature = "bedrock"))]
fn document_then_assistant_image_request() -> StreamRequest {
    StreamRequest::new(vec![
        Message::new(
            Role::User,
            vec![
                MessagePart::text("What does this document say?"),
                attached_document(),
            ],
        ),
        Message::new(
            Role::Assistant,
            vec![MessagePart::Image {
                source: loopctl::message::ImageSource::new_base64("image/png", ONE_PIXEL_PNG),
            }],
        ),
    ])
}

/// [`document_then_assistant_image_request`] with its two messages swapped.
///
/// The assistant image now comes first, so it names the refusal where the
/// document did.
#[cfg(feature = "bedrock")]
fn assistant_image_then_document_request() -> StreamRequest {
    let mut messages = document_then_assistant_image_request().messages;
    messages.swap(0, 1);
    StreamRequest::new(messages)
}

/// Every entry point of one wire refuses `request` with a configuration
/// error naming the wire and each of `needles`, before any request leaves.
///
/// The base URL points at a closed port on purpose, as in
/// [`assert_refused_on_every_entry_point`]: a wire that let the part through
/// would answer with a transport error, which is not the configuration error
/// this asserts.
async fn assert_refusal_names<C: ApiClient>(
    request: &StreamRequest,
    wire: &str,
    build_client: impl Fn(&str) -> C,
    what: &str,
    needles: &[&str],
) {
    let message = refusal_message(request, &build_client).await;
    for needle in needles {
        assert!(
            message.contains(needle),
            "{wire}: {what}: the refusal names {needle}, got {message:?}"
        );
    }
    assert_refused_on_every_entry_point(request, wire, |base| build_client(base), what).await;
}

/// The configuration error one wire refuses `request` with.
///
/// Read through the non-streaming entry point, which refuses before any
/// request leaves; the caller asserts on the words the refusal names.
async fn refusal_message<C: ApiClient>(
    request: &StreamRequest,
    build_client: impl Fn(&str) -> C,
) -> String {
    let client = build_client("http://127.0.0.1:9");
    let error = client
        .create_message(request)
        .await
        .expect_err("the request is refused before the wire");
    let ApiError::Config(message) = &error else {
        panic!("a configuration error, got {error:?}");
    };
    message.clone()
}

/// A Bedrock client factory on the scripted transport for one path.
///
/// Bedrock's builder takes no base URL, so the base every other wire's
/// factory takes is ignored; the double answers an empty `200`, which a
/// request that slipped a refusal fails to parse as something other than
/// the configuration error the refusal tests assert.
#[cfg(feature = "bedrock")]
fn bedrock_on(
    scripted: &Arc<scripted_transport::ScriptedTransport>,
    path: loopctl::provider::bedrock::BedrockPath,
) -> impl Fn(&str) -> loopctl::provider::bedrock::BedrockClient {
    use loopctl::transport::HttpTransport;

    let shared: Arc<scripted_transport::ScriptedTransport> = Arc::clone(scripted);
    let transport: Arc<dyn HttpTransport> = shared;
    move |_: &str| {
        loopctl::provider::bedrock::BedrockClient::builder()
            .region("us-east-1")
            .access_key_id("AKIA_TEST")
            .secret_access_key("secret")
            .model("refusal-model")
            .path(path)
            .with_transport(Arc::clone(&transport))
            .build()
            .expect("the bedrock client builds")
    }
}

#[cfg(feature = "openai")]
fn openai_builder(key: &str, base: &str, model: &str) -> loopctl::provider::OpenAiClient {
    loopctl::provider::OpenAiClient::builder()
        .with_api_key(key)
        .with_base_url(format!("{base}/v1"))
        .with_model(model)
        .build()
        .expect("the openai client builds")
}

#[cfg(feature = "anthropic")]
fn anthropic_builder(key: &str, base: &str, model: &str) -> loopctl::provider::AnthropicClient {
    loopctl::provider::AnthropicClient::builder()
        .with_api_key(key)
        .with_base_url(base.to_string())
        .with_model(model)
        .build()
        .expect("the anthropic client builds")
}

#[cfg(feature = "gemini")]
fn gemini_builder(key: &str, base: &str, model: &str) -> loopctl::provider::GeminiClient {
    loopctl::provider::GeminiClient::builder()
        .with_api_key(key)
        .with_base_url(format!("{base}/v1beta"))
        .with_model(model)
        .build()
        .expect("the gemini client builds")
}

#[tokio::test]
#[cfg(feature = "openai")]
async fn test_openai_request_carries_file_part() {
    golden_wire_body_with_request(
        "openai_wire_document",
        |base| openai_builder("golden-key", base, "golden-model"),
        document_request(),
    )
    .await;
}

#[tokio::test]
#[cfg(feature = "anthropic")]
async fn test_anthropic_request_carries_pdf_blocks() {
    golden_wire_body_with_request(
        "anthropic_wire_document",
        |base| anthropic_builder("golden-key", base, "golden-model"),
        document_request(),
    )
    .await;
}

#[tokio::test]
#[cfg(feature = "gemini")]
async fn test_gemini_request_carries_inline_data_for_pdf() {
    golden_wire_body_with_request(
        "gemini_wire_document",
        |base| gemini_builder("golden-key", base, "golden-model"),
        document_request(),
    )
    .await;
}

#[tokio::test]
async fn test_assistant_document_part_is_refused_on_every_wire() {
    #[cfg(feature = "openai")]
    assert_refusal_names(
        &assistant_document_request(),
        "openai",
        |base| openai_builder("refusal-key", base, "refusal-model"),
        "a document in an assistant message",
        &["document", "assistant"],
    )
    .await;
    #[cfg(feature = "anthropic")]
    assert_refusal_names(
        &assistant_document_request(),
        "anthropic",
        |base| anthropic_builder("refusal-key", base, "refusal-model"),
        "a document in an assistant message",
        &["document", "assistant"],
    )
    .await;
    #[cfg(feature = "gemini")]
    assert_refusal_names(
        &assistant_document_request(),
        "gemini",
        |base| gemini_builder("refusal-key", base, "refusal-model"),
        "a document in an assistant message",
        &["document", "assistant"],
    )
    .await;
}

#[tokio::test]
async fn test_a_media_part_beside_a_tool_call_is_refused_by_name() {
    #[cfg(feature = "openai")]
    assert_refusal_names(
        &tool_call_beside_document_request(),
        "openai",
        |base| openai_builder("refusal-key", base, "refusal-model"),
        "a document beside a tool call",
        &["document", "tool call", "user"],
    )
    .await;
    #[cfg(feature = "openai")]
    assert_refusal_names(
        &tool_call_beside_image_request(),
        "openai",
        |base| openai_builder("refusal-key", base, "refusal-model"),
        "an image beside a tool call",
        &["image", "tool call", "user"],
    )
    .await;
    #[cfg(feature = "anthropic")]
    assert_refusal_names(
        &tool_call_beside_document_request(),
        "anthropic",
        |base| anthropic_builder("refusal-key", base, "refusal-model"),
        "a document beside a tool call",
        &["document", "tool call", "user"],
    )
    .await;
    #[cfg(feature = "gemini")]
    assert_refusal_names(
        &tool_call_beside_document_request(),
        "gemini",
        |base| gemini_builder("refusal-key", base, "refusal-model"),
        "a document beside a tool call",
        &["document", "tool call", "user"],
    )
    .await;
}

#[cfg(any(feature = "anthropic", feature = "bedrock"))]
#[tokio::test]
async fn test_the_first_uncarried_part_in_message_order_names_the_refusal() {
    #[cfg(feature = "anthropic")]
    {
        let carrying_wire =
            refusal_message(&document_then_assistant_image_request(), &|base: &str| {
                anthropic_builder("refusal-key", base, "refusal-model")
            })
            .await;
        assert!(
            carrying_wire.contains("image") && !carrying_wire.contains("document"),
            "on a wire that carries documents the user document passes and the assistant image behind it names the refusal, as before: {carrying_wire:?}"
        );
    }
    #[cfg(feature = "bedrock")]
    {
        use loopctl::provider::bedrock::BedrockPath;

        let scripted = scripted_transport::ScriptedTransport::shared(Vec::new());
        let anthropic_path = bedrock_on(&scripted, BedrockPath::Anthropic);
        let document_first =
            refusal_message(&document_then_assistant_image_request(), &anthropic_path).await;
        assert!(
            document_first.contains("document") && !document_first.contains("image"),
            "the user message comes first, so its document names the refusal, not the assistant image behind it: {document_first:?}"
        );
        let image_first =
            refusal_message(&assistant_image_then_document_request(), &anthropic_path).await;
        assert!(
            image_first.contains("image") && !image_first.contains("document"),
            "the assistant message comes first, so its image names the refusal, not the user document behind it: {image_first:?}"
        );
        assert_refused_on_every_entry_point(
            &document_then_assistant_image_request(),
            "bedrock",
            anthropic_path,
            "a media part the wire cannot carry",
        )
        .await;
        assert!(
            scripted.seen().is_empty(),
            "a refusal leaves nothing for the transport; {} request(s) reached it",
            scripted.seen().len()
        );
    }
}

#[cfg(feature = "bedrock")]
#[tokio::test]
async fn test_bedrock_refuses_media_parts_loudly() {
    use loopctl::provider::bedrock::BedrockPath;

    let scripted = scripted_transport::ScriptedTransport::shared(Vec::new());
    for path in [BedrockPath::Anthropic, BedrockPath::Converse] {
        assert_refusal_names(
            &document_request(),
            "bedrock",
            bedrock_on(&scripted, path),
            "a document on Bedrock",
            &["document", "bedrock"],
        )
        .await;
        assert_refusal_names(
            &assistant_document_request(),
            "bedrock",
            bedrock_on(&scripted, path),
            "a document in an assistant message on Bedrock",
            &["document", "assistant", "bedrock"],
        )
        .await;
    }
    assert_refusal_names(
        &image_request(),
        "bedrock",
        bedrock_on(&scripted, BedrockPath::Converse),
        "an image on the Converse path",
        &["image", "Converse"],
    )
    .await;
    assert!(
        scripted.seen().is_empty(),
        "a refusal leaves nothing for the transport; {} request(s) reached it — the double \
         answers an empty 200, so a refusal that regressed would already have failed above \
         as something other than a configuration error",
        scripted.seen().len()
    );
}

#[test]
fn test_existing_goldens_unchanged() {
    let mut files: Vec<String> = std::fs::read_dir(golden_dir())
        .expect("the golden directory lists")
        .filter_map(|entry| {
            let path = entry.expect("each golden entry reads").path();
            let is_json = path.extension().is_some_and(|ext| ext == "json");
            is_json.then(|| {
                path.file_name()
                    .map(|name| name.to_string_lossy().into_owned())
            })?
        })
        .collect();
    files.sort();
    assert_eq!(
        files,
        [
            "anthropic_wire.json",
            "anthropic_wire_document.json",
            "anthropic_wire_effort.json",
            "anthropic_wire_image.json",
            "anthropic_wire_provider_tools.json",
            "constrained_decode.json",
            "effort_injected.json",
            "fallback_routed.json",
            "gemini_wire.json",
            "gemini_wire_document.json",
            "gemini_wire_effort.json",
            "gemini_wire_image.json",
            "gemini_wire_provider_tools.json",
            "gemini_wire_reasoning.json",
            "memory_injected.json",
            "minimal_chat.json",
            "multi_turn_tool_results.json",
            "openai_wire.json",
            "openai_wire_document.json",
            "openai_wire_effort.json",
            "openai_wire_image.json",
            "openai_wire_provider_tools.json",
            "session_scoped_reasoning.json",
            "system_tools.json",
        ],
        "a golden is added, renamed, or removed on purpose: update this list in the same change"
    );
}

#[cfg(feature = "bedrock")]
#[tokio::test]
async fn test_provider_tools_are_refused_on_bedrock() {
    use loopctl::provider::bedrock::BedrockPath;
    use loopctl::structured::RequestOptions;
    use loopctl::tool::provider::ProviderToolDefinition;

    // The Converse wire forwards no provider tool and the Anthropic path
    // through Bedrock forwards none either, so both refuse before any byte
    // leaves — the trait's default `*_with_options` entry points, which
    // Bedrock keeps. The double answers an empty 200, so a refusal that
    // regressed would surface as something other than a configuration error.
    let scripted = scripted_transport::ScriptedTransport::shared(Vec::new());
    let options = RequestOptions::default()
        .with_provider_tools(vec![ProviderToolDefinition::new("web_search_20250305")]);
    for path in [BedrockPath::Anthropic, BedrockPath::Converse] {
        let client = bedrock_on(&scripted, path)("http://127.0.0.1:9");
        let request = StreamRequest::new(vec![Message::user("search for it")]);
        let error = client
            .stream_messages_with_options(&request, options.clone())
            .next()
            .await
            .expect("the refusal is the stream's first item")
            .expect_err("the stream yields the refusal");
        assert!(
            matches!(&error, ApiError::Config(message) if message.contains("provider_tools")),
            "{path:?}: provider tools are refused by name, got {error:?}"
        );
        let error = client
            .create_message_with_options(&request, options.clone())
            .await
            .expect_err("the non-streaming entry point refuses too");
        assert!(
            matches!(&error, ApiError::Config(message) if message.contains("provider_tools")),
            "{path:?}: the non-streaming entry point names the field too, got {error:?}"
        );
    }
    assert!(
        scripted.seen().is_empty(),
        "a refusal leaves nothing for the transport"
    );
}

/// Both `*_with_options` entry points of one wire refuse `options` with a
/// configuration error whose message carries `expected`, before any request
/// leaves.
async fn assert_refuses_options_on_every_wire<C: ApiClient>(
    wire: &str,
    build_client: impl FnOnce(&str) -> C,
    options: &RequestOptions,
    expected: &str,
) {
    // Port 9 is closed on purpose: a wire that let the options through would
    // answer with a transport error, which is not the configuration error
    // asserted here.
    let client = build_client("http://127.0.0.1:9");
    let request = StreamRequest::new(vec![Message::user("search for it")]);
    let error = client
        .stream_messages_with_options(&request, options.clone())
        .next()
        .await
        .expect("the refusal is the stream's first item")
        .expect_err("the stream yields the refusal");
    assert!(
        matches!(&error, ApiError::Config(message) if message.contains(expected)),
        "{wire}: {expected} is refused by name, got {error:?}"
    );
    let error = client
        .create_message_with_options(&request, options.clone())
        .await
        .expect_err("the non-streaming entry point refuses too");
    assert!(
        matches!(&error, ApiError::Config(message) if message.contains(expected)),
        "{wire}: the non-streaming entry point names it too, got {error:?}"
    );
}

#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
#[tokio::test]
async fn test_each_wire_refuses_the_provider_tools_it_cannot_spell() {
    use loopctl::structured::RequestOptions;
    use loopctl::tool::provider::ProviderToolDefinition;

    #[cfg(feature = "gemini")]
    assert_refuses_options_on_every_wire(
        "gemini",
        |base| {
            loopctl::provider::GeminiClient::builder()
                .with_api_key("refusal-key")
                .with_base_url(format!("{base}/v1beta"))
                .with_model("refusal-model")
                .build()
                .expect("the gemini client builds")
        },
        &RequestOptions::default()
            .with_provider_tools(vec![ProviderToolDefinition::new("web_search_20250305")]),
        "web_search_20250305",
    )
    .await;
    #[cfg(feature = "openai")]
    assert_refuses_options_on_every_wire(
        "openai",
        |base| {
            loopctl::provider::OpenAiClient::builder()
                .with_api_key("refusal-key")
                .with_base_url(format!("{base}/v1"))
                .with_model("refusal-model")
                .build()
                .expect("the openai client builds")
        },
        &RequestOptions::default()
            .with_provider_tools(vec![ProviderToolDefinition::new("google_search")]),
        "google_search",
    )
    .await;
    #[cfg(feature = "anthropic")]
    assert_refuses_options_on_every_wire(
        "anthropic",
        |base| {
            loopctl::provider::AnthropicClient::builder()
                .with_api_key("refusal-key")
                .with_base_url(base.to_string())
                .with_model("refusal-model")
                .build()
                .expect("the anthropic client builds")
        },
        &RequestOptions::default().with_provider_tools(vec![
            ProviderToolDefinition::new("web_search_20250305").with_config(json!("three")),
        ]),
        "not an object",
    )
    .await;
}

/// A history carrying the Anthropic server-tool blocks of one search, the
/// answer it grounded, and an OpenAI citation beside them: what a turn looks
/// like after a web-search exchange, with another wire's event along for the
/// drop.
#[cfg(feature = "anthropic")]
fn server_tool_history() -> StreamRequest {
    StreamRequest::new(vec![
        Message::user("What is Rust?"),
        Message::new(
            Role::Assistant,
            vec![
                MessagePart::provider_event(
                    "anthropic",
                    "server_tool_use",
                    json!({
                        "type": "server_tool_use",
                        "id": "srvtoolu_gold_1",
                        "name": "web_search",
                        "input": {"query": "Rust programming language"}
                    }),
                ),
                MessagePart::provider_event(
                    "anthropic",
                    "web_search_tool_result",
                    json!({
                        "type": "web_search_tool_result",
                        "tool_use_id": "srvtoolu_gold_1",
                        "content": [{
                            "type": "web_search_result",
                            "url": "https://rust-lang.org",
                            "title": "Rust Programming Language"
                        }]
                    }),
                ),
                MessagePart::text("Rust is a systems programming language."),
                MessagePart::provider_event(
                    "openai",
                    "url_citation",
                    json!({"type": "url_citation", "url": "https://example.com"}),
                ),
            ],
        ),
        Message::user("And who maintains it?"),
    ])
}

#[cfg(feature = "anthropic")]
#[tokio::test]
async fn test_anthropic_request_carries_server_tools_and_replays_events() {
    use loopctl::tool::provider::ProviderToolDefinition;

    let options = RequestOptions::default().with_provider_tools(vec![
        ProviderToolDefinition::new("web_search_20250305")
            .with_name("web_search")
            .with_config(json!({"max_uses": 3})),
        ProviderToolDefinition::new("code_execution_20250522"),
    ]);
    let body = golden_wire_body_for(
        "anthropic_wire_provider_tools",
        |base| {
            loopctl::provider::AnthropicClient::builder()
                .with_api_key("golden-key")
                .with_base_url(base.to_string())
                .with_model("claude-sonnet-4-5")
                .build()
                .expect("the anthropic client builds")
        },
        server_tool_history(),
        options,
    )
    .await;
    assert_eq!(
        body["tools"],
        json!([
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 3},
            {"type": "code_execution_20250522"},
        ]),
        "each definition spelled as a server tool, in the order given"
    );
    let history = &body["messages"][1]["content"];
    assert_eq!(
        history[0],
        json!({
            "type": "server_tool_use",
            "id": "srvtoolu_gold_1",
            "name": "web_search",
            "input": {"query": "Rust programming language"}
        }),
        "the server-tool block echoes byte-exact, first in its turn"
    );
    assert_eq!(
        history[1]["type"], "web_search_tool_result",
        "then its result"
    );
    assert_eq!(
        history[2],
        json!({"type": "text", "text": "Rust is a systems programming language."}),
        "then the answer, in its place"
    );
    assert_eq!(
        history.as_array().map(Vec::len),
        Some(3),
        "and nothing else: the OpenAI citation never reaches the Anthropic wire"
    );
}

#[cfg(feature = "gemini")]
#[tokio::test]
async fn test_gemini_request_carries_google_search() {
    use loopctl::tool::provider::ProviderToolDefinition;

    let body = golden_wire_body_for(
        "gemini_wire_provider_tools",
        |base| {
            loopctl::provider::GeminiClient::builder()
                .with_api_key("golden-key")
                .with_base_url(format!("{base}/v1beta"))
                .with_model("gemini-2.5-pro")
                .build()
                .expect("the gemini client builds")
        },
        shared_conversation(),
        RequestOptions::default().with_provider_tools(vec![
            ProviderToolDefinition::new("google_search").with_name("web"),
        ]),
    )
    .await;
    assert_eq!(
        body["tools"],
        json!([
            {"functionDeclarations": [{"name": "get_weather", "description": "Look up the current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]},
            {"googleSearch": {}},
        ]),
        "the search stands beside the function declarations as its own entry; the name had no carrier"
    );
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn test_openai_request_carries_web_search_options() {
    use loopctl::tool::provider::ProviderToolDefinition;

    let body = golden_wire_body_for(
        "openai_wire_provider_tools",
        |base| {
            loopctl::provider::OpenAiClient::builder()
                .with_api_key("golden-key")
                .with_base_url(format!("{base}/v1"))
                .with_model("gpt-5")
                .build()
                .expect("the openai client builds")
        },
        shared_conversation(),
        RequestOptions::default().with_provider_tools(vec![
            ProviderToolDefinition::new("web_search")
                .with_config(json!({"search_context_size": "medium"})),
        ]),
    )
    .await;
    assert_eq!(
        body["web_search_options"],
        json!({"search_context_size": "medium"}),
        "the definition's config is the options object"
    );
    assert_eq!(
        body["tools"].as_array().map(Vec::len),
        Some(1),
        "and the client's function tool is untouched"
    );
}
