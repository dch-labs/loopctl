//! Testing utilities — mock components and fixture factories for loopctl tests.
//!
//! Reusable mocks and fixture factories for testing
//! code that depends on loopctl traits. Instead of wiring up real API
//! clients and tools in tests, these stubs can be used to exercise
//! agent logic in isolation, assert on streaming events, and verify tool
//! dispatch — all without network calls or external dependencies.
//!
//! The module is only compiled when the `testing` feature is enabled, so
//! it has zero impact on production builds.
//!
//! # Architecture
//!
//! The testing module follows a standard mock-object pattern: each mock
//! implements a production trait ([`ApiClient`], [`Tool`]) but returns
//! preconfigured data instead of calling external services. Builder methods
//! let you configure what the mock returns before passing it to the code
//! under test.
//!
//! [`MockApiClient`] implements [`ApiClient`] and serves canned
//! [`MockResponse`]s as `StreamEvent`s. Each response can carry text deltas,
//! tool-call requests, or errors. [`MockTool`] implements [`Tool`] and returns
//! a fixed result or error when invoked.
//!
//! # Available Mocks
//!
//! - [`MockApiClient`] — A canned [`ApiClient`] that returns preconfigured
//!   streaming responses, tool calls, or errors.
//! - [`MockTool`] — A stub [`Tool`] that returns a fixed result or error
//!   when invoked.
//!
//! # Supporting Types
//!
//! - [`MockResponse`] — A single canned response used by [`MockApiClient`].
//! - [`MockToolCall`] — A single canned tool call embedded in a [`MockResponse`].
//!
//! # Fixture Factories
//!
//! - [`test_message`] — Create a test user [`Message`].
//! - [`test_assistant_message`] — Create a test assistant [`Message`].
//! - [`test_tool_use_message`] — Create an assistant [`Message`] with
//!   tool-call content blocks.
//! - [`test_config`] — Create a test [`SessionConfig`] with sensible defaults.
//!
//! # Determinism Fixtures
//!
//! - [`StepClock`] — A [`Clock`](crate::determinism::Clock) whose monotonic
//!   half advances a fixed step per read, so every engine-measured duration
//!   is an exact multiple of that step.
//! - [`CapturingObserver`] — A [`LoopObserver`](crate::observer::LoopObserver)
//!   that records every callback's engine-sourced fields into a comparable
//!   [`CapturedEvent`] log.
//!
//! # Test Environment
//!
//! - [`EnvGuard`] — serialize and restore environment variables around
//!   tests that mutate them.
//!
//! # Quick Start
//!
//! ```rust
//! use loopctl::testing::{MockApiClient, MockTool, test_config};
//! use loopctl::tool::ToolRegistry;
//!
//! // Build a mock client that streams "Hello, world!" and stops.
//! let client = MockApiClient::new("test-model")
//!     .with_text_response("Hello, world!")
//!     .with_stop_reason("end_turn");
//!
//! // Build a mock tool and register it.
//! let tool = MockTool::new("echo", "Echoes input")
//!     .with_result("Echo: hello");
//!
//! let mut registry = ToolRegistry::new();
//! registry.register(tool);
//!
//! // Grab a test agent config.
//! let config = test_config();
//! ```
//!
//! # Multi-turn Example
//!
//! ```
//! use loopctl::testing::{MockApiClient, MockResponse, MockToolCall};
//! use serde_json::json;
//!
//! let client = MockApiClient::new("test-model").with_responses(vec![
//!     MockResponse {
//!         text: "Let me look that up.".into(),
//!         tool_call: Some(MockToolCall {
//!             id: "call_1".into(),
//!             name: "search".into(),
//!             input: json!({"query": "rust"}),
//!         }),
//!         stop_reason: "tool_use".into(),
//!     },
//!     MockResponse {
//!         text: "Here is what I found.".into(),
//!         tool_call: None,
//!         stop_reason: "end_turn".into(),
//!     },
//! ]);

pub mod determinism;

pub use determinism::{CapturedEvent, CapturingObserver, StepClock};

use crate::api::ApiClient;
use crate::api::error::ApiError;
use crate::config::SessionConfig;
use crate::message::{Message, MessagePart, Role};
use crate::stream::{
    DeltaPart, IndexedDelta, MessageDelta, MessageDeltaPayload, MessageMetadata, MessageStart,
    PartStart, StreamEvent, Usage,
};
use crate::tool::{Tool, ToolContext, ToolError, ToolOutput, ToolSchema};
use futures::Stream;
use serde_json::{Value, json};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use std::sync::Mutex;

/// A mock [`ApiClient`] that returns preconfigured streaming responses.
///
/// Use this in unit tests to exercise agent logic without making real
/// API calls. Configure what the client returns using the builder-style
/// methods:
///
/// - [`with_text_response`](MockApiClient::with_text_response) — set the
///   text the model "says".
/// - [`with_tool_call`](MockApiClient::with_tool_call) — make the model
///   request a tool invocation.
/// - [`with_stop_reason`](MockApiClient::with_stop_reason) — override the
///   stop reason (e.g. `"end_turn"`, `"tool_use"`).
/// - [`with_responses`](MockApiClient::with_responses) — queue multiple
///   responses for multi-turn tests.
/// - [`with_error`](MockApiClient::with_error) — simulate an API error on
///   every call.
///
/// For multi-turn scenarios, chain multiple [`MockResponse`] values via
/// [`with_responses`](MockApiClient::with_responses). Each call to
/// [`stream_messages`](ApiClient::stream_messages) pops the next response;
/// once exhausted the last response is repeated.
///
/// # Construction
///
/// ```rust
/// use loopctl::testing::MockApiClient;
///
/// let client = MockApiClient::new("test-model")
///     .with_text_response("I'm here to help!");
/// ```
///
/// # Multi-turn
///
/// ```rust
/// use loopctl::testing::{MockApiClient, MockResponse, MockToolCall};
/// use serde_json::json;
///
/// let client = MockApiClient::new("test-model").with_responses(vec![
///     MockResponse {
///         text: "Let me look that up.".into(),
///         tool_call: Some(MockToolCall {
///             id: "call_1".into(),
///             name: "search".into(),
///             input: json!({"query": "rust"}),
///         }),
///         stop_reason: "tool_use".into(),
///     },
///     MockResponse {
///         text: "Here is what I found.".into(),
///         tool_call: None,
///         stop_reason: "end_turn".into(),
///     },
/// ]);
/// ```
#[derive(Clone)]
pub struct MockApiClient {
    /// The model name returned by [`model`](ApiClient::model).
    ///
    /// Set via [`MockApiClient::new`]. Typically something like
    /// `"test-model"` — it is not validated against any real model
    /// registry.
    ///
    /// The value is returned verbatim by the [`ApiClient::model`]
    /// implementation. It appears in log messages and
    /// [`MessageMetadata`] fields.
    model_name: Arc<std::sync::Mutex<String>>,

    /// The queue of canned responses.
    ///
    /// Each call to [`stream_messages`](ApiClient::stream_messages) pops
    /// the front entry. When only one entry remains it is cloned and
    /// reused so the client never runs dry.
    ///
    /// Shared via `Arc<Mutex<...>>` so the cloned handle inside the
    /// `impl ApiClient` methods can mutate the queue.
    ///
    /// Use [`MockApiClient::with_responses`] to replace the entire
    /// queue or individual builder methods to mutate the front entry.
    responses: Arc<Mutex<Vec<MockResponse>>>,

    /// Whether served responses carry a usage report.
    ///
    /// `true` by default — every canned response reports the same
    /// fixed token pair, standing in for a provider's usage payload.
    /// [`without_usage`](MockApiClient::without_usage) flips it off for
    /// fixtures that model a backend reporting no usage at all, whose
    /// engine-side estimates must stay at the heuristic's own
    /// calibration.
    reports_usage: bool,

    /// The usage payload served when [`reports_usage`] is on.
    ///
    /// [`None`] serves the default fixed pair; a value set through
    /// [`with_usage`](MockApiClient::with_usage) replaces it wholesale,
    /// so fixtures can stage the cache and reasoning detail classes
    /// alongside the totals.
    ///
    /// [`reports_usage`]: MockApiClient::reports_usage
    custom_usage: Option<Usage>,

    /// The scripted model listing this mock serves, when configured.
    ///
    /// Set via [`with_models`](MockApiClient::with_models). `None`
    /// keeps the trait default's loud "this client kind has no listing
    /// endpoint" failure, so the unset mock is a faithful stand-in for
    /// a client that cannot list.
    models: Arc<Mutex<Option<Vec<crate::api::probe::ModelInfo>>>>,

    /// When set, every call returns an [`ApiError`] instead of a normal
    /// response.
    ///
    /// Set via [`MockApiClient::with_error`]. Takes precedence over all
    /// other configuration — useful for testing error-handling paths.
    error: Option<String>,

    /// Per-call failure script, consumed front-to-back one entry per
    /// call.
    ///
    /// A `Some` entry fails that one call with the carried message; a
    /// `None` entry (or an exhausted script) serves the configured
    /// responses as usual. Set via [`MockApiClient::with_errors`]. The
    /// static [`error`](MockApiClient::with_error) field takes
    /// precedence when both are set.
    errors: Arc<Mutex<Vec<Option<String>>>>,

    /// Non-streaming requests the mock has served, oldest first.
    ///
    /// Both non-streaming methods record a clone of every incoming
    /// request at the point it is served to the mock provider, so tests
    /// can assert on the exact wire shape a caller produced —
    /// system-prompt composition, conversation shape, and the absence of
    /// a tools payload. A request rejected before sending (unsupported
    /// options) is counted by `with_options_calls` but not captured,
    /// since it never reached the wire.
    requests: Arc<Mutex<Vec<crate::api::StreamRequest>>>,

    /// Streaming requests the mock has served, oldest first.
    ///
    /// Both streaming methods record a clone of every incoming request
    /// at the moment the mock is called — before the returned stream is
    /// polled — mirroring the non-streaming capture's point-in-time
    /// contract, so tests assert on the exact wire shape a caller
    /// produced whichever transport served it. A request rejected before
    /// sending (unsupported options) is counted by `with_options_calls`
    /// but not captured, since it never reached the wire.
    stream_requests: Arc<Mutex<Vec<crate::api::StreamRequest>>>,

    /// Count of plain [`create_message`](ApiClient::create_message) calls.
    ///
    /// The options-carrying variants are counted separately and never
    /// increment this, so the two counters are disjoint.
    create_message_calls: Arc<Mutex<usize>>,

    /// Count of `*_with_options` calls on both transports.
    ///
    /// Both `create_message_with_options` and
    /// `stream_messages_with_options` increment it. Rejecting calls
    /// (unsupported options) count too — the method was called either
    /// way.
    with_options_calls: Arc<Mutex<usize>>,

    /// Whether tool-call constraints are served instead of rejected.
    ///
    /// Off by default: the mock scripts responses rather than
    /// enforcing constraints, so a constraint it cannot mirror is
    /// rejected loudly rather than silently ignored. Turn it on with
    /// [`with_tool_constraint_support`](MockApiClient::with_tool_constraint_support)
    /// to drive the engine's constrained paths through the mock — the
    /// constraint rides the options and the scripted response is served
    /// unchanged.
    accept_tool_constraints: Arc<std::sync::atomic::AtomicBool>,

    /// Whether the mock forwards provider-native tools, off by default.
    ///
    /// No shipped client does, so a default-built mock refuses them with
    /// the same configuration error the real clients give. Turn it on
    /// with
    /// [`with_provider_tool_support`](MockApiClient::with_provider_tool_support)
    /// to drive the engine's plumbing through the mock and read back what
    /// each call carried.
    accept_provider_tools: Arc<std::sync::atomic::AtomicBool>,

    /// How many provider tools each `*_with_options` call carried, in
    /// call order — the record [`provider_tools_per_call`](MockApiClient::provider_tools_per_call)
    /// hands back, so an engine test can prove the loop injected the
    /// definitions into every turn.
    provider_tools_per_call: Arc<Mutex<Vec<usize>>>,
}

/// A single canned response produced by [`MockApiClient`].
///
/// Each [`MockResponse`] describes exactly one assistant reply: the text
/// the model "says", an optional tool call, and a stop reason. The mock
/// client translates these fields into the appropriate
/// [`StreamEvent`] sequence when [`stream_messages`](ApiClient::stream_messages)
/// is called.
///
/// # Construction
///
/// Build directly or via [`MockApiClient::with_responses`]:
///
/// ```rust
/// use loopctl::testing::MockResponse;
///
/// let response = MockResponse {
///     text: "Done.".to_string(),
///     tool_call: None,
///     stop_reason: "end_turn".to_string(),
/// };
/// ```
#[derive(Clone, Default)]
pub struct MockResponse {
    /// The text content the assistant should produce.
    ///
    /// Emitted as a [`IndexedDelta`] event containing a
    /// [`DeltaPart::Text`] variant. Defaults to `"Hello!"` when
    /// constructed via [`MockApiClient::new`].
    ///
    /// The text is sent as a single delta — the mock does not break it
    /// into chunks. If your test needs to verify incremental streaming,
    /// construct the [`StreamEvent`] sequence manually.
    pub text: String,

    /// An optional tool call the assistant should make.
    ///
    /// When present, the mock emits a second content block of type
    /// [`MessagePart::ToolCall`] and sets the stop reason to
    /// `"tool_use"`. See [`MockToolCall`] for the fields involved.
    ///
    /// Set to `None` for a plain text response. Set to `Some(...)` when
    /// testing tool dispatch or multi-turn tool-call scenarios.
    pub tool_call: Option<MockToolCall>,

    /// The stop reason for this response.
    ///
    /// Common values are `"end_turn"` (normal completion) and
    /// `"tool_use"` (agent should execute a tool). Defaults to
    /// `"end_turn"`.
    ///
    /// The agent loop uses this to decide whether to continue
    /// processing or to finalize the session. Setting it to
    /// `"max_tokens"` is useful for testing truncation handling.
    pub stop_reason: String,
}

/// A single canned tool call embedded in a [`MockResponse`].
///
/// When [`MockResponse::tool_call`] is `Some`, the mock client emits a
/// `tool_use` content block with these fields, allowing tests to verify
/// that the agent correctly dispatches tool invocations.
///
/// # Example
///
/// ```rust
/// use loopctl::testing::MockToolCall;
/// use serde_json::json;
///
/// let call = MockToolCall {
///     id: "call_1".to_string(),
///     name: "search".to_string(),
///     input: json!({"query": "hello"}),
/// };
/// ```
#[derive(Clone)]
pub struct MockToolCall {
    /// The tool call identifier.
    ///
    /// Matches the `id` field on the [`MessagePart::ToolCall`] variant
    /// produced by the mock. Agents use this ID to correlate the tool
    /// result back to the originating request.
    ///
    /// Typically a string like `"call_1"`, `"call_2"`, etc. Must be
    /// unique within a single assistant turn to avoid ambiguity.
    pub id: String,

    /// The name of the tool to invoke.
    ///
    /// Must correspond to a tool registered in the agent's
    /// [`ToolRegistry`](crate::tool::ToolRegistry). The mock does not
    /// validate this — passes the name through directly.
    ///
    /// During test execution, if the agent loop cannot find a tool
    /// with this name in the registry, it will return an error.
    pub name: String,

    /// The tool input as a JSON value.
    ///
    /// Serialized as the `input` field on the [`MessagePart::ToolCall`]
    /// variant. Use [`serde_json::json!`] to construct it ergonomically.
    ///
    /// The value is passed as-is to the tool's [`Tool::call`] method
    /// (in a real scenario; the mock itself ignores it).
    pub input: Value,
}

/// Construction and builder methods for [`MockApiClient`].
///
/// The builder pattern lets you configure mock responses fluently.
/// All builder methods consume and return `Self`, so you can chain
/// them directly after [`MockApiClient::new`].
///
/// # Response lifecycle
///
/// [`new`](MockApiClient::new) preloads the client with a single default
/// response (text `"Hello!"`, stop reason `"end_turn"`). The builder methods
/// then mutate or replace that queue:
///
/// - [`with_text_response`](MockApiClient::with_text_response) mutates the text
///   on the front response.
/// - [`with_tool_call`](MockApiClient::with_tool_call) adds a tool call and sets
///   the stop reason to `"tool_use"`.
/// - [`with_stop_reason`](MockApiClient::with_stop_reason) overrides the stop
///   reason.
/// - [`with_responses`](MockApiClient::with_responses) replaces the entire
///   response queue.
/// - [`with_error`](MockApiClient::with_error) forces an error on every call.
/// - [`with_errors`](MockApiClient::with_errors) fails exactly the scripted
///   call positions.
impl MockApiClient {
    /// Create a new mock client with the given model name.
    ///
    /// Returns a client preloaded with a single default response:
    /// text `"Hello!"` with stop reason `"end_turn"` and no tool call.
    /// Use the builder methods to customize before passing the client
    /// to the code under test.
    ///
    /// The default response is simple so that most tests
    /// only need to call [`with_text_response`](MockApiClient::with_text_response)
    /// to get started.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::api::ApiClient;
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model");
    /// assert_eq!(client.model(), "test-model");
    /// ```
    #[must_use]
    pub fn new(model: &str) -> Self {
        let default_response = MockResponse {
            text: "Hello!".to_string(),
            tool_call: None,
            stop_reason: "end_turn".to_string(),
        };
        Self {
            model_name: Arc::new(std::sync::Mutex::new(model.to_string())),
            responses: Arc::new(Mutex::new(vec![default_response])),
            error: None,
            errors: Arc::new(Mutex::new(Vec::new())),
            requests: Arc::new(Mutex::new(Vec::new())),
            stream_requests: Arc::new(Mutex::new(Vec::new())),
            create_message_calls: Arc::new(Mutex::new(0)),
            with_options_calls: Arc::new(Mutex::new(0)),
            accept_tool_constraints: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            accept_provider_tools: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            provider_tools_per_call: Arc::new(Mutex::new(Vec::new())),
            reports_usage: true,
            custom_usage: None,
            models: Arc::new(Mutex::new(None)),
        }
    }

    /// Script the model listing this mock serves.
    ///
    /// [`list_models`](crate::api::ApiClient::list_models) then answers
    /// exactly this vector — fixtures for probe-style callers get a
    /// deterministic catalog, including metadata entries the curated
    /// table would never invent on its own (an unknown id carrying a
    /// disclosed window, say).
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::api::ApiClient;
    /// use loopctl::api::probe::ModelInfo;
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test")
    ///     .with_models(vec![ModelInfo::new("unit-test-model")]);
    /// # let rt = tokio::runtime::Runtime::new().unwrap();
    /// # let models = rt.block_on(client.list_models()).unwrap();
    /// assert_eq!(models[0].id, "unit-test-model");
    /// ```
    #[must_use]
    pub fn with_models(self, models: Vec<crate::api::probe::ModelInfo>) -> Self {
        *crate::error::recover_guard(self.models.lock()) = Some(models);
        self
    }

    /// Serve responses without any usage report.
    ///
    /// Every canned response then omits the usage payload — the shape
    /// of a backend that reports no usage (a local server without a
    /// tokenizer), for fixtures asserting identity behavior on the
    /// engine's estimate-calibration side. Chained like the other
    /// builders; the default is to report.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model")
    ///     .with_text_response("no usage attached")
    ///     .without_usage();
    /// ```
    #[must_use]
    pub fn without_usage(mut self) -> Self {
        self.reports_usage = false;
        self
    }

    /// Serve a specific usage report on every response.
    ///
    /// Replaces the default fixed pair (`50` input, `25` output) with
    /// the given [`Usage`] — the way a fixture stages the usage detail
    /// classes (cached share, cache write, reasoning) alongside the
    /// totals for propagation pins. Still gated by
    /// [`without_usage`](Self::without_usage): a client configured with
    /// both serves no usage at all.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::stream::Usage;
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model").with_usage(
    ///     Usage::new(50, 25).with_cached_input(40).with_reasoning(10),
    /// );
    /// ```
    #[must_use]
    pub fn with_usage(mut self, usage: Usage) -> Self {
        self.custom_usage = Some(usage);
        self
    }

    /// The usage payload a served response carries, if any.
    ///
    /// Honors both the [`reports_usage`] gate and the
    /// [`with_usage`](Self::with_usage) override: `None` when usage
    /// reporting is off, otherwise the staged report or the default
    /// fixed pair.
    ///
    /// [`reports_usage`]: MockApiClient::reports_usage
    fn served_usage(&self) -> Option<Usage> {
        if !self.reports_usage {
            return None;
        }
        Some(self.custom_usage.unwrap_or(Usage::new(50, 25)))
    }

    /// Set the text response for the first (or only) turn.
    ///
    /// Overwrites the `text` field on the initial [`MockResponse`]
    /// created by [`new`](MockApiClient::new). Simplest way
    /// to configure a single-turn mock — the model will "say" the given
    /// text and stop.
    ///
    /// If you need to set text for multiple turns, use
    /// [`with_responses`](MockApiClient::with_responses) instead.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model")
    ///     .with_text_response("I am a test assistant.");
    /// ```
    #[must_use]
    pub fn with_text_response(self, text: &str) -> Self {
        if let Some(r) = crate::error::recover_guard(self.responses.lock()).first_mut() {
            r.text = text.to_string();
        }
        self
    }

    /// Add a tool call to the first (or only) response.
    ///
    /// The mock will emit a `tool_use` content block and set the stop
    /// reason to `"tool_use"` so the agent loop knows to execute the
    /// tool. The `id`, `name`, and `input` parameters map directly to
    /// the fields on [`MockToolCall`].
    ///
    /// The tool `name` should match a tool registered in the agent's
    /// [`ToolRegistry`](crate::tool::ToolRegistry) — otherwise the
    /// agent loop will fail when it tries to dispatch the call.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::MockApiClient;
    /// use serde_json::json;
    ///
    /// let client = MockApiClient::new("test-model")
    ///     .with_tool_call("call_1", "bash", json!({"command": "ls"}));
    /// ```
    #[must_use]
    pub fn with_tool_call(self, id: &str, name: &str, input: Value) -> Self {
        let mut responses = crate::error::recover_guard(self.responses.lock());
        if let Some(r) = responses.first_mut() {
            r.tool_call = Some(MockToolCall {
                id: id.to_string(),
                name: name.to_string(),
                input,
            });
            r.stop_reason = "tool_use".to_string();
        }
        drop(responses);
        self
    }

    /// Override the stop reason on the first (or only) response.
    ///
    /// Common values are `"end_turn"` (default) and `"tool_use"`.
    ///
    /// Note that [`with_tool_call`](MockApiClient::with_tool_call)
    /// automatically sets the stop reason to `"tool_use"`, so this method
    /// should be used when you want a different value.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model")
    ///     .with_stop_reason("max_tokens");
    /// ```
    #[must_use]
    pub fn with_stop_reason(self, reason: &str) -> Self {
        if let Some(r) = crate::error::recover_guard(self.responses.lock()).first_mut() {
            r.stop_reason = reason.to_string();
        }
        self
    }

    /// Set the full response queue for multi-turn behaviour.
    ///
    /// Each call to [`stream_messages`](ApiClient::stream_messages)
    /// pops the front entry. When only one entry remains it is cloned
    /// and reused, so the mock never panics on an empty queue.
    ///
    /// If `responses` is empty the call is a no-op (the default response
    /// is retained). Recommended way to set up complex
    /// multi-turn scenarios where the model needs to reply differently
    /// across successive turns.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::{MockApiClient, MockResponse};
    ///
    /// let client = MockApiClient::new("test-model").with_responses(vec![
    ///     MockResponse {
    ///         text: "First reply".into(),
    ///         tool_call: None,
    ///         stop_reason: "end_turn".into(),
    ///     },
    ///     MockResponse {
    ///         text: "Second reply".into(),
    ///         tool_call: None,
    ///         stop_reason: "end_turn".into(),
    ///     },
    /// ]);
    /// ```
    #[must_use]
    pub fn with_responses(self, responses: Vec<MockResponse>) -> Self {
        if !responses.is_empty() {
            *crate::error::recover_guard(self.responses.lock()) = responses;
        }
        self
    }

    /// Simulate an API error on every call.
    ///
    /// Once set, both [`stream_messages`](ApiClient::stream_messages)
    /// and [`create_message`](ApiClient::create_message) will return
    /// an [`ApiError`] immediately. This overrides any response
    /// configuration.
    ///
    /// Useful for exercising agent error-handling and retry paths.
    /// The error message is passed through to the [`ApiError`] so
    /// tests can assert on the specific error string.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model")
    ///     .with_error("rate limit exceeded");
    /// ```
    #[must_use]
    pub fn with_error(mut self, error: &str) -> Self {
        self.error = Some(error.to_string());
        self
    }

    /// Script per-call failures by call position, oldest first.
    ///
    /// Each call to [`create_message`](ApiClient::create_message) or
    /// [`stream_messages`](ApiClient::stream_messages) (and their
    /// options-carrying twins) consumes the front script entry: a
    /// `Some` fails that one call with the carried message — the
    /// request is still captured, exactly like
    /// [`with_error`](MockApiClient::with_error)'s — and a `None` serves
    /// the configured responses as usual. Once the script is exhausted
    /// every further call succeeds, so a test can fail exactly one
    /// position (for example, only the corrective retry) while earlier
    /// and later turns are served.
    ///
    /// An empty vector is a no-op, mirroring
    /// [`with_responses`](MockApiClient::with_responses). The static
    /// [`with_error`](MockApiClient::with_error) failure takes
    /// precedence when both are configured.
    ///
    /// # Example
    ///
    /// ```rust
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// use loopctl::api::{ApiClient, StreamRequest};
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model")
    ///     .with_errors(vec![None, Some("pool timed out".to_string())]);
    /// assert!(client.create_message(&StreamRequest::new(vec![])).await.is_ok());
    /// assert!(client.create_message(&StreamRequest::new(vec![])).await.is_err());
    /// assert!(client.create_message(&StreamRequest::new(vec![])).await.is_ok());
    /// # });
    /// ```
    #[must_use]
    pub fn with_errors(self, errors: Vec<Option<String>>) -> Self {
        if !errors.is_empty() {
            *crate::error::recover_guard(self.errors.lock()) = errors;
        }
        self
    }

    /// Serve tool-call constraints instead of rejecting them.
    ///
    /// By default the mock rejects a non-`None` `tool_constraint`
    /// loudly — it cannot mirror what a strict-mode server would
    /// enforce. With this knob set, the constraint is accepted and the
    /// scripted response served unchanged, so engine-level tests can
    /// drive the strict/grammar request paths through the mock and
    /// assert the options that reached the wire.
    #[must_use]
    pub fn with_tool_constraint_support(self) -> Self {
        self.accept_tool_constraints
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self
    }

    /// Pop the next scripted failure, if the script still has one.
    ///
    /// Consumes one entry per call; an exhausted or empty script yields
    /// `None`, so later calls serve normally. The static `error` field
    /// is checked by the callers before this.
    fn next_scripted_error(&self) -> Option<String> {
        let mut errors = crate::error::recover_guard(self.errors.lock());
        if errors.is_empty() {
            None
        } else {
            errors.remove(0)
        }
    }

    /// Every non-streaming request the mock has served, oldest first.
    ///
    /// Both [`create_message`](ApiClient::create_message) and the
    /// options-carrying variant record a clone of the incoming request
    /// when it is served to the mock provider, so assertions can inspect
    /// the exact wire shape a caller produced — system-prompt
    /// composition, conversation shape, and the absence of a tools
    /// payload. A request rejected before sending (unsupported
    /// [`RequestOptions`](crate::structured::RequestOptions)) is counted
    /// by [`with_options_calls`](MockApiClient::with_options_calls) but
    /// never captured, since it never reached the wire. The vector is
    /// cloned out under the lock; later calls do not mutate the returned
    /// snapshots.
    ///
    /// Counting and capture happen at call time, before the returned
    /// future is polled.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::api::{ApiClient, StreamRequest};
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model");
    /// let _future = client.create_message(&StreamRequest::new(vec![]));
    /// assert_eq!(client.captured_requests().len(), 1);
    /// ```
    #[must_use]
    pub fn captured_requests(&self) -> Vec<crate::api::StreamRequest> {
        crate::error::recover_guard(self.requests.lock()).clone()
    }

    /// Streaming requests the mock has served, oldest-first.
    ///
    /// The streaming twin of [`captured_requests`](MockApiClient::captured_requests):
    /// a clone of every request the mock was called with on the streaming
    /// transport, recorded at call time — before the returned stream is
    /// polled — so a test keys behavior or asserts on the exact
    /// system/messages shape a caller produced without matching on the
    /// request's `Debug` rendering. A request rejected at the options
    /// guard is counted by
    /// [`with_options_calls`](MockApiClient::with_options_calls) but
    /// never appears here, since it never reached the wire.
    ///
    /// # Example
    ///
    /// ```rust
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// use futures::StreamExt;
    /// use loopctl::api::{ApiClient, StreamRequest};
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model").with_text_response("Hi!");
    /// let _ = client
    ///     .stream_messages(&StreamRequest::new(vec![]))
    /// .collect::<Vec<_>>()
    /// .await;
    /// assert_eq!(client.captured_stream_requests().len(), 1);
    /// # });
    /// ```
    #[must_use]
    pub fn captured_stream_requests(&self) -> Vec<crate::api::StreamRequest> {
        crate::error::recover_guard(self.stream_requests.lock()).clone()
    }

    /// How many times the plain [`create_message`](ApiClient::create_message)
    /// method was called.
    ///
    /// The options-carrying variants are counted separately by
    /// [`with_options_calls`](MockApiClient::with_options_calls) and never
    /// increment this counter, so a test can prove a caller used the
    /// plain wire path — for example, a local-model flow that must never
    /// send request options a server could reject.
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::api::{ApiClient, StreamRequest};
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model");
    /// let _future = client.create_message(&StreamRequest::new(vec![]));
    /// assert_eq!(client.create_message_calls(), 1);
    /// ```
    #[must_use]
    pub fn create_message_calls(&self) -> usize {
        *crate::error::recover_guard(self.create_message_calls.lock())
    }

    /// How many times an options-carrying variant was called, on either
    /// transport.
    ///
    /// Counts `create_message_with_options` and
    /// `stream_messages_with_options`, including their rejecting calls.
    /// Paired with
    /// [`create_message_calls`](MockApiClient::create_message_calls) to
    /// pin which non-streaming wire path a caller took; the two counters
    /// are disjoint (streaming has no plain-path counter — capture with
    /// [`captured_stream_requests`](MockApiClient::captured_stream_requests)
    /// instead).
    ///
    /// # Example
    ///
    /// ```
    /// use loopctl::api::{ApiClient, StreamRequest};
    /// use loopctl::structured::RequestOptions;
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model");
    /// let _future = client.create_message_with_options(
    ///     &StreamRequest::new(vec![]),
    ///     RequestOptions::default(),
    /// );
    /// assert_eq!(client.with_options_calls(), 1);
    /// assert_eq!(
    ///     client.create_message_calls(),
    ///     0,
    ///     "the counters are disjoint"
    /// );
    /// ```
    #[must_use]
    pub fn with_options_calls(&self) -> usize {
        *crate::error::recover_guard(self.with_options_calls.lock())
    }

    /// Forward provider-native tools, so requests carrying them are served
    /// instead of refused.
    ///
    /// The stand-in for a client whose wire supports them: the definitions
    /// ride the options, the scripted response is served unchanged, and
    /// each call's count is recorded for
    /// [`provider_tools_per_call`](MockApiClient::provider_tools_per_call).
    /// Off by default, which is the answer Bedrock — the one shipped
    /// client that forwards no provider tool — gives.
    ///
    /// # Example
    ///
    /// ```
    /// # #[cfg(feature = "testing")]
    /// # fn example() {
    /// # use loopctl::api::{ApiClient, StreamRequest};
    /// # use loopctl::structured::RequestOptions;
    /// # use loopctl::tool::provider::ProviderToolDefinition;
    /// let client = loopctl::testing::MockApiClient::new("test-model").with_provider_tool_support();
    /// let _future = client.create_message_with_options(
    ///     &StreamRequest::new(vec![]),
    ///     RequestOptions::default().with_provider_tools(vec![ProviderToolDefinition::new("web_search")]),
    /// );
    /// assert_eq!(client.provider_tools_per_call(), vec![1]);
    /// # }
    /// # fn main() {
    /// # #[cfg(feature = "testing")]
    /// # example();
    /// # }
    /// ```
    #[must_use]
    pub fn with_provider_tool_support(self) -> Self {
        self.accept_provider_tools
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self
    }

    /// How many provider tools each `*_with_options` call carried, in
    /// call order.
    ///
    /// One entry per call that reached the mock — refused calls included,
    /// recorded as what they carried — so a two-turn loop over a
    /// supporting mock reads `[n, n]` for `n` definitions, and a default
    /// mock's refusal reads the same count beside its error.
    ///
    /// # Example
    ///
    /// ```
    /// # #[cfg(feature = "testing")]
    /// # fn example() {
    /// # use loopctl::api::{ApiClient, StreamRequest};
    /// # use loopctl::structured::RequestOptions;
    /// # use loopctl::tool::provider::ProviderToolDefinition;
    /// let client = loopctl::testing::MockApiClient::new("test-model");
    /// let _future = client.create_message_with_options(
    ///     &StreamRequest::new(vec![]),
    ///     RequestOptions::default().with_provider_tools(vec![ProviderToolDefinition::new("web_search")]),
    /// );
    /// assert_eq!(client.provider_tools_per_call(), vec![1], "a refused call is recorded too");
    /// # }
    /// # fn main() {
    /// # #[cfg(feature = "testing")]
    /// # example();
    /// # }
    /// ```
    #[must_use]
    pub fn provider_tools_per_call(&self) -> Vec<usize> {
        crate::error::recover_guard(self.provider_tools_per_call.lock()).clone()
    }

    /// Build one scripted response's stream events under the given model.
    ///
    /// The shared body of [`stream_messages`](ApiClient::stream_messages)
    /// and [`stream_messages_with_options`](ApiClient::stream_messages_with_options):
    /// pops the next [`MockResponse`] and renders it as the same event
    /// sequence a real provider emits, with `model` naming the model that
    /// served the turn.
    fn stream_events(&self, model: String) -> Vec<Result<StreamEvent, ApiError>> {
        if let Some(ref err) = self.error {
            return vec![Err(ApiError::api(err))];
        }
        if let Some(err) = self.next_scripted_error() {
            return vec![Err(ApiError::api(&err))];
        }

        let response = self.pop_response();
        let mut events: Vec<Result<StreamEvent, ApiError>> =
            vec![Ok(StreamEvent::MessageStart(MessageStart {
                message: MessageMetadata {
                    id: "msg_test".to_string(),
                    role: "assistant".to_string(),
                    model,
                },
            }))];

        // Text content block
        let text = response.text.clone();
        events.push(Ok(StreamEvent::PartStart(PartStart {
            index: 0,
            part: Some(MessagePart::text("")),
        })));

        // Text delta
        events.push(Ok(StreamEvent::IndexedDelta(IndexedDelta {
            index: 0,
            delta: DeltaPart::Text { text },
        })));

        events.push(Ok(StreamEvent::PartStop { index: Some(0) }));

        // Tool call content block (if any). Real providers open the tool
        // block with an empty input and stream the arguments as input-json
        // deltas; the mock mirrors that shape so accumulated tool input is
        // identical on the mock and real paths.
        if let Some(tc) = &response.tool_call {
            events.push(Ok(StreamEvent::PartStart(PartStart {
                index: 1,
                part: Some(MessagePart::tool_call(
                    &tc.id,
                    &tc.name,
                    serde_json::json!({}),
                )),
            })));
            events.push(Ok(StreamEvent::IndexedDelta(IndexedDelta {
                index: 1,
                delta: DeltaPart::InputJson {
                    partial_json: tc.input.to_string(),
                },
            })));
            events.push(Ok(StreamEvent::PartStop { index: Some(1) }));
        }

        // Message delta with stop reason
        events.push(Ok(StreamEvent::MessageDelta(MessageDelta {
            delta: MessageDeltaPayload {
                stop_reason: Some(response.stop_reason),
            },
            usage: self.served_usage(),
        })));

        events.push(Ok(StreamEvent::MessageStop));
        events
    }

    /// Pop the next [`MockResponse`] from the internal queue.
    ///
    /// If more than one response is queued the front entry is removed
    /// and returned. If only one remains it is cloned in place so the
    /// queue never empties. This ensures repeated calls to
    /// [`stream_messages`](ApiClient::stream_messages) always succeed.
    ///
    /// Helper used by both
    /// [`stream_messages`](ApiClient::stream_messages) and
    /// [`create_message`](ApiClient::create_message). The method
    /// acquires the `Mutex` guard, so callers do not need
    /// to handle locking.
    ///
    /// # Queue exhaustion strategy
    ///
    /// ```text
    /// [R1, R2, R3]  → pop → R1, queue becomes [R2, R3]
    /// [R2, R3]      → pop → R2, queue becomes [R3]
    /// [R3]          → pop → R3, queue stays   [R3] (cloned)
    /// ```
    fn pop_response(&self) -> MockResponse {
        let mut guard = crate::error::recover_guard(self.responses.lock());
        if guard.len() > 1 {
            guard.remove(0)
        } else {
            guard.first().cloned().unwrap_or_default()
        }
    }

    /// Render the next canned response as a non-streaming reply.
    ///
    /// The shared body of [`create_message`](ApiClient::create_message)
    /// and
    /// [`create_message_with_options`](ApiClient::create_message_with_options):
    /// honors the configured error first, then pops the response queue
    /// and builds the reply with both parts — text and, when set, the
    /// tool call — mirroring the streaming twin's text-then-tool lane
    /// order.
    ///
    /// # Errors
    ///
    /// [`ApiError`] when [`with_error`](MockApiClient::with_error) was
    /// called — the configured failure stands in for the provider's
    /// own.
    fn serve_non_streaming(&self) -> Result<crate::api::NonStreamingResponse, ApiError> {
        if let Some(ref err) = self.error {
            return Err(ApiError::api(err));
        }
        if let Some(err) = self.next_scripted_error() {
            return Err(ApiError::api(&err));
        }
        let response = self.pop_response();
        let stop_reason = crate::stream::StreamStopReason::from_api_str(&response.stop_reason)
            .unwrap_or(crate::stream::StreamStopReason::EndTurn);
        let mut parts = vec![MessagePart::text(response.text)];
        if let Some(tc) = response.tool_call {
            parts.push(MessagePart::tool_call(tc.id, tc.name, tc.input));
        }
        Ok(crate::api::NonStreamingResponse {
            message: Message::new(Role::Assistant, parts),
            stop_reason,
            usage: self.served_usage(),
        })
    }
}

/// Trait implementation that turns canned [`MockResponse`] values into
/// real [`StreamEvent`] sequences and JSON payloads.
///
/// Both [`stream_messages`](ApiClient::stream_messages) and
/// [`create_message`](ApiClient::create_message) consult the internal
/// response queue (or the error override) and produce output that is
/// indistinguishable from a live API at the protocol level.
///
/// The translation layer converts each [`MockResponse`] into a
/// well-formed stream of [`StreamEvent`] variants — `MessageStart`,
/// `PartStart`, `IndexedDelta`, `MessagePartStop`,
/// `MessageDelta`, and `MessageStop` — so that any consumer expecting
/// the real API event protocol works without modification.
///
/// # Error path
///
/// When [`MockApiClient::with_error`] has been called, both methods
/// short-circuit and return an [`ApiError`] immediately, bypassing the
/// response queue entirely. This allows tests to verify error-handling
/// and retry logic without needing a flaky network.
///
/// # Ignored parameters
///
/// The `_messages`, `_system`, and `_tools` parameters are accepted for
/// trait compatibility but ignored — the mock always
/// returns its preconfigured response regardless of the input.
/// The one request option the mock cannot serve: a tool-call
/// constraint shapes the tool-calling path, which the mock scripts
/// rather than executes against a real model.
fn unsupported_mock_option(
    options: &crate::structured::RequestOptions,
    accept_tool_constraints: &std::sync::atomic::AtomicBool,
) -> Option<ApiError> {
    if !matches!(
        options.tool_constraint,
        crate::structured::ToolConstraint::None
    ) && !accept_tool_constraints.load(std::sync::atomic::Ordering::Relaxed)
    {
        return Some(ApiError::config(
            "this client does not support tool-call constraints (tool_constraint); construct with with_tool_constraint_support to serve them",
        ));
    }
    None
}

impl ApiClient for MockApiClient {
    /// Return the model name this mock was created with.
    ///
    /// Called by the framework to identify which model is being used
    /// throughout the session. Always returns the string passed to
    /// [`MockApiClient::new`] — the value is not validated against any
    /// real model registry, so any string is acceptable for testing.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::api::ApiClient;
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("my-test-model");
    /// assert_eq!(client.model(), "my-test-model");
    /// ```
    fn model(&self) -> String {
        crate::error::recover_guard(self.model_name.lock()).clone()
    }

    /// Hot-swap the mock's model name at runtime.
    ///
    /// Unlike the trait default (which returns `false`), the mock stores
    /// its model behind a mutex and updates it in place so tests can
    /// exercise [`BareLoop::switch_model`](crate::engine::BareLoop::switch_model)
    /// and verify the new name is observed by subsequent [`model`](Self::model)
    /// calls. Returns `false` (no-op) when `model` is empty or whitespace,
    /// matching the trait contract that an empty model is not a valid switch.
    fn set_model(&self, model: &str) -> bool {
        if model.trim().is_empty() {
            return false;
        }
        *crate::error::recover_guard(self.model_name.lock()) = model.to_string();
        true
    }

    /// Whether the mock honors tool-call constraints.
    ///
    /// The capability probe's testing twin: tied to the
    /// [`with_tool_constraint_support`](Self::with_tool_constraint_support)
    /// flag, so a default-built loop over the plain mock keeps
    /// unconstrained requests while one over the opted-in mock receives
    /// `Strict` — both directions of the default-construction decision
    /// are drivable from tests.
    fn supports_tool_constraints(&self) -> bool {
        self.accept_tool_constraints
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn supports_provider_tools(&self) -> bool {
        self.accept_provider_tools
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    fn supports_model_override(&self) -> bool {
        true
    }

    /// Serve the scripted listing, or the trait default's loud refusal.
    ///
    /// Unscripted, the message matches the trait default verbatim: the
    /// mock's unset state is meant to be indistinguishable from a
    /// client kind that has no listing endpoint, so callers' error
    /// paths (and the [`Unsupported`](crate::api::probe::ProbeClass::Unsupported)
    /// classification) exercise identically against the mock and the
    /// real world.
    fn list_models(
        &self,
    ) -> Pin<
        Box<dyn Future<Output = Result<Vec<crate::api::probe::ModelInfo>, ApiError>> + Send + '_>,
    > {
        Box::pin(async move {
            crate::error::recover_guard(self.models.lock())
                .clone()
                .ok_or_else(|| ApiError::config(crate::api::UNSUPPORTED_LISTING_MESSAGE))
        })
    }

    /// Stream a canned sequence of [`StreamEvent`]s for the next response.
    ///
    /// Called by the agent loop to obtain the model's reply. The mock
    /// translates the current [`MockResponse`] into the standard event
    /// sequence:
    ///
    /// ```text
    /// MessageStart → PartStart(text) → IndexedDelta(text) → MessagePartStop
    ///              → [PartStart(tool_use) → IndexedDelta(input_json)
    ///                 → MessagePartStop]   (if tool_call is set)
    ///              → MessageDelta(stop_reason, usage) → MessageStop
    /// ```
    ///
    /// If [`with_error`](MockApiClient::with_error) was called the stream
    /// contains a single [`ApiError`] event instead.
    ///
    /// The `_messages`, `_system`, and `_tools` parameters are accepted for
    /// trait compatibility but ignored — the mock always
    /// returns the preconfigured response.
    ///
    /// # Usage tokens
    ///
    /// The mock always reports 50 input tokens and 25 output tokens in
    /// the [`MessageDelta`] event. This lets tests assert on usage data
    /// without needing a real model response.
    ///
    /// # Example
    ///
    /// ```rust
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// use loopctl::api::{ApiClient, StreamRequest};
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model").with_text_response("Hi!");
    /// let stream = client.stream_messages(&StreamRequest::new(vec![]));
    /// let events: Vec<_> = futures::StreamExt::collect(stream).await;
    /// assert!(events.len() >= 4);
    /// # });
    /// ```
    fn stream_messages(
        &self,
        request: &crate::api::StreamRequest,
    ) -> Pin<Box<dyn Stream<Item = Result<StreamEvent, ApiError>> + Send + 'static>> {
        crate::error::recover_guard(self.stream_requests.lock()).push(request.clone());
        let model = crate::error::recover_guard(self.model_name.lock()).clone();
        let events = self.stream_events(model);
        Box::pin(futures::stream::iter(events))
    }

    /// Streaming variant that honors the per-request model override.
    ///
    /// Accepts a `response_format` by serving the canned response
    /// unchanged — the mock cannot enforce a schema (it has no model),
    /// so the canned text is the structured answer, well-formed or
    /// deliberately malformed. Rejects `tool_constraint` loudly (a
    /// constraint shapes the tool-calling path the mock scripts).
    /// Accepts `effort` the same way `response_format` is accepted: the
    /// mock puts nothing on a wire, so the level changes no scripted
    /// output — engine-level effort tests can drive the option through
    /// the mock without opting in.
    /// Serves the response under
    /// `options.model` when set — the mock's stand-in for the wire-level
    /// model switch real clients perform, so fallback-routing tests
    /// built on the mock observe the routed model instead of silently
    /// receiving the constructor's name.
    ///
    /// # Example
    ///
    /// ```rust
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// use futures::StreamExt;
    /// use loopctl::api::{ApiClient, StreamRequest};
    /// use loopctl::structured::RequestOptions;
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("primary").with_text_response("Hi!");
    /// let opts = RequestOptions::default().with_model("fallback");
    /// let stream = client.stream_messages_with_options(&StreamRequest::new(vec![]), opts);
    /// let events: Vec<_> = stream.collect().await;
    /// # let first = events.first().unwrap().as_ref().unwrap();
    /// # use loopctl::stream::StreamEvent;
    /// # let loopctl::stream::StreamEvent::MessageStart(start) = first else {
    /// #     panic!("first event must be MessageStart")
    /// # };
    /// # assert_eq!(start.message.model, "fallback");
    /// # });
    /// ```
    fn stream_messages_with_options(
        &self,
        request: &crate::api::StreamRequest,
        options: crate::structured::RequestOptions,
    ) -> Pin<Box<dyn Stream<Item = Result<StreamEvent, ApiError>> + Send + 'static>> {
        {
            let mut calls = crate::error::recover_guard(self.with_options_calls.lock());
            *calls = calls.saturating_add(1);
        }
        crate::error::recover_guard(self.provider_tools_per_call.lock())
            .push(options.provider_tools.len());
        if let Some(err) =
            unsupported_mock_option(&options, &self.accept_tool_constraints).or_else(|| {
                crate::api::unsupported_provider_tools_error(
                    &options,
                    self.supports_provider_tools(),
                )
            })
        {
            return Box::pin(futures::stream::once(async move { Err(err) }));
        }
        crate::error::recover_guard(self.stream_requests.lock()).push(request.clone());
        let model = options
            .model
            .unwrap_or_else(|| crate::error::recover_guard(self.model_name.lock()).clone());
        let events = self.stream_events(model);
        Box::pin(futures::stream::iter(events))
    }

    /// Return a canned non-streaming [`NonStreamingResponse`](crate::api::NonStreamingResponse).
    ///
    /// Called by code paths that use the non-streaming API. The mock
    /// translates the current [`MockResponse`] into a typed
    /// [`NonStreamingResponse`](crate::api::NonStreamingResponse) carrying an
    /// assistant [`Message`] built from the response's text and optional tool
    /// call, plus the stop reason parsed from [`MockResponse::stop_reason`].
    ///
    /// If [`with_error`](MockApiClient::with_error) was called the
    /// future resolves to an [`ApiError`] instead, bypassing the
    /// response queue entirely.
    ///
    /// Usage mirrors the streaming twin: the response reports 50 input
    /// tokens and 25 output tokens, so tests assert the same usage on
    /// either path.
    ///
    /// The `_request` parameter is accepted for trait compatibility but ignored.
    ///
    /// # Example
    ///
    /// ```rust
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// use loopctl::api::{ApiClient, StreamRequest};
    /// use loopctl::testing::MockApiClient;
    ///
    /// let client = MockApiClient::new("test-model").with_text_response("Hi!");
    /// let result = client.create_message(&StreamRequest::new(vec![])).await;
    /// assert_eq!(result.unwrap().message.text_content(), "Hi!");
    /// # });
    /// ```
    fn create_message(
        &self,
        request: &crate::api::StreamRequest,
    ) -> Pin<Box<dyn Future<Output = Result<crate::api::NonStreamingResponse, ApiError>> + Send + '_>>
    {
        {
            let mut calls = crate::error::recover_guard(self.create_message_calls.lock());
            *calls = calls.saturating_add(1);
        }
        crate::error::recover_guard(self.requests.lock()).push(request.clone());
        let served = self.serve_non_streaming();
        Box::pin(async move { served })
    }

    /// Non-streaming variant that accepts the per-request model override.
    ///
    /// Accepts a `response_format` by serving the canned response
    /// unchanged (see the streaming twin for why), rejects
    /// `tool_constraint` loudly, and accepts `effort` like the streaming
    /// twin does — the level reaches no wire and changes no scripted
    /// output. The per-request `model` is accepted without
    /// changing the response: a [`NonStreamingResponse`](crate::api::NonStreamingResponse)
    /// carries no model field, so there is nothing to vary — accepting
    /// the override keeps fallback-routing tests on the non-streaming
    /// path running instead of failing on a field the mock does forward
    /// on its streaming twin.
    fn create_message_with_options(
        &self,
        request: &crate::api::StreamRequest,
        options: crate::structured::RequestOptions,
    ) -> Pin<Box<dyn Future<Output = Result<crate::api::NonStreamingResponse, ApiError>> + Send + '_>>
    {
        {
            let mut calls = crate::error::recover_guard(self.with_options_calls.lock());
            *calls = calls.saturating_add(1);
        }
        crate::error::recover_guard(self.provider_tools_per_call.lock())
            .push(options.provider_tools.len());
        if let Some(err) =
            unsupported_mock_option(&options, &self.accept_tool_constraints).or_else(|| {
                crate::api::unsupported_provider_tools_error(
                    &options,
                    self.supports_provider_tools(),
                )
            })
        {
            return Box::pin(async move { Err(err) });
        }
        crate::error::recover_guard(self.requests.lock()).push(request.clone());
        let served = self.serve_non_streaming();
        Box::pin(async move { served })
    }
}

/// A mock [`Tool`] that returns a fixed result or error when called.
///
/// Useful for testing tool dispatch, registries, and agent-loop tool
/// execution without implementing a real tool. Configure the behaviour
/// via the builder-style methods:
///
/// - [`with_result`](MockTool::with_result) — set the text result
///   returned on success.
/// - [`with_error`](MockTool::with_error) — make the tool return a
///   [`ToolError::Execution`] instead.
/// - [`with_concurrency_safe`](MockTool::with_concurrency_safe) — set
///   the concurrency-safety flag.
/// - [`with_read_only`](MockTool::with_read_only) — set the read-only
///   flag.
/// - [`with_schema`](MockTool::with_schema) — override the input JSON
///   schema.
/// - [`with_system_prompt`](MockTool::with_system_prompt) — attach a
///   system prompt that the framework injects when the tool is available.
///
/// # Construction
///
/// ```rust
/// use loopctl::testing::MockTool;
///
/// let tool = MockTool::new("echo", "Echoes input")
///     .with_result("Echo: hello")
///     .with_concurrency_safe(true);
/// ```
///
/// # Example — registering in a tool registry
///
/// ```rust
/// use loopctl::testing::MockTool;
/// use loopctl::tool::ToolRegistry;
///
/// let tool = MockTool::new("echo", "Echoes input")
///     .with_result("Echo: hello");
///
/// let mut registry = ToolRegistry::new();
/// registry.register(tool);
///
/// assert!(registry.contains("echo"));
/// ```
pub struct MockTool {
    /// The tool name, returned by [`Tool::name`].
    ///
    /// Set via [`MockTool::new`]. Must be unique within a
    /// [`ToolRegistry`](crate::tool::ToolRegistry).
    ///
    /// The framework uses this to match tool-call requests from the
    /// model to the correct [`Tool`] implementation.
    name: String,

    /// The human-readable description, returned by [`Tool::description`].
    ///
    /// Set via [`MockTool::new`]. Shown to the model as part of the
    /// tool schema so it can decide which tool to invoke.
    ///
    /// The description should be concise yet informative — it is
    /// included verbatim in the [`ToolSchema`] sent to the API.
    description: String,

    /// The JSON schema for tool input, returned by [`Tool::schema`].
    ///
    /// Defaults to a trivial `{"type": "object", "properties": {"input": {"type": "string"}}}`.
    /// Override with [`MockTool::with_schema`] when the code under test
    /// validates the schema.
    ///
    /// The schema is included in the [`ToolSchema`] struct that the
    /// framework sends to the model API when listing available tools.
    input_schema: Value,

    /// The text result returned on success.
    ///
    /// Wrapped in [`ToolOutput::text`] by the [`Tool::call`]
    /// implementation. Set via [`MockTool::with_result`]. Defaults to
    /// `"mock result"`.
    ///
    /// If [`MockTool::with_error`] is called, this string is used as
    /// the error message in the [`ToolError::Execution`] variant instead.
    result: String,

    /// Whether [`Tool::call`] should return a [`ToolError::Execution`].
    ///
    /// When `true`, the `result` field is used as the error message.
    /// Set via [`MockTool::with_error`].
    ///
    /// Defaults to `false`. When testing error paths, set this to `true`
    /// after configuring the result message.
    is_error: bool,

    /// Whether this tool is safe to run concurrently with others.
    ///
    /// Returned by [`Tool::is_concurrency_safe`]. Defaults to `false`.
    /// Set via [`MockTool::with_concurrency_safe`].
    ///
    /// When `true`, the tool executor may schedule this tool in parallel
    /// with other concurrency-safe tools, reducing overall latency.
    is_concurrency_safe: bool,

    /// Whether this tool only reads data (no side effects).
    ///
    /// Returned by [`Tool::is_read_only`]. Defaults to `true` because
    /// most test tools don't need to simulate writes.
    ///
    /// The framework may use this hint to optimise scheduling — for
    /// example, running multiple read-only tools in parallel while
    /// serialising write operations.
    is_read_only: bool,

    /// Artificial delay injected into [`Tool::call`] before it resolves.
    ///
    /// Defaults to zero (instant resolution). Set via
    /// [`MockTool::with_delay`] when testing timing-sensitive behaviour
    /// such as parallel dispatch overlap or cancellation.
    delay: std::time::Duration,

    /// An optional system prompt injected when the tool is available.
    ///
    /// Returned by [`Tool::system_prompt`]. Defaults to `None`. Set via
    /// [`MockTool::with_system_prompt`] when testing system-prompt
    /// assembly logic.
    ///
    /// The framework concatenates all tool system prompts and appends
    /// them to the agent's system message before sending to the model.
    system_prompt: Option<String>,
}

/// Construction and builder methods for [`MockTool`].
///
/// The builder pattern lets you configure the mock's behaviour fluently.
/// All builder methods consume and return `Self`, so you can chain them
/// directly after [`MockTool::new`].
///
/// # Configuration matrix
///
/// | Method                                | Affects                  |
/// |---------------------------------------|--------------------------|
/// | [`MockTool::with_result`]             | Text returned on success |
/// | [`MockTool::with_error`]              | Switches to error path   |
/// | [`MockTool::with_concurrency_safe`]   | Concurrency flag         |
/// | [`MockTool::with_read_only`]          | Read-only flag           |
/// | [`MockTool::with_schema`]             | JSON input schema        |
/// | [`MockTool::with_system_prompt`]      | System prompt text       |
impl MockTool {
    /// Create a new mock tool with the given name and description.
    ///
    /// Returns a tool with sensible defaults that can be registered in a
    /// [`ToolRegistry`](crate::tool::ToolRegistry) immediately. Use the
    /// builder methods to customise behaviour before registration.
    ///
    /// Defaults:
    ///
    /// | Property              | Default                                                            |
    /// |-----------------------|--------------------------------------------------------------------|
    /// | `result`              | `"mock result"`                                                    |
    /// | `is_error`            | `false`                                                            |
    /// | `is_concurrency_safe` | `false`                                                            |
    /// | `is_read_only`        | `true`                                                             |
    /// | `input_schema`        | `{"type":"object","properties":{"input":{"type":"string"}}}`       |
    /// | `system_prompt`       | `None`                                                             |
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::MockTool;
    ///
    /// let tool = MockTool::new("calculator", "Performs arithmetic");
    /// ```
    #[must_use]
    pub fn new(name: &str, description: &str) -> Self {
        Self {
            name: name.to_string(),
            description: description.to_string(),
            input_schema: json!({
                "type": "object",
                "properties": { "input": { "type": "string" } }
            }),
            result: "mock result".to_string(),
            is_error: false,
            is_concurrency_safe: false,
            is_read_only: true,
            delay: std::time::Duration::ZERO,
            system_prompt: None,
        }
    }

    /// Set the text result this tool returns on success.
    ///
    /// The value is wrapped in [`ToolOutput::text`] when
    /// [`Tool::call`] is invoked. If [`MockTool::with_error`] is also
    /// called, this string is used as the error message instead.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::MockTool;
    ///
    /// let tool = MockTool::new("echo", "Echoes input")
    ///     .with_result("Echo: hello");
    /// ```
    #[must_use]
    pub fn with_result(mut self, result: &str) -> Self {
        self.result = result.to_string();
        self
    }

    /// Make this tool return a [`ToolError::Execution`] instead of a
    /// successful result.
    ///
    /// The `result` value (set via [`MockTool::with_result`]) is used as the error
    /// message string. Useful for testing agent error-handling and
    /// retry logic. Call this *after* [`MockTool::with_result`] to
    /// ensure the error message is set correctly.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::MockTool;
    ///
    /// let tool = MockTool::new("fail", "Always fails")
    ///     .with_result("something went wrong")
    ///     .with_error();
    /// ```
    #[must_use]
    pub fn with_error(mut self) -> Self {
        self.is_error = true;
        self
    }

    /// Set the concurrency-safety flag.
    ///
    /// When `true`, the framework may invoke this tool concurrently
    /// with other concurrency-safe tools. Returned by
    /// [`Tool::is_concurrency_safe`].
    ///
    /// Defaults to `false` — most test tools don't need concurrency.
    /// Set to `true` when testing the framework's parallel tool
    /// execution logic.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::MockTool;
    ///
    /// let tool = MockTool::new("read", "Reads data")
    ///     .with_concurrency_safe(true);
    /// ```
    #[must_use]
    pub fn with_concurrency_safe(mut self, safe: bool) -> Self {
        self.is_concurrency_safe = safe;
        self
    }

    /// Set the read-only flag.
    ///
    /// When `true` (the default), the tool is considered side-effect
    /// free. Returned by [`Tool::is_read_only`].
    ///
    /// Set to `false` when testing that the framework serialises
    /// write operations correctly — e.g. two `write` tools should
    /// not execute concurrently.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::MockTool;
    ///
    /// let tool = MockTool::new("write", "Writes data")
    ///     .with_read_only(false);
    /// ```
    #[must_use]
    pub fn with_read_only(mut self, read_only: bool) -> Self {
        self.is_read_only = read_only;
        self
    }

    /// Inject an artificial delay into [`Tool::call`] before it resolves.
    ///
    /// Defaults to zero (instant resolution). Use this when testing
    /// timing-sensitive behaviour such as parallel-dispatch overlap,
    /// cancellation-during-execution, or per-event timeouts.
    ///
    /// # Example
    ///
    /// ```rust
    /// use std::time::Duration;
    /// use loopctl::testing::MockTool;
    ///
    /// let tool = MockTool::new("slow", "A slow tool")
    ///     .with_delay(Duration::from_millis(50));
    /// ```
    #[must_use]
    pub fn with_delay(mut self, delay: std::time::Duration) -> Self {
        self.delay = delay;
        self
    }

    /// Override the input JSON schema.
    ///
    /// The default schema is a trivial object with a single `input`
    /// string property. Use this when the code under test validates
    /// tool schemas, generates documentation from them, or when the
    /// model needs a richer schema to produce correct tool calls.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::MockTool;
    /// use serde_json::json;
    ///
    /// let tool = MockTool::new("search", "Searches the web")
    ///     .with_schema(json!({
    ///         "type": "object",
    ///         "properties": {
    ///             "query": { "type": "string" },
    ///             "limit": { "type": "integer" }
    ///         },
    ///         "required": ["query"]
    ///     }));
    /// ```
    #[must_use]
    pub fn with_schema(mut self, schema: Value) -> Self {
        self.input_schema = schema;
        self
    }

    /// Attach a system prompt that the framework injects when this tool
    /// is available.
    ///
    /// Returned by [`Tool::system_prompt`]. Useful for testing that the
    /// agent correctly assembles system prompts from tool metadata.
    ///
    /// When the tool is registered, the framework concatenates all tool
    /// system prompts into the system message sent to the model.
    ///
    /// # Example
    ///
    /// ```rust
    /// use loopctl::testing::MockTool;
    ///
    /// let tool = MockTool::new("bash", "Runs shell commands")
    ///     .with_system_prompt("Prefer simple commands over pipelines.");
    /// ```
    #[must_use]
    pub fn with_system_prompt(mut self, prompt: &str) -> Self {
        self.system_prompt = Some(prompt.to_string());
        self
    }
}

/// Trait implementation that returns canned tool metadata and results.
///
/// Every method delegates to the fields configured via the builder
/// methods on [`MockTool`]. The [`call`](Tool::call) implementation
/// ignores its `_input` and `_context` parameters entirely, returning
/// either [`ToolOutput::text`] or [`ToolError::Execution`] depending
/// on whether [`MockTool::with_error`] was called.
///
/// # Metadata methods
///
/// The [`name`](Tool::name), [`description`](Tool::description), and
/// [`schema`](Tool::schema) methods return the values set at
/// construction time via [`MockTool::new`]. The
/// [`is_concurrency_safe`](Tool::is_concurrency_safe),
/// [`is_read_only`](Tool::is_read_only), and
/// [`system_prompt`](Tool::system_prompt) methods reflect the flags
/// configured through their respective builder methods.
///
/// # Execution semantics
///
/// The [`call`](Tool::call) future resolves immediately — there is no
/// artificial delay. If your test needs to verify timeout or
/// cancellation behaviour, wrap the mock in a layer that adds delays.
impl Tool for MockTool {
    /// Return the tool name.
    ///
    /// Always returns the string passed to [`MockTool::new`]. The
    /// framework uses this to look up tools in the
    /// [`ToolRegistry`](crate::tool::ToolRegistry) and to correlate
    /// tool-call requests from the model with the right implementation.
    fn name(&self) -> &str {
        &self.name
    }

    /// Return the tool description.
    ///
    /// Always returns the string passed to [`MockTool::new`]. The
    /// description is included in the [`ToolSchema`] sent to the model
    /// so it can decide which tool to invoke.
    fn description(&self) -> &str {
        &self.description
    }

    /// Build the [`ToolSchema`] for this mock tool.
    ///
    /// Combines the `name`, `description`, and `input_schema` fields
    /// into the schema struct the framework sends to the model. The
    /// schema is also used by the [`ToolRegistry`](crate::tool::ToolRegistry)
    /// to describe available tools when calling the API.
    fn schema(&self) -> ToolSchema {
        ToolSchema {
            tool: self.name.clone(),
            description: self.description.clone(),
            input_schema: self.input_schema.clone(),
        }
    }

    /// Execute the mock tool, returning the canned result or error.
    ///
    /// - If [`with_error`](MockTool::with_error) was called, returns
    ///   [`ToolError::Execution`] with the result string as the message.
    /// - Otherwise returns [`ToolOutput::text`] containing the result
    ///   string.
    ///
    /// The `_input` and `_context` parameters are ignored — the mock
    /// always returns the preconfigured value. This means you cannot
    /// test input validation through the mock; if you need that, write
    /// a real tool implementation.
    ///
    /// The future resolves immediately (zero delay), making tests fast
    /// and deterministic.
    ///
    /// # Example
    ///
    /// ```rust
    /// # tokio::runtime::Runtime::new().unwrap().block_on(async {
    /// use loopctl::testing::MockTool;
    /// use loopctl::tool::{Tool, ToolContext};
    /// use serde_json::json;
    ///
    /// let tool = MockTool::new("echo", "Echoes").with_result("pong");
    /// let ctx = ToolContext::default();
    /// let result = tool.call(json!({"msg": "ping"}), &ctx).await;
    /// assert_eq!(result.unwrap().text_content(), "pong");
    /// # });
    /// ```
    fn call(
        &self,
        _input: Value,
        _context: &ToolContext,
    ) -> Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send + '_>> {
        let result = self.result.clone();
        let is_error = self.is_error;
        let delay = self.delay;
        Box::pin(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            if is_error {
                Err(ToolError::Execution(result))
            } else {
                Ok(ToolOutput::text(result))
            }
        })
    }

    /// Return whether this tool is safe to run concurrently.
    ///
    /// Set via [`MockTool::with_concurrency_safe`]. Defaults to `false`.
    /// When `true`, the framework's tool executor may invoke this tool
    /// in parallel with other concurrency-safe tools, improving
    /// throughput for read-only or independent operations.
    fn is_concurrency_safe(&self) -> bool {
        self.is_concurrency_safe
    }

    /// Return whether this tool is read-only (no side effects).
    ///
    /// Set via [`MockTool::with_read_only`]. Defaults to `true` because
    /// most test tools don't need to simulate writes.
    fn is_read_only(&self) -> bool {
        self.is_read_only
    }

    /// Return the optional system prompt for this tool.
    ///
    /// Set via [`MockTool::with_system_prompt`]. Defaults to `None`.
    /// When present, the framework appends this prompt to the agent's
    /// system message, giving the model contextual guidance on how to
    /// use the tool effectively.
    fn system_prompt(&self) -> Option<String> {
        self.system_prompt.clone()
    }
}

/// Create a test user [`Message`] with the given text.
///
/// Shorthand for `Message::user(text)`. Useful when building message
/// histories for tests — avoids importing [`Message`] constructors
/// directly. The returned message has [`Role::User`] and a single
/// [`MessagePart::Text`] variant containing the provided string.
///
/// Most common fixture for constructing the "user says"
/// part of a conversation history.
///
/// # Example
///
/// ```rust
/// use loopctl::testing::test_message;
/// use loopctl::message::Role;
///
/// let msg = test_message("What is 2 + 2?");
/// assert_eq!(msg.role, Role::User);
/// ```
#[must_use]
pub fn test_message(text: &str) -> Message {
    Message::user(text)
}

/// Create a test assistant [`Message`] with the given text.
///
/// Shorthand for `Message::assistant(text)`. Useful for constructing
/// conversation histories where the assistant has already replied.
/// The returned message has [`Role::Assistant`] and a single
/// [`MessagePart::Text`] variant.
///
/// Use this when simulating a multi-turn conversation where the
/// assistant's previous reply is part of the context sent to the model.
///
/// # Example
///
/// ```rust
/// use loopctl::testing::test_assistant_message;
/// use loopctl::message::Role;
///
/// let msg = test_assistant_message("The answer is 4.");
/// assert_eq!(msg.role, Role::Assistant);
/// ```
#[must_use]
pub fn test_assistant_message(text: &str) -> Message {
    Message::assistant(text)
}

/// Create a test assistant [`Message`] containing tool-call content blocks.
///
/// Each tuple in `calls` is `(tool_use_id, tool_name, input_json)`.
/// If `tool_use_id` is an empty string a unique ID of the form
/// `"call_{i}"` is generated automatically (where `i` is the index).
///
/// Message the agent loop produces when the model requests
/// tool execution — use it to simulate the "assistant asked for a tool"
/// step in multi-turn tests. Each tuple becomes a [`MessagePart::ToolCall`]
/// variant in the message's `content` vector.
///
/// # Example
///
/// ```rust
/// use loopctl::testing::test_tool_use_message;
/// use loopctl::message::Role;
/// use serde_json::json;
///
/// let msg = test_tool_use_message(&[
///     ("call_1", "bash", json!({"command": "ls"})),
///     ("", "search", json!({"query": "hello"})),  // auto-ID: "call_1"
/// ]);
/// assert_eq!(msg.role, Role::Assistant);
/// assert_eq!(msg.parts.len(), 2);
/// ```
#[must_use]
pub fn test_tool_use_message(calls: &[(&str, &str, Value)]) -> Message {
    let blocks: Vec<MessagePart> = calls
        .iter()
        .enumerate()
        .map(|(i, (id, name, input))| {
            MessagePart::tool_call(
                if id.is_empty() {
                    format!("call_{i}")
                } else {
                    id.to_string()
                },
                *name,
                input.clone(),
            )
        })
        .collect();
    Message::new(Role::Assistant, blocks)
}

/// Create a test [`SessionConfig`] with sensible defaults.
///
/// The returned config has:
///
/// - `system_prompt` set to `"You are a test assistant."`.
/// - All other fields at their [`Default`] values.
///
/// Useful as a starting point when you don't care about specific
/// configuration values.
///
/// # Example
///
/// ```rust
/// use loopctl::testing::test_config;
///
/// let config = test_config();
/// assert_eq!(config.system_prompt.as_deref(), Some("You are a test assistant."));
/// ```
#[must_use]
pub fn test_config() -> SessionConfig {
    SessionConfig {
        system_prompt: Some("You are a test assistant.".to_string()),
        ..SessionConfig::default()
    }
}

/// Unit tests for the testing module itself.
///
/// These tests verify that the mock implementations and fixture
/// factories behave correctly. They are not part of the public API
/// but serve as a safety net for future changes to this module.
///
/// # Test categories
///
/// - **MockApiClient** — model name, default response, custom text,
///   tool calls, error simulation, multi-turn behaviour, non-streaming.
/// - **MockTool** — success path, error path, registry integration.
/// - **Fixtures** — [`test_message`], [`test_assistant_message`],
///   [`test_tool_use_message`], [`test_config`].
#[cfg(test)]
mod tests {
    #[derive(Debug, serde::Deserialize, PartialEq)]
    struct Forecast {
        role: String,
    }

    impl crate::structured::StructuredOutput for Forecast {
        fn name() -> &'static str {
            "forecast"
        }

        fn schema() -> serde_json::Value {
            serde_json::json!({
                "type": "object",
                "properties": {"role": {"type": "string"}},
                "required": ["role"]
            })
        }
    }

    #[tokio::test]
    async fn request_structured_against_the_mock_returns_the_deserialized_type() {
        let client = MockApiClient::new("test-model").with_text_response(r#"{"role":"coding"}"#);
        let got = crate::structured::request_structured::<Forecast>(
            &client,
            vec![crate::message::Message::user("hi")],
            None,
        )
        .await;
        match got {
            Ok(forecast) => assert_eq!(forecast.role, "coding"),
            Err(e) => panic!(
                "the mock must serve the canned text to a structured \
                             request: {e:?}"
            ),
        }
    }

    #[tokio::test]
    async fn request_structured_against_a_failing_mock_returns_the_api_error() {
        let client = MockApiClient::new("test-model").with_error("boom");
        let got = crate::structured::request_structured::<Forecast>(
            &client,
            vec![crate::message::Message::user("hi")],
            None,
        )
        .await;
        assert!(
            matches!(got, Err(crate::structured::StructuredError::Api(_))),
            "a failing provider surfaces as StructuredError::Api, got {got:?}"
        );
    }

    #[tokio::test]
    async fn request_structured_with_malformed_json_returns_deserialize() {
        let client = MockApiClient::new("test-model").with_text_response("not json at all");
        let got = crate::structured::request_structured::<Forecast>(
            &client,
            vec![crate::message::Message::user("hi")],
            None,
        )
        .await;
        assert!(
            matches!(got, Err(crate::structured::StructuredError::Deserialize(_))),
            "a struct type cannot fall back to prose, so malformed JSON \
             reaches the caller as Deserialize, got {got:?}"
        );
    }

    #[tokio::test]
    async fn streaming_serves_a_structured_request_instead_of_rejecting_it() {
        use futures::StreamExt;
        let client = MockApiClient::new("test-model").with_text_response("hi");
        let opts = crate::structured::RequestOptions::default()
            .with_response_format(crate::structured::ResponseFormat::from_type::<Forecast>());
        let stream =
            client.stream_messages_with_options(&crate::api::StreamRequest::new(vec![]), opts);
        let events: Vec<_> = stream.collect().await;
        assert!(
            !events.is_empty() && events.iter().all(Result::is_ok),
            "the canned stream is served under a response_format, got {events:?}"
        );
    }

    #[tokio::test]
    async fn an_effort_carrying_request_is_served_by_the_mock() {
        let client = MockApiClient::new("test-model").with_text_response("hi");
        let opts = crate::structured::RequestOptions::new()
            .with_effort(crate::structured::ThinkingEffort::High);
        let served = client
            .create_message_with_options(&crate::api::StreamRequest::new(vec![]), opts)
            .await
            .is_ok_and(|resp| resp.message.text_content() == "hi");
        assert!(
            served,
            "the mock serves the canned response under an effort level, like a response_format"
        );
    }

    #[tokio::test]
    async fn the_mock_rejects_a_tool_constraint_loudly() {
        let client = MockApiClient::new("test-model").with_text_response("hi");
        let opts = crate::structured::RequestOptions {
            tool_constraint: crate::structured::ToolConstraint::Strict,
            ..Default::default()
        };
        let err = client
            .create_message_with_options(&crate::api::StreamRequest::new(vec![]), opts)
            .await
            .expect_err("a tool constraint must be rejected loudly");
        assert!(
            err.to_string().contains("tool_constraint"),
            "the error names the option: {err}"
        );
    }

    #[tokio::test]
    async fn the_two_wire_counters_stay_disjoint() {
        let client = MockApiClient::new("test-model").with_text_response("hi");
        client
            .create_message(&crate::api::StreamRequest::new(vec![]))
            .await
            .expect("the plain path is served");
        client
            .create_message_with_options(
                &crate::api::StreamRequest::new(vec![]),
                crate::structured::RequestOptions::default(),
            )
            .await
            .expect("an options call with default options is served");
        assert_eq!(
            client.create_message_calls(),
            1,
            "the options call never increments the plain counter"
        );
        assert_eq!(client.with_options_calls(), 1);
        assert_eq!(
            client.captured_requests().len(),
            2,
            "both wire paths are captured when served"
        );
    }

    #[tokio::test]
    async fn a_rejected_options_call_is_counted_but_never_captured() {
        let client = MockApiClient::new("test-model").with_text_response("hi");
        let opts = crate::structured::RequestOptions {
            tool_constraint: crate::structured::ToolConstraint::Strict,
            ..Default::default()
        };
        let result = client
            .create_message_with_options(&crate::api::StreamRequest::new(vec![]), opts)
            .await;
        assert!(result.is_err(), "the rejection still fails loudly");
        assert_eq!(client.with_options_calls(), 1);
        assert_eq!(
            client.captured_requests().len(),
            0,
            "a request rejected before sending never reached the wire, so it is not captured"
        );
    }

    #[tokio::test]
    async fn a_streaming_request_is_captured_with_its_exact_shape() {
        let client = MockApiClient::new("test-model").with_text_response("hi");
        let request =
            crate::api::StreamRequest::new(vec![crate::message::Message::user("hello there")])
                .with_system(Some("be terse".to_string()));
        let stream = crate::api::ApiClient::stream_messages(&client, &request);
        let _ = futures::StreamExt::collect::<Vec<_>>(stream).await;

        let captured = client.captured_stream_requests();
        assert_eq!(
            captured.len(),
            1,
            "the served streaming request is captured"
        );
        let got = captured.first().expect("one captured request");
        assert_eq!(
            got.system.as_deref(),
            Some("be terse"),
            "the captured clone carries the caller's system prompt verbatim"
        );
        assert_eq!(
            got.messages
                .first()
                .map(crate::message::Message::text_content),
            Some("hello there".to_string()),
            "the captured clone carries the caller's messages verbatim"
        );
    }

    #[tokio::test]
    async fn tool_constraints_are_rejected_until_opted_into() {
        use crate::structured::{RequestOptions, ToolConstraint};
        let strict = RequestOptions::new().with_tool_constraint(ToolConstraint::Strict);

        let rejecting = MockApiClient::new("m");
        let stream = rejecting
            .stream_messages_with_options(&crate::api::StreamRequest::new(vec![]), strict.clone());
        let error = futures::StreamExt::next(&mut std::pin::pin!(stream))
            .await
            .expect("the default mock rejects the constraint")
            .expect_err("the rejection is an error event");
        assert!(
            error.to_string().contains("tool_constraint"),
            "the rejection names the unsupported option: {error}"
        );

        let accepting = MockApiClient::new("m").with_tool_constraint_support();
        let stream =
            accepting.stream_messages_with_options(&crate::api::StreamRequest::new(vec![]), strict);
        let first = futures::StreamExt::next(&mut std::pin::pin!(stream))
            .await
            .expect("the opted-in mock serves the call");
        assert!(
            first.is_ok(),
            "the scripted response is served unchanged under the constraint"
        );
    }

    #[tokio::test]
    async fn a_streaming_request_rejected_before_send_is_counted_not_captured() {
        let client = MockApiClient::new("test-model").with_text_response("hi");
        let opts = crate::structured::RequestOptions {
            tool_constraint: crate::structured::ToolConstraint::Strict,
            ..Default::default()
        };
        let stream = crate::api::ApiClient::stream_messages_with_options(
            &client,
            &crate::api::StreamRequest::new(vec![]),
            opts,
        );
        let events = futures::StreamExt::collect::<Vec<_>>(stream).await;
        assert!(
            events.first().is_some_and(std::result::Result::is_err),
            "the rejection still fails loudly"
        );
        assert_eq!(
            client.with_options_calls(),
            1,
            "the rejected streaming options call is counted, mirroring the non-streaming rule"
        );
        assert_eq!(
            client.captured_stream_requests().len(),
            0,
            "a request rejected before sending never reached the wire, so it is not captured"
        );
    }

    #[tokio::test]
    async fn captures_preserve_call_order_across_both_transports() {
        let client = MockApiClient::new("test-model").with_text_response("hi");
        let first = crate::api::StreamRequest::new(vec![crate::message::Message::user("s1")])
            .with_system(Some("stream-one".to_string()));
        let _ = futures::StreamExt::collect::<Vec<_>>(crate::api::ApiClient::stream_messages(
            &client, &first,
        ))
        .await;
        client
            .create_message(&crate::api::StreamRequest::new(vec![
                crate::message::Message::user("n1"),
            ]))
            .await
            .expect("the non-streaming call is served");
        let third = crate::api::StreamRequest::new(vec![crate::message::Message::user("s2")])
            .with_system(Some("stream-two".to_string()));
        let _ = futures::StreamExt::collect::<Vec<_>>(crate::api::ApiClient::stream_messages(
            &client, &third,
        ))
        .await;

        let streamed: Vec<_> = client
            .captured_stream_requests()
            .iter()
            .map(|r| r.system.clone().unwrap_or_default())
            .collect();
        assert_eq!(
            streamed,
            vec!["stream-one".to_string(), "stream-two".to_string()],
            "each transport's list keeps call order, oldest first"
        );
        assert_eq!(
            client.captured_requests().len(),
            1,
            "the non-streaming list holds only its own transport's calls"
        );
    }

    #[tokio::test]
    async fn a_streaming_request_is_captured_before_the_stream_is_polled() {
        let client = MockApiClient::new("test-model").with_text_response("hi");
        let request = crate::api::StreamRequest::new(vec![crate::message::Message::user("early")])
            .with_system(Some("before-poll".to_string()));
        let stream = crate::api::ApiClient::stream_messages(&client, &request);
        assert_eq!(
            client.captured_stream_requests().len(),
            1,
            "capture happens at call time — the entry exists before the \
            returned stream is polled at all"
        );
        let _ = futures::StreamExt::collect::<Vec<_>>(stream).await;
        assert_eq!(
            client.captured_stream_requests().len(),
            1,
            "polling must not record the request a second time"
        );
    }

    #[tokio::test]
    async fn a_scripted_streaming_failure_is_still_captured() {
        let client = MockApiClient::new("test-model")
            .with_text_response("hi")
            .with_errors(vec![Some("pool timed out".to_string())]);
        let request = crate::api::StreamRequest::new(vec![crate::message::Message::user("fails")]);
        let events = futures::StreamExt::collect::<Vec<_>>(crate::api::ApiClient::stream_messages(
            &client, &request,
        ))
        .await;
        assert!(
            events.first().is_some_and(std::result::Result::is_err),
            "the scripted failure surfaces on the stream"
        );
        let captured = client.captured_stream_requests();
        assert_eq!(
            captured.len(),
            1,
            "a failed streaming call is captured like a served one — the \
            request reached the mock, only the reply failed"
        );
        assert_eq!(
            captured
                .first()
                .and_then(|r| r.messages.first())
                .map(crate::message::Message::text_content),
            Some("fails".to_string()),
            "the captured clone is the caller's exact request"
        );
    }

    #[tokio::test]
    async fn a_rejected_streaming_call_between_accepted_ones_leaves_the_list_contiguous() {
        let client = MockApiClient::new("test-model").with_text_response("hi");
        let opts = crate::structured::RequestOptions {
            tool_constraint: crate::structured::ToolConstraint::Strict,
            ..Default::default()
        };
        let first = crate::api::StreamRequest::new(vec![crate::message::Message::user("s1")])
            .with_system(Some("accepted-one".to_string()));
        let _ = futures::StreamExt::collect::<Vec<_>>(crate::api::ApiClient::stream_messages(
            &client, &first,
        ))
        .await;
        let _ = futures::StreamExt::collect::<Vec<_>>(
            crate::api::ApiClient::stream_messages_with_options(
                &client,
                &crate::api::StreamRequest::new(vec![]),
                opts,
            ),
        )
        .await;
        let third = crate::api::StreamRequest::new(vec![crate::message::Message::user("s2")])
            .with_system(Some("accepted-two".to_string()));
        let _ = futures::StreamExt::collect::<Vec<_>>(crate::api::ApiClient::stream_messages(
            &client, &third,
        ))
        .await;

        let streamed: Vec<_> = client
            .captured_stream_requests()
            .iter()
            .map(|r| r.system.clone().unwrap_or_default())
            .collect();
        assert_eq!(
            streamed,
            vec!["accepted-one".to_string(), "accepted-two".to_string()],
            "the rejected middle call leaves the accepted requests contiguous \
            and in call order — rejection never writes a placeholder"
        );
        assert_eq!(
            client.with_options_calls(),
            1,
            "the rejected call is still counted, mirroring the non-streaming rule"
        );
    }

    #[tokio::test]
    async fn concurrent_calls_on_both_transports_keep_their_captures_intact() {
        let client = MockApiClient::new("test-model").with_text_response("hi");
        let streaming_client = client.clone();
        let streaming = tokio::spawn(async move {
            for i in 0..4 {
                let request = crate::api::StreamRequest::new(vec![crate::message::Message::user(
                    format!("s{i}"),
                )])
                .with_system(Some(format!("stream-{i}")));
                let _ = futures::StreamExt::collect::<Vec<_>>(
                    crate::api::ApiClient::stream_messages(&streaming_client, &request),
                )
                .await;
            }
        });
        let non_streaming_client = client.clone();
        let non_streaming = tokio::spawn(async move {
            for i in 0..4 {
                let request = crate::api::StreamRequest::new(vec![crate::message::Message::user(
                    format!("n{i}"),
                )])
                .with_system(Some(format!("plain-{i}")));
                crate::api::ApiClient::create_message(&non_streaming_client, &request)
                    .await
                    .expect("the non-streaming call is served");
            }
        });
        streaming.await.expect("the streaming task finishes");
        non_streaming
            .await
            .expect("the non-streaming task finishes");

        let streamed: Vec<_> = client
            .captured_stream_requests()
            .iter()
            .map(|r| r.system.clone().unwrap_or_default())
            .collect();
        assert_eq!(
            streamed,
            vec![
                "stream-0".to_string(),
                "stream-1".to_string(),
                "stream-2".to_string(),
                "stream-3".to_string()
            ],
            "every concurrent streaming write lands, none is lost or duplicated"
        );
        let plain: Vec<_> = client
            .captured_requests()
            .iter()
            .map(|r| r.system.clone().unwrap_or_default())
            .collect();
        assert_eq!(
            plain,
            vec![
                "plain-0".to_string(),
                "plain-1".to_string(),
                "plain-2".to_string(),
                "plain-3".to_string()
            ],
            "every concurrent non-streaming write lands in its own list, \
            untouched by the streaming task"
        );
    }

    #[tokio::test]
    async fn streaming_serves_a_structured_request_under_a_model_override() {
        use futures::StreamExt;
        let client = MockApiClient::new("test-model").with_text_response("hi");
        let opts = crate::structured::RequestOptions::default()
            .with_model("fallback")
            .with_response_format(crate::structured::ResponseFormat::from_type::<Forecast>());
        let stream =
            client.stream_messages_with_options(&crate::api::StreamRequest::new(vec![]), opts);
        let events: Vec<_> = stream.collect().await;
        let model = events.iter().find_map(|e| {
            e.as_ref().ok().and_then(|ev| match ev {
                crate::stream::StreamEvent::MessageStart(start) => {
                    Some(start.message.model.clone())
                }
                _ => None,
            })
        });
        assert_eq!(
            model.as_deref(),
            Some("fallback"),
            "accepting a response_format must not disturb the model \
             override routing: {events:?}"
        );
    }

    #[tokio::test]
    async fn streaming_still_rejects_a_tool_constraint() {
        use futures::StreamExt;
        let client = MockApiClient::new("test-model").with_text_response("hi");
        let opts = crate::structured::RequestOptions {
            tool_constraint: crate::structured::ToolConstraint::Strict,
            ..Default::default()
        };
        let stream =
            client.stream_messages_with_options(&crate::api::StreamRequest::new(vec![]), opts);
        let events: Vec<_> = stream.collect().await;
        let err = events
            .first()
            .and_then(|e| e.as_ref().err())
            .unwrap_or_else(|| {
                panic!("the streaming path must reject a constraint, got {events:?}")
            });
        assert!(
            err.to_string().contains("tool_constraint"),
            "the error names the option: {err}"
        );
    }

    use super::*;
    use crate::tool::ToolRegistry;
    use futures::StreamExt;

    #[test]
    fn test_mock_client_model() {
        let client = MockApiClient::new("test-model");
        assert_eq!(client.model(), "test-model");
    }

    #[tokio::test]
    async fn test_mock_client_default_response() {
        let client = MockApiClient::new("test-model");
        let stream = client.stream_messages(&crate::api::StreamRequest {
            messages: vec![Message::user("Hi")],
            system: None,
            tools: None,
        });
        let events: Vec<_> = stream.collect().await;
        assert!(events.len() >= 4);
        assert!(events[0].is_ok());
    }

    #[tokio::test]
    async fn test_mock_client_custom_text() {
        let client = MockApiClient::new("test-model").with_text_response("Custom response");
        let stream = client.stream_messages(&crate::api::StreamRequest {
            messages: vec![Message::user("Hi")],
            system: None,
            tools: None,
        });
        let events: Vec<_> = stream.collect().await;
        let has_text = events.iter().any(|e| {
            if let Ok(StreamEvent::IndexedDelta(delta)) = e
                && let DeltaPart::Text { text } = &delta.delta
            {
                return text == "Custom response";
            }
            false
        });
        assert!(has_text);
    }

    #[tokio::test]
    async fn test_mock_client_tool_call() {
        let client = MockApiClient::new("test-model").with_tool_call(
            "call_1",
            "echo",
            json!({"message": "hi"}),
        );
        let stream = client.stream_messages(&crate::api::StreamRequest {
            messages: vec![Message::user("Hi")],
            system: None,
            tools: None,
        });
        let events: Vec<_> = stream.collect().await;

        let has_tool_use = events.iter().any(|e| {
            if let Ok(StreamEvent::PartStart(start)) = e
                && let Some(MessagePart::ToolCall { name, .. }) = &start.part
            {
                return name == "echo";
            }
            false
        });
        assert!(has_tool_use);

        let has_tool_stop = events.iter().any(|e| {
            if let Ok(StreamEvent::MessageDelta(delta)) = e {
                delta.delta.stop_reason.as_deref() == Some("tool_use")
            } else {
                false
            }
        });
        assert!(has_tool_stop);

        let mut accumulator = crate::stream::StreamAccumulator::new();
        for event in &events {
            let Ok(event) = event else {
                panic!("mock stream must not carry errors here");
            };
            accumulator
                .process(event)
                .expect("accumulator accepts mock events");
        }
        let assembled = accumulator.build();
        let tool_calls = assembled.tool_call_parts();
        assert_eq!(
            tool_calls.len(),
            1,
            "one tool call reconstructed from the stream"
        );
        let (id, name, input) = tool_calls[0];
        assert_eq!(id, "call_1");
        assert_eq!(name, "echo");
        assert_eq!(input, &json!({"message": "hi"}));
    }

    #[tokio::test]
    async fn test_mock_client_error() {
        let client = MockApiClient::new("test-model").with_error("API error");
        let stream = client.stream_messages(&crate::api::StreamRequest {
            messages: vec![Message::user("Hi")],
            system: None,
            tools: None,
        });
        let events: Vec<_> = stream.collect().await;
        assert_eq!(events.len(), 1);
        assert!(events[0].is_err());
    }

    #[tokio::test]
    async fn test_mock_client_multi_turn() {
        let client = MockApiClient::new("test-model").with_responses(vec![
            MockResponse {
                text: "First".to_string(),
                tool_call: None,
                stop_reason: "end_turn".to_string(),
            },
            MockResponse {
                text: "Second".to_string(),
                tool_call: None,
                stop_reason: "end_turn".to_string(),
            },
        ]);

        let stream1 = client.stream_messages(&crate::api::StreamRequest {
            messages: vec![Message::user("Hi")],
            system: None,
            tools: None,
        });
        let events1: Vec<_> = stream1.collect().await;
        let has_first = events1.iter().any(|e| {
            if let Ok(StreamEvent::IndexedDelta(delta)) = e
                && let DeltaPart::Text { text } = &delta.delta
            {
                return text == "First";
            }
            false
        });
        assert!(has_first);

        let stream2 = client.stream_messages(&crate::api::StreamRequest {
            messages: vec![Message::user("Hi")],
            system: None,
            tools: None,
        });
        let events2: Vec<_> = stream2.collect().await;
        let has_second = events2.iter().any(|e| {
            if let Ok(StreamEvent::IndexedDelta(delta)) = e
                && let DeltaPart::Text { text } = &delta.delta
            {
                return text == "Second";
            }
            false
        });
        assert!(has_second);
    }

    #[tokio::test]
    async fn test_mock_client_create_message() {
        let client = MockApiClient::new("test-model").with_text_response("Hello!");
        let result = client
            .create_message(&crate::api::StreamRequest {
                messages: vec![Message::user("Hi")],
                system: None,
                tools: None,
            })
            .await;
        assert!(result.is_ok());
        let response = result.unwrap();
        assert_eq!(response.message.text_content(), "Hello!");
        assert_eq!(
            response.stop_reason,
            crate::stream::StreamStopReason::EndTurn
        );
    }

    #[tokio::test]
    async fn create_message_keeps_text_alongside_tool_call() {
        let client = MockApiClient::new("test-model").with_responses(vec![MockResponse {
            text: "Let me look that up.".to_string(),
            tool_call: Some(MockToolCall {
                id: "call_1".to_string(),
                name: "search".to_string(),
                input: json!({}),
            }),
            stop_reason: "tool_use".to_string(),
        }]);
        let response = client
            .create_message(&crate::api::StreamRequest::new(vec![]))
            .await
            .expect("mock must respond");
        assert_eq!(
            response.message.text_content(),
            "Let me look that up.",
            "doc: the assistant message is built from the response's text and optional tool call"
        );
        assert!(
            response.message.tool_call_parts().len() == 1,
            "the tool call rides alongside the text, mirroring the streaming twin"
        );
    }

    #[tokio::test]
    async fn mock_usage_matches_across_streaming_and_non_streaming() {
        use futures::StreamExt;

        let stream_client = MockApiClient::new("test-model").with_text_response("hi");
        let mut stream = stream_client.stream_messages(&crate::api::StreamRequest::new(vec![]));
        let mut streamed_usage = None;
        while let Some(item) = stream.next().await {
            if let Ok(crate::stream::StreamEvent::MessageDelta(delta)) = item {
                streamed_usage = delta.usage;
            }
        }

        let create_client = MockApiClient::new("test-model").with_text_response("hi");
        let response = create_client
            .create_message(&crate::api::StreamRequest::new(vec![]))
            .await
            .expect("mock must respond");

        assert_eq!(
            streamed_usage, response.usage,
            "one mock, one usage story: the streaming twin reports \
             {streamed_usage:?} while create_message reports {:?}",
            response.usage
        );
    }

    #[tokio::test]
    async fn with_usage_and_without_usage_together_serve_no_usage() {
        use futures::StreamExt;

        let staged = Usage::new(50, 25).with_cached_input(40);

        let stream_client = MockApiClient::new("test-model")
            .with_text_response("hi")
            .with_usage(staged)
            .without_usage();
        let mut stream = stream_client.stream_messages(&crate::api::StreamRequest::new(vec![]));
        let mut streamed_usage = Some(Usage::default());
        while let Some(item) = stream.next().await {
            if let Ok(crate::stream::StreamEvent::MessageDelta(delta)) = item {
                streamed_usage = delta.usage;
            }
        }
        assert_eq!(
            streamed_usage, None,
            "the without_usage gate wins over a staged report on the streaming path"
        );

        let create_client = MockApiClient::new("test-model")
            .with_text_response("hi")
            .with_usage(staged)
            .without_usage();
        let response = create_client
            .create_message(&crate::api::StreamRequest::new(vec![]))
            .await
            .expect("mock must respond");
        assert_eq!(
            response.usage, None,
            "the without_usage gate wins over a staged report on the create_message path"
        );
    }

    #[tokio::test]
    async fn one_mock_response_builds_the_same_message_on_both_paths() {
        use futures::StreamExt;

        let scripted = MockResponse {
            text: "Let me look that up.".to_string(),
            tool_call: Some(MockToolCall {
                id: "call_1".to_string(),
                name: "search".to_string(),
                input: json!({"query": "loop"}),
            }),
            stop_reason: "tool_use".to_string(),
        };
        let client = MockApiClient::new("test-model").with_responses(vec![scripted]);

        let mut stream = client.stream_messages(&crate::api::StreamRequest::new(vec![]));
        let mut accumulator = crate::stream::StreamAccumulator::new();
        while let Some(item) = stream.next().await {
            accumulator
                .process(&item.expect("mock stream must not carry errors"))
                .expect("accumulator accepts mock events");
        }
        let streamed = accumulator.build();

        let response = client
            .create_message(&crate::api::StreamRequest::new(vec![]))
            .await
            .expect("mock must respond");

        assert_eq!(
            streamed.text_content(),
            response.message.text_content(),
            "the same scripted response must produce the same text on both paths"
        );
        assert_eq!(
            streamed.tool_call_parts(),
            response.message.tool_call_parts(),
            "the same scripted response must produce the same tool call on both paths"
        );
    }

    #[tokio::test]
    async fn test_mock_tool() {
        let tool = MockTool::new("echo", "Echoes input").with_result("Echo: hello");
        let ctx = ToolContext::default();
        let result = tool.call(json!({"input": "hello"}), &ctx).await;
        assert!(result.is_ok());
        assert_eq!(result.unwrap().text_content(), "Echo: hello");
    }

    #[tokio::test]
    async fn test_mock_tool_error() {
        let tool = MockTool::new("fail", "Always fails")
            .with_result("Something went wrong")
            .with_error();
        let ctx = ToolContext::default();
        let result = tool.call(json!({}), &ctx).await;
        assert!(result.is_err());
    }

    #[test]
    fn test_mock_tool_registry() {
        let tool = MockTool::new("echo", "Echoes input").with_concurrency_safe(true);
        let registry = ToolRegistry::new();
        registry.register(tool);

        assert!(registry.contains("echo"));
        assert_eq!(registry.len(), 1);

        let t = registry.get("echo").unwrap();
        assert_eq!(t.name(), "echo");
        assert!(t.is_concurrency_safe());
        assert!(t.is_read_only());
    }

    #[test]
    fn test_fixture_test_message() {
        let msg = test_message("Hello");
        assert_eq!(msg.role, Role::User);
        assert_eq!(msg.parts.len(), 1);
    }

    #[test]
    fn test_fixture_test_assistant_message() {
        let msg = test_assistant_message("Hi there");
        assert_eq!(msg.role, Role::Assistant);
    }

    #[test]
    fn test_fixture_test_tool_use_message() {
        let msg = test_tool_use_message(&[("call_1", "bash", json!({"command": "ls"}))]);
        assert_eq!(msg.role, Role::Assistant);
        assert_eq!(msg.parts.len(), 1);
        assert!(msg.parts[0].is_tool_call());
    }

    #[test]
    fn test_fixture_test_config() {
        let config = test_config();
        assert_eq!(
            config.system_prompt.as_deref(),
            Some("You are a test assistant.")
        );
    }

    #[test]
    fn mock_api_client_set_model() {
        let client = MockApiClient::new("model-a");
        assert_eq!(client.model(), "model-a");

        assert!(client.set_model("model-b"));
        assert_eq!(client.model(), "model-b");
    }

    #[test]
    fn mock_api_client_set_model_rejects_empty() {
        let client = MockApiClient::new("model-a");
        assert!(!client.set_model(""));
        assert!(!client.set_model("   "));
        assert_eq!(client.model(), "model-a");
    }

    #[tokio::test]
    async fn the_mock_serves_a_scripted_model_listing() {
        use crate::api::probe::ModelInfo;

        // Unscripted, the mock refuses exactly like the trait default —
        // the stand-in for a client kind with no listing endpoint.
        let unscripted = MockApiClient::new("mock");
        let err = unscripted
            .list_models()
            .await
            .expect_err("an unset mock has no listing to invent");
        assert_eq!(
            err.to_string(),
            "Configuration error: this client does not expose a model listing (list_models)",
            "the mock's refusal is the trait default's refusal byte for byte — \
             a reworded default must move this pin with it"
        );

        let scripted = MockApiClient::new("mock")
            .with_models(vec![ModelInfo::new("first"), ModelInfo::new("second")]);
        let models = scripted
            .list_models()
            .await
            .expect("the scripted catalog arrives verbatim");
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "first");
        assert_eq!(models[1].id, "second");

        // The default ping rides the mock's own create_message — green
        // when the scripted turn is green.
        let pingeable = MockApiClient::new("mock").with_text_response("pong");
        pingeable
            .ping()
            .await
            .expect("the scripted turn answers the default ping");
    }
}

/// The single lock serializing environment access across tests.
///
/// Tests execute on parallel threads inside one process, and an environment
/// mutation racing a concurrent read is exactly the unsoundness the `unsafe`
/// marking on `set_var`/`remove_var` warns about. Every mutation — inside an
/// [`EnvGuard`] or its [`Drop`] — happens while this lock is held, so no two
/// environment touches from different tests can interleave.
/// The lock is honoured by guards and nothing else: a thread that reads the
/// environment without taking it — a test calling `std::env::var` directly,
/// or a native `getenv` — is outside what a guard can protect, and every
/// mutation here is sound only while the test binary runs no such reader. A
/// pin that cannot vouch for that isolates its variable in a subprocess, where
/// it is set before the process starts.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

thread_local! {
    /// Whether an [`EnvGuard`] is already held on this thread; a nested
    /// [`EnvGuard::acquire`] would deadlock on the non-reentrant lock, so
    /// it fails fast instead.
    static ENV_GUARD_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Holds a shared env lock and restores snapshotted variables.
///
/// # Example
///
/// ```
/// use loopctl::testing::EnvGuard;
///
/// let env = EnvGuard::acquire(&["LOOPCTL_DOC_EXAMPLE"]);
/// env.set("LOOPCTL_DOC_EXAMPLE", "1");
/// assert_eq!(std::env::var("LOOPCTL_DOC_EXAMPLE"), Ok("1".to_string()));
/// drop(env);
/// assert!(std::env::var("LOOPCTL_DOC_EXAMPLE").is_err());
/// ```
///
/// Acquires the lock, snapshots the named variables, and restores each to
/// its prior value (present or absent) on drop — assertion failures and
/// panics included. Hold for the whole test body and mutate only through
/// [`set`](Self::set)/[`remove`](Self::remove).
/// The lock orders guards against each other and nothing else: while a guard
/// is alive, no other thread, Rust or native, may read the environment, since
/// `set_var` is `unsafe` for exactly that reader. A test binary that cannot
/// vouch for its readers sets its variable in a subprocess instead, before
/// the process starts.
pub struct EnvGuard {
    /// Proof that `ENV_LOCK` is held for the guard's lifetime.
    ///
    /// Dropping the guard releases the lock (after restoration), which is
    /// what makes the whole-test hold work: no other environment-mutating
    /// test can run between this guard's acquisition and its drop.
    _lock: std::sync::MutexGuard<'static, ()>,

    /// The variables to restore, each with its pre-test value.
    ///
    /// `Some(value)` restores the variable to that value on drop; `None`
    /// removes it (it was absent when the guard was acquired). Values are
    /// captured as `OsString`, so non-Unicode values round-trip too.
    /// Populated
    /// once under the lock in [`acquire`](Self::acquire), never mutated
    /// after — the `assert!`s in [`set`](Self::set) and
    /// [`remove`](Self::remove) police that mutations stay within this list.
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl EnvGuard {
    /// Lock the environment and snapshot variables for restoration.
    ///
    /// Takes `ENV_LOCK`, records each named variable's current value (or
    /// absence), and marks the thread as holding a guard so a nested
    /// `acquire` fails fast instead of deadlocking the test runner. One
    /// guard per test, acquired before any mutation; keep it alive for the
    /// whole test body.
    ///
    /// # Panics
    ///
    /// Panics when this thread already holds a guard — a nested acquire
    /// would deadlock on the non-reentrant lock.
    pub fn acquire(vars: &[&'static str]) -> Self {
        ENV_GUARD_HELD.with(|held| {
            assert!(
                !held.get(),
                "nested EnvGuard::acquire would deadlock; one guard per test"
            );
        });
        let lock = ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let saved = vars
            .iter()
            .map(|name| (*name, std::env::var_os(name)))
            .collect();
        ENV_GUARD_HELD.with(|held| held.set(true));
        Self { _lock: lock, saved }
    }

    /// Set a snapshotted variable under the held lock.
    ///
    /// The debug assertion rejects names the guard did not snapshot —
    /// mutating those would leak past the guard, since [`Drop`] restores
    /// only the snapshotted list.
    ///
    /// # Panics
    ///
    /// Panics when `name` was not snapshotted — the mutation would not be
    /// restored on drop.
    pub fn set(&self, name: &'static str, value: &str) {
        assert!(
            self.saved
                .iter()
                .any(|(snapshotted, _)| *snapshotted == name),
            "setting {name} without a snapshot: Drop would not restore it"
        );
        // SAFETY: the guard holds the env lock, and the test binary runs no
        // other environment reader meanwhile — the obligation `ENV_LOCK`
        // states and cannot enforce.
        unsafe { std::env::set_var(name, value) }
    }

    /// Remove a snapshotted variable under the held lock.
    ///
    /// Mirrors [`set`](Self::set): the debug assertion rejects names the
    /// guard did not snapshot.
    ///
    /// # Panics
    ///
    /// Panics when `name` was not snapshotted — the mutation would not be
    /// restored on drop.
    pub fn remove(&self, name: &'static str) {
        assert!(
            self.saved
                .iter()
                .any(|(snapshotted, _)| *snapshotted == name),
            "removing {name} without a snapshot: Drop would not restore it"
        );
        // SAFETY: the guard holds the env lock, and the test binary runs no
        // other environment reader meanwhile — the obligation `ENV_LOCK`
        // states and cannot enforce.
        unsafe { std::env::remove_var(name) }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        ENV_GUARD_HELD.with(|held| held.set(false));
        // SAFETY: the guard still holds the env lock, and the test binary runs
        // no other environment reader meanwhile — the obligation `ENV_LOCK`
        // states and cannot enforce.
        for (name, value) in &self.saved {
            match value {
                Some(previous) => unsafe { std::env::set_var(name, previous) },
                None => unsafe { std::env::remove_var(name) },
            }
        }
    }
}

#[cfg(test)]
mod env_guard_tests {
    use super::*;

    #[test]
    fn guard_restores_previous_values_on_normal_exit() {
        // A guard restores the state found at ITS acquire, so establishing a
        // pre-existing value requires setting it outside any guard. Each raw
        // access below takes ENV_LOCK for its duration and never overlaps
        // the guard's scope, keeping every touch serialized. SAFETY: the
        // name is unique to this test and ENV_LOCK is held.
        {
            let _lock = ENV_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            unsafe { std::env::set_var("LOOPCTL_GUARD_VALUE", "original") };
        }
        {
            let env = EnvGuard::acquire(&["LOOPCTL_GUARD_VALUE"]);
            env.set("LOOPCTL_GUARD_VALUE", "mutated");
            env.remove("LOOPCTL_GUARD_VALUE");
            env.set("LOOPCTL_GUARD_VALUE", "mutated-again");
        }
        let restored = {
            let _lock = ENV_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::env::var("LOOPCTL_GUARD_VALUE")
        };
        assert_eq!(
            restored,
            Ok("original".to_string()),
            "drop must restore the pre-guard value after mixed set/remove churn"
        );
        // SAFETY: unique to this test and ENV_LOCK is held; a guard cannot
        // erase — it only restores to acquire-time state.
        {
            let _lock = ENV_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            unsafe { std::env::remove_var("LOOPCTL_GUARD_VALUE") };
        }
    }

    #[test]
    fn nested_acquire_fails_fast() {
        let result = std::panic::catch_unwind(|| {
            let _outer = EnvGuard::acquire(&["LOOPCTL_GUARD_NESTED"]);
            let _inner = EnvGuard::acquire(&["LOOPCTL_GUARD_NESTED"]);
        });
        let panic = result.expect_err("nested acquire must panic, not deadlock");
        let names_it = panic
            .downcast_ref::<String>()
            .is_some_and(|m| m.contains("one guard per test"))
            || panic
                .downcast_ref::<&str>()
                .is_some_and(|m| m.contains("one guard per test"));
        assert!(
            names_it,
            "the panic must name the nesting rule so the failure is actionable"
        );
    }

    #[test]
    fn mutating_unsnapshotted_variable_fails() {
        let result = std::panic::catch_unwind(|| {
            let env = EnvGuard::acquire(&["LOOPCTL_GUARD_SNAPSHOT"]);
            env.set("LOOPCTL_GUARD_UNSNAPSHOTTED", "x");
        });
        let panic = result.expect_err("mutating an unsnapshotted name must panic");
        let names_it = panic
            .downcast_ref::<String>()
            .is_some_and(|m| m.contains("without a snapshot"))
            || panic
                .downcast_ref::<&str>()
                .is_some_and(|m| m.contains("without a snapshot"));
        assert!(
            names_it,
            "the panic must name the snapshot rule so the failure is actionable"
        );
    }

    #[test]
    fn guard_restores_after_panic() {
        {
            let env = EnvGuard::acquire(&["LOOPCTL_GUARD_TEST"]);
            env.remove("LOOPCTL_GUARD_TEST");
        }
        let result = std::panic::catch_unwind(|| {
            let env = EnvGuard::acquire(&["LOOPCTL_GUARD_TEST"]);
            env.set("LOOPCTL_GUARD_TEST", "mutated");
            panic!("simulated test failure");
        });
        assert!(result.is_err(), "the closure must have panicked");
        assert!(
            std::env::var("LOOPCTL_GUARD_TEST").is_err(),
            "drop during unwinding must restore the variable to absent"
        );
    }
}
